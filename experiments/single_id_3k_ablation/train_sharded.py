"""Sharded GraphBPE trainer: molecules never cross process boundaries.

Each worker builds its own shard of molecules once (from SMILES), then the
parent broadcasts one merge pattern per round; workers merge their local
molecules and return small frequency dicts. No molecule pickling anywhere.

Usage: python train_sharded.py [workers]
Writes chembl894_graphbpe.{motif,node,ring} + progress.json
"""
import gzip
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 16
VOCAB_LEN = 3000
RING_LEN = 300
KEKULIZE = True
PREFIX = str(HERE / "chembl894_graphbpe")

from train_impl_memopt import ELEMENTS  # noqa: E402


def load_smiles():
    smis = []
    with gzip.open(str(HERE / "data" / "sources.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            smis.append(json.loads(line)["canonical_smiles"])
    return smis


def worker(worker_id, shard, rings, task_q, res_q):
    import graphbpe as gb
    from train_impl_memopt import count_subgraph_frequency

    mols, freqs = {}, {}
    rings = {}
    for gi, smi in shard:
        try:
            mol, ring_info = gb.read_single_molecule(smi, KEKULIZE)
        except Exception:
            continue
        if mol is None:
            continue
        mols[gi] = mol
        freqs[gi] = count_subgraph_frequency(mol)
        for rs in ring_info:
            rings[rs] = rings.get(rs, 0) + 1
    res_q.put(("freqs", [(gi, f) for gi, f in freqs.items()], len(mols), rings))

    while True:
        smi = task_q.get()
        if smi is None:
            break
        merged = []
        for gi, m in mols.items():
            if smi in freqs[gi]:
                m.merge(smi)
                freqs[gi] = count_subgraph_frequency(m)
                merged.append((gi, freqs[gi]))
        res_q.put(("merged", merged, len(merged)))


def main():
    t0 = time.time()
    smis = load_smiles()
    print(f"corpus: {len(smis)} molecules", flush=True)

    ctx = mp.get_context("spawn")
    task_qs = [ctx.Queue() for _ in range(WORKERS)]
    res_q = ctx.Queue()
    procs = []
    per = (len(smis) + WORKERS - 1) // WORKERS
    for w in range(WORKERS):
        shard = [(w * per + k, s) for k, s in enumerate(smis[w * per:(w + 1) * per])]
        p = ctx.Process(target=worker, args=(w, shard, None, task_qs[w], res_q), daemon=True)
        p.start()
        procs.append(p)

    # collect initial freqs + ring counts
    freq_store = {}
    ring_counts = {}
    n_mols = 0
    for _ in range(WORKERS):
        kind, payload, nmols, rings = res_q.get()
        n_mols += nmols
        for gi, f in payload:
            freq_store[gi] = f
        for rs, c in rings.items():
            ring_counts[rs] = ring_counts.get(rs, 0) + c
    print(f"read + sharded in {time.time()-t0:.0f}s ({n_mols} molecules)", flush=True)

    sorted_rings = sorted(ring_counts.items(), key=lambda kv: -kv[1])[:RING_LEN]
    initial_rings = [r for r, _ in sorted_rings]

    vocab = list(ELEMENTS) + initial_rings
    vocab_set = set(vocab)
    global_freq = {}
    for f in freq_store.values():
        for smi, c in f.items():
            global_freq[smi] = global_freq.get(smi, 0) + c
    print(f"initial vocab {len(vocab)}, distinct patterns {len(global_freq)}", flush=True)

    added = []
    ring_set = set(initial_rings)
    while len(vocab) < VOCAB_LEN:
        if not global_freq:
            break
        smi, max_count = max(global_freq.items(), key=lambda kv: kv[1])
        if max_count <= 0:
            break
        if smi in vocab_set:
            pass  # re-merge of a known vocab entry is still applied
        affected = [gi for gi, f in freq_store.items() if smi in f]
        for gi in affected:
            for sub, c in freq_store[gi].items():
                left = global_freq.get(sub, 0) - c
                if left > 0:
                    global_freq[sub] = left
                else:
                    global_freq.pop(sub, None)
        for q in task_qs:
            q.put(smi)
        changed = {}
        for _ in range(WORKERS):
            kind, payload, _n = res_q.get()
            changed.update(payload)
        for gi, f in changed.items():
            freq_store[gi] = f
            for sub, c in f.items():
                global_freq[sub] = global_freq.get(sub, 0) + c
        if smi not in vocab_set:
            vocab.append(smi)
            vocab_set.add(smi)
            added.append((smi, max_count))
        if len(added) % 200 == 0:
            Path(HERE / "progress.json").write_text(json.dumps(
                {"round": len(added), "target": VOCAB_LEN - len(vocab) + len(added),
                 "elapsed": round(time.time() - t0)}))
            print(f"merges {len(added)}/2664 · {time.time()-t0:.0f}s", flush=True)

    print(f"training done in {time.time()-t0:.0f}s · vocab {len(vocab)}", flush=True)
    for q in task_qs:
        q.put(None)

    # ---- save in the upstream .node format ----
    sys.path.insert(0, str(HERE))
    from train_impl_memopt import count_atom, get_indexed_smiles
    stats = {}
    for smi, c in added:
        stats[smi] = [count_atom(smi), c]
    for r in initial_rings:
        stats.setdefault(r, [count_atom(r), ring_counts.get(r, 0)])
    for e in ELEMENTS:
        stats.setdefault(e, [count_atom(e), 0])
    vocab_sorted = sorted(vocab, key=lambda s: -stats.get(s, [0, 0])[0])
    with open(PREFIX + ".node", "w", encoding="utf-8") as fo:
        fo.write(json.dumps({"kekulize": KEKULIZE}) + "\n")
        for smi in vocab_sorted:
            st = stats.get(smi, [count_atom(smi), 0])
            fo.write(f"{smi}\t{st[0]}\t{st[1]}\t{get_indexed_smiles(smi, KEKULIZE)}\n")
    with open(PREFIX + ".motif", "w", encoding="utf-8") as fo:
        fo.write("\n".join(vocab_sorted) + "\n")
    with open(PREFIX + ".ring", "w", encoding="utf-8") as fo:
        fo.write("\n".join(initial_rings) + "\n")
    Path(HERE / "progress.json").write_text(json.dumps({"done": True, "vocab": len(vocab)}))
    print("saved", PREFIX, flush=True)


if __name__ == "__main__":
    main()
