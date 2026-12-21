"""方式 B: lossless K-vocab encoding via bond-cut decomposition.

Molecules whose fragments all fall in the top-K entries encode 1:1. Rare
fragments are pre-decomposed (main thread) into pieces matched to top-K
dictionary entries; workers apply the mapping, decode with the unmodified
codec, and verify exact reconstruction.

Usage: python ours3k_b.py [n_molecules] [workers] [K]
"""
import gzip
import json
import statistics
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "codec"))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
K = int(sys.argv[3]) if len(sys.argv) > 3 else 3000

_book = None
_piece_index = None   # canonical piece smiles -> entry id (top-K member)
_plans = None         # rare entry id -> list of piece entry ids


def graph_to_mol(graph):
    m = Chem.RWMol()
    for z in graph["z"]:
        m.AddAtom(Chem.Atom(int(z)))
    for i, j, t in graph["edges"]:
        m.AddBond(int(i), int(j), Chem.BondType.values[int(t)])
    states = graph.get("states") or [[0, 0, 0, 0]] * m.GetNumAtoms()
    for i, st in enumerate(states):
        st = (list(st) + [0, 0, 0, 0])[:4]
        charge, isotope, radical, hflag = st
        atom = m.GetAtomWithIdx(i)
        if charge:
            atom.SetFormalCharge(int(charge))
        if isotope:
            atom.SetIsotope(int(isotope))
        if hflag:
            atom.SetNumExplicitHs(int(hflag) - 1)
            atom.SetNoImplicit(True)
    return m


def canon(graph):
    try:
        m = graph_to_mol(graph)
        Chem.SanitizeMol(m)
        return Chem.MolToSmiles(m)
    except Exception:
        return None


def init_worker(piece_index, plans, book_path):
    global _book, _piece_index, _plans
    from decode_api import Book
    _book = Book(book_path)
    _piece_index = piece_index
    _plans = plans


def decompose_mol(m, depth=0):
    key = Chem.MolToSmiles(m)
    hit = _piece_index.get(key)
    if hit is not None:
        return [hit]
    if depth >= 3 or m.GetNumAtoms() < 2:
        return None
    candidates = []
    for bond in list(m.GetBonds()):
        em = Chem.RWMol(m)
        em.RemoveBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        try:
            parts = Chem.GetMolFrags(em, asMols=True, sanitizeFrags=True)
        except Exception:
            continue
        if len(parts) != 2:
            continue
        smis = [Chem.MolToSmiles(p) for p in parts]
        e1, e2 = _piece_index.get(smis[0]), _piece_index.get(smis[1])
        if e1 is None or e2 is None:
            continue
        score = -max(p.GetNumAtoms() for p in parts)
        candidates.append((score, parts, (e1, e2)))
    candidates.sort(key=lambda c: c[0])
    for score, parts, (e1, e2) in candidates[:8]:
        out, ok = [], True
        for part, e in zip(parts, (e1, e2)):
            sub = [e]
            if Chem.MolToSmiles(part) not in _piece_index:
                sub = decompose_mol(part, depth + 1)
                if sub is None:
                    ok = False
                    break
            out.extend(sub)
        if ok:
            return out
    return None


def work(args):
    idx, ids, want, pieces_for = args
    mapped, decomps_used, undecodable = [], 0, 0
    for t in ids:
        plan = pieces_for.get(t)
        if plan is None:
            mapped.append(t)
        elif plan:
            mapped.extend(plan)
            decomps_used += 1
        else:
            # no decomposition: keep original token (breaks strict 3k cap)
            mapped.append(t)
            undecodable += 1
    got = _book.decode(mapped)
    if got is None:
        return idx, "decode_fail", len(mapped), decomps_used, undecodable, None
    m = Chem.MolFromSmiles(got)
    if m is None or "." in got:
        return idx, "invalid", len(mapped), decomps_used, undecodable, None
    canon = Chem.MolToSmiles(m)
    m2 = Chem.MolFromSmiles(want)
    if canon == want:
        return idx, "same", len(mapped), decomps_used, undecodable, canon
    if m2 is not None and Chem.MolToSmiles(m, isomericSmiles=False) == \
            Chem.MolToSmiles(m2, isomericSmiles=False):
        return idx, "same_nostereo", len(mapped), decomps_used, undecodable, canon
    return idx, "different", len(mapped), decomps_used, undecodable, canon


def main():
    raw = json.loads((HERE / "data" / "dictionary.json").read_text(encoding="utf-8"))
    entries = raw["entries"]
    motifs = raw["motifs"]
    is_list = isinstance(entries, list)
    entry_ids = (list(range(len(entries))) if is_list
                 else [int(k) for k in entries.keys()])

    def get_entry(eid):
        return entries[eid] if is_list else entries[str(eid)]

    seqs, freq = [], Counter()
    with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            ids = json.loads(line)[1]
            seqs.append(ids)
            freq.update(ids)

    a_of = {eid: get_entry(eid)["a"] for eid in entry_ids}
    atomic = set(eid for eid, _ in freq.most_common(K) if eid in a_of)

    # canonical smiles per motif, per entry
    mot_smi = {int(mid): canon(m["graph"]) for mid, m in motifs.items()}
    entry_smi = {eid: mot_smi.get(a_of[eid]) for eid in entry_ids}

    # piece index restricted to the atomic top-K set
    piece_index = {}
    for eid in atomic:
        s = entry_smi.get(eid)
        if s and s not in piece_index:
            piece_index[s] = eid
    print(f"entries {len(entry_ids)}, atomic top-{K}: {len(atomic)}, "
          f"piece index {len(piece_index)}", flush=True)

    # ---- pre-decompose every rare entry motif (main thread, cached) ----
    global _piece_index
    _piece_index = piece_index
    rare_eids = [eid for eid in entry_ids if eid not in atomic]
    rare_motifs = sorted({a_of[e] for e in rare_eids})
    plans_by_motif = {}
    t0 = time.time()
    for a in rare_motifs:
        g = motifs.get(str(a))
        if g is None:
            plans_by_motif[a] = []
            continue
        m = graph_to_mol(g["graph"])
        plans_by_motif[a] = decompose_mol(m) or []
    ok_plans = sum(1 for v in plans_by_motif.values() if v)
    print(f"pre-decomposed {len(rare_motifs)} rare motifs in "
          f"{time.time()-t0:.0f}s; decomposable {ok_plans}", flush=True)

    # per-entry plan: entry -> plan of its motif (pieces are entry ids via
    # piece_index which maps smiles -> entry; recompose plan entries)
    plans = {}
    for eid in rare_eids:
        a = a_of[eid]
        plans[eid] = plans_by_motif.get(a, [])

    n = min(N, len(seqs))
    want_smis = {}
    with gzip.open(HERE / "data" / "sources.jsonl.gz", "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            want_smis[i] = json.loads(line)["canonical_smiles"]

    jobs = [(i, seqs[i], want_smis[i], plans) for i in range(n)]
    t0 = time.time()
    with Pool(WORKERS, initializer=init_worker,
              initargs=(piece_index, plans, str(HERE / "data" / "dictionary.json"))) as pool:
        results = pool.map(work, jobs, chunksize=64)
    dt = time.time() - t0

    counts = Counter(r[1] for r in results)
    lens = [r[2] for r in results]
    exact = counts.get("same", 0)
    strict = sum(1 for r in results if r[1] == "same" and r[4] == 0)
    res = {
        "experiment": f"ours_{K}_decomposed",
        "n": n,
        "seconds": round(dt, 1),
        "atomic_entries": len(atomic),
        "piece_index": len(piece_index),
        "rare_motifs": len(rare_motifs),
        "rare_motifs_decomposable": ok_plans,
        "molecules_using_fallback": round(
            sum(1 for r in results if r[3] > 0) / max(n, 1), 4),
        "molecules_with_undecomposable": round(
            sum(1 for r in results if r[4] > 0) / max(n, 1), 4),
        "strict_lossless_3k": round(strict / max(n, 1), 4),
        "exact_reconstruction": round(exact / max(n, 1), 4),
        "reconstruction_nostereo": round(
            (exact + counts.get("same_nostereo", 0)) / max(n, 1), 4),
        "tokens_mean": round(statistics.mean(lens), 3),
        "tokens_p90": sorted(lens)[int(len(lens) * 0.9)],
        "tokens_max": max(lens),
        "counts": dict(counts),
    }
    (HERE / "results_enc").mkdir(exist_ok=True)
    (HERE / "results_enc" / "ours3k_b.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
