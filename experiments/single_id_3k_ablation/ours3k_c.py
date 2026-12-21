"""方式 B v3: strict K-vocab encoding with decomposition + explicit overrides.

Vocabulary: top-K entries (atomic tokens) + decomposition piece entries.
Every molecule is re-encoded losslessly; reconstruction is verified by decoding
through the codec's own patch path (port_codec.decode_words).

Usage: python ours3k_c.py [n_molecules] [workers] [K]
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


# ---------------- main-thread: plans ----------------

def build_plans(raw, seqs_sample, K):
    """For every distinct rare entry in the sample, decompose its motif into
    pieces matched to top-K atomic entries. Returns plans dict."""
    entries = raw["entries"]
    motifs = raw["motifs"]
    is_list = isinstance(entries, list)
    a_of = {}
    n_entries = len(entries) if is_list else len(entries)
    for eid in (range(n_entries) if is_list else [int(k) for k in entries.keys()]):
        e = entries[eid] if is_list else entries[str(eid)]
        a_of[eid] = e["a"]

    freq = Counter()
    for s in seqs_sample:
        freq.update(s)

    ranked = [eid for eid, _ in freq.most_common() if eid in a_of][:K]
    atomic = set(ranked)
    # canonical smiles of atomic entries -> entry id (piece matching target)
    smi_entry = {}
    for eid in ranked:
        s = canon(motifs[str(a_of[eid])]["graph"])
        if s and s not in smi_entry:
            smi_entry[s] = eid

    plans = {}
    cache = {}
    for eid in sorted({t for s in seqs_sample for t in s if t not in atomic}):
        a = a_of[eid]
        graph = motifs[str(a)]["graph"]
        m = graph_to_mol(graph)

        def rec(sub, amap, depth):
            smi = Chem.MolToSmiles(sub)
            if smi in smi_entry:
                return [(list(range(sub.GetNumAtoms())), smi_entry[smi])]
            if depth >= 3 or sub.GetNumAtoms() < 2:
                return None
            cands = []
            for bond in list(sub.GetBonds()):
                em = Chem.RWMol(sub)
                em.RemoveBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
                try:
                    frags = Chem.GetMolFrags(em, asMols=True, sanitizeFrags=True)
                except Exception:
                    continue
                if len(frags) != 2:
                    continue
                score = -max(f.GetNumAtoms() for f in frags)
                cands.append((score, frags))
            cands.sort(key=lambda c: c[0])
            for score, frags in cands[:8]:
                out, ok = [], True
                for frag in frags:
                    amap2 = {i: amap[a.GetIdx()] for i, a in enumerate(frag.GetAtoms())}
                    atom_list = [amap2[i] for i in range(frag.GetNumAtoms())]
                    sub_out = rec(frag, amap2, depth + 1)
                    if sub_out is None:
                        ok = False
                        break
                    for atom_idxs, e in sub_out:
                        out.extend([(atom_list[i], e) for i in atom_idxs])
                if ok:
                    return out
            return None

        amap0 = {i: i for i in range(m.GetNumAtoms())}
        plans[eid] = rec(m, amap0, 0)
    return plans, atomic, a_of


# ---------------- worker ----------------
_W = {}


def init_worker(state):
    global _W
    _W = state


def work(args):
    idx, ids, want = args
    import network_codec
    from port_codec import assemble_network, build_network, Decisions, decode_words

    raw = _W["raw"]
    motifs = _W["motifs"]
    entries = _W["entries"]
    is_list = _W["is_list"]
    a_of = _W["a_of"]
    plans = _W["plans"]
    atomic = _W["atomic"]

    def get_entry(eid):
        return entries[eid] if is_list else entries[str(eid)]

    # 1) original decode -> ground-truth molecule with atom indices
    try:
        words = [get_entry(t) for t in ids]
        edges0 = network_codec.network(ids, raw)
        G = assemble_network(words, motifs, edges0, return_mol=True)
    except Exception:
        return idx, "orig_fail", 0, 0, None
    canon_true = Chem.MolToSmiles(G)

    # 2) groups
    groups = []   # [motif_name, atoms_global, chem, is_piece]
    undec = False
    zlens = [len(motifs[str(a_of[t])]["graph"]["z"]) for t in ids]
    for t, atoms in zip(ids, zlens and [list(range(p, p + z)) for p, z in
                     zip([0] + [sum(zlens[:i+1]) for i in range(len(zlens))], zlens)]):
        if t in _W["atomic"]:
            groups.append([str(a_of[t]), atoms, [], False])
        else:
            plan = plans.get(t)
            if not plan:
                groups.append([str(a_of[t]), atoms, [], False])
                undec = True
                continue
            for piece_atoms, e in plan:
                ga = [atoms[l] for l in piece_atoms]
                groups.append([str(a_of[e]), ga, [], True])

    # 3) truth edges (crossing bonds), per later group
    owner = {}
    for gi, (_, _, atoms) in enumerate(groups):
        for a in atoms:
            owner[a] = gi
    truth = [[] for _ in groups]
    for bond in G.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        gu, gv = owner[u], owner[v]
        if gu == gv:
            continue
        early, late = min(gu, gv), max(gu, gv)
        eu = u if gu == early else v
        el = v if gv == late else u
        k = bond.GetBondTypeAsDouble()
        kind = 1 if k == 1.0 else (3 if k == 3.0 else 2)
        truth[late].append([early, late, kind, eu, el, 0])
    for tl in truth:
        tl.sort(key=lambda e: (-e[0], e[3], e[4]))

    # 4) training-mode decisions -> patches
    motif_names = [str(g[0]) for g in groups]
    patches = [{} for _ in groups]
    dec = Decisions(patches, True)
    try:
        build_network(motif_names, motifs, dec, truth)
    except Exception:
        return idx, "build_fail", 0, undec, None

    # 5) verification decode via the patch path
    words2 = []
    for gi, g in enumerate(groups):
        words2.append({"a": g[0], "overrides": patches[gi], "chemistry": g[2]})
    try:
        got = decode_words(words2, motifs)
    except Exception:
        got = None
    m = Chem.MolFromSmiles(got) if got else None
    if m is None or "." in got:
        status = "decode_fail"
    else:
        canon = Chem.MolToSmiles(m)
        if canon == canon_true:
            status = "same"
        elif Chem.MolToSmiles(G, isomericSmiles=False) == \
                Chem.MolToSmiles(m, isomericSmiles=False):
            status = "same_nostereo"
        else:
            status = "different"
    undec_flag = 1 if undec else 0
    return idx, status, len(groups), undec_flag, canon


# ---------------- main ----------------

def main():
    raw = json.loads((HERE / "data" / "dictionary.json").read_text(encoding="utf-8"))
    motifs = raw["motifs"]
    entries = raw["entries"]
    is_list = isinstance(entries, list)
    a_of = {}
    n_entries = len(entries) if is_list else len(entries)
    for eid in (range(n_entries) if is_list else [int(k) for k in entries.keys()]):
        e = entries[eid] if is_list else entries[str(eid)]
        a_of[eid] = e["a"]

    seqs = []
    with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            seqs.append(json.loads(line)[1])
            if len(seqs) >= N:
                break
    sample = seqs[:N]

    plans, atomic, a_of = build_plans(raw, sample, K)

    state = dict(raw=raw, motifs=motifs, entries=entries, is_list=is_list,
                 a_of=a_of, plans=plans, atomic=atomic)

    t0 = time.time()
    if WORKERS > 1:
        with Pool(WORKERS, initializer=init_worker, initargs=(state,)) as pool:
            results = pool.map(work, list(enumerate(sample)), chunksize=32)
    else:
        init_worker(state)
        results = [work((i, s)) for i, s in enumerate(sample)]
    dt = time.time() - t0

    counts = Counter(r[1] for r in results)
    lens = [r[2] for r in results if r[1] in ("same", "same_nostereo", "different")]
    exact = counts.get("same", 0)
    nostereo = counts.get("same_nostereo", 0)
    res = {
        "experiment": f"ours_{K}_overrides",
        "n": len(sample),
        "seconds": round(dt, 1),
        "exact_reconstruction": round(exact / max(len(sample), 1), 4),
        "reconstruction_nostereo": round((exact + nostereo) / max(len(sample), 1), 4),
        "tokens_mean": round(statistics.mean(lens), 3) if lens else None,
        "counts": dict(counts),
    }
    print(json.dumps(res, indent=1))
    (HERE / "results_enc").mkdir(exist_ok=True)
    (HERE / "results_enc" / "ours3k_c.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
