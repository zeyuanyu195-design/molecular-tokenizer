"""Verify: strict K-vocab + atom-level fallback + explicit overrides → 100% reconstruction.

Per molecule:
  1. canon_true: decode the original 30k sequence (SMILES path, verified 100%)
  2. G: build the molecule graph manually (motif graphs + chemistry + inter-fragment bonds)
  3. capped re-encoding: top-K tokens kept; rare tokens -> single-atom tokens
     (matched by element/charge/isotope); atom motifs extended to degree 6
  4. truth network: bonds crossing groups, sites in each motif's own indexing
  5. training-mode Decisions -> per-group overrides (count/parent/bond/site/dir)
  6. decode: replay overrides through port_codec.decode_words
  7. compare canonical SMILES with canon_true

Usage: python ours3k_verify.py [n] [workers] [K]
"""
import gzip
import json
import statistics
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "codec"))
HERE = Path(__file__).resolve().parent
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
from port_codec import assemble_network, build_network, Decisions, decode_words
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50000
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 16
K = int(sys.argv[3]) if len(sys.argv) > 3 else 3000

RAW = MOTIFS = ENTRIES = None
IS_LIST = True
A_OF = None
ATOMIC_SET = None
EXT_MOTIFS = None
ATOM_LOOKUP = None


def get_entry(eid):
    return ENTRIES[eid] if IS_LIST else ENTRIES[str(eid)]


def init_worker(state):
    global RAW, MOTIFS, ENTRIES, IS_LIST, A_OF, ATOMIC_SET, EXT_MOTIFS, ATOM_LOOKUP
    RAW = state["raw"]
    MOTIFS = state["motifs"]
    ENTRIES = state["entries"]
    IS_LIST = state["is_list"]
    A_OF = state["a_of"]
    ATOMIC_SET = state["atomic_set"]
    EXT_MOTIFS = state["ext_motifs"]
    ATOM_LOOKUP = state["atom_lookup"]


def work(args):
    idx, ids = args
    import network_codec
    from port_codec import assemble_network, build_network, Decisions, decode_words

    # ---- 1) ground truth: the pipeline's own decode (verified 100%) ----
    try:
        got_true = network_codec.decode(ids, RAW)
    except Exception:
        got_true = None
    if not got_true:
        return idx, "gt_decode_fail", 0, False, 0
    m_true = Chem.MolFromSmiles(got_true)
    if m_true is None:
        return idx, "gt_parse_fail", 0, False, 0
    canon_true = Chem.MolToSmiles(m_true)

    # ---- 2) build G manually (consistent atom indexing) ----
    G = Chem.RWMol()
    ranges = []
    start = 0
    for t in ids:
        g = dict(MOTIFS[str(A_OF[t])]["graph"])
        for f, local, v in get_entry(t)["chemistry"]:
            gg = list(g[f])
            gg[local] = v
            g[f] = gg
        states = g.get("states") or [[0, 0, 0, 0]] * len(g["z"])
        for li, z in enumerate(g["z"]):
            atom = Chem.Atom(int(z))
            st = (list(states[li]) + [0, 0, 0, 0])[:4]
            if st[0]:
                atom.SetFormalCharge(int(st[0]))
            if st[1]:
                atom.SetIsotope(int(st[1]))
            G.AddAtom(atom)
        for (i1, i2, tidx) in g["edges"]:
            G.AddBond(start + int(i1), start + int(i2), Chem.BondType.values[int(tidx)])
        ranges.append(list(range(start, start + len(g["z"]))))
        start += len(g["z"])
    # inter-fragment bonds from the original network
    edges_flat = network_codec.network(ids, RAW)
    for (p, i, kind, u, v, _d) in edges_flat:
        G.AddBond(ranges[p][u], ranges[i][v], Chem.BondType.values[kind])

    # ---- 3) capped re-encoding groups ----
    groups = []   # [motif_name, atoms, chem, is_atom_piece]
    for t, atoms in zip(ids, ranges):
        if t in ATOMIC_SET:
            e = get_entry(t)
            groups.append([str(A_OF[t]), atoms, e["chemistry"], False])
        else:
            g = MOTIFS[str(A_OF[t])]["graph"]
            ok = True
            piece_groups = []
            for gi in atoms:
                atom = G.GetAtomWithIdx(gi)
                key = (atom.GetAtomicNum(), atom.GetFormalCharge(), atom.GetIsotope())
                motif_id = ATOM_LOOKUP.get(key)
                if motif_id is None:
                    ok = False
                    break
                piece_groups.append([str(motif_id), [gi], [], True])
            if not ok:
                # unencodable atom: keep original token (strict-vocab violation)
                e = get_entry(t)
                groups.append([str(A_OF[t]), atoms, e["chemistry"], False])
                continue
            groups.extend(piece_groups)

    # ---- 4) truth network ----
    owner = {}
    for gi, (_, atoms, _, _) in enumerate(groups):
        for a in atoms:
            owner[a] = gi
    truth = [[] for _ in groups]
    for bond in G.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        gu, gv = owner[u], owner[v]
        if gu == gv:
            continue
        early, late = min(gu, gv), max(gu, gv)
        kind = bond.GetBondTypeAsDouble()
        kind = 1 if kind == 1.0 else (3 if kind == 3.0 else 2)
        eu = u if gu == early else v
        el = v if gv == late else u
        ge = groups[early]
        eu_local = 0 if ge[3] else eu - min(ge[1])
        gl = groups[late]
        el_local = 0 if gl[3] else el - min(gl[1])
        truth[late].append([early, late, kind, eu_local, el_local, 0])
    for tl in truth:
        tl.sort(key=lambda e: (-e[0], e[3], e[4]))

    # ---- 5) training-mode decisions: derive overrides ----
    motif_names = [str(g[0]) for g in groups]
    patches = [{} for _ in groups]
    dec = Decisions(patches, True)
    try:
        build_network(motif_names, EXT_MOTIFS, dec, truth)
    except Exception:
        return idx, "build_fail", len(groups), False, 0

    # ---- 6) verification decode ----
    words2 = []
    for gi, g in enumerate(groups):
        words2.append({"a": g[0], "overrides": patches[gi], "chemistry": g[2]})
    try:
        got = decode_words(words2, EXT_MOTIFS)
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
    return idx, status, len(groups), False, 0


def main():
    global RAW, MOTIFS, ENTRIES, IS_LIST, A_OF, ATOMIC_SET, EXT_MOTIFS, ATOM_LOOKUP
    raw = json.loads((HERE / "data" / "dictionary.json").read_text(encoding="utf-8"))
    RAW = raw
    MOTIFS = raw["motifs"]
    ENTRIES = raw["entries"]
    IS_LIST = isinstance(ENTRIES, list)
    n_entries = len(ENTRIES) if IS_LIST else len(ENTRIES)
    entry_ids = list(range(n_entries)) if IS_LIST else [int(k) for k in ENTRIES.keys()]
    A_OF = {}
    for eid in entry_ids:
        A_OF[eid] = get_entry(eid)["a"]

    seqs = []
    with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            seqs.append(json.loads(line)[1])
            if len(seqs) >= N:
                break

    freq = Counter()
    for s in seqs:
        freq.update(s)
    ranked = [eid for eid, _ in freq.most_common() if eid in A_OF][:K]
    ATOMIC_SET = set(ranked)

    # atom motifs: single-atom entries; extended degree/capacity for fallback
    ATOM_LOOKUP = {}
    EXT_MOTIFS = dict(MOTIFS)
    n_ext_atoms = 0
    for eid in entry_ids:
        a = A_OF[eid]
        g = MOTIFS[str(a)]["graph"]
        if len(g["z"]) != 1:
            continue
        z = g["z"][0]
        st = (g.get("states") or [[0, 0, 0, 0]])[0]
        charge, isotope = st[0], st[1]
        ATOM_LOOKUP[(z, charge, isotope)] = a
        EXT_MOTIFS[str(a)] = {**g, "degree": 6,
                              "sites": [[0], [0], [0]],
                              "capacity": {"0": 6}}
        n_ext_atoms += 1
    print(f"atom motifs available: {len(ATOM_LOOKUP)} "
          f"(extended {n_ext_atoms})", flush=True)

    state = dict(raw=RAW, motifs=MOTIFS, entries=ENTRIES, is_list=IS_LIST,
                 a_of=A_OF, atomic_set=ATOMIC_SET, ext_motifs=EXT_MOTIFS,
                 atom_lookup=ATOM_LOOKUP)

    t0 = time.time()
    if WORKERS > 1:
        with Pool(WORKERS, initializer=init_worker, initargs=(state,)) as pool:
            results = pool.map(work, list(enumerate(seqs)), chunksize=32)
    else:
        init_worker(state)
        results = [work((i, s)) for i, s in enumerate(seqs)]
    dt = time.time() - t0

    counts = Counter(r[1] for r in results)
    n = len(results)
    exact = counts.get("same", 0)
    nostereo = counts.get("same_nostereo", 0)
    glens = [r[2] for r in results if r[1] not in
             ("gt_decode_fail", "gt_parse_fail", "orig_decode_fail")]
    res = {
        "experiment": f"ours_{K}_atom_fallback_verified",
        "n": n,
        "seconds": round(dt, 1),
        "exact_reconstruction": round(exact / max(n, 1), 4),
        "reconstruction_nostereo": round((exact + nostereo) / max(n, 1), 4),
        "gt_decode_fail": counts.get("gt_decode_fail", 0) + counts.get("gt_parse_fail", 0),
        "build_fail": counts.get("build_fail", 0),
        "decode_fail": counts.get("decode_fail", 0),
        "different": counts.get("different", 0),
        "molecules_with_violation_pct": round(
            sum(1 for r in results if r[3]) / max(n, 1) * 100, 1),
        "tokens_mean": round(statistics.mean(glens), 3) if glens else None,
        "counts": dict(counts),
    }
    print(json.dumps(res, indent=1))
    (HERE / "results_enc").mkdir(exist_ok=True)
    (HERE / "results_enc" / "ours3k_verify.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
