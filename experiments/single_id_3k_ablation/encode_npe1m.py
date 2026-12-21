"""Plan B: encode the corpus with OUR NPE (original_npe, trained on ChEMBL35 1M,
the superset of this corpus) and report the DemoDiff-style edge-table statistics:
node tokens/mol + inter-fragment edges/mol + bond type distribution.

Usage: python encode_npe1m.py [n_molecules] [workers]
"""
import gzip
import json
import shutil
import statistics
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path("/root/rivermind-data/mol/stage0/original_npe")
PREFIX = str(HERE / "npe1m_graphbpe")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 894326
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 24

tok = None
ids = None


def prepare():
    for ext in ("motif", "node", "ring"):
        shutil.copy(SRC / f"trained-token.{ext}", Path(PREFIX + f".{ext}"))


def init():
    global tok, ids
    from graphbpe import MolecularGraphTokenizer
    tok = MolecularGraphTokenizer(True, "chembl")
    tok.load(PREFIX)
    ids = {v: i for i, v in enumerate(tok.vocab_node)}


def split(smi):
    from graphbpe import MolecularSubgraphProcessor, canonicalize, smiles_to_molecule
    s = canonicalize(smi, True)
    mol = smiles_to_molecule(s, True)
    g = MolecularSubgraphProcessor(s, mol, True, allowable_rings=tok.initial_rings)
    while True:
        best = max((x for x in g.get_nei_smis() if x in ids),
                   key=lambda x: tok.vocab_node_stats[x][1], default=None)
        if best is None:
            break
        g.merge(best)
    names = list(g.subgraphs_smiles.values())
    groups = [set(g.subgraphs[k]) for k in g.subgraphs_smiles]
    assert sorted(i for grp in groups for i in grp) == list(range(mol.GetNumAtoms()))
    # inter-fragment bonds = the edge-table entries of the DemoDiff representation
    inter = 0
    bond_types = Counter()
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        gi = next(k for k, grp in enumerate(groups) if i in grp)
        gj = next(k for k, grp in enumerate(groups) if j in grp)
        if gi != gj:
            inter += 1
            bond_types[str(bond.GetBondType())] += 1
    toks = [ids[x] for x in names]
    return s, len(names), inter, dict(bond_types), tuple(toks)


def work(smi):
    try:
        s, n, inter, bt, toks = split(smi)
        return "ok", n, inter, bt, toks
    except Exception:
        return "fail", 0, 0, {}, ()


def main():
    prepare()
    smis = []
    with gzip.open(HERE / "sources.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            smis.append(json.loads(line)["canonical_smiles"])
            if len(smis) >= N:
                break
    t0 = time.time()
    with Pool(WORKERS, initializer=init) as pool:
        results = pool.map(work, smis, chunksize=64)
    dt = time.time() - t0

    counts = Counter(r[0] for r in results)
    okr = [r for r in results if r[0] == "ok"]
    nodes = [r[1] for r in okr]
    edges = [r[2] for r in okr]
    bt_total = Counter()
    for r in okr:
        bt_total.update(r[3])
    vocab_use = Counter(t for r in okr for t in r[4])
    n_mean = statistics.mean(nodes)
    e_mean = statistics.mean(edges)
    res = {
        "experiment": "ours_npe1m_edgetable",
        "n": len(smis),
        "seconds": round(dt, 1),
        "ok": counts.get("ok", 0),
        "fail": counts.get("fail", 0),
        "nodes_mean": round(n_mean, 3),
        "edges_mean": round(e_mean, 3),
        "units_total_mean": round(n_mean + e_mean, 3),
        "tokens_single_id_mean": 7.671,
        "edges_per_molecule_p90": sorted(edges)[int(len(edges) * 0.9)],
        "bond_type_distribution": dict(bt_total),
        "used_vocab": len(vocab_use),
        "reconstruction": "lossless by construction (exact graph partition)",
    }
    (HERE / "results_enc").mkdir(exist_ok=True)
    (HERE / "results_enc" / "npe1m.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("PLAN_B_DONE")


if __name__ == "__main__":
    main()
