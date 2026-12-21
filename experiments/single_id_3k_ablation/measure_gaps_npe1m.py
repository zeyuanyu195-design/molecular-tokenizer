"""Measure the missing stats for the comparison table:
1. DemoDiff-style edge table (original_npe on the 894k corpus): median/p90/max
   of units per molecule (nodes + inter-fragment edges).
2. (separately) ours3k_len median - see measure_gaps_len.py

Usage: python measure_gaps_npe1m.py [n_molecules] [workers]
Writes: D:\\molecule\\server\\results_enc\\npe1m_dist.json
"""
import gzip
import json
import shutil
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(r"D:\molecule\server")
SRC = Path(r"D:\molecule\molecular-handoff-20261129\molecular-tokenizer-20261129-part1\outputs\chembl35_new1m_le100_single_id\original_npe")
GRAPHBPE_DIR = Path(r"D:\molecule\molecular-handoff-20261129\molecular-tokenizer-20261129-part1\external\demodiff\work")
PREFIX = str(HERE / "npe1m_graphbpe")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 894326
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 12

sys.path.insert(0, str(GRAPHBPE_DIR))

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
    inter = 0
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        gi = next(k for k, grp in enumerate(groups) if i in grp)
        gj = next(k for k, grp in enumerate(groups) if j in grp)
        if gi != gj:
            inter += 1
    toks = [ids[x] for x in names]
    return "ok", len(names), inter, tuple(toks)


def work(smi):
    try:
        return split(smi)
    except Exception:
        return ("fail", 0, 0, ())


def main():
    prepare()
    smis = []
    with gzip.open(HERE / "data" / "sources.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            smis.append(json.loads(line)["canonical_smiles"])
            if len(smis) >= N:
                break
    t0 = time.time()
    with Pool(WORKERS, initializer=init) as pool:
        results = pool.map(work, smis, chunksize=64, )
    dt = time.time() - t0

    okr = [r for r in results if r[0] == "ok"]
    nodes = sorted(r[1] for r in okr)
    edges = sorted(r[2] for r in okr)
    units = sorted(a + b for a, b in zip(nodes, edges))
    vocab_use = Counter(t for r in okr for t in r[3])

    def pct(lst, q):
        return lst[min(int(q * len(lst)), len(lst) - 1)]

    n = len(okr)
    res = {
        "experiment": "ours_npe1m_edgetable_dist",
        "n": len(smis), "ok": n, "fail": len(smis) - n,
        "seconds": round(dt, 1),
        "nodes_mean": round(sum(nodes) / n, 3),
        "edges_mean": round(sum(edges) / n, 3),
        "units_mean": round(sum(units) / n, 3),
        "units_median": pct(units, 0.5),
        "units_p90": pct(units, 0.9),
        "units_max": units[-1],
        "nodes_median": pct(nodes, 0.5),
        "edges_median": pct(edges, 0.5),
        "edges_p90": pct(edges, 0.9),
        "used_vocab": len(vocab_use),
    }
    (HERE / "results_enc").mkdir(exist_ok=True)
    (HERE / "results_enc" / "npe1m_dist.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
