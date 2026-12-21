"""Encode molecules with the DemoDiff GraphBPE tokenizer (vocab 3000, trained
on ChEMBL 45,402) and collect encoding statistics on our 894k corpus.

Usage: python encode_npe.py [n_molecules] [workers]
"""
import gzip
import json
import statistics
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = str(HERE / "chembl45402_graphbpe")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 64

tok = None
ids = None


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
    groups = [sorted(g.subgraphs[k]) for k in g.subgraphs_smiles]
    assert sorted(i for grp in groups for i in grp) == list(range(mol.GetNumAtoms()))
    return s, len(names), [ids[x] for x in names]


def work(smi):
    try:
        s, n, toks = split(smi)
        return "ok", n, tuple(toks)
    except Exception:
        return "fail", 0, ()


def main():
    smis = []
    with gzip.open(HERE / "sources.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            smis.append(rec["canonical_smiles"])
            if len(smis) >= N:
                break
    t0 = time.time()
    with Pool(WORKERS, initializer=init) as pool:
        results = pool.map(work, smis, chunksize=64)
    dt = time.time() - t0

    counts = Counter(r[0] for r in results)
    lens = [r[1] for r in results if r[0] == "ok"]
    vocab_use = Counter(t for r in results if r[0] == "ok" for t in r[2])
    res = {
        "experiment": "demodiff_npe_3k",
        "n": len(smis),
        "seconds": round(dt, 1),
        "ok": counts.get("ok", 0),
        "fail": counts.get("fail", 0),
        "tokens_mean": round(statistics.mean(lens), 3) if lens else None,
        "tokens_median": statistics.median(lens) if lens else None,
        "tokens_p90": sorted(lens)[int(len(lens) * 0.9)] if lens else None,
        "tokens_max": max(lens) if lens else None,
        "used_vocab": len(vocab_use),
        "reconstruction": "lossless by construction (exact graph partition)",
    }
    (HERE / "results_enc").mkdir(exist_ok=True)
    (HERE / "results_enc" / "npe.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
