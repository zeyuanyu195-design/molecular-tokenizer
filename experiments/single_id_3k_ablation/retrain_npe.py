"""Retrain the DemoDiff GraphBPE tokenizer on the same 894k corpus (vocab 3000).

Usage: python retrain_npe.py [n_train] [workers]
Saves to chembl894_graphbpe.{motif,node,ring}
"""
import gzip
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = int(sys.argv[1]) if len(sys.argv) > 1 else 894326
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 44
PREFIX = str(HERE / "chembl894_graphbpe")

smis = []
with gzip.open(HERE / "data" / "sources.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        smis.append(json.loads(line)["canonical_smiles"])
        if len(smis) >= N:
            break
print(f"training corpus: {len(smis)} molecules", flush=True)

from train_impl import MolecularGraphTokenizer as Trainer


def main():
    t = Trainer(True, "chembl")
    t0 = time.time()
    t.train_node(smis, 3000, 300, WORKERS)
    t.save(PREFIX)
    print(f"trained + saved in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
