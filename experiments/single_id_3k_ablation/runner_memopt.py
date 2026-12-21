import gzip, json, sys, time
from pathlib import Path
HERE = Path("/root/rivermind-data/mol/tokenizers/npe")
N = 894326
WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 16
PREFIX = str(HERE / "chembl894_graphbpe")
smis = []
with gzip.open(str(HERE / "data" / "sources.jsonl.gz"), "rt", encoding="utf-8") as f:
    for line in f:
        smis.append(json.loads(line)["canonical_smiles"])
        if len(smis) >= N:
            break
print("training corpus:", len(smis), flush=True)
from train_impl_memopt import MolecularGraphTokenizer as Trainer


def main():
    t = Trainer(True, "chembl")
    t0 = time.time()
    t.train_node(smis, 3000, 300, WORKERS)
    t.save(PREFIX)
    print("trained + saved in", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
