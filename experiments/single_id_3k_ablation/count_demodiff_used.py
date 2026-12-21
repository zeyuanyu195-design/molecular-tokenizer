"""Count distinct node IDs used by the official DemoDiff vocab on a corpus sample."""
import gzip
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(r"D:\molecule\server")
VOCAB_DIR = Path(r"D:\molecule\molecular-handoff-20261129\molecular-tokenizer-20261129-part1\work\demodiff_check\data\tokenizer\vocab3000ring300")
GRAPHBPE_DIR = Path(r"D:\molecule\molecular-handoff-20261129\molecular-tokenizer-20261129-part1\work\demodiff_check\downstream")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
sys.path.insert(0, str(GRAPHBPE_DIR))

tok = None


def init():
    global tok
    from graphbpe import MolecularGraphTokenizer
    tok = MolecularGraphTokenizer(True, "demodiff_official")
    tok.load(str(VOCAB_DIR / "pretrain-token"))


def work(smi):
    try:
        ids, adj = tok.encode(smi, update_vocab_edge=False)
        return tuple(set(ids))
    except Exception:
        return ()


def main():
    global tok
    init()
    smis = []
    with gzip.open(HERE / "data" / "sources.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            smis.append(json.loads(line)["canonical_smiles"])
            if len(smis) >= N:
                break
    t0 = time.time()
    used = set()
    with Pool(WORKERS, initializer=init) as pool:
        for r in pool.imap_unordered(work, smis, chunksize=64):
            used.update(r)
    print(json.dumps({"n": len(smis), "used_ids": len(used),
                      "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
