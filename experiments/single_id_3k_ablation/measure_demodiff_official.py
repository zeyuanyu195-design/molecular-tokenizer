"""Measure DemoDiff OFFICIAL pretrain-token vocab on the same 894,326 corpus.
Native node-token count per molecule (no edge table).

Usage: python measure_demodiff_official.py [n] [workers]
Writes: D:\\molecule\\server\\results_enc\\demodiff_official.json
"""
import gzip
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(r"D:\molecule\server")
VOCAB_DIR = Path(r"D:\molecule\molecular-handoff-20261129\molecular-tokenizer-20261129-part1\work\demodiff_check\data\tokenizer\vocab3000ring300")
GRAPHBPE_DIR = Path(r"D:\molecule\molecular-handoff-20261129\molecular-tokenizer-20261129-part1\work\demodiff_check\downstream")
PREFIX = str(VOCAB_DIR / "pretrain-token")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 894326
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 12

sys.path.insert(0, str(GRAPHBPE_DIR))

tok = None


def init():
    global tok
    from graphbpe import MolecularGraphTokenizer
    tok = MolecularGraphTokenizer(True, "demodiff_official")
    tok.load(PREFIX)


def work(smi):
    """Official upstream API: tokenizer.encode -> node IDs; count = len(ids)."""
    try:
        ids, adj = tok.encode(smi, update_vocab_edge=False)
        return "ok", len(ids), tuple(set(ids))
    except Exception:
        return "fail", 0, ()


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
    with Pool(WORKERS, initializer=init) as pool:
        results = pool.map(work, smis, chunksize=64)
    dt = time.time() - t0

    okr = sorted(r[1] for r in results if r[0] == "ok")
    fails = len(results) - len(okr)
    used = set()
    for r in results:
        if r[0] == "ok":
            used.update(r[2])

    def pct(q):
        return okr[min(int(q * len(okr)), len(okr) - 1)]

    n = len(okr)
    res = {
        "experiment": "demodiff_official_pretrain_node_tokens",
        "n": len(smis), "ok": n, "fail": fails,
        "seconds": round(dt, 1),
        "tokens_mean": round(sum(okr) / n, 3),
        "tokens_median": pct(0.5),
        "tokens_p90": pct(0.9),
        "tokens_max": okr[-1],
        "vocab_size": len(tok.vocab_node),
        "used_ids": len(used),
    }
    (HERE / "results_enc").mkdir(exist_ok=True)
    (HERE / "results_enc" / "demodiff_official.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
