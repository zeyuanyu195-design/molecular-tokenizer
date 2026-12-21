"""Stage-0 E2: random-sequence decode rate.

Sample token sequences from the empirical length and token-frequency
distributions, decode them, and measure how often a valid molecule comes out.
This is the learnability floor for a diffusion model over this encoding.

Usage: python stage0_e2_random.py [n] [workers] [--uniform]
"""
import argparse
import gzip
import json
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "codec"))
BOOK_PATH = str(HERE / "data" / "dictionary.json")

_book = None


def init_worker():
    global _book
    from decode_api import Book
    _book = Book(BOOK_PATH)


def work(args):
    ids, seed = args
    got = _book.decode(ids)
    return ids, got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="?", type=int, default=10000)
    ap.add_argument("workers", nargs="?", type=int, default=64)
    ap.add_argument("--uniform", action="store_true",
                    help="sample tokens uniformly instead of by frequency")
    args = ap.parse_args()

    rng = random.Random(20261202)

    lengths = []
    token_counts = Counter()
    with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            _, ids = json.loads(line)
            lengths.append(len(ids))
            token_counts.update(ids)

    vocab = sorted(token_counts)
    freqs = [token_counts[t] for t in vocab]
    total_tokens = sum(freqs)

    def sample_token():
        if args.uniform:
            return vocab[rng.randrange(len(vocab))]
        r = rng.randrange(total_tokens)
        acc = 0
        for t, c in zip(vocab, freqs):
            acc += c
            if r < acc:
                return t
        return vocab[-1]

    samples = []
    for _ in range(args.n):
        L = lengths[rng.randrange(len(lengths))]
        ids = [sample_token() for _ in range(L)]
        samples.append((ids, rng.randrange(1 << 30)))

    t0 = time.time()
    with Pool(args.workers, initializer=init_worker) as pool:
        results = pool.map(work, samples, chunksize=64)
    dt = time.time() - t0

    ok_rdkit = fail_decode = fail_rdkit = fragments = 0
    examples = []
    for ids, got in results:
        if got is None:
            fail_decode += 1
            outcome = "decode_exception"
        else:
            m = Chem.MolFromSmiles(got)
            if m is None:
                fail_rdkit += 1
                outcome = "rdkit_reject"
            else:
                smi = Chem.MolToSmiles(m)
                frags = smi.split(".")
                if len(frags) > 1:
                    fragments += 1
                    outcome = "multi_fragment"
                else:
                    ok_rdkit += 1
                    outcome = "valid"
        if outcome not in ("valid") and len(examples) < 20:
            examples.append({"ids": ids, "outcome": outcome, "decoded": got})

    total = len(results)
    out = {
        "experiment": "E2_random_decode",
        "uniform": args.uniform,
        "n": total,
        "workers": args.workers,
        "seconds": round(dt, 1),
        "valid_single_molecule": ok_rdkit,
        "valid_rate": round(ok_rdkit / total, 4),
        "multi_fragment_valid": fragments,
        "rdkit_reject": fail_rdkit,
        "decode_exception": fail_decode,
        "vocab_size": len(vocab),
        "distinct_tokens_sampled": len({t for ids, _ in samples for t in ids}),
        "examples": examples,
    }
    dst = HERE / "results" / "e2_random.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=1))


if __name__ == "__main__":
    main()
