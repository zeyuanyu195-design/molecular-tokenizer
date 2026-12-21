"""Stage-0 E1: order-insensitivity test.

For a sample of molecules, randomly permute the single-ID sequence, decode,
and check whether the same molecule is recovered. GenMol-style parallel
decoding relies on this property; the fallback is canonical-order + remasking.

Usage: python stage0_e1_permutation.py [n] [workers]
"""
import gzip
import json
import random
import sys
import time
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


def canon(smi):
    if smi is None:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    return Chem.MolToSmiles(m)


def canon_nostereo(smi):
    if smi is None:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def work(args):
    cid, ids, seed = args
    rng = random.Random(seed)
    perm = list(ids)
    rng.shuffle(perm)
    got = _book.decode(perm)
    return cid, ids, perm, got


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    rng = random.Random(20261201)

    pairs = []
    with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
        wanted = set()
        for line in f:
            cid, ids = json.loads(line)
            if len(ids) >= 2 and cid not in wanted:
                wanted.add(cid)
                pairs.append((cid, ids, rng.randrange(1 << 30)))
                if len(pairs) >= n:
                    break
    targets = {}
    with gzip.open(HERE / "data" / "sources.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            targets[rec["chembl_id"]] = rec["canonical_smiles"]

    t0 = time.time()
    with Pool(workers, initializer=init_worker) as pool:
        results = pool.map(work, pairs, chunksize=64)
    dt = time.time() - t0

    same_full = same_nostereo = decode_fail = invalid = 0
    per_length = {}
    examples = []
    for cid, ids, perm, got in results:
        want = targets[cid]
        if got is None:
            decode_fail += 1
            key = "fail"
        else:
            g, w = canon(got), canon(want)
            if g is None or w is None:
                invalid += 1
                key = "invalid"
            elif g == w:
                same_full += 1
                key = "same"
            elif canon_nostereo(g) == canon_nostereo(w):
                same_nostereo += 1
                key = "same_nostereo"
            else:
                key = "diff"
        stats = per_length.setdefault(len(ids), {"total": 0, "same": 0})
        stats["total"] += 1
        if key in ("same", "same_nostereo"):
            stats["same"] += 1
        if key in ("diff", "fail", "invalid") and len(examples) < 20:
            examples.append({"chembl_id": cid, "len": len(ids), "outcome": key,
                             "original_ids": ids, "permuted_ids": perm,
                             "decoded": got, "target": targets[cid]})

    total = len(results)
    out = {
        "experiment": "E1_permutation",
        "n": total,
        "workers": workers,
        "seconds": round(dt, 1),
        "decode_fail": decode_fail,
        "invalid": invalid,
        "same_canonical": same_full,
        "same_nostereo_only": same_nostereo,
        "different": total - same_full - same_nostereo - decode_fail - invalid,
        "same_rate_any": round((same_full + same_nostereo) / total, 4),
        "per_length": {str(k): v for k, v in sorted(per_length.items())},
        "examples": examples,
    }
    dst = HERE / "results" / "e1_permutation.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_length", "examples")}, indent=1))


if __name__ == "__main__":
    main()
