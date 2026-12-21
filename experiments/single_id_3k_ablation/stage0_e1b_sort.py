"""E1b: quantifies how much connectivity information lives in the token ORDER.

For each real molecule, take its token MULTISET, sort tokens by id (a cheap
canonical order that ignores connectivity), decode, and compare with the source.
High reconstruction => order is (mostly) redundant, decoder can canonicalize.
Low reconstruction => the order itself encodes the connection topology.
"""
import gzip
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "codec"))

_book = None
_targets = {}


def init_worker():
    global _book
    from decode_api import Book
    _book = Book(str(HERE / "data" / "dictionary.json"))


def work(args):
    cid, ids = args
    want = _targets.get(cid)
    got = _book.decode(sorted(ids))
    if got is None or want is None:
        return "decode_fail", None, None
    m = Chem.MolFromSmiles(got)
    if m is None or "." in got:
        return "invalid", None, None
    canon = Chem.MolToSmiles(m)
    nw = Chem.MolFromSmiles(want)
    same = canon == want
    nostereo = canon == (Chem.MolToSmiles(nw, isomericSmiles=False) if nw else None)
    if same:
        return "same", canon, want
    if nostereo:
        return "same_nostereo", canon, want
    # same molecular formula / fragments but different connectivity?
    if nw is not None and rdMolDescriptors.CalcMolFormula(m) == \
            rdMolDescriptors.CalcMolFormula(nw):
        return "same_formula_diff_connect", canon, want
    return "different", canon, want


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 64

    targets = {}
    with gzip.open(HERE / "data" / "sources.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            targets[rec["chembl_id"]] = rec["canonical_smiles"]

    pairs = []
    with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            cid, ids = json.loads(line)
            if cid in targets:
                pairs.append((cid, ids))
            if len(pairs) >= n:
                break

    global _targets
    _targets = dict(targets)
    t0 = time.time()
    with Pool(workers, initializer=init_worker) as pool:
        results = pool.map(work, pairs, chunksize=32)

    counts = {}
    for status, _, _ in results:
        counts[status] = counts.get(status, 0) + 1
    total = len(results)
    res = {
        "experiment": "E1b_sorted_decode",
        "n": total,
        "seconds": round(time.time() - t0, 1),
        "sorted_reconstruction": round(counts.get("same", 0) / total, 4),
        "sorted_reconstruction_nostereo": round(
            (counts.get("same", 0) + counts.get("same_nostereo", 0)) / total, 4),
        "same_formula_diff_connectivity": round(
            counts.get("same_formula_diff_connect", 0) / total, 4),
        "different": round(counts.get("different", 0) / total, 4),
        "decode_fail_or_invalid": round(
            (counts.get("decode_fail", 0) + counts.get("invalid", 0)) / total, 4),
        "counts": counts,
    }
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
