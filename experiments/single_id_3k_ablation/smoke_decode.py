"""Smoke test: decode a few single-ID sequences and compare to source SMILES."""
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "codec"))

from decode_api import Book

book = Book(HERE / "data" / "dictionary.json")

ids_src = gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8")
smi_src = gzip.open(HERE / "data" / "sources.jsonl.gz", "rt", encoding="utf-8")

n_ok = n_bad = 0
for line_ids, line_smi in zip(ids_src, smi_src):
    if n_ok + n_bad >= 20:
        break
    cid, ids = json.loads(line_ids)
    rec = json.loads(line_smi)
    assert rec["chembl_id"] == cid
    got = book.decode(ids)
    want = rec["canonical_smiles"]
    if got == want:
        n_ok += 1
        print(f"OK   {cid} len={len(ids)} -> {got[:60]}")
    else:
        n_bad += 1
        print(f"DIFF {cid} len={len(ids)}")
        print("  got :", (got or "None")[:100])
        print("  want:", want[:100])

print(f"\n{n_ok} ok, {n_bad} diff")
