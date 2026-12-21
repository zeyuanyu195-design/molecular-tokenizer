"""Ours-at-3k: coarse the single-ID vocabulary to bare motif IDs (DemoDiff-
matched information content) and measure reconstruction loss.

Mapping: token id -> its entry's motif id 'a'; representative = most frequent
entry id among entries sharing that 'a'. Decode mapped sequences with the
unmodified codec and compare with source canonical SMILES.

Usage: python ours3k.py [n_molecules] [workers]
"""
import gzip
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "codec"))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300000
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 16

_book = None
_rep = {}       # motif id -> representative entry id
_a_of = {}      # entry id -> motif id


def init_worker(rep, a_of):
    global _book, _rep, _a_of
    from decode_api import Book
    _book = Book(str(HERE / "data" / "dictionary.json"))
    _rep, _a_of = rep, a_of


def work(args):
    idx, ids, want = args
    mapped = [_rep[_a_of[t]] for t in ids]
    changed = mapped != ids
    got = _book.decode(mapped)
    if got is None:
        return idx, changed, "decode_fail", None
    m = Chem.MolFromSmiles(got)
    if m is None or "." in got:
        return idx, changed, "invalid", None
    canon = Chem.MolToSmiles(m)
    if canon == want:
        return idx, changed, "same", canon
    m2 = Chem.MolFromSmiles(want)
    if m2 is not None and Chem.MolToSmiles(m, isomericSmiles=False) == \
            Chem.MolToSmiles(m2, isomericSmiles=False):
        return idx, changed, "same_nostereo", canon
    return idx, changed, "different", canon


def main():
    raw = json.loads((HERE / "data" / "dictionary.json").read_text())
    entries = raw["entries"]
    # entry id -> motif id
    a_of = {i: e["a"] for i, e in enumerate(entries)} \
        if isinstance(entries, list) else \
        {int(k): e["a"] for k, e in entries.items()}

    seqs = []
    with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            seqs.append(json.loads(line)[1])

    # entry frequencies -> representative entry per motif id
    freq = Counter()
    for s in seqs:
        freq.update(s)
    best = {}
    for t, c in freq.items():
        a = a_of.get(t)
        if a is None:
            continue
        if a not in best or c > freq[best[a]]:
            best[a] = t
    rep = {a: t for a, t in best.items()}
    vocab_size = len(rep)
    # how many entry ids collapse
    print(f"entries {len(a_of)} -> motif-id vocab {vocab_size}", flush=True)

    n = min(N, len(seqs))
    jobs = []
    want_smis = {}
    with gzip.open(HERE / "data" / "sources.jsonl.gz", "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            rec = json.loads(line)
            want_smis[i] = rec["canonical_smiles"]
    for i in range(n):
        jobs.append((i, seqs[i], want_smis[i]))

    t0 = time.time()
    with Pool(WORKERS, initializer=init_worker, initargs=(rep, a_of)) as pool:
        results = pool.map(work, jobs, chunksize=64)
    dt = time.time() - t0

    counts = Counter(r[2] for r in results)
    changed = [r for r in results if r[1]]
    unchanged = [r for r in results if not r[1]]

    def rate(sub):
        same = sum(1 for r in sub if r[2] == "same")
        return round(same / max(len(sub), 1), 4)

    ok = sum(1 for r in results if r[2] in ("same", "same_nostereo"))
    lens = [len(s) for s in seqs[:n]]
    res = {
        "experiment": "ours_3k_coarse",
        "n": n,
        "seconds": round(dt, 1),
        "vocab_size": vocab_size,
        "entries_collapsed": len(a_of) - vocab_size,
        "molecules_token_mapping_changed": round(len(changed) / n, 4),
        "exact_reconstruction_all": rate(results),
        "reconstruction_nostereo_all": round(
            ok / max(n, 1), 4),
        "exact_reconstruction_unaffected": rate(unchanged),
        "exact_reconstruction_affected": rate(changed),
        "decode_fail_or_invalid": round(
            (counts.get("decode_fail", 0) + counts.get("invalid", 0)) / max(n, 1), 4),
        "tokens_mean": round(statistics.mean(lens), 3),
    }
    (HERE / "results_enc").mkdir(exist_ok=True)
    (HERE / "results_enc" / "ours3k.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
