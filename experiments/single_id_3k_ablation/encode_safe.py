"""Encode molecules with a SAFE BPE tokenizer (vocab 1880) trained on this corpus.

Phase A: SMILES -> SAFE strings for 200k molecules -> train tokenizer (vocab 1880)
Phase B: encode the full corpus, measure tokens/mol + reconstruction.

Usage: python encode_safe.py [workers]
"""
import gzip
import json
import statistics
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 88
TRAIN_N = 200000
VOCAB = 1880
TOK_PATH = HERE / "results_enc" / "safe_tokenizer.json"

_tok = None


def to_safe(smi):
    try:
        import safe
        return "ok", safe.encode(smi)
    except Exception:
        return "fail", None


def init_tok():
    global _tok
    from safe.tokenizer import SAFETokenizer
    _tok = SAFETokenizer.load(str(TOK_PATH))


def work(smi):
    try:
        import safe
        s = safe.encode(smi)
        ids = _tok.encode(s, ids_only=True)
        dec = _tok.decode(list(ids))
        m = Chem.MolFromSmiles(dec)
        if m is None:
            return "decode_fail", 0, ()
        canon = Chem.MolToSmiles(m)
        m2 = Chem.MolFromSmiles(smi)
        if canon == smi:
            status = "same"
        elif m2 is not None and Chem.MolToSmiles(m, isomericSmiles=False) == \
                Chem.MolToSmiles(m2, isomericSmiles=False):
            status = "same_nostereo"
        else:
            status = "different"
        return status, len(ids), ()
    except Exception:
        return "fail", 0, ()


def main():
    smis = []
    with gzip.open(HERE / "sources.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            smis.append(rec["canonical_smiles"])
            if len(smis) >= TRAIN_N:
                break

    # ---------- Phase A: build SAFE strings + train tokenizer ----------
    if not TOK_PATH.exists():
        t0 = time.time()
        with Pool(WORKERS) as pool:
            pair = pool.map(to_safe, smis, chunksize=64)
        safe_strs = [s for st, s in pair if st == "ok" and s]
        print(f"phase A: {len(safe_strs)}/{len(smis)} SAFE strings in "
              f"{time.time()-t0:.0f}s", flush=True)

        from safe.tokenizer import SAFETokenizer
        tok = SAFETokenizer(trainer_args={"vocab_size": VOCAB})
        tok.train_from_iterator(safe_strs)
        TOK_PATH.parent.mkdir(exist_ok=True)
        tok.save(str(TOK_PATH))
        print(f"tokenizer trained, vocab {len(tok)}, saved", flush=True)
    else:
        print("tokenizer exists, skipping phase A", flush=True)

    # ---------- Phase B: full-corpus encode ----------
    all_smis = []
    with gzip.open(HERE / "sources.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            all_smis.append(json.loads(line)["canonical_smiles"])

    t0 = time.time()
    with Pool(WORKERS, initializer=init_tok) as pool:
        results = pool.map(work, all_smis, chunksize=64)
    dt = time.time() - t0

    counts = Counter(r[0] for r in results)
    lens = [r[1] for r in results if r[0] in ("same", "same_nostereo", "different")]
    ok = sum(counts.get(k, 0) for k in ("same", "same_nostereo", "different"))
    res = {
        "experiment": "brics_safe_1880",
        "n": len(all_smis),
        "seconds": round(dt, 1),
        "ok": ok,
        "fail": counts.get("fail", 0) + counts.get("decode_fail", 0),
        "exact_reconstruction": round(counts.get("same", 0) / max(ok, 1), 4),
        "reconstruction_nostereo": round(
            (counts.get("same", 0) + counts.get("same_nostereo", 0)) / max(ok, 1), 4),
        "tokens_mean": round(statistics.mean(lens), 3) if lens else None,
        "tokens_median": statistics.median(lens) if lens else None,
        "tokens_p90": sorted(lens)[int(len(lens) * 0.9)] if lens else None,
        "tokens_max": max(lens) if lens else None,
    }
    (HERE / "results_enc" / "safe.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
