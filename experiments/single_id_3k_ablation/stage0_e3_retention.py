"""Stage-0 E3: fragment retention under partial resampling.

Mimics GenMol-style inpainting: keep k positions of a real molecule's single-ID
sequence fixed, replace the rest with frequency-sampled tokens, decode, then
check whether each kept fragment survives as a substructure of the decoded
molecule. This is the direct pre-validation of "generate molecules containing
given fragments".

Usage: python stage0_e3_retention.py [n] [workers] [k]
"""
import gzip
import json
import random
import sys
import time
from collections import Counter
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "codec"))
BOOK_PATH = str(HERE / "data" / "dictionary.json")

_book = None
_motif_cache = {}


def init_worker():
    global _book
    from decode_api import Book
    _book = Book(BOOK_PATH)


def motif_query(book, motif_id, chemistry=()):
    """Fragment SMARTS query for a word, cached.

    Applies the word's chemistry overrides (states/chi/dirs) so the query
    matches what the decoder actually instantiates. The fragment is built as a
    normal sanitized mol (charges from states), serialized to SMILES and
    re-parsed as SMARTS: SMILES-as-SMARTS gives clean atom-type matching
    without the bracket-atom H pitfalls of MolFromSmiles queries.
    """
    key = (str(motif_id), json.dumps(chemistry, sort_keys=True))
    if key in _motif_cache:
        return _motif_cache[key]
    g = dict(book["motifs"][str(motif_id)]["graph"])
    for field, local, value in chemistry:
        if field in ("states", "chi", "dirs"):
            g[field] = list(g[field])
            g[int(local)] = value
        else:
            g[field] = list(g[field])
            g[int(local)] = value
    mol = Chem.RWMol()
    for i, z in enumerate(g["z"]):
        atom = Chem.Atom(int(z))
        state = g.get("states", [[0, 0, 0, 0]] * len(g["z"]))[i] or [0, 0, 0, 0]
        charge, isotope, radical, hflag = (list(state) + [0, 0, 0, 0])[:4]
        if isotope:
            atom.SetIsotope(int(isotope))
        if charge:
            atom.SetFormalCharge(int(charge))
        if radical:
            atom.SetNumRadicalElectrons(int(radical))
        if hflag:
            atom.SetNumExplicitHs(int(hflag) - 1)
            atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    for i, j, t in g["edges"]:
        mol.AddBond(int(i), int(j), Chem.BondType.values[int(t)])
    m = mol.GetMol()
    try:
        Chem.SanitizeMol(m)
        smi = Chem.MolToSmiles(m)
        query = Chem.MolFromSmarts(smi)
    except Exception:
        query = None
    _motif_cache[key] = query
    return query


def work(args):
    cid, ids, k, seed, vocab, freqs, total = args
    rng = random.Random(seed)
    keep = sorted(rng.sample(range(len(ids)), k))
    resampled = list(ids)

    def sample_token():
        r = rng.randrange(total)
        acc = 0
        for t, c in zip(vocab, freqs):
            acc += c
            if r < acc:
                return t
        return vocab[-1]

    for pos in range(len(ids)):
        if pos not in set(keep):
            resampled[pos] = sample_token()
    got = _book.decode(resampled)
    if got is None:
        return cid, keep, resampled, None, None, []
    m = Chem.MolFromSmiles(got)
    if m is None:
        return cid, keep, resampled, got, None, []
    hits = []
    for pos in keep:
        word = _book._raw["entries"][resampled[pos]]
        query = motif_query(_book._raw, word["a"], word.get("chemistry", ()))
        ok = query is not None and m.HasSubstructMatch(query)
        hits.append(bool(ok))
    return cid, keep, resampled, got, Chem.MolToSmiles(m), hits


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    rng = random.Random(20261203)

    token_counts = Counter()
    seqs = []
    with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            cid, ids = json.loads(line)
            if len(ids) >= max(2 * k, 4):
                seqs.append((cid, ids))
            token_counts.update(ids)
    rng.shuffle(seqs)
    seqs = seqs[:n]
    vocab = sorted(token_counts)
    freqs = [token_counts[t] for t in vocab]
    total = sum(freqs)

    jobs = [(cid, ids, k, rng.randrange(1 << 30), vocab, freqs, total) for cid, ids in seqs]

    t0 = time.time()
    with Pool(workers, initializer=init_worker) as pool:
        results = pool.map(work, jobs, chunksize=16)
    dt = time.time() - t0

    n_jobs = len(results)
    decoded_ok = rdkit_ok = 0
    all_kept = any_kept = 0
    per_outcome = Counter()
    examples = []
    for cid, keep, resampled, got, canon_smi, hits in results:
        if got is None:
            per_outcome["decode_exception"] += 1
            continue
        decoded_ok += 1
        if canon_smi is None:
            per_outcome["rdkit_reject"] += 1
            continue
        rdkit_ok += 1
        if all(hits):
            all_kept += 1
        if any(hits):
            any_kept += 1
        if not all(hits) and len(examples) < 10:
            examples.append({"chembl_id": cid, "keep_positions": keep,
                             "resampled_ids": resampled, "decoded": got,
                             "per_kept_fragment_hit": hits})

    out = {
        "experiment": "E3_retention",
        "n": n_jobs,
        "k": k,
        "workers": workers,
        "seconds": round(dt, 1),
        "decoded": decoded_ok,
        "rdkit_valid": rdkit_ok,
        "all_fragments_retained": all_kept,
        "any_fragment_retained": any_kept,
        "all_retained_rate": round(all_kept / n_jobs, 4) if n_jobs else 0,
        "outcomes": dict(per_outcome),
        "examples": examples,
    }
    dst = HERE / "results" / "e3_retention.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=1))


if __name__ == "__main__":
    main()
