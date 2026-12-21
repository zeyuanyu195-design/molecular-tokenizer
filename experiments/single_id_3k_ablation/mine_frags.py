"""Mine common fragments from high-scoring molecules (GenMol-style motif mining).

1. decode + score the whole corpus (894k) with an oracle
2. top pct% = "high scorers"
3. token frequency in high scorers vs corpus -> enrichment ratio
4. output: enriched tokens with fragment SMILES, plus cached scores

Usage: python mine_frags.py --oracle qed --pct 1 --workers 64
"""
import argparse
import gzip
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, rdMolDescriptors
from rdkit.Chem.QED import qed as _qed

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "codec"))

_book = None
_oracle = "qed"


def init_worker(oracle):
    global _book, _oracle
    from decode_api import Book
    _book = Book(str(HERE / "data" / "dictionary.json"))
    _oracle = oracle


def score_mol(m):
    if _oracle == "qed":
        return _qed(m)
    if _oracle == "logp":
        return Crippen.MolLogP(m)
    if _oracle == "tpsa":
        return -rdMolDescriptors.CalcTPSA(m)
    raise ValueError(_oracle)


def work(args):
    idx, ids = args
    smi = _book.decode(ids)
    if smi is None:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None or "." in smi:
        return None
    return idx, Chem.MolToSmiles(m), score_mol(m)


def work_frag_smiles(w):
    word = _book._raw["entries"][w]
    g = dict(_book._raw["motifs"][str(word["a"])]["graph"])
    for field, local, value in word.get("chemistry", ()):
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
        if hflag:
            atom.SetNumExplicitHs(int(hflag) - 1)
            atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    for i, j, t in g["edges"]:
        mol.AddBond(int(i), int(j), Chem.BondType.values[int(t)])
    m = mol.GetMol()
    try:
        Chem.SanitizeMol(m)
        return w, Chem.MolToSmiles(m)
    except Exception:
        return w, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", default="qed", choices=["qed", "logp", "tpsa"])
    ap.add_argument("--pct", type=float, default=1.0, help="top percent = high scorers")
    ap.add_argument("--min-count", type=int, default=30,
                    help="min occurrences in the top set to report a fragment")
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()

    seqs = []
    with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            seqs.append(json.loads(line)[1])
    print(f"corpus {len(seqs)}", flush=True)

    t0 = time.time()
    with Pool(args.workers, initializer=init_worker, initargs=(args.oracle,)) as pool:
        scored = [r for r in pool.map(work, enumerate(seqs), chunksize=64) if r]
    print(f"scored {len(scored)} in {time.time()-t0:.0f}s", flush=True)

    scored.sort(key=lambda r: -r[2])
    n_top = max(int(len(scored) * args.pct / 100), 10)
    top = scored[:n_top]
    top_set_idx = {r[0] for r in top}
    glob_tok, top_tok = Counter(), Counter()
    for idx, ids in enumerate(seqs):
        glob_tok.update(ids)
        if idx in top_set_idx:
            top_tok.update(ids)
    top_total = sum(top_tok.values())
    glob_total = sum(glob_tok.values())

    # token -> fragment SMILES (reuse frag_index.json if present)
    fi = HERE / "data" / "frag_index.json"
    tok2smi = {}
    if fi.exists():
        index = json.loads(fi.read_text())
        for smi, ws in index.items():
            for w in ws:
                tok2smi[int(w)] = smi
    else:
        with Pool(args.workers, initializer=init_worker, initargs=(args.oracle,)) as pool:
            all_ids = list(range(len(_load_entries())))
            for w, smi in pool.map(work_frag_smiles, all_ids, chunksize=64):
                if smi:
                    tok2smi[w] = smi

    rows = []
    for tok, tcnt in top_tok.most_common():
        gcnt = glob_tok.get(tok, 0)
        if tcnt < args.min_count or gcnt == 0:
            continue
        enr = (tcnt / top_total) / (gcnt / glob_total)
        rows.append({"token": tok, "frag_smiles": tok2smi.get(tok),
                     "top_count": tcnt, "glob_count": gcnt,
                     "top_freq": round(tcnt / top_total, 5),
                     "enrichment": round(enr, 2)})
        if len(rows) >= 200:
            break
    rows.sort(key=lambda r: -r["enrichment"])

    res = {
        "oracle": args.oracle, "pct": args.pct,
        "scored": len(scored), "n_top": n_top,
        "top_score_mean": sum(r[2] for r in top) / len(top),
        "corpus_score_mean": sum(r[2] for r in scored) / len(scored),
        "fragments": rows,
    }
    dst = HERE / "data" / f"mined_{args.oracle}_top{args.pct:g}pct.json"
    dst.write_text(json.dumps(res, indent=1))
    # cache per-molecule scores of the top set (for seeding / analysis)
    with gzip.open(HERE / "data" / f"topmols_{args.oracle}.jsonl.gz", "wt") as f:
        for idx, canon, sc in top:
            f.write(json.dumps({"i": idx, "canon": canon, "score": round(sc, 4),
                                "ids": seqs[idx]}) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "fragments"}, indent=1))
    print("top-20 enriched fragments:")
    for r in rows[:20]:
        print(f"  enr {r['enrichment']:7.2f}  top {r['top_count']:6d}  "
              f"tok {r['token']:6d}  {r['frag_smiles']}")


def _load_entries():
    raw = json.loads((HERE / "data" / "dictionary.json").read_text())
    return raw["entries"]


if __name__ == "__main__":
    main()
