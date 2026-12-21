"""Stage-2: generation and evaluation with the trained diffusion checkpoint.

Modes:
  --mode denovo      N samples from pure MASK, decode, report validity etc.
  --mode inpaint     val molecules, keep K tokens, mask rest, regenerate,
                    report fragment retention + validity.

Iterative confidence-based unmasking (GenMol-style), T steps.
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

import torch
import torch.nn.functional as F

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "codec"))
OUT = HERE / "run"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

MAX_LEN = 66

_book = None
_motif_cache = {}


def init_worker():
    global _book
    from decode_api import Book
    _book = Book(str(HERE / "data" / "dictionary.json"))


def motif_query(book, motif_id, chemistry=()):
    """Fragment SMARTS query for a word, cached (from stage0 E3, verified)."""
    key = (str(motif_id), json.dumps(chemistry, sort_keys=True))
    if key in _motif_cache:
        return _motif_cache[key]
    g = dict(book["motifs"][str(motif_id)]["graph"])
    for field, local, value in chemistry:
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


def work_inpaint(args):
    ids, kept = args
    smi = _book.decode(ids)
    if smi is None:
        return None, [False] * len(kept)
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi, [False] * len(kept)
    hits = []
    for w in kept:
        word = _book._raw["entries"][w]
        q = motif_query(_book._raw, word["a"], word.get("chemistry", ()))
        hits.append(bool(q is not None and m.HasSubstructMatch(q)))
    return smi, hits


def work_decode(args):
    ids, = args
    return _book.decode(ids)


def load_all():
    vocab = json.loads((OUT / "vocab.json").read_text())
    specials = {"<pad>", "<mask>", "<bos>", "<eos>"}
    stoi = {k if k in specials else int(k): v for k, v in vocab["stoi"].items()}
    itos = {v: (k if k in specials else int(k)) for k, v in vocab["stoi"].items()}
    seqs = []
    with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            _, ids = json.loads(line)
            seqs.append(ids)
    return stoi, itos, seqs


def build_model(ckpt, device):
    from train import Model
    a = ckpt["args"]
    model = Model(ckpt["vocab"], a["dim"], a["layers"], a["heads"], 0.0, MAX_LEN)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


@torch.no_grad()
def generate(model, stoi, itos, n, device, steps=32, seed=0, fixed=None, lengths=None,
             temperature=1.0, deterministic=False):
    """Confidence-based iterative unmasking (LLaDA-style).

    fixed: (n, MAX_LEN) long tensor of pre-filled tokens (-1 = free), positions
    given here are never re-masked. lengths: optional per-sample lengths (content
    without BOS/EOS) to constrain generation length.
    temperature: sampling temperature for token choice; deterministic=True uses
    greedy argmax instead (mode-collapse-prone).
    """
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.full((n, MAX_LEN), stoi["<mask>"], dtype=torch.long, device=device)
    x[:, 0] = stoi["<bos>"]
    if fixed is not None:
        keepmask = fixed >= 0
        x[keepmask] = fixed[keepmask]
    else:
        keepmask = torch.zeros_like(x, dtype=torch.bool)
    if lengths is not None:
        # positions beyond 1+L are pinned to PAD (invisible)
        ar = torch.arange(MAX_LEN, device=device).unsqueeze(0)
        beyond = ar >= (lengths + 1).unsqueeze(1)
        x[beyond] = stoi["<pad>"]
        keepmask |= beyond
    x[:, -0] = x[:, 0]
    free = (x == stoi["<mask>"])
    total = free.sum(dim=1)
    for t in range(steps):
        free = (x == stoi["<mask>"])
        rem = free.sum(dim=1)
        if rem.max() == 0:
            break
        V = len(stoi)
        pmax = torch.zeros(x.shape, device=device)
        amax = torch.zeros(x.shape, dtype=torch.long, device=device)
        CHUNK = 128  # 30k-vocab logits are ~0.5 GB per 128x66 rows
        for i in range(0, x.size(0), CHUNK):
            logits = model(x[i:i + CHUNK])
            if deterministic:
                probs = logits.softmax(-1)
                pm, am = probs.max(-1)
            else:
                probs = (logits / temperature).softmax(-1)
                am = torch.multinomial(probs.reshape(-1, V), 1).view(x[i:i + CHUNK].shape)
                pm = probs.gather(-1, am.unsqueeze(-1)).squeeze(-1)
            pmax[i:i + CHUNK] = pm
            amax[i:i + CHUNK] = am
            del logits, probs
        pmax = torch.where(free, pmax, torch.zeros_like(pmax))
        # how many to unmask this step
        k = torch.ceil(rem.float() * (1 / (steps - t))).clamp(min=1).long()
        order = pmax.argsort(dim=1, descending=True)
        ranks = order.argsort(dim=1)
        unmask = (ranks < k.unsqueeze(1)) & free
        x[unmask] = amax[unmask]
    x[x == stoi["<mask>"]] = stoi["<pad>"]
    out = []
    for r in range(n):
        row = x[r].tolist()
        toks = []
        for v in row[1:]:
            if v == stoi["<eos>"]:
                break
            if v in (stoi["<pad>"], stoi["<bos>"], stoi["<mask>"]):
                continue
            toks.append(itos[v])
        out.append(toks)
    return out


def metrics(seqs_generated, train_canon, workers):
    with Pool(workers, initializer=init_worker) as pool:
        smiles = pool.map(work_decode, [(s,) for s in seqs_generated], chunksize=32)
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    valid = [s for s in smiles if s is not None]
    canon = []
    for s in valid:
        m = Chem.MolFromSmiles(s)
        if m is not None and "." not in s:
            canon.append(Chem.MolToSmiles(m))
    uniq = len(set(canon))
    novel = sum(1 for c in set(canon) if c not in train_canon)
    return {
        "n": len(seqs_generated),
        "decoded_nonnull": len(valid),
        "valid_single": len(canon),
        "valid_rate": round(len(canon) / len(seqs_generated), 4),
        "unique": uniq,
        "unique_rate": round(uniq / max(len(canon), 1), 4),
        "novel_unique": novel,
        "novel_rate": round(novel / max(uniq, 1), 4),
        "examples": canon[:10],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["denovo", "inpaint"], default="denovo")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--run", default="run")
    args = ap.parse_args()

    global OUT
    OUT = HERE / args.run

    device = "cuda" if torch.cuda.is_available() else "cpu"
    stoi, itos, seqs = load_all()
    ckpt = torch.load(OUT / f"{args.ckpt}.pt", map_location=device, weights_only=False)
    model = build_model(ckpt, device)
    print(f"loaded ckpt step={ckpt['step']} val_ce={ckpt['val_ce']:.4f}", flush=True)

    # val split must match train.py's split
    rng = random.Random(7)
    idx = list(range(len(seqs)))
    rng.shuffle(idx)
    n_val = int(0.02 * len(idx))
    val_rows = [seqs[i] for i in idx[:n_val]]
    train_canon = set()
    import gzip as gz
    # canonical smiles of the full corpus for novelty (approximation: use sources)
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    with gz.open(HERE / "data" / "sources.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            train_canon.add(rec["canonical_smiles"])

    if args.mode == "denovo":
        # sample lengths from the empirical length distribution
        lengths = [len(s) for s in seqs]
        rng2 = random.Random(args.seed)
        lens = torch.tensor([min(lengths[rng2.randrange(len(lengths))], MAX_LEN - 2)
                             for _ in range(args.n)], device=device)
        t0 = time.time()
        gen = generate(model, stoi, itos, args.n, device, steps=args.steps,
                       seed=args.seed, lengths=lens,
                       temperature=args.temperature, deterministic=args.deterministic)
        dt = time.time() - t0
        res = metrics(gen, train_canon, args.workers)
        res["mode"] = "denovo"
        res["gen_seconds"] = round(dt, 1)
        res["sec_per_1k"] = round(dt / args.n * 1000, 1)
    else:
        rng2 = random.Random(args.seed)
        rows = [s for s in val_rows if len(s) >= max(2 * args.k, 4)][:args.n]
        fixed = torch.full((len(rows), MAX_LEN), -1, dtype=torch.long, device=device)
        kept = []
        for r, seq in enumerate(rows):
            keep = rng2.sample(range(len(seq)), args.k)
            kept.append(keep)
            for p in keep:
                fixed[r, 1 + p] = stoi[seq[p]]
        lens = torch.tensor([len(s) for s in rows], device=device)
        t0 = time.time()
        gen = generate(model, stoi, itos, len(rows), device, steps=args.steps,
                       seed=args.seed, fixed=fixed, lengths=lens,
                       temperature=args.temperature, deterministic=args.deterministic)
        dt = time.time() - t0
        kept_words = [[seq[p] for p in keep] for seq, keep in zip(rows, kept)]
        with Pool(args.workers, initializer=init_worker) as pool:
            pairs = pool.map(work_inpaint, list(zip(gen, kept_words)), chunksize=16)
        smiles = [s for s, _ in pairs]
        hits = [h for _, h in pairs]
        canon = []
        for s in smiles:
            if s is None:
                continue
            m = Chem.MolFromSmiles(s)
            if m is not None and "." not in s:
                canon.append(Chem.MolToSmiles(m))
        n_all = sum(1 for h in hits if h and all(h))
        n_any = sum(1 for h in hits if h and any(h))
        n_dec = sum(1 for s in smiles if s is not None)
        res = {
            "mode": f"inpaint_k{args.k}",
            "n": len(rows),
            "decoded_nonnull": n_dec,
            "valid_single": len(canon),
            "valid_rate": round(len(canon) / len(rows), 4),
            "unique": len(set(canon)),
            "unique_rate": round(len(set(canon)) / max(len(canon), 1), 4),
            "novel_unique": sum(1 for c in set(canon) if c not in train_canon),
            "novel_rate": round(sum(1 for c in set(canon) if c not in train_canon) / max(len(set(canon)), 1), 4),
            "retention_all_of_decoded": round(n_all / n_dec, 4) if n_dec else 0.0,
            "retention_all_of_n": round(n_all / len(rows), 4),
            "retention_any_of_decoded": round(n_any / n_dec, 4) if n_dec else 0.0,
            "gen_seconds": round(dt, 1),
            "examples": canon[:10],
        }

    dst = RESULTS / f"{args.mode}_k{args.k if args.mode=='inpaint' else 0}.json"
    dst.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=1))
    print("examples:", *res["examples"][:5], sep="\n  ")


if __name__ == "__main__":
    main()
