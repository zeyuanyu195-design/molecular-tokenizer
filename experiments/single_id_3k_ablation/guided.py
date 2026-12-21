"""Reward-guided fragment-conditioned generation (PMO-style hill climbing
with the masked diffusion model as the mutator).

Per iteration:
  1. build a population: iter 0 = pure <mask> with fragment tokens pinned at
     random positions; later iterations = elite sequences with a fraction of
     non-fragment tokens re-masked (model-based mutation)
  2. decode + require fragment retention + rdkit single-fragment validity
  3. score with a property oracle, keep global top-K as elites
  4. repeat

Usage:
  python guided.py --smiles "c1ccccc1" --oracle qed
  python guided.py --smiles "O=C(N)c1ccccc1" --oracle logp --iters 12
  python guided.py --tokens 123,456 --oracle qed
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
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, rdMolDescriptors
from rdkit.Chem.QED import qed as _qed

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "codec"))

RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
MAX_LEN = 66

_book = None
_motif_cache = {}
_oracle_name = "qed"


def init_worker(oracle_name="qed"):
    global _book, _oracle_name
    from decode_api import Book
    _book = Book(str(HERE / "data" / "dictionary.json"))
    _oracle_name = oracle_name


def motif_query(book, motif_id, chemistry=()):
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
        if hflag:
            atom.SetNumExplicitHs(int(hflag) - 1)
            atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    for i, j, t in g["edges"]:
        mol.AddBond(int(i), int(j), Chem.BondType.values[int(t)])
    m = mol.GetMol()
    try:
        Chem.SanitizeMol(m)
        query = Chem.MolFromSmarts(Chem.MolToSmiles(m))
    except Exception:
        query = None
    _motif_cache[key] = query
    return query


def oracle_score(m):
    if _oracle_name == "qed":
        return _qed(m)
    if _oracle_name == "logp":
        return Crippen.MolLogP(m)
    if _oracle_name == "tpsa":
        return -rdMolDescriptors.CalcTPSA(m)
    raise ValueError(_oracle_name)


def work_score(args):
    idx, ids, kept = args
    smi = _book.decode(ids)
    if smi is None:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None or "." in smi:
        return None
    for w in kept:
        word = _book._raw["entries"][w]
        q = motif_query(_book._raw, word["a"], word.get("chemistry", ()))
        if q is None or not m.HasSubstructMatch(q):
            return None
    return idx, smi, Chem.MolToSmiles(m), oracle_score(m)


def work_frag(w):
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


def build_index(pool, entry_ids):
    dst = HERE / "data" / "frag_index.json"
    if dst.exists():
        return json.loads(dst.read_text())
    pairs = pool.map(work_frag, entry_ids, chunksize=64)
    index = {}
    for w, smi in pairs:
        if smi:
            index.setdefault(smi, []).append(w)
    dst.write_text(json.dumps(index))
    return index


def lookup_tokens(index, smiles, freqs):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        raise SystemExit(f"invalid fragment SMILES: {smiles}")
    canon = Chem.MolToSmiles(m)
    if canon in index:
        toks = index[canon]
        return canon, [int(t) for t in sorted(toks, key=lambda t: -freqs.get(int(t), 0))]
    q = Chem.MolFromSmarts(canon)
    hits = []
    for smi, toks in index.items():
        fm = Chem.MolFromSmiles(smi)
        if fm is not None and fm.HasSubstructMatch(q):
            hits.append((fm.GetNumAtoms(), smi, [int(t) for t in toks]))
    hits.sort()
    if not hits:
        raise SystemExit(f"fragment not found in vocabulary: {canon}")
    size, smi, toks = hits[0]
    print(f"no exact token for {canon}; using smallest containing fragment "
          f"{smi} ({size} atoms, {len(toks)} token variants)", flush=True)
    return smi, sorted(toks, key=lambda t: -freqs.get(int(t), 0))


@torch.no_grad()
def fill(model, stoi, x, device, steps=32, temperature=1.0):
    """Iteratively unmask every <mask> in x (in place)."""
    mask_id = stoi["<mask>"]
    n = x.size(0)
    for t in range(steps):
        free = x == mask_id
        rem = free.sum(dim=1)
        if rem.max() == 0:
            break
        V = len(stoi)
        pmax = torch.zeros(x.shape, device=device)
        amax = torch.zeros(x.shape, dtype=torch.long, device=device)
        for i in range(0, n, 128):
            logits = model(x[i:i + 128])
            probs = (logits / temperature).softmax(-1)
            am = torch.multinomial(probs.reshape(-1, V), 1).view(x[i:i + 128].shape)
            pm = probs.gather(-1, am.unsqueeze(-1)).squeeze(-1)
            pmax[i:i + 128] = pm
            amax[i:i + 128] = am
            del logits, probs
        pmax = torch.where(free, pmax, torch.zeros_like(pmax))
        k = torch.ceil(rem.float() * (1 / max(steps - t, 1))).clamp(min=1).long()
        order = pmax.argsort(dim=1, descending=True)
        ranks = order.argsort(dim=1)
        unmask = (ranks < k.unsqueeze(1)) & free
        x[unmask] = amax[unmask]
    x[x == mask_id] = stoi["<pad>"]


def rows_to_tokens(x, stoi, itos):
    out = []
    for r in range(x.size(0)):
        toks = []
        for v in x[r].tolist()[1:]:
            if v == stoi["<eos>"]:
                break
            if v in (stoi["<pad>"], stoi["<bos>"], stoi["<mask>"]):
                continue
            toks.append(itos[v])
        out.append(toks)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run2")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--smiles", help="fragment SMILES to condition on")
    ap.add_argument("--tokens", help="raw token ids to condition on (comma-sep)")
    ap.add_argument("--none", action="store_true", help="no fragment conditioning (control)")
    ap.add_argument("--oracle", default="qed", choices=["qed", "logp", "tpsa"])
    ap.add_argument("--pop", type=int, default=256)
    ap.add_argument("--elite", type=int, default=32)
    ap.add_argument("--keep", type=int, default=200, help="global elite pool size")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--remask", type=float, default=0.4)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()

    from train import Model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    run = HERE / args.run
    vocab = json.loads((run / "vocab.json").read_text())
    specials = {"<pad>", "<mask>", "<bos>", "<eos>"}
    stoi = {k if k in specials else int(k): v for k, v in vocab["stoi"].items()}
    itos = {v: (k if k in specials else int(k)) for k, v in vocab["stoi"].items()}
    bos, eos, pad, mask = (stoi["<bos>"], stoi["<eos>"], stoi["<pad>"], stoi["<mask>"])

    ckpt = torch.load(run / f"{args.ckpt}.pt", map_location=device, weights_only=False)
    a = ckpt["args"]
    model = Model(ckpt["vocab"], a["dim"], a["layers"], a["heads"], 0.0, MAX_LEN)
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()
    print(f"model: step={ckpt['step']} val_ce={ckpt['val_ce']:.4f}", flush=True)

    seqs, freqs = [], Counter()
    with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            _, ids = json.loads(line)
            seqs.append(ids)
            freqs.update(ids)
    lengths = [len(s) for s in seqs]

    with Pool(args.workers, initializer=init_worker, initargs=(args.oracle,)) as pool:
        raw = json.loads((HERE / "data" / "dictionary.json").read_text())
        entries = raw["entries"]
        entry_ids = list(range(len(entries))) if isinstance(entries, list) \
            else [int(k) for k in entries.keys()]
        index = build_index(pool, entry_ids)

    if args.none:
        frag_words = []
        print("control: no fragment conditioning", flush=True)
    elif args.tokens:
        frag_words = [int(t) for t in args.tokens.split(",")]
        print("conditioning tokens:", frag_words, flush=True)
    else:
        canon, toks = lookup_tokens(index, args.smiles, freqs)
        frag_words = toks[:1]
        print(f"conditioning fragment: {canon} -> token {frag_words[0]} "
              f"(corpus freq {freqs.get(frag_words[0], 0)})", flush=True)
    nf = len(frag_words)

    pool = Pool(args.workers, initializer=init_worker, initargs=(args.oracle,))
    best = {}  # canon -> [score, smi, seq(list), frag_pos(list)]
    history = []
    t0 = time.time()
    total_gen = 0

    for it in range(args.iters):
        n = args.pop
        x = torch.full((n, MAX_LEN), mask, dtype=torch.long)
        x[:, 0] = bos
        if it == 0 or not best:
            meta = []
            for r in range(n):
                L = max(int(rng.choice(lengths)), nf + 1)
                pos = sorted(rng.sample(range(L), nf))
                for i, p in enumerate(pos):
                    x[r, 1 + p] = stoi.get(frag_words[i], pad)
                ar = torch.arange(MAX_LEN)
                beyond = ar >= (L + 1)
                x[r][beyond] = pad
                meta.append((None, pos, None))
        else:
            ranked = sorted(best.values(), key=lambda z: -z[0])[:args.elite]
            for r in range(n):
                score, smi, seq, pos = ranked[r % len(ranked)]
                L = len(seq)
                for j, tok in enumerate(seq):
                    x[r, 1 + j] = stoi.get(tok, pad)
                if 1 + L < MAX_LEN:
                    x[r, 1 + L] = eos
                ar = torch.arange(MAX_LEN)
                beyond = ar >= (L + 1)
                x[r][beyond] = pad
                free_pos = [j for j in range(L) if j not in set(pos)]
                nmask = int(len(free_pos) * args.remask) if free_pos else 0
                for j in rng.sample(free_pos, nmask):
                    x[r, 1 + j] = mask
                for p in pos:
                    x[r, 1 + p] = stoi.get(seq[p], pad)
                meta.append((seq, pos, None))

        x = x.to(device)
        fill(model, stoi, x, device, steps=args.steps, temperature=args.temperature)
        toks_list = rows_to_tokens(x, stoi, itos)

        jobs, job_meta = [], []
        for i, toks in enumerate(toks_list):
            if not toks:
                continue
            jobs.append((len(jobs), toks, frag_words))
            job_meta.append(i)
        total_gen += len(jobs)
        scored = [r for r in pool.map(work_score, jobs, chunksize=16) if r]
        for idx, smi, canon, sc in scored:
            seq = toks_list[job_meta[idx]]
            fr_pos = [p for p in range(len(seq)) if seq[p] in frag_words]
            if nf and not fr_pos:
                fr_pos = [0]
            entry = [sc, smi, seq, fr_pos]
            if canon not in best or sc > best[canon][0]:
                best[canon] = entry
        if len(best) > args.keep:
            for canon in [k for k, v in sorted(best.items(), key=lambda z: -z[1][0])[args.keep:]]:
                del best[canon]
        bs = max(v[0] for v in best.values())
        history.append({"iter": it, "n_scored": len(scored), "pool": len(best), "best": bs})
        print(f"iter {it}: valid+retained {len(scored)}/{len(jobs)}, "
              f"pool {len(best)}, best {bs:.4f}", flush=True)

    pool.close()
    top = sorted(best.values(), key=lambda z: -z[0])[:10]
    res = {
        "mode": "guided",
        "fragment_smiles": args.smiles,
        "fragment_tokens": frag_words,
        "oracle": args.oracle,
        "iters": args.iters,
        "pop": args.pop,
        "budget_molecules": total_gen,
        "seconds": round(time.time() - t0, 1),
        "best_score": top[0][0],
        "top10_mean": round(sum(v[0] for v in top) / len(top), 4),
        "pool_size": len(best),
        "history": history,
        "top10": [{"score": v[0], "smiles": v[1]} for v in top],
    }
    tag = args.smiles or (("-".join(map(str, frag_words))) if frag_words else "none")
    tag = tag.replace(" ", "")[:40]
    dst = RESULTS / f"guided_{args.oracle}_{tag}.json"
    dst.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("history", "top10")}, indent=1))
    print("top-10:")
    for v in top:
        print(f"  {v[0]:.4f}  {v[1]}")


if __name__ == "__main__":
    main()
