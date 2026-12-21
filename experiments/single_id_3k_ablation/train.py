"""Stage-1: masked discrete diffusion over single-ID sequences (LLaDA/GenMol style).

Sequence: [BOS] t1..tn [EOS] [PAD...], max length 66 (64 content + 2).
Training: sample t ~ U(0,1), mask floor(t*n) content tokens, CE loss on masked
positions only. Bidirectional transformer predicts masked tokens from the rest.

Usage: python train.py [--steps N] [--bs B] [--layers L] [--dim D]
"""
import argparse
import gzip
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
OUT = HERE / "run"
MAX_LEN = 66  # BOS + 64 + EOS
VOCAB_FILE = OUT / "vocab.json"


def load_data():
    seqs = []
    with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            _, ids = json.loads(line)
            seqs.append(ids)
    return seqs


def build_vocab(seqs, out_dir):
    tokens = sorted({t for s in seqs for t in s})
    specials = {"<pad>": 0, "<mask>": 1, "<bos>": 2, "<eos>": 3}
    stoi = dict(specials)
    for t in tokens:
        stoi[t] = len(stoi)
    (out_dir / "vocab.json").write_text(
        json.dumps({"stoi": {str(k): v for k, v in stoi.items()}, "max_len": MAX_LEN}))
    return stoi


class Dataset:
    def __init__(self, seqs, stoi, split="train", seed=7):
        rng = random.Random(seed)
        idx = list(range(len(seqs)))
        rng.shuffle(idx)
        n_val = int(0.02 * len(idx))
        val_idx = set(idx[:n_val])
        self.rows = [seqs[i] for i in idx if (i in val_idx) == (split == "val")]
        self.stoi = stoi

    def __len__(self):
        return len(self.rows)

    def batch(self, i, bs, rng):
        rows = self.rows[i * bs:(i + 1) * bs]
        L = MAX_LEN
        x = torch.zeros(len(rows), L, dtype=torch.long)
        # content mask: 1 where a real (maskable) token sits
        cm = torch.zeros(len(rows), L, dtype=torch.bool)
        for r, seq in enumerate(rows):
            seq = seq[:MAX_LEN - 2]
            x[r, 0] = self.stoi["<bos>"]
            for j, t in enumerate(seq):
                x[r, 1 + j] = self.stoi.get(t, 0)
            x[r, 1 + len(seq)] = self.stoi["<eos>"]
            cm[r, 1:1 + len(seq) + 1] = True
        return x, cm


class Block(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(4 * dim, dim))

    def forward(self, h, pad_mask):
        a, _ = self.attn(self.ln1(h), self.ln1(h), self.ln1(h),
                         key_padding_mask=pad_mask, need_weights=False)
        h = h + a
        h = h + self.mlp(self.ln2(h))
        return h


class Model(nn.Module):
    def __init__(self, vocab, dim, layers, heads, dropout, max_len):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList([Block(dim, heads, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, x):
        pad = x == 0
        h = self.tok(x) + self.pos(torch.arange(x.size(1), device=x.device))
        for b in self.blocks:
            h = b(h, pad)
        return self.head(self.ln(h))


def mask_like(x, cm, rng, device):
    """Mask each row's content tokens with ratio t ~ U(0,1) (at least 1)."""
    x = x.clone()
    target = torch.full_like(x, -100)
    keep = cm
    n = keep.sum(dim=1)
    ratio = torch.rand(x.size(0), device=device)
    mcount = torch.ceil(n.float() * ratio).clamp(min=1).long()
    scores = torch.rand(x.shape, device=device)
    scores = scores * keep
    # pick top-mcount among content positions per row
    order = scores.argsort(dim=1, descending=True)
    ranks = order.argsort(dim=1)
    mmask = (ranks < mcount.unsqueeze(1)) & keep
    target[mmask] = x[mmask]
    x[mmask] = 1  # <mask>
    return x, target


def evaluate(model, ds, stoi, device, bs, rng):
    model.eval()
    tot, seen = 0.0, 0
    with torch.no_grad():
        for i in range(4):
            x, cm = ds.batch(i, bs, rng)
            x, cm = x.to(device), cm.to(device)
            xt, target = mask_like(x, cm, rng, device)
            logits = model(xt)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   target.view(-1), ignore_index=-100, reduction="sum")
            tot += loss.item()
            seen += (target != -100).sum().item()
    model.train()
    return tot / max(seen, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="run")
    args = ap.parse_args()

    global OUT, VOCAB_FILE
    OUT = HERE / args.out
    VOCAB_FILE = OUT / "vocab.json"
    OUT.mkdir(exist_ok=True)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    seqs = load_data()
    if VOCAB_FILE.exists():
        stoi = {int(k) if k.lstrip("-").isdigit() else k: v
                for k, v in json.loads(VOCAB_FILE.read_text())["stoi"].items()}
    else:
        stoi = build_vocab(seqs, OUT)
    print(f"sequences={len(seqs)} vocab={len(stoi)}", flush=True)

    train_ds = Dataset(seqs, stoi, "train")
    val_ds = Dataset(seqs, stoi, "val")
    print(f"train={len(train_ds)} val={len(val_ds)}", flush=True)

    model = Model(len(stoi), args.dim, args.layers, args.heads, 0.1, MAX_LEN).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"params={nparam/1e6:.1f}M device={device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / args.warmup, 0.5 * (1 + math.cos(math.pi * s / args.steps))))

    steps_per_epoch = max(len(train_ds) // args.bs, 1)
    log = open(OUT / "train.log", "a")
    t0 = time.time()
    best_val = float("inf")
    step = 0
    while step < args.steps:
        order = list(range(steps_per_epoch))
        rng.shuffle(order)
        for i in order:
            x, cm = train_ds.batch(i, args.bs, rng)
            x, cm = x.to(device), cm.to(device)
            xt, target = mask_like(x, cm, rng, device)
            logits = model(xt)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   target.view(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 200 == 0:
                el = time.time() - t0
                msg = (f"step {step}/{args.steps} loss {loss.item():.4f} "
                       f"lr {sched.get_last_lr()[0]:.2e} {el:.0f}s")
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()
            if step % 2000 == 0 or step == args.steps:
                vl = evaluate(model, val_ds, stoi, device, args.bs, rng)
                msg = f"val_ce {vl:.4f} at step {step}"
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()
                ck = {"model": model.state_dict(), "args": vars(args),
                      "val_ce": vl, "step": step, "vocab": len(stoi)}
                torch.save(ck, OUT / "last.pt")
                if vl < best_val:
                    best_val = vl
                    torch.save(ck, OUT / "best.pt")
            if step >= args.steps:
                break
    log.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
