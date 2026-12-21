"""Step 4B: Property-Conditioned Classifier-Free Guidance (CFG) Fine-Tuning + Guided GenMol Eval.

Warm-starts `CondMaskedSetDiffusion` from `outputs/run_full/model1_best.pt` (zero-initializing the
final layer of `cond_mlp` so initial loss equals the pretrained model's exact NLL), trains with
4D standardized property conditioning `[z_QED, z_pLogP, z_OsimertinibMPO, -z_SA]` and 15% CFG dropout,
and evaluates `cfg_enriched_k1` & `cfg_enriched_pair_k2` under the exact same Oracle budget as Step 4A.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from batched_inference import CondMaskedSetDiffusion
from models import (
    MODEL_PRESETS,
    MaskedSetDiffusion,
    PortPointerAssembler,
    extract_template_port_metadata,
    get_amp_dtype,
    precompute_vocab_port_vectors,
    resolve_device,
)
from oracles_and_mining import (
    TASK_NAMES,
    clean_template_submol,
    mine_privileged_motifs,
    score_training_corpus_cached,
)
from step4_genmol_guided_opt import (
    aggregate_seed_runs,
    run_genmol_evolutionary_search,
)


class CondMaskedSetDataset(Dataset):
    def __init__(self, items: list[dict[str, Any]], cond_matrix: np.ndarray, mask_id: int, cfg_drop: float = 0.15, seed: int = 707):
        assert len(items) == len(cond_matrix)
        self.items = items
        self.cond_matrix = cond_matrix
        self.mask_id = mask_id
        self.cfg_drop = cfg_drop
        self.seed = seed

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed + idx * 6151 + os.getpid() + int(time.time() * 1000) % 99991)
        tids = list(self.items[idx]["tids"])
        rng.shuffle(tids)
        L = len(tids)
        m_cnt = rng.randint(1, L)
        mask_idxs = set(rng.sample(range(L), m_cnt))
        x_in = [self.mask_id if i in mask_idxs else tids[i] for i in range(L)]
        y_gt = [tids[i] if i in mask_idxs else -100 for i in range(L)]
        noise = np.array([[rng.gauss(0, 0.08) for _ in range(8)] for _ in range(L)], dtype=np.float32)
        keep_cond = 0.0 if rng.random() < self.cfg_drop else 1.0
        return x_in, y_gt, m_cnt / float(L), noise, self.cond_matrix[idx], keep_cond


class CollateCondMaskedSet:
    def __init__(self, mask_id: int):
        self.mask_id = mask_id

    def __call__(self, batch):
        B = len(batch)
        max_L = max(len(x[0]) for x in batch)
        x_t = torch.full((B, max_L), self.mask_id, dtype=torch.long)
        y_t = torch.full((B, max_L), -100, dtype=torch.long)
        pad_t = torch.zeros((B, max_L), dtype=torch.bool)
        mr_t = torch.zeros((B, 1), dtype=torch.float32)
        nz_t = torch.zeros((B, max_L, 8), dtype=torch.float32)
        c_t = torch.zeros((B, 4), dtype=torch.float32)
        keep_t = torch.zeros((B,), dtype=torch.float32)
        for b, (x_in, y_gt, mr, nz, cv, kp) in enumerate(batch):
            L = len(x_in)
            x_t[b, :L] = torch.tensor(x_in, dtype=torch.long)
            y_t[b, :L] = torch.tensor(y_gt, dtype=torch.long)
            pad_t[b, :L] = True
            mr_t[b, 0] = mr
            nz_t[b, :L] = torch.from_numpy(nz)
            c_t[b] = torch.from_numpy(cv)
            keep_t[b] = kp
        return x_t, y_t, pad_t, mr_t, nz_t, c_t, keep_t


@torch.no_grad()
def eval_cond_val_nll(model: CondMaskedSetDiffusion, loader, device, amp_enabled, amp_dtype) -> float:
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    for batch in loader:
        x_t, y_t, pad_t, mr_t, nz_t, c_t, _ = [t.to(device, non_blocking=True) for t in batch]
        keep_all = torch.ones((x_t.shape[0],), dtype=torch.float32, device=device)
        with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
            logits = model(x_t, pad_t, mr_t, nz_t, cond_vec=c_t, cond_keep_mask=keep_all)
        loss = F.cross_entropy(logits.view(-1, model.vocab_size), y_t.view(-1), ignore_index=-100)
        n = int((y_t >= 0).sum())
        tot_loss += float(loss.item()) * n
        tot_tok += n
    return tot_loss / max(tot_tok, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=Path("outputs/run_full"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=8, help="Warm-start CFG fine-tuning epochs")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--cfg-scale", type=float, default=1.8, help="Classifier-Free Guidance scale during sampling")
    ap.add_argument("--tasks", nargs="+", default=list(TASK_NAMES), choices=list(TASK_NAMES))
    ap.add_argument("--budget", type=int, default=2560)
    ap.add_argument("--round-size", type=int, default=256)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--max-train-mine", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4 if os.name != "nt" else 0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir or (args.work_dir / "genmol_opt")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    amp_enabled, amp_dtype = get_amp_dtype(device, not args.no_amp)

    vocab_json = json.loads((args.work_dir / "vocab_3k.json").read_text(encoding="utf-8"))
    meta = extract_template_port_metadata(vocab_json)
    submol_cache = [clean_template_submol(m["tsmi"]) for m in meta]
    bk_counts, tot_ports, _, static_feats = precompute_vocab_port_vectors(meta)

    with open(args.work_dir / "encoded_train.pkl", "rb") as f:
        raw_train = pickle.load(f)
    with open(args.work_dir / "encoded_valid.pkl", "rb") as f:
        raw_valid = pickle.load(f)

    train_smiles_2d = {x["smiles_2d"] for x in raw_train}
    train_sub = raw_train[:args.max_train_mine] if args.max_train_mine > 0 else raw_train
    valid_sub = raw_valid[:min(len(raw_valid), 8000 if args.max_train_mine == 0 else 500)]

    train_cache = out_dir / f"train_oracle_scores_{len(train_sub)}.npz"
    oracle_suite, train_scores = score_training_corpus_cached(train_sub, train_cache, workers=args.workers)
    valid_cache = out_dir / f"valid_oracle_scores_{len(valid_sub)}.npz"
    _, valid_scores = score_training_corpus_cached(valid_sub, valid_cache, workers=args.workers)

    # Filter <= 32 fragments & build aligned 4D standardized conditioning matrices
    tr_items, tr_conds = [], []
    for idx, it in enumerate(train_sub):
        if 1 <= len(it["tids"]) <= 32:
            tr_items.append(it)
            tr_conds.append(oracle_suite.make_cond_vector(
                float(train_scores["qed"][idx]),
                float(train_scores["plogp_drug"][idx]),
                float(train_scores["osimertinib_mpo"][idx]),
                float(train_scores["sa"][idx]),
            ))
    va_items, va_conds = [], []
    for idx, it in enumerate(valid_sub):
        if 1 <= len(it["tids"]) <= 32:
            va_items.append(it)
            va_conds.append(oracle_suite.make_cond_vector(
                float(valid_scores["qed"][idx]),
                float(valid_scores["plogp_drug"][idx]),
                float(valid_scores["osimertinib_mpo"][idx]),
                float(valid_scores["sa"][idx]),
            ))

    tr_cond_mat = np.asarray(tr_conds, dtype=np.float32)
    va_cond_mat = np.asarray(va_conds, dtype=np.float32)

    # Warm-start CondMaskedSetDiffusion from model1_best.pt
    ckpt1 = torch.load(args.work_dir / "model1_best.pt", map_location=device, weights_only=True)
    m1_cfg = MODEL_PRESETS[ckpt1["preset"]]
    base_m1 = MaskedSetDiffusion(
        vocab_size=len(vocab_json),
        d_model=m1_cfg["m1_d"],
        nhead=m1_cfg["m1_heads"],
        n_layers=m1_cfg["m1_layers"],
        static_frag_feats=static_feats,
    )
    base_m1.load_state_dict(ckpt1["state_dict"])
    cond_m1 = CondMaskedSetDiffusion(base_m1, cond_dim=4).to(device)

    ckpt2 = torch.load(args.work_dir / "model2_best.pt", map_location=device, weights_only=True)
    m2_cfg = MODEL_PRESETS[ckpt2["preset"]]
    model2 = PortPointerAssembler(
        vocab_size=len(vocab_json),
        d_model=m2_cfg["m2_d"],
        n_layers=m2_cfg["m2_layers"],
        nhead=m2_cfg["m2_heads"],
    ).to(device)
    model2.load_state_dict(ckpt2["state_dict"])
    model2.eval()

    collate_fn = CollateCondMaskedSet(cond_m1.mask_id)
    pin = device.type == "cuda"
    train_loader = DataLoader(
        CondMaskedSetDataset(tr_items, tr_cond_mat, cond_m1.mask_id, cfg_drop=0.15, seed=808),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=pin,
    )
    valid_loader = DataLoader(
        CondMaskedSetDataset(va_items, va_cond_mat, cond_m1.mask_id, cfg_drop=0.0, seed=909),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=pin,
    )

    init_val_nll = eval_cond_val_nll(cond_m1, valid_loader, device, amp_enabled, amp_dtype)
    print(
        f"[Step 4B] Warm-started CondMaskedSetDiffusion ({sum(p.numel() for p in cond_m1.parameters()):,} params) | "
        f"Initial val_NLL={init_val_nll:.4f}",
        flush=True,
    )

    decay_p, nodecay_p = [], []
    for pname, p in cond_m1.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in pname or "emb" in pname or "null_cond" in pname:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 1e-2}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.98),
    )
    total_steps = max(2, args.epochs * len(train_loader))
    warmup_steps = max(1, min(1000, int(total_steps * 0.08)))
    warm_s = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.05, end_factor=1.0, total_iters=warmup_steps)
    cos_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps - warmup_steps), eta_min=args.lr * 0.05)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[warm_s, cos_s], milestones=[warmup_steps])
    scaler = torch.amp.GradScaler(device.type, enabled=(amp_enabled and amp_dtype == torch.float16))

    best_val_nll = init_val_nll
    cfg_ckpt_path = out_dir / "model1_cfg_best.pt"
    torch.save({"preset": ckpt1["preset"], "state_dict": cond_m1.state_dict(), "val_nll": best_val_nll}, cfg_ckpt_path)

    train_curve = []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        cond_m1.train()
        tot_loss = 0.0
        tot_tok = 0
        for batch in train_loader:
            x_t, y_t, pad_t, mr_t, nz_t, c_t, keep_t = [t.to(device, non_blocking=True) for t in batch]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                logits = cond_m1(x_t, pad_t, mr_t, nz_t, cond_vec=c_t, cond_keep_mask=keep_t)
            loss = F.cross_entropy(logits.view(-1, cond_m1.vocab_size), y_t.view(-1), ignore_index=-100)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(cond_m1.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(cond_m1.parameters(), 1.0)
                opt.step()
            sched.step()
            n = int((y_t >= 0).sum())
            tot_loss += float(loss.item()) * n
            tot_tok += n

        tr_nll = tot_loss / max(tot_tok, 1)
        va_nll = eval_cond_val_nll(cond_m1, valid_loader, device, amp_enabled, amp_dtype)
        saved_str = ""
        if va_nll < best_val_nll:
            best_val_nll = va_nll
            torch.save({"preset": ckpt1["preset"], "state_dict": cond_m1.state_dict(), "val_nll": best_val_nll}, cfg_ckpt_path)
            saved_str = " [saved best]"
        train_curve.append({"ep": ep, "train_nll": round(tr_nll, 4), "val_nll": round(va_nll, 4)})
        print(f"  [CFG Epoch {ep:02d}/{args.epochs}] ({time.time()-t0:.1f}s) | train_NLL={tr_nll:.4f} | cond_val_NLL={va_nll:.4f}{saved_str}", flush=True)

    best_cfg_ckpt = torch.load(cfg_ckpt_path, map_location=device, weights_only=True)
    cond_m1.load_state_dict(best_cfg_ckpt["state_dict"])
    cond_m1.eval()

    emp_lengths = [len(x["tids"]) for x in tr_items if 4 <= len(x["tids"]) <= 16] or [6, 8, 10, 12]

    cfg_eval_results = {}
    for task in args.tasks:
        mining_info = mine_privileged_motifs(train_sub, train_scores[task], meta)
        target_c = oracle_suite.target_cond_for_task(task)
        cfg_eval_results[task] = {}
        for base_cond, label in (("enriched_k1", "cfg_enriched_k1"), ("enriched_pair_k2", "cfg_enriched_pair_k2")):
            seed_runs = []
            for sd in args.seeds:
                res = run_genmol_evolutionary_search(
                    task=task,
                    condition=base_cond,
                    seed=sd,
                    budget=args.budget,
                    round_size=args.round_size,
                    model1=cond_m1,
                    model2=model2,
                    meta=meta,
                    submol_cache=submol_cache,
                    bk_counts=bk_counts,
                    tot_ports=tot_ports,
                    emp_lengths=emp_lengths,
                    mining_info=mining_info,
                    oracle_suite=oracle_suite,
                    train_smiles_2d=train_smiles_2d,
                    device=device,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                    cond_vec=target_c,
                    cfg_scale=args.cfg_scale,
                )
                seed_runs.append(res)
                print(
                    f"  [{task} | {label:20s} | seed={sd}] Top1={res['top1']:.4f} | Top10={res['top10_mean']:.4f} | "
                    f"AUC10={res['auc_top10']:.4f} | SA={res['mean_sa_top10']:.2f} | Ret={res['anchor_retention_of_valid_rate']*100:.1f}%",
                    flush=True,
                )
            cfg_eval_results[task][label] = aggregate_seed_runs(seed_runs)

    step4b_report = {
        "mode": "step4b_cfg_conditioned_genmol",
        "cfg_scale": args.cfg_scale,
        "epochs": args.epochs,
        "initial_uncond_val_nll": round(init_val_nll, 4),
        "best_cond_val_nll": round(best_val_nll, 4),
        "train_curve": train_curve,
        "tasks": cfg_eval_results,
    }
    (out_dir / "genmol_step4b_cfg_report.json").write_text(json.dumps(step4b_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Merge Step 4A + Step 4B into a single `genmol_master_summary.json` if Step 4A exists
    s4a_path = out_dir / "genmol_step4a_report.json"
    if s4a_path.is_file():
        s4a = json.loads(s4a_path.read_text(encoding="utf-8"))
        combined = {
            "step4a_zero_shot_evolution": s4a,
            "step4b_cfg_trained_evolution": step4b_report,
        }
        (out_dir / "genmol_master_summary.json").write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Step 4B] Merged Step 4A + Step 4B into {out_dir / 'genmol_master_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
