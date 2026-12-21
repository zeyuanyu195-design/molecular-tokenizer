"""Step 2: Train & Evaluate Model 2 (Permutation-Equivariant Port-Pairing SAFE Assembler).

Supports:
- Automatic GPU (`cuda`) + Mixed Precision (`bf16`/`fp16` AMP) + multi-worker `DataLoader`.
- Model size presets (`--preset small | base | large`).
- Best validation checkpointing (`model2_best.pt`).
- Unseen test-set evaluation under random fragment shuffling (Validity, Connectedness,
  Edge Accuracy, Top-1 & Top-8 Exact 2D & Isomeric Reconstruction, Tanimoto, 5-Permutation Invariance).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from torch.utils.data import DataLoader, Dataset

from models import (
    MODEL_PRESETS,
    PortPointerAssembler,
    build_mol_port_instance,
    compute_state_and_valid_mask,
    extract_template_port_metadata,
    get_amp_dtype,
    resolve_device,
    sequential_plusplus_decode,
)

RDLogger.DisableLog("rdApp.*")


class PortTrajectoryDataset(Dataset):
    """Samples a random partial-matching step `k ~ Uniform(0, M-1)` on unordered fragments."""
    def __init__(self, items, meta, seed: int = 42):
        self.items = items
        self.meta = meta
        self.seed = seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed + idx * 10007 + os.getpid() + int(time.time() * 1000) % 99991)
        it = self.items[idx]
        tids, frag_ids, port_frag, _pslot, port_bk, port_feats, port_atom_id, flat_pairs = build_mol_port_instance(
            it, self.meta, rng=rng, shuffle_fragments=True
        )
        M = len(flat_pairs)
        k = rng.randint(0, M - 1)
        shuf_edges = list(flat_pairs)
        rng.shuffle(shuf_edges)
        known = shuf_edges[:k]
        rem = shuf_edges[k:]
        matched, rel, valid = compute_state_and_valid_mask(len(tids), port_frag, port_bk, known, port_atom_id=port_atom_id)

        tid_counts = Counter(tids)
        fnoise = np.array([
            [rng.gauss(0, 0.08) for _ in range(8)] if tid_counts[tids[fi]] > 1 else [0.0] * 8
            for fi in range(len(tids))
        ], dtype=np.float32)
        pnoise = fnoise[port_frag]
        return frag_ids, port_feats, matched, pnoise, rel, valid, rem


def collate_port_trajectories(instances):
    B = len(instances)
    max_P = max(len(x[0]) for x in instances)
    frag_t = torch.zeros((B, max_P), dtype=torch.long)
    pfeat_t = torch.zeros((B, max_P, 9), dtype=torch.long)
    match_t = torch.zeros((B, max_P), dtype=torch.long)
    noise_t = torch.zeros((B, max_P, 8), dtype=torch.float32)
    rel_t = torch.zeros((B, max_P, max_P), dtype=torch.long)
    pad_t = torch.zeros((B, max_P), dtype=torch.bool)
    valid_t = torch.zeros((B, max_P, max_P), dtype=torch.bool)
    target_partner = torch.full((B, max_P), -1, dtype=torch.long)

    for b, (frag_ids, port_feats, matched, pnoise, rel, valid, rem) in enumerate(instances):
        P = len(frag_ids)
        frag_t[b, :P] = torch.tensor(frag_ids, dtype=torch.long)
        pfeat_t[b, :P] = torch.tensor(port_feats, dtype=torch.long)
        match_t[b, :P] = torch.tensor(matched, dtype=torch.long)
        noise_t[b, :P] = torch.from_numpy(pnoise)
        rel_t[b, :P, :P] = torch.from_numpy(rel)
        pad_t[b, :P] = True
        valid_t[b, :P, :P] = torch.from_numpy(valid)
        for u, v in rem:
            if valid[u, v]:
                target_partner[b, u] = v
                target_partner[b, v] = u

    return frag_t, pfeat_t, match_t, noise_t, rel_t, pad_t, valid_t, target_partner


def verify_permutation_equivariance(model: PortPointerAssembler, sample_item, meta, device: torch.device) -> float:
    model.eval()
    rng = random.Random(7)
    tids, frag_ids, port_frag, _pslot, port_bk, port_feats, port_atom_id, flat_pairs = build_mol_port_instance(sample_item, meta)
    P = len(frag_ids)
    L = len(tids)
    frag_noise = np.random.RandomState(0).randn(L, 8).astype(np.float32) * 0.08
    matched, rel, _ = compute_state_and_valid_mask(L, port_frag, port_bk, flat_pairs[:1], port_atom_id=port_atom_id)

    with torch.no_grad():
        s1 = model(
            torch.tensor([frag_ids], device=device),
            torch.tensor([port_feats], device=device),
            torch.tensor([matched], device=device),
            torch.from_numpy(frag_noise[port_frag]).unsqueeze(0).to(device),
            torch.from_numpy(rel).unsqueeze(0).to(device),
            torch.ones((1, P), dtype=torch.bool, device=device),
        )[0].cpu().numpy()

        p_order = list(range(P))
        rng.shuffle(p_order)
        rel2 = rel[np.ix_(p_order, p_order)]
        s2 = model(
            torch.tensor([[frag_ids[i] for i in p_order]], device=device),
            torch.tensor([[port_feats[i] for i in p_order]], device=device),
            torch.tensor([[matched[i] for i in p_order]], device=device),
            torch.from_numpy(frag_noise[[port_frag[i] for i in p_order]]).unsqueeze(0).to(device),
            torch.from_numpy(rel2).unsqueeze(0).to(device),
            torch.ones((1, P), dtype=torch.bool, device=device),
        )[0].cpu().numpy()

    return float(np.max(np.abs(s1[np.ix_(p_order, p_order)] - s2)))


@torch.no_grad()
def evaluate_val_loss(model, loader, device, amp_enabled, amp_dtype):
    model.eval()
    tot_loss = 0.0
    tot_acc = 0
    tot_cnt = 0
    for batch in loader:
        frag_t, pfeat_t, match_t, noise_t, rel_t, pad_t, valid_t, target_t = [t.to(device, non_blocking=True) for t in batch]
        with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
            scores = model(frag_t, pfeat_t, match_t, noise_t, rel_t, pad_t)
        masked_scores = scores.masked_fill(~valid_t, -1e9)
        active = target_t >= 0
        if not active.any():
            continue
        logits_flat = masked_scores[active]
        targets_flat = target_t[active]
        loss = F.cross_entropy(logits_flat, targets_flat)
        n = int(active.sum())
        tot_loss += float(loss.item()) * n
        tot_acc += int((logits_flat.argmax(dim=-1) == targets_flat).sum())
        tot_cnt += n
    return tot_loss / max(tot_cnt, 1), tot_acc / max(tot_cnt, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=Path("work_3k_safe"))
    ap.add_argument("--preset", choices=list(MODEL_PRESETS.keys()), default="base")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--max-open-ports", type=int, default=64)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4 if os.name != "nt" else 0)
    ap.add_argument("--eval-test-samples", type=int, default=1000)
    args = ap.parse_args()

    device = resolve_device(args.device)
    amp_enabled, amp_dtype = get_amp_dtype(device, not args.no_amp)
    cfg = MODEL_PRESETS[args.preset]

    vocab_json = json.loads((args.work_dir / "vocab_3k.json").read_text(encoding="utf-8"))
    meta = extract_template_port_metadata(vocab_json)
    with open(args.work_dir / "encoded_train.pkl", "rb") as f:
        raw_train = pickle.load(f)
    with open(args.work_dir / "encoded_valid.pkl", "rb") as f:
        raw_valid = pickle.load(f)
    with open(args.work_dir / "encoded_test.pkl", "rb") as f:
        raw_test = pickle.load(f)

    train_mols = [x for x in raw_train if len(x["pairs"]) >= 1 and sum(meta[t]["n_ports"] for t in x["tids"]) <= args.max_open_ports]
    valid_mols = [x for x in raw_valid if len(x["pairs"]) >= 1 and sum(meta[t]["n_ports"] for t in x["tids"]) <= args.max_open_ports]
    test_mols = [x for x in raw_test if sum(meta[t]["n_ports"] for t in x["tids"]) <= args.max_open_ports]

    model = PortPointerAssembler(
        vocab_size=len(vocab_json),
        d_model=cfg["m2_d"],
        n_layers=cfg["m2_layers"],
        nhead=cfg["m2_heads"],
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    eq_err = verify_permutation_equivariance(model, train_mols[0], meta, device)
    print(f"[Step 2] Device={device} (AMP={amp_enabled}, dtype={amp_dtype}) | Preset={args.preset} ({n_params:,} params) | Equiv err={eq_err:.2e}", flush=True)
    assert eq_err < 1e-4, f"Permutation equivariance broken: {eq_err}"

    train_ds = PortTrajectoryDataset(train_mols, meta, seed=101)
    valid_ds = PortTrajectoryDataset(valid_mols[:min(len(valid_mols), 8000)], meta, seed=202)
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_port_trajectories, pin_memory=pin)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_port_trajectories, pin_memory=pin)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = max(1, args.epochs * len(train_loader))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler(device.type, enabled=(amp_enabled and amp_dtype == torch.float16))

    best_val_loss = float("inf")
    ckpt_path = args.work_dir / "model2_best.pt"
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        tot_acc = 0
        tot_cnt = 0
        for batch in train_loader:
            frag_t, pfeat_t, match_t, noise_t, rel_t, pad_t, valid_t, target_t = [t.to(device, non_blocking=True) for t in batch]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                scores = model(frag_t, pfeat_t, match_t, noise_t, rel_t, pad_t)
            masked_scores = scores.masked_fill(~valid_t, -1e9)
            active = target_t >= 0
            if not active.any():
                continue
            logits_flat = masked_scores[active]
            targets_flat = target_t[active]
            loss = F.cross_entropy(logits_flat, targets_flat)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            n = int(active.sum())
            tot_loss += float(loss.item()) * n
            tot_acc += int((logits_flat.argmax(dim=-1) == targets_flat).sum())
            tot_cnt += n

        val_loss, val_acc = evaluate_val_loss(model, valid_loader, device, amp_enabled, amp_dtype)
        saved_tag = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "preset": args.preset,
                "vocab_size": len(vocab_json),
                "state_dict": model.state_dict(),
                "val_loss": val_loss,
            }, ckpt_path)
            saved_tag = " [saved best]"
        print(f"  Epoch {ep:02d}/{args.epochs} ({time.time()-t0:.1f}s) | train_loss={tot_loss/max(tot_cnt,1):.4f} acc={tot_acc/max(tot_cnt,1)*100:.2f}% | val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}%{saved_tag}", flush=True)

    # Reload best checkpoint and evaluate on unseen shuffled test molecules
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])
    model.eval()

    rng_eval = random.Random(20261205)
    eval_subset = test_mols if len(test_mols) <= args.eval_test_samples else rng_eval.sample(test_mols, args.eval_test_samples)

    n_valid = n_conn = n_top1_2d = n_top1_iso = n_top8_2d = n_top8_iso = 0
    edge_rec_sum = 0.0
    edge_cnt = 0
    tanimotos = []
    showcase = []
    t_eval = time.time()

    for item in eval_subset:
        orig_2d = item["smiles_2d"]
        orig_iso = item["smiles_iso"]
        orig_mol = Chem.MolFromSmiles(orig_iso)
        orig_fp = AllChem.GetMorganFingerprintAsBitVect(orig_mol, 2, nBits=2048)

        tids_shuf, *_rest, gt_flat_shuf = build_mol_port_instance(item, meta, rng=rng_eval, shuffle_fragments=True)
        gt_set = set(gt_flat_shuf)

        safe_pred, pred_flat = sequential_plusplus_decode(model, tids_shuf, meta, rng_eval, device, temperature=0.0)
        pmol = Chem.MolFromSmiles(safe_pred) if safe_pred else None
        hit_2d = hit_iso = False
        pred_iso = None
        if pmol is not None:
            n_valid += 1
            pred_2d = Chem.MolToSmiles(pmol, canonical=True, isomericSmiles=False)
            pred_iso = Chem.MolToSmiles(pmol, canonical=True, isomericSmiles=True)
            if "." not in pred_2d:
                n_conn += 1
            if pred_2d == orig_2d:
                n_top1_2d += 1
                hit_2d = True
            if pred_iso == orig_iso:
                n_top1_iso += 1
                hit_iso = True
            pfp = AllChem.GetMorganFingerprintAsBitVect(pmol, 2, nBits=2048)
            tanimotos.append(DataStructs.TanimotoSimilarity(orig_fp, pfp))
        else:
            tanimotos.append(0.0)

        if len(gt_set) > 0:
            edge_rec_sum += len(gt_set.intersection(set(pred_flat))) / len(gt_set)
            edge_cnt += 1

        hit8_2d, hit8_iso = hit_2d, hit_iso
        if not hit8_iso:
            for _k in range(7):
                sk, _ = sequential_plusplus_decode(model, tids_shuf, meta, rng_eval, device, temperature=0.6)
                mk = Chem.MolFromSmiles(sk) if sk else None
                if mk is not None:
                    if Chem.MolToSmiles(mk, canonical=True, isomericSmiles=False) == orig_2d:
                        hit8_2d = True
                    if Chem.MolToSmiles(mk, canonical=True, isomericSmiles=True) == orig_iso:
                        hit8_iso = True
                        break
        if hit8_2d:
            n_top8_2d += 1
        if hit8_iso:
            n_top8_iso += 1

        if len(showcase) < 8 and len(tids_shuf) >= 4 and pmol is not None:
            showcase.append({
                "cid": item["cid"],
                "num_fragments": len(tids_shuf),
                "ground_truth_smiles": orig_iso,
                "assembled_safe_plusplus": safe_pred,
                "decoded_smiles": pred_iso,
                "exact_isomeric_top1": hit_iso,
                "exact_isomeric_top8": hit8_iso,
            })

    # 5-permutation order-invariance consistency check on 100 test molecules
    n_perm_check = min(100, len(eval_subset))
    n_consistent = 0
    for item in eval_subset[:n_perm_check]:
        outs = set()
        for p_seed in range(5):
            rp = random.Random(50000 + p_seed)
            t_shuf, *_ = build_mol_port_instance(item, meta, rng=rp, shuffle_fragments=True)
            sp, _ = sequential_plusplus_decode(model, t_shuf, meta, random.Random(0), device, temperature=0.0)
            mp_mol = Chem.MolFromSmiles(sp) if sp else None
            outs.add(Chem.MolToSmiles(mp_mol, canonical=True, isomericSmiles=True) if mp_mol else "INVALID")
        if len(outs) == 1:
            n_consistent += 1

    N = max(len(eval_subset), 1)
    report = {
        "preset": args.preset,
        "parameters": n_params,
        "device": str(device),
        "best_val_loss": round(best_val_loss, 5),
        "permutation_equivariance_max_error": eq_err,
        "n_unseen_test_evaluated": len(eval_subset),
        "safe_chemical_validity_rate": round(n_valid / N, 5),
        "single_connected_molecule_rate": round(n_conn / N, 5),
        "edge_pair_accuracy": round(edge_rec_sum / max(edge_cnt, 1), 4),
        "exact_2d_reconstruction_top1_shuffled": round(n_top1_2d / N, 4),
        "exact_isomeric_reconstruction_top1_shuffled": round(n_top1_iso / N, 4),
        "exact_2d_reconstruction_top8_shuffled": round(n_top8_2d / N, 4),
        "exact_isomeric_reconstruction_top8_shuffled": round(n_top8_iso / N, 4),
        "mean_tanimoto_similarity_top1": round(float(np.mean(tanimotos)), 4),
        "five_permutation_consistency_rate": round(n_consistent / max(n_perm_check, 1), 4),
        "eval_wall_seconds": round(time.time() - t_eval, 2),
        "showcase_examples": showcase,
    }
    (args.work_dir / "step2_assembler_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
