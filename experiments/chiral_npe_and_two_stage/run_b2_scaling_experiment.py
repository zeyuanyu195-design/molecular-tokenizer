"""Scaling Law & 4-Scenario Evaluation on `fj01` (RTX 4090 + 23-Core CPU):
Trains `B2-XL (~86.8M = Stage-1 63.68M + Stage-2 23.10M)` — matching official `SAFE-GPT (87M)`
and `NV-GenMol-v2 (89M)` parameter scale — on the exact 714,866 ChEMBL-35 training split,
and evaluates BOTH `B2-Base (15.43M)` and `B2-XL (86.78M)` across all 4 unified scenarios.
"""
from __future__ import annotations

import argparse
import gzip
import heapq
import json
import math
import os
import pickle
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, QED
from sklearn.ensemble import RandomForestRegressor
from torch.utils.data import DataLoader, Dataset

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from batched_inference import batched_plusplus_decode, batched_sample_fragment_sets  # noqa: E402
from codec_ported_safe import assemble_safe_plusplus  # noqa: E402
from models import (  # noqa: E402
    MODEL_PRESETS,
    MaskedSetDiffusion,
    PortPointerAssembler,
    build_mol_port_instance,
    compute_state_and_valid_mask,
    extract_template_port_metadata,
    get_amp_dtype,
    precompute_vocab_port_vectors,
    sequential_plusplus_decode,
)
from oracles_and_mining import clean_template_submol, compute_raw_descriptors, sascorer  # noqa: E402
from run_controlled_2x2_ablation import (  # noqa: E402
    _build_chiral_template_submol,
    tetrahedral_cip_signature,
)


def _tetrahedral_cip_from_smiles(smi: str | None) -> tuple[str, ...] | None:
    if not smi:
        return None
    m = Chem.MolFromSmiles(smi)
    return tetrahedral_cip_signature(m) if m is not None else None


def _strictly_discriminates_enantiomer(mol_gt: Chem.Mol, siso_gt: str, q_sub: Chem.Mol) -> bool:
    if not mol_gt.HasSubstructMatch(q_sub, useChirality=True):
        return False
    flipped = siso_gt.replace("@@", "__TMP__").replace("@", "@@").replace("__TMP__", "@")
    mf = Chem.MolFromSmiles(flipped)
    if mf is not None and mf.HasSubstructMatch(q_sub, useChirality=True):
        return False
    return True
from shared_4scenario_tasks import (  # noqa: E402
    CHIRAL_DRUG_TASKS,
    build_or_load_extended_450_pools,
    compute_intdiv1,
    encode_450_pool_for_safe,
    murcko_scaffold_smiles,
    score_chiral_enantiomer_mpo,
    score_perindopril_mpo,
    wasserstein_1d,
)
from step5_baseline0_and_dual_kinase import DualKinaseEvaluator  # noqa: E402


# ==============================================================================
# Stage-1 & Stage-2 Datasets + bf16 Warmup-Cosine Trainers for `B2-XL (~86.8M)`
# ==============================================================================

class PortedSetDataset(Dataset):
    def __init__(self, items: list[dict[str, Any]], mask_id: int, seed: int = 2026):
        self.items = [r for r in items if 1 <= len(r["tids"]) <= 32]
        self.mask_id = mask_id
        self.seed = seed

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed + idx * 7919 + os.getpid() + int(time.time() * 1000) % 104729)
        tids = list(self.items[idx]["tids"])
        rng.shuffle(tids)
        L = len(tids)
        m_cnt = rng.randint(1, L)
        mask_idxs = set(rng.sample(range(L), m_cnt))
        x_in = [self.mask_id if i in mask_idxs else tids[i] for i in range(L)]
        y_gt = [tids[i] if i in mask_idxs else -100 for i in range(L)]
        noise = np.asarray([[rng.gauss(0, 0.08) for _ in range(8)] for _ in range(L)], dtype=np.float32)
        return x_in, y_gt, m_cnt / float(L), noise


class CollatePortedSet:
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
        for b, (x_in, y_gt, mr, nz) in enumerate(batch):
            L = len(x_in)
            x_t[b, :L] = torch.tensor(x_in, dtype=torch.long)
            y_t[b, :L] = torch.tensor(y_gt, dtype=torch.long)
            pad_t[b, :L] = True
            mr_t[b, 0] = mr
            nz_t[b, :L] = torch.from_numpy(nz)
        return x_t, y_t, pad_t, mr_t, nz_t


class PortTrajectoryDataset(Dataset):
    def __init__(self, items: list[dict[str, Any]], meta: list[dict[str, Any]], seed: int = 42):
        # Only multi-fragment molecules (`len(pairs) >= 1`) with `<= 32` fragments and `<= 64` total open ports
        self.items = [
            r for r in items
            if 2 <= len(r["tids"]) <= 32 and len(r["pairs"]) >= 1 and (2 * len(r["pairs"]) <= 64)
        ]
        self.meta = meta
        self.seed = seed

    def __len__(self) -> int:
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
        fnoise = np.asarray([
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


def _build_warmup_cosine_lambda(total_steps: int, warmup_steps: int, min_ratio: float = 0.05):
    def _lr_fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return _lr_fn


def train_b2_xl_stage1(
    model: MaskedSetDiffusion,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    ckpt_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    num_workers: int = 8,
) -> dict[str, Any]:
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        print(f"[Train B2-XL S1] Loaded existing checkpoint {ckpt_path} (best_val={ck.get('best_val_nll')})", flush=True)
        return {"best_val_nll": ck.get("best_val_nll", 0.0), "wall_seconds": ck.get("wall_seconds", 0.0), "loaded": True}

    col = CollatePortedSet(model.mask_id)
    tr_dl = DataLoader(
        PortedSetDataset(train_items, model.mask_id, seed=2026),
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), collate_fn=col, persistent_workers=(num_workers > 0),
    )
    va_dl = DataLoader(
        PortedSetDataset(val_items[:20000], model.mask_id, seed=9001),
        batch_size=batch_size, shuffle=False, num_workers=max(1, num_workers // 2),
        pin_memory=(device.type == "cuda"), collate_fn=col, persistent_workers=(num_workers > 0),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.98))
    tot_steps = max(1, epochs * len(tr_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _build_warmup_cosine_lambda(tot_steps, len(tr_dl)))

    best_val = float("inf")
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_toks = 0.0, 0
        for x_t, y_t, pad_t, mr_t, nz_t in tr_dl:
            x_t = x_t.to(device, non_blocking=True)
            y_t = y_t.to(device, non_blocking=True)
            pad_t = pad_t.to(device, non_blocking=True)
            mr_t = mr_t.to(device, non_blocking=True)
            nz_t = nz_t.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                logits = model(x_t, pad_t, mr_t, nz_t)
                loss = F.cross_entropy(logits.view(-1, model.vocab_size), y_t.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            nt = int((y_t != -100).sum().item())
            tr_loss += float(loss.item()) * nt
            tr_toks += nt

        model.eval()
        va_loss, va_toks = 0.0, 0
        with torch.no_grad():
            for x_t, y_t, pad_t, mr_t, nz_t in va_dl:
                x_t = x_t.to(device, non_blocking=True)
                y_t = y_t.to(device, non_blocking=True)
                pad_t = pad_t.to(device, non_blocking=True)
                mr_t = mr_t.to(device, non_blocking=True)
                nz_t = nz_t.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                    logits = model(x_t, pad_t, mr_t, nz_t)
                    loss = F.cross_entropy(logits.view(-1, model.vocab_size), y_t.view(-1), ignore_index=-100)
                nt = int((y_t != -100).sum().item())
                va_loss += float(loss.item()) * nt
                va_toks += nt

        tr_m = tr_loss / max(1, tr_toks)
        va_m = va_loss / max(1, va_toks)
        tag = ""
        if va_m < best_val:
            best_val = va_m
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "preset": "xl",
                "state_dict": model.state_dict(),
                "best_val_nll": round(best_val, 5),
                "epoch": ep,
                "wall_seconds": round(time.time() - t0, 2),
            }, ckpt_path)
            tag = " [saved best]"
        print(f"  [B2-XL S1 SetDiff 63.7M] Ep {ep:02d}/{epochs:02d} ({time.time()-t0:.1f}s) | train={tr_m:.4f} | val={va_m:.4f}{tag}", flush=True)

    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return {"best_val_nll": round(best_val, 5), "wall_seconds": round(time.time() - t0, 2)}


def _pointer_row_loss(scores: torch.Tensor, valid_mask: torch.Tensor, target_partner: torch.Tensor) -> tuple[torch.Tensor, int]:
    masked_scores = scores.masked_fill(~valid_mask, -1e9)
    active_rows = target_partner >= 0
    n_act = int(active_rows.sum().item())
    if n_act == 0:
        return scores.sum() * 0.0, 0
    row_logits = masked_scores[active_rows]
    row_targets = target_partner[active_rows]
    return F.cross_entropy(row_logits, row_targets), n_act


def train_b2_xl_stage2(
    model: PortPointerAssembler,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    meta: list[dict[str, Any]],
    ckpt_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    num_workers: int = 8,
) -> dict[str, Any]:
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        print(f"[Train B2-XL S2] Loaded existing checkpoint {ckpt_path} (best_val={ck.get('best_val_loss')})", flush=True)
        return {"best_val_loss": ck.get("best_val_loss", 0.0), "wall_seconds": ck.get("wall_seconds", 0.0), "loaded": True}

    tr_dl = DataLoader(
        PortTrajectoryDataset(train_items, meta, seed=42),
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), collate_fn=collate_port_trajectories, persistent_workers=(num_workers > 0),
    )
    va_dl = DataLoader(
        PortTrajectoryDataset(val_items[:20000], meta, seed=777),
        batch_size=batch_size, shuffle=False, num_workers=max(1, num_workers // 2),
        pin_memory=(device.type == "cuda"), collate_fn=collate_port_trajectories, persistent_workers=(num_workers > 0),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.98))
    tot_steps = max(1, epochs * len(tr_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _build_warmup_cosine_lambda(tot_steps, len(tr_dl)))

    best_val = float("inf")
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_rows = 0.0, 0
        for frag_t, pfeat_t, match_t, noise_t, rel_t, pad_t, valid_t, target_t in tr_dl:
            frag_t = frag_t.to(device, non_blocking=True)
            pfeat_t = pfeat_t.to(device, non_blocking=True)
            match_t = match_t.to(device, non_blocking=True)
            noise_t = noise_t.to(device, non_blocking=True)
            rel_t = rel_t.to(device, non_blocking=True)
            pad_t = pad_t.to(device, non_blocking=True)
            valid_t = valid_t.to(device, non_blocking=True)
            target_t = target_t.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                scores = model(frag_t, pfeat_t, match_t, noise_t, rel_t, pad_t)
                loss, nr = _pointer_row_loss(scores, valid_t, target_t)
            if nr > 0:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tr_loss += float(loss.item()) * nr
                tr_rows += nr
            sched.step()

        model.eval()
        va_loss, va_rows = 0.0, 0
        with torch.no_grad():
            for frag_t, pfeat_t, match_t, noise_t, rel_t, pad_t, valid_t, target_t in va_dl:
                frag_t = frag_t.to(device, non_blocking=True)
                pfeat_t = pfeat_t.to(device, non_blocking=True)
                match_t = match_t.to(device, non_blocking=True)
                noise_t = noise_t.to(device, non_blocking=True)
                rel_t = rel_t.to(device, non_blocking=True)
                pad_t = pad_t.to(device, non_blocking=True)
                valid_t = valid_t.to(device, non_blocking=True)
                target_t = target_t.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                    scores = model(frag_t, pfeat_t, match_t, noise_t, rel_t, pad_t)
                    loss, nr = _pointer_row_loss(scores, valid_t, target_t)
                va_loss += float(loss.item()) * nr
                va_rows += nr

        tr_m = tr_loss / max(1, tr_rows)
        va_m = va_loss / max(1, va_rows)
        tag = ""
        if va_m < best_val:
            best_val = va_m
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "preset": "xl",
                "state_dict": model.state_dict(),
                "best_val_loss": round(best_val, 5),
                "epoch": ep,
                "wall_seconds": round(time.time() - t0, 2),
            }, ckpt_path)
            tag = " [saved best]"
        print(f"  [B2-XL S2 Pointer 23.1M] Ep {ep:02d}/{epochs:02d} ({time.time()-t0:.1f}s) | train={tr_m:.4f} | val={va_m:.4f}{tag}", flush=True)

    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return {"best_val_loss": round(best_val, 5), "wall_seconds": round(time.time() - t0, 2)}


# ==============================================================================
# Unified 4-Scenario Evaluation for Any `B2` Model Pair `(m1, m2)`
# ==============================================================================

def _b2_sample_and_decode(
    m1: MaskedSetDiffusion,
    m2: PortPointerAssembler,
    specs: list[tuple[int, list[int]]],
    meta: list[dict[str, Any]],
    bk_counts: np.ndarray,
    tot_ports: np.ndarray,
    rng: random.Random,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    temp_m1: float = 0.90,
    temp_m2: float = 0.15,
) -> tuple[list[tuple[str | None, str | None, bool]], list[list[int]]]:
    bags = batched_sample_fragment_sets(
        model1=m1, specs=specs, bk_counts=bk_counts, tot_ports=tot_ports,
        rng=rng, device=device, temperature=temp_m1,
        amp_enabled=amp_enabled, amp_dtype=amp_dtype,
    )
    vi = [i for i, bg in enumerate(bags) if bg is not None]
    sfs = batched_plusplus_decode(
        model2=m2, bags=[bags[i] for i in vi], meta=meta,
        rng=rng, device=device, temperature=temp_m2,
        amp_enabled=amp_enabled, amp_dtype=amp_dtype,
    )
    mp_sf = dict(zip(vi, sfs))
    dec = []
    out_bags = []
    for i in range(len(specs)):
        sf = mp_sf.get(i)
        m = Chem.MolFromSmiles(sf) if sf else None
        if m is not None:
            siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
            s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            dec.append((siso, s2d, "." not in siso))
        else:
            dec.append((None, None, False))
        out_bags.append(bags[i] or specs[i][1])
    return dec, out_bags


def evaluate_b2_all_scenarios(
    label: str,
    m1: MaskedSetDiffusion,
    m2: PortPointerAssembler,
    meta: list[dict[str, Any]],
    submols: list[Chem.Mol | None],
    bk_counts: np.ndarray,
    tot_ports: np.ndarray,
    train_splits: list[dict[str, Any]],
    test_splits: list[dict[str, Any]],
    ref_props: dict[str, list[float]],
    train_s2d: set[str],
    pools: dict[str, dict[str, list[dict[str, Any]]]],
    dual_eval: DualKinaseEvaluator,
    vocab_json: list[dict[str, Any]],
    safe_exp_dir: Path,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    seeds: list[int],
    mode: str = "full",
) -> dict[str, Any]:
    emp_lens = [len(r["tids"]) for r in train_splits[:50000] if 2 <= len(r["tids"]) <= 24]
    n_denovo = 64 if mode == "smoke" else 1000
    n_asm = 64 if mode == "smoke" else 1000
    n_inp = 48 if mode == "smoke" else 400
    n_swp = 40 if mode == "smoke" else 300
    b_chiral = 128 if mode == "smoke" else 1280
    c_os = 128 if mode == "smoke" else 1000
    b_cl = 128 if mode == "smoke" else 2560

    out: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 0. Stage-2 Shuffled Assembly (General + Tetrahedral Chiral + Long-Fragment >= 14 Audit!)
    # ------------------------------------------------------------------
    rng_a = random.Random(2026)
    gen_cands = [r for r in test_splits if 2 <= len(r["tids"]) <= 24]
    chi_cands = [r for r in gen_cands if "@" in r["smiles_iso"]]
    long_cands = [r for r in gen_cands if len(r["tids"]) >= 14]
    gen_sub = rng_a.sample(gen_cands, min(n_asm, len(gen_cands)))
    chi_sub = rng_a.sample(chi_cands, min(n_asm, len(chi_cands)))
    long_sub = rng_a.sample(long_cands, min(max(32, n_asm // 2), len(long_cands)))

    def _eval_asm_subset(sub_list: list[dict[str, Any]], seed_base: int) -> dict[str, float]:
        shuf_bags = []
        for idx, rec in enumerate(sub_list):
            bg = list(rec["tids"])
            random.Random(seed_base + idx).shuffle(bg)
            shuf_bags.append(bg)
        # Batched Top-8 sampling (1 greedy + 7 stochastic `T=0.25`)
        all_sfs: list[list[str | None]] = [[] for _ in range(len(sub_list))]
        for k_try in range(8):
            sfs = batched_plusplus_decode(
                model2=m2, bags=shuf_bags, meta=meta,
                rng=random.Random(seed_base + 999 * k_try), device=device,
                temperature=(0.0 if k_try == 0 else 0.25),
                amp_enabled=amp_enabled, amp_dtype=amp_dtype,
            )
            for i, sf in enumerate(sfs):
                all_sfs[i].append(sf)
        s_sing = t1_2d = t8_2d = t1_ch = t8_ch = t1_iso = t8_iso = ch_ret = 0
        for i, rec in enumerate(sub_list):
            gt_2d = rec["smiles_2d"]
            gt_iso = rec["smiles_iso"]
            gt_cip = _tetrahedral_cip_from_smiles(gt_iso)
            h2d = hch = hiso = False
            for k_try, sf in enumerate(all_sfs[i]):
                m = Chem.MolFromSmiles(sf) if sf else None
                if m is None:
                    continue
                siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                if "." in siso:
                    continue
                s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                cip = _tetrahedral_cip_from_smiles(siso)
                if k_try == 0:
                    s_sing += 1
                    if s2d == gt_2d:
                        t1_2d += 1
                        if cip == gt_cip:
                            ch_ret += 1
                    if cip == gt_cip and gt_cip is not None:
                        t1_ch += 1
                    if siso == gt_iso:
                        t1_iso += 1
                if s2d == gt_2d:
                    h2d = True
                if cip == gt_cip and gt_cip is not None:
                    hch = True
                if siso == gt_iso:
                    hiso = True
            if h2d:
                t8_2d += 1
            if hch:
                t8_ch += 1
            if hiso:
                t8_iso += 1
        denom = float(max(1, len(sub_list)))
        return {
            "n_evaluated": len(sub_list),
            "strict_single_component_valid_rate": round(s_sing / denom, 4),
            "top1_2d_exact_rate": round(t1_2d / denom, 4),
            "top8_2d_exact_rate": round(t8_2d / denom, 4),
            "top1_tetrahedral_chiral_exact_rate": round(t1_ch / denom, 4),
            "top8_tetrahedral_chiral_exact_rate": round(t8_ch / denom, 4),
            "top1_full_isomeric_exact_rate": round(t1_iso / denom, 4),
            "top8_full_isomeric_exact_rate": round(t8_iso / denom, 4),
            "stereocenter_retention_given_top1_2d": round(ch_ret / float(max(1, t1_2d)), 4),
        }

    out["stage2_assembly"] = {
        "general_unseen_test": _eval_asm_subset(gen_sub, 5000),
        "tetrahedral_chiral_unseen_test": _eval_asm_subset(chi_sub, 8000),
        "complex_polycyclic_ge14_fragments": _eval_asm_subset(long_sub, 12000),
    }
    print(
        f"[{label} | Assembly] Gen Top1/Top8={out['stage2_assembly']['general_unseen_test']['top1_2d_exact_rate']*100:.1f}%/"
        f"{out['stage2_assembly']['general_unseen_test']['top8_2d_exact_rate']*100:.1f}% | "
        f"Complex(L>=14) Top1/Top8={out['stage2_assembly']['complex_polycyclic_ge14_fragments']['top1_2d_exact_rate']*100:.1f}%/"
        f"{out['stage2_assembly']['complex_polycyclic_ge14_fragments']['top8_2d_exact_rate']*100:.1f}% | "
        f"Chiral Top8={out['stage2_assembly']['tetrahedral_chiral_unseen_test']['top8_tetrahedral_chiral_exact_rate']*100:.1f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Scenario 1: De Novo Generation + Multi-Motif Inpainting (k=1,2,3) + Order-Swap
    # ------------------------------------------------------------------
    dn_runs = []
    for sd in seeds:
        rng_s = random.Random(sd)
        t_dn = time.time()
        specs = [(int(rng_s.choice(emp_lens)), []) for _ in range(n_denovo)]
        dec, _ = _b2_sample_and_decode(m1, m2, specs, meta, bk_counts, tot_ports, rng_s, device, amp_enabled, amp_dtype)
        dt = max(1e-6, time.time() - t_dn)
        n_any = n_str = 0
        s2d_list, mols_v, qeds, sas, mws, logps = [], [], [], [], [], []
        for siso, s2d, is_s in dec:
            if s2d is not None:
                n_any += 1
            if s2d is not None and is_s:
                m = Chem.MolFromSmiles(siso)
                if m is not None:
                    n_str += 1
                    s2d_list.append(s2d)
                    mols_v.append(m)
                    qeds.append(float(QED.qed(m)))
                    sas.append(float(sascorer.calculateScore(m)))
                    mws.append(float(Descriptors.MolWt(m)))
                    logps.append(float(Crippen.MolLogP(m)))
        uniq = set(s2d_list)
        nov = sum(1 for s in uniq if s not in train_s2d) / float(max(1, len(uniq)))
        dn_runs.append({
            "seed": sd,
            "strict_single_component_valid_rate": round(n_str / float(n_denovo), 4),
            "any_component_valid_rate": round(n_any / float(n_denovo), 4),
            "uniqueness_rate": round(len(uniq) / float(max(1, len(s2d_list))), 4),
            "novelty_vs_715k_rate": round(nov, 4),
            "intdiv1": round(compute_intdiv1(mols_v), 4),
            "mean_qed": round(float(np.mean(qeds)) if qeds else 0.0, 4),
            "mean_sa": round(float(np.mean(sas)) if sas else 10.0, 4),
            "w1_qed": round(wasserstein_1d(qeds, ref_props["qed"]), 4),
            "w1_sa": round(wasserstein_1d(sas, ref_props["sa"]), 4),
            "w1_mw": round(wasserstein_1d(mws, ref_props["mw"]), 2),
            "w1_logp": round(wasserstein_1d(logps, ref_props["logp"]), 4),
            "molecules_per_sec": round(n_denovo / dt, 2),
        })
    sc1_dn = {
        f"{k}_mean": round(float(np.mean([r[k] for r in dn_runs])), 4)
        for k in dn_runs[0] if k != "seed"
    }
    sc1_dn.update({
        f"{k}_std": round(float(np.std([r[k] for r in dn_runs])), 4)
        for k in ("strict_single_component_valid_rate", "mean_sa", "w1_mw", "w1_qed")
    })
    sc1_dn["per_seed"] = dn_runs

    # Multi-Motif Inpainting k=1,2,3 + Order-Swap k=2
    rng_i = random.Random(3030)
    inp_pool = []
    for r in test_splits:
        tids = r["tids"]
        if not (5 <= len(tids) <= 22):
            continue
        ma = [t for t in tids if meta[t]["n_heavy"] >= 4 and submols[t] is not None]
        if len(set(ma)) >= 3:
            inp_pool.append((r, list(dict.fromkeys(ma))))
    inp_sub = rng_i.sample(inp_pool, min(n_inp, len(inp_pool)))

    sc1_inp: dict[str, Any] = {}
    for k_keep in (1, 2, 3):
        rng_k = random.Random(4000 + k_keep)
        specs_k, kept_q = [], []
        for rec, uniq_ma in inp_sub:
            kept = rng_k.sample(uniq_ma, k_keep)
            L_tgt = min(24, max(len(rec["tids"]), k_keep + 2))
            specs_k.append((L_tgt, kept))
            kept_q.append([submols[t] for t in kept])
        dec_k, _ = _b2_sample_and_decode(m1, m2, specs_k, meta, bk_counts, tot_ports, rng_k, device, amp_enabled, amp_dtype)
        n_v = n_ret = 0
        for (siso, s2d, is_s), qs in zip(dec_k, kept_q):
            if s2d and is_s:
                m = Chem.MolFromSmiles(siso)
                if m is not None:
                    n_v += 1
                    if all(m.HasSubstructMatch(q) for q in qs if q is not None):
                        n_ret += 1
        sc1_inp[f"k={k_keep}"] = {
            "strict_single_component_valid_rate": round(n_v / float(max(1, len(inp_sub))), 4),
            "co_retention_of_valid_rate": round(n_ret / float(max(1, n_v)), 4),
            "co_retention_overall_rate": round(n_ret / float(max(1, len(inp_sub))), 4),
        }

    swp_sub = inp_sub[:min(n_swp, len(inp_sub))]
    n_rep = 3
    specs_ab, specs_ba, q_pairs = [], [], []
    for rec, uniq_ma in swp_sub:
        a, b = uniq_ma[0], uniq_ma[1]
        Lt = min(24, max(len(rec["tids"]), 4))
        q_pairs.append((submols[a], submols[b]))
        for _ in range(n_rep):
            specs_ab.append((Lt, [a, b]))
            specs_ba.append((Lt, [b, a]))
    dec_ab, _ = _b2_sample_and_decode(m1, m2, specs_ab, meta, bk_counts, tot_ports, random.Random(777), device, amp_enabled, amp_dtype)
    dec_ba, _ = _b2_sample_and_decode(m1, m2, specs_ba, meta, bk_counts, tot_ports, random.Random(777), device, amp_enabled, amp_dtype)
    ab_hits, ba_hits, gaps = [], [], []
    for idx_p, (qa, qb) in enumerate(q_pairs):
        ca = cb = 0
        for r_i in range(n_rep):
            s_ab = dec_ab[idx_p * n_rep + r_i]
            s_ba = dec_ba[idx_p * n_rep + r_i]
            if s_ab[1] and s_ab[2]:
                m = Chem.MolFromSmiles(s_ab[0])
                if m is not None and m.HasSubstructMatch(qa) and m.HasSubstructMatch(qb):
                    ca += 1
            if s_ba[1] and s_ba[2]:
                m = Chem.MolFromSmiles(s_ba[0])
                if m is not None and m.HasSubstructMatch(qa) and m.HasSubstructMatch(qb):
                    cb += 1
        ra, rb = ca / float(n_rep), cb / float(n_rep)
        ab_hits.append(ra)
        ba_hits.append(rb)
        gaps.append(abs(ra - rb))
    sc1_inp["order_swap_k2"] = {
        "order_ab_retention": round(float(np.mean(ab_hits)), 4),
        "order_ba_retention": round(float(np.mean(ba_hits)), 4),
        "mean_abs_pair_retention_gap": round(float(np.mean(gaps)), 4),
    }
    out["scenario1_denovo_and_inpainting"] = {"denovo": sc1_dn, "inpainting": sc1_inp}
    print(
        f"[{label} | Scenario 1] DeNovo Single={sc1_dn['strict_single_component_valid_rate_mean']*100:.2f}% "
        f"SA={sc1_dn['mean_sa_mean']:.2f} W1_MW={sc1_dn['w1_mw_mean']:.1f} | "
        f"Inpaint k=3={sc1_inp['k=3']['co_retention_overall_rate']*100:.1f}% | SwapGap={sc1_inp['order_swap_k2']['mean_abs_pair_retention_gap']*100:.2f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Scenario 2: Stereochemistry Preservation & 2 Chiral Blockbuster Drug MPOs
    # ------------------------------------------------------------------
    chiral_q = [
        _build_chiral_template_submol(m["tsmi"], is_ported=True) if ("@" in m["tsmi"] and m["n_heavy"] >= 4) else None
        for m in meta
    ]
    c4a_pool = []
    for r in test_splits:
        if "@" not in r["smiles_iso"] or not (4 <= len(r["tids"]) <= 22):
            continue
        m_gt = Chem.MolFromSmiles(r["smiles_iso"])
        if m_gt is None:
            continue
        c_ts = [
            t for t in r["tids"]
            if chiral_q[t] is not None and _strictly_discriminates_enantiomer(m_gt, r["smiles_iso"], chiral_q[t])
        ]
        if c_ts:
            c4a_pool.append((r, c_ts[0], chiral_q[c_ts[0]]))
    c4a_sub = random.Random(5150).sample(c4a_pool, min(n_inp, len(c4a_pool)))
    specs_4a = [(min(24, max(len(r["tids"]), 4)), [ct]) for r, ct, _ in c4a_sub]
    dec_4a, _ = _b2_sample_and_decode(m1, m2, specs_4a, meta, bk_counts, tot_ports, random.Random(5150), device, amp_enabled, amp_dtype)
    v_4a = c2d_4a = ciso_4a = 0
    for (siso, s2d, is_s), (_r, _ct, qm) in zip(dec_4a, c4a_sub):
        if s2d and is_s:
            m = Chem.MolFromSmiles(siso)
            if m is not None:
                v_4a += 1
                if m.HasSubstructMatch(qm, useChirality=False):
                    c2d_4a += 1
                    if m.HasSubstructMatch(qm, useChirality=True):
                        ciso_4a += 1
    dn_4a = float(max(1, len(c4a_sub)))
    sc2: dict[str, Any] = {
        "task_2a_chiral_motif_completion": {
            "n_evaluated": len(c4a_sub),
            "strict_single_component_valid_rate": round(v_4a / dn_4a, 4),
            "constitutional_2d_retention_rate": round(c2d_4a / dn_4a, 4),
            "chiral_config_exact_retention_rate": round(ciso_4a / dn_4a, 4),
            "stereocenter_fidelity_given_2d_match": round(ciso_4a / float(max(1, c2d_4a)), 4),
        }
    }

    rings_set = set((safe_exp_dir / "config" / "trained-token.ring").read_text(encoding="utf-8").splitlines()[:300])
    raw_merges = [json.loads(ln) for ln in (safe_exp_dir / "config" / "merges.jsonl").read_text(encoding="utf-8").splitlines()]
    merge_freqs = {rule: int(freq) for _, rule, freq, _ in raw_merges[:2663]}

    for tk in ("r_albuterol_chiral_mpo", "s_escitalopram_chiral_mpo"):
        pd = pools[tk]
        ref_act_iso = Chem.MolToSmiles(Chem.MolFromSmiles(CHIRAL_DRUG_TASKS[tk]["active_smiles"]), canonical=True, isomericSmiles=True)
        demo_iso = {r["smiles_iso"] for sk in ("pos", "med", "neg") for r in pd[sk]} | {ref_act_iso}
        p_enc = encode_450_pool_for_safe(pd, vocab_json, rings_set, merge_freqs)
        # Mine enriched motifs from 450 pool (prioritizing chiral `@` templates!)
        p_recs = [r for r in p_enc if r["split"] == "pos"]
        p_df, a_df = Counter(), Counter()
        for r in p_enc:
            for tid in set(r["tids"]):
                a_df[tid] += 1
        for r in p_recs:
            for tid in set(r["tids"]):
                p_df[tid] += 1
        cands_m = []
        for tid, pc in p_df.items():
            if pc < 2 or not (3 <= meta[tid]["n_heavy"] <= 16 and 1 <= meta[tid]["n_ports"] <= 4):
                continue
            enr = ((pc + 0.5) / (len(p_recs) + 1.0)) / ((a_df[tid] + 1.0) / (len(p_enc) + 2.0))
            boost = 1.5 if "@" in meta[tid]["tsmi"] else 1.0
            cands_m.append((boost * enr * math.log1p(pc), max(1.0, boost * enr), int(tid)))
        cands_m.sort(reverse=True)
        b_ids = [x[2] for x in cands_m[:14]] or [t for t, m in enumerate(meta) if "@" in m["tsmi"] and 1 <= m["n_ports"] <= 3][:14]
        b_ws = [x[1] for x in cands_m[:14]] or [1.0] * len(b_ids)
        prior_bags = [(float(r["score"]), list(r["tids"])) for r in sorted(p_recs, key=lambda z: z["score"], reverse=True)[:24] if len(r["tids"]) >= 2]

        ch_runs = []
        r_sz = 128 if mode == "smoke" else 160
        n_r = max(1, b_chiral // r_sz)
        for sd in seeds:
            rng_s = random.Random(sd)
            seen_iso: dict[str, tuple[float, float, list[int]]] = {}
            elites = list(prior_bags)
            n_att = n_str = 0
            for r_idx in range(n_r):
                cur_n = min(r_sz, b_chiral - n_att)
                specs_c = []
                for _ in range(cur_n):
                    if elites and ((r_idx == 0 and rng_s.random() < 0.45) or (r_idx > 0 and rng_s.random() < 0.80)):
                        _, p_bg = rng_s.choice(elites[:20])
                        k_k = max(1, int(round(len(p_bg) * rng_s.uniform(0.4, 0.7))))
                        kept = rng_s.sample(p_bg, min(len(p_bg), k_k))
                        Ln = min(16, max(4, len(kept) + 2, len(p_bg) + rng_s.choice([-1, 0, 0, 1])))
                        specs_c.append((Ln, kept))
                    else:
                        specs_c.append((rng_s.randint(5, 12), [int(rng_s.choices(b_ids, weights=b_ws, k=1)[0])]))
                dec_c, bags_c = _b2_sample_and_decode(
                    m1, m2, specs_c, meta, bk_counts, tot_ports, rng_s, device, amp_enabled, amp_dtype,
                    temp_m1=(0.85 if r_idx == 0 else 0.80), temp_m2=0.15,
                )
                for (siso, s2d, is_s), bg in zip(dec_c, bags_c):
                    n_att += 1
                    if siso and is_s:
                        m = Chem.MolFromSmiles(siso)
                        if m is not None:
                            n_str += 1
                            if siso not in demo_iso and siso not in seen_iso:
                                sc, pref_act, _, _ = score_chiral_enantiomer_mpo(m, tk)
                                seen_iso[siso] = (sc, pref_act, bg)
                new_el = [(v[0], v[2]) for v in seen_iso.values() if len(v[2]) >= 2]
                elites = sorted(new_el + list(prior_bags), key=lambda x: x[0], reverse=True)[:28]

            ranked = sorted(seen_iso.values(), key=lambda x: x[0], reverse=True)
            top10 = ranked[:10]
            ch_runs.append({
                "seed": sd,
                "top1": round(float(ranked[0][0]) if ranked else 0.0, 4),
                "top10_mean": round(float(np.mean([x[0] for x in top10])) if top10 else 0.0, 4),
                "active_enantiomer_preference_top10": round(float(np.mean([float(x[1]) for x in top10])) if top10 else 0.5, 4),
                "strict_single_component_rate": round(n_str / float(max(1, n_att)), 4),
            })
        sc2[tk] = {
            "top1_mean": round(float(np.mean([r["top1"] for r in ch_runs])), 4),
            "top10_mean": round(float(np.mean([r["top10_mean"] for r in ch_runs])), 4),
            "top10_std": round(float(np.std([r["top10_mean"] for r in ch_runs])), 4),
            "active_enantiomer_preference_mean": round(float(np.mean([r["active_enantiomer_preference_top10"] for r in ch_runs])), 4),
            "strict_single_component_rate_mean": round(float(np.mean([r["strict_single_component_rate"] for r in ch_runs])), 4),
            "per_seed": ch_runs,
        }
        print(
            f"[{label} | Scenario 2 {tk}] Top10={sc2[tk]['top10_mean']:.4f}+/-{sc2[tk]['top10_std']:.4f} "
            f"| ActiveEnantiomerPref={sc2[tk]['active_enantiomer_preference_mean']*100:.1f}%",
            flush=True,
        )
    out["scenario2_stereochemistry"] = sc2

    # ------------------------------------------------------------------
    # Scenario 3 (One-Shot 100-Call) & Scenario 4 (Closed-Loop 2,560-Budget)
    # ------------------------------------------------------------------
    sc3: dict[str, Any] = {}
    sc4: dict[str, Any] = {}
    for task in ("osimertinib_mpo", "perindopril_mpo", "gsk3b_jnk3_mpo"):
        is_dual = (task == "gsk3b_jnk3_mpo")
        pd = pools[task]
        demo_s2d = {r["smiles_2d"] for sk in ("pos", "med", "neg") for r in pd[sk]}
        p_enc450 = encode_450_pool_for_safe(pd, vocab_json, rings_set, merge_freqs)

        p_recs = [r for r in p_enc450 if r["split"] == "pos"]
        p_df, a_df = Counter(), Counter()
        for r in p_enc450:
            for tid in set(r["tids"]):
                a_df[tid] += 1
        for r in p_recs:
            for tid in set(r["tids"]):
                p_df[tid] += 1
        cands_t = []
        for tid, pc in p_df.items():
            if pc < 2 or not (4 <= meta[tid]["n_heavy"] <= 18 and 1 <= meta[tid]["n_ports"] <= 4 and (not is_dual or meta[tid]["n_rings"] >= 1)):
                continue
            enr = ((pc + 0.5) / (max(1, len(p_recs)) + 1.0)) / ((a_df[tid] + 1.0) / (max(1, len(p_enc450)) + 2.0))
            cands_t.append((enr * math.log1p(pc), max(1.0, enr), int(tid)))
        cands_t.sort(reverse=True)
        b_ids = [x[2] for x in cands_t[:14]] or [0]
        b_ws = [x[1] for x in cands_t[:14]] or [1.0]

        X_rf, y_rf = [], []
        for sk in ("pos", "med", "neg"):
            for r in pd[sk]:
                m = Chem.MolFromSmiles(r["smiles_iso"])
                if m is not None:
                    bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
                    arr = np.zeros((2048,), dtype=np.uint8)
                    DataStructs.ConvertToNumpyArray(bv, arr)
                    X_rf.append(arr)
                    y_rf.append(float(r["score"]))
        X_rf_np = np.stack(X_rf, axis=0)
        y_rf_np = np.asarray(y_rf, dtype=np.float32)

        def _score_mols(mlist: list[Chem.Mol]) -> list[dict[str, float]]:
            if not mlist:
                return []
            if is_dual:
                return dual_eval.score_mols_batch(mlist)
            res = []
            if task == "osimertinib_mpo":
                for m in mlist:
                    qv, _, sv, _, _, ov = compute_raw_descriptors(m)
                    res.append({task: ov, "qed": qv, "sa": sv})
            else:
                for m in mlist:
                    pv, qv, sv = score_perindopril_mpo(m)
                    res.append({task: pv, "qed": qv, "sa": sv})
            return res

        # Scenario 3: One-Shot 100-Call (`1,000 -> RF-450 Top-100`)
        os_runs = []
        for sd in seeds:
            rf = RandomForestRegressor(n_estimators=200, random_state=sd, n_jobs=8)
            rf.fit(X_rf_np, y_rf_np)
            rf.n_jobs = 1
            rng_s = random.Random(sd)
            specs_os = [
                (rng_s.randint(5, 14), [int(rng_s.choices(b_ids, weights=b_ws, k=1)[0])])
                for _ in range(c_os)
            ]
            dec_os, _ = _b2_sample_and_decode(m1, m2, specs_os, meta, bk_counts, tot_ports, rng_s, device, amp_enabled, amp_dtype, temp_m1=0.85, temp_m2=0.18)
            uniq_c = {}
            n_str = 0
            for siso, s2d, is_s in dec_os:
                if s2d and is_s:
                    n_str += 1
                    if s2d not in demo_s2d and s2d not in uniq_c:
                        m = Chem.MolFromSmiles(siso)
                        if m is not None:
                            bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
                            arr = np.zeros((2048,), dtype=np.uint8)
                            DataStructs.ConvertToNumpyArray(bv, arr)
                            uniq_c[s2d] = (m, siso, arr)
            cvals = list(uniq_c.values())
            if cvals:
                preds = rf.predict(np.stack([x[2] for x in cvals], axis=0))
                sel = [cvals[i] for i in np.argsort(-preds)[:100]]
                sc_d = _score_mols([x[0] for x in sel])
                scs = sorted([float(d[task]) for d in sc_d], reverse=True)
                qh = sum(1 for d in sc_d if is_dual and d.get("is_quad_hit", 0.0) > 0.5)
            else:
                scs, qh = [0.0], 0
            os_runs.append({
                "seed": sd,
                "top1": round(float(scs[0]), 4),
                "top10_mean": round(float(np.mean(scs[:10])), 4),
                "strict_single_component_rate": round(n_str / float(c_os), 4),
                "quad_hits_in_top100": qh,
            })
        sc3[task] = {
            "top1_mean": round(float(np.mean([r["top1"] for r in os_runs])), 4),
            "top10_mean": round(float(np.mean([r["top10_mean"] for r in os_runs])), 4),
            "top10_std": round(float(np.std([r["top10_mean"] for r in os_runs])), 4),
            "strict_single_component_rate_mean": round(float(np.mean([r["strict_single_component_rate"] for r in os_runs])), 4),
            "quad_hits_in_top100_mean": round(float(np.mean([r["quad_hits_in_top100"] for r in os_runs])), 2),
            "per_seed": os_runs,
        }

        # Scenario 4: Closed-Loop 2,560-Budget (with `k=2` multi-motif pair anchoring + remasking!)
        prior_bags = [(float(r["score"]), list(r["tids"])) for r in sorted(p_recs, key=lambda z: z["score"], reverse=True)[:24] if len(r["tids"]) >= 3]
        cl_runs = []
        r_sz = 128 if mode == "smoke" else 256
        n_r = max(1, b_cl // r_sz)
        for sd in seeds:
            rng_s = random.Random(sd)
            seen_mols: dict[str, dict[str, Any]] = {}
            quad_s2d: dict[str, Chem.Mol] = {}
            elites = list(prior_bags)
            heap10: list[tuple[float, str]] = []
            auc_trace: list[float] = []
            n_att = n_str = 0
            t0_cl = time.time()
            for r_idx in range(n_r):
                cur_n = min(r_sz, b_cl - n_att)
                specs_cl = []
                for _ in range(cur_n):
                    use_el = elites and ((r_idx == 0 and rng_s.random() < 0.45) or (r_idx > 0 and rng_s.random() < 0.80))
                    if use_el:
                        _, p_bg = rng_s.choice(elites[:24])
                        k_k = max(1, int(round(len(p_bg) * rng_s.uniform(0.35, 0.65))))
                        kept = rng_s.sample(p_bg, min(len(p_bg), k_k))
                        Ln = min(16 if is_dual else 18, max(4, len(kept) + 2, len(p_bg) + rng_s.choice([-1, 0, 0, 1])))
                        specs_cl.append((Ln, kept))
                    else:
                        # Unordered k=1..2 privileged motif seeding
                        k_seed = 2 if (len(b_ids) >= 2 and rng_s.random() < 0.5) else 1
                        kept = [int(x) for x in rng_s.choices(b_ids, weights=b_ws, k=k_seed)]
                        specs_cl.append((rng_s.randint(max(5, k_seed + 2), 14), kept))
                dec_cl, bags_cl = _b2_sample_and_decode(
                    m1, m2, specs_cl, meta, bk_counts, tot_ports, rng_s, device, amp_enabled, amp_dtype,
                    temp_m1=(0.85 if r_idx == 0 else 0.80), temp_m2=0.18,
                )
                v_slots, v_mols = [], []
                for i, (siso, s2d, is_s) in enumerate(dec_cl):
                    if s2d and is_s:
                        m = Chem.MolFromSmiles(siso)
                        if m is not None:
                            v_slots.append((i, m, siso, s2d))
                            v_mols.append(m)
                sc_list = _score_mols(v_mols)
                slot_sc = {v_slots[k][0]: (v_slots[k][1], v_slots[k][2], v_slots[k][3], sc_list[k]) for k in range(len(v_slots))}
                for i in range(cur_n):
                    n_att += 1
                    if i in slot_sc:
                        n_str += 1
                        m, siso, s2d, sd_d = slot_sc[i]
                        sc = float(sd_d[task])
                        if s2d not in demo_s2d and s2d not in seen_mols:
                            seen_mols[s2d] = {"score": sc, "sa": float(sd_d["sa"]), "qed": float(sd_d["qed"]), "bag": bags_cl[i]}
                            if is_dual and sd_d.get("is_quad_hit", 0.0) > 0.5:
                                quad_s2d[s2d] = m
                            if len(heap10) < 10:
                                heapq.heappush(heap10, (sc, s2d))
                            elif sc > heap10[0][0]:
                                heapq.heapreplace(heap10, (sc, s2d))
                    auc_trace.append(float(np.mean([x[0] for x in heap10])) if heap10 else 0.25)
                new_el = [(v["score"], v["bag"]) for v in seen_mols.values() if len(v["bag"]) >= 2]
                elites = sorted(new_el + list(prior_bags), key=lambda x: x[0], reverse=True)[:32]

            ranked = sorted(seen_mols.values(), key=lambda x: x["score"], reverse=True)
            t1 = float(ranked[0]["score"]) if ranked else 0.0
            t10 = float(np.mean([x["score"] for x in ranked[:10]])) if ranked else 0.0
            sa10 = float(np.mean([x["sa"] for x in ranked[:10]])) if ranked else 10.0
            scaf_top100 = {murcko_scaffold_smiles(Chem.MolFromSmiles(s), s) for s, _ in sorted(seen_mols.items(), key=lambda kv: kv[1]["score"], reverse=True)[:100]}
            m_set, nm_set = set(), set()
            n_nov_q = 0
            if is_dual:
                for s2d_q, mq in quad_s2d.items():
                    scaf = murcko_scaffold_smiles(mq, s2d_q)
                    m_set.add(scaf)
                    if dual_eval.is_novel_vs_dual_ref(mq):
                        n_nov_q += 1
                        nm_set.add(scaf)
            cl_runs.append({
                "seed": sd,
                "top1": round(t1, 4),
                "top10_mean": round(t10, 4),
                "auc_top10": round(float(np.mean(auc_trace[:b_cl])), 4),
                "mean_sa_top10": round(sa10, 3),
                "strict_single_component_rate": round(n_str / float(max(1, n_att)), 4),
                "unique_scaffolds_in_top100": len(scaf_top100),
                "quad_hit_total": len(quad_s2d),
                "quad_hit_unique_murcko_scaffolds": len(m_set),
                "novel_quad_hit_total_ecfp6_lt_04": n_nov_q,
                "novel_quad_hit_unique_murcko_scaffolds": len(nm_set),
                "wall_seconds": round(time.time() - t0_cl, 2),
            })
        agg_cl = {f"{k}_mean": round(float(np.mean([r[k] for r in cl_runs])), 4) for k in cl_runs[0] if k != "seed"}
        agg_cl["top10_mean_std"] = round(float(np.std([r["top10_mean"] for r in cl_runs])), 4)
        agg_cl["per_seed"] = cl_runs
        sc4[task] = agg_cl
        print(
            f"[{label} | Scenario 3&4 {task}] OneShot Top10={sc3[task]['top10_mean']:.4f} | "
            f"ClosedLoop Top10={agg_cl['top10_mean_mean']:.4f}+/-{agg_cl['top10_mean_std']:.4f} "
            f"(Single={agg_cl['strict_single_component_rate_mean']*100:.1f}%, SA={agg_cl['mean_sa_top10_mean']:.2f})",
            flush=True,
        )

    out["scenario3_oneshot_100calls"] = sc3
    out["scenario4_closedloop_2560budget"] = sc4
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("/root/rivermind-data/mol_exp"))
    ap.add_argument("--mode", choices=["smoke", "full"], default="full")
    ap.add_argument("--epochs-m1", type=int, default=25)
    ap.add_argument("--epochs-m2", type=int, default=22)
    ap.add_argument("--batch-m1", type=int, default=512)
    ap.add_argument("--batch-m2", type=int, default=384)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    root = args.root.resolve()
    out_dir = root / ("b2_scaling_smoke" if args.mode == "smoke" else "b2_scaling_xl")
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_data = root / "safe_data"
    safe_exp = root / "safe_exp"
    bio_dir = root / "bio_oracles"

    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype = get_amp_dtype(device, True)
    print(f"[B2-Scaling] Mode={args.mode} | Device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}, AMP={amp_dtype})", flush=True)

    vocab_json = json.loads((safe_data / "vocab_3k.json").read_text(encoding="utf-8"))
    meta = extract_template_port_metadata(vocab_json)
    submols = [clean_template_submol(m["tsmi"]) for m in meta]
    bk_counts, tot_ports, _, static_feats = precompute_vocab_port_vectors(meta)

    t0 = time.time()
    splits: dict[str, list[dict[str, Any]]] = {}
    for sp in ("valid", "test", "train"):
        with gzip.open(safe_data / f"aligned_{sp}.pkl.gz", "rb") as gz:
            full_sp = pickle.load(gz)
        if args.mode == "smoke":
            splits[sp] = full_sp[:(3000 if sp == "train" else 600)]
        else:
            splits[sp] = full_sp
    print(f"[B2-Scaling] Loaded splits ({len(splits['train']):,} / {len(splits['valid']):,} / {len(splits['test']):,}) in {time.time()-t0:.1f}s", flush=True)

    # Build deterministic extended 450 pools (shared across all scenarios)
    # Note: Always pass FULL `aligned_train` when mode == full so pools match sh01 bit-for-bit!
    pools = build_or_load_extended_450_pools(
        root / "results" / "shared_450_pools.json",
        splits["train"],
        out_dir / "extended_450_pools.json",
    )
    dual_eval = DualKinaseEvaluator(bio_dir / "gsk3_rf.pkl", bio_dir / "jnk3_rf.pkl", bio_dir / "dual_actives.txt")

    # Load `B2-Base (15.43M)`
    ck1_b = torch.load(safe_data / "model1_best.pt", map_location=device, weights_only=True)
    cb1 = MODEL_PRESETS[ck1_b["preset"]]
    m1_base = MaskedSetDiffusion(len(vocab_json), cb1["m1_d"], cb1["m1_heads"], cb1["m1_layers"], static_frag_feats=static_feats).to(device)
    m1_base.load_state_dict(ck1_b["state_dict"])
    m1_base.eval()

    ck2_b = torch.load(safe_data / "model2_best.pt", map_location=device, weights_only=True)
    cb2 = MODEL_PRESETS[ck2_b["preset"]]
    m2_base = PortPointerAssembler(len(vocab_json), cb2["m2_d"], cb2["m2_layers"], cb2["m2_heads"]).to(device)
    m2_base.load_state_dict(ck2_b["state_dict"])
    m2_base.eval()

    # Instantiate `B2-XL (~86.8M)`
    cxl = MODEL_PRESETS["xl"]
    m1_xl = MaskedSetDiffusion(len(vocab_json), cxl["m1_d"], cxl["m1_heads"], cxl["m1_layers"], static_frag_feats=static_feats).to(device)
    m2_xl = PortPointerAssembler(len(vocab_json), cxl["m2_d"], cxl["m2_layers"], cxl["m2_heads"]).to(device)

    p_cnt = lambda m: int(sum(p.numel() for p in m.parameters()))
    param_info = {
        "B2_Base_15M": {"total": p_cnt(m1_base) + p_cnt(m2_base), "stage1": p_cnt(m1_base), "stage2": p_cnt(m2_base)},
        "B2_XL_87M": {"total": p_cnt(m1_xl) + p_cnt(m2_xl), "stage1": p_cnt(m1_xl), "stage2": p_cnt(m2_xl)},
    }
    print(f"[B2-Scaling] Parameter Counts: {json.dumps(param_info)}", flush=True)

    report_path = out_dir / "b2_scaling_report.json"
    report: dict[str, Any] = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.is_file()
        else {"mode": args.mode, "parameters": param_info, "training_xl": {}, "evaluations": {}}
    )
    report["parameters"] = param_info

    def _save():
        tmp = report_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(report_path)

    ep1 = 2 if args.mode == "smoke" else args.epochs_m1
    ep2 = 2 if args.mode == "smoke" else args.epochs_m2
    bm1 = 128 if args.mode == "smoke" else args.batch_m1
    bm2 = 128 if args.mode == "smoke" else args.batch_m2
    nw = 2 if args.mode == "smoke" else min(10, args.workers)
    seeds_use = [101] if args.mode == "smoke" else [101, 202, 303]

    # Reference properties from unseen test set
    ref_sub = random.Random(123).sample(splits["test"], min(3000, len(splits["test"])))
    ref_props: dict[str, list[float]] = {"qed": [], "sa": [], "mw": [], "logp": []}
    for r in ref_sub:
        m = Chem.MolFromSmiles(r["smiles_iso"])
        if m is not None:
            ref_props["qed"].append(float(QED.qed(m)))
            ref_props["sa"].append(float(sascorer.calculateScore(m)))
            ref_props["mw"].append(float(Descriptors.MolWt(m)))
            ref_props["logp"].append(float(Crippen.MolLogP(m)))
    train_s2d = {r["smiles_2d"] for r in splits["train"]}

    # 1. First evaluate `B2-Base (15.43M)` so its complete 4-scenario baseline numbers save immediately!
    if "B2_Base_15M" not in report["evaluations"]:
        report["evaluations"]["B2_Base_15M"] = evaluate_b2_all_scenarios(
            "B2-Base (15.4M)", m1_base, m2_base, meta, submols, bk_counts, tot_ports,
            splits["train"], splits["test"], ref_props, train_s2d, pools, dual_eval,
            vocab_json, safe_exp, device, amp_enabled, amp_dtype, seeds=seeds_use, mode=args.mode,
        )
        _save()

    # 2. Train `B2-XL (~86.8M)` Stage 1 & Stage 2 on identical 714,866 ChEMBL-35 split
    report["training_xl"]["stage1"] = train_b2_xl_stage1(
        m1_xl, splits["train"], splits["valid"], out_dir / "b2_xl_model1_best.pt",
        epochs=ep1, batch_size=bm1, lr=4e-4, device=device,
        amp_enabled=amp_enabled, amp_dtype=amp_dtype, num_workers=nw,
    )
    _save()

    report["training_xl"]["stage2"] = train_b2_xl_stage2(
        m2_xl, splits["train"], splits["valid"], meta, out_dir / "b2_xl_model2_best.pt",
        epochs=ep2, batch_size=bm2, lr=4e-4, device=device,
        amp_enabled=amp_enabled, amp_dtype=amp_dtype, num_workers=nw,
    )
    _save()

    # 3. Evaluate `B2-XL (~86.8M)` on identical 4-scenario benchmarks!
    if "B2_XL_87M" not in report["evaluations"]:
        report["evaluations"]["B2_XL_87M"] = evaluate_b2_all_scenarios(
            "B2-XL (86.8M)", m1_xl, m2_xl, meta, submols, bk_counts, tot_ports,
            splits["train"], splits["test"], ref_props, train_s2d, pools, dual_eval,
            vocab_json, safe_exp, device, amp_enabled, amp_dtype, seeds=seeds_use, mode=args.mode,
        )
        _save()

    print(f"\n[B2-Scaling] ALL COMPLETE! Report saved to {report_path}", flush=True)


if __name__ == "__main__":
    main()
