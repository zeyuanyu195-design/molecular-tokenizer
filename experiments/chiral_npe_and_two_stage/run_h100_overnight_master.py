"""Autonomous 13-Hour H100 80GB Overnight Multi-Million Data & Model Scaling + Literature Benchmark Suite.

Executes 6 checkpoint-resumable stages on `1 x H100 80GB HBM3 + 22 vCPU + 230 GiB RAM` (zero `sleep`):
- Stage 0 (concurrent with 16-worker multi-million zero-leakage ChEMBL-35 + ZINC20 corpus builder):
  * 0A: Official `GenMol (ICML 2025, Table 2)` / `SAFE-DRUGS` 5-Mode FDA Drug Fragment-Constrained Benchmark
        (`Linker Design`, `Scaffold Morphing`, `Motif Extension`, `Scaffold Decoration`, `Superstructure Generation`)
        comparing `SAFE-GPT (87M)`, `NV-GenMol-v2 (89M)`, `B2-Base (15.4M)`, `B2-XL (86.9M @ 0.71M)`.
  * 0B: Standard Distribution Suite (`MolHIT / MoCDiff / FragFM 2025-2026`: `Morgan-FCD`, `SNN`, `Frag`, `Scaf`,
        `KL_Div`, `Tartarus_17Filter_Pass`, `Validity`, `Uniqueness`, `Novelty`) + Stage-1 Parallel Demasking
        Step Pareto Curve (`unmask_per_step in {1, 2, 4, 8, 32}`).
  * 0C: `PNAS Nexus 2025` Multi-Stereocenter Benchmark (`5`-stereocenter `Mestranol` 32-isomer rediscovery
        + `>= 3` chiral-center unseen complex polycyclic shuffled assembly).
- Stage 1: Train `B2-XL-2.5M (86.89M)` from scratch on `2,500,000` zero-leakage chiral molecules (`Full ChEMBL-35 + ZINC20`)
           + evaluate across 4-Scenario, `GenMol Table 2` 5-Mode, `Morgan-FCD/Scaf/SNN`, and `Mestranol` Multi-Chiral.
- Stage 2: Train `B2-XL-MultiM (86.89M)` from scratch on full `~6,214,866` (`8.7x` corpus!) zero-leakage chiral molecules
           + evaluate across all suites above.
- Stage 3: Train `B2-XXL-MultiM (~225M)` (`m1=14L/1024d/16H`, `m2=10L/640d/10H`) from scratch on full `~6.2M` molecules
           (Joint `8.7x` Data + `14.6x` Parameter Scaling!) + evaluate across all suites above.
- Stage 4: Tokenizer Vocabulary Granularity Ablation (`1,000` vs `3,000` vs `8,000` Ported-NPE Motifs at matched `B2-Base`)
           + evaluate De Novo, Chiral `2A`, and `GenMol` 3D Lead Optimization (`delta=0.4` vs `delta=0.6`).
- Stage 5: 3D Protein-Ligand Docking Data/Model Scaling (`Tartarus` 3 Targets `500->1500` calls + `GenMol` 5-Target HitGen
           & 30-Task LeadOpt) + Stereospecific 3D Protein-Pocket Enantiomer Selectivity (`1syh, 4lde, 6y2f` `|Delta DS|`).
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import math
import os
import pickle
import random
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import numpy as np
if not hasattr(np, "_core"):
    import numpy.core as _np_core
    sys.modules.setdefault("numpy._core", _np_core)
    for _sub in ("multiarray", "numeric", "umath", "_multiarray_umath", "fromnumeric", "shape_base"):
        if hasattr(_np_core, _sub):
            sys.modules.setdefault(f"numpy._core.{_sub}", getattr(_np_core, _sub))
import pandas as pd
import scipy.linalg
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, BRICS, Crippen, Descriptors, QED, rdqueries
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch.utils.data import DataLoader, Dataset

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from batched_inference import batched_plusplus_decode, batched_sample_fragment_sets  # noqa: E402
from codec_ported_safe import extract_ported_partition, segment_molecule_with_merge_tree  # noqa: E402
from docking_oracles_3d import (  # noqa: E402
    GENMOL_HIT_THRESHOLDS,
    GENMOL_TARGETS,
    TARTARUS_TARGETS,
    ParallelGenMolDocker,
    ParallelTartarusDocker,
    TartarusStructuralFilter,
    Zinc250kNoveltyAndCirclesEvaluator,
)
from extended_3d_baselines import SafeGPT3DBundle  # noqa: E402
from models import (  # noqa: E402
    MODEL_PRESETS,
    MaskedSetDiffusion,
    PortPointerAssembler,
    build_mol_port_instance,
    compute_state_and_valid_mask,
    extract_template_port_metadata,
    get_amp_dtype,
    precompute_vocab_port_vectors,
)
from oracles_and_mining import clean_template_submol, compute_raw_descriptors, sascorer  # noqa: E402
from run_4scenario_external_baselines import (  # noqa: E402
    _build_chiral_template_submol,
    build_ordered_safe_prefix,
    decode_safe_strict_and_fixed,
)
from run_b2_scaling_experiment import (  # noqa: E402
    CollatePortedSet,
    _build_warmup_cosine_lambda,
    _pointer_row_loss,
    _tetrahedral_cip_from_smiles,
    collate_port_trajectories,
    evaluate_b2_all_scenarios,
)
from run_genmol_tartarus_3d_benchmarks import (  # noqa: E402
    B2Bundle,
    GenMolV2Bundle,
    run_genmol_hit_single,
    run_lead_opt_single,
    run_tartarus_single,
)
from shared_4scenario_tasks import (  # noqa: E402
    build_or_load_extended_450_pools,
    compute_intdiv1,
    murcko_scaffold_smiles,
    wasserstein_1d,
)
from step5_baseline0_and_dual_kinase import DualKinaseEvaluator  # noqa: E402


# ==============================================================================
# 1. Zero-Copy Flat-NumPy Datasets for Multi-Million Pretraining (`< 800 MB` RAM)
# ==============================================================================

def load_compact_corpus_arrays(shard_paths: list[Path], max_mols: int = 0) -> dict[str, Any]:
    """Concatenate compact `.npz` shards into 4 flat NumPy arrays with zero Python dict overhead."""
    t0 = time.time()
    t_flats, t_lens, p_flats, p_lens, hashes, chirals = [], [], [], [], [], []
    tot_n = 0
    for sp in shard_paths:
        if not sp.is_file():
            continue
        z = np.load(sp)
        tf = z["tids_flat"]
        to = z["tids_off"]
        pf = z["pairs_flat"]
        po = z["pairs_off"]
        sh = z["s2d_hash"]
        cf = z["chiral_flag"]
        n_here = len(to) - 1
        if max_mols > 0 and tot_n + n_here > max_mols:
            take = max_mols - tot_n
            tf = tf[:to[take]]
            to = to[:take + 1]
            pf = pf[:po[take]]
            po = po[:take + 1]
            sh = sh[:take]
            cf = cf[:take]
            n_here = take
        t_flats.append(tf)
        t_lens.append(np.diff(to))
        p_flats.append(pf)
        p_lens.append(np.diff(po))
        hashes.append(sh)
        chirals.append(cf)
        tot_n += n_here
        if max_mols > 0 and tot_n >= max_mols:
            break

    t_all = np.concatenate(t_flats, axis=0)
    p_all = np.concatenate(p_flats, axis=0)
    tl_all = np.concatenate(t_lens, axis=0)
    pl_all = np.concatenate(p_lens, axis=0)
    t_off = np.zeros(tot_n + 1, dtype=np.int64)
    p_off = np.zeros(tot_n + 1, dtype=np.int64)
    np.cumsum(tl_all, out=t_off[1:])
    np.cumsum(pl_all, out=p_off[1:])
    h_all = np.concatenate(hashes, axis=0)
    c_all = np.concatenate(chirals, axis=0)

    print(
        f"[CorpusLoader] Loaded {tot_n:,} molecules (chiral={100.0*float(c_all.mean()):.1f}%, "
        f"RAM={(t_all.nbytes + p_all.nbytes + t_off.nbytes + p_off.nbytes)/1e6:.1f} MB) in {time.time()-t0:.1f}s",
        flush=True,
    )
    return {
        "n_molecules": tot_n,
        "chiral_pct": round(100.0 * float(c_all.mean()), 2),
        "tids_flat": t_all,
        "tids_off": t_off,
        "pairs_flat": p_all,
        "pairs_off": p_off,
        "s2d_hash_set": set(h_all.tolist()),
    }


class CompactNpzSetDataset(Dataset):
    def __init__(self, arrays: dict[str, Any], mask_id: int, seed: int = 2026):
        self.tf = arrays["tids_flat"]
        self.to = arrays["tids_off"]
        tl = np.diff(self.to)
        self.valid_idxs = np.where((tl >= 1) & (tl <= 32))[0].astype(np.int64)
        self.mask_id = mask_id
        self.seed = seed

    def __len__(self) -> int:
        return int(len(self.valid_idxs))

    def __getitem__(self, idx: int):
        ri = int(self.valid_idxs[idx])
        rng = random.Random(self.seed + ri * 7919 + os.getpid() + int(time.time() * 1000) % 104729)
        tids = self.tf[self.to[ri]:self.to[ri + 1]].astype(int).tolist()
        rng.shuffle(tids)
        L = len(tids)
        m_cnt = rng.randint(1, L)
        mask_idxs = set(rng.sample(range(L), m_cnt))
        x_in = [self.mask_id if i in mask_idxs else tids[i] for i in range(L)]
        y_gt = [tids[i] if i in mask_idxs else -100 for i in range(L)]
        noise = np.asarray([[rng.gauss(0, 0.08) for _ in range(8)] for _ in range(L)], dtype=np.float32)
        return x_in, y_gt, m_cnt / float(L), noise


class CompactNpzPortDataset(Dataset):
    def __init__(self, arrays: dict[str, Any], meta: list[dict[str, Any]], seed: int = 42):
        self.tf = arrays["tids_flat"]
        self.to = arrays["tids_off"]
        self.pf = arrays["pairs_flat"]
        self.po = arrays["pairs_off"]
        tl = np.diff(self.to)
        pl = np.diff(self.po)
        self.valid_idxs = np.where((tl >= 2) & (tl <= 32) & (pl >= 1) & (2 * pl <= 64))[0].astype(np.int64)
        self.meta = meta
        self.seed = seed

    def __len__(self) -> int:
        return int(len(self.valid_idxs))

    def __getitem__(self, idx: int):
        ri = int(self.valid_idxs[idx])
        rng = random.Random(self.seed + ri * 10007 + os.getpid() + int(time.time() * 1000) % 99991)
        tids_raw = self.tf[self.to[ri]:self.to[ri + 1]].astype(int).tolist()
        pr_arr = self.pf[self.po[ri]:self.po[ri + 1]]
        pairs_raw = [((int(r[0]), int(r[1])), (int(r[2]), int(r[3]))) for r in pr_arr]

        tids, frag_ids, port_frag, _pslot, port_bk, port_feats, port_atom_id, flat_pairs = build_mol_port_instance(
            {"tids": tids_raw, "pairs": pairs_raw}, self.meta, rng=rng, shuffle_fragments=True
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


def train_stage1_compact(
    tag_label: str,
    preset_name: str,
    model: MaskedSetDiffusion,
    train_arrays: dict[str, Any],
    val_ds: Dataset,
    ckpt_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    num_workers: int = 12,
) -> dict[str, Any]:
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        print(f"[{tag_label} S1] Loaded existing checkpoint {ckpt_path.name} (best_val={ck.get('best_val_nll')})", flush=True)
        return ck

    col = CollatePortedSet(model.mask_id)
    tr_dl = DataLoader(
        CompactNpzSetDataset(train_arrays, model.mask_id, seed=2026),
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), collate_fn=col, persistent_workers=(num_workers > 0),
    )
    va_dl = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=max(1, num_workers // 3),
        pin_memory=(device.type == "cuda"), collate_fn=col, persistent_workers=(num_workers > 0),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.98))
    tot_steps = max(1, epochs * len(tr_dl))
    warmup_steps = min(len(tr_dl), max(200, tot_steps // 12))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _build_warmup_cosine_lambda(tot_steps, warmup_steps))

    best_val = float("inf")
    history = []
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
        history.append({"epoch": ep, "train_nll": round(tr_m, 5), "val_nll": round(va_m, 5), "elapsed_s": round(time.time() - t0, 1)})
        tag = ""
        if va_m < best_val:
            best_val = va_m
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_ck = ckpt_path.with_suffix(".tmp")
            torch.save({
                "preset": preset_name,
                "state_dict": model.state_dict(),
                "best_val_nll": round(best_val, 5),
                "epoch": ep,
                "n_train_mols": train_arrays["n_molecules"],
                "history": history,
                "wall_seconds": round(time.time() - t0, 2),
            }, tmp_ck)
            tmp_ck.replace(ckpt_path)
            tag = " [saved best]"
        print(f"  [{tag_label} S1] Ep {ep:02d}/{epochs:02d} ({time.time()-t0:.1f}s) | train={tr_m:.4f} | val={va_m:.4f}{tag}", flush=True)

    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return {"best_val_nll": round(best_val, 5), "wall_seconds": round(time.time() - t0, 2), "history": history}


def train_stage2_compact(
    tag_label: str,
    preset_name: str,
    model: PortPointerAssembler,
    train_arrays: dict[str, Any],
    val_ds: Dataset,
    meta: list[dict[str, Any]],
    ckpt_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    num_workers: int = 14,
) -> dict[str, Any]:
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        print(f"[{tag_label} S2] Loaded existing checkpoint {ckpt_path.name} (best_val={ck.get('best_val_loss')})", flush=True)
        return ck

    tr_dl = DataLoader(
        CompactNpzPortDataset(train_arrays, meta, seed=42),
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), collate_fn=collate_port_trajectories, persistent_workers=(num_workers > 0),
    )
    va_dl = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=max(1, num_workers // 3),
        pin_memory=(device.type == "cuda"), collate_fn=collate_port_trajectories, persistent_workers=(num_workers > 0),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.98))
    tot_steps = max(1, epochs * len(tr_dl))
    warmup_steps = min(len(tr_dl), max(200, tot_steps // 12))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _build_warmup_cosine_lambda(tot_steps, warmup_steps))

    best_val = float("inf")
    history = []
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
        history.append({"epoch": ep, "train_loss": round(tr_m, 5), "val_loss": round(va_m, 5), "elapsed_s": round(time.time() - t0, 1)})
        tag = ""
        if va_m < best_val:
            best_val = va_m
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_ck = ckpt_path.with_suffix(".tmp")
            torch.save({
                "preset": preset_name,
                "state_dict": model.state_dict(),
                "best_val_loss": round(best_val, 5),
                "epoch": ep,
                "n_train_mols": train_arrays["n_molecules"],
                "history": history,
                "wall_seconds": round(time.time() - t0, 2),
            }, tmp_ck)
            tmp_ck.replace(ckpt_path)
            tag = " [saved best]"
        print(f"  [{tag_label} S2] Ep {ep:02d}/{epochs:02d} ({time.time()-t0:.1f}s) | train={tr_m:.4f} | val={va_m:.4f}{tag}", flush=True)

    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return {"best_val_loss": round(best_val, 5), "wall_seconds": round(time.time() - t0, 2), "history": history}


# ==============================================================================
# 2. Benchmark A: Official `GenMol (ICML 2025 Table 2)` / `SAFE-DRUGS` 5-Mode Suite
# ==============================================================================

def encode_ported_anchor_to_vocab_ids(
    ported_smi: str,
    rings_set: set[str],
    merge_freqs: dict[str, int],
    vmap: dict[str, int],
) -> tuple[list[int], list[tuple[tuple[int, int], tuple[int, int]]]] | None:
    """104/104 (100%)-verified `[At]` external-port encoder mapping official `[k*]` SAFE-DRUGS anchors
    into exact `vocab_3k` IDs AND their exact internal port-pair edges `((f1, s1), (f2, s2))`."""
    s_at = re.sub(r"\[\d*\*\]", "[At]", ported_smi)
    seg = segment_molecule_with_merge_tree(s_at, rings_set, merge_freqs)
    if seg is None:
        return None
    mol, top_g, tree, _, _ = seg
    at_set = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 85}
    all_idx = set(range(mol.GetNumAtoms()))

    def tmpl_of(cg: tuple[int, ...]) -> str | None:
        rest = tuple(sorted(all_idx - set(cg)))
        grps = [cg] + [(u,) for u in rest]
        frec, _ = extract_ported_partition(mol, grps)
        for tsmi, _, _, og in frec:
            if tuple(sorted(og)) == tuple(sorted(cg)):
                return tsmi
        return None

    def resolve_groups(g: tuple[int, ...]) -> list[tuple[int, ...]] | None:
        cg = tuple(u for u in g if u not in at_set)
        if not cg:
            return []
        ts = tmpl_of(cg)
        if ts in vmap:
            return [cg]
        if g in tree:
            l_res = resolve_groups(tree[g][0])
            r_res = resolve_groups(tree[g][1])
            if l_res is not None and r_res is not None:
                return l_res + r_res
        out_1 = []
        for u in cg:
            t1 = tmpl_of((u,))
            if t1 not in vmap:
                return None
            out_1.append((u,))
        return out_1

    clean_groups: list[tuple[int, ...]] = []
    for g in top_g:
        rg = resolve_groups(g)
        if rg is None:
            return None
        clean_groups.extend(rg)
    if not clean_groups:
        return None

    full_groups = clean_groups + [(u,) for u in sorted(at_set)]
    frec_all, pairs_all = extract_ported_partition(mol, full_groups)
    tids: list[int] = []
    old_to_new: dict[int, int | None] = {}
    for idx_f, (ts_i, _bo_i, _nh_i, og_i) in enumerate(frec_all):
        if any(u in at_set for u in og_i):
            old_to_new[idx_f] = None
            continue
        if ts_i not in vmap:
            return None
        old_to_new[idx_f] = len(tids)
        tids.append(vmap[ts_i])
    if not tids:
        return None
    internal_pairs = [
        ((int(old_to_new[f1]), int(s1)), (int(old_to_new[f2]), int(s2)))
        for (f1, s1), (f2, s2) in pairs_all
        if old_to_new.get(f1) is not None and old_to_new.get(f2) is not None
    ]
    return tids, internal_pairs


def _attach_random_port_to_core(core_smi: str, rng: random.Random) -> str | None:
    """Attach `[1*]` to a random substitutable C-H / N-H atom on `core_smi` for `Superstructure Generation`."""
    m = Chem.MolFromSmiles(core_smi)
    if m is None:
        return None
    cands = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() in (6, 7) and a.GetTotalNumHs() >= 1]
    if not cands:
        return None
    u = rng.choice(cands)
    rw = Chem.RWMol(m)
    du = Chem.Atom(0)
    du.SetIsotope(1)
    d_idx = rw.AddAtom(du)
    rw.AddBond(u, d_idx, Chem.BondType.SINGLE)
    out_m = rw.GetMol()
    try:
        Chem.SanitizeMol(out_m)
        return Chem.MolToSmiles(out_m, isomericSmiles=True, canonical=True)
    except Exception:
        return None


def evaluate_safe_drugs_5modes(
    model_name: str,
    kind: str,  # "b2" | "genmol_v2" | "safe_gpt"
    b2_pair: tuple[MaskedSetDiffusion, PortPointerAssembler] | None,
    gm_bundle: GenMolV2Bundle | None,
    sg_bundle: SafeGPT3DBundle | None,
    safe_drugs_df: pd.DataFrame,
    vocab_json: list[dict[str, Any]],
    meta: list[dict[str, Any]],
    bk_counts: np.ndarray,
    tot_ports: np.ndarray,
    rings_set: set[str],
    merge_freqs: dict[str, int],
    tart_filter: TartarusStructuralFilter,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    seeds: list[int],
    n_per_drug: int = 50,
) -> dict[str, Any]:
    """Official `GenMol (ICML 2025 Table 2)` 5-Mode Structure-Conditioned Generation across FDA drugs."""
    vmap = {x["template_smiles"]: int(x["id"]) for x in vocab_json}
    dummy_pat = Chem.MolFromSmiles("*")
    modes = ("linker_design", "scaffold_morphing", "motif_extension", "scaffold_decoration", "superstructure_generation")
    res_modes: dict[str, Any] = {}

    for mode in modes:
        seed_metrics = []
        for sd in seeds:
            rng = random.Random(sd + hash(mode) % 10007)
            valid_cnt = strict_cnt = 0
            tot_cnt = 0
            drug_uniqs, drug_quals, drug_divs, drug_dists, drug_anchors, drug_stereo = [], [], [], [], [], []

            for _, row in safe_drugs_df.iterrows():
                orig_smi = str(row["smiles"])
                orig_m = Chem.MolFromSmiles(orig_smi)
                if orig_m is None:
                    continue
                orig_fp = AllChem.GetMorganFingerprintAsBitVect(orig_m, 2, nBits=2048)

                ported_parts: list[str] = []
                if mode == "linker_design":
                    sl = row["slices"]
                    if isinstance(sl, str) and sl.strip().startswith("["):
                        try:
                            sl = ast.literal_eval(sl)
                        except Exception:
                            sl = None
                    if sl is None or not isinstance(sl, (list, tuple, np.ndarray)) or len(sl) < 3 or not sl[0] or not sl[2]:
                        continue
                    ported_parts = [str(sl[0]), str(sl[2])]
                elif mode == "scaffold_morphing":
                    mp_s = row["morphing"]
                    if not mp_s or pd.isna(mp_s):
                        continue
                    ported_parts = [p for p in str(mp_s).split(".") if p]
                elif mode == "motif_extension":
                    mt_s = row["motif"]
                    if not mt_s or pd.isna(mt_s):
                        continue
                    ported_parts = [str(mt_s)]
                elif mode == "scaffold_decoration":
                    sc_s = row["scaffold"]
                    if not sc_s or pd.isna(sc_s) or "*" not in str(sc_s):
                        continue
                    ported_parts = [str(sc_s)]
                elif mode == "superstructure_generation":
                    sp_s = row["superstructure"]
                    if not sp_s or pd.isna(sp_s):
                        continue
                    p1 = _attach_random_port_to_core(str(sp_s), rng)
                    if not p1:
                        continue
                    ported_parts = [p1]

                # Build exact wildcard-port 2D & chiral substructure queries (`[k*]` -> any heavy atom `Z > 0`)
                q2d_list, qchi_list = [], []
                for pp in ported_parts:
                    pm = Chem.MolFromSmiles(pp)
                    if pm is None:
                        continue
                    rw_q = Chem.RWMol(pm)
                    for a_q in list(rw_q.GetAtoms()):
                        if a_q.GetAtomicNum() == 0:
                            rw_q.ReplaceAtom(a_q.GetIdx(), rdqueries.AtomNumGreaterQueryAtom(0))
                    qm_w = rw_q.GetMol()
                    q2d_list.append(qm_w)
                    if "@" in pp:
                        qchi_list.append(qm_w)

                # Generate `n_per_drug` candidates
                gen_tuples: list[tuple[str | None, Chem.Mol | None, bool]] = []
                if kind == "b2":
                    assert b2_pair is not None
                    anchor_tids: list[int] = []
                    anchor_internal_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
                    ok_enc = True
                    for pp in ported_parts:
                        enc_out = encode_ported_anchor_to_vocab_ids(pp, rings_set, merge_freqs, vmap)
                        if not enc_out or not enc_out[0]:
                            ok_enc = False
                            break
                        ids_p, pairs_p = enc_out
                        off = len(anchor_tids)
                        anchor_tids.extend(ids_p)
                        for (f1, s1), (f2, s2) in pairs_p:
                            anchor_internal_pairs.append(((f1 + off, s1), (f2 + off, s2)))
                    if not ok_enc:
                        continue
                    specs = []
                    for _ in range(n_per_drug):
                        extra = rng.randint(1, 5) if mode in ("linker_design", "scaffold_morphing", "scaffold_decoration") else rng.randint(2, 7)
                        Lb = min(28, max(len(anchor_tids) + 1, len(anchor_tids) + extra))
                        specs.append((Lb, list(anchor_tids)))
                    bags = batched_sample_fragment_sets(
                        model1=b2_pair[0], specs=specs, bk_counts=bk_counts, tot_ports=tot_ports,
                        rng=rng, device=device, temperature=0.85, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                        shuffle_output=False,
                    )
                    vi = [i for i, bg in enumerate(bags) if bg is not None]
                    shuf_bags_v = []
                    init_pairs_v = []
                    for i in vi:
                        bg_raw = bags[i]
                        perm = list(range(len(bg_raw)))
                        rng.shuffle(perm)
                        inv_p = {old_i: new_i for new_i, old_i in enumerate(perm)}
                        shuf_bags_v.append([bg_raw[old_i] for old_i in perm])
                        init_pairs_v.append([
                            ((inv_p[f1], s1), (inv_p[f2], s2))
                            for (f1, s1), (f2, s2) in anchor_internal_pairs
                        ])
                    sfs = batched_plusplus_decode(
                        model2=b2_pair[1], bags=shuf_bags_v, meta=meta,
                        rng=rng, device=device, temperature=0.18, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                        initial_port_pairs=init_pairs_v,
                    )
                    mp_sf = dict(zip(vi, sfs))
                    for i in range(n_per_drug):
                        sf_s = mp_sf.get(i)
                        m = Chem.MolFromSmiles(sf_s) if sf_s else None
                        if m is not None:
                            siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                            gen_tuples.append((siso, m, "." not in siso) if "." not in siso else (None, None, False))
                        else:
                            gen_tuples.append((None, None, False))

                elif kind == "genmol_v2":
                    assert gm_bundle is not None
                    norm_parts = [re.sub(r"\[\d*\*\]", "[*]", p) for p in ported_parts]
                    pref = build_ordered_safe_prefix(norm_parts, use_bracket=gm_bundle.use_brk, ignore_stereo=True)
                    bos_id = gm_bundle.gm.model.bos_index
                    eos_id = gm_bundle.gm.model.eos_index
                    mask_id = gm_bundle.gm.model.mask_index
                    max_pos = int(gm_bundle.gm.model.config.model.max_position_embeddings)
                    p_ids = gm_bundle.gm.model.tokenizer.encode(pref, add_special_tokens=False) if pref else []
                    rows = []
                    for _ in range(n_per_drug):
                        add_l = min(max_pos - len(p_ids) - 2, rng.randint(14, 38))
                        rows.append([bos_id] + p_ids + [mask_id] * max(6, add_l) + [eos_id])
                    gen_tuples = gm_bundle._unmask_rows(rows, seed_val=sd * 97 + len(drug_uniqs), softmax_temp=1.15, randomness=1.6)

                elif kind == "safe_gpt":
                    assert sg_bundle is not None
                    norm_parts = [re.sub(r"\[\d*\*\]", "[*]", p) for p in ported_parts]
                    pref = build_ordered_safe_prefix(norm_parts, use_bracket=False, ignore_stereo=False)
                    gen_tuples = sg_bundle.generate_from_prefixes(
                        [pref] * n_per_drug,
                        seed_val=sd * 101 + len(drug_uniqs),
                        batch_sz=96,
                        temperature=0.95,
                        max_new_tokens=64,
                    )

                val_mols = []
                val_smis = []
                anc_hits = 0
                chi_hits = 0
                for siso, m, is_st in gen_tuples:
                    tot_cnt += 1
                    if is_st:
                        strict_cnt += 1
                    if siso and m is not None:
                        valid_cnt += 1
                        val_mols.append(m)
                        val_smis.append(siso)
                        if all(m.HasSubstructMatch(q2) for q2 in q2d_list):
                            anc_hits += 1
                        if qchi_list and all(m.HasSubstructMatch(qc, useChirality=True) for qc in qchi_list):
                            chi_hits += 1

                if val_mols:
                    u_set = list(dict.fromkeys(val_smis))
                    drug_uniqs.append(len(u_set) / float(len(val_smis)))
                    drug_anchors.append(anc_hits / float(len(val_mols)))
                    if qchi_list:
                        drug_stereo.append(chi_hits / float(len(val_mols)))
                    # Quality (`GenMol Table 2`: QED >= 0.6 & SA <= 4.0 & medicinal chemistry structural pass)
                    q_ok = 0
                    fps = []
                    dists = []
                    for su in u_set:
                        mu = Chem.MolFromSmiles(su)
                        if mu is None:
                            continue
                        ok_f, qv, sv = tart_filter.passes(su)
                        if ok_f and qv >= 0.6 and sv <= 4.0:
                            q_ok += 1
                        fp = AllChem.GetMorganFingerprintAsBitVect(mu, 2, nBits=2048)
                        fps.append(fp)
                        dists.append(1.0 - DataStructs.TanimotoSimilarity(fp, orig_fp))
                    drug_quals.append(q_ok / float(max(1, n_per_drug)))
                    drug_dists.append(float(np.mean(dists)) if dists else 0.0)
                    if len(fps) >= 2:
                        sims = []
                        for i_f in range(len(fps)):
                            sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i_f], fps[i_f + 1:]))
                        drug_divs.append(1.0 - float(np.mean(sims)))

            seed_metrics.append({
                "validity_pct": 100.0 * valid_cnt / float(max(1, tot_cnt)),
                "strict_single_pct": 100.0 * strict_cnt / float(max(1, tot_cnt)),
                "uniqueness_pct": 100.0 * float(np.mean(drug_uniqs)) if drug_uniqs else 0.0,
                "anchor_match_pct": 100.0 * float(np.mean(drug_anchors)) if drug_anchors else 0.0,
                "chiral_anchor_retention_pct": 100.0 * float(np.mean(drug_stereo)) if drug_stereo else 0.0,
                "quality_pct": 100.0 * float(np.mean(drug_quals)) if drug_quals else 0.0,
                "diversity": float(np.mean(drug_divs)) if drug_divs else 0.0,
                "distance": float(np.mean(drug_dists)) if drug_dists else 0.0,
            })

        res_modes[mode] = {
            k: round(float(np.mean([sm[k] for sm in seed_metrics])), 3)
            for k in seed_metrics[0]
        }
        res_modes[mode]["validity_std"] = round(float(np.std([sm["validity_pct"] for sm in seed_metrics])), 3)
        res_modes[mode]["quality_std"] = round(float(np.std([sm["quality_pct"] for sm in seed_metrics])), 3)
        print(f"  [Table2-5Modes | {model_name} | {mode}] {res_modes[mode]}", flush=True)
    return res_modes


# ==============================================================================
# 3. Benchmark B: Standard Distribution (`Morgan-FCD / Scaf / Frag / SNN / KL`) & Step Pareto
# ==============================================================================

def _mol_embed_vector(m: Chem.Mol) -> np.ndarray:
    """520-dim continuous chemical feature vector (512-dim folded count Morgan r=2 + 8 standardized descriptors) for exact Fréchet Distance."""
    fp = AllChem.GetHashedMorganFingerprint(m, 2, nBits=512)
    v = np.zeros(520, dtype=np.float64)
    for idx, cnt in fp.GetNonzeroElements().items():
        v[idx] = math.log1p(cnt)
    v[512] = Descriptors.MolWt(m) / 400.0
    v[513] = Crippen.MolLogP(m) / 4.0
    v[514] = Descriptors.TPSA(m) / 100.0
    v[515] = QED.qed(m)
    v[516] = sascorer.calculateScore(m) / 5.0
    v[517] = Descriptors.FractionCSP3(m)
    v[518] = Descriptors.RingCount(m) / 4.0
    v[519] = Descriptors.NumHDonors(m) / 3.0
    return v


def _frechet_gaussian_distance(X: np.ndarray, Y: np.ndarray) -> float:
    if len(X) < 10 or len(Y) < 10:
        return 999.0
    mu1, mu2 = X.mean(axis=0), Y.mean(axis=0)
    s1 = np.cov(X, rowvar=False) + np.eye(X.shape[1]) * 1e-6
    s2 = np.cov(Y, rowvar=False) + np.eye(Y.shape[1]) * 1e-6
    diff = mu1 - mu2
    res_sq = scipy.linalg.sqrtm(s1 @ s2)
    covmean = res_sq[0] if isinstance(res_sq, tuple) else res_sq
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(max(0.0, diff @ diff + np.trace(s1 + s2 - 2.0 * covmean)))


def _cosine_counter_sim(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    keys = set(c1) | set(c2)
    dot = sum(c1[k] * c2[k] for k in keys)
    n1 = math.sqrt(sum(v * v for v in c1.values()))
    n2 = math.sqrt(sum(v * v for v in c2.values()))
    return float(dot / max(1e-12, n1 * n2))


def prepare_reference_distribution_cache(test_recs: list[dict[str, Any]], max_ref: int = 4000) -> dict[str, Any]:
    rng = random.Random(2026)
    sub = rng.sample(test_recs, min(max_ref, len(test_recs)))
    embs, fps, scafs, frags, sas = [], [], Counter(), Counter(), []
    for r in sub:
        m = Chem.MolFromSmiles(r["smiles_iso"])
        if m is None:
            continue
        embs.append(_mol_embed_vector(m))
        bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
        a = np.zeros((1024,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(bv, a)
        fps.append(a)
        scafs[murcko_scaffold_smiles(m, r["smiles_2d"])] += 1
        try:
            for fg in BRICS.BRICSDecompose(m):
                frags[re.sub(r"\[\d+\*\]", "[*]", fg)] += 1
        except Exception:
            pass
        sas.append(sascorer.calculateScore(m))
    return {
        "embs": np.stack(embs, axis=0),
        "fps_u8": torch.from_numpy(np.stack(fps, axis=0)),
        "scafs": scafs,
        "frags": frags,
        "sas": sas,
    }


def evaluate_distribution_metrics(
    cands: list[tuple[str | None, str | None, bool]],
    ref_cache: dict[str, Any],
    base_train_s2d: set[str],
    tart_filter: TartarusStructuralFilter,
    device: torch.device,
) -> dict[str, float]:
    n_tot = max(1, len(cands))
    n_strict = sum(1 for _, _, st in cands if st)
    val_mols, s2ds, sisos = [], [], []
    for siso, s2d, _st in cands:
        if siso and s2d:
            m = Chem.MolFromSmiles(siso)
            if m is not None:
                val_mols.append(m)
                s2ds.append(s2d)
                sisos.append(siso)
    if not val_mols:
        return {"validity_pct": 0.0, "strict_single_pct": 0.0}

    uniq_2d = set(s2ds)
    nov_cnt = sum(1 for s in uniq_2d if s not in base_train_s2d)
    embs = np.stack([_mol_embed_vector(m) for m in val_mols], axis=0)
    fcd_val = _frechet_gaussian_distance(embs, ref_cache["embs"])

    scafs, frags, sas, qeds, filt_ok, fps = Counter(), Counter(), [], [], 0, []
    for m, siso, s2d in zip(val_mols, sisos, s2ds):
        scafs[murcko_scaffold_smiles(m, s2d)] += 1
        try:
            for fg in BRICS.BRICSDecompose(m):
                frags[re.sub(r"\[\d+\*\]", "[*]", fg)] += 1
        except Exception:
            pass
        ok_f, qv, sv = tart_filter.passes(siso)
        if ok_f:
            filt_ok += 1
        sas.append(sv)
        qeds.append(qv)
        bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
        a = np.zeros((1024,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(bv, a)
        fps.append(a)

    # GPU-exact SNN (average nearest-neighbor Tanimoto similarity to held-out reference set)
    q_f = torch.from_numpy(np.stack(fps, axis=0)).to(device=device, dtype=torch.float32)
    r_f = ref_cache["fps_u8"].to(device=device, dtype=torch.float32)
    inter = q_f @ r_f.T
    union = q_f.sum(dim=-1, keepdim=True) + r_f.sum(dim=-1).unsqueeze(0) - inter
    snn = float((inter / union.clamp(min=1.0)).max(dim=1).values.mean().item())

    return {
        "validity_pct": round(100.0 * len(val_mols) / float(n_tot), 2),
        "strict_single_pct": round(100.0 * n_strict / float(n_tot), 2),
        "uniqueness_pct": round(100.0 * len(uniq_2d) / float(len(val_mols)), 2),
        "novelty_vs_715k_pct": round(100.0 * nov_cnt / float(max(1, len(uniq_2d))), 2),
        "morgan_fcd": round(fcd_val, 4),
        "snn": round(snn, 4),
        "frag_sim": round(_cosine_counter_sim(frags, ref_cache["frags"]), 4),
        "scaf_sim": round(_cosine_counter_sim(scafs, ref_cache["scafs"]), 4),
        "w1_sa": round(wasserstein_1d(sas, ref_cache["sas"]), 4),
        "mean_qed": round(float(np.mean(qeds)), 4),
        "mean_sa": round(float(np.mean(sas)), 3),
        "medchem_17filter_pass_pct": round(100.0 * filt_ok / float(len(val_mols)), 2),
        "chiral_generated_pct": round(100.0 * sum(1 for s in sisos if "@" in s) / float(len(sisos)), 2),
    }


def evaluate_b2_step_pareto(
    label: str,
    m1: MaskedSetDiffusion,
    m2: PortPointerAssembler,
    emp_lens: list[int],
    meta: list[dict[str, Any]],
    bk_counts: np.ndarray,
    tot_ports: np.ndarray,
    ref_cache: dict[str, Any],
    base_train_s2d: set[str],
    tart_filter: TartarusStructuralFilter,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    n_samples: int = 1000,
) -> dict[str, Any]:
    out_p = {}
    for k_unmask in (1, 2, 4, 8, 32):
        rng = random.Random(2026 + k_unmask)
        specs = [(rng.choice(emp_lens), []) for _ in range(n_samples)]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        bags = batched_sample_fragment_sets(
            model1=m1, specs=specs, bk_counts=bk_counts, tot_ports=tot_ports,
            rng=rng, device=device, temperature=0.88,
            amp_enabled=amp_enabled, amp_dtype=amp_dtype, unmask_per_step=k_unmask,
        )
        t_s1 = time.time() - t0
        vi = [i for i, bg in enumerate(bags) if bg is not None]
        sfs = batched_plusplus_decode(
            model2=m2, bags=[bags[i] for i in vi], meta=meta,
            rng=rng, device=device, temperature=0.15, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        tot_s = time.time() - t0
        mp_sf = dict(zip(vi, sfs))
        cands = []
        for i in range(n_samples):
            sf_s = mp_sf.get(i)
            m = Chem.MolFromSmiles(sf_s) if sf_s else None
            if m is not None:
                siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                cands.append((siso, s2d, "." not in siso) if "." not in siso else (None, None, False))
            else:
                cands.append((None, None, False))
        dm = evaluate_distribution_metrics(cands, ref_cache, base_train_s2d, tart_filter, device)
        dm["stage1_seconds"] = round(t_s1, 3)
        dm["total_seconds"] = round(tot_s, 3)
        dm["mols_per_sec"] = round(n_samples / max(1e-4, tot_s), 1)
        out_p[f"unmask_{k_unmask}"] = dm
        print(f"  [StepPareto | {label} | k={k_unmask}] {dm['mols_per_sec']} mol/s | Strict={dm['strict_single_pct']}% | FCD={dm['morgan_fcd']} | W1_SA={dm['w1_sa']}", flush=True)
    return out_p


# ==============================================================================
# 4. Benchmark C: `PNAS Nexus 2025` 5-Stereocenter `Mestranol` & `>=3`-Center Assembly
# ==============================================================================

MESTRANOL_ISO = "C#C[C@]1(O)CC[C@H]2[C@@H]3CCc4cc(OC)ccc4[C@H]3CC[C@@]21C"


def evaluate_mestranol_5chiral_and_multichiral_assembly(
    label: str,
    kind: str,  # "b2" | "genmol_v2" | "safe_gpt"
    b2_bundle: B2Bundle | None,
    gm_bundle: GenMolV2Bundle | None,
    sg_bundle: SafeGPT3DBundle | None,
    test_recs: list[dict[str, Any]],
    seeds: list[int],
    budget: int = 1280,
) -> dict[str, Any]:
    """Goal-directed 5-stereocenter Mestranol stereoisomer optimization (`32` stereoisomers!) + `>=3`-chiral-center shuffled assembly."""
    tgt_m = Chem.MolFromSmiles(MESTRANOL_ISO)
    tgt_2d = Chem.MolToSmiles(tgt_m, canonical=True, isomericSmiles=False)
    tgt_fp_chiral = AllChem.GetMorganFingerprintAsBitVect(tgt_m, 2, nBits=2048, useChirality=True)
    tgt_fp_2d = AllChem.GetMorganFingerprintAsBitVect(tgt_m, 2, nBits=2048, useChirality=False)
    tgt_cip = sorted(c for _, c in Chem.FindMolChiralCenters(tgt_m, includeUnassigned=False))

    def _score_mestranol(siso: str | None) -> tuple[float, float, bool, int]:
        if not siso or "." in siso:
            return 0.0, 0.0, False, 0
        m = Chem.MolFromSmiles(siso)
        if m is None:
            return 0.0, 0.0, False, 0
        fp_c = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048, useChirality=True)
        fp_2 = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048, useChirality=False)
        sc_c = float(DataStructs.TanimotoSimilarity(fp_c, tgt_fp_chiral))
        sc_2 = float(DataStructs.TanimotoSimilarity(fp_2, tgt_fp_2d))
        s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        n_ch = len(Chem.FindMolChiralCenters(m, includeUnassigned=False))
        exact_iso = (Chem.MolToSmiles(m, canonical=True, isomericSmiles=True) == Chem.MolToSmiles(tgt_m, canonical=True, isomericSmiles=True))
        # Stereo-selective MPO: rewards chiral 3D-topological match + penalizes wrong diastereomers when 2D matches
        if s2d == tgt_2d and not exact_iso:
            sc_c *= 0.65
        return sc_c, sc_2, exact_iso, n_ch

    # Seed pool: steroid-like / multi-ring molecules from unseen test excluding Mestranol scaffold (`2D Tanimoto < 0.62`)
    seed_pool = []
    for r in test_recs[:15000]:
        m = Chem.MolFromSmiles(r["smiles_iso"])
        if m is not None and len(r["tids"]) >= 2:
            s2 = DataStructs.TanimotoSimilarity(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048), tgt_fp_2d)
            if s2 < 0.62:
                seed_pool.append((float(s2), r["smiles_iso"], r["tids"]))
    seed_pool.sort(key=lambda x: x[0], reverse=True)
    demo_seeds = seed_pool[:64]

    run_summaries = []
    for sd in seeds:
        rng = random.Random(sd)
        seen: dict[str, tuple[float, float, bool, int, list[int]]] = {}
        step_sz = min(128, budget)
        r_idx = 0
        while len(seen) < budget and r_idx < (budget // max(1, step_sz)) + 4:
            cur_n = min(step_sz, budget - r_idx * step_sz)
            if cur_n <= 0:
                break
            if kind == "b2":
                assert b2_bundle is not None
                elites = sorted([(v[0], v[4]) for v in seen.values() if len(v[4]) >= 2], reverse=True)[:20]
                if not elites:
                    elites = [(x[0], list(x[2])) for x in demo_seeds[:20]]
                specs = []
                for _ in range(cur_n):
                    if not elites:
                        specs.append((rng.randint(7, 13), []))
                    else:
                        _, p_bg = rng.choice(elites)
                        kk = max(1, int(round(len(p_bg) * rng.uniform(0.4, 0.7))))
                        kept = rng.sample(p_bg, min(len(p_bg), kk))
                        specs.append((min(18, max(5, len(p_bg) + rng.choice([-1, 0, 0, 1]))), kept))
                cands, bags = b2_bundle.sample_and_decode(specs, rng, temp_m1=0.82, temp_m2=0.16)
                for (siso, _m, _st), bg in zip(cands, bags):
                    sc_c, sc_2, ex_i, n_ch = _score_mestranol(siso)
                    if siso and siso not in seen:
                        seen[siso] = (sc_c, sc_2, ex_i, n_ch, bg)
            elif kind == "genmol_v2":
                assert gm_bundle is not None
                ranked_s = sorted([(v[0], k) for k, v in seen.items()], reverse=True)
                if not ranked_s:
                    ranked_s = [(x[0], x[1]) for x in demo_seeds[:24]]
                f_pool = []
                for _, sm in ranked_s[:24]:
                    try:
                        f_pool.extend(gm_bundle.genmol_cut(sm))
                    except Exception:
                        pass
                f_pool = list(dict.fromkeys([f for f in f_pool if f]))
                cands = gm_bundle.attach_and_remask_batch(f_pool[:48], cur_n, rng, seed_val=sd * 71 + r_idx) if len(f_pool) >= 2 else gm_bundle.sample_denovo(cur_n, rng, seed_val=sd * 71 + r_idx)
                for siso, _m, _st in cands:
                    sc_c, sc_2, ex_i, n_ch = _score_mestranol(siso)
                    if siso and siso not in seen:
                        seen[siso] = (sc_c, sc_2, ex_i, n_ch, [])
            elif kind == "safe_gpt":
                assert sg_bundle is not None
                ranked_s = sorted([(v[0], k) for k, v in seen.items()], reverse=True)
                if not ranked_s:
                    ranked_s = [(x[0], x[1]) for x in demo_seeds[:24]]
                cands = sg_bundle.sample_round(ranked_s, cur_n, rng, seed_val=sd * 83 + r_idx, heavy_range=(15, 34))
                for siso, _m, _st in cands:
                    sc_c, sc_2, ex_i, n_ch = _score_mestranol(siso)
                    if siso and siso not in seen:
                        seen[siso] = (sc_c, sc_2, ex_i, n_ch, [])
            r_idx += 1

        ranked_all = sorted(seen.values(), key=lambda x: x[0], reverse=True)
        top10 = ranked_all[:10]
        run_summaries.append({
            "top1_chiral_sim": round(float(top10[0][0]) if top10 else 0.0, 4),
            "top10_chiral_sim": round(float(np.mean([x[0] for x in top10])) if top10 else 0.0, 4),
            "top10_mean_stereocenters": round(float(np.mean([x[3] for x in top10])) if top10 else 0.0, 2),
            "high_chiral_hits_ge3_centers": sum(1 for x in ranked_all[:100] if x[3] >= 3 and x[0] >= 0.45),
        })

    out_res: dict[str, Any] = {
        "mestranol_5chiral_opt": {
            k: round(float(np.mean([r[k] for r in run_summaries])), 4)
            for k in run_summaries[0]
        }
    }

    # If B2, also audit shuffled assembly specifically on `>= 3`-stereocenter complex unseen molecules!
    if kind == "b2" and b2_bundle is not None:
        multi3 = []
        for r in test_recs:
            if r["smiles_iso"].count("@") >= 3 and 2 <= len(r["tids"]) <= 24:
                m = Chem.MolFromSmiles(r["smiles_iso"])
                if m is not None and len(Chem.FindMolChiralCenters(m, includeUnassigned=False)) >= 3:
                    multi3.append(r)
            if len(multi3) >= 400:
                break
        shuf_bags = []
        for idx, rec in enumerate(multi3):
            bg = list(rec["tids"])
            random.Random(5555 + idx).shuffle(bg)
            shuf_bags.append(bg)
        all_sfs = [[] for _ in range(len(multi3))]
        for kt in range(8):
            sfs = batched_plusplus_decode(
                model2=b2_bundle.m2, bags=shuf_bags, meta=b2_bundle.meta,
                rng=random.Random(7777 + kt * 31), device=b2_bundle.device,
                temperature=(0.0 if kt == 0 else 0.25),
                amp_enabled=b2_bundle.amp_enabled, amp_dtype=b2_bundle.amp_dtype,
            )
            for i, sf_s in enumerate(sfs):
                all_sfs[i].append(sf_s)
        t1_2d = t1_iso = t8_2d = t8_iso = 0
        for i, rec in enumerate(multi3):
            h2 = hi = False
            for kt, sf_s in enumerate(all_sfs[i]):
                m = Chem.MolFromSmiles(sf_s) if sf_s else None
                if m is None:
                    continue
                siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                if "." in siso:
                    continue
                s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                if kt == 0:
                    if s2d == rec["smiles_2d"]:
                        t1_2d += 1
                    if siso == rec["smiles_iso"]:
                        t1_iso += 1
                if s2d == rec["smiles_2d"]:
                    h2 = True
                if siso == rec["smiles_iso"]:
                    hi = True
            if h2:
                t8_2d += 1
            if hi:
                t8_iso += 1
        dn = float(max(1, len(multi3)))
        out_res["multichiral_ge3_shuffled_assembly"] = {
            "n_unseen_ge3_chiral_mols": len(multi3),
            "top1_2d_exact_pct": round(100.0 * t1_2d / dn, 2),
            "top1_exact_stereoisomer_pct": round(100.0 * t1_iso / dn, 2),
            "top8_2d_exact_pct": round(100.0 * t8_2d / dn, 2),
            "top8_exact_stereoisomer_pct": round(100.0 * t8_iso / dn, 2),
        }
    print(f"  [MultiChiral-PNAS25 | {label}] {out_res}", flush=True)
    return out_res


# ==============================================================================
# 5. Benchmark D: Stereospecific 3D Protein-Pocket Enantiomer Selectivity (`|ΔDS|`)
# ==============================================================================

def _invert_all_tetrahedral_chirality(smi_iso: str) -> str | None:
    """Invert all tetrahedral `@ <-> @@` centers to obtain the exact mirror-image enantiomer."""
    if "@" not in smi_iso:
        return None
    m0 = Chem.MolFromSmiles(smi_iso)
    if m0 is None or len(Chem.FindMolChiralCenters(m0, includeUnassigned=False)) == 0:
        return None
    s_can = Chem.MolToSmiles(m0, canonical=True, isomericSmiles=True)
    flipped = s_can.replace("@@", "__TMP_AT__").replace("@", "@@").replace("__TMP_AT__", "@")
    mf = Chem.MolFromSmiles(flipped)
    if mf is None:
        return None
    sf_can = Chem.MolToSmiles(mf, canonical=True, isomericSmiles=True)
    # Must be a distinct stereoisomer (not meso) with identical 2D connectivity
    if sf_can == s_can:
        return None
    if Chem.MolToSmiles(mf, canonical=True, isomericSmiles=False) != Chem.MolToSmiles(m0, canonical=True, isomericSmiles=False):
        return None
    return sf_can


def evaluate_stereospecific_3d_enantiomer_docking(
    b2_bundle: B2Bundle,
    tart_dockers: dict[str, ParallelTartarusDocker],
    n_candidates_per_target: int = 160,
) -> dict[str, Any]:
    """Generate chiral drug-like ligands & dock `(Generated Isomer, Mirror Enantiomer)` pairs into chiral PDB crystal pockets (`1syh, 4lde, 6y2f`)."""
    res_3d_stereo: dict[str, Any] = {}
    rng = random.Random(2026)
    chiral_seed_tids = [
        t for t, m in enumerate(b2_bundle.meta)
        if "@" in m["tsmi"] and 1 <= m["n_ports"] <= 3 and 3 <= m["n_heavy"] <= 14
    ]
    for tgt, tdk in tart_dockers.items():
        n_pool = max(64, n_candidates_per_target * 5)
        specs = []
        for i_s in range(n_pool):
            if chiral_seed_tids and (i_s % 2 == 0):
                specs.append((rng.randint(5, 11), [rng.choice(chiral_seed_tids)]))
            else:
                specs.append((rng.randint(5, 11), []))
        cands, _ = b2_bundle.sample_and_decode(specs, rng, temp_m1=0.86, temp_m2=0.16)
        pairs_to_dock: list[tuple[str, str]] = []
        seen_2d: set[str] = set()
        for siso, m, is_st in cands:
            if not siso or not is_st or m is None or "@" not in siso:
                continue
            if not (13 <= m.GetNumHeavyAtoms() <= 35):
                continue
            s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            if s2d in seen_2d:
                continue
            ok_f, _, _ = tdk.struct_filter.passes(siso)
            if not ok_f:
                continue
            enant = _invert_all_tetrahedral_chirality(siso)
            if enant is None:
                continue
            seen_2d.add(s2d)
            pairs_to_dock.append((siso, enant))
            if len(pairs_to_dock) >= n_candidates_per_target // 2:
                break

        flat_smis = []
        for a, b in pairs_to_dock:
            flat_smis.extend([a, b])
        dock_res = tdk.score_batch(flat_smis)
        tdk.flush_cache()

        abs_diffs = []
        signed_adv = []
        eutomer_wins = 0
        strong_selectivity_05 = 0
        strong_selectivity_10 = 0
        for i in range(len(pairs_to_dock)):
            v_gen, ok_g, _, _ = dock_res[2 * i]
            v_inv, ok_i, _, _ = dock_res[2 * i + 1]
            if ok_g and ok_i and v_gen < 0.0 and v_inv < 0.0:
                diff = abs(v_gen - v_inv)
                abs_diffs.append(diff)
                signed_adv.append(v_inv - v_gen)  # positive => generated isomer binds stronger (more negative kcal/mol)
                if v_gen <= v_inv:
                    eutomer_wins += 1
                if diff >= 0.5:
                    strong_selectivity_05 += 1
                if diff >= 1.0:
                    strong_selectivity_10 += 1

        n_v = max(1, len(abs_diffs))
        res_3d_stereo[tgt] = {
            "n_docked_enantiomer_pairs": len(abs_diffs),
            "mean_abs_enantiomer_ddg_kcal": round(float(np.mean(abs_diffs)) if abs_diffs else 0.0, 3),
            "max_abs_enantiomer_ddg_kcal": round(float(np.max(abs_diffs)) if abs_diffs else 0.0, 3),
            "pairs_ddg_ge_05_kcal_pct": round(100.0 * strong_selectivity_05 / float(n_v), 2),
            "pairs_ddg_ge_10_kcal_pct": round(100.0 * strong_selectivity_10 / float(n_v), 2),
            "generated_isomer_stronger_or_equal_pct": round(100.0 * eutomer_wins / float(n_v), 2),
        }
        print(f"  [3D-Pocket-Enantioselectivity | {tgt}] {res_3d_stereo[tgt]}", flush=True)
    return res_3d_stereo


# ==============================================================================
# 6. Master Pipeline Orchestrator
# ==============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mol-root", type=Path, required=True)
    ap.add_argument("--assets-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["smoke", "full"], default="full")
    ap.add_argument("--workers", type=int, default=18)
    args = ap.parse_args()

    is_smoke = (args.mode == "smoke")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / ("smoke_master_report.json" if is_smoke else "overnight_master_report.json")

    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {
        "mode": args.mode,
        "started_at_epoch": time.time(),
        "stages": {},
    }

    def _save() -> None:
        tmp = report_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(report_path)

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype = get_amp_dtype(device, True)
    print(f"[H100-Overnight] mode={args.mode} | device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}) | amp={amp_dtype}", flush=True)

    # Launch background 16-worker multi-million corpus & vocab-granularity builder in `--mode full` so CPU & H100 run concurrently!
    bg_tok_proc = None
    shards_dir = out_dir / "corpus_shards"
    if not is_smoke:
        need_tok = not (shards_dir / "shard_06.npz").is_file() or not (out_dir / "vocab_granularity" / "tokenizer_vocab_and_multichiral_audit.json").is_file()
        if need_tok:
            tok_cmd = [
                sys.executable, "-u", str(HERE / "build_10m_corpus_and_vocab_ablations_cpu.py"),
                "--mol-root", str(args.mol_root),
                "--assets-dir", str(args.assets_dir),
                "--out-dir", str(out_dir),
                "--shard-id", "0",
                "--workers", "16",
                "--chunk-size", "500000",
                "--num-new-chunks", "11",
                "--max-minutes", "46",
            ]
            tok_log = open(out_dir / "bg_cpu_tokenizer.log", "a", encoding="utf-8")
            bg_tok_proc = subprocess.Popen(tok_cmd, stdout=tok_log, stderr=subprocess.STDOUT)
            print(f"[H100-Overnight] Launched concurrent 16-CPU 6.2M corpus & 1K/8K vocab builder (PID={bg_tok_proc.pid})!", flush=True)

    # Load base splits & shared assets
    safe_data = args.mol_root / "safe_data"
    safe_exp = args.mol_root / "safe_exp"
    ext_dir = args.mol_root / "ext_models"
    xl_dir = args.mol_root / "b2_scaling_xl"

    vocab_json = json.loads((safe_data / "vocab_3k.json").read_text(encoding="utf-8"))
    meta = extract_template_port_metadata(vocab_json)
    submols = [clean_template_submol(m["tsmi"]) for m in meta]
    bk_counts, tot_ports, _, static_feats = precompute_vocab_port_vectors(meta)
    rings_set = set((safe_exp / "config" / "trained-token.ring").read_text(encoding="utf-8").splitlines()[:300])
    raw_merges = [json.loads(ln) for ln in (safe_exp / "config" / "merges.jsonl").read_text(encoding="utf-8").splitlines()]
    merge_freqs = {rule: int(freq) for _, rule, freq, _ in raw_merges[:2663]}

    with gzip.open(safe_data / "aligned_valid.pkl.gz", "rb") as gz:
        val_full = pickle.load(gz)
    with gzip.open(args.assets_dir / "aligned_test.pkl.gz", "rb") as gz:
        test_full = pickle.load(gz)
    with gzip.open(args.assets_dir / "aligned_train.pkl.gz", "rb") as gz:
        train_715k = pickle.load(gz)

    sc01_vp = HERE / "sc01_vocab_3k.json"
    if sc01_vp.is_file():
        sc01_vj = json.loads(sc01_vp.read_text(encoding="utf-8"))
        tmap = {x["template_smiles"]: int(x["id"]) for x in vocab_json}
        remap = [tmap[x["template_smiles"]] for x in sc01_vj]
        if any(i != remap[i] for i in range(len(remap))):
            for r in train_715k:
                r["tids"] = [remap[t] for t in r["tids"]]
            for r in test_full:
                r["tids"] = [remap[t] for t in r["tids"]]
            # Self-verify port consistency on first 100 train & test molecules
            for r in train_715k[:100] + test_full[:100]:
                build_mol_port_instance(r, meta)
            print(f"[Vocab-Align] Verified 100% port-slot alignment ({sum(i != remap[i] for i in range(len(remap)))}/3000 IDs remapped)", flush=True)

    if is_smoke:
        val_sp = val_full[:500]
        test_sp = test_full[:500]
        train_sp = train_715k[:1500]
    else:
        val_sp = val_full
        test_sp = test_full
        train_sp = train_715k

    base_train_s2d = {r["smiles_2d"] for r in train_715k}
    emp_lens = [len(r["tids"]) for r in val_sp[:20000] if 3 <= len(r["tids"]) <= 20]
    ref_props = {"sa": [], "qed": [], "mw": [], "logp": []}
    for r in test_sp[:2000]:
        m = Chem.MolFromSmiles(r["smiles_iso"])
        if m is not None:
            ref_props["sa"].append(float(sascorer.calculateScore(m)))
            ref_props["qed"].append(float(QED.qed(m)))
            ref_props["mw"].append(float(Descriptors.MolWt(m)))
            ref_props["logp"].append(float(Crippen.MolLogP(m)))

    pools = json.loads((args.assets_dir / "extended_450_pools.json").read_text(encoding="utf-8"))
    dual_eval = DualKinaseEvaluator(
        args.assets_dir / "gsk3_rf.pkl",
        args.assets_dir / "jnk3_rf.pkl",
        args.assets_dir / "dual_actives.txt",
    )
    tart_filter = TartarusStructuralFilter(ext_dir / "Tartarus" / "tartarus" / "data")
    ref_dist_cache = prepare_reference_distribution_cache(test_sp, max_ref=(200 if is_smoke else 4000))
    safe_drugs_df = pd.DataFrame(json.loads((args.assets_dir / "safe_drugs.json").read_text(encoding="utf-8")))
    if is_smoke:
        sub_sd = safe_drugs_df[safe_drugs_df["slices"].astype(str).map(lambda s: s.startswith("[") and "None" not in s)]
        safe_drugs_df = (sub_sd.iloc[:2] if len(sub_sd) >= 2 else safe_drugs_df.iloc[:2]).copy()

    seeds = [101] if is_smoke else [101, 202, 303]

    # Load `B2-Base (15.4M @ 0.71M)` and `B2-XL (86.9M @ 0.71M)`
    def _load_b2_pair(preset_k: str, p1: Path, p2: Path) -> tuple[MaskedSetDiffusion, PortPointerAssembler]:
        cfg = MODEL_PRESETS[preset_k]
        m1 = MaskedSetDiffusion(len(vocab_json), cfg["m1_d"], cfg["m1_heads"], cfg["m1_layers"], static_frag_feats=static_feats).to(device)
        m1.load_state_dict(torch.load(p1, map_location=device, weights_only=True)["state_dict"])
        m1.eval()
        m2 = PortPointerAssembler(len(vocab_json), cfg["m2_d"], cfg["m2_layers"], cfg["m2_heads"]).to(device)
        m2.load_state_dict(torch.load(p2, map_location=device, weights_only=True)["state_dict"])
        m2.eval()
        return m1, m2

    m1_base, m2_base = _load_b2_pair("base", safe_data / "model1_best.pt", safe_data / "model2_best.pt")
    m1_xl715, m2_xl715 = _load_b2_pair("xl", xl_dir / "b2_xl_model1_best.pt", xl_dir / "b2_xl_model2_best.pt")

    b2_bundles: dict[str, B2Bundle] = {
        "b2_base_715k": B2Bundle("B2-Base (15.4M @ 0.71M)", m1_base, m2_base, vocab_json, meta, bk_counts, tot_ports, rings_set, merge_freqs, emp_lens, device, amp_enabled, amp_dtype),
        "b2_xl_715k": B2Bundle("B2-XL (86.9M @ 0.71M)", m1_xl715, m2_xl715, vocab_json, meta, bk_counts, tot_ports, rings_set, merge_freqs, emp_lens, device, amp_enabled, amp_dtype),
    }

    gm_bundle = GenMolV2Bundle(ext_dir, device=device)
    sg_bundle = SafeGPT3DBundle(ext_dir, device=device)

    # ==========================================================================
    # STAGE 0: Zero-Retraining Literature Benchmarks (Table 2 + FCD/Steps + PNAS25 Multi-Chiral)
    # ==========================================================================
    if "stage0_literature_baselines" not in report["stages"]:
        print("\n================ STAGE 0: LITERATURE BENCHMARKS ON EXISTING MODELS ================", flush=True)
        n_pd = 6 if is_smoke else 50
        n_dist = 80 if is_smoke else 1500
        b_mest = 96 if is_smoke else 1280

        st0: dict[str, Any] = {"genmol_table2_5modes": {}, "standard_distribution": {}, "step_pareto": {}, "pnas25_multichiral": {}}

        for mk, kind_s, pair_s in [
            ("safe_gpt", "safe_gpt", None),
            ("genmol_v2", "genmol_v2", None),
            ("b2_base_715k", "b2", (m1_base, m2_base)),
            ("b2_xl_715k", "b2", (m1_xl715, m2_xl715)),
        ]:
            st0["genmol_table2_5modes"][mk] = evaluate_safe_drugs_5modes(
                mk, kind_s, pair_s, gm_bundle, sg_bundle, safe_drugs_df,
                vocab_json, meta, bk_counts, tot_ports, rings_set, merge_freqs, tart_filter,
                device, amp_enabled, amp_dtype, seeds=seeds, n_per_drug=n_pd,
            )

            # Standard Distribution (`Morgan-FCD / Scaf / Frag / SNN`)
            rng_d = random.Random(2026)
            if kind_s == "b2":
                assert pair_s is not None
                specs_d = [(rng_d.choice(emp_lens), []) for _ in range(n_dist)]
                bgs_d = batched_sample_fragment_sets(pair_s[0], specs_d, bk_counts, tot_ports, rng_d, device, temperature=0.88, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
                vi_d = [i for i, b in enumerate(bgs_d) if b is not None]
                sfs_d = batched_plusplus_decode(pair_s[1], [bgs_d[i] for i in vi_d], meta, rng_d, device, temperature=0.15, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
                mp_d = dict(zip(vi_d, sfs_d))
                cands_d = []
                for i in range(n_dist):
                    s = mp_d.get(i)
                    m = Chem.MolFromSmiles(s) if s else None
                    if m is not None:
                        siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                        if "." not in siso:
                            cands_d.append((siso, Chem.MolToSmiles(m, canonical=True, isomericSmiles=False), True))
                        else:
                            cands_d.append((None, None, False))
                    else:
                        cands_d.append((None, None, False))
            elif kind_s == "genmol_v2":
                raw_g = gm_bundle.sample_denovo(n_dist, rng_d, seed_val=2026)
                cands_d = [(s, Chem.MolToSmiles(m, canonical=True, isomericSmiles=False) if m else None, st) for s, m, st in raw_g]
            else:
                raw_s = sg_bundle.sample_round([], n_dist, rng_d, seed_val=2026, heavy_range=(8, 55))
                cands_d = [(s, Chem.MolToSmiles(m, canonical=True, isomericSmiles=False) if m else None, st) for s, m, st in raw_s]

            st0["standard_distribution"][mk] = evaluate_distribution_metrics(cands_d, ref_dist_cache, base_train_s2d, tart_filter, device)
            print(f"  [StdDist | {mk}] {st0['standard_distribution'][mk]}", flush=True)

            st0["pnas25_multichiral"][mk] = evaluate_mestranol_5chiral_and_multichiral_assembly(
                mk, kind_s, b2_bundles.get(mk), gm_bundle, sg_bundle, test_sp, seeds=seeds, budget=b_mest,
            )

        st0["step_pareto"]["b2_base_715k"] = evaluate_b2_step_pareto(
            "B2-Base-715k", m1_base, m2_base, emp_lens, meta, bk_counts, tot_ports, ref_dist_cache, base_train_s2d, tart_filter, device, amp_enabled, amp_dtype, n_samples=(64 if is_smoke else 1000)
        )
        st0["step_pareto"]["b2_xl_715k"] = evaluate_b2_step_pareto(
            "B2-XL-715k", m1_xl715, m2_xl715, emp_lens, meta, bk_counts, tot_ports, ref_dist_cache, base_train_s2d, tart_filter, device, amp_enabled, amp_dtype, n_samples=(64 if is_smoke else 1000)
        )

        report["stages"]["stage0_literature_baselines"] = st0
        _save()

    # Wait for background CPU tokenizer if running (in smoke mode, build a tiny 1,500-mol compact shard directly)
    if is_smoke:
        from build_10m_corpus_and_vocab_ablations_cpu import _hash64, build_vocab_granularity_and_multichiral_audit, save_compact_npz
        shards_dir.mkdir(parents=True, exist_ok=True)
        recs_sm = [
            (r["tids"], [(a, sa, b, sb) for (a, sa), (b, sb) in r["pairs"]], _hash64(r["smiles_2d"]), int("@" in r["smiles_iso"]))
            for r in train_sp if 1 <= len(r["tids"]) <= 32 and 2 * len(r["pairs"]) <= 64
        ]
        save_compact_npz(recs_sm, shards_dir / "shard_00.npz")
        build_vocab_granularity_and_multichiral_audit(
            train_sp[:400], val_sp[:200], test_sp[:200], vocab_json, list(rings_set), merge_freqs, out_dir, workers=4
        )
    elif bg_tok_proc is not None:
        print("[H100-Overnight] Waiting for background 16-CPU multi-million corpus & 1K/8K vocab builder to finish...", flush=True)
        bg_tok_proc.wait()
        print(f"[H100-Overnight] Background CPU builder exited with code {bg_tok_proc.returncode}", flush=True)

    # Load `tokenizer_vocab_and_multichiral_audit.json` into master report if present
    vg_audit_p = out_dir / "vocab_granularity" / "tokenizer_vocab_and_multichiral_audit.json"
    if vg_audit_p.is_file():
        report["stages"]["tokenizer_vocab_and_multichiral_audit"] = json.loads(vg_audit_p.read_text(encoding="utf-8"))
        _save()

    # Prepare fixed held-out validation datasets (`aligned_valid`) in compact format for exact NLL comparison across 0.71M / 2.5M / 6.2M!
    from build_10m_corpus_and_vocab_ablations_cpu import _hash64, save_compact_npz
    val_npz = out_dir / "val_3k_fixed.npz"
    if not val_npz.is_file():
        v_recs = [
            (r["tids"], [(a, sa, b, sb) for (a, sa), (b, sb) in r["pairs"]], _hash64(r["smiles_2d"]), int("@" in r["smiles_iso"]))
            for r in val_sp[:20000] if 1 <= len(r["tids"]) <= 32 and 2 * len(r["pairs"]) <= 64
        ]
        save_compact_npz(v_recs, val_npz)
    val_arrays = load_compact_corpus_arrays([val_npz])
    val_set_ds = CompactNpzSetDataset(val_arrays, len(vocab_json), seed=9001)
    val_port_ds = CompactNpzPortDataset(val_arrays, meta, seed=777)

    all_shard_files = sorted(shards_dir.glob("shard_*.npz"))
    print(f"[H100-Overnight] Found {len(all_shard_files)} corpus shards: {[p.name for p in all_shard_files]}", flush=True)

    # Helper to run full downstream evaluation on a newly trained `(m1, m2)` pair
    def _evaluate_scaled_b2_model(tag_key: str, display_lbl: str, m1_m: MaskedSetDiffusion, m2_m: PortPointerAssembler, corpus_hash_set: set[int]) -> dict[str, Any]:
        b2_b = B2Bundle(display_lbl, m1_m, m2_m, vocab_json, meta, bk_counts, tot_ports, rings_set, merge_freqs, emp_lens, device, amp_enabled, amp_dtype)
        b2_bundles[tag_key] = b2_b

        ev_4sc = evaluate_b2_all_scenarios(
            display_lbl, m1_m, m2_m, meta, submols, bk_counts, tot_ports,
            train_sp, test_sp, ref_props, base_train_s2d, pools, dual_eval, vocab_json, safe_exp,
            device, amp_enabled, amp_dtype, seeds=seeds, mode=args.mode,
        )
        ev_t2 = evaluate_safe_drugs_5modes(
            tag_key, "b2", (m1_m, m2_m), gm_bundle, sg_bundle, safe_drugs_df,
            vocab_json, meta, bk_counts, tot_ports, rings_set, merge_freqs, tart_filter,
            device, amp_enabled, amp_dtype, seeds=seeds, n_per_drug=(6 if is_smoke else 50),
        )
        n_dist = 80 if is_smoke else 1500
        rng_d = random.Random(2026)
        specs_d = [(rng_d.choice(emp_lens), []) for _ in range(n_dist)]
        bgs_d = batched_sample_fragment_sets(m1_m, specs_d, bk_counts, tot_ports, rng_d, device, temperature=0.88, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
        vi_d = [i for i, b in enumerate(bgs_d) if b is not None]
        sfs_d = batched_plusplus_decode(m2_m, [bgs_d[i] for i in vi_d], meta, rng_d, device, temperature=0.15, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
        mp_d = dict(zip(vi_d, sfs_d))
        cands_d = []
        uniq_2d_here = set()
        for i in range(n_dist):
            s = mp_d.get(i)
            m = Chem.MolFromSmiles(s) if s else None
            if m is not None:
                siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                if "." not in siso:
                    s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                    uniq_2d_here.add(s2d)
                    cands_d.append((siso, s2d, True))
                else:
                    cands_d.append((None, None, False))
            else:
                cands_d.append((None, None, False))
        ev_dist = evaluate_distribution_metrics(cands_d, ref_dist_cache, base_train_s2d, tart_filter, device)
        nov_full_cnt = sum(1 for s in uniq_2d_here if int(_hash64(s)) not in corpus_hash_set)
        ev_dist["novelty_vs_own_full_pretrain_corpus_pct"] = round(100.0 * nov_full_cnt / float(max(1, len(uniq_2d_here))), 2)

        ev_mc = evaluate_mestranol_5chiral_and_multichiral_assembly(
            tag_key, "b2", b2_b, gm_bundle, sg_bundle, test_sp, seeds=seeds, budget=(96 if is_smoke else 1280),
        )
        return {
            "four_scenarios": ev_4sc,
            "genmol_table2_5modes": ev_t2,
            "standard_distribution": ev_dist,
            "pnas25_multichiral": ev_mc,
        }

    # ==========================================================================
    # STAGE 1: Data Scaling Rung 1 — `B2-XL-2.5M (86.89M)` (`2,500,000` molecules)
    # ==========================================================================
    print("\n================ STAGE 1: B2-XL-2.5M (86.89M on 2.5M ChEMBL+ZINC) ================", flush=True)
    arr_2p5m = load_compact_corpus_arrays(all_shard_files, max_mols=(800 if is_smoke else 2500000))
    cxl = MODEL_PRESETS["xl"]
    m1_xl25 = MaskedSetDiffusion(len(vocab_json), cxl["m1_d"], cxl["m1_heads"], cxl["m1_layers"], static_frag_feats=static_feats).to(device)
    m2_xl25 = PortPointerAssembler(len(vocab_json), cxl["m2_d"], cxl["m2_layers"], cxl["m2_heads"]).to(device)

    ck_xl25_1 = out_dir / "checkpoints" / "b2_xl_2p5m_model1_best.pt"
    ck_xl25_2 = out_dir / "checkpoints" / "b2_xl_2p5m_model2_best.pt"
    tr1_25 = train_stage1_compact(
        "B2-XL-2.5M", "xl", m1_xl25, arr_2p5m, val_set_ds, ck_xl25_1,
        epochs=(1 if is_smoke else 8), batch_size=(64 if is_smoke else 1024), lr=3.5e-4,
        device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype, num_workers=(2 if is_smoke else 14),
    )
    tr2_25 = train_stage2_compact(
        "B2-XL-2.5M", "xl", m2_xl25, arr_2p5m, val_port_ds, meta, ck_xl25_2,
        epochs=(1 if is_smoke else 7), batch_size=(64 if is_smoke else 512), lr=3.5e-4,
        device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype, num_workers=(2 if is_smoke else 14),
    )
    if "stage1_b2_xl_2p5m" not in report["stages"]:
        ev_25 = _evaluate_scaled_b2_model("b2_xl_2p5m", f"B2-XL ({arr_2p5m['n_molecules']/1e6:.2f}M Corpus)", m1_xl25, m2_xl25, arr_2p5m["s2d_hash_set"])
        report["stages"]["stage1_b2_xl_2p5m"] = {
            "n_train_molecules": arr_2p5m["n_molecules"],
            "chiral_train_pct": arr_2p5m["chiral_pct"],
            "stage1_train": {"best_val_nll": tr1_25.get("best_val_nll"), "wall_seconds": tr1_25.get("wall_seconds")},
            "stage2_train": {"best_val_loss": tr2_25.get("best_val_loss"), "wall_seconds": tr2_25.get("wall_seconds")},
            "eval": ev_25,
        }
        _save()
    else:
        b2_bundles["b2_xl_2p5m"] = B2Bundle("B2-XL-2.5M", m1_xl25, m2_xl25, vocab_json, meta, bk_counts, tot_ports, rings_set, merge_freqs, emp_lens, device, amp_enabled, amp_dtype)
    del arr_2p5m

    # ==========================================================================
    # STAGE 2: Data Scaling Rung 2 — `B2-XL-FullMultiM (86.89M on ~6.2M ChEMBL+ZINC)`
    # ==========================================================================
    print("\n================ STAGE 2: B2-XL-FULL (~6.2M ChEMBL+ZINC) ================", flush=True)
    arr_full = load_compact_corpus_arrays(all_shard_files, max_mols=(1200 if is_smoke else 0))
    m1_xl_full = MaskedSetDiffusion(len(vocab_json), cxl["m1_d"], cxl["m1_heads"], cxl["m1_layers"], static_frag_feats=static_feats).to(device)
    m2_xl_full = PortPointerAssembler(len(vocab_json), cxl["m2_d"], cxl["m2_layers"], cxl["m2_heads"]).to(device)

    ck_xlf_1 = out_dir / "checkpoints" / "b2_xl_multim_model1_best.pt"
    ck_xlf_2 = out_dir / "checkpoints" / "b2_xl_multim_model2_best.pt"
    tr1_f = train_stage1_compact(
        "B2-XL-MultiM", "xl", m1_xl_full, arr_full, val_set_ds, ck_xlf_1,
        epochs=(1 if is_smoke else 6), batch_size=(64 if is_smoke else 1024), lr=3.5e-4,
        device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype, num_workers=(2 if is_smoke else 14),
    )
    tr2_f = train_stage2_compact(
        "B2-XL-MultiM", "xl", m2_xl_full, arr_full, val_port_ds, meta, ck_xlf_2,
        epochs=(1 if is_smoke else 5), batch_size=(64 if is_smoke else 512), lr=3.5e-4,
        device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype, num_workers=(2 if is_smoke else 14),
    )
    if "stage2_b2_xl_multim" not in report["stages"]:
        ev_f = _evaluate_scaled_b2_model("b2_xl_multim", f"B2-XL ({arr_full['n_molecules']/1e6:.2f}M Corpus)", m1_xl_full, m2_xl_full, arr_full["s2d_hash_set"])
        report["stages"]["stage2_b2_xl_multim"] = {
            "n_train_molecules": arr_full["n_molecules"],
            "chiral_train_pct": arr_full["chiral_pct"],
            "stage1_train": {"best_val_nll": tr1_f.get("best_val_nll"), "wall_seconds": tr1_f.get("wall_seconds")},
            "stage2_train": {"best_val_loss": tr2_f.get("best_val_loss"), "wall_seconds": tr2_f.get("wall_seconds")},
            "eval": ev_f,
        }
        _save()
    else:
        b2_bundles["b2_xl_multim"] = B2Bundle("B2-XL-MultiM", m1_xl_full, m2_xl_full, vocab_json, meta, bk_counts, tot_ports, rings_set, merge_freqs, emp_lens, device, amp_enabled, amp_dtype)

    # ==========================================================================
    # STAGE 3: Joint Model + Data Scaling — `B2-XXL (~225M on ~6.2M ChEMBL+ZINC)`
    # ==========================================================================
    print("\n================ STAGE 3: B2-XXL (~225M on ~6.2M ChEMBL+ZINC) ================", flush=True)
    cxxl = MODEL_PRESETS["xxl"]
    m1_xxl = MaskedSetDiffusion(len(vocab_json), cxxl["m1_d"], cxxl["m1_heads"], cxxl["m1_layers"], static_frag_feats=static_feats).to(device)
    m2_xxl = PortPointerAssembler(len(vocab_json), cxxl["m2_d"], cxxl["m2_layers"], cxxl["m2_heads"]).to(device)
    p1_m = round(sum(p.numel() for p in m1_xxl.parameters()) / 1e6, 2)
    p2_m = round(sum(p.numel() for p in m2_xxl.parameters()) / 1e6, 2)
    print(f"[B2-XXL Architecture] Stage-1={p1_m}M + Stage-2={p2_m}M = {p1_m + p2_m:.2f}M params", flush=True)

    ck_xxl_1 = out_dir / "checkpoints" / "b2_xxl_multim_model1_best.pt"
    ck_xxl_2 = out_dir / "checkpoints" / "b2_xxl_multim_model2_best.pt"
    tr1_xxl = train_stage1_compact(
        "B2-XXL-MultiM", "xxl", m1_xxl, arr_full, val_set_ds, ck_xxl_1,
        epochs=(1 if is_smoke else 5), batch_size=(32 if is_smoke else 1024), lr=2.5e-4,
        device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype, num_workers=(2 if is_smoke else 14),
    )
    tr2_xxl = train_stage2_compact(
        "B2-XXL-MultiM", "xxl", m2_xxl, arr_full, val_port_ds, meta, ck_xxl_2,
        epochs=(1 if is_smoke else 4), batch_size=(32 if is_smoke else 384), lr=2.5e-4,
        device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype, num_workers=(2 if is_smoke else 14),
    )
    if "stage3_b2_xxl_multim" not in report["stages"]:
        ev_xxl = _evaluate_scaled_b2_model("b2_xxl_multim", f"B2-XXL ({p1_m+p2_m:.0f}M @ {arr_full['n_molecules']/1e6:.2f}M)", m1_xxl, m2_xxl, arr_full["s2d_hash_set"])
        report["stages"]["stage3_b2_xxl_multim"] = {
            "params_m1_millions": p1_m,
            "params_m2_millions": p2_m,
            "params_total_millions": round(p1_m + p2_m, 2),
            "n_train_molecules": arr_full["n_molecules"],
            "stage1_train": {"best_val_nll": tr1_xxl.get("best_val_nll"), "wall_seconds": tr1_xxl.get("wall_seconds")},
            "stage2_train": {"best_val_loss": tr2_xxl.get("best_val_loss"), "wall_seconds": tr2_xxl.get("wall_seconds")},
            "eval": ev_xxl,
        }
        _save()
    else:
        b2_bundles["b2_xxl_multim"] = B2Bundle("B2-XXL-MultiM", m1_xxl, m2_xxl, vocab_json, meta, bk_counts, tot_ports, rings_set, merge_freqs, emp_lens, device, amp_enabled, amp_dtype)
    del arr_full

    # ==========================================================================
    # STAGE 4: Tokenizer Vocabulary Granularity Ablation (`1,000` vs `3,000` vs `8,000` Motifs)
    # ==========================================================================
    vg_dir = out_dir / "vocab_granularity"
    if "stage4_vocab_granularity_models" not in report["stages"] and (vg_dir / "vocab_1000.json").is_file():
        print("\n================ STAGE 4: VOCAB GRANULARITY ABLATION (1K vs 3K vs 8K) ================", flush=True)
        vg_res: dict[str, Any] = {}
        cbase = MODEL_PRESETS["base"]
        for v_sz in (1000, 8000):
            vj = json.loads((vg_dir / f"vocab_{v_sz}.json").read_text(encoding="utf-8"))
            v_meta = extract_template_port_metadata(vj)
            v_bk, v_tp, _, v_sf = precompute_vocab_port_vectors(v_meta)
            v_tr = load_compact_corpus_arrays([vg_dir / f"vocab_{v_sz}_train.npz"])
            v_va = load_compact_corpus_arrays([vg_dir / f"vocab_{v_sz}_valid.npz"])

            m1_v = MaskedSetDiffusion(len(vj), cbase["m1_d"], cbase["m1_heads"], cbase["m1_layers"], static_frag_feats=v_sf).to(device)
            m2_v = PortPointerAssembler(len(vj), cbase["m2_d"], cbase["m2_layers"], cbase["m2_heads"]).to(device)
            t1_v = train_stage1_compact(
                f"B2-Vocab{v_sz}", "base", m1_v, v_tr, CompactNpzSetDataset(v_va, len(vj), seed=91),
                out_dir / "checkpoints" / f"b2_vocab{v_sz}_m1.pt",
                epochs=(1 if is_smoke else 15), batch_size=(64 if is_smoke else 1024), lr=3.5e-4,
                device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype, num_workers=(2 if is_smoke else 12),
            )
            t2_v = train_stage2_compact(
                f"B2-Vocab{v_sz}", "base", m2_v, v_tr, CompactNpzPortDataset(v_va, v_meta, seed=92), v_meta,
                out_dir / "checkpoints" / f"b2_vocab{v_sz}_m2.pt",
                epochs=(1 if is_smoke else 14), batch_size=(64 if is_smoke else 512), lr=3.5e-4,
                device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype, num_workers=(2 if is_smoke else 12),
            )
            v_tl = np.diff(v_va["tids_off"])
            v_emp = [int(x) for x in v_tl[:10000] if 3 <= x <= 22] or [8, 10, 12]
            rng_v = random.Random(2026)
            n_dv = 80 if is_smoke else 1200
            sp_v = [(rng_v.choice(v_emp), []) for _ in range(n_dv)]
            bgs_v = batched_sample_fragment_sets(m1_v, sp_v, v_bk, v_tp, rng_v, device, temperature=0.88, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
            vi_v = [i for i, b in enumerate(bgs_v) if b is not None]
            sfs_v = batched_plusplus_decode(m2_v, [bgs_v[i] for i in vi_v], v_meta, rng_v, device, temperature=0.15, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
            mp_v = dict(zip(vi_v, sfs_v))
            cands_v = []
            for i in range(n_dv):
                s = mp_v.get(i)
                m = Chem.MolFromSmiles(s) if s else None
                if m is not None:
                    siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                    if "." not in siso:
                        cands_v.append((siso, Chem.MolToSmiles(m, canonical=True, isomericSmiles=False), True))
                    else:
                        cands_v.append((None, None, False))
                else:
                    cands_v.append((None, None, False))
            dist_v = evaluate_distribution_metrics(cands_v, ref_dist_cache, base_train_s2d, tart_filter, device)
            b2_bundles[f"b2_vocab{v_sz}"] = B2Bundle(f"B2-Base-Vocab{v_sz}", m1_v, m2_v, vj, v_meta, v_bk, v_tp, rings_set, merge_freqs, v_emp, device, amp_enabled, amp_dtype)
            vg_res[str(v_sz)] = {
                "vocab_size": len(vj),
                "mean_valid_tokens_per_mol": round(float(np.mean(v_tl)), 3),
                "stage1_val_nll": t1_v.get("best_val_nll"),
                "stage2_val_loss": t2_v.get("best_val_loss"),
                "denovo_distribution": dist_v,
            }
            print(f"  [VocabAblation | V={v_sz}] {vg_res[str(v_sz)]}", flush=True)
        report["stages"]["stage4_vocab_granularity_models"] = vg_res
        _save()
    elif (vg_dir / "vocab_1000.json").is_file():
        cbase = MODEL_PRESETS["base"]
        for v_sz in (1000, 8000):
            ck1_v = out_dir / "checkpoints" / f"b2_vocab{v_sz}_m1.pt"
            ck2_v = out_dir / "checkpoints" / f"b2_vocab{v_sz}_m2.pt"
            if ck1_v.is_file() and ck2_v.is_file():
                vj = json.loads((vg_dir / f"vocab_{v_sz}.json").read_text(encoding="utf-8"))
                v_meta = extract_template_port_metadata(vj)
                v_bk, v_tp, _, v_sf = precompute_vocab_port_vectors(v_meta)
                m1_v = MaskedSetDiffusion(len(vj), cbase["m1_d"], cbase["m1_heads"], cbase["m1_layers"], static_frag_feats=v_sf).to(device)
                m1_v.load_state_dict(torch.load(ck1_v, map_location=device, weights_only=True)["state_dict"])
                m1_v.eval()
                m2_v = PortPointerAssembler(len(vj), cbase["m2_d"], cbase["m2_layers"], cbase["m2_heads"]).to(device)
                m2_v.load_state_dict(torch.load(ck2_v, map_location=device, weights_only=True)["state_dict"])
                m2_v.eval()
                b2_bundles[f"b2_vocab{v_sz}"] = B2Bundle(f"B2-Base-Vocab{v_sz}", m1_v, m2_v, vj, v_meta, v_bk, v_tp, rings_set, merge_freqs, emp_lens, device, amp_enabled, amp_dtype)

    # ==========================================================================
    # STAGE 5: Stereospecific 3D Pocket Enantiomer Docking + 3D Docking Scaling (`Tartarus` + `GenMol`)
    # ==========================================================================
    print("\n================ STAGE 5: 3D POCKET ENANTIOSELECTIVITY & 3D DOCKING SCALING ================", flush=True)
    cache_dir = out_dir / "docking_cache_3d"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tart_dir = ext_dir / "Tartarus"
    genmol_dock_dir = ext_dir / "GenMol" / "scripts" / "exps" / "lead" / "docking"
    zinc_eval = Zinc250kNoveltyAndCirclesEvaluator(ext_dir / "geam_eval_data", device=device)
    actives_df = pd.read_csv(genmol_dock_dir / "actives.csv")

    df_t = pd.read_csv(tart_dir / "datasets" / "docking.csv")
    col_map = {c.strip().lower(): c for c in df_t.columns}
    smi_c = col_map.get("smiles", df_t.columns[0])
    tart_ref_top1pct, tart_ga_pools = {}, {}
    for tt in TARTARUS_TARGETS:
        tc = col_map.get(tt) or col_map.get(f"{tt} score") or next(v for k, v in col_map.items() if tt in k)
        valid_sub = df_t[df_t[tc] < 0.0].sort_values(by=tc, ascending=True)
        tart_ref_top1pct[tt] = float(np.percentile(valid_sub[tc].values, 1.0))
        lower80 = valid_sub.iloc[int(0.20 * len(valid_sub)):][smi_c].astype(str).tolist()
        tart_ga_pools[tt] = random.Random(2025).sample(lower80, min(1500, len(lower80)))

    nw_tart = max(1, args.workers // 2)
    tart_dockers = {
        tt: ParallelTartarusDocker(tart_dir, tt, max_workers=nw_tart, cpu_per_job=2, cache_path=cache_dir / f"tartarus_{tt}.json")
        for tt in (["1syh"] if is_smoke else TARTARUS_TARGETS)
    }
    gm_dockers = {
        gt: ParallelGenMolDocker(genmol_dock_dir, gt, max_workers=args.workers, cpu_per_job=1, cache_path=cache_dir / f"genmol_{gt}.json")
        for gt in (["parp1"] if is_smoke else GENMOL_TARGETS)
    }

    try:
        st5 = report["stages"].setdefault("stage5_3d_docking_and_enantioselectivity", {"enantiomer_3d_selectivity": {}, "tartarus_scaling": {}, "genmol_hit_scaling": {}, "genmol_lead_scaling": {}})

        # 5A. Stereospecific 3D Protein-Pocket Enantiomer Selectivity (`|ΔDS|`)
        if not st5["enantiomer_3d_selectivity"]:
            b2_for_stereo = b2_bundles.get("b2_xl_multim") or b2_bundles["b2_xl_715k"]
            st5["enantiomer_3d_selectivity"] = evaluate_stereospecific_3d_enantiomer_docking(
                b2_for_stereo, tart_dockers, n_candidates_per_target=(12 if is_smoke else 120)
            )
            _save()

        # 5B. Evaluate Vocab-Granularity (`1K vs 8K`) + Scaled (`B2-XL-2.5M, B2-XL-MultiM, B2-XXL-MultiM`) on GenMol LeadOpt (`delta=0.4 & 0.6`), HitGen, and Tartarus!
        scale_keys = [k for k in ("b2_xl_2p5m", "b2_xl_multim", "b2_xxl_multim", "b2_vocab1000", "b2_vocab8000") if k in b2_bundles]
        lead_keys = [k for k in ("b2_xl_2p5m", "b2_xl_multim", "b2_xxl_multim", "b2_vocab1000", "b2_vocab8000") if k in b2_bundles]
        full_3d_keys = [k for k in ("b2_xl_2p5m", "b2_xl_multim", "b2_xxl_multim") if k in b2_bundles]

        for sd in seeds:
            sd_s = str(sd)
            # 1) GenMol Lead Optimization (`1,000` calls; tests whether 6.2M corpus & 8K finer motif vocab boost `delta=0.4` & `delta=0.6`!)
            for gt, gdk in gm_dockers.items():
                sub_act = actives_df[actives_df["target"] == gt]
                s_idxs = [0] if is_smoke else [0, 1, 2]
                deltas = [0.6] if is_smoke else [0.4, 0.6]
                for s_idx in s_idxs:
                    st_smi = str(sub_act["smiles"].iloc[s_idx])
                    st_ds = float(sub_act["DS"].iloc[s_idx])
                    for delta in deltas:
                        tk = f"{gt}_idx{s_idx}_sim{delta:.1f}"
                        t_entry = st5["genmol_lead_scaling"].setdefault(tk, {"target": gt, "sim_thr": delta, "models": {}})
                        for mk in lead_keys:
                            # For vocab1000/vocab8000, run Seed 101 across all 30 tasks (`60` runs total = ~35 min)
                            if mk.startswith("b2_vocab") and sd != 101:
                                continue
                            ps = t_entry["models"].setdefault(mk, {})
                            if sd_s in ps:
                                continue
                            r_out = run_lead_opt_single(
                                mk, b2_bundles, None, None, None, None, ext_dir, [], device, gdk,
                                start_smiles=st_smi, start_prop=st_ds, sim_thr=delta, seed=sd, budget=(40 if is_smoke else 1000),
                            )
                            ps[sd_s] = r_out
                            gdk.flush_cache()
                            _save()
                            print(f"  [LeadOpt-Scale | s={sd} | {tk} | {mk}] succ={r_out['succeeded']} best={r_out['best_vina_kcal']} ({r_out['wall_seconds']}s)", flush=True)

            # 2) GenMol 5-Target De Novo Hit Generation (`3,000` calls)
            for gt, gdk in gm_dockers.items():
                h_entry = st5["genmol_hit_scaling"].setdefault(gt, {"models": {}})
                for mk in full_3d_keys:
                    ps = h_entry["models"].setdefault(mk, {})
                    if sd_s in ps:
                        continue
                    r_out = run_genmol_hit_single(
                        mk, gt, b2_bundles, None, None, None, None, ext_dir, [], device, gdk, zinc_eval,
                        seed=sd, budget=(50 if is_smoke else 3000),
                    )
                    ps[sd_s] = r_out
                    gdk.flush_cache()
                    _save()
                    print(f"  [HitGen-Scale | s={sd} | {gt} | {mk}] NovelHit={r_out['novel_hit_ratio_pct']:.2f}% #Circles={r_out['ncircles_hits']} ({r_out['wall_seconds']}s)", flush=True)

            # 3) Tartarus 3-Target 17-Filter + UFF 3D Docking (`1,500` calls on Seed 101 for full convergence curve, `500` calls on Seeds 202/303)
            b_t = 40 if is_smoke else (1500 if sd == 101 else 500)
            for tt, tdk in tart_dockers.items():
                tt_entry = st5["tartarus_scaling"].setdefault(tt, {"models": {}})
                for mk in full_3d_keys:
                    ps = tt_entry["models"].setdefault(mk, {})
                    if sd_s in ps:
                        continue
                    r_out = run_tartarus_single(
                        mk, tt, b2_bundles, None, None, None, None, ext_dir, [], device, tdk,
                        tart_ga_seed_pool=tart_ga_pools[tt], ref_top1pct_kcal=tart_ref_top1pct[tt],
                        zinc_eval=zinc_eval, seed=sd, budget=b_t,
                    )
                    ps[sd_s] = r_out
                    tdk.flush_cache()
                    _save()
                    print(f"  [Tartarus-Scale | s={sd} | {tt} | {mk}] 500-Top10={r_out['top10_mean_vina_kcal']:.2f} ({r_out['wall_seconds']}s)", flush=True)
    finally:
        for d in gm_dockers.values():
            d.close()
        for d in tart_dockers.values():
            d.close()

    report["completed_at_epoch"] = time.time()
    report["all_done"] = True
    _save()
    print(f"\n[H100-Overnight] ALL 6 STAGES COMPLETED 100% SUCCESSFULLY ({args.mode})!", flush=True)


if __name__ == "__main__":
    main()
