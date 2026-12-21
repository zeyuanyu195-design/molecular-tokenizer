"""Module 2: First-Principles Backbone Ablation on 1x H100 80GB (`M1` vs `M2` vs `M3` vs `M4`).

Answers Professor Liu's Questions 2 & 3 under strict parameter (~15.4M), data (ChEMBL-35 aligned split),
and epoch (25 epochs, bf16) controls:
  - `M1` (`Orig-NPE + Single-Stage Graph DiT`, ~15.33M):
      Original unported 3k NPE without stereo slots + Single-Stage Authentic Graph DiT.
  - `M2` (`Chiral-NPE + Single-Stage Graph DiT`, ~15.55M):
      High-compression lossless Chiral-NPE + Single-Stage Authentic Graph DiT (`(X, E, pos, slot)` joint).
  - `M3` (`Chiral-NPE + Two-Stage Motif-Set DiT + Chiral Edge DiT`, ~15.66M = 11.22M + 4.44M):
      High-compression lossless Chiral-NPE + Two-Stage (`MaskedSetDiffusion` + `PermEquivariantChiralEdgeGraphDiT`).
  - `M4` (`Port-NPE + Two-Stage Motif-Set DiT + Bijective Port Pointer`, 15.43M = 11.22M + 4.22M):
      Port-embedded 3k NPE + Two-Stage (`MaskedSetDiffusion` + `PortPointerAssembler`).

Evaluations (3 seeds `[101, 202, 303]`):
  - `Eval 2A`: Unconditional De Novo Generation (validity [raw & valence-projected], Morgan-FCD, Frag, Scaf,
               chiral molecule fraction vs ground-truth ChEMBL-35 test, QED, SA, throughput).
  - `Eval 2B`: Shuffled Ground-Truth Motif Set Edge Decoding (400 general + 400 chiral unseen molecules).
  - `Eval 2C`: Unified-Atom Chiral Core Completion on (i) 120 unseen ChEMBL-35 chiral cores and
               (ii) Wikipedia `Enantiopure_drug` clinical chiral cores (`useChirality=False` vs `True`).
  - `Eval 2D`: Unified-Atom Multi-Pharmacophore Co-Retention (`k = 1, 2, 3`, 180 unseen tasks).
"""
from __future__ import annotations

import argparse
import functools
import gzip
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
if not hasattr(np, "_core"):
    import numpy.core as _np_core
    sys.modules.setdefault("numpy._core", _np_core)
    for _sub in ("multiarray", "numeric", "umath", "_multiarray_umath", "fromnumeric", "shape_base"):
        if hasattr(_np_core, _sub):
            sys.modules.setdefault(f"numpy._core.{_sub}", getattr(_np_core, _sub))

import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from torch.utils.data import DataLoader, Dataset

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "upstream") not in sys.path:
    sys.path.insert(0, str(HERE / "upstream"))

from batched_inference import batched_plusplus_decode, batched_sample_fragment_sets  # noqa: E402
from chiral_npe_models import (  # noqa: E402
    ChiralFactorizedMarginalDiffusion,
    ChiralGraphDiTSingleStage,
    PermEquivariantChiralEdgeGraphDiT,
    compute_chiral_demodiff_loss,
    precompute_motif_atom_free_valence,
    sample_chiral_graphdit_batch,
)
from codec_chiral_npe import (  # noqa: E402
    NUM_BT_CLASSES,
    NUM_POS_CLASSES,
    NUM_SLOT_CLASSES,
    ChiralNPECodec,
)
from codec_ported_safe import assemble_safe_plusplus  # noqa: E402
from docking_oracles_3d import TartarusStructuralFilter  # noqa: E402
from models import (  # noqa: E402
    MODEL_PRESETS,
    MaskedSetDiffusion,
    PortPointerAssembler,
    extract_template_port_metadata,
    get_amp_dtype,
    precompute_vocab_port_vectors,
)
from oracles_and_mining import clean_template_submol  # noqa: E402
from run_h100_overnight_master import (  # noqa: E402
    encode_ported_anchor_to_vocab_ids,
    evaluate_distribution_metrics,
    prepare_reference_distribution_cache,
)
from run_module1_chiral_npe_benchmark import WIKI_ENANTIOPURE_26  # noqa: E402

_ENC_CODEC: ChiralNPECodec | None = None


def _init_enc_worker(token_prefix: str):
    global _ENC_CODEC
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    RDLogger.DisableLog("rdApp.*")
    _ENC_CODEC = ChiralNPECodec(token_prefix)


def _encode_split_chunk(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in recs:
        smi = r.get("smiles_iso", "")
        if not smi or "." in smi:
            continue
        tids_p = r.get("tids", [])
        if not (1 <= len(tids_p) <= 32):
            continue
        enc = _ENC_CODEC.encode(smi)
        if enc is None:
            continue
        L = len(enc["node_types"])
        if not (1 <= L <= 32):
            continue
        # Store compact numpy arrays
        x_arr = np.asarray(enc["node_types"], dtype=np.uint16)
        e_arr = np.asarray(enc["edges"], dtype=np.uint8) if enc["edges"] else np.zeros((0, 7), dtype=np.uint8)
        out.append({
            "cid": r.get("cid", ""),
            "smiles_iso": enc["canon_iso"],
            "smiles_2d": enc["canon_2d"],
            "x": x_arr,
            "edges": e_arr,
            "port_tids": np.asarray(tids_p, dtype=np.uint16),
            "port_pairs": r.get("pairs", []),
        })
    return out


def build_or_load_chiral_npe_splits(
    token_prefix: str,
    aligned_train_pkl: Path,
    aligned_valid_pkl: Path,
    aligned_test_pkl: Path,
    ported_vocab_json: list[dict[str, Any]],
    cache_file: Path,
    workers: int,
    smoke: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    if not smoke and cache_file.is_file():
        t0 = time.time()
        print(f"[Module2-Cache] Loading cached Chiral-NPE splits from {cache_file}...", flush=True)
        with gzip.open(cache_file, "rb") as gz:
            data = pickle.load(gz)
        print(
            f"[Module2-Cache] Loaded train={len(data['train']):,}, valid={len(data['valid']):,}, "
            f"test={len(data['test']):,} in {time.time()-t0:.1f}s",
            flush=True,
        )
        return data

    # Check sc01 remap for `aligned_train` & `aligned_test`
    sc01_vp = HERE / "sc01_vocab_3k.json"
    remap = None
    if sc01_vp.is_file():
        sc01_vj = json.loads(sc01_vp.read_text(encoding="utf-8"))
        tmap = {x["template_smiles"]: int(x["id"]) for x in ported_vocab_json}
        cand_map = [tmap[x["template_smiles"]] for x in sc01_vj]
        if any(i != cand_map[i] for i in range(len(cand_map))):
            remap = cand_map

    splits_out: dict[str, list[dict[str, Any]]] = {}
    if sys.platform != "win32":
        _init_enc_worker(token_prefix)
        ctx = mp.get_context("fork")
        pool_init, pool_args = None, ()
    else:
        ctx = mp.get_context("spawn")
        pool_init, pool_args = _init_enc_worker, (token_prefix,)
    with ctx.Pool(processes=workers, initializer=pool_init, initargs=pool_args) as pool:
        for sp_name, pkl_p, do_remap, cap in (
            ("train", aligned_train_pkl, True, 4000 if smoke else 0),
            ("valid", aligned_valid_pkl, False, 600 if smoke else 0),
            ("test", aligned_test_pkl, True, 800 if smoke else 0),
        ):
            t0 = time.time()
            with gzip.open(pkl_p, "rb") as gz:
                raw_recs = pickle.load(gz)
            if cap > 0:
                raw_recs = raw_recs[:cap]
            if do_remap and remap is not None:
                for r in raw_recs:
                    if "tids" in r:
                        r["tids"] = [remap[t] for t in r["tids"]]
            csz = 1000
            chunks = [raw_recs[i : i + csz] for i in range(0, len(raw_recs), csz)]
            enc_list = []
            for part in pool.imap(_encode_split_chunk, chunks):
                enc_list.extend(part)
            splits_out[sp_name] = enc_list
            print(f"[Module2-Cache] Encoded {sp_name}: {len(enc_list):,}/{len(raw_recs):,} in {time.time()-t0:.1f}s", flush=True)

    if not smoke:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = cache_file.with_suffix(".tmp")
        with gzip.open(tmp_p, "wb", compresslevel=3) as gz:
            pickle.dump(splits_out, gz, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_p.replace(cache_file)
        print(f"[Module2-Cache] Saved cache to {cache_file}", flush=True)
    return splits_out


def compute_marginals_and_static_feats(
    train_recs: list[dict[str, Any]],
    codec: ChiralNPECodec,
    free_val_table: np.ndarray,
    orig_npe_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    x_cnt = np.ones((3000,), dtype=np.float64)
    e_cnt = np.ones((NUM_BT_CLASSES,), dtype=np.float64)
    p_cnt = np.ones((NUM_POS_CLASSES,), dtype=np.float64)
    s_cnt = np.ones((NUM_SLOT_CLASSES,), dtype=np.float64)
    if orig_npe_mode:
        e_cnt[4:] = 1e-8  # Orig-NPE has no DOUBLE_CIS / DOUBLE_TRANS edge classes
    emp_lens: list[int] = []

    for r in train_recs:
        x = r["x"]
        L = len(x)
        if 2 <= L <= 24:
            emp_lens.append(L)
        for vid in x:
            x_cnt[int(vid)] += 1.0
        n_pairs = L * (L - 1)
        ed = r["edges"]
        n_act = len(ed)
        e_cnt[0] += max(0, n_pairs - 2 * n_act)
        for row in ed:
            bt_code = int(row[2])
            if orig_npe_mode and bt_code in (3, 4):
                bt_code = 1  # collapse stereogenic double bond -> plain DOUBLE
            e_cls = min(NUM_BT_CLASSES - 1, bt_code + 1)
            e_cnt[e_cls] += 2.0
            p_cnt[min(NUM_POS_CLASSES - 1, int(row[3]) + 1)] += 1.0
            p_cnt[min(NUM_POS_CLASSES - 1, int(row[4]) + 1)] += 1.0
            if not orig_npe_mode:
                s_cnt[min(NUM_SLOT_CLASSES - 1, int(row[5]))] += 1.0
                s_cnt[min(NUM_SLOT_CLASSES - 1, int(row[6]))] += 1.0
            else:
                s_cnt[0] += 2.0

    # Static 6D motif node features `(3001, 6)` (row 3000 = [MASK] zeros for MaskedSetDiffusion)
    static_feats = np.zeros((3001, 6), dtype=np.float32)
    for vid, vm in enumerate(codec.cached_mols):
        na = vm.GetNumAtoms()
        fv_sum = float(free_val_table[vid].sum())
        n_rings = Chem.rdMolDescriptors.CalcNumRings(vm)
        n_chi = sum(
            1 for a in vm.GetAtoms()
            if a.GetChiralTag() in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        )
        n_het = sum(1 for a in vm.GetAtoms() if a.GetAtomicNum() not in (1, 6))
        mw = Chem.Descriptors.MolWt(vm)
        static_feats[vid] = [na / 20.0, fv_sum / 12.0, n_rings / 3.0, n_chi / 3.0, n_het / 6.0, mw / 250.0]

    return x_cnt, e_cnt, p_cnt, s_cnt, static_feats, emp_lens


class ChiralGraphDataset(Dataset):
    """Permutation-augmented Graph-DiT dataset for `M1`, `M2`, and `M3-Stage2`."""

    def __init__(self, recs: list[dict[str, Any]], orig_npe_mode: bool = False, seed: int = 2026):
        self.recs = recs
        self.orig_npe_mode = orig_npe_mode
        self.seed = seed

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, idx: int):
        r = self.recs[idx]
        x = r["x"]
        L = len(x)
        rng = random.Random(self.seed + idx * 7919 + int(time.time() * 1000) % 104729)
        perm = list(range(L))
        rng.shuffle(perm)
        inv = [0] * L
        for ni, oi in enumerate(perm):
            inv[oi] = ni

        x_perm = np.asarray([int(x[oi]) for oi in perm], dtype=np.int64)
        ed = r["edges"]
        ed_perm = []
        for row in ed:
            ui, vj = inv[int(row[0])], inv[int(row[1])]
            bt_code = int(row[2])
            if self.orig_npe_mode and bt_code in (3, 4):
                bt_code = 1
            bt_cls = bt_code + 1
            pi = int(row[3]) + 1
            pj = int(row[4]) + 1
            si = 0 if self.orig_npe_mode else int(row[5])
            sj = 0 if self.orig_npe_mode else int(row[6])
            ed_perm.append((ui, vj, bt_cls, pi, pj, si, sj))

        inst_nz = np.zeros((L, 8), dtype=np.float32)
        cnt = Counter(x_perm.tolist())
        for fi, vid in enumerate(x_perm.tolist()):
            if cnt[vid] > 1:
                inst_nz[fi] = [rng.gauss(0.0, 0.08) for _ in range(8)]
        return x_perm, ed_perm, inst_nz


def collate_chiral_graphs(batch):
    B = len(batch)
    max_L = max(1, min(32, max(len(x) for x, _, _ in batch)))
    X0 = torch.zeros((B, max_L), dtype=torch.long)
    E0 = torch.zeros((B, max_L, max_L), dtype=torch.long)
    P0 = torch.zeros((B, max_L, max_L), dtype=torch.long)
    S0 = torch.zeros((B, max_L, max_L), dtype=torch.long)
    mask = torch.zeros((B, max_L), dtype=torch.bool)
    inst = torch.zeros((B, max_L, 8), dtype=torch.float32)

    for b, (xp, edp, nz) in enumerate(batch):
        L = min(max_L, len(xp))
        X0[b, :L] = torch.from_numpy(xp[:L])
        mask[b, :L] = True
        inst[b, :L] = torch.from_numpy(nz[:L])
        for (ui, vj, bt_cls, pi, pj, si, sj) in edp:
            if ui < L and vj < L and ui != vj:
                E0[b, ui, vj] = bt_cls
                E0[b, vj, ui] = bt_cls
                P0[b, ui, vj] = min(NUM_POS_CLASSES - 1, pi)
                P0[b, vj, ui] = min(NUM_POS_CLASSES - 1, pj)
                S0[b, ui, vj] = min(NUM_SLOT_CLASSES - 1, si)
                S0[b, vj, ui] = min(NUM_SLOT_CLASSES - 1, sj)
    return X0, E0, P0, S0, mask, inst


class ChiralMotifSetDataset(Dataset):
    """Unordered motif-set masked diffusion dataset for `M3-Stage1` (`MaskedSetDiffusion`)."""

    def __init__(self, recs: list[dict[str, Any]], mask_id: int = 3000, seed: int = 2026):
        self.recs = recs
        self.mask_id = mask_id
        self.seed = seed

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, idx: int):
        x = [int(v) for v in self.recs[idx]["x"]]
        rng = random.Random(self.seed + idx * 6151 + int(time.time() * 1000) % 99991)
        rng.shuffle(x)
        L = len(x)
        m_cnt = rng.randint(1, L)
        m_set = set(rng.sample(range(L), m_cnt))
        x_in = [self.mask_id if i in m_set else x[i] for i in range(L)]
        y_gt = [x[i] if i in m_set else -100 for i in range(L)]
        nz = np.asarray([[rng.gauss(0.0, 0.08) for _ in range(8)] for _ in range(L)], dtype=np.float32)
        return x_in, y_gt, m_cnt / float(L), nz


def collate_motif_sets(batch, mask_id: int = 3000):
    B = len(batch)
    max_L = max(len(x) for x, _, _, _ in batch)
    x_t = torch.full((B, max_L), mask_id, dtype=torch.long)
    y_t = torch.full((B, max_L), -100, dtype=torch.long)
    pad_t = torch.zeros((B, max_L), dtype=torch.bool)
    mr_t = torch.zeros((B, 1), dtype=torch.float32)
    nz_t = torch.zeros((B, max_L, 8), dtype=torch.float32)
    for b, (xi, yi, mr, nz) in enumerate(batch):
        L = len(xi)
        x_t[b, :L] = torch.tensor(xi, dtype=torch.long)
        y_t[b, :L] = torch.tensor(yi, dtype=torch.long)
        pad_t[b, :L] = True
        mr_t[b, 0] = mr
        nz_t[b, :L] = torch.from_numpy(nz)
    return x_t, y_t, pad_t, mr_t, nz_t


def _cosine_warmup_lr(total_steps: int, warmup_steps: int):
    def fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
    return fn


def train_or_load_graph_dit(
    label: str,
    model: nn.Module,
    diff: ChiralFactorizedMarginalDiffusion,
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    ckpt_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    orig_npe_mode: bool = False,
    is_stage2_only: bool = False,
) -> dict[str, Any]:
    n_params = sum(p.numel() for p in model.parameters())
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        print(f"[{label}] Loaded cached checkpoint {ckpt_path} (val_loss={ck.get('best_val_loss')}, params={n_params:,})", flush=True)
        return {"params": n_params, "best_val_loss": ck.get("best_val_loss"), "wall_seconds": ck.get("wall_seconds", 0.0), "cached": True}

    tr_ds = ChiralGraphDataset(train_recs, orig_npe_mode=orig_npe_mode, seed=2026)
    va_ds = ChiralGraphDataset(val_recs[:16000], orig_npe_mode=orig_npe_mode, seed=7777)
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=6, pin_memory=True, persistent_workers=True, collate_fn=collate_chiral_graphs, drop_last=False)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True, collate_fn=collate_chiral_graphs)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    tot_steps = max(1, epochs * len(tr_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _cosine_warmup_lr(tot_steps, min(len(tr_dl), max(100, tot_steps // 15))))

    best_val = float("inf")
    history = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tr_sum, tr_n = 0.0, 0
        for X0, E0, P0, S0, mask, inst in tr_dl:
            B = X0.size(0)
            X0 = X0.to(device, non_blocking=True)
            E0 = E0.to(device, non_blocking=True)
            P0 = P0.to(device, non_blocking=True)
            S0 = S0.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            inst = inst.to(device, non_blocking=True)
            t_int = torch.randint(1, diff.T + 1, (B,), device=device)
            Xt, Et, Pt, St = diff.sample_forward_noisy(X0, E0, P0, S0, mask, t_int, noise_X=(not is_stage2_only))

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                if is_stage2_only:
                    rE, rP, rS = model(X0, Et, Pt, St, inst, mask, t_int.float())
                    loss, _ = compute_chiral_demodiff_loss(None, rE, rP, rS, X0, E0, P0, S0, mask)
                else:
                    rX, rE, rP, rS = model(Xt, Et, Pt, St, mask, t_int.float())
                    loss, _ = compute_chiral_demodiff_loss(rX, rE, rP, rS, X0, E0, P0, S0, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_sum += float(loss.detach().item()) * B
            tr_n += B

        model.eval()
        va_sum, va_n = 0.0, 0
        with torch.no_grad():
            for X0, E0, P0, S0, mask, inst in va_dl:
                B = X0.size(0)
                X0 = X0.to(device, non_blocking=True)
                E0 = E0.to(device, non_blocking=True)
                P0 = P0.to(device, non_blocking=True)
                S0 = S0.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                inst = inst.to(device, non_blocking=True)
                t_int = torch.randint(1, diff.T + 1, (B,), device=device)
                Xt, Et, Pt, St = diff.sample_forward_noisy(X0, E0, P0, S0, mask, t_int, noise_X=(not is_stage2_only))
                with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                    if is_stage2_only:
                        rE, rP, rS = model(X0, Et, Pt, St, inst, mask, t_int.float())
                        loss, _ = compute_chiral_demodiff_loss(None, rE, rP, rS, X0, E0, P0, S0, mask)
                    else:
                        rX, rE, rP, rS = model(Xt, Et, Pt, St, mask, t_int.float())
                        loss, _ = compute_chiral_demodiff_loss(rX, rE, rP, rS, X0, E0, P0, S0, mask)
                va_sum += float(loss.item()) * B
                va_n += B

        tr_m = tr_sum / max(1, tr_n)
        va_m = va_sum / max(1, va_n)
        history.append({"epoch": ep, "train_loss": round(tr_m, 5), "val_loss": round(va_m, 5), "elapsed_s": round(time.time() - t0, 1)})
        saved_tag = ""
        if va_m < best_val:
            best_val = va_m
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_ck = ckpt_path.with_suffix(".tmp")
            torch.save({
                "state_dict": model.state_dict(),
                "best_val_loss": round(best_val, 5),
                "epoch": ep,
                "params": n_params,
                "wall_seconds": round(time.time() - t0, 2),
                "history": history,
            }, tmp_ck)
            tmp_ck.replace(ckpt_path)
            saved_tag = " [best]"
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [{label}] Ep {ep:02d}/{epochs:02d} ({time.time()-t0:.1f}s) | train={tr_m:.4f} | val={va_m:.4f}{saved_tag}", flush=True)

    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return {"params": n_params, "best_val_loss": round(best_val, 5), "wall_seconds": round(time.time() - t0, 2), "history": history}


def train_or_load_m3_stage1(
    model: MaskedSetDiffusion,
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    ckpt_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> dict[str, Any]:
    n_params = sum(p.numel() for p in model.parameters())
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        print(f"[M3-Stage1] Loaded cached checkpoint {ckpt_path} (val_nll={ck.get('best_val_nll')}, params={n_params:,})", flush=True)
        return {"params": n_params, "best_val_nll": ck.get("best_val_nll"), "wall_seconds": ck.get("wall_seconds", 0.0), "cached": True}

    tr_ds = ChiralMotifSetDataset(train_recs, mask_id=model.mask_id, seed=2026)
    va_ds = ChiralMotifSetDataset(val_recs[:16000], mask_id=model.mask_id, seed=8888)
    cfn = functools.partial(collate_motif_sets, mask_id=model.mask_id)
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=6, pin_memory=True, persistent_workers=True, collate_fn=cfn)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True, collate_fn=cfn)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    tot_steps = max(1, epochs * len(tr_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _cosine_warmup_lr(tot_steps, min(len(tr_dl), max(100, tot_steps // 15))))

    best_val = float("inf")
    history = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tr_sum, tr_tok = 0.0, 0
        for x_t, y_t, pad_t, mr_t, nz_t in tr_dl:
            x_t, y_t = x_t.to(device, non_blocking=True), y_t.to(device, non_blocking=True)
            pad_t, mr_t, nz_t = pad_t.to(device, non_blocking=True), mr_t.to(device, non_blocking=True), nz_t.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                logits = model(x_t, pad_t, mr_t, nz_t)
                loss = F.cross_entropy(logits.view(-1, model.vocab_size), y_t.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            nt = int((y_t != -100).sum().item())
            tr_sum += float(loss.detach().item()) * nt
            tr_tok += nt

        model.eval()
        va_sum, va_tok = 0.0, 0
        with torch.no_grad():
            for x_t, y_t, pad_t, mr_t, nz_t in va_dl:
                x_t, y_t = x_t.to(device, non_blocking=True), y_t.to(device, non_blocking=True)
                pad_t, mr_t, nz_t = pad_t.to(device, non_blocking=True), mr_t.to(device, non_blocking=True), nz_t.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                    logits = model(x_t, pad_t, mr_t, nz_t)
                    loss = F.cross_entropy(logits.view(-1, model.vocab_size), y_t.view(-1), ignore_index=-100)
                nt = int((y_t != -100).sum().item())
                va_sum += float(loss.item()) * nt
                va_tok += nt

        tr_m = tr_sum / max(1, tr_tok)
        va_m = va_sum / max(1, va_tok)
        history.append({"epoch": ep, "train_nll": round(tr_m, 5), "val_nll": round(va_m, 5), "elapsed_s": round(time.time() - t0, 1)})
        saved_tag = ""
        if va_m < best_val:
            best_val = va_m
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_ck = ckpt_path.with_suffix(".tmp")
            torch.save({
                "state_dict": model.state_dict(),
                "best_val_nll": round(best_val, 5),
                "epoch": ep,
                "params": n_params,
                "wall_seconds": round(time.time() - t0, 2),
                "history": history,
            }, tmp_ck)
            tmp_ck.replace(ckpt_path)
            saved_tag = " [best]"
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [M3-Stage1] Ep {ep:02d}/{epochs:02d} ({time.time()-t0:.1f}s) | train={tr_m:.4f} | val={va_m:.4f}{saved_tag}", flush=True)

    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return {"params": n_params, "best_val_nll": round(best_val, 5), "wall_seconds": round(time.time() - t0, 2), "history": history}


@torch.no_grad()
def sample_unported_motif_sets(
    m1: MaskedSetDiffusion,
    lengths: list[int],
    motif_free_val_sums: np.ndarray,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    fixed_anchors: list[list[int]] | None = None,
    temperature: float = 0.95,
) -> list[list[int]]:
    """Confidence-ordered iterative unmasking for unported `Chiral-NPE` motif sets `X_0` (`M3-Stage1`)."""
    B = len(lengths)
    if B == 0:
        return []
    max_L = max(1, min(32, max(lengths)))
    x = torch.full((B, max_L), m1.mask_id, dtype=torch.long, device=device)
    valid_mask = torch.zeros((B, max_L), dtype=torch.bool, device=device)
    for b, Lb in enumerate(lengths):
        Lb_c = max(1, min(32, Lb))
        x[b, :Lb_c] = m1.mask_id
        valid_mask[b, :Lb_c] = True
        if fixed_anchors is not None and b < len(fixed_anchors):
            anc = fixed_anchors[b]
            k = min(len(anc), Lb_c)
            if k > 0:
                x[b, :k] = torch.tensor(anc[:k], dtype=torch.long, device=device)

    nz = torch.randn((B, max_L, 8), device=device, dtype=torch.float32) * 0.08
    zero_open_mask = torch.from_numpy(motif_free_val_sums <= 0).to(device)

    for _step in range(max_L):
        is_mask = (x == m1.mask_id) & valid_mask
        rem = is_mask.sum(dim=-1)
        if int(rem.max().item()) == 0:
            break
        tot_l = valid_mask.sum(dim=-1).clamp(min=1).float()
        mr = (rem.float() / tot_l).unsqueeze(1)
        with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
            logits = m1(x, valid_mask, mr, nz).float() / max(0.1, temperature)

        # In multi-node graphs (`L >= 2`), block motifs with 0 substitutable valence (`free_val_sum == 0`)!
        multi_rows = (valid_mask.sum(dim=-1) >= 2)
        if multi_rows.any():
            logits[multi_rows] = logits[multi_rows].masked_fill(zero_open_mask.view(1, 1, -1), -1e9)

        probs = F.softmax(logits, dim=-1)
        V = probs.size(-1)
        sampled = torch.multinomial(probs.view(-1, V), 1).view(B, max_L)
        conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        conf = torch.where(is_mask, conf, torch.full_like(conf, -1.0))

        # Unmask top-2 most confident masked slots per step for fast ~8-12 step convergence
        for b in range(B):
            rb = int(rem[b].item())
            if rb == 0:
                continue
            k_unmask = min(rb, 2 if rb > 3 else 1)
            top_pos = torch.topk(conf[b], k=k_unmask).indices
            x[b, top_pos] = sampled[b, top_pos]

    out = []
    for b, Lb in enumerate(lengths):
        Lb_c = max(1, min(32, Lb))
        out.append([int(v) for v in x[b, :Lb_c].cpu().tolist()])
    return out


def _chiral_and_ez_rates(cands: list[tuple[str | None, str | None, bool]]) -> tuple[float, float]:
    n_val, n_chi, n_ez = 0, 0, 0
    for siso, _s2d, _st in cands:
        if not siso:
            continue
        m = Chem.MolFromSmiles(siso)
        if m is None:
            continue
        n_val += 1
        if any(a.GetChiralTag() in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW) for a in m.GetAtoms()):
            n_chi += 1
        if any(b.GetStereo() in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOE) for b in m.GetBonds()):
            n_ez += 1
    return (100.0 * n_chi / max(1, n_val), 100.0 * n_ez / max(1, n_val))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mol-root", type=Path, required=True)
    ap.add_argument("--assets-dir", type=Path, required=True)
    ap.add_argument("--token-prefix", type=str, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["smoke", "full"], default="full")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--eval2d-only", action="store_true", help="Keep cached Eval 2A-2C results and re-run only symmetric Eval 2D")
    args = ap.parse_args()

    t_global = time.time()
    smoke = (args.mode == "smoke")
    epochs = 2 if smoke else args.epochs
    seeds = [101] if smoke else [101, 202, 303]
    n_denovo = 120 if smoke else 1000
    n_edge_eval = 50 if smoke else 400
    n_core_tasks = 20 if smoke else 120
    n_per_core = 4 if smoke else 8
    n_k_tasks = 12 if smoke else 60
    sample_steps = 20 if smoke else 50

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    report_path = args.out_dir / "module2_backbone_ablation_report.json"

    safe_data = args.mol_root / "safe_data"
    safe_exp = args.mol_root / "safe_exp"
    ported_vocab_json = json.loads((safe_data / "vocab_3k.json").read_text(encoding="utf-8"))
    ported_meta = extract_template_port_metadata(ported_vocab_json)
    bk_counts, tot_ports, _, ported_static_feats = precompute_vocab_port_vectors(ported_meta)
    rings_set = set((safe_exp / "config" / "trained-token.ring").read_text(encoding="utf-8").splitlines()[:300])
    raw_merges = [json.loads(ln) for ln in (safe_exp / "config" / "merges.jsonl").read_text(encoding="utf-8").splitlines()[:2663]]
    merge_freqs = {rule: int(freq) for _, rule, freq, _ in raw_merges}

    codec = ChiralNPECodec(args.token_prefix)
    free_val_table = precompute_motif_atom_free_valence(codec)
    motif_free_val_sums = free_val_table.sum(axis=1)

    splits = build_or_load_chiral_npe_splits(
        args.token_prefix,
        args.assets_dir / "aligned_train.pkl.gz",
        safe_data / "aligned_valid.pkl.gz",
        args.assets_dir / "aligned_test.pkl.gz",
        ported_vocab_json,
        args.out_dir / "cache" / "chiral_npe_aligned_splits_v1.pkl.gz",
        workers=args.workers,
        smoke=smoke,
    )
    train_recs, val_recs, test_recs = splits["train"], splits["valid"], splits["test"]
    base_train_s2d = {r["smiles_2d"] for r in train_recs}

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype = get_amp_dtype(device, True)
    print(f"[Module2] mode={args.mode} | device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}) | epochs={epochs}", flush=True)

    # Marginals for M1 (Orig-NPE) and M2/M3 (Chiral-NPE)
    xm_o, em_o, pm_o, sm_o, _, _ = compute_marginals_and_static_feats(train_recs, codec, free_val_table, orig_npe_mode=True)
    xm_c, em_c, pm_c, sm_c, chiral_static_feats, emp_lens_chiral = compute_marginals_and_static_feats(train_recs, codec, free_val_table, orig_npe_mode=False)
    emp_lens_port = [len(r["port_tids"]) for r in val_recs if 2 <= len(r["port_tids"]) <= 24]

    diff_orig = ChiralFactorizedMarginalDiffusion(xm_o, em_o, pm_o, sm_o, timesteps=500).to(device)
    diff_chiral = ChiralFactorizedMarginalDiffusion(xm_c, em_c, pm_c, sm_c, timesteps=500).to(device)

    report: dict[str, Any] = {
        "mode": args.mode,
        "dataset_sizes": {"train": len(train_recs), "valid": len(val_recs), "test": len(test_recs)},
        "training": {},
        "eval2a_unconditional_denovo": {},
        "eval2b_shuffled_set_edge_assembly": {},
        "eval2c_unified_chiral_core_completion": {},
        "eval2d_multi_pharmacophore_k123": {},
    }
    if args.eval2d_only and report_path.is_file():
        try:
            prev_rep = json.loads(report_path.read_text(encoding="utf-8"))
            for keep_k in ("training", "eval2a_unconditional_denovo", "eval2b_shuffled_set_edge_assembly", "eval2c_unified_chiral_core_completion"):
                if prev_rep.get(keep_k):
                    report[keep_k] = prev_rep[keep_k]
            print("[Module2] Loaded existing Eval 2A/2B/2C results for fast --eval2d-only refresh", flush=True)
        except Exception as exc:
            print(f"[Module2] Warning: could not load previous report ({exc})", flush=True)

    def _save_progress():
        tmp_r = report_path.with_suffix(".tmp")
        tmp_r.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_r.replace(report_path)

    # ==========================================================================
    # 1. Train / Load M1, M2, M3, and M4
    # ==========================================================================
    m1_model = ChiralGraphDiTSingleStage(enable_slot_head=False).to(device)
    report["training"]["M1_orig_npe_single_graphdit"] = train_or_load_graph_dit(
        "M1-OrigNPE-GraphDiT", m1_model, diff_orig, train_recs, val_recs,
        ckpt_dir / "m1_orig_graphdit_best.pt", epochs, args.batch_size, 5e-4,
        device, amp_enabled, amp_dtype, orig_npe_mode=True, is_stage2_only=False,
    )
    _save_progress()

    m2_model = ChiralGraphDiTSingleStage(enable_slot_head=True).to(device)
    report["training"]["M2_chiral_npe_single_graphdit"] = train_or_load_graph_dit(
        "M2-ChiralNPE-GraphDiT", m2_model, diff_chiral, train_recs, val_recs,
        ckpt_dir / "m2_chiral_graphdit_best.pt", epochs, args.batch_size, 5e-4,
        device, amp_enabled, amp_dtype, orig_npe_mode=False, is_stage2_only=False,
    )
    _save_progress()

    c_base = MODEL_PRESETS["base"]
    m3_s1 = MaskedSetDiffusion(3000, c_base["m1_d"], c_base["m1_heads"], c_base["m1_layers"], static_frag_feats=chiral_static_feats).to(device)
    tr_m3_s1 = train_or_load_m3_stage1(
        m3_s1, train_recs, val_recs, ckpt_dir / "m3_chiral_stage1_best.pt",
        epochs, args.batch_size, 5e-4, device, amp_enabled, amp_dtype,
    )
    m3_s2 = PermEquivariantChiralEdgeGraphDiT(vocab_size=3000, static_node_feats=chiral_static_feats).to(device)
    tr_m3_s2 = train_or_load_graph_dit(
        "M3-ChiralNPE-Stage2-EdgeDiT", m3_s2, diff_chiral, train_recs, val_recs,
        ckpt_dir / "m3_chiral_stage2_best.pt", epochs, args.batch_size, 5e-4,
        device, amp_enabled, amp_dtype, orig_npe_mode=False, is_stage2_only=True,
    )
    report["training"]["M3_chiral_npe_two_stage"] = {
        "total_params": tr_m3_s1["params"] + tr_m3_s2["params"],
        "stage1": tr_m3_s1,
        "stage2": tr_m3_s2,
    }
    _save_progress()

    # Load M4 (`Port-NPE + Two-Stage`, 15.43M)
    ck4_1 = torch.load(safe_data / "model1_best.pt", map_location=device, weights_only=True)
    p4_1 = MODEL_PRESETS[ck4_1["preset"]]
    m4_s1 = MaskedSetDiffusion(len(ported_vocab_json), p4_1["m1_d"], p4_1["m1_heads"], p4_1["m1_layers"], static_frag_feats=ported_static_feats).to(device)
    m4_s1.load_state_dict(ck4_1["state_dict"])
    m4_s1.eval()

    ck4_2 = torch.load(safe_data / "model2_best.pt", map_location=device, weights_only=True)
    p4_2 = MODEL_PRESETS[ck4_2["preset"]]
    m4_s2 = PortPointerAssembler(len(ported_vocab_json), p4_2["m2_d"], p4_2["m2_layers"], p4_2["m2_heads"]).to(device)
    m4_s2.load_state_dict(ck4_2["state_dict"])
    m4_s2.eval()
    report["training"]["M4_port_npe_two_stage"] = {
        "total_params": sum(p.numel() for p in m4_s1.parameters()) + sum(p.numel() for p in m4_s2.parameters()),
        "stage1_params": sum(p.numel() for p in m4_s1.parameters()),
        "stage2_params": sum(p.numel() for p in m4_s2.parameters()),
    }

    # ==========================================================================
    # 2. Eval 2A: Unconditional De Novo Generation (3 seeds)
    # ==========================================================================
    def _decode_graph_list(graphs, strip_stereo: bool = False):
        out = []
        for nt, ed in graphs:
            if strip_stereo:
                # Exact `Orig-NPE` (`graphbpe.py` line 657): zero inter-motif edge stereo slots `(0, 0)`,
                # while keeping any internal motif `atom.GetChiralTag()` untouched (zero artificial handicap!)
                ed_clean = [(i, j, (1 if bt in (3, 4) else bt), pi, pj, 0, 0) for (i, j, bt, pi, pj, _si, _sj) in ed]
                out.append(codec.decode_to_tuple(nt, ed_clean))
            else:
                out.append(codec.decode_to_tuple(nt, ed))
        return out

    def _run_eval2d_symmetric():
        cleaned_port_cache = {
            ptid: clean_template_submol(ported_meta[ptid]["tsmi"])
            for ptid in range(len(ported_meta))
        }
        for k_val in (1, 2, 3):
            k_tasks = []
            seen_r_idx = set()
            for require_chi in (True, False):
                for r_idx, r in enumerate(test_recs):
                    if r_idx in seen_r_idx:
                        continue
                    nt = [int(v) for v in r["x"].tolist()]
                    pt = [int(v) for v in r["port_tids"].tolist()]
                    cand_c = [vid for vid in nt if codec.cached_mols[vid].GetNumAtoms() >= 4]
                    if len(cand_c) < k_val:
                        continue
                    cand_c.sort(
                        key=lambda v: (
                            0 if any(a.GetChiralTag() in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW) for a in codec.cached_mols[v].GetAtoms()) else 1,
                            -codec.cached_mols[v].GetNumAtoms(),
                        )
                    )
                    chosen_vids = []
                    matched_ptids = []
                    qmols_k = []
                    used_pi = set()
                    for vid in cand_c:
                        qm = Chem.MolFromSmiles(Chem.MolToSmiles(codec.cached_mols[vid], canonical=True, isomericSmiles=True))
                        if qm is None:
                            continue
                        q_nh = qm.GetNumAtoms()
                        found_p = None
                        for pi_idx, ptid in enumerate(pt):
                            if pi_idx in used_pi:
                                continue
                            pm = cleaned_port_cache.get(ptid)
                            if (
                                pm is not None
                                and pm.GetNumAtoms() == q_nh
                                and pm.HasSubstructMatch(qm, useChirality=True)
                                and qm.HasSubstructMatch(pm, useChirality=True)
                            ):
                                found_p = ptid
                                used_pi.add(pi_idx)
                                break
                        if found_p is not None:
                            chosen_vids.append(vid)
                            matched_ptids.append(found_p)
                            qmols_k.append(qm)
                            if len(chosen_vids) == k_val:
                                break
                    has_chi_anchor = any(
                        any(a.GetChiralTag() in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW) for a in q.GetAtoms())
                        for q in qmols_k
                    )
                    if len(chosen_vids) == k_val and (has_chi_anchor or not require_chi):
                        seen_r_idx.add(r_idx)
                        k_tasks.append({
                            "vids": chosen_vids,
                            "ptids": matched_ptids,
                            "qmols": qmols_k,
                            "anchor_nh": sum(q.GetNumAtoms() for q in qmols_k),
                            "L_c": max(k_val + 2, min(24, len(nt))),
                            "L_p": max(k_val + 2, min(28, len(pt))),
                        })
                    if len(k_tasks) >= n_k_tasks:
                        break
                if len(k_tasks) >= n_k_tasks:
                    break

            if not k_tasks:
                continue
            k_res = {mk: [] for mk in ("M1_orig_single_valproj", "M2_chiral_single_valproj", "M3_chiral_twostage_valproj", "M4_port_twostage")}
            n_rep = 4 if smoke else 6
            for sd in seeds:
                torch.manual_seed(sd + k_val * 31)
                fsubs, lc, ac, ap_l, lp, tidxs = [], [], [], [], [], []
                for ti, kt in enumerate(k_tasks):
                    for _ in range(n_rep):
                        tidxs.append(ti)
                        fsubs.append({"node_types": kt["vids"], "edges": [], "lock_internal_edges": False})
                        lc.append(kt["L_c"])
                        ac.append(kt["vids"])
                        ap_l.append(kt["ptids"])
                        lp.append(kt["L_p"])

                g1_k, g2_k, g3_k = [], [], []
                for st in range(0, len(lc), 256):
                    _, v1 = sample_chiral_graphdit_batch(diff_orig, lc[st:st+256], codec.node_atom_counts, free_val_table, device, sample_steps=sample_steps, amp_enabled=amp_enabled, amp_dtype=amp_dtype, single_stage_model=m1_model, fixed_subgraphs=fsubs[st:st+256])
                    _, v2 = sample_chiral_graphdit_batch(diff_chiral, lc[st:st+256], codec.node_atom_counts, free_val_table, device, sample_steps=sample_steps, amp_enabled=amp_enabled, amp_dtype=amp_dtype, single_stage_model=m2_model, fixed_subgraphs=fsubs[st:st+256])
                    x0_3 = sample_unported_motif_sets(m3_s1, lc[st:st+256], motif_free_val_sums, device, amp_enabled, amp_dtype, fixed_anchors=ac[st:st+256])
                    _, v3 = sample_chiral_graphdit_batch(diff_chiral, lc[st:st+256], codec.node_atom_counts, free_val_table, device, sample_steps=sample_steps, amp_enabled=amp_enabled, amp_dtype=amp_dtype, two_stage_x0_per_item=x0_3, two_stage_edge_model=m3_s2)
                    g1_k.extend(v1); g2_k.extend(v2); g3_k.extend(v3)

                rng_k4 = random.Random(sd + k_val * 97)
                fs4_raw = []
                for st in range(0, len(lp), 256):
                    specs_k = list(zip(lp[st:st+256], ap_l[st:st+256]))
                    fs4_raw.extend(batched_sample_fragment_sets(m4_s1, specs_k, bk_counts, tot_ports, rng_k4, device, amp_enabled=amp_enabled, amp_dtype=amp_dtype))
                vk_idx = [i for i, b in enumerate(fs4_raw) if b is not None]
                d4_k_sub = batched_plusplus_decode(m4_s2, [fs4_raw[i] for i in vk_idx], ported_meta, rng_k4, device, temperature=0.18, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
                d4_k = [None] * len(lp)
                for io, sv in zip(vk_idx, d4_k_sub):
                    d4_k[io] = sv
                c4_k = []
                for s in d4_k:
                    m_k = Chem.MolFromSmiles(s) if s else None
                    if m_k is None:
                        c4_k.append((None, None, False))
                    else:
                        siso_k = Chem.MolToSmiles(m_k, canonical=True, isomericSmiles=True)
                        c4_k.append((siso_k, "", "." not in siso_k))

                for mk, cl in (
                    ("M1_orig_single_valproj", _decode_graph_list(g1_k, strip_stereo=True)),
                    ("M2_chiral_single_valproj", _decode_graph_list(g2_k, strip_stereo=False)),
                    ("M3_chiral_twostage_valproj", _decode_graph_list(g3_k, strip_stereo=False)),
                    ("M4_port_twostage", c4_k),
                ):
                    hits_2d = hits_chi = 0
                    for ti, (siso, _, is_st) in zip(tidxs, cl):
                        if is_st and siso:
                            m = Chem.MolFromSmiles(siso)
                            if m is not None and m.GetNumHeavyAtoms() > k_tasks[ti]["anchor_nh"]:
                                qms = k_tasks[ti]["qmols"]
                                if all(m.HasSubstructMatch(q, useChirality=False) for q in qms):
                                    hits_2d += 1
                                if all(m.HasSubstructMatch(q, useChirality=True) for q in qms):
                                    hits_chi += 1
                    denom = max(1, len(cl))
                    k_res[mk].append({
                        "co_retention_2d_pct": 100.0 * hits_2d / denom,
                        "co_retention_chiral_pct": 100.0 * hits_chi / denom,
                    })

            report["eval2d_multi_pharmacophore_k123"][f"k={k_val}"] = {
                "n_tasks": len(k_tasks),
                "models": {
                    mk: {m_i: round(float(np.mean([s[m_i] for s in sms])), 2) for m_i in sms[0]}
                    for mk, sms in k_res.items()
                },
            }
            print(f"  [Eval2D | k={k_val}] {report['eval2d_multi_pharmacophore_k123'][f'k={k_val}']}", flush=True)
            _save_progress()

    if args.eval2d_only and report.get("eval2a_unconditional_denovo") and report.get("eval2c_unified_chiral_core_completion"):
        _run_eval2d_symmetric()
        report["total_elapsed_seconds"] = round(time.time() - t_global, 2)
        _save_progress()
        print(f"\n[Module2 Eval2D-ONLY DONE] Updated {report_path} in {time.time()-t_global:.1f}s", flush=True)
        return

    print("\n[Module2-Eval2A] Preparing unseen ChEMBL-35 reference distribution cache...", flush=True)
    ref_cache = prepare_reference_distribution_cache(test_recs, max_ref=(500 if smoke else 4000))
    tart_filter = TartarusStructuralFilter(args.mol_root / "ext_models" / "Tartarus" / "tartarus" / "data")
    gt_cands_ref = [(r["smiles_iso"], r["smiles_2d"], True) for r in test_recs[: (500 if smoke else 4000)]]
    gt_chiral_pct, gt_ez_pct = _chiral_and_ez_rates(gt_cands_ref)
    report["eval2a_unconditional_denovo"]["ground_truth_test_reference"] = {
        "chiral_mol_fraction_pct": round(gt_chiral_pct, 3),
        "ez_mol_fraction_pct": round(gt_ez_pct, 3),
    }

    per_seed_2a: dict[str, list[dict[str, float]]] = {
        k: []
        for k in (
            "M1_orig_single_raw",
            "M1_orig_single_valproj",
            "M2_chiral_single_raw",
            "M2_chiral_single_valproj",
            "M3_chiral_twostage_raw",
            "M3_chiral_twostage_valproj",
            "M4_port_twostage",
        )
    }

    for sd in seeds:
        rng_s = random.Random(sd)
        torch.manual_seed(sd)
        np.random.seed(sd)
        lens_c = [rng_s.choice(emp_lens_chiral) for _ in range(n_denovo)]
        lens_p = [rng_s.choice(emp_lens_port) for _ in range(n_denovo)]

        # M1
        ts = time.time()
        g1_raw, g1_val = [], []
        for st in range(0, n_denovo, 256):
            r_g, v_g = sample_chiral_graphdit_batch(
                diff_orig, lens_c[st : st + 256], codec.node_atom_counts, free_val_table,
                device, sample_steps=sample_steps, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                single_stage_model=m1_model,
            )
            g1_raw.extend(r_g)
            g1_val.extend(v_g)
        dt_m1 = max(1e-3, time.time() - ts)
        for k_tag, gl in (("M1_orig_single_raw", g1_raw), ("M1_orig_single_valproj", g1_val)):
            cands = _decode_graph_list(gl, strip_stereo=True)
            dm = evaluate_distribution_metrics(cands, ref_cache, base_train_s2d, tart_filter, device)
            cp, ep_r = _chiral_and_ez_rates(cands)
            dm["chiral_mol_fraction_pct"] = round(cp, 3)
            dm["ez_mol_fraction_pct"] = round(ep_r, 3)
            dm["molecules_per_sec"] = round(n_denovo / dt_m1, 2)
            per_seed_2a[k_tag].append(dm)

        # M2
        ts = time.time()
        g2_raw, g2_val = [], []
        for st in range(0, n_denovo, 256):
            r_g, v_g = sample_chiral_graphdit_batch(
                diff_chiral, lens_c[st : st + 256], codec.node_atom_counts, free_val_table,
                device, sample_steps=sample_steps, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                single_stage_model=m2_model,
            )
            g2_raw.extend(r_g)
            g2_val.extend(v_g)
        dt_m2 = max(1e-3, time.time() - ts)
        for k_tag, gl in (("M2_chiral_single_raw", g2_raw), ("M2_chiral_single_valproj", g2_val)):
            cands = _decode_graph_list(gl, strip_stereo=False)
            dm = evaluate_distribution_metrics(cands, ref_cache, base_train_s2d, tart_filter, device)
            cp, ep_r = _chiral_and_ez_rates(cands)
            dm["chiral_mol_fraction_pct"] = round(cp, 3)
            dm["ez_mol_fraction_pct"] = round(ep_r, 3)
            dm["molecules_per_sec"] = round(n_denovo / dt_m2, 2)
            per_seed_2a[k_tag].append(dm)

        # M3
        ts = time.time()
        g3_raw, g3_val = [], []
        for st in range(0, n_denovo, 256):
            sub_l = lens_c[st : st + 256]
            x0_sets = sample_unported_motif_sets(m3_s1, sub_l, motif_free_val_sums, device, amp_enabled, amp_dtype)
            r_g, v_g = sample_chiral_graphdit_batch(
                diff_chiral, sub_l, codec.node_atom_counts, free_val_table,
                device, sample_steps=sample_steps, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                two_stage_x0_per_item=x0_sets, two_stage_edge_model=m3_s2,
            )
            g3_raw.extend(r_g)
            g3_val.extend(v_g)
        dt_m3 = max(1e-3, time.time() - ts)
        for k_tag, gl in (("M3_chiral_twostage_raw", g3_raw), ("M3_chiral_twostage_valproj", g3_val)):
            cands = _decode_graph_list(gl, strip_stereo=False)
            dm = evaluate_distribution_metrics(cands, ref_cache, base_train_s2d, tart_filter, device)
            cp, ep_r = _chiral_and_ez_rates(cands)
            dm["chiral_mol_fraction_pct"] = round(cp, 3)
            dm["ez_mol_fraction_pct"] = round(ep_r, 3)
            dm["molecules_per_sec"] = round(n_denovo / dt_m3, 2)
            per_seed_2a[k_tag].append(dm)

        # M4 (`Port-NPE + Two-Stage`)
        ts = time.time()
        fsets_4_raw = []
        for st in range(0, n_denovo, 256):
            specs_sub = [(int(L_i), []) for L_i in lens_p[st : st + 256]]
            fsets_4_raw.extend(
                batched_sample_fragment_sets(
                    m4_s1, specs_sub, bk_counts, tot_ports, rng_s, device,
                    amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                )
            )
        valid_idx_4 = [i for i, b in enumerate(fsets_4_raw) if b is not None]
        dec4_sub = batched_plusplus_decode(
            m4_s2, [fsets_4_raw[i] for i in valid_idx_4], ported_meta, rng_s, device, temperature=0.18,
            amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        dec4 = [None] * n_denovo
        for idx_orig, s_val in zip(valid_idx_4, dec4_sub):
            dec4[idx_orig] = s_val
        dt_m4 = max(1e-3, time.time() - ts)
        cands_4 = []
        for s_safe in dec4:
            if not s_safe:
                cands_4.append((None, None, False))
                continue
            m = Chem.MolFromSmiles(s_safe)
            if m is None:
                cands_4.append((None, None, False))
                continue
            s_iso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
            is_st = ("." not in s_iso)
            lg = s_iso if is_st else max(s_iso.split("."), key=len)
            ml = Chem.MolFromSmiles(lg)
            cands_4.append(
                (Chem.MolToSmiles(ml, canonical=True, isomericSmiles=True), Chem.MolToSmiles(ml, canonical=True, isomericSmiles=False), is_st)
                if ml is not None else (None, None, False)
            )
        dm4 = evaluate_distribution_metrics(cands_4, ref_cache, base_train_s2d, tart_filter, device)
        cp4, ep4 = _chiral_and_ez_rates(cands_4)
        dm4["chiral_mol_fraction_pct"] = round(cp4, 3)
        dm4["ez_mol_fraction_pct"] = round(ep4, 3)
        dm4["molecules_per_sec"] = round(n_denovo / dt_m4, 2)
        per_seed_2a["M4_port_twostage"].append(dm4)

    for k_tag, sms in per_seed_2a.items():
        keys = [mk for mk in sms[0].keys() if isinstance(sms[0][mk], (int, float))]
        agg = {mk: round(float(np.mean([s[mk] for s in sms])), 3) for mk in keys}
        agg["strict_single_std"] = round(float(np.std([s.get("strict_single_pct", 0.0) for s in sms])), 3)
        agg["morgan_fcd_std"] = round(float(np.std([s.get("morgan_fcd", 0.0) for s in sms])), 3)
        report["eval2a_unconditional_denovo"][k_tag] = agg
        print(f"  [Eval2A | {k_tag}] strict={agg.get('strict_single_pct')}% | FCD={agg.get('morgan_fcd')} | chiral%={agg.get('chiral_mol_fraction_pct')}%", flush=True)
    _save_progress()

    # ==========================================================================
    # 3. Eval 2B: Edge-Only Assembly from Shuffled Ground-Truth Motif Multisets
    # ==========================================================================
    rng_b = random.Random(202612)
    multi_node_gen = [r for r in test_recs if len(r["x"]) >= 2 and len(r["port_tids"]) >= 2]
    multi_node_chi = [r for r in multi_node_gen if "@" in r["smiles_iso"]]
    sub_gen = rng_b.sample(multi_node_gen, min(n_edge_eval, len(multi_node_gen)))
    sub_chi = rng_b.sample(multi_node_chi, min(n_edge_eval, len(multi_node_chi)))

    for subset_name, sub_recs in (("general_unseen", sub_gen), ("chiral_unseen", sub_chi)):
        shuf_x = []
        shuf_port = []
        for idx_r, r in enumerate(sub_recs):
            rr = random.Random(9001 + idx_r)
            xl = [int(v) for v in r["x"].tolist()]
            rr.shuffle(xl)
            shuf_x.append(xl)
            pl = [int(v) for v in r["port_tids"].tolist()]
            rr.shuffle(pl)
            shuf_port.append(pl)

        lens_sub = [len(xl) for xl in shuf_x]
        fixed_x_only = [{"node_types": xl, "edges": [], "lock_internal_edges": False} for xl in shuf_x]

        # M1 (X0 locked)
        g1_r, g1_v = [], []
        for st in range(0, len(sub_recs), 256):
            rg, vg = sample_chiral_graphdit_batch(
                diff_orig, lens_sub[st : st + 256], codec.node_atom_counts, free_val_table,
                device, sample_steps=sample_steps, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                single_stage_model=m1_model, fixed_subgraphs=fixed_x_only[st : st + 256],
            )
            g1_r.extend(rg); g1_v.extend(vg)

        # M2 (X0 locked)
        g2_r, g2_v = [], []
        for st in range(0, len(sub_recs), 256):
            rg, vg = sample_chiral_graphdit_batch(
                diff_chiral, lens_sub[st : st + 256], codec.node_atom_counts, free_val_table,
                device, sample_steps=sample_steps, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                single_stage_model=m2_model, fixed_subgraphs=fixed_x_only[st : st + 256],
            )
            g2_r.extend(rg); g2_v.extend(vg)

        # M3-Stage2
        g3_r, g3_v = [], []
        for st in range(0, len(sub_recs), 256):
            rg, vg = sample_chiral_graphdit_batch(
                diff_chiral, lens_sub[st : st + 256], codec.node_atom_counts, free_val_table,
                device, sample_steps=sample_steps, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                two_stage_x0_per_item=shuf_x[st : st + 256], two_stage_edge_model=m3_s2,
            )
            g3_r.extend(rg); g3_v.extend(vg)

        # M4-Stage2
        dec4_b = batched_plusplus_decode(
            m4_s2, shuf_port, ported_meta, rng_b, device, temperature=0.15,
            amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        cands4_b = []
        for s_safe in dec4_b:
            m = Chem.MolFromSmiles(s_safe) if s_safe else None
            if m is None:
                cands4_b.append((None, None, False))
            else:
                siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                st_ok = ("." not in siso)
                lg = siso if st_ok else max(siso.split("."), key=len)
                ml = Chem.MolFromSmiles(lg)
                cands4_b.append((Chem.MolToSmiles(ml, canonical=True, isomericSmiles=True), Chem.MolToSmiles(ml, canonical=True, isomericSmiles=False), st_ok) if ml else (None, None, False))

        res_2b = {}
        for m_name, c_list in (
            ("M1_orig_single_valproj", _decode_graph_list(g1_v, strip_stereo=True)),
            ("M2_chiral_single_valproj", _decode_graph_list(g2_v, strip_stereo=False)),
            ("M3_chiral_stage2_valproj", _decode_graph_list(g3_v, strip_stereo=False)),
            ("M4_port_stage2", cands4_b),
        ):
            n_st = n_2d = n_iso = 0
            for r_gt, (siso, s2d, is_st) in zip(sub_recs, c_list):
                if is_st and siso:
                    n_st += 1
                    if s2d == r_gt["smiles_2d"]:
                        n_2d += 1
                    if siso == r_gt["smiles_iso"]:
                        n_iso += 1
            denom = max(1, len(sub_recs))
            res_2b[m_name] = {
                "strict_single_pct": round(100.0 * n_st / denom, 2),
                "exact_2d_pct": round(100.0 * n_2d / denom, 2),
                "exact_isomeric_chiral_pct": round(100.0 * n_iso / denom, 2),
            }
        report["eval2b_shuffled_set_edge_assembly"][subset_name] = res_2b
        print(f"  [Eval2B | {subset_name}] {res_2b}", flush=True)
    _save_progress()

    # ==========================================================================
    # 4. Eval 2C: Unified-Atom Chiral Core Completion (ChEMBL-120 + Wiki-Enantiopure)
    # ==========================================================================
    ported_vmap = {x["template_smiles"]: int(x["id"]) for x in ported_vocab_json}

    def _build_chiral_core_task(smi_full: str, label_name: str = "") -> dict[str, Any] | None:
        enc = codec.encode(smi_full)
        if enc is None or len(enc["node_types"]) < 2:
            return None
        nt = enc["node_types"]
        # Pick largest motif containing `@` (or largest multi-atom motif + connected chiral neighbor!)
        best_i = -1
        best_na = -1
        for idx_n, vid in enumerate(nt):
            vm = codec.cached_mols[vid]
            has_c = any(a.GetChiralTag() in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW) for a in vm.GetAtoms())
            if has_c and vm.GetNumAtoms() >= 4 and vm.GetNumAtoms() > best_na:
                best_na = vm.GetNumAtoms()
                best_i = idx_n

        sub_nodes = []
        sub_edges = []
        if best_i >= 0:
            sub_nodes = [nt[best_i]]
            core_smi = Chem.MolToSmiles(codec.cached_mols[nt[best_i]], canonical=True, isomericSmiles=True)
        else:
            # Boundary chiral center: take the connected pair `(u, v)` of motifs carrying a chiral slot `1..4`!
            cand_pairs = [
                (i, j, bt, pi, pj, si, sj)
                for (i, j, bt, pi, pj, si, sj) in enc["edges"]
                if (si % 7) in (1, 2, 3, 4) or (sj % 7) in (1, 2, 3, 4)
            ]
            if not cand_pairs:
                return None
            i0, j0, bt0, pi0, pj0, si0, sj0 = cand_pairs[0]
            sub_nodes = [nt[i0], nt[j0]]
            sub_edges = [(0, 1, bt0, pi0, pj0, si0, sj0)]
            core_smi = codec.decode(sub_nodes, sub_edges)
            if not core_smi:
                return None

        q_mol = Chem.MolFromSmiles(core_smi)
        if q_mol is None or q_mol.GetNumAtoms() < 4:
            return None
        Chem.AssignStereochemistry(q_mol, cleanIt=True, force=True)
        if not any(a.GetChiralTag() in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW) for a in q_mol.GetAtoms()):
            return None

        # Encode the EXACT same `core_smi` with attachment port for `Port-NPE` (`M4`)
        m_full = Chem.MolFromSmiles(enc["canon_iso"])
        if m_full is None or not m_full.HasSubstructMatch(q_mol, useChirality=True):
            return None
        # Build ported core by cutting bonds outside `match` on `m_full`!
        match_atoms = set(m_full.GetSubstructMatch(q_mol, useChirality=True))
        if len(match_atoms) >= m_full.GetNumAtoms():
            return None
        cut_bs = [
            b.GetIdx() for b in m_full.GetBonds()
            if (b.GetBeginAtomIdx() in match_atoms) != (b.GetEndAtomIdx() in match_atoms)
        ]
        if not cut_bs:
            return None
        fm = Chem.FragmentOnBonds(m_full, cut_bs, dummyLabels=[(1, 1)] * len(cut_bs))
        core_ported_smi = None
        for frag_m in Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=False):
            try:
                Chem.SanitizeMol(frag_m)
                if frag_m.HasSubstructMatch(q_mol, useChirality=True):
                    core_ported_smi = Chem.MolToSmiles(frag_m, canonical=True, isomericSmiles=True)
                    break
            except Exception:
                continue
        if not core_ported_smi:
            return None
        p_enc = encode_ported_anchor_to_vocab_ids(core_ported_smi, rings_set, merge_freqs, ported_vmap)
        if p_enc is None:
            return None
        p_tids, p_internal_pairs = p_enc
        # Estimate target total length
        enc_p_full = encode_ported_anchor_to_vocab_ids(enc["canon_iso"], rings_set, merge_freqs, ported_vmap)
        target_L_port = max(len(p_tids) + 2, min(28, len(enc_p_full[0]) if enc_p_full else len(p_tids) + 4))
        target_L_chiral = max(len(sub_nodes) + 1, min(24, len(nt)))
        return {
            "name": label_name,
            "query_iso": Chem.MolToSmiles(q_mol, canonical=True, isomericSmiles=True),
            "sub_nodes": sub_nodes,
            "sub_edges": sub_edges,
            "target_L_chiral": target_L_chiral,
            "port_tids": p_tids,
            "port_internal_pairs": p_internal_pairs,
            "target_L_port": target_L_port,
        }

    chembl_core_tasks = []
    for r in multi_node_chi:
        tk = _build_chiral_core_task(r["smiles_iso"], r.get("cid", ""))
        if tk is not None:
            chembl_core_tasks.append(tk)
        if len(chembl_core_tasks) >= n_core_tasks:
            break

    wiki_core_tasks = []
    for dname, dcat, dsmi in WIKI_ENANTIOPURE_26:
        if "invivo_inversion" in dcat:
            continue  # Exclude Ibuprofen per Wikipedia Section 5.1 metabolic chiral inversion criterion!
        tk = _build_chiral_core_task(dsmi, dname)
        if tk is not None:
            wiki_core_tasks.append(tk)

    for suite_key, tasks_list in (("chembl_unseen_chiral_cores", chembl_core_tasks), ("wikipedia_enantiopure_drug_cores", wiki_core_tasks)):
        if not tasks_list:
            continue
        q_mols = [Chem.MolFromSmiles(t["query_iso"]) for t in tasks_list]
        suite_res: dict[str, list[dict[str, float]]] = {
            k: [] for k in ("M1_orig_single_valproj", "M2_chiral_single_valproj", "M3_chiral_twostage_valproj", "M4_port_twostage")
        }

        for sd in seeds:
            torch.manual_seed(sd)
            np.random.seed(sd)
            fsubs = []
            lens_c = []
            anc_c = []
            anc_p = []
            ipairs_p = []
            lens_p = []
            task_idx_list = []
            for ti, tk in enumerate(tasks_list):
                for _ in range(n_per_core):
                    task_idx_list.append(ti)
                    fsubs.append({"node_types": tk["sub_nodes"], "edges": tk["sub_edges"], "lock_internal_edges": True})
                    lens_c.append(tk["target_L_chiral"])
                    anc_c.append(tk["sub_nodes"])
                    anc_p.append(tk["port_tids"])
                    ipairs_p.append(tk["port_internal_pairs"])
                    lens_p.append(tk["target_L_port"])

            # M1
            _, g1_v = [], []
            g1_all = []
            for st in range(0, len(lens_c), 256):
                _, vg = sample_chiral_graphdit_batch(
                    diff_orig, lens_c[st : st + 256], codec.node_atom_counts, free_val_table,
                    device, sample_steps=sample_steps, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                    single_stage_model=m1_model, fixed_subgraphs=fsubs[st : st + 256],
                )
                g1_all.extend(vg)

            # M2
            g2_all = []
            for st in range(0, len(lens_c), 256):
                _, vg = sample_chiral_graphdit_batch(
                    diff_chiral, lens_c[st : st + 256], codec.node_atom_counts, free_val_table,
                    device, sample_steps=sample_steps, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                    single_stage_model=m2_model, fixed_subgraphs=fsubs[st : st + 256],
                )
                g2_all.extend(vg)

            # M3
            g3_all = []
            for st in range(0, len(lens_c), 256):
                sl = lens_c[st : st + 256]
                x0_s = sample_unported_motif_sets(m3_s1, sl, motif_free_val_sums, device, amp_enabled, amp_dtype, fixed_anchors=anc_c[st : st + 256])
                _, vg = sample_chiral_graphdit_batch(
                    diff_chiral, sl, codec.node_atom_counts, free_val_table,
                    device, sample_steps=sample_steps, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                    two_stage_x0_per_item=x0_s, two_stage_edge_model=m3_s2, fixed_subgraphs=fsubs[st : st + 256],
                )
                g3_all.extend(vg)

            # M4
            rng_c4 = random.Random(sd + 777)
            fsets4_c_raw = []
            for st in range(0, len(lens_p), 256):
                specs_c = list(zip(lens_p[st : st + 256], anc_p[st : st + 256]))
                fsets4_c_raw.extend(
                    batched_sample_fragment_sets(
                        m4_s1, specs_c, bk_counts, tot_ports, rng_c4, device,
                        amp_enabled=amp_enabled, amp_dtype=amp_dtype, shuffle_output=False,
                    )
                )
            v_idx_c = [i for i, b in enumerate(fsets4_c_raw) if b is not None]
            dec4_c_sub = batched_plusplus_decode(
                m4_s2, [fsets4_c_raw[i] for i in v_idx_c], ported_meta, rng_c4, device, temperature=0.18,
                amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                initial_port_pairs=[ipairs_p[i] for i in v_idx_c],
            )
            dec4_c = [None] * len(lens_p)
            for io, sv in zip(v_idx_c, dec4_c_sub):
                dec4_c[io] = sv
            cands4_c = []
            for s_safe in dec4_c:
                m = Chem.MolFromSmiles(s_safe) if s_safe else None
                if m is None:
                    cands4_c.append((None, None, False))
                else:
                    siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                    cands4_c.append((siso, "", "." not in siso))

            for m_key, c_list in (
                ("M1_orig_single_valproj", _decode_graph_list(g1_all, strip_stereo=True)),
                ("M2_chiral_single_valproj", _decode_graph_list(g2_all, strip_stereo=False)),
                ("M3_chiral_twostage_valproj", _decode_graph_list(g3_all, strip_stereo=False)),
                ("M4_port_twostage", cands4_c),
            ):
                n_tot = len(c_list)
                n_st = n_2d = n_chi = 0
                for ti, (siso, _s2d, is_st) in zip(task_idx_list, c_list):
                    if is_st and siso:
                        m = Chem.MolFromSmiles(siso)
                        if m is not None:
                            n_st += 1
                            qm = q_mols[ti]
                            if m.GetNumHeavyAtoms() > qm.GetNumAtoms() and m.HasSubstructMatch(qm, useChirality=False):
                                n_2d += 1
                                if m.HasSubstructMatch(qm, useChirality=True):
                                    n_chi += 1
                suite_res[m_key].append({
                    "strict_single_pct": 100.0 * n_st / max(1, n_tot),
                    "core_2d_match_pct": 100.0 * n_2d / max(1, n_tot),
                    "core_chiral_match_pct": 100.0 * n_chi / max(1, n_tot),
                    "chiral_retention_given_2d_pct": 100.0 * n_chi / max(1, n_2d),
                })

        report["eval2c_unified_chiral_core_completion"][suite_key] = {
            "n_cores": len(tasks_list),
            "models": {
                mk: {metric: round(float(np.mean([s[metric] for s in sms])), 2) for metric in sms[0]}
                for mk, sms in suite_res.items()
            },
        }
        print(f"  [Eval2C | {suite_key}] {report['eval2c_unified_chiral_core_completion'][suite_key]}", flush=True)
    _save_progress()

    # ==========================================================================
    # 5. Eval 2D: Multi-Pharmacophore Co-Retention (`k = 1, 2, 3`)
    # ==========================================================================
    _run_eval2d_symmetric()

    report["total_elapsed_seconds"] = round(time.time() - t_global, 2)
    _save_progress()
    print(f"\n[Module2 DONE] Saved full report to {report_path} in {time.time()-t_global:.1f}s", flush=True)


if __name__ == "__main__":
    main()
