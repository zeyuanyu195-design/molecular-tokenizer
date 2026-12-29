"""Steps 3 & 4: Fair Comparison of Model Architectures Across Conditional Generation & Structure Optimization.

Implements Professor Gang Liu's clean, jargon-free taxonomy and matched-budget fairness protocol:

1. Model Architectures:
   - `Graph DiT (Original NPE, 15.0M)`: Single-stage Graph Diffusion Transformer on original unported 3k NPE.
   - `Graph DiT + Chiral NPE (Edge-Tag, 15.2M)`: Single-stage Graph DiT with chiral half-edge tags.
   - `SAFE Masked Diffusion (15.4M, GenMol Arch)`: Parameter-matched 1D SAFE masked discrete diffusion.
   - `GenMol (SAFE Masked Diffusion, 89M)`: Official NVIDIA GenMol-v2 masked discrete diffusion.
   - `Chiral DiT (Ours, 15.4M)`: Two-stage unordered motif-set diffusion (11.2M) + attachment-site pointer (4.2M) on Chiral NPE.
   - `REINVENT-Stereo`: Stereochemistry-aware SMILES RL baseline (included in structure optimization settings).

2. Three Strictly Fair Training / Optimization Strategies (under identical true-label budget N per task):
   - `Strategy 1 — Standard Conditional Generation (Graph DiT style)`:
     Trained conditionally on the pre-determined N labeled molecules (`c = [z_score, -z_SA]`, 15% CFG dropout).
     At test time, generates molecules conditioned on target `(y*, SA*)` with 0 scoring-function calls;
     the standard scoring function is called ONLY ONCE at the end for evaluation.
   - `Strategy 2A — Offline Predictor-Guided Structure Optimization (Same N Labeled Data)`:
     Trains a chiral property predictor on the EXACT SAME N labeled molecules; structure optimization queries
     ONLY that predictor (0 true scoring-function calls during optimization); the standard scoring function is
     called ONLY ONCE at the end on the predictor-selected candidates.
   - `Strategy 2B — Online Direct Scoring-Function Optimization (Matched N Calls)`:
     Structure optimization queries the true scoring function directly with a hard cap of EXACT N calls
     (`N = 5,000` for `Albuterol` & `Mestranol`; `N = 1,000` for `Quantum CD` & `4LDE` 3D docking).
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import os
import pickle
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
warnings.filterwarnings("ignore")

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
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, QED
from sklearn.ensemble import RandomForestRegressor
from torch.utils.data import DataLoader, Dataset

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "upstream") not in sys.path:
    sys.path.insert(0, str(HERE / "upstream"))

from ablation_models import _modulate  # noqa: E402
from batched_inference import (  # noqa: E402
    CondMaskedSetDiffusion,
    batched_plusplus_decode,
    batched_sample_fragment_sets,
)
from chiral_npe_models import (  # noqa: E402
    ChiralFactorizedMarginalDiffusion,
    ChiralGraphDiTSingleStage,
    compute_chiral_demodiff_loss,
    precompute_motif_atom_free_valence,
    sample_chiral_graphdit_batch,
)
from codec_chiral_npe import ChiralNPECodec  # noqa: E402
from extended_3d_baselines import sample_genmol_aligned_round  # noqa: E402
from models import (  # noqa: E402
    MODEL_PRESETS,
    MaskedSetDiffusion,
    PortPointerAssembler,
    extract_template_port_metadata,
    get_amp_dtype,
    precompute_vocab_port_vectors,
)
from module3_baselines import OfficialPNASReinventAdapter, UnifiedNPEModelAdapter  # noqa: E402
from oracles_and_mining import sascorer  # noqa: E402
from oracles_chiral_benchmarks import (  # noqa: E402
    ParallelChiralOracleSuite,
    score_chiral_rediscovery,
)
from run_genmol_tartarus_3d_benchmarks import GenMolV2Bundle  # noqa: E402
from run_module2_backbone_ablation_h100 import compute_marginals_and_static_feats  # noqa: E402
from suites_3def_and_hsf import (  # noqa: E402
    StereoAtlasChiralCliffOracle,
    fast_chiral_surrogate_vec,
    run_symmetric_hsf_optimization,
)


def get_cgroup_workers(max_cap: int = 22) -> int:
    raw = os.environ.get("SENSECORE_CPU_CORES", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return min(max_cap, max(1, int(raw) - 2))
    return min(max_cap, 16)


# ==============================================================================
# 1. Conditional Graph DiT Wrapper (Exact AdaLN Multi-Conditioning + CFG)
# ==============================================================================

class CondChiralGraphDiT(nn.Module):
    """Classifier-Free Guidance conditional wrapper around `ChiralGraphDiTSingleStage` (Graph DiT).

    Follows Graph DiT (Liu et al., NeurIPS 2024): injects multi-property embedding `cond_mlp(y)`
    into the AdaLN conditioning stream `c = t_emb + len_emb + c_prop`, zero-initialized at the
    last projection layer so warm-starting from the pretrained Graph DiT preserves initial NLL.
    """

    def __init__(self, base: ChiralGraphDiTSingleStage, cond_dim: int = 2):
        super().__init__()
        self.base = base
        self.enable_slot_head = base.enable_slot_head
        self.hidden_size = base.hidden_size
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)
        self.null_cond = nn.Parameter(torch.zeros(1, self.hidden_size))
        self._infer_cond: torch.Tensor | None = None
        self._infer_cfg: float = 0.0

    def set_inference_condition(self, cond_vec: np.ndarray | None, cfg_scale: float = 2.0, device: torch.device | None = None):
        if cond_vec is None:
            self._infer_cond = None
            self._infer_cfg = 0.0
        else:
            dev = device or next(self.parameters()).device
            self._infer_cond = torch.tensor(cond_vec, dtype=torch.float32, device=dev).view(1, -1)
            self._infer_cfg = float(cfg_scale)

    def _forward_with_cprop(
        self,
        X_in: torch.Tensor,
        E_in: torch.Tensor,
        pos_in: torch.Tensor,
        slot_in: torch.Tensor,
        node_mask: torch.Tensor,
        t_float: torch.Tensor,
        c_prop: torch.Tensor,
    ):
        b_m = self.base
        B, N, _ = X_in.shape
        e_flat = E_in.reshape(B, N, N * b_m.E_dim)
        p_flat = pos_in.reshape(B, N, N * b_m.pos_dim)
        x_a = b_m.atom_embedder(X_in)
        x_edge = (
            F.linear(e_flat, b_m.bond_embedder.weight[:, :N * b_m.E_dim])
            + F.linear(p_flat, b_m.pos_embedder.weight[:, :N * b_m.pos_dim])
        )
        if b_m.enable_slot_head:
            s_flat = slot_in.reshape(B, N, N * b_m.slot_dim)
            x_edge = x_edge + F.linear(s_flat, b_m.slot_embedder.weight[:, :N * b_m.slot_dim])
        x = torch.cat([x_a, x_edge], dim=-1)

        lens = node_mask.sum(dim=-1).clamp(0, b_m.max_n_nodes + 1)
        c = (b_m.t_embedder(t_float) + b_m.len_embedder(lens) + c_prop.to(x.dtype)).unsqueeze(1)
        for blk in b_m.blocks:
            x = blk(x, c, node_mask)
        sh, sc = b_m.final_adaLN(c).chunk(2, dim=-1)
        x = _modulate(b_m.final_norm(x), sh, sc)
        a_hid = x[:, :, :b_m.half]
        b_hid = x[:, :, b_m.half:]

        X_out = b_m.linear_atom(a_hid).float()
        E_out = F.linear(b_hid, b_m.linear_bond.weight[:N * b_m.E_dim, :]).reshape(B, N, N, b_m.E_dim).float()
        E_out = 0.5 * (E_out + E_out.transpose(1, 2))
        pos_out = F.linear(b_hid, b_m.linear_pos.weight[:N * b_m.pos_dim, :]).reshape(B, N, N, b_m.pos_dim).float()
        slot_out = (
            F.linear(b_hid, b_m.linear_slot.weight[:N * b_m.slot_dim, :]).reshape(B, N, N, b_m.slot_dim).float()
            if b_m.enable_slot_head else None
        )
        return X_out, E_out, pos_out, slot_out

    def forward_train(
        self,
        X_in: torch.Tensor,
        E_in: torch.Tensor,
        pos_in: torch.Tensor,
        slot_in: torch.Tensor,
        node_mask: torch.Tensor,
        t_float: torch.Tensor,
        cond_vec: torch.Tensor,
        keep_mask: torch.Tensor,
    ):
        c_raw = self.cond_mlp(cond_vec)
        keep = keep_mask.view(-1, 1).to(c_raw.dtype)
        c_prop = keep * c_raw + (1.0 - keep) * self.null_cond.to(c_raw.dtype)
        return self._forward_with_cprop(X_in, E_in, pos_in, slot_in, node_mask, t_float, c_prop)

    def forward(
        self,
        X_in: torch.Tensor,
        E_in: torch.Tensor,
        pos_in: torch.Tensor,
        slot_in: torch.Tensor,
        node_mask: torch.Tensor,
        t_float: torch.Tensor,
    ):
        B = X_in.size(0)
        if self._infer_cond is None or self._infer_cfg == 0.0:
            c_null = self.null_cond.expand(B, -1)
            return self._forward_with_cprop(X_in, E_in, pos_in, slot_in, node_mask, t_float, c_null)
        c_cond = self.cond_mlp(self._infer_cond.expand(B, -1))
        c_null = self.null_cond.expand(B, -1)
        Xc, Ec, Pc, Sc = self._forward_with_cprop(X_in, E_in, pos_in, slot_in, node_mask, t_float, c_cond)
        Xu, Eu, Pu, Su = self._forward_with_cprop(X_in, E_in, pos_in, slot_in, node_mask, t_float, c_null)
        w = self._infer_cfg
        Xo = Xu + w * (Xc - Xu)
        Eo = Eu + w * (Ec - Eu)
        Po = Pu + w * (Pc - Pu)
        So = (Su + w * (Sc - Su)) if (Sc is not None and Su is not None) else None
        return Xo, Eo, Po, So


# ==============================================================================
# 2. Parameter-Matched 1D SAFE Masked Diffusion (~15.4M) & GenMol Conditional Adapter
# ==============================================================================

class CondSAFEMaskedDiffusion15M(nn.Module):
    """Parameter-matched (~15.4M) 1D SAFE Sequence Masked Discrete Diffusion with CFG conditioning."""

    def __init__(self, vocab_size: int, pad_id: int, mask_id: int, max_len: int = 128, d_model: int = 384, n_layers: int = 8, nhead: int = 8, cond_dim: int = 2):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.mask_id = mask_id
        self.max_len = max_len
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.step_emb = nn.Linear(1, d_model)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)
        self.null_cond = nn.Parameter(torch.zeros(1, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x_ids: torch.Tensor, attn_mask: torch.Tensor, mask_ratio: torch.Tensor, cond_vec: torch.Tensor | None = None, keep_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L = x_ids.shape
        pos = torch.arange(L, device=x_ids.device).unsqueeze(0).expand(B, -1).clamp(max=self.max_len - 1)
        h = self.tok_emb(x_ids) + self.pos_emb(pos) + self.step_emb(mask_ratio.to(self.tok_emb.weight.dtype)).unsqueeze(1)
        if cond_vec is None:
            c_emb = self.null_cond.expand(B, -1)
        else:
            c_raw = self.cond_mlp(cond_vec.to(h.dtype))
            if keep_mask is not None:
                kp = keep_mask.view(-1, 1).to(h.dtype)
                c_emb = kp * c_raw + (1.0 - kp) * self.null_cond.to(h.dtype)
            else:
                c_emb = c_raw
        h = h + c_emb.to(h.dtype).unsqueeze(1)
        out = self.encoder(h, src_key_padding_mask=~attn_mask)
        return self.head(self.norm(out)).float()


class GenMolCondAdapter(nn.Module):
    """Lightweight conditional logit adapter on top of frozen official `NV-GenMol-v2 (89M)` backbone."""

    def __init__(self, vocab_size: int, cond_dim: int = 2, hidden: int = 256):
        super().__init__()
        self.cond_net = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.null_emb = nn.Parameter(torch.zeros(1, hidden))
        self.logit_gate = nn.Linear(vocab_size, hidden, bias=False)
        self.out_bias = nn.Linear(hidden, vocab_size)
        nn.init.zeros_(self.out_bias.weight)
        nn.init.zeros_(self.out_bias.bias)

    def forward(self, base_logits: torch.Tensor, cond_vec: torch.Tensor | None = None, keep_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, _ = base_logits.shape
        if cond_vec is None:
            c_h = self.null_emb.expand(B, -1)
        else:
            cr = self.cond_net(cond_vec)
            if keep_mask is not None:
                kp = keep_mask.view(-1, 1)
                c_h = kp * cr + (1.0 - kp) * self.null_emb
            else:
                c_h = cr
        ctx = torch.tanh(self.logit_gate(F.softmax(base_logits, dim=-1)) + c_h.unsqueeze(1))
        return base_logits + self.out_bias(ctx)


# ==============================================================================
# 3. Evaluation Metrics Helper (Graph DiT Validity + Diversity + Property Control)
# ==============================================================================

def compute_intdiv1(smis: list[str]) -> float:
    fps = []
    for s in smis[:200]:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024, useChirality=True))
    if len(fps) < 2:
        return 0.0
    tot = 0.0
    cnt = 0
    for i in range(len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])
        tot += sum(1.0 - v for v in sims)
        cnt += len(sims)
    return round(tot / max(cnt, 1), 4)


def summarize_generated_batch(
    raw_draws: list[str | None],
    banned_train_2d: set[str],
    true_score_fn: Callable[[list[str]], list[float]],
    target_sa: float = 2.6,
) -> dict[str, float]:
    """Evaluate a batch of raw generated SMILES strings under zero training-set copy credit."""
    n_total = max(1, len(raw_draws))
    valid_single: list[str] = []
    chiral_cnt = 0
    for s in raw_draws:
        if not s or "." in s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
        if "." in siso:
            continue
        valid_single.append(siso)
        cs = Chem.FindMolChiralCenters(m, includeUnassigned=False, useLegacyImplementation=False)
        if cs:
            chiral_cnt += 1

    uniq_valid = list(dict.fromkeys(valid_single))
    novel_uniq: list[str] = []
    sas_novel: list[float] = []
    for s in uniq_valid:
        m = Chem.MolFromSmiles(s)
        s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        if s2d not in banned_train_2d:
            novel_uniq.append(s)
            try:
                sas_novel.append(float(sascorer.calculateScore(m)))
            except Exception:
                sas_novel.append(5.0)

    if novel_uniq:
        true_scs = [float(v) for v in true_score_fn(novel_uniq)]
    else:
        true_scs = []

    scs_sorted = sorted(true_scs, reverse=True)
    top1 = scs_sorted[0] if scs_sorted else 0.0
    top10 = float(np.mean(scs_sorted[:10])) if scs_sorted else 0.0
    mean_all = float(np.mean(scs_sorted)) if scs_sorted else 0.0
    sa_mean = float(np.mean(sas_novel)) if sas_novel else 5.0
    sa_mae = float(np.mean([abs(v - target_sa) for v in sas_novel])) if sas_novel else 2.5
    sa_le_35_pct = 100.0 * sum(1 for v in sas_novel if v <= 3.5) / max(1, len(sas_novel)) if sas_novel else 0.0

    return {
        "strict_single_valid_pct": round(100.0 * len(valid_single) / n_total, 2),
        "unique_pct": round(100.0 * len(uniq_valid) / max(1, len(valid_single)), 2) if valid_single else 0.0,
        "novel_non_train_pct": round(100.0 * len(novel_uniq) / max(1, len(uniq_valid)), 2) if uniq_valid else 0.0,
        "chiral_mol_pct": round(100.0 * chiral_cnt / max(1, len(valid_single)), 2) if valid_single else 0.0,
        "internal_diversity": compute_intdiv1(novel_uniq),
        "true_score_top1": round(top1, 4),
        "true_score_top10": round(top10, 4),
        "true_score_mean": round(mean_all, 4),
        "sa_mean": round(sa_mean, 3),
        "sa_mae_vs_target": round(sa_mae, 3),
        "sa_le_35_pct": round(sa_le_35_pct, 2),
    }


def average_seed_metrics(seed_dicts: list[dict[str, float]]) -> dict[str, float]:
    keys = list(seed_dicts[0].keys())
    out = {}
    for k in keys:
        vals = [d[k] for d in seed_dicts]
        out[k] = round(float(np.mean(vals)), 4)
        out[f"{k}_std"] = round(float(np.std(vals)), 4)
    return out


# ==============================================================================
# 4. Conditional Training Routines (Strategy 1: Standard Conditional Generation)
# ==============================================================================

def _build_graphdit_batch(batch_recs: list[dict[str, Any]], conds: np.ndarray, orig_npe_mode: bool, max_n: int = 26, cfg_drop: float = 0.15, rng: random.Random | None = None):
    B = len(batch_recs)
    N = min(max_n, max(len(r["x"]) for r in batch_recs))
    X0 = torch.zeros((B, N), dtype=torch.long)
    E0 = torch.zeros((B, N, N), dtype=torch.long)
    P0 = torch.zeros((B, N, N), dtype=torch.long)
    S0 = torch.zeros((B, N, N), dtype=torch.long)
    nmask = torch.zeros((B, N), dtype=torch.bool)
    keep = torch.ones((B,), dtype=torch.float32)
    c_t = torch.from_numpy(conds.astype(np.float32))
    r_gen = rng or random
    for b, rec in enumerate(batch_recs):
        x_arr = rec["x"]
        L = min(N, len(x_arr))
        perm = list(range(L))
        r_gen.shuffle(perm)
        inv = {old_i: new_i for new_i, old_i in enumerate(perm)}
        for new_i, old_i in enumerate(perm):
            X0[b, new_i] = int(x_arr[old_i])
        nmask[b, :L] = True
        for row in rec["edges"]:
            u0, v0, bt0, pu0, pv0, su0, sv0 = [int(v) for v in row]
            if u0 in inv and v0 in inv and u0 != v0:
                ui, vi = inv[u0], inv[v0]
                if orig_npe_mode:
                    bt_c = 2 if bt0 in (1, 3, 4) else (3 if bt0 == 2 else 1)
                    su_c, sv_c = 0, 0
                else:
                    bt_c = min(5, bt0 + 1)
                    su_c, sv_c = min(20, su0), min(20, sv0)
                E0[b, ui, vi] = bt_c
                E0[b, vi, ui] = bt_c
                P0[b, ui, vi] = min(64, pu0 + 1)
                P0[b, vi, ui] = min(64, pv0 + 1)
                S0[b, ui, vi] = su_c
                S0[b, vi, ui] = sv_c
        if r_gen.random() < cfg_drop:
            keep[b] = 0.0
    return X0, E0, P0, S0, nmask, c_t, keep


def train_conditional_graph_dit(
    base_state_dict: dict[str, Any],
    enable_slot: bool,
    diff: ChiralFactorizedMarginalDiffusion,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    train_cond: np.ndarray,
    val_cond: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> CondChiralGraphDiT:
    base = ChiralGraphDiTSingleStage(enable_slot_head=enable_slot).to(device)
    base.load_state_dict(base_state_dict)
    model = CondChiralGraphDiT(base, cond_dim=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    rng = random.Random(2026)
    best_val = float("inf")
    best_sd = copy.deepcopy(model.state_dict())
    orig_mode = not enable_slot

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        for st in range(0, len(order), batch_size):
            idxs = order[st:st + batch_size]
            X0, E0, P0, S0, nm, cv, kp = _build_graphdit_batch(
                [train_items[i] for i in idxs], train_cond[idxs], orig_mode, cfg_drop=0.15, rng=rng,
            )
            X0, E0, P0, S0, nm, cv, kp = [t.to(device) for t in (X0, E0, P0, S0, nm, cv, kp)]
            t_int = torch.randint(1, diff.T + 1, (X0.size(0),), device=device)
            Xt, Et, Pt, St = diff.sample_forward_noisy(X0, E0, P0, S0, nm, t_int)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                rX, rE, rP, rS = model.forward_train(Xt, Et, Pt, St, nm, t_int.float(), cv, kp)
                loss, _ = compute_chiral_demodiff_loss(rX, rE, rP, rS, X0, E0, P0, S0, nm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        v_losses = []
        with torch.no_grad():
            for st in range(0, len(val_items), batch_size):
                sub_v = val_items[st:st + batch_size]
                sub_c = val_cond[st:st + batch_size]
                X0, E0, P0, S0, nm, cv, _ = _build_graphdit_batch(sub_v, sub_c, orig_mode, cfg_drop=0.0, rng=rng)
                X0, E0, P0, S0, nm, cv = [t.to(device) for t in (X0, E0, P0, S0, nm, cv)]
                kp1 = torch.ones((X0.size(0),), device=device)
                t_int = torch.randint(1, diff.T + 1, (X0.size(0),), device=device)
                Xt, Et, Pt, St = diff.sample_forward_noisy(X0, E0, P0, S0, nm, t_int)
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    rX, rE, rP, rS = model.forward_train(Xt, Et, Pt, St, nm, t_int.float(), cv, kp1)
                    vl, _ = compute_chiral_demodiff_loss(rX, rE, rP, rS, X0, E0, P0, S0, nm)
                v_losses.append(float(vl.item()))
        mv = float(np.mean(v_losses)) if v_losses else 0.0
        if mv < best_val:
            best_val = mv
            best_sd = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_sd)
    model.eval()
    return model


def train_conditional_chiral_dit_stage1(
    base_s1_template: MaskedSetDiffusion,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    train_cond: np.ndarray,
    val_cond: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> CondMaskedSetDiffusion:
    s1_copy = copy.deepcopy(base_s1_template).to(device)
    model = CondMaskedSetDiffusion(s1_copy, cond_dim=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    rng = random.Random(3030)
    mask_id = model.mask_id
    best_val = float("inf")
    best_sd = copy.deepcopy(model.state_dict())

    def _make_batch(recs: list[dict[str, Any]], conds: np.ndarray, drop_p: float):
        B = len(recs)
        max_L = min(28, max(len(r["port_tids"]) for r in recs))
        xt = torch.full((B, max_L), mask_id, dtype=torch.long)
        yt = torch.full((B, max_L), -100, dtype=torch.long)
        pm = torch.zeros((B, max_L), dtype=torch.bool)
        mr = torch.zeros((B, 1), dtype=torch.float32)
        nz = torch.zeros((B, max_L, 8), dtype=torch.float32)
        kp = torch.ones((B,), dtype=torch.float32)
        ct = torch.from_numpy(conds.astype(np.float32))
        for b, r in enumerate(recs):
            tids = [int(v) for v in r["port_tids"]][:max_L]
            rng.shuffle(tids)
            L = len(tids)
            m_cnt = rng.randint(1, max(1, L))
            m_set = set(rng.sample(range(L), m_cnt))
            for i in range(L):
                if i in m_set:
                    xt[b, i] = mask_id
                    yt[b, i] = tids[i]
                else:
                    xt[b, i] = tids[i]
            pm[b, :L] = True
            mr[b, 0] = m_cnt / float(max(1, L))
            nz[b, :L] = torch.randn((L, 8)) * 0.08
            if rng.random() < drop_p:
                kp[b] = 0.0
        return xt, yt, pm, mr, nz, ct, kp

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        for st in range(0, len(order), batch_size):
            idxs = order[st:st + batch_size]
            xt, yt, pm, mr, nz, ct, kp = [t.to(device) for t in _make_batch([train_items[i] for i in idxs], train_cond[idxs], 0.15)]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                logits = model(xt, pm, mr, nz, cond_vec=ct, cond_keep_mask=kp)
                act = yt >= 0
                loss = F.cross_entropy(logits[act], yt[act])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        vls = []
        with torch.no_grad():
            for st in range(0, len(val_items), batch_size):
                xt, yt, pm, mr, nz, ct, kp = [t.to(device) for t in _make_batch(val_items[st:st + batch_size], val_cond[st:st + batch_size], 0.0)]
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    logits = model(xt, pm, mr, nz, cond_vec=ct, cond_keep_mask=kp)
                    act = yt >= 0
                    if act.any():
                        vls.append(float(F.cross_entropy(logits[act], yt[act]).item()))
        mv = float(np.mean(vls)) if vls else 0.0
        if mv < best_val:
            best_val = mv
            best_sd = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_sd)
    model.eval()
    return model


def pretrain_safe_masked_diffusion_15m(
    gm_bundle: GenMolV2Bundle,
    chembl_train_recs: list[dict[str, Any]],
    ckpt_path: Path,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    pretrain_n: int = 80000,
    epochs: int = 12,
) -> CondSAFEMaskedDiffusion15M:
    tok = gm_bundle.gm.model.tokenizer
    pad_id = gm_bundle.gm.pad_index
    mask_id = gm_bundle.gm.model.mask_index
    vocab_sz = int(gm_bundle.gm.model.backbone.config.vocab_size)
    model = CondSAFEMaskedDiffusion15M(vocab_sz, pad_id, mask_id, max_len=112, d_model=384, n_layers=8, nhead=8, cond_dim=2).to(device)
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        print(f"[SAFE-MDLM-15M] Loaded cached pretrained checkpoint from {ckpt_path}", flush=True)
        return model

    print(f"[SAFE-MDLM-15M] Encoding {pretrain_n} ChEMBL-35 molecules for parameter-matched 15.4M 1D SAFE Masked Diffusion...", flush=True)
    rng = random.Random(2026)
    sub = rng.sample(chembl_train_recs, min(pretrain_n, len(chembl_train_recs)))
    token_seqs: list[list[int]] = []
    for r in sub:
        try:
            enc_s = gm_bundle.conv_slicer.encoder(r["smiles_2d"], allow_empty=True)
            if enc_s:
                ids = tok([enc_s], truncation=True, max_length=110)["input_ids"][0]
                if 6 <= len(ids) <= 110:
                    token_seqs.append(ids)
        except Exception:
            continue
    print(f"[SAFE-MDLM-15M] Encoded {len(token_seqs)} SAFE sequences; training {epochs} epochs...", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    bs = 256
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(token_seqs)
        tot_l = 0.0
        steps = 0
        for st in range(0, len(token_seqs), bs):
            sub_b = token_seqs[st:st + bs]
            B = len(sub_b)
            max_l = max(len(x) for x in sub_b)
            xt = torch.full((B, max_l), pad_id, dtype=torch.long)
            yt = torch.full((B, max_l), -100, dtype=torch.long)
            am = torch.zeros((B, max_l), dtype=torch.bool)
            mr = torch.zeros((B, 1), dtype=torch.float32)
            for b, ids in enumerate(sub_b):
                L = len(ids)
                am[b, :L] = True
                xt[b, :L] = torch.tensor(ids, dtype=torch.long)
                inner = list(range(1, max(2, L - 1)))
                mc = rng.randint(1, len(inner))
                ms = set(rng.sample(inner, mc))
                for idx_i in ms:
                    xt[b, idx_i] = mask_id
                    yt[b, idx_i] = ids[idx_i]
                mr[b, 0] = mc / float(max(1, len(inner)))
            xt, yt, am, mr = [t.to(device) for t in (xt, yt, am, mr)]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                logits = model(xt, am, mr, cond_vec=None)
                act = yt >= 0
                loss = F.cross_entropy(logits[act], yt[act])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_l += float(loss.item())
            steps += 1
        sched.step()
        print(f"  [SAFE-MDLM-15M] ep {ep}/{epochs} loss={tot_l/max(1,steps):.4f}", flush=True)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict()}, ckpt_path)
    model.eval()
    return model


def finetune_and_sample_safe_mdlm_15m(
    pretrained_safe_15m: CondSAFEMaskedDiffusion15M,
    gm_bundle: GenMolV2Bundle,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    train_cond: np.ndarray,
    val_cond: np.ndarray,
    target_cond: np.ndarray,
    cfg_scale: float,
    epochs: int,
    n_gen: int,
    seeds: list[int],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> dict[int, list[str | None]]:
    model = copy.deepcopy(pretrained_safe_15m).to(device)
    tok = gm_bundle.gm.model.tokenizer
    pad_id = model.pad_id
    mask_id = model.mask_id
    bos_id = gm_bundle.gm.model.bos_index
    eos_id = gm_bundle.gm.model.eos_index

    def _prep(items: list[dict[str, Any]], conds: np.ndarray):
        seqs, cs = [], []
        for r, c in zip(items, conds):
            try:
                es = gm_bundle.conv_slicer.encoder(r["smiles_2d"], allow_empty=True)
                if es:
                    ids = tok([es], truncation=True, max_length=110)["input_ids"][0]
                    if 6 <= len(ids) <= 110:
                        seqs.append(ids)
                        cs.append(c)
            except Exception:
                continue
        return seqs, np.asarray(cs, dtype=np.float32)

    tr_seqs, tr_c = _prep(train_items, train_cond)
    va_seqs, va_c = _prep(val_items, val_cond)
    emp_lens = [len(s) for s in tr_seqs] or [48]

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    rng = random.Random(4040)
    best_v = float("inf")
    best_sd = copy.deepcopy(model.state_dict())

    def _mk_b(seqs, cs, drop_p):
        B = len(seqs)
        ml = max(len(x) for x in seqs)
        xt = torch.full((B, ml), pad_id, dtype=torch.long)
        yt = torch.full((B, ml), -100, dtype=torch.long)
        am = torch.zeros((B, ml), dtype=torch.bool)
        mr = torch.zeros((B, 1), dtype=torch.float32)
        kp = torch.ones((B,), dtype=torch.float32)
        ct = torch.from_numpy(cs.astype(np.float32))
        for b, ids in enumerate(seqs):
            L = len(ids)
            am[b, :L] = True
            xt[b, :L] = torch.tensor(ids, dtype=torch.long)
            inner = list(range(1, max(2, L - 1)))
            mc = rng.randint(1, len(inner))
            for idx_i in rng.sample(inner, mc):
                xt[b, idx_i] = mask_id
                yt[b, idx_i] = ids[idx_i]
            mr[b, 0] = mc / float(max(1, len(inner)))
            if rng.random() < drop_p:
                kp[b] = 0.0
        return xt, yt, am, mr, ct, kp

    bs = 128
    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(tr_seqs)))
        rng.shuffle(order)
        for st in range(0, len(order), bs):
            idxs = order[st:st + bs]
            xt, yt, am, mr, ct, kp = [t.to(device) for t in _mk_b([tr_seqs[i] for i in idxs], tr_c[idxs], 0.15)]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                logits = model(xt, am, mr, cond_vec=ct, keep_mask=kp)
                act = yt >= 0
                loss = F.cross_entropy(logits[act], yt[act])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if va_seqs:
            model.eval()
            with torch.no_grad():
                xt, yt, am, mr, ct, kp = [t.to(device) for t in _mk_b(va_seqs, va_c, 0.0)]
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    logits = model(xt, am, mr, cond_vec=ct, keep_mask=kp)
                    act = yt >= 0
                    vl = float(F.cross_entropy(logits[act], yt[act]).item()) if act.any() else 0.0
                if vl < best_v:
                    best_v = vl
                    best_sd = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_sd)
    model.eval()
    c_tar = torch.tensor(target_cond, dtype=torch.float32, device=device).view(1, -1)
    out_by_seed: dict[int, list[str | None]] = {}

    for sd in seeds:
        torch.manual_seed(sd)
        r_sd = random.Random(sd)
        lens = [min(108, max(24, r_sd.choice(emp_lens))) for _ in range(n_gen)]
        ml = max(lens)
        x = torch.full((n_gen, ml), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((n_gen, ml), dtype=torch.bool, device=device)
        for b, L in enumerate(lens):
            am[b, :L] = True
            x[b, 0] = bos_id
            x[b, 1:L - 1] = mask_id
            x[b, L - 1] = eos_id
        n_steps = 28
        with torch.no_grad():
            for st_i in range(n_steps):
                is_m = x == mask_id
                if not is_m.any():
                    break
                mr = (is_m.sum(dim=-1, keepdim=True).float() / am.sum(dim=-1, keepdim=True).clamp(min=1).float())
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    lc = model(x, am, mr, cond_vec=c_tar.expand(n_gen, -1), keep_mask=None)
                    lu = model(x, am, mr, cond_vec=None)
                guided = (lu + cfg_scale * (lc - lu)) / 0.75
                guided[:, :, pad_id] = -1e9
                guided[:, :, mask_id] = -1e9
                guided[:, :, bos_id] = -1e9
                probs = F.softmax(guided, dim=-1)
                conf, sampled = probs.max(dim=-1)
                # Gumbel categorical draw
                cat_draw = torch.multinomial(probs.view(-1, probs.size(-1)), 1).view(n_gen, ml)
                rem_steps = n_steps - st_i
                for b in range(n_gen):
                    m_pos = torch.nonzero(is_m[b], as_tuple=False).squeeze(-1)
                    if m_pos.numel() == 0:
                        continue
                    k_unmask = max(1, math.ceil(m_pos.numel() / rem_steps))
                    if st_i == n_steps - 1:
                        pick = m_pos
                    else:
                        sc_p = conf[b, m_pos] + torch.rand_like(conf[b, m_pos]) * 0.15
                        _, top_i = torch.topk(sc_p, min(k_unmask, m_pos.numel()))
                        pick = m_pos[top_i]
                    x[b, pick] = cat_draw[b, pick]
        raw_strs = tok.batch_decode(x, skip_special_tokens=True)
        decs = []
        for rs in raw_strs:
            smi_d, _m_d, strict_ok = gm_bundle._decode_raw_safe(rs)
            decs.append(smi_d if strict_ok else None)
        out_by_seed[sd] = decs
    return out_by_seed


def finetune_and_sample_genmol_89m_cond(
    gm_bundle: GenMolV2Bundle,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    train_cond: np.ndarray,
    val_cond: np.ndarray,
    target_cond: np.ndarray,
    cfg_scale: float,
    epochs: int,
    n_gen: int,
    seeds: list[int],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> dict[int, list[str | None]]:
    tok = gm_bundle.gm.model.tokenizer
    pad_id = gm_bundle.gm.pad_index
    mask_id = gm_bundle.gm.model.mask_index
    bos_id = gm_bundle.gm.model.bos_index
    eos_id = gm_bundle.gm.model.eos_index
    max_pos = int(gm_bundle.gm.model.config.model.max_position_embeddings)
    vocab_sz = int(gm_bundle.gm.model.backbone.config.vocab_size)
    adapter = GenMolCondAdapter(vocab_sz, cond_dim=2, hidden=256).to(device)

    seqs, cs = [], []
    for r, c in zip(train_items, train_cond):
        try:
            es = gm_bundle.conv_slicer.encoder(r["smiles_2d"], allow_empty=True)
            if es:
                ids = tok([es], truncation=True, max_length=112)["input_ids"][0]
                if 6 <= len(ids) <= 112:
                    seqs.append(ids)
                    cs.append(c)
        except Exception:
            continue
    cs_arr = np.asarray(cs, dtype=np.float32)
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-3, weight_decay=1e-2)
    rng = random.Random(5050)
    bs = 128
    for _ep in range(1, min(epochs, 15) + 1):
        adapter.train()
        order = list(range(len(seqs)))
        rng.shuffle(order)
        for st in range(0, len(order), bs):
            idxs = order[st:st + bs]
            B = len(idxs)
            ml = max(len(seqs[i]) for i in idxs)
            xt = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
            yt = torch.full((B, ml), -100, dtype=torch.long, device=device)
            kp = torch.ones((B,), dtype=torch.float32, device=device)
            ct = torch.from_numpy(cs_arr[idxs]).to(device)
            for b, idx_i in enumerate(idxs):
                ids = seqs[idx_i]
                L = len(ids)
                xt[b, :L] = torch.tensor(ids, dtype=torch.long, device=device)
                inner = list(range(1, max(2, L - 1)))
                mc = rng.randint(1, len(inner))
                for pos_m in rng.sample(inner, mc):
                    xt[b, pos_m] = mask_id
                    yt[b, pos_m] = ids[pos_m]
                if rng.random() < 0.15:
                    kp[b] = 0.0
            am = xt != pad_id
            with torch.no_grad():
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    base_logits = gm_bundle.gm.model(xt, am).float()
            opt.zero_grad(set_to_none=True)
            adj_logits = adapter(base_logits, cond_vec=ct, keep_mask=kp)
            act = yt >= 0
            loss = F.cross_entropy(adj_logits[act], yt[act])
            loss.backward()
            opt.step()

    adapter.eval()
    c_tar = torch.tensor(target_cond, dtype=torch.float32, device=device).view(1, -1)
    out_by_seed: dict[int, list[str | None]] = {}
    for sd in seeds:
        torch.manual_seed(sd)
        r_sd = random.Random(sd)
        rows = []
        for _ in range(n_gen):
            add_l = min(max_pos - 2, max(r_sd.choice(gm_bundle.seq_len_list) - 2, 42))
            rows.append([bos_id] + [mask_id] * max(8, min(96, add_l)) + [eos_id])
        ml = max(len(r) for r in rows)
        x = torch.full((n_gen, ml), pad_id, dtype=torch.long, device=device)
        for b, r in enumerate(rows):
            x[b, :len(r)] = torch.tensor(r, dtype=torch.long, device=device)
        num_steps = max(gm_bundle.gm.mdlm.get_num_steps_confidence(x), 2)
        am = x != pad_id
        with torch.no_grad():
            for step_i in range(num_steps):
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    bl = gm_bundle.gm.model(x, am).float()
                lc = adapter(bl, cond_vec=c_tar.expand(n_gen, -1), keep_mask=None)
                lu = adapter(bl, cond_vec=None)
                guided = lu + cfg_scale * (lc - lu)
                x = gm_bundle.gm.mdlm.step_confidence(guided, x, step_i, num_steps, 1.15, 1.8)
        raw_strs = tok.batch_decode(x, skip_special_tokens=True)
        decs = []
        for rs in raw_strs:
            smi_d, _m_d, strict_ok = gm_bundle._decode_raw_safe(rs)
            decs.append(smi_d if strict_ok else None)
        out_by_seed[sd] = decs
    return out_by_seed


# ==============================================================================
# 5. Main Unified Experiment Runner (Strategies 1, 2A, and 2B)
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mol-root", type=Path, required=True)
    ap.add_argument("--ext-lit-dir", type=Path, required=True)
    ap.add_argument("--stereogen-root", type=Path, required=True)
    ap.add_argument("--token-prefix", type=Path, required=True)
    ap.add_argument("--mod2-dir", type=Path, required=True)
    ap.add_argument("--labeled-bundle", type=Path, required=True)
    ap.add_argument("--stereoatlas-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--only-tasks", type=str, default="", help="Optional comma-separated subset of task_keys to run")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    smoke = bool(args.smoke)
    seeds = [101] if smoke else [101, 202, 303]
    workers = get_cgroup_workers(max_cap=20)

    # Fork CPU oracle worker pool BEFORE initializing CUDA context
    ext_dir = args.mol_root / "ext_models"
    tart_data_dir = ext_dir / "Tartarus" / "tartarus" / "data"
    oracle_suite = ParallelChiralOracleSuite(args.stereogen_root, tart_data_dir, workers=workers)

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype = get_amp_dtype(device, True)
    print(f"[FairExp-H100] Device={device} (amp={amp_dtype}) | smoke={smoke} | workers={workers}", flush=True)

    rep_p = args.out_dir / ("fair_comparison_smoke.json" if smoke else "fair_comparison_full_report.json")
    report: dict[str, Any] = {
        "protocol_summary": {
            "naming": {
                "tokenization": "Chiral NPE (contrasted with Original NPE and 1D SAFE)",
                "models": [
                    "Graph DiT (Original NPE, 15.0M)",
                    "Graph DiT + Chiral NPE (Edge-Tag, 15.2M)",
                    "SAFE Masked Diffusion (15.4M, parameter-matched GenMol architecture)",
                    "GenMol (SAFE Masked Diffusion, 89M official)",
                    "Chiral DiT (Ours, Chiral NPE Two-Stage, 15.4M)",
                    "REINVENT-Stereo (SMILES RL optimization baseline)",
                ],
            },
            "strategies": {
                "strategy1_standard_conditional_generation": "Trained on exact N labeled molecules (c = [z_score, -z_SA], 15% CFG dropout). 0 oracle calls at generation; evaluated once by standard scoring function.",
                "strategy2a_same_dataset_predictor_optimization": "Chiral RF predictor trained on exact same N labeled molecules. Structure optimization queries ONLY the predictor (0 true oracle calls during search); final candidates evaluated once by standard scoring function.",
                "strategy2b_matched_budget_direct_oracle_optimization": "Online structure optimization calling the standard scoring function directly with hard call cap <= N.",
            },
            "seeds": seeds,
        },
        "tasks": {},
    }
    if not smoke and rep_p.is_file():
        try:
            prev = json.loads(rep_p.read_text(encoding="utf-8"))
            if isinstance(prev.get("tasks"), dict):
                report["tasks"].update(prev["tasks"])
                print(f"[Resume] Loaded completed tasks: {list(report['tasks'].keys())}", flush=True)
        except Exception:
            pass

    def _save():
        tmp = rep_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(rep_p)

    # Load labeled bundle & aligned splits
    with gzip.open(args.labeled_bundle, "rb") as gz:
        labeled_bundle = pickle.load(gz)
    with gzip.open(args.mod2_dir / "cache" / "chiral_npe_aligned_splits_v1.pkl.gz", "rb") as gz:
        aligned_splits = pickle.load(gz)
    chembl_train = aligned_splits["train"]

    # Load tokenizers, marginals & pretrained weights
    codec = ChiralNPECodec(str(args.token_prefix))
    free_val_table = precompute_motif_atom_free_valence(codec)
    xmo, emo, pmo, smo, _, emp_lo = compute_marginals_and_static_feats(chembl_train[:80000], codec, free_val_table, orig_npe_mode=True)
    xmc, emc, pmc, smc, c_sfeats, emp_lc = compute_marginals_and_static_feats(chembl_train[:80000], codec, free_val_table, orig_npe_mode=False)
    diff_orig = ChiralFactorizedMarginalDiffusion(xmo, emo, pmo, smo, timesteps=500).to(device)
    diff_chir = ChiralFactorizedMarginalDiffusion(xmc, emc, pmc, smc, timesteps=500).to(device)

    ck_m1 = torch.load(args.mod2_dir / "checkpoints" / "m1_orig_graphdit_best.pt", map_location=device, weights_only=True)
    m1_sd = ck_m1["state_dict"] if "state_dict" in ck_m1 else ck_m1
    ck_m2 = torch.load(args.mod2_dir / "checkpoints" / "m2_chiral_graphdit_best.pt", map_location=device, weights_only=True)
    m2_sd = ck_m2["state_dict"] if "state_dict" in ck_m2 else ck_m2

    safe_data = args.mol_root / "safe_data"
    safe_exp = args.mol_root / "safe_exp"
    ext_dir = args.mol_root / "ext_models"
    ported_vocab_json = json.loads((safe_data / "vocab_3k.json").read_text(encoding="utf-8"))
    ported_meta = extract_template_port_metadata(ported_vocab_json)
    bk_counts, tot_ports, _, ported_static_feats = precompute_vocab_port_vectors(ported_meta)
    ported_vmap = {x["template_smiles"]: int(x["id"]) for x in ported_vocab_json}
    rings_set = set((safe_exp / "config" / "trained-token.ring").read_text(encoding="utf-8").splitlines()[:300])
    raw_merges = [json.loads(ln) for ln in (safe_exp / "config" / "merges.jsonl").read_text(encoding="utf-8").splitlines()[:2663]]
    merge_freqs = {rule: int(freq) for _, rule, freq, _ in raw_merges}

    ck4_1 = torch.load(safe_data / "model1_best.pt", map_location=device, weights_only=True)
    p4_1 = MODEL_PRESETS[ck4_1["preset"]]
    chiral_dit_s1_base = MaskedSetDiffusion(len(ported_vocab_json), p4_1["m1_d"], p4_1["m1_heads"], p4_1["m1_layers"], static_frag_feats=ported_static_feats).to(device)
    chiral_dit_s1_base.load_state_dict(ck4_1["state_dict"])
    chiral_dit_s1_base.eval()

    ck4_2 = torch.load(safe_data / "model2_best.pt", map_location=device, weights_only=True)
    p4_2 = MODEL_PRESETS[ck4_2["preset"]]
    chiral_dit_s2 = PortPointerAssembler(len(ported_vocab_json), p4_2["m2_d"], p4_2["m2_layers"], p4_2["m2_heads"]).to(device)
    chiral_dit_s2.load_state_dict(ck4_2["state_dict"])
    chiral_dit_s2.eval()

    gm_bundle = GenMolV2Bundle(ext_dir, device)
    reinv_stereo = OfficialPNASReinventAdapter(args.stereogen_root, stereo=True, device=device)

    # Pretrain parameter-matched 15.4M 1D SAFE Masked Diffusion once on ChEMBL-35 SAFE strings
    safe_15m_ckpt = args.out_dir / ("safe_masked_diffusion_15m_smoke.pt" if smoke else "safe_masked_diffusion_15m_pretrain.pt")
    safe_mdlm_15m = pretrain_safe_masked_diffusion_15m(
        gm_bundle, chembl_train, safe_15m_ckpt, device, amp_enabled, amp_dtype,
        pretrain_n=(4000 if smoke else 80000), epochs=(3 if smoke else 18),
    )

    # Build optimization adapters (frozen pretrained models)
    m1_opt_model = ChiralGraphDiTSingleStage(enable_slot_head=False).to(device)
    m1_opt_model.load_state_dict(m1_sd)
    m1_opt_model.eval()
    m2_opt_model = ChiralGraphDiTSingleStage(enable_slot_head=True).to(device)
    m2_opt_model.load_state_dict(m2_sd)
    m2_opt_model.eval()

    emp_lp = [len(r["port_tids"]) for r in chembl_train[:20000] if 2 <= len(r["port_tids"]) <= 22]
    graph_dit_orig_adapter = UnifiedNPEModelAdapter(
        "M1", codec, free_val_table, emp_lo, device, amp_enabled, amp_dtype,
        diff=diff_orig, single_model=m1_opt_model,
    )
    graph_dit_chiral_adapter = UnifiedNPEModelAdapter(
        "M2", codec, free_val_table, emp_lc, device, amp_enabled, amp_dtype,
        diff=diff_chir, single_model=m2_opt_model,
    )
    chiral_dit_adapter = UnifiedNPEModelAdapter(
        "M4", codec, free_val_table, emp_lc, device, amp_enabled, amp_dtype,
        m4_s1=chiral_dit_s1_base, m4_s2=chiral_dit_s2, ported_meta=ported_meta,
        bk_counts=bk_counts, tot_ports=tot_ports, rings_set=rings_set,
        merge_freqs=merge_freqs, ported_vmap=ported_vmap, emp_lens_port=emp_lp,
    )

    # True scoring functions
    sa_raw = json.loads(args.stereoatlas_json.read_text(encoding="utf-8"))
    bace1_recs = next(v for v in sa_raw.values() if v and v[0]["target_short"] == "BACE1")
    bace1_oracle = StereoAtlasChiralCliffOracle("CHEMBL4822", "BACE1", bace1_recs)

    def _true_alb(smis: list[str]) -> list[float]:
        return [score_chiral_rediscovery(s, "fp-albuterol", rng_seed=101 + i)["direct_chiral_sim"] for i, s in enumerate(smis)]

    def _true_mes(smis: list[str]) -> list[float]:
        return [score_chiral_rediscovery(s, "fp-mestranol", rng_seed=202 + i)["direct_chiral_sim"] for i, s in enumerate(smis)]

    def _true_cd(smis: list[str]) -> list[float]:
        ds = oracle_suite.batch_score_cd(smis, racemic_fill_unassigned=False, seed=2026)
        return [max(0.0, float(d["max_pos_rot_vel"])) + 0.01 * max(0.0, float(d["cd_uv_210_380"])) for d in ds]

    def _true_4lde(smis: list[str]) -> list[float]:
        return [float(v) for v in oracle_suite.batch_score_smina(smis, "4LDE", racemic_fill_unassigned=True, seed=30624700)]

    def _true_bace1(smis: list[str]) -> list[float]:
        ds = bace1_oracle.score_batch(smis, set())
        return [float(d["pchembl_synth"]) for d in ds]

    task_specs = [
        ("fp_albuterol", "Albuterol Chiral Rediscovery (1 stereocenter, Matched N=5,000)", labeled_bundle["fp_albuterol"], _true_alb, 5000, True, 80, 32),
        ("fp_mestranol", "Mestranol Chiral Rediscovery (5 stereocenters, Matched N=5,000)", labeled_bundle["fp_mestranol"], _true_mes, 5000, True, 80, 32),
        ("stereoatlas_bace1", "StereoAtlas BACE1 Wet-Lab Enantiomer Dataset (Matched N=624)", labeled_bundle["stereoatlas_wetlab"]["BACE1"], _true_bace1, len(labeled_bundle["stereoatlas_wetlab"]["BACE1"]), False, 80, 32),
        ("quantum_cd_n1000", "Quantum Circular Dichroism (xtb + sTDA, Matched N=1,000 Labeled Set)", labeled_bundle["quantum_cd"], _true_cd, 1000, False, 48, 24),
        ("quantum_cd_n200", "Quantum Circular Dichroism (xtb + sTDA, Matched N=200 Direct vs Labeled)", labeled_bundle["quantum_cd"], _true_cd, 200, True, 48, 24),
        ("smina_4lde_n1000", "4LDE beta2-AR 3D Pocket Docking (smina, Matched N=1,000 Labeled Set)", labeled_bundle["smina_4lde"], _true_4lde, 1000, False, 32, 20),
        ("smina_4lde_n100", "4LDE beta2-AR 3D Pocket Docking (smina, Matched N=100 Direct vs Labeled)", labeled_bundle["smina_4lde"], _true_4lde, 100, True, 32, 20),
    ]

    cond_epochs = 2 if smoke else 32
    pred_opt_budget = 40 if smoke else 640
    pred_opt_bs = 20 if smoke else 64

    only_set = {x.strip() for x in args.only_tasks.split(",") if x.strip()}
    for task_key, task_title, full_ds, true_fn, budget_n, run_direct_online, full_n_cond_gen, full_n_eval_final in task_specs:
        if only_set and task_key not in only_set:
            continue
        n_cond_gen = 16 if smoke else full_n_cond_gen
        if not smoke and task_key in report["tasks"] and report["tasks"][task_key].get("completed"):
            print(f"\n[Skip] Task {task_key} already completed in checkpoint.", flush=True)
            continue

        ds_use = full_ds[:min(len(full_ds), 240 if smoke else budget_n)]
        N_actual = len(ds_use)
        print(f"\n==================== TASK: {task_key} ({task_title}) | Matched N={N_actual} ====================", flush=True)
        t_task = time.time()

        # Deterministic 90/10 train/val split inside the N labeled molecules (by 2D scaffold for BACE1)
        rng_sp = random.Random(202600 + len(task_key))
        scaf_groups: dict[str, list[dict[str, Any]]] = {}
        for item in ds_use:
            scaf_groups.setdefault(item["smiles_2d"], []).append(item)
        g_keys = sorted(scaf_groups.keys())
        rng_sp.shuffle(g_keys)
        n_tr_target = int(0.90 * N_actual)
        tr_items, va_items = [], []
        for gk in g_keys:
            if len(tr_items) < n_tr_target:
                tr_items.extend(scaf_groups[gk])
            else:
                va_items.extend(scaf_groups[gk])
        if not va_items:
            va_items = tr_items[-max(10, N_actual // 10):]
            tr_items = tr_items[:-len(va_items)]

        banned_train_2d = {r["smiles_2d"] for r in ds_use}
        seed_pool_task = [r["smiles_iso"] for r in sorted(ds_use, key=lambda x: x["target_score"], reverse=True)[:64]]

        # Standardize 2D condition `[z_score, -z_SA]` strictly on `tr_items`
        y_tr = np.asarray([float(r["target_score"]) for r in tr_items], dtype=np.float32)
        sa_tr = np.asarray([float(r["sa"]) for r in tr_items], dtype=np.float32)
        y_mean, y_std = float(np.mean(y_tr)), max(1e-4, float(np.std(y_tr)))
        sa_mean, sa_std = float(np.mean(sa_tr)), max(1e-4, float(np.std(sa_tr)))

        def _make_cond(items_l: list[dict[str, Any]]) -> np.ndarray:
            ys = np.asarray([(float(r["target_score"]) - y_mean) / y_std for r in items_l], dtype=np.float32)
            ss = np.asarray([-(float(r["sa"]) - sa_mean) / sa_std for r in items_l], dtype=np.float32)
            return np.stack([np.clip(ys, -3.0, 4.0), np.clip(ss, -3.0, 3.0)], axis=1)

        tr_cond = _make_cond(tr_items)
        va_cond = _make_cond(va_items)
        # Target prompt: P99 high property score (`+2.4 sigma`, or max observed clipped to `2.8`) & favorable `SA = 2.6`
        z_tar_y = min(3.0, max(2.2, (float(np.percentile(y_tr, 99)) - y_mean) / y_std + 0.5))
        z_tar_sa = float(-(2.6 - sa_mean) / sa_std)
        target_cond = np.asarray([z_tar_y, z_tar_sa], dtype=np.float32)

        emp_lens_edge_task = [len(r["x"]) for r in tr_items if 2 <= len(r["x"]) <= 22] or [8]
        emp_lens_port_task = [len(r["port_tids"]) for r in tr_items if 2 <= len(r["port_tids"]) <= 24] or [10]

        task_out: dict[str, Any] = {
            "title": task_title,
            "matched_label_or_oracle_budget_N": N_actual,
            "target_condition_z": [round(float(z_tar_y), 3), round(float(z_tar_sa), 3)],
            "strategy1_standard_conditional_generation": {},
            "strategy2a_same_dataset_predictor_optimization": {},
            "strategy2b_matched_budget_direct_oracle_optimization": {},
        }

        # ======================================================================
        # STRATEGY 1: Standard Conditional Generation (0 oracle calls at test!)
        # ======================================================================
        print(f"  [Strategy 1 | {task_key}] Training conditional Graph DiT (Original NPE)...", flush=True)
        c_gdit_orig = train_conditional_graph_dit(
            m1_sd, False, diff_orig, tr_items, va_items, tr_cond, va_cond,
            cond_epochs, 128, 3e-4, device, amp_enabled, amp_dtype,
        )
        c_gdit_orig.set_inference_condition(target_cond, cfg_scale=2.0, device=device)
        s1_m1_seeds = []
        for sd in seeds:
            torch.manual_seed(sd)
            r_sd = random.Random(sd)
            ls = [r_sd.choice(emp_lens_edge_task) for _ in range(n_cond_gen)]
            _, vg = sample_chiral_graphdit_batch(
                diff_orig, ls, codec.node_atom_counts, free_val_table, device,
                sample_steps=(18 if smoke else 45), amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                single_stage_model=c_gdit_orig,
            )
            raw_s = graph_dit_orig_adapter._decode_chiral_graphs(vg)
            s1_m1_seeds.append(summarize_generated_batch(raw_s, banned_train_2d, true_fn))
        task_out["strategy1_standard_conditional_generation"]["Graph_DiT_Original_NPE_15M"] = average_seed_metrics(s1_m1_seeds)

        print(f"  [Strategy 1 | {task_key}] Training conditional Graph DiT + Chiral NPE (Edge-Tag)...", flush=True)
        c_gdit_chir = train_conditional_graph_dit(
            m2_sd, True, diff_chir, tr_items, va_items, tr_cond, va_cond,
            cond_epochs, 128, 3e-4, device, amp_enabled, amp_dtype,
        )
        c_gdit_chir.set_inference_condition(target_cond, cfg_scale=2.0, device=device)
        s1_m2_seeds = []
        for sd in seeds:
            torch.manual_seed(sd)
            r_sd = random.Random(sd)
            ls = [r_sd.choice(emp_lens_edge_task) for _ in range(n_cond_gen)]
            _, vg = sample_chiral_graphdit_batch(
                diff_chir, ls, codec.node_atom_counts, free_val_table, device,
                sample_steps=(18 if smoke else 45), amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                single_stage_model=c_gdit_chir,
            )
            raw_s = graph_dit_chiral_adapter._decode_chiral_graphs(vg)
            s1_m2_seeds.append(summarize_generated_batch(raw_s, banned_train_2d, true_fn))
        task_out["strategy1_standard_conditional_generation"]["Graph_DiT_Chiral_NPE_Edge_15M"] = average_seed_metrics(s1_m2_seeds)

        print(f"  [Strategy 1 | {task_key}] Training conditional SAFE Masked Diffusion (15.4M)...", flush=True)
        safe15_draws = finetune_and_sample_safe_mdlm_15m(
            safe_mdlm_15m, gm_bundle, tr_items, va_items, tr_cond, va_cond,
            target_cond, 2.0, cond_epochs, n_cond_gen, seeds, device, amp_enabled, amp_dtype,
        )
        task_out["strategy1_standard_conditional_generation"]["SAFE_Masked_Diffusion_15M"] = average_seed_metrics(
            [summarize_generated_batch(safe15_draws[sd], banned_train_2d, true_fn) for sd in seeds]
        )

        print(f"  [Strategy 1 | {task_key}] Training conditional GenMol (89M SAFE Masked Diffusion)...", flush=True)
        gm89_draws = finetune_and_sample_genmol_89m_cond(
            gm_bundle, tr_items, va_items, tr_cond, va_cond,
            target_cond, 1.8, min(cond_epochs, 15), n_cond_gen, seeds, device, amp_enabled, amp_dtype,
        )
        task_out["strategy1_standard_conditional_generation"]["GenMol_SAFE_Masked_Diffusion_89M"] = average_seed_metrics(
            [summarize_generated_batch(gm89_draws[sd], banned_train_2d, true_fn) for sd in seeds]
        )

        print(f"  [Strategy 1 | {task_key}] Training conditional Chiral DiT (Ours, 15.4M)...", flush=True)
        c_chiral_dit_s1 = train_conditional_chiral_dit_stage1(
            chiral_dit_s1_base, tr_items, va_items, tr_cond, va_cond,
            cond_epochs, 128, 3.5e-4, device, amp_enabled, amp_dtype,
        )
        s1_ours_seeds = []
        for sd in seeds:
            torch.manual_seed(sd)
            r_sd = random.Random(sd)
            specs = [(r_sd.choice(emp_lens_port_task), []) for _ in range(n_cond_gen)]
            bags = batched_sample_fragment_sets(
                c_chiral_dit_s1, specs, bk_counts, tot_ports, r_sd, device,
                temperature=0.82, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                cond_vec=target_cond, cfg_scale=2.2,
            )
            vi = [i for i, b in enumerate(bags) if b is not None]
            sfs = batched_plusplus_decode(
                chiral_dit_s2, [bags[i] for i in vi], ported_meta, r_sd, device,
                temperature=0.16, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
            )
            mp_s = dict(zip(vi, sfs))
            raw_s = []
            for i in range(n_cond_gen):
                sv = mp_s.get(i)
                mm = Chem.MolFromSmiles(sv) if sv else None
                if mm is not None:
                    siso = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=True)
                    raw_s.append(siso if "." not in siso else None)
                else:
                    raw_s.append(None)
            s1_ours_seeds.append(summarize_generated_batch(raw_s, banned_train_2d, true_fn))
        task_out["strategy1_standard_conditional_generation"]["Chiral_DiT_Ours_15M"] = average_seed_metrics(s1_ours_seeds)

        for mk, mv in task_out["strategy1_standard_conditional_generation"].items():
            print(f"    [S1-CondGen | {mk}] Valid={mv['strict_single_valid_pct']}% | Chiral={mv['chiral_mol_pct']}% | Top10={mv['true_score_top10']} | Mean={mv['true_score_mean']} | SA={mv['sa_mean']}", flush=True)

        # ======================================================================
        # STRATEGY 2A: Offline Predictor-Guided Optimization (Same N Labeled Data!)
        # ======================================================================
        print(f"  [Strategy 2A | {task_key}] Fitting Chiral RF Predictor on exact same N={N_actual} molecules...", flush=True)
        X_pred, y_pred = [], []
        for r in ds_use:
            fv = fast_chiral_surrogate_vec(r["smiles_iso"])
            if fv is not None:
                X_pred.append(fv)
                # Predict target score with gentle SA regularization matching target SA <= 3.5
                sa_pen = 0.05 * max(0.0, float(r["sa"]) - 3.5) * y_std
                y_pred.append(float(r["target_score"]) - sa_pen)
        rf_pred = RandomForestRegressor(n_estimators=(80 if smoke else 220), random_state=2026, n_jobs=min(workers, 12))
        rf_pred.fit(np.asarray(X_pred, dtype=np.float32), np.asarray(y_pred, dtype=np.float32))

        def _pred_oracle(smis: list[str | None]) -> list[float]:
            out_p = [0.0] * len(smis)
            v_idx, v_ft, v_sa = [], [], []
            for idx_s, sm in enumerate(smis):
                if not sm or "." in sm:
                    continue
                m = Chem.MolFromSmiles(sm)
                if m is None:
                    continue
                s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                if s2d in banned_train_2d:
                    continue
                fv = fast_chiral_surrogate_vec(sm)
                if fv is not None:
                    v_idx.append(idx_s)
                    v_ft.append(fv)
                    try:
                        v_sa.append(float(sascorer.calculateScore(m)))
                    except Exception:
                        v_sa.append(5.0)
            if v_idx:
                ps = rf_pred.predict(np.asarray(v_ft, dtype=np.float32))
                for ii, pv, sv in zip(v_idx, ps, v_sa):
                    out_p[ii] = float(pv) - 0.03 * max(0.0, sv - 3.8) * y_std
            return out_p

        init_elites = [(r["smiles_iso"], float(r["target_score"])) for r in sorted(ds_use, key=lambda x: x["target_score"], reverse=True)[:32]]

        def _run_genmol_opt_loop(ofn, bud, bs_o, sd_o):
            rng = random.Random(sd_o)
            parent = [(Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True, isomericSmiles=False), sc) for s, sc in init_elites if Chem.MolFromSmiles(s) is not None]
            ev = []
            seen = set()
            while len(ev) < bud:
                nb = min(bs_o, bud - len(ev))
                ranked = sorted([(sc, s) for s, sc in (parent + ev) if s], reverse=True)
                rows = sample_genmol_aligned_round(gm_bundle, ranked, int(nb * 1.5) + 10, rng, seed_val=sd_o + len(ev))
                cands: list[str | None] = []
                for r_item in rows:
                    s0 = r_item[0]
                    mm = Chem.MolFromSmiles(s0) if s0 else None
                    if mm is not None:
                        s2d = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=False)
                        if "." not in s2d and s2d not in banned_train_2d and s2d not in seen:
                            seen.add(s2d)
                            cands.append(s2d)
                            if len(cands) >= nb:
                                break
                while len(cands) < nb:
                    cands.append(None)
                for s_c, sc_c in zip(cands, ofn(cands)):
                    ev.append((s_c or "", float(sc_c)))
            return ev[:bud]

        opt_methods = [
            ("Graph_DiT_Original_NPE_15M", lambda ofn, bud, bs_o, sd_o: run_symmetric_hsf_optimization(graph_dit_orig_adapter, ofn, seed_pool_task, bud, bs_o, sample_steps=(16 if smoke else 36), seed=sd_o, init_seed_and_scores=init_elites, forbid_s2d_set=banned_train_2d)),
            ("Graph_DiT_Chiral_NPE_Edge_15M", lambda ofn, bud, bs_o, sd_o: run_symmetric_hsf_optimization(graph_dit_chiral_adapter, ofn, seed_pool_task, bud, bs_o, sample_steps=(16 if smoke else 36), seed=sd_o, init_seed_and_scores=init_elites, forbid_s2d_set=banned_train_2d)),
            ("GenMol_SAFE_Masked_Diffusion_89M", _run_genmol_opt_loop),
            ("REINVENT_Stereo", lambda ofn, bud, bs_o, sd_o: reinv_stereo.run_optimization(ofn, bud, bs_o, seed=sd_o, init_seed_and_scores=init_elites, forbid_s2d_set=banned_train_2d)),
            ("Chiral_DiT_Ours_15M", lambda ofn, bud, bs_o, sd_o: run_symmetric_hsf_optimization(chiral_dit_adapter, ofn, seed_pool_task, bud, bs_o, sample_steps=(16 if smoke else 36), seed=sd_o, init_seed_and_scores=init_elites, forbid_s2d_set=banned_train_2d)),
        ]

        n_eval_final = 20 if smoke else full_n_eval_final
        for m_name, opt_fn in opt_methods:
            s2a_seeds = []
            for sd in seeds:
                traj = opt_fn(_pred_oracle, pred_opt_budget, pred_opt_bs, sd)
                # Select top-K unique novel candidates ranked ONLY by the predictor (`0` true oracle leakage!)
                uniq_ranked = []
                seen_u = set()
                for s_cand, p_sc in sorted(traj, key=lambda x: x[1], reverse=True):
                    if not s_cand or "." in s_cand or s_cand in seen_u:
                        continue
                    mm = Chem.MolFromSmiles(s_cand)
                    if mm is None:
                        continue
                    s2d = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=False)
                    if s2d in banned_train_2d:
                        continue
                    seen_u.add(s_cand)
                    uniq_ranked.append(s_cand)
                    if len(uniq_ranked) >= n_eval_final:
                        break
                s2a_seeds.append(summarize_generated_batch(uniq_ranked, banned_train_2d, true_fn))
            task_out["strategy2a_same_dataset_predictor_optimization"][m_name] = average_seed_metrics(s2a_seeds)
            mv = task_out["strategy2a_same_dataset_predictor_optimization"][m_name]
            print(f"    [S2A-PredOpt | {m_name}] TrueTop1={mv['true_score_top1']} | TrueTop10={mv['true_score_top10']} | Mean={mv['true_score_mean']} | Chiral={mv['chiral_mol_pct']}%", flush=True)

        # ======================================================================
        # STRATEGY 2B: Online Direct-Oracle Structure Optimization (Exact N Calls!)
        # ======================================================================
        if run_direct_online:
            online_bud = (24 if smoke else N_actual)
            online_bs = (12 if smoke else (100 if online_bud >= 2000 else (25 if online_bud <= 150 else 40)))
            init_k = (8 if smoke else min(20 if online_bud <= 250 else 32, online_bs))
            # Notice: initial seed molecules are taken from `ds_use[:init_k]` and INCLUDED in the N-call budget (`rem_bud = online_bud - init_k`)!
            rem_bud = max(online_bs, online_bud - init_k)
            init_online = [(ds_use[i]["smiles_iso"], float(ds_use[i]["target_score"])) for i in range(init_k)]
            ban_init_2d = {ds_use[i]["smiles_2d"] for i in range(init_k)}

            print(f"  [Strategy 2B | {task_key}] Running Direct-Oracle Optimization with exact total budget N={init_k + rem_bud}...", flush=True)
            for m_name, _ in opt_methods:
                s2b_seeds = []
                for sd in seeds:
                    calls_used = [init_k]
                    eval_records: list[tuple[str, float]] = []

                    def _direct_capped_oracle(smis: list[str | None]) -> list[float]:
                        allow = max(0, online_bud - calls_used[0])
                        out_sc = [0.0] * len(smis)
                        if allow <= 0:
                            return out_sc
                        v_idx, v_smis = [], []
                        for ii, sm in enumerate(smis[:allow]):
                            calls_used[0] += 1
                            if not sm or "." in sm:
                                continue
                            mm = Chem.MolFromSmiles(sm)
                            if mm is None:
                                continue
                            s2d = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=False)
                            if s2d in ban_init_2d:
                                continue
                            siso = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=True)
                            v_idx.append(ii)
                            v_smis.append(siso)
                        if v_smis:
                            scs = true_fn(v_smis)
                            for ii, siso, sc_v in zip(v_idx, v_smis, scs):
                                out_sc[ii] = float(sc_v)
                                eval_records.append((siso, float(sc_v)))
                        return out_sc

                    if m_name == "Graph_DiT_Original_NPE_15M":
                        run_symmetric_hsf_optimization(graph_dit_orig_adapter, _direct_capped_oracle, seed_pool_task[:init_k], rem_bud, online_bs, sample_steps=(16 if smoke else 36), seed=sd, init_seed_and_scores=init_online, forbid_s2d_set=ban_init_2d)
                    elif m_name == "Graph_DiT_Chiral_NPE_Edge_15M":
                        run_symmetric_hsf_optimization(graph_dit_chiral_adapter, _direct_capped_oracle, seed_pool_task[:init_k], rem_bud, online_bs, sample_steps=(16 if smoke else 36), seed=sd, init_seed_and_scores=init_online, forbid_s2d_set=ban_init_2d)
                    elif m_name == "GenMol_SAFE_Masked_Diffusion_89M":
                        rng_g = random.Random(sd)
                        par_g = [(Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True, isomericSmiles=False), sc) for s, sc in init_online if Chem.MolFromSmiles(s) is not None]
                        ev_g: list[tuple[str, float]] = []
                        seen_g = set()
                        while len(ev_g) < rem_bud:
                            nb = min(online_bs, rem_bud - len(ev_g))
                            rk = sorted([(sc, s) for s, sc in (par_g + ev_g) if s], reverse=True)
                            rows = sample_genmol_aligned_round(gm_bundle, rk, int(nb * 1.5) + 10, rng_g, seed_val=sd + len(ev_g))
                            cands = []
                            for r_i in rows:
                                s0 = r_i[0]
                                mm = Chem.MolFromSmiles(s0) if s0 else None
                                if mm is not None:
                                    s2d = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=False)
                                    if "." not in s2d and s2d not in ban_init_2d and s2d not in seen_g:
                                        seen_g.add(s2d)
                                        cands.append(s2d)
                                        if len(cands) >= nb:
                                            break
                            while len(cands) < nb:
                                cands.append(None)
                            for s_c, sc_c in zip(cands, _direct_capped_oracle(cands)):
                                ev_g.append((s_c or "", float(sc_c)))
                    elif m_name == "REINVENT_Stereo":
                        reinv_stereo.run_optimization(_direct_capped_oracle, rem_bud, online_bs, seed=sd, init_seed_and_scores=init_online, forbid_s2d_set=ban_init_2d)
                    elif m_name == "Chiral_DiT_Ours_15M":
                        run_symmetric_hsf_optimization(chiral_dit_adapter, _direct_capped_oracle, seed_pool_task[:init_k], rem_bud, online_bs, sample_steps=(16 if smoke else 36), seed=sd, init_seed_and_scores=init_online, forbid_s2d_set=ban_init_2d)

                    assert calls_used[0] <= online_bud, f"Oracle budget exceeded: {calls_used[0]} > {online_bud}"
                    # Summarize unique generated hits strictly from `eval_records` (0% initial seed leakage!)
                    uniq_ev: dict[str, float] = {}
                    for s_e, sc_e in eval_records:
                        if s_e and (s_e not in uniq_ev or sc_e > uniq_ev[s_e]):
                            uniq_ev[s_e] = sc_e
                    top_smis = [s for s, _ in sorted(uniq_ev.items(), key=lambda x: x[1], reverse=True)[:32]]
                    top_scs = sorted(uniq_ev.values(), reverse=True)
                    sas_t = []
                    ch_c = 0
                    for s_t in top_smis[:10]:
                        mt = Chem.MolFromSmiles(s_t)
                        if mt is not None:
                            sas_t.append(float(sascorer.calculateScore(mt)))
                            if Chem.FindMolChiralCenters(mt, includeUnassigned=False, useLegacyImplementation=False):
                                ch_c += 1
                    s2b_seeds.append({
                        "oracle_calls_used": float(calls_used[0]),
                        "unique_valid_generated": float(len(uniq_ev)),
                        "true_score_top1": round(top_scs[0], 4) if top_scs else 0.0,
                        "true_score_top10": round(float(np.mean(top_scs[:10])), 4) if top_scs else 0.0,
                        "top10_chiral_pct": round(100.0 * ch_c / max(1, len(top_smis[:10])), 2) if top_smis else 0.0,
                        "top10_sa_mean": round(float(np.mean(sas_t)), 3) if sas_t else 5.0,
                        "top32_diversity": compute_intdiv1(top_smis),
                    })
                task_out["strategy2b_matched_budget_direct_oracle_optimization"][m_name] = average_seed_metrics(s2b_seeds)
                mv = task_out["strategy2b_matched_budget_direct_oracle_optimization"][m_name]
                print(f"    [S2B-DirectOpt | {m_name}] Calls={mv['oracle_calls_used']} | Top1={mv['true_score_top1']} | Top10={mv['true_score_top10']} | SA={mv['top10_sa_mean']}", flush=True)

        task_out["completed"] = True
        task_out["elapsed_seconds"] = round(time.time() - t_task, 2)
        report["tasks"][task_key] = task_out
        _save()

    report["total_elapsed_seconds"] = round(time.time() - t_all, 2)
    _save()
    if getattr(oracle_suite, "_pool", None) is not None:
        oracle_suite._pool.close()
        oracle_suite._pool.join()
    print(f"\n[FAIR_COMPARISON_ALL_DONE] Saved {rep_p} in {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
