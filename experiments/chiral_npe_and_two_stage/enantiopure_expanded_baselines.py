"""Expanded External Baseline Models Across Conditional Generation (Strategy 1) & Optimization (Strategies 2A & 2B).

Adds 7 paradigm-diverse 2023-2026 baselines under strict matched-budget fairness:

Strategy 1 — Standard Conditional Generation (`0` test-time scoring calls):
  1. `SAFE_GPT_87M`      : Official `datamol-io/safe-gpt` (87.3M) with learned continuous condition soft-prompts + CFG.
  2. `DeFoG_ICML25`      : `Qin et al., ICML 2025 Oral` 2D Atom-Bond Discrete Flow Matching with global FiLM conditioning + CFG.
  3. `ChiDFM_ChiralFlow` : Atom-level `(X, E, S_chiral in {None, R, S})` Chiral Discrete Flow Matching + CFG.
  4. `SE3_Chiral_MiDi`   : Reflection-asymmetric $SO(3)$ 2D+3D Coordinate-Graph Diffusion + CFG (`AssignStereochemistryFrom3D`).

Strategies 2A & 2B — Matched-Budget Structure Optimization (`0` online true calls in 2A; hard cap `<= N` calls in 2B):
  1. `SAFE_GPT_87M`      : Official `SAFE-GPT` elite prefix remodeling (`extended_3d_baselines.SafeGPT3DBundle`).
  2. `f_RAG_NeurIPS24`   : `Lee et al., NeurIPS 2024` Fragment Retrieval-Augmented Generation (`SAFE-GPT` + dynamic
                           Hard/Soft Fragment Vocabularies + genetic SAFE fragment injection/modification).
  3. `Saturn_Stereo`     : `Guo & Schwaller, 2024-2025` Augmented Memory ($K=4$ stereochemistry-preserving randomized-SMILES
                           replay updates per step) + Diverse Top-K Experience Replay on ChEMBL Stereo Prior.
  4. `JANUS_Stereo`      : Official `PNAS Nexus 2025` stereochemistry-aware two-population SELFIES evolutionary algorithm.
  5. `GraphGA_Stereo`    : PMO flagship Graph Genetic Algorithm (SMARTS ring/non-ring crossover + chiral epimerization/mutation).
  6. `GEAM_ICML24`       : `Lee et al., ICML 2024` Dynamic Goal-Aware BRICS Motif Queue + Pure-PyTorch GCN-SAC RL + GraphGA.
"""
from __future__ import annotations

import copy
import math
import multiprocessing as mp
import os
import pickle
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, QED
from rdkit.Chem.Scaffolds import MurckoScaffold

from ablation_models import fast_categorical_sample
from extended_3d_baselines import (
    PureTorchGeamActorCritic,
    SafeGPT3DBundle,
    _geam_attach_step,
    _geam_ecfp,
    _geam_extract_brics_frags,
    _geam_finalize_mol,
    _geam_get_att_points,
    _geam_mol_to_graph_obs,
    build_zero_leakage_geam_vocab,
    to_clean_iso,
)
from lit2026_external_models import (
    DE_BOND,
    DX_ATOM,
    AtomGraphTransformer,
    _fast_cat_sample,
    compute_graph_structural_features,
    decode_atom_graph_to_smiles,
    encode_smiles_to_atom_graph,
)
from models_3d_and_chidfm import (
    COORD_SCALE,
    ChiDFMAtomFlowModel,
    MiDi3DGraphDiffusion,
    decode_chidfm_to_smiles,
    decode_midi_2d3d_to_smiles,
    encode_molecule_3d_and_chiral_graph,
    remove_mean_with_mask,
)
from module3_baselines import OfficialPNASJanusAdapter, OfficialPNASReinventAdapter
from oracles_and_mining import sascorer

RDLogger.DisableLog("rdApp.*")


# ==============================================================================
# PART A — STRATEGY 1: CONDITIONAL GENERATION BASELINES (`0` TEST-TIME CALLS)
# ==============================================================================

# ------------------------------------------------------------------------------
# A1. Conditional `SAFE-GPT (87.3M)` via Soft-Prompt Prefix Conditioning + CFG
# ------------------------------------------------------------------------------

class CondSafeGPTSoftPrompt(nn.Module):
    """Prepends `K=4` learned continuous condition tokens `MLP([z_score, -z_SA])` to `SAFE-GPT`."""

    def __init__(self, base_gpt: nn.Module, d_emb: int, n_prompt: int = 4, cond_dim: int = 2):
        super().__init__()
        self.base_gpt = base_gpt
        self.n_prompt = n_prompt
        self.d_emb = d_emb
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, d_emb * 2),
            nn.SiLU(),
            nn.Linear(d_emb * 2, n_prompt * d_emb),
        )
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)
        self.null_prompt = nn.Parameter(torch.randn(1, n_prompt, d_emb) * 0.02)

    def _get_wte(self) -> nn.Embedding:
        if hasattr(self.base_gpt, "transformer") and hasattr(self.base_gpt.transformer, "wte"):
            return self.base_gpt.transformer.wte
        return self.base_gpt.get_input_embeddings()

    def _prompt_embeds(self, cond_vec: torch.Tensor | None, keep_mask: torch.Tensor | None, B: int, dtype: torch.dtype, dev: torch.device) -> torch.Tensor:
        if cond_vec is None:
            return self.null_prompt.expand(B, -1, -1).to(device=dev, dtype=dtype)
        p_c = self.cond_mlp(cond_vec.to(device=dev, dtype=torch.float32)).view(B, self.n_prompt, self.d_emb)
        p_0 = self.null_prompt.expand(B, -1, -1)
        if keep_mask is not None:
            kp = keep_mask.view(B, 1, 1).to(p_c.dtype)
            p_c = kp * p_c + (1.0 - kp) * p_0
        return p_c.to(dtype=dtype)

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        cond_vec: torch.Tensor | None,
        keep_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = input_ids.size(0)
        wte = self._get_wte()
        tok_e = wte(input_ids)
        pr_e = self._prompt_embeds(cond_vec, keep_mask, B, tok_e.dtype, tok_e.device)
        full_e = torch.cat([pr_e, tok_e], dim=1)
        pr_m = torch.ones((B, self.n_prompt), dtype=attn_mask.dtype, device=attn_mask.device)
        full_m = torch.cat([pr_m, attn_mask], dim=1)
        out = self.base_gpt(inputs_embeds=full_e, attention_mask=full_m, return_dict=True, use_cache=False)
        return out.logits[:, self.n_prompt :, :].float()


def finetune_and_sample_safegpt_87m_cond(
    sg_bundle: SafeGPT3DBundle,
    train_items: list[dict[str, Any]],
    train_cond: np.ndarray,
    target_cond: np.ndarray,
    cfg_scale: float,
    epochs: int,
    n_gen: int,
    seeds: list[int],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> dict[int, list[str | None]]:
    tk = sg_bundle.tk
    bos_id = tk.bos_token_id
    eos_id = tk.eos_token_id
    pad_id = tk.pad_token_id if tk.pad_token_id is not None else eos_id

    seqs, cs = [], []
    for r, c in zip(train_items, train_cond):
        smi_src = r.get("smiles_iso") or r.get("smiles_2d") or ""
        es = None
        try:
            es = sg_bundle.conv_full.encoder(smi_src, canonical=True, allow_empty=True)
        except Exception:
            es = None
        if not es:
            try:
                es = sg_bundle.conv_full.encoder(r["smiles_2d"], canonical=True, allow_empty=True)
            except Exception:
                es = None
        if es:
            ids = [bos_id] + tk.encode(es, add_special_tokens=False)[:104] + [eos_id]
            if 6 <= len(ids) <= 108:
                seqs.append(ids)
                cs.append(c)

    if len(seqs) < 8:
        return {sd: [None] * n_gen for sd in seeds}

    # Freeze 87M SAFE-GPT weights during soft-prompt training, restoring original flags afterwards
    torch.manual_seed(202661)
    np.random.seed(202661)
    orig_req_grad = [p.requires_grad for p in sg_bundle.gpt.parameters()]
    for p in sg_bundle.gpt.parameters():
        p.requires_grad_(False)
    try:
        wte = sg_bundle.gpt.transformer.wte if hasattr(sg_bundle.gpt, "transformer") else sg_bundle.gpt.get_input_embeddings()
        d_emb = int(wte.weight.size(1))
        wrapper = CondSafeGPTSoftPrompt(sg_bundle.gpt, d_emb=d_emb, n_prompt=4, cond_dim=2).to(device)
        opt = torch.optim.AdamW(
            [p for p in wrapper.parameters() if p.requires_grad],
            lr=2e-3,
            weight_decay=1e-2,
        )
        cs_arr = np.asarray(cs, dtype=np.float32)
        rng = random.Random(202661)
        bs = 64
        run_ep = min(epochs, 12)
        for _ep in range(run_ep):
            wrapper.train()
            sg_bundle.gpt.eval()
            order = list(range(len(seqs)))
            rng.shuffle(order)
            for st in range(0, len(order), bs):
                idxs = order[st : st + bs]
                B = len(idxs)
                ml = max(len(seqs[i]) for i in idxs)
                inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
                tgt = torch.full((B, ml), -100, dtype=torch.long, device=device)
                am = torch.zeros((B, ml), dtype=torch.long, device=device)
                kp = torch.ones((B,), dtype=torch.float32, device=device)
                for b, ii in enumerate(idxs):
                    s_ids = seqs[ii]
                    L = len(s_ids)
                    inp[b, :L] = torch.tensor(s_ids, dtype=torch.long, device=device)
                    am[b, :L] = 1
                    tgt[b, : L - 1] = inp[b, 1:L]
                    if rng.random() < 0.15:
                        kp[b] = 0.0
                ct = torch.from_numpy(cs_arr[idxs]).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    logits = wrapper.forward_logits(inp, am, cond_vec=ct, keep_mask=kp)
                    act = tgt >= 0
                    loss = F.cross_entropy(logits[act], tgt[act])
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in wrapper.parameters() if p.requires_grad], 1.0)
                opt.step()

        wrapper.eval()
        c_tar = torch.tensor(target_cond, dtype=torch.float32, device=device).view(1, -1)
        out_by_seed: dict[int, list[str | None]] = {}
        max_new = 92
        for sd in seeds:
            torch.manual_seed(sd)
            decs: list[str | None] = []
            for st in range(0, n_gen, 48):
                cur_b = min(48, n_gen - st)
                cur_ids = torch.full((cur_b, 1), bos_id, dtype=torch.long, device=device)
                finished = torch.zeros((cur_b,), dtype=torch.bool, device=device)
                with torch.no_grad():
                    for _t in range(max_new):
                        am = torch.ones_like(cur_ids)
                        with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                            lc = wrapper.forward_logits(cur_ids, am, cond_vec=c_tar.expand(cur_b, -1), keep_mask=None)[:, -1, :]
                            lu = wrapper.forward_logits(cur_ids, am, cond_vec=None)[:, -1, :]
                        guided = (lu + cfg_scale * (lc - lu)) / 0.92
                        probs = F.softmax(guided, dim=-1)
                        # Top-p 0.95 nucleus sampling (retaining threshold-crossing token)
                        sp, si = torch.sort(probs, descending=True, dim=-1)
                        cum = torch.cumsum(sp, dim=-1)
                        cut = (cum - sp) >= 0.95
                        cut[:, 0] = False
                        sp = sp.masked_fill(cut, 0.0)
                        sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                        pick = torch.multinomial(sp, 1)
                        nxt = si.gather(1, pick).squeeze(1)
                        nxt = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
                        cur_ids = torch.cat([cur_ids, nxt.unsqueeze(1)], dim=1)
                        finished = finished | (nxt == eos_id)
                        if bool(finished.all()):
                            break
                for rs in tk.batch_decode(cur_ids, skip_special_tokens=True):
                    siso, _m, is_strict = sg_bundle._decode_safe_str(rs)
                    decs.append(siso if is_strict else None)
            out_by_seed[sd] = decs[:n_gen]
        return out_by_seed
    finally:
        for p, flag in zip(sg_bundle.gpt.parameters(), orig_req_grad):
            p.requires_grad_(flag)


# ------------------------------------------------------------------------------
# A2. Conditional `DeFoG (ICML 2025)` Discrete Flow Matching on 2D Atom-Bond Graphs
# ------------------------------------------------------------------------------

class CondDeFoGWrapper(nn.Module):
    """Injects `[z_score, -z_SA]` into `AtomGraphTransformer` global FiLM stream `hy` (zero-init)."""

    def __init__(self, base: AtomGraphTransformer, cond_dim: int = 2, d_y: int = 128):
        super().__init__()
        self.base = base
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, d_y),
            nn.SiLU(),
            nn.Linear(d_y, d_y),
        )
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)
        self.null_cond = nn.Parameter(torch.zeros(1, d_y))

    def forward(
        self,
        Xt: torch.Tensor,
        Et: torch.Tensor,
        t_norm: torch.Tensor,
        node_mask: torch.Tensor,
        cond_vec: torch.Tensor | None = None,
        keep_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = self.base
        B, N, _ = Xt.shape
        nx_ext, gy_ext = compute_graph_structural_features(Xt, Et, node_mask)
        t_emb = b._embed_time(t_norm)
        hX = b.in_x(torch.cat([Xt, nx_ext], dim=-1))
        hE = b.in_e(Et)
        hy = b.in_y(torch.cat([gy_ext, t_emb], dim=-1))

        if cond_vec is None:
            c_y = self.null_cond.expand(B, -1)
        else:
            cr = self.cond_mlp(cond_vec.to(hy.dtype))
            if keep_mask is not None:
                kp = keep_mask.view(B, 1).to(hy.dtype)
                c_y = kp * cr + (1.0 - kp) * self.null_cond.to(hy.dtype)
            else:
                c_y = cr
        hy = hy + c_y.to(hy.dtype)

        xm = node_mask.unsqueeze(-1).to(hX.dtype)
        off = (~torch.eye(N, dtype=torch.bool, device=Xt.device)).unsqueeze(0)
        pm = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off).unsqueeze(-1).to(hE.dtype)
        hX = hX * xm
        hE = hE * pm
        for lyr in b.layers:
            hX, hE = lyr(hX, hE, hy, node_mask)
        lx = b.out_x(hX).float()
        re_ = b.out_e(hE).float()
        return lx, 0.5 * (re_ + re_.transpose(1, 2))


def finetune_and_sample_defog_cond(
    defog_state_dict: dict[str, Any],
    x_marg_np: np.ndarray,
    e_marg_np: np.ndarray,
    train_items: list[dict[str, Any]],
    train_cond: np.ndarray,
    target_cond: np.ndarray,
    cfg_scale: float,
    epochs: int,
    n_gen: int,
    seeds: list[int],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    sample_steps: int = 45,
) -> dict[int, list[str | None]]:
    graphs, cs, n_pool = [], [], []
    for r, c in zip(train_items, train_cond):
        enc = encode_smiles_to_atom_graph(r["smiles_2d"], max_atoms=42)
        if enc is not None:
            xa, ea = enc
            graphs.append((xa, ea))
            cs.append(c)
            n_pool.append(len(xa))
    if len(graphs) < 8:
        return {sd: [None] * n_gen for sd in seeds}

    torch.manual_seed(202672)
    np.random.seed(202672)
    base = AtomGraphTransformer().to(device)
    base.load_state_dict(defog_state_dict)
    model = CondDeFoGWrapper(base, cond_dim=2, d_y=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-4)
    xm = torch.from_numpy(x_marg_np.astype(np.float32)).to(device)
    em = torch.from_numpy(e_marg_np.astype(np.float32)).to(device)
    cs_arr = np.asarray(cs, dtype=np.float32)
    rng = random.Random(202672)
    bs = 96

    for _ep in range(min(epochs, 24)):
        model.train()
        order = list(range(len(graphs)))
        rng.shuffle(order)
        for st in range(0, len(order), bs):
            idxs = order[st : st + bs]
            B = len(idxs)
            N = max(len(graphs[i][0]) for i in idxs)
            X0 = torch.zeros((B, N), dtype=torch.long, device=device)
            E0 = torch.zeros((B, N, N), dtype=torch.long, device=device)
            mask = torch.zeros((B, N), dtype=torch.bool, device=device)
            kp = torch.ones((B,), dtype=torch.float32, device=device)
            for b, ii in enumerate(idxs):
                xa, ea = graphs[ii]
                nb = len(xa)
                X0[b, :nb] = torch.from_numpy(xa.astype(np.int64)).to(device)
                mask[b, :nb] = True
                if len(ea) > 0:
                    u = torch.from_numpy(ea[:, 0].astype(np.int64)).to(device)
                    v = torch.from_numpy(ea[:, 1].astype(np.int64)).to(device)
                    bt = torch.from_numpy(ea[:, 2].astype(np.int64)).to(device)
                    E0[b, u, v] = bt
                    E0[b, v, u] = bt
                if rng.random() < 0.15:
                    kp[b] = 0.0
            off = (~torch.eye(N, dtype=torch.bool, device=device)).unsqueeze(0)
            pm = mask.unsqueeze(2) & mask.unsqueeze(1) & off
            t_flow = torch.rand((B,), device=device).clamp(1e-3, 0.999)
            X0_oh = F.one_hot(X0, num_classes=DX_ATOM).float()
            E0_oh = F.one_hot(E0, num_classes=DE_BOND).float()
            pX = t_flow.view(B, 1, 1) * X0_oh + (1.0 - t_flow.view(B, 1, 1)) * xm.view(1, 1, DX_ATOM)
            pE = t_flow.view(B, 1, 1, 1) * E0_oh + (1.0 - t_flow.view(B, 1, 1, 1)) * em.view(1, 1, 1, DE_BOND)
            sX = _fast_cat_sample(pX.reshape(B * N, DX_ATOM)).reshape(B, N)
            sE = _fast_cat_sample(pE.reshape(B * N * N, DE_BOND)).reshape(B, N, N)
            sE = torch.triu(sE, diagonal=1)
            sE = sE + sE.transpose(1, 2)
            Xt = F.one_hot(sX, num_classes=DX_ATOM).float() * mask.unsqueeze(-1).float()
            Et = F.one_hot(sE, num_classes=DE_BOND).float() * pm.unsqueeze(-1).float()
            ct = torch.from_numpy(cs_arr[idxs]).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                lx, le = model(Xt, Et, t_flow, mask, cond_vec=ct, keep_mask=kp)
                loss = F.cross_entropy(lx[mask], X0[mask]) + 5.0 * F.cross_entropy(le[pm], E0[pm])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    c_tar = torch.tensor(target_cond, dtype=torch.float32, device=device).view(1, -1)
    u_grid = np.linspace(0.0, 1.0, sample_steps + 1, dtype=np.float64)
    t_grid = 1.0 - (1.0 - u_grid) ** 2.0
    out_by_seed: dict[int, list[str | None]] = {}

    for sd in seeds:
        torch.manual_seed(sd)
        r_sd = random.Random(sd)
        ns = [min(40, max(9, int(r_sd.choice(n_pool)))) for _ in range(n_gen)]
        N = max(ns)
        mask = torch.zeros((n_gen, N), dtype=torch.bool, device=device)
        for b, nb in enumerate(ns):
            mask[b, :nb] = True
        off = (~torch.eye(N, dtype=torch.bool, device=device)).unsqueeze(0)
        pm = mask.unsqueeze(2) & mask.unsqueeze(1) & off

        sX = _fast_cat_sample(xm.unsqueeze(0).expand(n_gen * N, -1)).reshape(n_gen, N)
        sE = _fast_cat_sample(em.unsqueeze(0).expand(n_gen * N * N, -1)).reshape(n_gen, N, N)
        sE = torch.triu(sE, diagonal=1)
        sE = sE + sE.transpose(1, 2)
        Xt = F.one_hot(sX, num_classes=DX_ATOM).float() * mask.unsqueeze(-1).float()
        Et = F.one_hot(sE, num_classes=DE_BOND).float() * pm.unsqueeze(-1).float()

        with torch.no_grad():
            for si in range(sample_steps):
                t_cur = float(t_grid[si])
                t_nxt = float(t_grid[si + 1])
                dt = max(1e-5, t_nxt - t_cur)
                t_vec = torch.full((n_gen,), t_cur, device=device, dtype=torch.float32)
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    lxc, lec = model(Xt, Et, t_vec, mask, cond_vec=c_tar.expand(n_gen, -1), keep_mask=None)
                    lxu, leu = model(Xt, Et, t_vec, mask, cond_vec=None)
                lx = lxu + cfg_scale * (lxc - lxu)
                le = leu + cfg_scale * (lec - leu)
                px1 = F.softmax(lx, dim=-1)
                pe1 = F.softmax(le, dim=-1)
                if si == sample_steps - 1:
                    sX = px1.argmax(dim=-1)
                    sE = torch.triu(pe1.argmax(dim=-1), diagonal=1)
                    sE = sE + sE.transpose(1, 2)
                else:
                    rate = min(1.0, dt / max(1e-4, 1.0 - t_cur))
                    qx = ((1.0 - rate) * Xt + rate * px1).clamp_min(1e-12)
                    qx = qx / qx.sum(dim=-1, keepdim=True)
                    sX = _fast_cat_sample(qx.reshape(n_gen * N, DX_ATOM)).reshape(n_gen, N)
                    qe = ((1.0 - rate) * Et + rate * pe1).clamp_min(1e-12)
                    qe = qe / qe.sum(dim=-1, keepdim=True)
                    sE = _fast_cat_sample(qe.reshape(n_gen * N * N, DE_BOND)).reshape(n_gen, N, N)
                    sE = torch.triu(sE, diagonal=1)
                    sE = sE + sE.transpose(1, 2)
                Xt = F.one_hot(sX, num_classes=DX_ATOM).float() * mask.unsqueeze(-1).float()
                Et = F.one_hot(sE, num_classes=DE_BOND).float() * pm.unsqueeze(-1).float()

        x_np = sX.cpu().numpy()
        e_np = sE.cpu().numpy()
        decs: list[str | None] = []
        for b, nb in enumerate(ns):
            smi_iso, _s2d, strict_single = decode_atom_graph_to_smiles(x_np[b, :nb], e_np[b, :nb, :nb])
            decs.append(smi_iso if (smi_iso and strict_single and "." not in smi_iso) else None)
        out_by_seed[sd] = decs
    return out_by_seed


# ------------------------------------------------------------------------------
# A3. Pretrained + Conditional `ChiDFM` & `SE(3)-Chiral-MiDi` (3D Coordinate+Graph)
# ------------------------------------------------------------------------------

def _enc_dict_to_3d_item(enc: dict[str, Any]) -> dict[str, Any]:
    x = enc["x_heavy"]
    n = len(x)
    e_mat = np.zeros((n, n), dtype=np.uint8)
    for u, v, bt in enc["edges"]:
        iu, iv, ib = int(u), int(v), int(bt)
        e_mat[iu, iv] = ib
        e_mat[iv, iu] = ib
    return {
        "x": x,
        "e": e_mat,
        "s": enc["cip_ids"],
        "r": enc["coords_heavy"],
    }


def _encode_3d_worker(smi: str) -> dict[str, Any] | None:
    enc = encode_molecule_3d_and_chiral_graph(smi, max_heavy=36, max_all_atoms=68, seed=101)
    if enc is None:
        return None
    return _enc_dict_to_3d_item(enc)


def build_or_load_3d_chiral_pretrain_cache(
    chembl_train_recs: list[dict[str, Any]],
    cache_path: Path,
    max_mols: int = 16000,
    workers: int = 1,
) -> dict[str, Any]:
    """Encode a stratified ChEMBL-35 subset into 3D conformers + `(X, E, S_chiral, R_3D)` tensors."""
    if cache_path.is_file():
        try:
            with open(cache_path, "rb") as f:
                d = pickle.load(f)
            if int(d.get("max_mols_target", 0)) >= max_mols and len(d.get("items", [])) >= min(400, int(max_mols * 0.7)):
                return d
        except Exception:
            pass

    t0 = time.time()
    rng = random.Random(202633)
    pool = [r["smiles_iso"] for r in chembl_train_recs if 10 <= len(r.get("smiles_iso", "")) <= 75]
    rng.shuffle(pool)
    cand_pool = pool[: min(len(pool), int(max_mols * 1.45) + 400)]

    items: list[dict[str, Any]] = []
    use_mp = (sys.platform != "win32") and (workers > 1) and (not torch.cuda.is_initialized())
    if use_mp:
        with mp.get_context("fork").Pool(processes=min(workers, 16)) as p_pool:
            for it in p_pool.imap(_encode_3d_worker, cand_pool, chunksize=64):
                if it is not None:
                    items.append(it)
                    if len(items) >= max_mols:
                        break
    else:
        for smi in cand_pool:
            it = _encode_3d_worker(smi)
            if it is not None:
                items.append(it)
                if len(items) >= max_mols:
                    break

    xc = np.ones((DX_ATOM,), dtype=np.float64)
    ec = np.ones((DE_BOND,), dtype=np.float64)
    sc = np.ones((3,), dtype=np.float64)
    for it in items:
        n = len(it["x"])
        for v in it["x"]:
            xc[int(v)] += 1.0
        for v in it["s"]:
            sc[int(v)] += 1.0
        e_m = it["e"]
        for i in range(n):
            for j in range(i + 1, n):
                ec[int(e_m[i, j])] += 1.0

    out = {
        "max_mols_target": int(max_mols),
        "items": items,
        "x_marg": (xc / xc.sum()).astype(np.float32),
        "e_marg": (ec / ec.sum()).astype(np.float32),
        "s_marg": (sc / sc.sum()).astype(np.float32),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = cache_path.parent / f"{cache_path.name}.tmp.{os.getpid()}"
    with open(tmp_p, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_p.replace(cache_path)
    print(f"[3DChiralCorpus] Encoded {len(items)} 3D conformers in {time.time()-t0:.1f}s", flush=True)
    return out


def _collate_3d_chiral_batch(recs: list[dict[str, Any]], device: torch.device):
    B = len(recs)
    N = max(len(r["x"]) for r in recs)
    X0 = torch.zeros((B, N), dtype=torch.long, device=device)
    E0 = torch.zeros((B, N, N), dtype=torch.long, device=device)
    S0 = torch.zeros((B, N), dtype=torch.long, device=device)
    R0 = torch.zeros((B, N, 3), dtype=torch.float32, device=device)
    mask = torch.zeros((B, N), dtype=torch.bool, device=device)
    for b, r in enumerate(recs):
        n = len(r["x"])
        X0[b, :n] = torch.from_numpy(r["x"].astype(np.int64)).to(device)
        E0[b, :n, :n] = torch.from_numpy(r["e"].astype(np.int64)).to(device)
        S0[b, :n] = torch.from_numpy(r["s"].astype(np.int64)).to(device)
        R0[b, :n] = torch.from_numpy((r["r"] / COORD_SCALE).astype(np.float32)).to(device)
        mask[b, :n] = True
    R0 = remove_mean_with_mask(R0, mask)
    return X0, E0, S0, R0, mask


def pretrain_or_load_chidfm_and_se3midi(
    pretrain_3d_data: dict[str, Any],
    chidfm_ckpt: Path,
    se3midi_ckpt: Path,
    device: torch.device,
    epochs: int = 14,
) -> tuple[dict[str, Any], dict[str, Any]]:
    xm = pretrain_3d_data["x_marg"]
    em = pretrain_3d_data["e_marg"]
    sm = pretrain_3d_data["s_marg"]
    items = pretrain_3d_data["items"]

    # 1. ChiDFM (independent deterministic pretraining RNG)
    torch.manual_seed(202644)
    np.random.seed(202644)
    rng_chi = random.Random(202644)
    chidfm = ChiDFMAtomFlowModel(xm, em, sm, d_h=192, d_e=48, n_layers=6).to(device)
    if chidfm_ckpt.is_file():
        chidfm_sd = torch.load(chidfm_ckpt, map_location=device, weights_only=False)["state_dict"]
    else:
        opt = torch.optim.AdamW(chidfm.parameters(), lr=3e-4, weight_decay=1e-4)
        bs = 128
        for _ep in range(epochs):
            chidfm.train()
            order = list(range(len(items)))
            rng_chi.shuffle(order)
            for st in range(0, len(order), bs):
                sub = [items[i] for i in order[st : st + bs]]
                X0, E0, S0, _R0, mask = _collate_3d_chiral_batch(sub, device)
                B, N = X0.shape
                off = (~torch.eye(N, dtype=torch.bool, device=device)).unsqueeze(0)
                pm = mask.unsqueeze(2) & mask.unsqueeze(1) & off
                t_c = torch.rand((B,), device=device).clamp(1e-3, 0.999)
                kap = (t_c ** 2).view(B, 1, 1)
                pX = kap * F.one_hot(X0, DX_ATOM).float() + (1.0 - kap) * chidfm.x_marg.view(1, 1, DX_ATOM)
                pS = kap * F.one_hot(S0, 3).float() + (1.0 - kap) * chidfm.s_marg.view(1, 1, 3)
                kap_e = (t_c ** 2).view(B, 1, 1, 1)
                pE = kap_e * F.one_hot(E0, DE_BOND).float() + (1.0 - kap_e) * chidfm.e_marg.view(1, 1, 1, DE_BOND)
                sX = fast_categorical_sample(pX.reshape(B * N, DX_ATOM)).reshape(B, N)
                sS = fast_categorical_sample(pS.reshape(B * N, 3)).reshape(B, N)
                sE = fast_categorical_sample(pE.reshape(B * N * N, DE_BOND)).reshape(B, N, N)
                sE = torch.triu(sE, diagonal=1)
                sE = sE + sE.transpose(1, 2)
                Xt = F.one_hot(sX, DX_ATOM).float() * mask.unsqueeze(-1).float()
                St = F.one_hot(sS, 3).float() * mask.unsqueeze(-1).float()
                Et = F.one_hot(sE, DE_BOND).float() * pm.unsqueeze(-1).float()
                opt.zero_grad(set_to_none=True)
                lx, le, ls = chidfm(Xt, Et, St, mask, t_c)
                loss = F.cross_entropy(lx[mask], X0[mask]) + 4.0 * F.cross_entropy(le[pm], E0[pm]) + 1.5 * F.cross_entropy(ls[mask], S0[mask])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(chidfm.parameters(), 2.0)
                opt.step()
        chidfm_sd = copy.deepcopy(chidfm.state_dict())
        chidfm_ckpt.parent.mkdir(parents=True, exist_ok=True)
        tmp_c = chidfm_ckpt.parent / f"{chidfm_ckpt.name}.tmp.{os.getpid()}"
        torch.save({"state_dict": chidfm_sd}, tmp_c)
        tmp_c.replace(chidfm_ckpt)

    # 2. SE(3)-Chiral-MiDi (`enable_se3_cross=True`, independent deterministic pretraining RNG)
    torch.manual_seed(202645)
    np.random.seed(202645)
    rng_midi = random.Random(202645)
    midi = MiDi3DGraphDiffusion(xm, em, d_h=192, d_e=48, n_layers=6, timesteps=250, enable_se3_cross=True).to(device)
    if se3midi_ckpt.is_file():
        midi_sd = torch.load(se3midi_ckpt, map_location=device, weights_only=False)["state_dict"]
    else:
        opt_m = torch.optim.AdamW(midi.parameters(), lr=3e-4, weight_decay=1e-4)
        bs = 128
        for _ep in range(epochs):
            midi.train()
            order = list(range(len(items)))
            rng_midi.shuffle(order)
            for st in range(0, len(order), bs):
                sub = [items[i] for i in order[st : st + bs]]
                X0, E0, _S0, R0, mask = _collate_3d_chiral_batch(sub, device)
                B, N = X0.shape
                off = (~torch.eye(N, dtype=torch.bool, device=device)).unsqueeze(0)
                pm = mask.unsqueeze(2) & mask.unsqueeze(1) & off
                t_i = torch.randint(1, midi.T + 1, (B,), device=device)
                ab = midi.alpha_bars[t_i]
                pX = ab.view(B, 1, 1) * F.one_hot(X0, DX_ATOM).float() + (1.0 - ab.view(B, 1, 1)) * midi.x_marg.view(1, 1, DX_ATOM)
                pE = ab.view(B, 1, 1, 1) * F.one_hot(E0, DE_BOND).float() + (1.0 - ab.view(B, 1, 1, 1)) * midi.e_marg.view(1, 1, 1, DE_BOND)
                sX = fast_categorical_sample(pX.reshape(B * N, DX_ATOM)).reshape(B, N)
                sE = fast_categorical_sample(pE.reshape(B * N * N, DE_BOND)).reshape(B, N, N)
                sE = torch.triu(sE, diagonal=1)
                sE = sE + sE.transpose(1, 2)
                Xt = F.one_hot(sX, DX_ATOM).float() * mask.unsqueeze(-1).float()
                Et = F.one_hot(sE, DE_BOND).float() * pm.unsqueeze(-1).float()
                eps_r = remove_mean_with_mask(torch.randn_like(R0), mask)
                Rt = remove_mean_with_mask(torch.sqrt(ab).view(B, 1, 1) * R0 + torch.sqrt(1.0 - ab).view(B, 1, 1) * eps_r, mask)
                opt_m.zero_grad(set_to_none=True)
                lX, lE, eps_hat = midi(Xt, Et, Rt, mask, t_i.float())
                loss_r = ((eps_hat - eps_r)[mask] ** 2).mean()
                loss = F.cross_entropy(lX[mask], X0[mask]) + 4.0 * F.cross_entropy(lE[pm], E0[pm]) + 1.5 * loss_r
                loss.backward()
                torch.nn.utils.clip_grad_norm_(midi.parameters(), 2.0)
                opt_m.step()
        midi_sd = copy.deepcopy(midi.state_dict())
        se3midi_ckpt.parent.mkdir(parents=True, exist_ok=True)
        tmp_m = se3midi_ckpt.parent / f"{se3midi_ckpt.name}.tmp.{os.getpid()}"
        torch.save({"state_dict": midi_sd}, tmp_m)
        tmp_m.replace(se3midi_ckpt)

    return chidfm_sd, midi_sd


class CondChiDFMWrapper(nn.Module):
    def __init__(self, base: ChiDFMAtomFlowModel, cond_dim: int = 2, d_h: int = 192):
        super().__init__()
        self.base = base
        self.cond_mlp = nn.Sequential(nn.Linear(cond_dim, d_h), nn.SiLU(), nn.Linear(d_h, d_h))
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)
        self.null_cond = nn.Parameter(torch.zeros(1, d_h))

    def forward(self, Xt, Et, St, node_mask, t_cont, cond_vec=None, keep_mask=None):
        b = self.base
        B, N, _ = Xt.shape
        off_diag = ~torch.eye(N, dtype=torch.bool, device=Xt.device).unsqueeze(0)
        pm = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off_diag).unsqueeze(-1).float()
        bo = (Et[..., 1] + 2.0 * Et[..., 2] + 3.0 * Et[..., 3]).sum(dim=-1, keepdim=True) / 4.0
        exp_max_v = torch.matmul(Xt, b.max_val).unsqueeze(-1) / 4.0
        x_feat = torch.cat([Xt, St, bo, bo - exp_max_v], dim=-1)
        lens = node_mask.sum(dim=-1).clamp(0, 63)
        if cond_vec is None:
            cp = self.null_cond.expand(B, -1)
        else:
            cr = self.cond_mlp(cond_vec)
            cp = (keep_mask.view(B, 1) * cr + (1.0 - keep_mask.view(B, 1)) * self.null_cond) if keep_mask is not None else cr
        cond = (b.t_emb(t_cont * 500.0) + b.len_emb(lens) + cp).unsqueeze(1)
        h = (b.x_in(x_feat) + cond) * node_mask.unsqueeze(-1).float()
        e = b.e_in(Et) * pm
        for blk in b.blocks:
            h, e = blk(h + 0.12 * cond * node_mask.unsqueeze(-1).float(), e, node_mask)
        return b.x_head(h).float(), b.e_head(0.5 * (e + e.transpose(1, 2))).float(), b.s_head(h).float()


class CondSE3MiDiWrapper(nn.Module):
    def __init__(self, base: MiDi3DGraphDiffusion, cond_dim: int = 2, d_h: int = 192):
        super().__init__()
        self.base = base
        self.cond_mlp = nn.Sequential(nn.Linear(cond_dim, d_h), nn.SiLU(), nn.Linear(d_h, d_h))
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)
        self.null_cond = nn.Parameter(torch.zeros(1, d_h))

    def forward(self, Xt, Et, Rt, node_mask, t_float, cond_vec=None, keep_mask=None):
        b = self.base
        B, N, _ = Xt.shape
        off_diag = ~torch.eye(N, dtype=torch.bool, device=Xt.device).unsqueeze(0)
        pm = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off_diag).unsqueeze(-1).float()
        lens = node_mask.sum(dim=-1).clamp(0, 63)
        if cond_vec is None:
            cp = self.null_cond.expand(B, -1)
        else:
            cr = self.cond_mlp(cond_vec)
            cp = (keep_mask.view(B, 1) * cr + (1.0 - keep_mask.view(B, 1)) * self.null_cond) if keep_mask is not None else cr
        cond = (b.t_emb(t_float) + b.len_emb(lens) + cp).unsqueeze(1)
        h = (b.x_in(Xt) + cond) * node_mask.unsqueeze(-1).float()
        e = b.e_in(Et) * pm
        r = remove_mean_with_mask(Rt, node_mask)
        r_init = r
        for blk in b.blocks:
            h, e, r = blk(h + 0.15 * cond * node_mask.unsqueeze(-1).float(), e, r, node_mask)
        eps_r_hat = remove_mean_with_mask(r - r_init, node_mask)
        return b.x_out(h).float(), b.e_out(0.5 * (e + e.transpose(1, 2))).float(), eps_r_hat.float()


def encode_task_3d_chiral_items(train_items: list[dict[str, Any]], train_cond: np.ndarray, max_encode: int = 1600):
    items_3d, cs_3d, n_pool = [], [], []
    step = max(1, len(train_items) // max_encode)
    for idx in range(0, len(train_items), step):
        r = train_items[idx]
        c = train_cond[idx]
        enc = encode_molecule_3d_and_chiral_graph(r["smiles_iso"], max_heavy=36, max_all_atoms=68, seed=101 + (idx % 17))
        if enc is not None:
            it = _enc_dict_to_3d_item(enc)
            items_3d.append(it)
            cs_3d.append(c)
            n_pool.append(len(it["x"]))
    return items_3d, np.asarray(cs_3d, dtype=np.float32), (n_pool or [18])


def finetune_and_sample_chidfm_cond(
    chidfm_sd: dict[str, Any],
    pretrain_3d_data: dict[str, Any],
    items_3d: list[dict[str, Any]],
    cs_3d: np.ndarray,
    n_pool: list[int],
    target_cond: np.ndarray,
    cfg_scale: float,
    epochs: int,
    n_gen: int,
    seeds: list[int],
    device: torch.device,
    sample_steps: int = 45,
) -> dict[int, list[str | None]]:
    if len(items_3d) < 6:
        return {sd: [None] * n_gen for sd in seeds}
    torch.manual_seed(202688)
    np.random.seed(202688)
    base = ChiDFMAtomFlowModel(
        pretrain_3d_data["x_marg"], pretrain_3d_data["e_marg"], pretrain_3d_data["s_marg"],
        d_h=192, d_e=48, n_layers=6,
    ).to(device)
    base.load_state_dict(chidfm_sd)
    model = CondChiDFMWrapper(base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = random.Random(202688)
    bs = 96

    for _ep in range(min(epochs, 22)):
        model.train()
        order = list(range(len(items_3d)))
        rng.shuffle(order)
        for st in range(0, len(order), bs):
            idxs = order[st : st + bs]
            X0, E0, S0, _R0, mask = _collate_3d_chiral_batch([items_3d[i] for i in idxs], device)
            B, N = X0.shape
            off = (~torch.eye(N, dtype=torch.bool, device=device)).unsqueeze(0)
            pm = mask.unsqueeze(2) & mask.unsqueeze(1) & off
            kp = torch.tensor([0.0 if rng.random() < 0.15 else 1.0 for _ in range(B)], dtype=torch.float32, device=device)
            ct = torch.from_numpy(cs_3d[idxs]).to(device)
            t_c = torch.rand((B,), device=device).clamp(1e-3, 0.999)
            kap = (t_c ** 2).view(B, 1, 1)
            pX = kap * F.one_hot(X0, DX_ATOM).float() + (1.0 - kap) * base.x_marg.view(1, 1, DX_ATOM)
            pS = kap * F.one_hot(S0, 3).float() + (1.0 - kap) * base.s_marg.view(1, 1, 3)
            kap_e = (t_c ** 2).view(B, 1, 1, 1)
            pE = kap_e * F.one_hot(E0, DE_BOND).float() + (1.0 - kap_e) * base.e_marg.view(1, 1, 1, DE_BOND)
            sX = fast_categorical_sample(pX.reshape(B * N, DX_ATOM)).reshape(B, N)
            sS = fast_categorical_sample(pS.reshape(B * N, 3)).reshape(B, N)
            sE = fast_categorical_sample(pE.reshape(B * N * N, DE_BOND)).reshape(B, N, N)
            sE = torch.triu(sE, diagonal=1)
            sE = sE + sE.transpose(1, 2)
            Xt = F.one_hot(sX, DX_ATOM).float() * mask.unsqueeze(-1).float()
            St = F.one_hot(sS, 3).float() * mask.unsqueeze(-1).float()
            Et = F.one_hot(sE, DE_BOND).float() * pm.unsqueeze(-1).float()
            opt.zero_grad(set_to_none=True)
            lx, le, ls = model(Xt, Et, St, mask, t_c, cond_vec=ct, keep_mask=kp)
            loss = F.cross_entropy(lx[mask], X0[mask]) + 4.0 * F.cross_entropy(le[pm], E0[pm]) + 1.5 * F.cross_entropy(ls[mask], S0[mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    c_tar = torch.tensor(target_cond, dtype=torch.float32, device=device).view(1, -1)
    out_by_seed: dict[int, list[str | None]] = {}
    dt = 1.0 / float(sample_steps)
    for sd in seeds:
        torch.manual_seed(sd)
        r_sd = random.Random(sd)
        ns = [min(34, max(9, int(r_sd.choice(n_pool)))) for _ in range(n_gen)]
        N = max(ns)
        mask = torch.zeros((n_gen, N), dtype=torch.bool, device=device)
        for b, nb in enumerate(ns):
            mask[b, :nb] = True
        off = (~torch.eye(N, dtype=torch.bool, device=device)).unsqueeze(0)
        pm = (mask.unsqueeze(2) & mask.unsqueeze(1) & off).unsqueeze(-1).float()

        x_idx = fast_categorical_sample(base.x_marg.unsqueeze(0).expand(n_gen * N, -1)).reshape(n_gen, N)
        e_idx = fast_categorical_sample(base.e_marg.unsqueeze(0).expand(n_gen * N * N, -1)).reshape(n_gen, N, N)
        e_idx = torch.triu(e_idx, diagonal=1)
        e_idx = e_idx + e_idx.transpose(1, 2)
        s_idx = fast_categorical_sample(base.s_marg.unsqueeze(0).expand(n_gen * N, -1)).reshape(n_gen, N)

        with torch.no_grad():
            for step_i in range(sample_steps):
                t_val = float(step_i) * dt
                t_vec = torch.full((n_gen,), t_val, device=device)
                Xt = F.one_hot(x_idx, DX_ATOM).float() * mask.unsqueeze(-1).float()
                Et = F.one_hot(e_idx, DE_BOND).float() * pm
                St = F.one_hot(s_idx, 3).float() * mask.unsqueeze(-1).float()
                lxc, lec, lsc = model(Xt, Et, St, mask, t_vec, cond_vec=c_tar.expand(n_gen, -1), keep_mask=None)
                lxu, leu, lsu = model(Xt, Et, St, mask, t_vec, cond_vec=None)
                lx = lxu + cfg_scale * (lxc - lxu)
                le = leu + cfg_scale * (lec - leu)
                ls = lsu + cfg_scale * (lsc - lsu)
                if step_i == sample_steps - 1:
                    x_idx = lx.argmax(dim=-1)
                    e_u = torch.triu(le.argmax(dim=-1), diagonal=1)
                    e_idx = e_u + e_u.transpose(1, 2)
                    s_idx = ls.argmax(dim=-1)
                else:
                    x_idx = base._ctmc_jump(x_idx, F.softmax(lx, dim=-1), t_val, dt)
                    e_jump = base._ctmc_jump(e_idx, F.softmax(le, dim=-1), t_val, dt)
                    e_u = torch.triu(e_jump, diagonal=1)
                    e_idx = e_u + e_u.transpose(1, 2)
                    s_idx = base._ctmc_jump(s_idx, F.softmax(ls, dim=-1), t_val, dt)

        x_np = x_idx.cpu().numpy()
        e_np = e_idx.cpu().numpy()
        s_np = s_idx.cpu().numpy()
        decs: list[str | None] = []
        for b, nb in enumerate(ns):
            smi_d, is_strict = decode_chidfm_to_smiles(x_np[b, :nb], e_np[b, :nb, :nb], s_np[b, :nb])
            decs.append(smi_d if (smi_d and is_strict and "." not in smi_d) else None)
        out_by_seed[sd] = decs
    return out_by_seed


def finetune_and_sample_se3midi_cond(
    midi_sd: dict[str, Any],
    pretrain_3d_data: dict[str, Any],
    items_3d: list[dict[str, Any]],
    cs_3d: np.ndarray,
    n_pool: list[int],
    target_cond: np.ndarray,
    cfg_scale: float,
    epochs: int,
    n_gen: int,
    seeds: list[int],
    device: torch.device,
    sample_steps: int = 55,
) -> dict[int, list[str | None]]:
    if len(items_3d) < 6:
        return {sd: [None] * n_gen for sd in seeds}
    torch.manual_seed(202699)
    np.random.seed(202699)
    base = MiDi3DGraphDiffusion(
        pretrain_3d_data["x_marg"], pretrain_3d_data["e_marg"],
        d_h=192, d_e=48, n_layers=6, timesteps=250, enable_se3_cross=True,
    ).to(device)
    base.load_state_dict(midi_sd)
    model = CondSE3MiDiWrapper(base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = random.Random(202699)
    bs = 96

    for _ep in range(min(epochs, 22)):
        model.train()
        order = list(range(len(items_3d)))
        rng.shuffle(order)
        for st in range(0, len(order), bs):
            idxs = order[st : st + bs]
            X0, E0, _S0, R0, mask = _collate_3d_chiral_batch([items_3d[i] for i in idxs], device)
            B, N = X0.shape
            off = (~torch.eye(N, dtype=torch.bool, device=device)).unsqueeze(0)
            pm = mask.unsqueeze(2) & mask.unsqueeze(1) & off
            kp = torch.tensor([0.0 if rng.random() < 0.15 else 1.0 for _ in range(B)], dtype=torch.float32, device=device)
            ct = torch.from_numpy(cs_3d[idxs]).to(device)
            t_i = torch.randint(1, base.T + 1, (B,), device=device)
            ab = base.alpha_bars[t_i]
            pX = ab.view(B, 1, 1) * F.one_hot(X0, DX_ATOM).float() + (1.0 - ab.view(B, 1, 1)) * base.x_marg.view(1, 1, DX_ATOM)
            pE = ab.view(B, 1, 1, 1) * F.one_hot(E0, DE_BOND).float() + (1.0 - ab.view(B, 1, 1, 1)) * base.e_marg.view(1, 1, 1, DE_BOND)
            sX = fast_categorical_sample(pX.reshape(B * N, DX_ATOM)).reshape(B, N)
            sE = fast_categorical_sample(pE.reshape(B * N * N, DE_BOND)).reshape(B, N, N)
            sE = torch.triu(sE, diagonal=1)
            sE = sE + sE.transpose(1, 2)
            Xt = F.one_hot(sX, DX_ATOM).float() * mask.unsqueeze(-1).float()
            Et = F.one_hot(sE, DE_BOND).float() * pm.unsqueeze(-1).float()
            eps_r = remove_mean_with_mask(torch.randn_like(R0), mask)
            Rt = remove_mean_with_mask(torch.sqrt(ab).view(B, 1, 1) * R0 + torch.sqrt(1.0 - ab).view(B, 1, 1) * eps_r, mask)

            opt.zero_grad(set_to_none=True)
            lX, lE, eps_hat = model(Xt, Et, Rt, mask, t_i.float(), cond_vec=ct, keep_mask=kp)
            loss_r = ((eps_hat - eps_r)[mask] ** 2).mean()
            loss = F.cross_entropy(lX[mask], X0[mask]) + 4.0 * F.cross_entropy(lE[pm], E0[pm]) + 1.5 * loss_r
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    c_tar = torch.tensor(target_cond, dtype=torch.float32, device=device).view(1, -1)
    grid = np.linspace(0, base.T, sample_steps + 1, dtype=np.int64)
    out_by_seed: dict[int, list[str | None]] = {}
    for sd in seeds:
        torch.manual_seed(sd)
        r_sd = random.Random(sd)
        ns = [min(34, max(9, int(r_sd.choice(n_pool)))) for _ in range(n_gen)]
        N = max(ns)
        mask = torch.zeros((n_gen, N), dtype=torch.bool, device=device)
        for b, nb in enumerate(ns):
            mask[b, :nb] = True
        off = (~torch.eye(N, dtype=torch.bool, device=device)).unsqueeze(0)
        pm = (mask.unsqueeze(2) & mask.unsqueeze(1) & off).unsqueeze(-1).float()

        sX = fast_categorical_sample(base.x_marg.unsqueeze(0).expand(n_gen * N, -1)).reshape(n_gen, N)
        X_cur = F.one_hot(sX, DX_ATOM).float() * mask.unsqueeze(-1).float()
        sE = fast_categorical_sample(base.e_marg.unsqueeze(0).expand(n_gen * N * N, -1)).reshape(n_gen, N, N)
        sE = torch.triu(sE, diagonal=1)
        sE = sE + sE.transpose(1, 2)
        E_cur = F.one_hot(sE, DE_BOND).float() * pm
        R_cur = remove_mean_with_mask(torch.randn((n_gen, N, 3), device=device), mask)

        decs: list[str | None] = []
        with torch.no_grad():
            for idx in reversed(range(sample_steps)):
                s_i = int(grid[idx])
                t_i = int(grid[idx + 1])
                ab_s = float(base.alpha_bars[s_i].item())
                ab_t = float(base.alpha_bars[t_i].item())
                t_vec = torch.full((n_gen,), float(t_i), device=device)

                lXc, lEc, eps_c = model(X_cur, E_cur, R_cur, mask, t_vec, cond_vec=c_tar.expand(n_gen, -1), keep_mask=None)
                lXu, lEu, eps_u = model(X_cur, E_cur, R_cur, mask, t_vec, cond_vec=None)
                lX = lXu + cfg_scale * (lXc - lXu)
                lE = lEu + cfg_scale * (lEc - lEu)
                eps_r = remove_mean_with_mask(eps_u + cfg_scale * (eps_c - eps_u), mask)

                r0_hat = (R_cur - math.sqrt(max(1e-6, 1.0 - ab_t)) * eps_r) / math.sqrt(max(1e-4, ab_t))
                r0_hat = remove_mean_with_mask(r0_hat.clamp(-4.5, 4.5), mask)

                if s_i == 0:
                    x_np = lX.argmax(dim=-1).cpu().numpy()
                    e_u = torch.triu(lE.argmax(dim=-1), diagonal=1)
                    e_np = (e_u + e_u.transpose(1, 2)).cpu().numpy()
                    r_np = (r0_hat * COORD_SCALE).cpu().numpy()
                    for b, nb in enumerate(ns):
                        smi_d, is_strict = decode_midi_2d3d_to_smiles(x_np[b, :nb], e_np[b, :nb, :nb], r_np[b, :nb])
                        decs.append(smi_d if (smi_d and is_strict and "." not in smi_d) else None)
                    break

                post_X = base._disc_posterior(X_cur, F.softmax(lX, dim=-1), base.x_marg, ab_s, ab_t)
                nX = fast_categorical_sample(post_X.reshape(n_gen * N, DX_ATOM)).reshape(n_gen, N)
                X_cur = F.one_hot(nX, DX_ATOM).float() * mask.unsqueeze(-1).float()

                post_E = base._disc_posterior(E_cur, F.softmax(lE, dim=-1), base.e_marg, ab_s, ab_t)
                nE = fast_categorical_sample(post_E.reshape(n_gen * N * N, DE_BOND)).reshape(n_gen, N, N)
                nE = torch.triu(nE, diagonal=1)
                nE = nE + nE.transpose(1, 2)
                E_cur = F.one_hot(nE, DE_BOND).float() * pm

                a_ts = min(1.0, max(1e-5, ab_t / max(ab_s, 1e-6)))
                b_ts = 1.0 - a_ts
                c_r0 = math.sqrt(ab_s) * b_ts / max(1e-5, 1.0 - ab_t)
                c_rt = math.sqrt(a_ts) * (1.0 - ab_s) / max(1e-5, 1.0 - ab_t)
                sig = math.sqrt(max(1e-7, b_ts * (1.0 - ab_s) / max(1e-5, 1.0 - ab_t)))
                nz_r = remove_mean_with_mask(torch.randn_like(R_cur), mask)
                R_cur = remove_mean_with_mask(c_r0 * r0_hat + c_rt * R_cur + sig * nz_r, mask)

        out_by_seed[sd] = decs[:n_gen]
    return out_by_seed


# ==============================================================================
# PART B — STRATEGIES 2A & 2B: MATCHED-BUDGET STRUCTURE OPTIMIZATION BASELINES
# ==============================================================================

# ------------------------------------------------------------------------------
# B1. `SAFE-GPT (87.3M)` & `f-RAG (NeurIPS 2024)` Fragment Retrieval-Augmented Opt
# ------------------------------------------------------------------------------

def run_safegpt_87m_optimization(
    sg_bundle: SafeGPT3DBundle,
    batch_oracle_fn: Callable[[list[str | None]], list[float]],
    total_budget: int,
    batch_size: int,
    seed: int,
    init_elites: list[tuple[str, float]],
    forbid_s2d_set: set[str],
) -> list[tuple[str, float]]:
    rng = random.Random(seed)
    parents = [(sc, s) for s, sc in init_elites if s]
    evaluated: list[tuple[str, float]] = []
    seen_iso: set[str] = {s for _, s in parents}

    while len(evaluated) < total_budget:
        nb = min(batch_size, total_budget - len(evaluated))
        ranked = sorted(parents + [(sc, s) for s, sc in evaluated if s], key=lambda x: x[0], reverse=True)
        rows = sg_bundle.sample_round(ranked, int(nb * 1.4) + 12, rng, seed_val=seed + len(evaluated), heavy_range=(10, 38))
        cands: list[str | None] = []
        for siso, m, _strict in rows:
            if siso and m is not None and "." not in siso and siso not in seen_iso:
                s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                if s2d not in forbid_s2d_set:
                    seen_iso.add(siso)
                    cands.append(siso)
                    if len(cands) >= nb:
                        break
        while len(cands) < nb:
            cands.append(None)
        for s_c, sc_c in zip(cands, batch_oracle_fn(cands)):
            evaluated.append((s_c or "", float(sc_c)))
    return evaluated[:total_budget]


def run_frag_neurips24_optimization(
    sg_bundle: SafeGPT3DBundle,
    batch_oracle_fn: Callable[[list[str | None]], list[float]],
    total_budget: int,
    batch_size: int,
    seed: int,
    init_elites: list[tuple[str, float]],
    forbid_s2d_set: set[str],
) -> list[tuple[str, float]]:
    """`f-RAG (Lee et al., NeurIPS 2024)` on `SAFE-GPT`:
    Maintains dynamic Hard-Fragment (`V_hard`) & Soft-Fragment (`V_soft`) retrieval banks
    scored by fragment-level property enrichment `(sum_score / count) * (count / (count + 2))`,
    generating candidates via two-arm SAFE hard-fragment injection (`f_hard_1 . f_soft_2 .`),
    genetic SAFE block crossover/substitution, and `SAFE-GPT` completion (`0` extra oracle calls).
    """
    rng = random.Random(seed)
    parents = [(sc, s) for s, sc in init_elites if s]
    evaluated: list[tuple[str, float]] = []
    seen_iso: set[str] = {s for _, s in parents}

    def _update_frag_banks(ranked_all: list[tuple[float, str]]) -> tuple[list[str], list[str]]:
        frag_vals: dict[str, list[float]] = defaultdict(list)
        safe_blocks_by_mol: list[list[str]] = []
        for sc, sm in ranked_all[:48]:
            if sc <= 0.0 or not sm:
                continue
            try:
                for fg in sg_bundle.genmol_cut(sm):
                    fm = Chem.MolFromSmiles(fg) if fg else None
                    if fm is not None and 3 <= fm.GetNumHeavyAtoms() <= 20:
                        frag_vals[fg].append(sc)
            except Exception:
                pass
            try:
                enc_seed = rng.randrange(2**31)
                try:
                    enc = sg_bundle.conv_full.encoder(sm, canonical=False, randomize=True, allow_empty=True, seed=enc_seed)
                except TypeError:
                    np.random.seed(enc_seed)
                    enc = sg_bundle.conv_full.encoder(sm, canonical=False, randomize=True, allow_empty=True)
                blks = [b for b in enc.split(".") if b]
                if len(blks) >= 2:
                    safe_blocks_by_mol.append(blks)
            except Exception:
                pass
        scored_f = [
            (float(np.mean(vs)) * (len(vs) / (len(vs) + 1.5)), fg)
            for fg, vs in frag_vals.items()
        ]
        scored_f.sort(reverse=True)
        v_hard = [fg for _, fg in scored_f[:16]]
        v_soft = [fg for _, fg in scored_f[16:48]] or v_hard
        return v_hard, v_soft, safe_blocks_by_mol

    while len(evaluated) < total_budget:
        nb = min(batch_size, total_budget - len(evaluated))
        ranked = sorted(parents + [(sc, s) for s, sc in evaluated if s], key=lambda x: x[0], reverse=True)
        v_hard, v_soft, safe_blks = _update_frag_banks(ranked)
        elites = [sm for sc, sm in ranked[:24] if sc > 0.0 and sm]

        oversample = min(max(nb + 20, int(nb * 1.55)), 220)
        prefixes: list[str] = []
        genetic_direct: list[str] = []

        for _ in range(oversample):
            u = rng.random()
            if v_hard and v_soft and u < 0.45:
                # Hard + Soft fragment retrieval injection (`f-RAG` dual-fragment prompt)
                fh = rng.choice(v_hard)
                fs = rng.choice(v_soft)
                att_s = None
                if fh != fs:
                    try:
                        f1c = Chem.MolFromSmiles(re.sub(r"\[\d+\*\]", "[1*]", fh))
                        f2c = Chem.MolFromSmiles(re.sub(r"\[\d+\*\]", "[1*]", fs))
                        if f1c is not None and f2c is not None:
                            prods = sg_bundle.rxn_attach.RunReactants((f1c, f2c))
                            if prods:
                                pm = prods[rng.randrange(len(prods))][0]
                                Chem.SanitizeMol(pm)
                                att_s = Chem.MolToSmiles(pm, isomericSmiles=True)
                    except Exception:
                        att_s = None
                if att_s:
                    prefixes.append(sg_bundle._build_prefix_from_mol(att_s, rng, 0.50, 0.85))
                else:
                    prefixes.append(sg_bundle._build_prefix_from_frag(fh))
            elif len(safe_blks) >= 2 and u < 0.72:
                # Genetic SAFE fragment modification (block splice + autoregressive completion)
                b1, b2 = rng.sample(safe_blks[:16], 2)
                k1 = max(1, rng.randint(1, max(1, len(b1) - 1)))
                splice_pref = ".".join(b1[:k1]) + "."
                prefixes.append(splice_pref)
                if len(b2) >= 2:
                    cand_join = ".".join(b1[:k1] + b2[-1:])
                    siso_j, mj, _ = sg_bundle._decode_safe_str(cand_join)
                    if siso_j and mj is not None:
                        genetic_direct.append(siso_j)
            elif elites:
                prefixes.append(sg_bundle._build_prefix_from_mol(rng.choice(elites), rng, 0.45, 0.80))
            else:
                prefixes.append("")

        raw_cands = sg_bundle.generate_from_prefixes(prefixes, seed_val=seed * 31 + len(evaluated), temperature=0.95)
        pool_iso = genetic_direct + [siso for siso, _m, _st in raw_cands if siso]

        cands: list[str | None] = []
        for siso in pool_iso:
            if not siso or "." in siso or siso in seen_iso:
                continue
            m = Chem.MolFromSmiles(siso)
            if m is None or not (10 <= m.GetNumHeavyAtoms() <= 38):
                continue
            s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            if s2d not in forbid_s2d_set:
                seen_iso.add(siso)
                cands.append(siso)
                if len(cands) >= nb:
                    break
        while len(cands) < nb:
            cands.append(None)
        for s_c, sc_c in zip(cands, batch_oracle_fn(cands)):
            evaluated.append((s_c or "", float(sc_c)))
    return evaluated[:total_budget]


# ------------------------------------------------------------------------------
# B2. `Saturn-Stereo (2024-2025)` — Augmented Memory + Diverse Experience Replay
# ------------------------------------------------------------------------------

def _randomize_stereo_smiles_in_vocab(mol: Chem.Mol, voc: Any, rng: random.Random) -> list[str] | None:
    """Stereochemistry-preserving randomized-root SMILES (`Augmented Memory`), falling back to canonical stereo."""
    n_at = mol.GetNumAtoms()
    if n_at > 1:
        for _ in range(3):
            root = rng.randrange(n_at)
            s_rand = Chem.MolToSmiles(mol, rootedAtAtom=root, canonical=False, isomericSmiles=True)
            tk = voc.tokenize(s_rand, include_eos=True)
            if tk is not None:
                return tk
    s_can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    return voc.tokenize(s_can, include_eos=True)


def run_saturn_stereo_optimization(
    reinv_stereo: OfficialPNASReinventAdapter,
    batch_oracle_fn: Callable[[list[str | None]], list[float]],
    total_budget: int,
    batch_size: int,
    seed: int,
    init_elites: list[tuple[str, float]],
    forbid_s2d_set: set[str],
    aug_rounds: int = 4,
    sigma: float = 60.0,
) -> list[tuple[str, float]]:
    """`Saturn (Guo & Schwaller, 2024-2025)` core algorithm on stereochemistry-aware language prior:
    1) Compact batch size (`<= 32`) maximizing RL updates per oracle query,
    2) Scaffold-filtered Top-64 Experience Replay buffer preventing mode collapse,
    3) `K = aug_rounds` Augmented Memory passes per step using stereochemistry-preserving
       randomized SMILES views of both the current batch and top replay elites.
    """
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = reinv_stereo.device
    voc = reinv_stereo.voc
    eos_id = voc.vocab["EOS"]

    agent = copy.deepcopy(reinv_stereo.prior).to(dev)
    agent.train()
    for p in agent.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(agent.parameters(), lr=5e-4)

    # Scaffold-diverse Replay Buffer: `siso -> (score, mol, murcko_2d)`
    replay: dict[str, tuple[float, Chem.Mol, str]] = {}
    for s_raw, sc_v in init_elites:
        m0 = Chem.MolFromSmiles(s_raw) if s_raw else None
        if m0 is not None and sc_v > 0.0:
            siso0 = Chem.MolToSmiles(m0, canonical=True, isomericSmiles=True)
            if voc.tokenize(siso0, include_eos=True) is not None:
                try:
                    mk0 = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m0), canonical=True, isomericSmiles=False)
                except Exception:
                    mk0 = siso0
                replay[siso0] = (float(sc_v), m0, mk0)

    saturn_bs = min(32, max(12, batch_size // 2))
    evaluated: list[tuple[str, float]] = []
    seen_iso: set[str] = set()

    while len(evaluated) < total_budget:
        cur_b = min(saturn_bs, total_budget - len(evaluated))
        with torch.no_grad():
            seqs, _ = agent.sample(voc, cur_b, dev, temp=1.0)
        seqs_np = seqs.detach().cpu().numpy()

        raw_smis: list[str | None] = []
        valid_mols: list[Chem.Mol | None] = []
        for i in range(cur_b):
            s_dec = voc.decode(seqs_np[i])
            m = Chem.MolFromSmiles(s_dec) if s_dec else None
            if m is None:
                raw_smis.append(None)
                valid_mols.append(None)
            else:
                s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                if "." not in siso and s2d not in forbid_s2d_set and siso not in seen_iso:
                    seen_iso.add(siso)
                    raw_smis.append(siso)
                    valid_mols.append(m)
                else:
                    raw_smis.append(None)
                    valid_mols.append(None)

        scores = batch_oracle_fn(raw_smis)
        batch_pairs: list[tuple[Chem.Mol, float]] = []
        for siso, m, sc in zip(raw_smis, valid_mols, scores):
            evaluated.append((siso or "", float(sc)))
            if siso and m is not None:
                batch_pairs.append((m, float(sc)))
                if sc > 0.0 and (siso not in replay or sc > replay[siso][0]):
                    try:
                        mk = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m), canonical=True, isomericSmiles=False)
                    except Exception:
                        mk = siso
                    replay[siso] = (float(sc), m, mk)

        # Prune replay buffer with Murcko-scaffold cap (<= 4 per 2D Murcko scaffold, top 64 total)
        if len(replay) > 64:
            scaf_cnt: Counter[str] = Counter()
            kept_rep: dict[str, tuple[float, Chem.Mol, str]] = {}
            for s_k, val_t in sorted(replay.items(), key=lambda kv: kv[1][0], reverse=True):
                if scaf_cnt[val_t[2]] < 4:
                    scaf_cnt[val_t[2]] += 1
                    kept_rep[s_k] = val_t
                if len(kept_rep) >= 64:
                    break
            replay = kept_rep

        if len(evaluated) >= total_budget:
            break

        top_replay = sorted(replay.values(), key=lambda x: x[0], reverse=True)[:20]
        train_pool = batch_pairs + [(m_r, sc_r) for sc_r, m_r, _ in top_replay]
        if len(train_pool) < 4:
            continue

        all_ys = np.asarray([sc for _, sc in train_pool], dtype=np.float32)
        y_lo, y_hi = float(np.min(all_ys)), float(np.max(all_ys))

        # Augmented Memory: `aug_rounds` gradient steps on randomized stereoisomeric SMILES
        for _ar in range(aug_rounds):
            enc_rows: list[np.ndarray] = []
            row_ys: list[float] = []
            for m_p, sc_p in train_pool:
                tk = _randomize_stereo_smiles_in_vocab(m_p, voc, rng)
                if tk is not None:
                    enc_rows.append(voc.encode(tk))
                    row_ys.append(sc_p)
            if len(enc_rows) < 4:
                break
            ml = max(len(a) for a in enc_rows)
            pad_mat = np.full((len(enc_rows), ml), eos_id, dtype=np.int64)
            for ri, arr in enumerate(enc_rows):
                pad_mat[ri, : len(arr)] = arr
            seq_t = torch.from_numpy(pad_mat).to(dev)
            agent_lp = agent.log_likelihood(voc, seq_t)
            with torch.no_grad():
                prior_lp = reinv_stereo.prior.log_likelihood(voc, seq_t)
            yt = torch.tensor(row_ys, dtype=torch.float32, device=dev)
            norm_y = (yt - y_lo) / (y_hi - y_lo + 1e-6) if y_hi > y_lo else torch.zeros_like(yt)
            aug_lp = prior_lp + sigma * norm_y
            loss = torch.pow(aug_lp - agent_lp, 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.5)
            opt.step()

    return evaluated[:total_budget]


# ------------------------------------------------------------------------------
# B3. Stereochemistry-Aware `GraphGA-Stereo` (PMO Standard Graph Genetic Baseline)
# ------------------------------------------------------------------------------

_NONRING_CUT_SMARTS = Chem.MolFromSmarts("[*]-;!@[*]")
_ATTACH_RXN = AllChem.ReactionFromSmarts("[*:1]-[1*].[1*]-[*:2]>>[*:1]-[*:2]")
_HALO_REP_ATOMS = ("F", "Cl", "C", "N", "O")


def _graphga_stereo_crossover(m1: Chem.Mol, m2: Chem.Mol, rng: random.Random) -> Chem.Mol | None:
    """Cut one non-ring single bond on `m1` and `m2` and recombine while preserving `@/@@` tags on fragments."""
    b1 = list(m1.GetSubstructMatches(_NONRING_CUT_SMARTS))
    b2 = list(m2.GetSubstructMatches(_NONRING_CUT_SMARTS))
    if not b1 or not b2:
        return None
    for _ in range(6):
        u1, v1 = rng.choice(b1)
        u2, v2 = rng.choice(b2)
        bi1 = m1.GetBondBetweenAtoms(u1, v1).GetIdx()
        bi2 = m2.GetBondBetweenAtoms(u2, v2).GetIdx()
        try:
            f1 = Chem.GetMolFrags(Chem.FragmentOnBonds(m1, [bi1], dummyLabels=[(1, 1)]), asMols=True, sanitizeFrags=True)
            f2 = Chem.GetMolFrags(Chem.FragmentOnBonds(m2, [bi2], dummyLabels=[(1, 1)]), asMols=True, sanitizeFrags=True)
            p1 = rng.choice(f1)
            p2 = rng.choice(f2)
            prods = _ATTACH_RXN.RunReactants((p1, p2))
            if not prods:
                continue
            ch = Chem.Mol(prods[rng.randrange(len(prods))][0])
            Chem.SanitizeMol(ch)
            if 10 <= ch.GetNumHeavyAtoms() <= 38:
                Chem.AssignStereochemistry(ch, cleanIt=True, force=True)
                return ch
        except Exception:
            continue
    return None


def _graphga_stereo_mutate(mol: Chem.Mol, rng: random.Random) -> Chem.Mol | None:
    """Stereochemistry-aware graph mutation: substituent append, atom swap, or stereocenter epimerization/assignment."""
    rw = Chem.RWMol(Chem.Mol(mol))
    op = rng.choice(["epimerize_or_assign", "append_group", "swap_terminal"])
    try:
        if op == "epimerize_or_assign":
            Chem.AssignStereochemistry(rw, cleanIt=True, force=True, flagPossibleStereoCenters=True)
            chiral_cands = [
                a.GetIdx()
                for a in rw.GetAtoms()
                if a.GetChiralTag() in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
                or a.HasProp("_ChiralityPossible")
            ]
            if chiral_cands:
                ai = rw.GetAtomWithIdx(rng.choice(chiral_cands))
                ct = ai.GetChiralTag()
                if ct == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
                    ai.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
                elif ct == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
                    ai.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
                else:
                    ai.SetChiralTag(
                        Chem.ChiralType.CHI_TETRAHEDRAL_CW if rng.random() < 0.5 else Chem.ChiralType.CHI_TETRAHEDRAL_CCW
                    )
            else:
                op = "append_group"

        if op == "append_group":
            cands = [a.GetIdx() for a in rw.GetAtoms() if a.GetTotalNumHs() > 0 and a.GetSymbol() in ("C", "N", "O")]
            if not cands:
                return None
            u = rng.choice(cands)
            sym = rng.choice(["C", "O", "N", "F", "Cl"])
            v = rw.AddAtom(Chem.Atom(sym))
            rw.AddBond(u, v, Chem.BondType.SINGLE)
        elif op == "swap_terminal":
            terms = [a.GetIdx() for a in rw.GetAtoms() if a.GetDegree() == 1]
            if not terms:
                return None
            u = rng.choice(terms)
            rw.GetAtomWithIdx(u).SetAtomicNum(Chem.Atom(rng.choice(_HALO_REP_ATOMS)).GetAtomicNum())

        out = rw.GetMol()
        Chem.SanitizeMol(out)
        if 10 <= out.GetNumHeavyAtoms() <= 38:
            Chem.AssignStereochemistry(out, cleanIt=True, force=True)
            return out
    except Exception:
        return None
    return None


def run_graphga_stereo_optimization(
    batch_oracle_fn: Callable[[list[str | None]], list[float]],
    seed_pool: list[str],
    total_budget: int,
    batch_size: int,
    seed: int,
    init_elites: list[tuple[str, float]],
    forbid_s2d_set: set[str],
) -> list[tuple[str, float]]:
    rng = random.Random(seed)
    pop: list[tuple[float, str, Chem.Mol]] = []
    seen_iso: set[str] = set()
    for s, sc in init_elites:
        m = Chem.MolFromSmiles(s) if s else None
        if m is not None:
            siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
            if siso not in seen_iso:
                seen_iso.add(siso)
                pop.append((float(sc), siso, m))
    for s in seed_pool:
        if len(pop) >= 48:
            break
        m = Chem.MolFromSmiles(s) if s else None
        if m is not None:
            siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
            if siso not in seen_iso:
                seen_iso.add(siso)
                pop.append((0.01, siso, m))

    evaluated: list[tuple[str, float]] = []
    while len(evaluated) < total_budget:
        nb = min(batch_size, total_budget - len(evaluated))
        pop.sort(key=lambda x: x[0], reverse=True)
        parents = pop[:40]
        weights = [max(1e-3, x[0] - min(0.0, parents[-1][0]) + 0.02) for x in parents]

        cands: list[str | None] = []
        cand_mols: list[Chem.Mol | None] = []
        tries = 0
        while len(cands) < nb and tries < nb * 14:
            tries += 1
            if len(parents) >= 2 and rng.random() < 0.70:
                p1, p2 = rng.choices(parents, weights=weights, k=2)
                ch = _graphga_stereo_crossover(p1[2], p2[2], rng)
                if ch is not None and rng.random() < 0.35:
                    ch_m = _graphga_stereo_mutate(ch, rng)
                    if ch_m is not None:
                        ch = ch_m
            else:
                p1 = rng.choices(parents, weights=weights, k=1)[0]
                ch = _graphga_stereo_mutate(p1[2], rng)
            if ch is None:
                continue
            siso = Chem.MolToSmiles(ch, canonical=True, isomericSmiles=True)
            if "." in siso or siso in seen_iso:
                continue
            s2d = Chem.MolToSmiles(ch, canonical=True, isomericSmiles=False)
            if s2d in forbid_s2d_set:
                continue
            seen_iso.add(siso)
            cands.append(siso)
            cand_mols.append(ch)

        while len(cands) < nb:
            cands.append(None)
            cand_mols.append(None)

        scs = batch_oracle_fn(cands)
        for s_c, m_c, sc_c in zip(cands, cand_mols, scs):
            evaluated.append((s_c or "", float(sc_c)))
            if s_c and m_c is not None:
                pop.append((float(sc_c), s_c, m_c))
        pop.sort(key=lambda x: x[0], reverse=True)
        pop = pop[:80]
    return evaluated[:total_budget]


# ------------------------------------------------------------------------------
# B4. Self-Contained `GEAM (ICML 2024)` (Dynamic BRICS Queue + GCN-SAC + GA)
# ------------------------------------------------------------------------------

def run_geam_icml24_optimization(
    init_vocab_tuples: list[tuple[str, float]],
    batch_oracle_fn: Callable[[list[str | None]], list[float]],
    total_budget: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    init_elites: list[tuple[str, float]],
    forbid_s2d_set: set[str],
) -> list[tuple[str, float]]:
    """Matched-budget adapter around `PureTorchGeamActorCritic` (`GEAM`, Lee et al., ICML 2024)
    using self-contained stereo-preserving GraphGA crossover/mutation (no external `utils_ga` file dep)."""
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    frag_queue: list[tuple[str, float]] = list(init_vocab_tuples)
    for sm, sc in init_elites[:16]:
        if sc > 0.0 and sm:
            for fg in _geam_extract_brics_frags(sm):
                frag_queue.insert(0, (fg, max(0.1, float(sc))))
    if not frag_queue:
        frag_queue = [("c1ccc([*:1])cc1", 0.5), ("CC([*:1])=O", 0.4), ("CN([*:1])C", 0.4)]

    start_cores = ["c1([*:1])c([*:2])ccc([*:3])c1", "C1([*:1])CCN([*:2])CC1", "c1cc([*:1])cnc1[*:2]"]
    for sm, _sc in init_elites[:12]:
        for fg in _geam_extract_brics_frags(sm):
            fm = Chem.MolFromSmiles(fg)
            if fm is not None and 5 <= fm.GetNumHeavyAtoms() <= 16:
                start_cores.append(fg)
    start_cores = list(dict.fromkeys(start_cores))[:24]

    def _refresh_vocab(fq: list[tuple[str, float]]):
        seen_f = set()
        dedup = []
        for fg, sc in sorted(fq, key=lambda x: x[1], reverse=True):
            if fg not in seen_f:
                fm = Chem.MolFromSmiles(fg)
                if fm is not None and len(_geam_get_att_points(fm)) >= 1:
                    seen_f.add(fg)
                    dedup.append((fg, sc))
            if len(dedup) >= 240:
                break
        f_mols = [Chem.MolFromSmiles(fg) for fg, _ in dedup]
        f_atts = [_geam_get_att_points(m) for m in f_mols]
        f_obs = [_geam_mol_to_graph_obs(m) for m in f_mols]
        f_desc = torch.from_numpy(np.stack([_geam_ecfp(m) for m in f_mols], axis=0)).to(device)
        return dedup, f_mols, f_atts, f_obs, f_desc

    frag_queue, frag_mols, frag_atts, frag_obs, frag_desc = _refresh_vocab(frag_queue)
    ac_net = PureTorchGeamActorCritic(emb_size=64, num_layers=3).to(device)
    pi_params = (
        list(ac_net.emb_linear.parameters()) + list(ac_net.gcn_linears.parameters())
        + list(ac_net.act1_bi.parameters()) + list(ac_net.act1_l1.parameters()) + list(ac_net.act1_l2.parameters()) + list(ac_net.act1_mlp.parameters())
        + list(ac_net.act2_bi.parameters()) + list(ac_net.act2_l1.parameters()) + list(ac_net.act2_l2.parameters()) + list(ac_net.act2_mlp.parameters())
        + list(ac_net.act3_bi.parameters()) + list(ac_net.act3_l1.parameters()) + list(ac_net.act3_l2.parameters()) + list(ac_net.act3_mlp.parameters())
    )
    q_params = (
        list(ac_net.q1_ecfp.parameters()) + list(ac_net.q1_mlp.parameters())
        + list(ac_net.q2_ecfp.parameters()) + list(ac_net.q2_mlp.parameters())
    )
    opt_pi = torch.optim.Adam(pi_params, lr=3e-4)
    opt_q = torch.optim.Adam(q_params, lr=5e-4)

    evaluated: list[tuple[str, float]] = []
    ga_pop: list[tuple[float, Chem.Mol, str]] = []
    seen_iso: set[str] = set()
    for sm, sc in init_elites:
        m = Chem.MolFromSmiles(sm) if sm else None
        if m is not None:
            siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
            ga_pop.append((float(sc), m, siso))
            seen_iso.add(siso)

    replay_transitions: list[tuple[dict[str, Any], int, torch.Tensor, int, float]] = []
    warmup_calls = max(8, total_budget // 3) if total_budget <= 40 else min(80, max(32, total_budget // 8))
    min_replay = 6 if total_budget <= 40 else 24

    while len(evaluated) < total_budget:
        cur_b = min(batch_size, total_budget - len(evaluated))
        use_policy = (len(evaluated) >= warmup_calls) and (len(replay_transitions) >= min_replay)
        n_ga = (cur_b // 2) if (len(evaluated) >= warmup_calls and len(ga_pop) >= 2) else 0
        n_sac = cur_b - n_ga

        with torch.no_grad():
            cand_all_h, cand_g_emb, cand_sizes = ac_net.embed_graphs(frag_obs, device)
            cand_node_list = list(torch.split(cand_all_h, cand_sizes, dim=0))

        sac_cands: list[tuple[str | None, Chem.Mol | None]] = []
        ep_trajs: list[list[tuple[dict[str, Any], int, torch.Tensor, int]]] = []
        for _ in range(n_sac):
            cur_m = Chem.MolFromSmiles(rng.choice(start_cores))
            traj: list[tuple[dict[str, Any], int, torch.Tensor, int]] = []
            for _st in range(rng.randint(2, 4)):
                if cur_m is None or len(_geam_get_att_points(cur_m)) == 0 or cur_m.GetNumHeavyAtoms() > 26:
                    break
                obs = _geam_mol_to_graph_obs(cur_m)
                if use_policy:
                    with torch.no_grad():
                        ac_tup, _, _ = ac_net.select_action_single(obs, cand_node_list, cand_g_emb, frag_desc, frag_atts, device)
                else:
                    a1 = rng.randrange(min(40, len(obs["att"])))
                    a2 = rng.randrange(len(frag_mols))
                    a3 = rng.randrange(min(40, len(frag_atts[a2])))
                    ac_tup = (a1, a2, a3)
                nxt_m = _geam_attach_step(cur_m, ac_tup, frag_mols, frag_atts)
                if nxt_m is None:
                    break
                f_desc_step = frag_desc[ac_tup[1]].detach().clone()
                traj.append((obs, ac_tup[0], f_desc_step, ac_tup[2]))
                cur_m = nxt_m
            siso, fm = _geam_finalize_mol(cur_m, heavy_range=(10, 38)) if cur_m is not None else (None, None)
            if siso and fm is not None:
                s2d = Chem.MolToSmiles(fm, canonical=True, isomericSmiles=False)
                if s2d in forbid_s2d_set or siso in seen_iso:
                    siso, fm = None, None
                else:
                    seen_iso.add(siso)
            sac_cands.append((siso, fm))
            ep_trajs.append(traj)

        ga_cands: list[tuple[str | None, Chem.Mol | None]] = []
        if n_ga > 0:
            ga_pop.sort(key=lambda x: x[0], reverse=True)
            top_ga = ga_pop[:48]
            ws = [max(1e-3, x[0] + 0.02) for x in top_ga]
            for _ in range(n_ga):
                ch = None
                for _try in range(6):
                    p1, p2 = rng.choices(top_ga, weights=ws, k=2)
                    ch = _graphga_stereo_crossover(p1[1], p2[1], rng)
                    if ch is None:
                        ch = _graphga_stereo_mutate(p1[1], rng)
                    if ch is not None:
                        siso_g = Chem.MolToSmiles(ch, canonical=True, isomericSmiles=True)
                        s2d_g = Chem.MolToSmiles(ch, canonical=True, isomericSmiles=False)
                        if "." not in siso_g and siso_g not in seen_iso and s2d_g not in forbid_s2d_set:
                            seen_iso.add(siso_g)
                            ga_cands.append((siso_g, ch))
                            break
                        ch = None
                if ch is None:
                    ga_cands.append((None, None))

        all_pairs = sac_cands + ga_cands
        all_smis = [p[0] for p in all_pairs]
        scs = batch_oracle_fn(all_smis)

        new_good: list[tuple[str, float]] = []
        for i, ((siso, fm), fv) in enumerate(zip(all_pairs, scs)):
            evaluated.append((siso or "", float(fv)))
            if i < n_sac and fv > 0.0 and ep_trajs[i]:
                disc = 1.0
                for obs_t, a1_t, f_desc_t, a3_t in reversed(ep_trajs[i]):
                    replay_transitions.append((obs_t, a1_t, f_desc_t, a3_t, float(fv * disc)))
                    disc *= 0.95
            if siso and fm is not None:
                ga_pop.append((float(fv), fm, siso))
                if fv > 0.0:
                    new_good.append((siso, float(fv)))

        ga_pop.sort(key=lambda x: x[0], reverse=True)
        ga_pop = ga_pop[:80]
        if len(replay_transitions) > 2500:
            replay_transitions = replay_transitions[-2500:]

        if new_good:
            new_good.sort(key=lambda x: x[1], reverse=True)
            f_acc: dict[str, list[float]] = defaultdict(list)
            for sm_g, fv_g in new_good[:24]:
                for fg in _geam_extract_brics_frags(sm_g):
                    f_acc[fg].append(fv_g)
            add_t = []
            for fg, vlist in f_acc.items():
                fm = Chem.MolFromSmiles(fg)
                if fm is not None:
                    add_t.append((fg, float(np.mean(vlist)) / math.sqrt(max(1, fm.GetNumAtoms()))))
            add_t.sort(key=lambda x: x[1], reverse=True)
            frag_queue.extend(add_t[:32])
            frag_queue, frag_mols, frag_atts, frag_obs, frag_desc = _refresh_vocab(frag_queue)

        if len(replay_transitions) >= min_replay and len(evaluated) < total_budget:
            for _upd in range(6):
                b_tr = rng.sample(replay_transitions, min(36, len(replay_transitions)))
                b_obs = [x[0] for x in b_tr]
                b_a1 = torch.tensor([x[1] for x in b_tr], dtype=torch.long, device=device)
                b_desc = torch.stack([x[2] for x in b_tr], dim=0).to(device)
                b_a3 = torch.tensor([x[3] for x in b_tr], dtype=torch.long, device=device)
                b_rew = torch.tensor([x[4] for x in b_tr], dtype=torch.float32, device=device)
                with torch.no_grad():
                    _, g_emb_b, _ = ac_net.embed_graphs(b_obs, device)
                q1, q2 = ac_net.q_values(g_emb_b.detach(), b_a1, b_desc, b_a3)
                loss_q = F.mse_loss(q1, b_rew) + F.mse_loss(q2, b_rew)
                opt_q.zero_grad(set_to_none=True)
                loss_q.backward()
                torch.nn.utils.clip_grad_norm_(q_params, 5.0)
                opt_q.step()

            with torch.no_grad():
                cand_all_h, cand_g_emb, cand_sizes = ac_net.embed_graphs(frag_obs, device)
                cand_node_list = list(torch.split(cand_all_h, cand_sizes, dim=0))
            sub_tr = rng.sample(replay_transitions, min(16, len(replay_transitions)))
            loss_pi_terms = []
            for obs_t, _, _, _, rew_t in sub_tr:
                (sa1, sa2, sa3), logp, _ent = ac_net.select_action_single(
                    obs_t, cand_node_list, cand_g_emb, frag_desc, frag_atts, device
                )
                _, ge_1, _ = ac_net.embed_graphs([obs_t], device)
                with torch.no_grad():
                    qv1, qv2 = ac_net.q_values(
                        ge_1,
                        torch.tensor([sa1], device=device),
                        frag_desc[sa2].unsqueeze(0),
                        torch.tensor([sa3], device=device),
                    )
                    adv = torch.min(qv1, qv2).squeeze()
                loss_pi_terms.append(-logp * (adv.detach() + 0.25 * rew_t))
            if loss_pi_terms:
                loss_pi = torch.stack(loss_pi_terms).mean()
                opt_pi.zero_grad(set_to_none=True)
                loss_pi.backward()
                torch.nn.utils.clip_grad_norm_(pi_params, 5.0)
                opt_pi.step()

    return evaluated[:total_budget]
