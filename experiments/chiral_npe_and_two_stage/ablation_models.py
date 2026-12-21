"""Controlled ~15.4M-Parameter Models & GPU-Batched Samplers for the 2x2 Orthogonal Ablation:
[Tokenizer: Unported 3k NPE vs Ported 3k NPE + ++1 SAFE] x [Strategy: Single-Stage vs Two-Stage].

Models implemented here (all matched to B2's 15.43M parameter budget):
- `A1` (`UnportedGraphDiTSingleStage`, ~15.04M params):
  Authentic single-stage Graph-DiT (`DemoDiff` `models/transformer.py` architecture) jointly denoising
  unported 3k NPE motif nodes `X`, symmetric bond adjacency `E`, and directional atom-attachment `pos`
  under factorized marginal discrete diffusion and exact `DemoDiff` Appendix A.1 Eq. (4) loss.
- `A2-Stage2` (`PermEquivariantEdgePosGraphDiT`, ~4.35M params; paired with `MaskedSetDiffusion` 11.21M = ~15.56M):
  Strictly permutation-equivariant conditional Graph-DiT denoising `(E, pos) | X_0` given clean unordered
  unported 3k NPE motif sets `X_0` from Stage 1.
- `B1` (`SingleStagePortedSAFEGPT`, ~15.39M params):
  Single-stage causal autoregressive SAFE-GPT Transformer over the exact same 3,000 Ported-NPE + `++1` SAFE
  dictionary (`[BOS, FRAG_tid, LINK_1..d, ..., EOS]`), trained with SAFE-GPT random fragment-order augmentation.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from codec_ported_safe import assemble_safe_plusplus


# ==============================================================================
# Shared Discrete Diffusion Utilities (Exact Row-Stochastic Marginal Transition)
# ==============================================================================

def cosine_alpha_bar_schedule(timesteps: int = 500, s: float = 0.008) -> tuple[np.ndarray, np.ndarray]:
    """Return `(betas, alpha_bars)` of length `timesteps + 1` (`alpha_bars[0] = 1.0`, `alpha_bars[T] ~ 0`)."""
    steps = timesteps + 2
    x = np.linspace(0, steps, steps, dtype=np.float64)
    ac = np.cos(0.5 * np.pi * ((x / steps) + s) / (1.0 + s)) ** 2
    ac = ac / ac[0]
    betas = np.clip(1.0 - (ac[1:] / np.maximum(ac[:-1], 1e-12)), 1e-5, 0.999)
    betas[0] = 0.0
    alphas = 1.0 - betas
    alpha_bars = np.cumprod(alphas)
    alpha_bars[0] = 1.0
    return betas[:timesteps + 1].astype(np.float32), alpha_bars[:timesteps + 1].astype(np.float32)


def fast_categorical_sample(probs_2d: torch.Tensor) -> torch.Tensor:
    """Vectorized GPU inverse-CDF categorical sampler on `(M, C)` probability rows."""
    p = probs_2d.float().clamp_min(1e-12)
    p = p / p.sum(dim=-1, keepdim=True)
    cdf = p.cumsum(dim=-1)
    cdf[:, -1] = 1.0
    u = torch.rand((p.size(0), 1), device=p.device, dtype=torch.float32).clamp(1e-7, 1.0 - 1e-7)
    return torch.searchsorted(cdf, u, right=False).squeeze(-1).clamp(0, p.size(1) - 1)


class FactorizedMarginalDiffusion(nn.Module):
    """Exact rank-1 marginal discrete diffusion on `(X, E, pos)` free of dense 3751x3751 allocations."""

    def __init__(
        self,
        x_marg: np.ndarray,
        e_marg: np.ndarray,
        pos_marg: np.ndarray,
        timesteps: int = 500,
    ):
        super().__init__()
        self.T = int(timesteps)
        self.Dx = int(len(x_marg))
        self.De = int(len(e_marg))
        self.Dpos = int(len(pos_marg))

        betas, alpha_bars = cosine_alpha_bar_schedule(self.T)
        self.register_buffer("betas", torch.from_numpy(betas))
        self.register_buffer("alpha_bars", torch.from_numpy(alpha_bars))

        xm = np.maximum(x_marg.astype(np.float64), 1e-8)
        em = np.maximum(e_marg.astype(np.float64), 1e-8)
        pm = np.maximum(pos_marg.astype(np.float64), 1e-8)
        self.register_buffer("x_marg", torch.from_numpy((xm / xm.sum()).astype(np.float32)))
        self.register_buffer("e_marg", torch.from_numpy((em / em.sum()).astype(np.float32)))
        self.register_buffer("pos_marg", torch.from_numpy((pm / pm.sum()).astype(np.float32)))

    @torch.no_grad()
    def sample_forward_noisy(
        self,
        X0_ids: torch.Tensor,      # (B, N)
        E0_ids: torch.Tensor,      # (B, N, N)
        pos0_ids: torch.Tensor,    # (B, N, N)
        node_mask: torch.Tensor,   # (B, N) bool
        t_int: torch.Tensor,       # (B,) in 1..T
        noise_X: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N = X0_ids.shape
        ab = self.alpha_bars[t_int]  # (B,)

        if noise_X:
            X0_oh = F.one_hot(X0_ids.clamp(0, self.Dx - 1), num_classes=self.Dx).float()
            ab_x = ab.view(B, 1, 1)
            pX = ab_x * X0_oh + (1.0 - ab_x) * self.x_marg.view(1, 1, -1)
            sX = fast_categorical_sample(pX.reshape(B * N, self.Dx)).reshape(B, N)
            Xt = F.one_hot(sX, num_classes=self.Dx).float()
        else:
            Xt = F.one_hot(X0_ids.clamp(0, self.Dx - 1), num_classes=self.Dx).float()

        ab_e = ab.view(B, 1, 1, 1)
        E0_oh = F.one_hot(E0_ids.clamp(0, self.De - 1), num_classes=self.De).float()
        pE = ab_e * E0_oh + (1.0 - ab_e) * self.e_marg.view(1, 1, 1, -1)
        sE = fast_categorical_sample(pE.reshape(B * N * N, self.De)).reshape(B, N, N)
        sE = torch.triu(sE, diagonal=1)
        sE = sE + sE.transpose(1, 2)
        Et = F.one_hot(sE, num_classes=self.De).float()

        P0_oh = F.one_hot(pos0_ids.clamp(0, self.Dpos - 1), num_classes=self.Dpos).float()
        pP = ab_e * P0_oh + (1.0 - ab_e) * self.pos_marg.view(1, 1, 1, -1)
        sP = fast_categorical_sample(pP.reshape(B * N * N, self.Dpos)).reshape(B, N, N)
        diag = torch.eye(N, dtype=torch.bool, device=X0_ids.device).unsqueeze(0)
        sP = sP.masked_fill(diag, 0)
        Pt = F.one_hot(sP, num_classes=self.Dpos).float()

        return self.apply_graph_mask(Xt, Et, Pt, node_mask)

    @staticmethod
    def apply_graph_mask(
        X: torch.Tensor,
        E: torch.Tensor,
        P: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xm = node_mask.unsqueeze(-1).float()
        N = node_mask.size(1)
        off_diag = ~torch.eye(N, dtype=torch.bool, device=node_mask.device).unsqueeze(0)
        em = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off_diag).unsqueeze(-1).float()
        return X * xm, E * em, P * em

    @staticmethod
    def posterior_step_var(
        Zt_oh: torch.Tensor,       # (..., C) one-hot at step t
        pred_Z0_prob: torch.Tensor,# (..., C) predicted clean probs
        marg: torch.Tensor,        # (C,)
        alpha_s: float,
        alpha_t: float,
    ) -> torch.Tensor:
        """Exact closed-form discrete Bayes posterior for `Q_{t|s} = a_{t|s} I + (1 - a_{t|s}) 1 m^T`."""
        a_ts = min(1.0, max(1e-6, alpha_t / max(alpha_s, 1e-7)))
        b_eff = 1.0 - a_ts
        m_view = marg.view(*([1] * (Zt_oh.ndim - 1)), -1)
        # (Zt @ Q_{t|s}^T)_c = (1 - b_eff) * Zt_c + b_eff * m_{zt}
        m_at_zt = (Zt_oh * m_view).sum(dim=-1, keepdim=True)
        left = (1.0 - b_eff) * Zt_oh + b_eff * m_at_zt
        # (pred_Z0 @ Q_s)_c = alpha_s * pred_Z0_c + (1 - alpha_s) * m_c
        right = alpha_s * pred_Z0_prob + (1.0 - alpha_s) * m_view
        unnorm = left * right
        s = unnorm.sum(dim=-1, keepdim=True)
        unnorm = torch.where(s <= 1e-12, m_view.expand_as(unnorm), unnorm)
        return unnorm / unnorm.sum(dim=-1, keepdim=True)


def compute_demodiff_eq4_loss(
    logits_X: torch.Tensor | None,   # (B, N, Dx) or None (for Stage-2 conditional)
    logits_E: torch.Tensor,          # (B, N, N, De)
    logits_pos: torch.Tensor,        # (B, N, N, Dpos)
    X0_ids: torch.Tensor,            # (B, N)
    E0_ids: torch.Tensor,            # (B, N, N) in 0..De-1 (0 = null bond)
    pos0_ids: torch.Tensor,          # (B, N, N) in 0..Dpos-1 (1..50 = atom_idx + 1)
    node_mask: torch.Tensor,         # (B, N) bool
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact DemoDiff Appendix A.1 Eq. (4): `L = L_motif + L_bond + L_attach`
    where `L_bond` includes null edges on valid off-diagonal pairs and `L_attach` excludes null edges (`E0 == 0`).
    """
    B, N = X0_ids.shape
    off_diag = ~torch.eye(N, dtype=torch.bool, device=node_mask.device).unsqueeze(0)
    pair_mask = node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off_diag

    if logits_X is not None:
        loss_X = F.cross_entropy(logits_X[node_mask].float(), X0_ids[node_mask])
    else:
        loss_X = torch.zeros((), device=node_mask.device, dtype=torch.float32)

    if pair_mask.any():
        loss_E = F.cross_entropy(logits_E[pair_mask].float(), E0_ids[pair_mask])
    else:
        loss_E = torch.zeros((), device=node_mask.device, dtype=torch.float32)

    attach_mask = pair_mask & (E0_ids > 0) & (pos0_ids > 0)
    if attach_mask.any():
        loss_pos = F.cross_entropy(logits_pos[attach_mask].float(), pos0_ids[attach_mask])
    else:
        loss_pos = torch.zeros((), device=node_mask.device, dtype=torch.float32)

    tot = loss_X + loss_E + loss_pos
    return tot, {
        "loss_total": float(tot.item()),
        "loss_X": float(loss_X.item()),
        "loss_E": float(loss_E.item()),
        "loss_pos": float(loss_pos.item()),
    }


# ==============================================================================
# MODEL A1: Single-Stage Unported 3k NPE Authentic Graph-DiT (~15.04M params)
# ==============================================================================

class SinusoidalTimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, dtype=torch.float32, device=t.device) / float(half)
        )
        args = t.float().view(-1, 1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class GraphDiTBlock(nn.Module):
    """Authentic DemoDiff `TransformerBlock` (`AdaLN-Zero` + `QK-LayerNorm` + MLP ratio 4)."""

    def __init__(self, hidden_size: int = 320, num_heads: int = 8, mlp_ratio: float = 4.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=True)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)

        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hid = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hid),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hid, hidden_size),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        sh_a, sc_a, gt_a, sh_m, sc_m, gt_m = self.adaLN_modulation(c).chunk(6, dim=-1)

        h = _modulate(self.norm1(x), sh_a, sc_a)
        qkv = self.qkv(h).view(B, N, 3, self.num_heads, self.head_dim)
        q = self.q_norm(qkv[:, :, 0]).transpose(1, 2)
        k = self.k_norm(qkv[:, :, 1]).transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn_mask = (~node_mask[:, None, :, None]) | node_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        out = self.proj(out.transpose(1, 2).contiguous().view(B, N, D))
        x = x + gt_a * out
        x = x + gt_m * self.mlp(_modulate(self.norm2(x), sh_m, sc_m))
        return x * node_mask.unsqueeze(-1).to(x.dtype)


class UnportedGraphDiTSingleStage(nn.Module):
    """Model A1: Single-Stage Authentic Graph-DiT (`DemoDiff` `models/transformer.py`) at ~15.04M params."""

    def __init__(
        self,
        max_n_nodes: int = 32,
        hidden_size: int = 320,
        depth: int = 7,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        X_dim: int = 3000,
        E_dim: int = 5,
        pos_dim: int = 51,
    ):
        super().__init__()
        self.max_n_nodes = max_n_nodes
        self.hidden_size = hidden_size
        self.X_dim = X_dim
        self.E_dim = E_dim
        self.pos_dim = pos_dim
        self.E_total_dim = max_n_nodes * E_dim
        self.pos_total_dim = max_n_nodes * pos_dim

        half = hidden_size // 2
        self.half = half
        self.atom_embedder = nn.Linear(X_dim, half, bias=False)
        self.bond_embedder = nn.Linear(self.E_total_dim, half, bias=False)
        self.pos_embedder = nn.Linear(self.pos_total_dim, half, bias=False)
        self.t_embedder = SinusoidalTimestepEmbedder(hidden_size)
        self.len_embedder = nn.Embedding(max_n_nodes + 2, hidden_size)

        self.blocks = nn.ModuleList([
            GraphDiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio)
            for _ in range(depth)
        ])

        self.final_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)

        self.linear_atom = nn.Linear(half, X_dim, bias=False)
        self.linear_bond = nn.Linear(half, self.E_total_dim, bias=False)
        self.linear_pos = nn.Linear(half, self.pos_total_dim, bias=False)

    def forward(
        self,
        X_in: torch.Tensor,        # (B, N, Dx)
        E_in: torch.Tensor,        # (B, N, N, De)
        pos_in: torch.Tensor,      # (B, N, N, Dpos)
        node_mask: torch.Tensor,   # (B, N) bool
        t_float: torch.Tensor,     # (B,) in [0, T]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = X_in.shape
        e_flat = E_in.reshape(B, N, N * self.E_dim)
        p_flat = pos_in.reshape(B, N, N * self.pos_dim)

        x_a = self.atom_embedder(X_in)
        x_b = F.linear(e_flat, self.bond_embedder.weight[:, :N * self.E_dim])
        x_p = F.linear(p_flat, self.pos_embedder.weight[:, :N * self.pos_dim])
        x = torch.cat([x_a, x_b + x_p], dim=-1)

        lens = node_mask.sum(dim=-1).clamp(0, self.max_n_nodes + 1)
        c = (self.t_embedder(t_float) + self.len_embedder(lens)).unsqueeze(1)

        for blk in self.blocks:
            x = blk(x, c, node_mask)

        sh, sc = self.final_adaLN(c).chunk(2, dim=-1)
        x = _modulate(self.final_norm(x), sh, sc)
        a_hid = x[:, :, :self.half]
        b_hid = x[:, :, self.half:]

        X_out = self.linear_atom(a_hid).float()
        E_out = F.linear(b_hid, self.linear_bond.weight[:N * self.E_dim, :]).reshape(B, N, N, self.E_dim).float()
        pos_out = F.linear(b_hid, self.linear_pos.weight[:N * self.pos_dim, :]).reshape(B, N, N, self.pos_dim).float()
        E_out = 0.5 * (E_out + E_out.transpose(1, 2))
        return X_out, E_out, pos_out


# ==============================================================================
# MODEL A2-Stage2: Permutation-Equivariant Conditional Edge/Pos Graph-DiT (~4.3M)
# ==============================================================================

class EquivariantNodeEdgeDiTBlock(nn.Module):
    """Strictly permutation-equivariant Graph-DiT block updating nodes `h_i` and directed edges `e_ij`."""

    def __init__(self, d_node: int = 208, d_edge: int = 64, nhead: int = 8):
        super().__init__()
        self.d_node = d_node
        self.d_edge = d_edge
        self.nhead = nhead
        self.d_head = d_node // nhead

        self.norm1 = nn.LayerNorm(d_node, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d_node, 3 * d_node)
        self.q_norm = nn.LayerNorm(self.d_head)
        self.k_norm = nn.LayerNorm(self.d_head)
        self.edge_attn_bias = nn.Linear(d_edge, nhead, bias=False)
        self.proj = nn.Linear(d_node, d_node)

        self.norm2 = nn.LayerNorm(d_node, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(d_node, d_node * 3),
            nn.GELU(),
            nn.Linear(d_node * 3, d_node),
        )
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_node, 6 * d_node),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

        self.e_norm = nn.LayerNorm(d_edge)
        self.h_to_src = nn.Linear(d_node, d_edge, bias=False)
        self.h_to_dst = nn.Linear(d_node, d_edge, bias=False)
        self.e_rev = nn.Linear(d_edge, d_edge, bias=False)
        self.c_to_e = nn.Linear(d_node, d_edge)
        self.e_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_edge, d_edge * 2),
            nn.GELU(),
            nn.Linear(d_edge * 2, d_edge),
        )

    def forward(
        self,
        h: torch.Tensor,           # (B, N, Dn)
        e: torch.Tensor,           # (B, N, N, De_hid)
        c: torch.Tensor,           # (B, 1, Dn)
        node_mask: torch.Tensor,   # (B, N) bool
        pair_mask: torch.Tensor,   # (B, N, N, 1) float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, Dn = h.shape
        sh_a, sc_a, gt_a, sh_m, sc_m, gt_m = self.adaLN(c).chunk(6, dim=-1)

        hn = _modulate(self.norm1(h), sh_a, sc_a)
        qkv = self.qkv(hn).view(B, N, 3, self.nhead, self.d_head)
        q = self.q_norm(qkv[:, :, 0]).transpose(1, 2)
        k = self.k_norm(qkv[:, :, 1]).transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        logits = logits + self.edge_attn_bias(e).permute(0, 3, 1, 2)
        logits = logits.masked_fill(~node_mask[:, None, None, :], -1e4)
        attn = torch.softmax(logits.float(), dim=-1).to(v.dtype)
        out = self.proj(torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, Dn))

        h = h + gt_a * out
        h = h + gt_m * self.ffn(_modulate(self.norm2(h), sh_m, sc_m))
        h = h * node_mask.unsqueeze(-1).to(h.dtype)

        en = self.e_norm(e)
        e_upd = (
            en
            + self.h_to_src(h).unsqueeze(2)
            + self.h_to_dst(h).unsqueeze(1)
            + self.e_rev(en.transpose(1, 2))
            + self.c_to_e(c).unsqueeze(2)
        )
        e = (e + self.e_mlp(e_upd)) * pair_mask.to(e.dtype)
        return h, e


class PermEquivariantEdgePosGraphDiT(nn.Module):
    """Model A2-Stage2: Strictly permutation-equivariant conditional Graph-DiT predicting `(E_0, pos_0) | X_0`."""

    def __init__(
        self,
        vocab_size: int = 3000,
        d_node: int = 208,
        d_edge: int = 64,
        n_layers: int = 5,
        nhead: int = 8,
        E_dim: int = 5,
        pos_dim: int = 51,
        static_node_feats: np.ndarray | None = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_node = d_node
        self.d_edge = d_edge
        self.E_dim = E_dim
        self.pos_dim = pos_dim

        self.node_emb = nn.Embedding(vocab_size, d_node)
        self.static_proj = nn.Linear(6, d_node)
        self.inst_proj = nn.Linear(8, d_node, bias=False)
        self.t_embedder = SinusoidalTimestepEmbedder(d_node)
        self.len_emb = nn.Embedding(64, d_node)

        if static_node_feats is None:
            sf = torch.zeros((vocab_size, 6), dtype=torch.float32)
        else:
            sf = torch.from_numpy(static_node_feats[:vocab_size].astype(np.float32))
        self.register_buffer("static_node_feats", sf)

        self.edge_in = nn.Linear(E_dim + pos_dim, d_edge)
        self.blocks = nn.ModuleList([
            EquivariantNodeEdgeDiTBlock(d_node=d_node, d_edge=d_edge, nhead=nhead)
            for _ in range(n_layers)
        ])

        self.e_out_norm = nn.LayerNorm(d_edge)
        self.bond_head = nn.Sequential(
            nn.Linear(d_edge, d_edge),
            nn.GELU(),
            nn.Linear(d_edge, E_dim),
        )
        self.pos_head = nn.Sequential(
            nn.Linear(d_edge + d_node // 2, d_edge * 2),
            nn.GELU(),
            nn.Linear(d_edge * 2, pos_dim),
        )
        self.node_pos_ctx = nn.Linear(d_node, d_node // 2)

    def forward(
        self,
        X0_ids: torch.Tensor,      # (B, N) clean motif IDs
        Et_in: torch.Tensor,       # (B, N, N, De)
        Pt_in: torch.Tensor,       # (B, N, N, Dpos)
        inst_noise: torch.Tensor,  # (B, N, 8) symmetry-breaking noise on duplicate motif IDs
        node_mask: torch.Tensor,   # (B, N) bool
        t_float: torch.Tensor,     # (B,) in [0, T]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N = X0_ids.shape
        off_diag = ~torch.eye(N, dtype=torch.bool, device=X0_ids.device).unsqueeze(0)
        pair_mask = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off_diag).unsqueeze(-1).float()

        h = self.node_emb(X0_ids)
        h = (
            h
            + self.static_proj(self.static_node_feats[X0_ids].to(h.dtype))
            + self.inst_proj(inst_noise.to(h.dtype))
        )
        h = h * node_mask.unsqueeze(-1).to(h.dtype)

        e = self.edge_in(torch.cat([Et_in, Pt_in], dim=-1).to(h.dtype)) * pair_mask.to(h.dtype)
        lens = node_mask.sum(dim=-1).clamp(0, 63)
        c = (self.t_embedder(t_float) + self.len_emb(lens)).unsqueeze(1)

        for blk in self.blocks:
            h, e = blk(h, e, c, node_mask, pair_mask)

        en = self.e_out_norm(e)
        e_sym = 0.5 * (en + en.transpose(1, 2))
        E_out = self.bond_head(e_sym).float()

        h_src = self.node_pos_ctx(h).unsqueeze(2).expand(B, N, N, -1)
        pos_out = self.pos_head(torch.cat([en, h_src], dim=-1)).float()
        return E_out, pos_out


@torch.no_grad()
def sample_unported_graphdit_batch(
    diff: FactorizedMarginalDiffusion,
    lengths: list[int],
    node_atom_counts: np.ndarray,  # (V,) max valid atom count per unported motif ID
    device: torch.device,
    sample_steps: int = 50,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    single_stage_model: UnportedGraphDiTSingleStage | None = None,
    fixed_nodes_per_item: list[list[int]] | None = None,
    two_stage_x0_per_item: list[list[int]] | None = None,
    two_stage_edge_model: PermEquivariantEdgePosGraphDiT | None = None,
) -> list[tuple[list[int], list[list[int]], list[list[int]]]]:
    """Unified batched GPU reverse-diffusion sampler for both Model A1 (single-stage) and Model A2 (two-stage)."""
    is_two_stage = (two_stage_edge_model is not None) and (two_stage_x0_per_item is not None)
    B = len(lengths)
    if B == 0:
        return []
    N = max(1, min(32, max(lengths)))
    arange = torch.arange(N, device=device).unsqueeze(0).expand(B, -1)
    len_t = torch.tensor([min(32, max(1, L)) for L in lengths], device=device, dtype=torch.long)
    node_mask = arange < len_t.unsqueeze(1)

    if is_two_stage:
        X0_ids = torch.zeros((B, N), dtype=torch.long, device=device)
        inst_np = np.zeros((B, N, 8), dtype=np.float32)
        rng_np = np.random.default_rng(12345 + B + N)
        for b, x_list in enumerate(two_stage_x0_per_item):
            Lb = min(N, len(x_list))
            if Lb > 0:
                X0_ids[b, :Lb] = torch.tensor(x_list[:Lb], dtype=torch.long, device=device)
                cnt = Counter(x_list[:Lb])
                for fi in range(Lb):
                    if cnt[x_list[fi]] > 1:
                        inst_np[b, fi] = rng_np.normal(0.0, 0.08, size=(8,)).astype(np.float32)
        inst_t = torch.from_numpy(inst_np).to(device)
        X_cur = F.one_hot(X0_ids, num_classes=diff.Dx).float()
    else:
        init_X = fast_categorical_sample(diff.x_marg.unsqueeze(0).expand(B * N, -1)).reshape(B, N)
        X_cur = F.one_hot(init_X, num_classes=diff.Dx).float()
        X0_ids = None
        inst_t = None

    init_E = fast_categorical_sample(diff.e_marg.unsqueeze(0).expand(B * N * N, -1)).reshape(B, N, N)
    init_E = torch.triu(init_E, diagonal=1)
    init_E = init_E + init_E.transpose(1, 2)
    E_cur = F.one_hot(init_E, num_classes=diff.De).float()

    init_P = fast_categorical_sample(diff.pos_marg.unsqueeze(0).expand(B * N * N, -1)).reshape(B, N, N)
    diag = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
    init_P = init_P.masked_fill(diag, 0)
    P_cur = F.one_hot(init_P, num_classes=diff.Dpos).float()

    X_cur, E_cur, P_cur = diff.apply_graph_mask(X_cur, E_cur, P_cur, node_mask)

    # Optional RePaint anchor-node constraint for A1
    has_fixed = (not is_two_stage) and (fixed_nodes_per_item is not None) and any(len(fn) > 0 for fn in fixed_nodes_per_item)
    if has_fixed:
        known_mask = torch.zeros((B, N), dtype=torch.bool, device=device)
        known_ids = torch.zeros((B, N), dtype=torch.long, device=device)
        for b, fn in enumerate(fixed_nodes_per_item):
            k = min(len(fn), int(len_t[b].item()))
            if k > 0:
                known_mask[b, :k] = True
                known_ids[b, :k] = torch.tensor(fn[:k], dtype=torch.long, device=device)
        X_known_oh = F.one_hot(known_ids, num_classes=diff.Dx).float()

    step_grid = np.linspace(0, diff.T, sample_steps + 1, dtype=np.int64)
    clean_lock_idx = max(4, sample_steps // 8)

    for idx_step in reversed(range(sample_steps)):
        s_i = int(step_grid[idx_step])
        t_i = int(step_grid[idx_step + 1])
        alpha_s = float(diff.alpha_bars[s_i].item())
        alpha_t = float(diff.alpha_bars[t_i].item())
        t_vec = torch.full((B,), float(t_i), device=device, dtype=torch.float32)

        with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
            if is_two_stage:
                rE, rP = two_stage_edge_model(X0_ids, E_cur, P_cur, inst_t, node_mask, t_vec)
                rX = None
            else:
                rX, rE, rP = single_stage_model(X_cur, E_cur, P_cur, node_mask, t_vec)

        if s_i == 0:
            if not is_two_stage:
                pred_X = F.softmax(rX, dim=-1)
                if has_fixed:
                    pred_X = torch.where(known_mask.unsqueeze(-1), X_known_oh, pred_X)
                X_idx = pred_X.argmax(dim=-1)
            else:
                X_idx = X0_ids
            E_idx_raw = rE.argmax(dim=-1)
            E_idx_raw = torch.triu(E_idx_raw, diagonal=1)
            E_idx_raw = E_idx_raw + E_idx_raw.transpose(1, 2)
            # Valid atom-index range mask (`1..atom_cnt[X_i]`) on predicted attachment positions!
            P_logits = rP.clone()
            P_logits[:, :, :, 0] = -1e9
            x_np = X_idx.cpu().numpy()
            l_np = len_t.cpu().numpy()
            for b in range(B):
                Lb = int(l_np[b])
                for i_n in range(Lb):
                    ac = max(1, min(diff.Dpos - 1, int(node_atom_counts[int(x_np[b, i_n])])))
                    if ac + 1 < diff.Dpos:
                        P_logits[b, i_n, :Lb, ac + 1:] = -1e9
            P_idx_raw = P_logits.argmax(dim=-1)
            break

        if not is_two_stage:
            pX0 = F.softmax(rX, dim=-1)
            post_X = diff.posterior_step_var(X_cur, pX0, diff.x_marg, alpha_s, alpha_t)
            sX = fast_categorical_sample(post_X.reshape(B * N, diff.Dx)).reshape(B, N)
            X_cur = F.one_hot(sX, num_classes=diff.Dx).float()
            if has_fixed:
                if idx_step <= clean_lock_idx:
                    X_cur = torch.where(known_mask.unsqueeze(-1), X_known_oh, X_cur)
                else:
                    p_kn = alpha_s * X_known_oh + (1.0 - alpha_s) * diff.x_marg.view(1, 1, -1)
                    s_kn = fast_categorical_sample(p_kn.reshape(B * N, diff.Dx)).reshape(B, N)
                    X_cur = torch.where(known_mask.unsqueeze(-1), F.one_hot(s_kn, num_classes=diff.Dx).float(), X_cur)

        pE0 = F.softmax(rE, dim=-1)
        post_E = diff.posterior_step_var(E_cur, pE0, diff.e_marg, alpha_s, alpha_t)
        sE = fast_categorical_sample(post_E.reshape(B * N * N, diff.De)).reshape(B, N, N)
        sE = torch.triu(sE, diagonal=1)
        sE = sE + sE.transpose(1, 2)
        E_cur = F.one_hot(sE, num_classes=diff.De).float()

        pP0 = F.softmax(rP, dim=-1)
        post_P = diff.posterior_step_var(P_cur, pP0, diff.pos_marg, alpha_s, alpha_t)
        sP = fast_categorical_sample(post_P.reshape(B * N * N, diff.Dpos)).reshape(B, N, N)
        sP = sP.masked_fill(diag, 0)
        P_cur = F.one_hot(sP, num_classes=diff.Dpos).float()

        X_cur, E_cur, P_cur = diff.apply_graph_mask(X_cur, E_cur, P_cur, node_mask)

    X_cpu = X_idx.cpu().tolist()
    E_cpu = (E_idx_raw - 1).cpu().tolist()
    P_cpu = (P_idx_raw - 1).cpu().tolist()
    L_cpu = len_t.cpu().tolist()

    out = []
    for b in range(B):
        Lb = int(L_cpu[b])
        e_sub = [row[:Lb] for row in E_cpu[b][:Lb]]
        p_sub = [row[:Lb] for row in P_cpu[b][:Lb]]
        for ii in range(Lb):
            e_sub[ii][ii] = -1
            p_sub[ii][ii] = -1
        out.append((X_cpu[b][:Lb], e_sub, p_sub))
    return out


# ==============================================================================
# MODEL B1: Single-Stage Autoregressive Ported-NPE SAFE-GPT (~15.39M params)
# ==============================================================================

PAD_TOK = 0
BOS_TOK = 1
EOS_TOK = 2
FRAG_OFFSET = 3            # 3 .. 3002 (3,000 Ported-NPE templates)
LINK_OFFSET = 3003         # 3003 .. 3067 (65 canonical `++1` ring-closure numbers `%(101)..%(165)`)
MAX_LINKS = 65
SAFEGPT_VOCAB = LINK_OFFSET + MAX_LINKS  # 3068


def encode_ported_mol_to_safegpt_tokens(
    tids: list[int],
    pairs: list[tuple[tuple[int, int], tuple[int, int]]],
    n_ports_arr: np.ndarray,
    perm: list[int] | None = None,
) -> list[int] | None:
    """Serialize `(tids, pairs)` under fragment order `perm` into canonical 1D SAFE-GPT tokens:
    `[BOS, FRAG_t1, LINK_s1..sd, FRAG_t2, ..., EOS]`, assigning `%(101), %(102)...` in left-to-right appearance order.
    """
    L = len(tids)
    if perm is None:
        perm = list(range(L))
    inv_perm = [0] * L
    for new_i, old_i in enumerate(perm):
        inv_perm[old_i] = new_i

    edge_id_by_port: dict[tuple[int, int], int] = {}
    for e_idx, ((f1, s1), (f2, s2)) in enumerate(pairs):
        edge_id_by_port[(inv_perm[f1], int(s1))] = e_idx
        edge_id_by_port[(inv_perm[f2], int(s2))] = e_idx

    canon_link: dict[int, int] = {}
    next_link = 0
    seq = [BOS_TOK]
    for new_fi in range(L):
        tid = int(tids[perm[new_fi]])
        dp = int(n_ports_arr[tid])
        seq.append(FRAG_OFFSET + tid)
        for s0 in range(dp):
            e_idx = edge_id_by_port.get((new_fi, s0))
            if e_idx is None:
                return None
            if e_idx not in canon_link:
                if next_link >= MAX_LINKS:
                    return None
                canon_link[e_idx] = next_link
                next_link += 1
            seq.append(LINK_OFFSET + canon_link[e_idx])
    seq.append(EOS_TOK)
    return seq


def decode_safegpt_tokens_to_safe_str(
    tokens: list[int],
    meta: list[dict[str, Any]],
) -> str | None:
    """Convert a generated 1D SAFE-GPT token sequence back into a standard `%(101)..` `++1` SAFE string."""
    import re
    idx = 0
    if tokens and tokens[0] == BOS_TOK:
        idx = 1
    safe_parts = []
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if tok == EOS_TOK or tok == PAD_TOK:
            break
        if not (FRAG_OFFSET <= tok < LINK_OFFSET):
            return None
        tid = tok - FRAG_OFFSET
        dp = int(meta[tid]["n_ports"])
        if idx + dp >= n + 1:
            return None
        link_nums = []
        for s0 in range(dp):
            if idx + 1 + s0 >= n:
                return None
            ltok = tokens[idx + 1 + s0]
            if not (LINK_OFFSET <= ltok < SAFEGPT_VOCAB):
                return None
            link_nums.append(101 + (ltok - LINK_OFFSET))
        idx += 1 + dp

        tsmi = meta[tid]["tsmi"]
        if dp == 0:
            safe_parts.append(tsmi)
        else:
            def _repl(m, lnums=link_nums):
                bnd, sl = m.group(1), int(m.group(2))
                if 1 <= sl <= len(lnums):
                    return f"{bnd}%({lnums[sl - 1]})"
                return m.group(0)
            s = re.sub(r"\(([=#/\\]?)\[\*:(\d+)\]\)", _repl, tsmi)
            s = re.sub(r"([=#/\\]?)\[\*:(\d+)\]", _repl, s)
            safe_parts.append(s)

    if not safe_parts:
        return None
    return ".".join(safe_parts)


class CausalGPTBlock(nn.Module):
    def __init__(self, d_model: int = 384, nhead: int = 8, ffn_dim: int = 1344, dropout: float = 0.05):
        super().__init__()
        self.nhead = nhead
        self.d_head = d_model // nhead
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.q_norm = nn.LayerNorm(self.d_head)
        self.k_norm = nn.LayerNorm(self.d_head)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.nhead, self.d_head)
        q = self.q_norm(qkv[:, :, 0]).transpose(1, 2)
        k = self.k_norm(qkv[:, :, 1]).transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        x = x + self.drop(self.proj(out.transpose(1, 2).contiguous().view(B, T, D)))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class SingleStagePortedSAFEGPT(nn.Module):
    """Model B1: Single-Stage Causal SAFE-GPT Transformer over the 3,000 Ported-NPE + `++1` SAFE vocabulary (~15.39M)."""

    def __init__(
        self,
        vocab_size: int = SAFEGPT_VOCAB,
        max_seq_len: int = 128,
        d_model: int = 384,
        n_layers: int = 8,
        nhead: int = 8,
        ffn_dim: int = 1344,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.d_model = d_model

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([
            CausalGPTBlock(d_model=d_model, nhead=nhead, ffn_dim=ffn_dim, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x)).float()


@torch.no_grad()
def batched_safegpt_generate(
    model: SingleStagePortedSAFEGPT,
    meta: list[dict[str, Any]],
    batch_size: int,
    rng: random.Random,
    device: torch.device,
    temperature: float = 0.85,
    max_frags: int = 26,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    prefix_frags_per_item: list[list[int]] | None = None,
) -> list[str | None]:
    """Grammar-aware batched autoregressive decoding for Single-Stage Ported-SAFE-GPT (Model B1).

    Supports both unconditional de novo generation and prefix-anchored `k`-motif completion
    (forcing the `k` requested anchor `FRAG_tid` tokens in the given prefix order while letting
    the model predict their `++1` `LINK` tokens and subsequent completion fragments until `EOS`).
    """
    B = batch_size
    if B == 0:
        return []

    n_ports_list = [int(m["n_ports"]) for m in meta]
    borders_list = [tuple(m["borders"]) for m in meta]
    max_T = model.max_seq_len - 1

    seqs: list[list[int]] = [[BOS_TOK] for _ in range(B)]
    finished = [False] * B
    # Per-item parser state
    rem_ports = [0] * B
    cur_frag_tid = [-1] * B
    cur_slot = [0] * B
    n_frags = [0] * B
    next_fresh_link = [0] * B
    # link_uses[b][l] in {0, 1, 2}; link_bo[b][l] in {1, 2, 3}; link_open_frag[b][l] = frag_idx
    link_uses = [[0] * MAX_LINKS for _ in range(B)]
    link_bo = [[0] * MAX_LINKS for _ in range(B)]
    link_open_frag = [[-1] * MAX_LINKS for _ in range(B)]

    for step in range(max_T):
        active = [b for b in range(B) if not finished[b] and len(seqs[b]) < max_T]
        if not active:
            break

        max_cur_len = max(len(seqs[b]) for b in active)
        inp = torch.zeros((len(active), max_cur_len), dtype=torch.long, device=device)
        last_pos = []
        for i_a, b in enumerate(active):
            L_s = len(seqs[b])
            inp[i_a, :L_s] = torch.tensor(seqs[b], dtype=torch.long, device=device)
            last_pos.append(L_s - 1)

        with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
            logits_all = model(inp)
        last_logits = logits_all[torch.arange(len(active), device=device), torch.tensor(last_pos, device=device)].cpu().numpy()

        for i_a, b in enumerate(active):
            row_l = last_logits[i_a]
            if rem_ports[b] == 0:
                # Fragment boundary: check if we still have forced prefix anchor fragments
                pf = prefix_frags_per_item[b] if prefix_frags_per_item is not None else None
                if pf is not None and n_frags[b] < len(pf):
                    chosen_tok = FRAG_OFFSET + int(pf[n_frags[b]])
                elif n_frags[b] >= max_frags or (len(seqs[b]) >= max_T - 5):
                    chosen_tok = EOS_TOK
                else:
                    cands = []
                    if n_frags[b] >= 1:
                        cands.append(EOS_TOK)
                    # Multi-fragment chains require n_ports >= 1 once n_frags >= 1
                    rem_space = max_T - len(seqs[b]) - 1
                    for tid in range(len(meta)):
                        dp = n_ports_list[tid]
                        if n_frags[b] >= 1 and dp == 0:
                            continue
                        if dp + 1 <= rem_space:
                            cands.append(FRAG_OFFSET + tid)
                    if not cands:
                        chosen_tok = EOS_TOK
                    else:
                        cl = row_l[cands] / max(temperature, 1e-3)
                        cl -= cl.max()
                        pr = np.exp(cl.astype(np.float64))
                        pr /= pr.sum()
                        chosen_tok = int(rng.choices(cands, weights=pr.tolist(), k=1)[0])

                seqs[b].append(chosen_tok)
                if chosen_tok == EOS_TOK:
                    finished[b] = True
                else:
                    tid = chosen_tok - FRAG_OFFSET
                    dp = n_ports_list[tid]
                    cur_frag_tid[b] = tid
                    cur_slot[b] = 0
                    rem_ports[b] = dp
                    n_frags[b] += 1
                    if dp == 0:
                        seqs[b].append(EOS_TOK)
                        finished[b] = True
            else:
                # Port LINK token selection for `(cur_frag_tid[b], cur_slot[b])`
                tid = cur_frag_tid[b]
                s0 = cur_slot[b]
                bo = borders_list[tid][s0]
                f_idx_cur = n_frags[b] - 1

                cands = []
                # Can close any currently open link with matching bond order from an earlier fragment
                for lk in range(next_fresh_link[b]):
                    if link_uses[b][lk] == 1 and link_bo[b][lk] == bo and link_open_frag[b][lk] != f_idx_cur:
                        cands.append(LINK_OFFSET + lk)
                # Or open the next canonical fresh link
                if next_fresh_link[b] < MAX_LINKS:
                    cands.append(LINK_OFFSET + next_fresh_link[b])

                if not cands:
                    finished[b] = True
                    continue

                cl = row_l[cands] / max(temperature, 1e-3)
                cl -= cl.max()
                pr = np.exp(cl.astype(np.float64))
                pr /= pr.sum()
                chosen_tok = int(rng.choices(cands, weights=pr.tolist(), k=1)[0])
                seqs[b].append(chosen_tok)

                lk = chosen_tok - LINK_OFFSET
                if lk == next_fresh_link[b]:
                    next_fresh_link[b] += 1
                    link_uses[b][lk] = 1
                    link_bo[b][lk] = bo
                    link_open_frag[b][lk] = f_idx_cur
                else:
                    link_uses[b][lk] = 2

                cur_slot[b] += 1
                rem_ports[b] -= 1

    return [decode_safegpt_tokens_to_safe_str(s, meta) for s in seqs]
