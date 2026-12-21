"""First-Principles Chiral-NPE Models & GPU-Batched Samplers for Module 2 Backbone Ablation.

Strictly parameter-matched (~15.4M total params) models on identical 714,866 ChEMBL-35 molecules:
  - `M1` (`Orig-NPE + Single-Stage Graph DiT`, ~15.33M):
      `ChiralGraphDiTSingleStage(enable_slot_head=False)` jointly denoising `(X, E, pos)`.
  - `M2` (`Chiral-NPE + Single-Stage Graph DiT`, ~15.55M):
      `ChiralGraphDiTSingleStage(enable_slot_head=True)` jointly denoising `(X, E, pos, slot)`.
  - `M3` (`Chiral-NPE + Two-Stage Motif-Set DiT + Conditional Chiral Edge DiT`, ~15.66M):
      Stage 1 `MaskedSetDiffusion` (11.22M, zero positional encoding) on `Chiral-NPE` 3,000-motif sets `X_0`
      + Stage 2 `PermEquivariantChiralEdgeGraphDiT` (4.44M) denoising `(E, pos, slot) | X_0`.
  - `M4` (`Port-NPE + Two-Stage Motif-Set DiT + Bijective Port Pointer`, 15.43M):
      Evaluated side-by-side in `run_module2_backbone_ablation_h100.py` using `models.py`.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem

from ablation_models import (
    EquivariantNodeEdgeDiTBlock,
    GraphDiTBlock,
    SinusoidalTimestepEmbedder,
    _modulate,
    cosine_alpha_bar_schedule,
    fast_categorical_sample,
)
from codec_chiral_npe import NUM_BT_CLASSES, NUM_POS_CLASSES, NUM_SLOT_CLASSES, ChiralNPECodec


def precompute_motif_atom_free_valence(codec: ChiralNPECodec, max_pos: int = 64) -> np.ndarray:
    """Return `(3000, max_pos)` int32 table of maximum available external bond order sum per `(vid, amap)`."""
    ptable = Chem.GetPeriodicTable()
    free_val = np.zeros((len(codec.cached_mols), max_pos), dtype=np.int32)
    for vid, vm in enumerate(codec.cached_mols):
        amaps = codec.idx_to_amaps[vid]
        for li, atom in enumerate(vm.GetAtoms()):
            am = amaps[li]
            if am < 0 or am >= max_pos:
                continue
            z = atom.GetAtomicNum()
            fc = atom.GetFormalCharge()
            cur_bo = int(round(sum(b.GetBondTypeAsDouble() for b in atom.GetBonds())))
            # Allowed maximum valence list from RDKit periodic table (accounting for common charged states)
            val_list = list(ptable.GetValenceList(z))
            max_v = max(val_list) if val_list else 4
            if z == 6:
                max_v = 4 - abs(fc)
            elif z == 7:
                max_v = 4 if fc >= 0 else 2
            elif z == 8:
                max_v = 3 if fc > 0 else (1 if fc < 0 else 2)
            elif z in (9, 17, 35, 53):
                max_v = 0 if fc != 0 else 1
            free_val[vid, am] = max(0, int(max_v) - cur_bo)
    return free_val


class ChiralFactorizedMarginalDiffusion(nn.Module):
    """Exact rank-1 marginal discrete diffusion over `(X, E, pos, slot)`."""

    def __init__(
        self,
        x_marg: np.ndarray,
        e_marg: np.ndarray,
        pos_marg: np.ndarray,
        slot_marg: np.ndarray,
        timesteps: int = 500,
    ):
        super().__init__()
        self.T = int(timesteps)
        self.Dx = int(len(x_marg))
        self.De = int(len(e_marg))
        self.Dpos = int(len(pos_marg))
        self.Dslot = int(len(slot_marg))

        betas, alpha_bars = cosine_alpha_bar_schedule(self.T)
        self.register_buffer("betas", torch.from_numpy(betas))
        self.register_buffer("alpha_bars", torch.from_numpy(alpha_bars))

        for name, arr in (("x_marg", x_marg), ("e_marg", e_marg), ("pos_marg", pos_marg), ("slot_marg", slot_marg)):
            m = np.maximum(arr.astype(np.float64), 1e-8)
            self.register_buffer(name, torch.from_numpy((m / m.sum()).astype(np.float32)))

    @staticmethod
    def apply_graph_mask(
        X: torch.Tensor,
        E: torch.Tensor,
        P: torch.Tensor,
        S: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xm = node_mask.unsqueeze(-1).float()
        N = node_mask.size(1)
        off_diag = ~torch.eye(N, dtype=torch.bool, device=node_mask.device).unsqueeze(0)
        em = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off_diag).unsqueeze(-1).float()
        return X * xm, E * em, P * em, S * em

    @torch.no_grad()
    def sample_forward_noisy(
        self,
        X0_ids: torch.Tensor,       # (B, N)
        E0_ids: torch.Tensor,       # (B, N, N) in 0..De-1
        pos0_ids: torch.Tensor,     # (B, N, N) in 0..Dpos-1
        slot0_ids: torch.Tensor,    # (B, N, N) in 0..Dslot-1
        node_mask: torch.Tensor,    # (B, N) bool
        t_int: torch.Tensor,        # (B,) in 1..T
        noise_X: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N = X0_ids.shape
        ab = self.alpha_bars[t_int]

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

        diag = torch.eye(N, dtype=torch.bool, device=X0_ids.device).unsqueeze(0)

        P0_oh = F.one_hot(pos0_ids.clamp(0, self.Dpos - 1), num_classes=self.Dpos).float()
        pP = ab_e * P0_oh + (1.0 - ab_e) * self.pos_marg.view(1, 1, 1, -1)
        sP = fast_categorical_sample(pP.reshape(B * N * N, self.Dpos)).reshape(B, N, N).masked_fill(diag, 0)
        Pt = F.one_hot(sP, num_classes=self.Dpos).float()

        S0_oh = F.one_hot(slot0_ids.clamp(0, self.Dslot - 1), num_classes=self.Dslot).float()
        pS = ab_e * S0_oh + (1.0 - ab_e) * self.slot_marg.view(1, 1, 1, -1)
        sS = fast_categorical_sample(pS.reshape(B * N * N, self.Dslot)).reshape(B, N, N).masked_fill(diag, 0)
        St = F.one_hot(sS, num_classes=self.Dslot).float()

        return self.apply_graph_mask(Xt, Et, Pt, St, node_mask)

    @staticmethod
    def posterior_step_var(
        Zt_oh: torch.Tensor,
        pred_Z0_prob: torch.Tensor,
        marg: torch.Tensor,
        alpha_s: float,
        alpha_t: float,
    ) -> torch.Tensor:
        a_ts = min(1.0, max(1e-6, alpha_t / max(alpha_s, 1e-7)))
        b_eff = 1.0 - a_ts
        m_view = marg.view(*([1] * (Zt_oh.ndim - 1)), -1)
        m_at_zt = (Zt_oh * m_view).sum(dim=-1, keepdim=True)
        left = (1.0 - b_eff) * Zt_oh + b_eff * m_at_zt
        right = alpha_s * pred_Z0_prob + (1.0 - alpha_s) * m_view
        unnorm = left * right
        s = unnorm.sum(dim=-1, keepdim=True)
        unnorm = torch.where(s <= 1e-12, m_view.expand_as(unnorm), unnorm)
        return unnorm / unnorm.sum(dim=-1, keepdim=True)


def compute_chiral_demodiff_loss(
    logits_X: torch.Tensor | None,
    logits_E: torch.Tensor,
    logits_pos: torch.Tensor,
    logits_slot: torch.Tensor | None,
    X0_ids: torch.Tensor,
    E0_ids: torch.Tensor,
    pos0_ids: torch.Tensor,
    slot0_ids: torch.Tensor,
    node_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact DemoDiff Eq. (4) extended with stereochemical half-edge slot loss on active edges (`E0 > 0`)."""
    N = X0_ids.size(1)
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
        if logits_slot is not None:
            loss_slot = F.cross_entropy(logits_slot[attach_mask].float(), slot0_ids[attach_mask])
        else:
            loss_slot = torch.zeros((), device=node_mask.device, dtype=torch.float32)
    else:
        loss_pos = torch.zeros((), device=node_mask.device, dtype=torch.float32)
        loss_slot = torch.zeros((), device=node_mask.device, dtype=torch.float32)

    tot = loss_X + loss_E + loss_pos + loss_slot
    return tot, {
        "loss_total": float(tot.detach().item()),
        "loss_X": float(loss_X.detach().item()),
        "loss_E": float(loss_E.detach().item()),
        "loss_pos": float(loss_pos.detach().item()),
        "loss_slot": float(loss_slot.detach().item()),
    }


class ChiralGraphDiTSingleStage(nn.Module):
    """Models M1 (`enable_slot_head=False`) and M2 (`enable_slot_head=True`): Single-Stage Graph DiT (~15.4M)."""

    def __init__(
        self,
        max_n_nodes: int = 32,
        hidden_size: int = 320,
        depth: int = 7,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        X_dim: int = 3000,
        E_dim: int = NUM_BT_CLASSES,
        pos_dim: int = NUM_POS_CLASSES,
        slot_dim: int = NUM_SLOT_CLASSES,
        enable_slot_head: bool = True,
    ):
        super().__init__()
        self.max_n_nodes = max_n_nodes
        self.hidden_size = hidden_size
        self.X_dim = X_dim
        self.E_dim = E_dim
        self.pos_dim = pos_dim
        self.slot_dim = slot_dim
        self.enable_slot_head = bool(enable_slot_head)

        self.E_total_dim = max_n_nodes * E_dim
        self.pos_total_dim = max_n_nodes * pos_dim
        self.slot_total_dim = max_n_nodes * slot_dim

        half = hidden_size // 2
        self.half = half
        self.atom_embedder = nn.Linear(X_dim, half, bias=False)
        self.bond_embedder = nn.Linear(self.E_total_dim, half, bias=False)
        self.pos_embedder = nn.Linear(self.pos_total_dim, half, bias=False)
        if self.enable_slot_head:
            self.slot_embedder = nn.Linear(self.slot_total_dim, half, bias=False)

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
        if self.enable_slot_head:
            self.linear_slot = nn.Linear(half, self.slot_total_dim, bias=False)

    def forward(
        self,
        X_in: torch.Tensor,
        E_in: torch.Tensor,
        pos_in: torch.Tensor,
        slot_in: torch.Tensor,
        node_mask: torch.Tensor,
        t_float: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        B, N, _ = X_in.shape
        e_flat = E_in.reshape(B, N, N * self.E_dim)
        p_flat = pos_in.reshape(B, N, N * self.pos_dim)

        x_a = self.atom_embedder(X_in)
        x_edge = (
            F.linear(e_flat, self.bond_embedder.weight[:, :N * self.E_dim])
            + F.linear(p_flat, self.pos_embedder.weight[:, :N * self.pos_dim])
        )
        if self.enable_slot_head:
            s_flat = slot_in.reshape(B, N, N * self.slot_dim)
            x_edge = x_edge + F.linear(s_flat, self.slot_embedder.weight[:, :N * self.slot_dim])
        x = torch.cat([x_a, x_edge], dim=-1)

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
        E_out = 0.5 * (E_out + E_out.transpose(1, 2))
        pos_out = F.linear(b_hid, self.linear_pos.weight[:N * self.pos_dim, :]).reshape(B, N, N, self.pos_dim).float()
        if self.enable_slot_head:
            slot_out = F.linear(b_hid, self.linear_slot.weight[:N * self.slot_dim, :]).reshape(B, N, N, self.slot_dim).float()
        else:
            slot_out = None
        return X_out, E_out, pos_out, slot_out


class PermEquivariantChiralEdgeGraphDiT(nn.Module):
    """Model M3-Stage2: Strictly permutation-equivariant conditional Graph-DiT predicting `(E_0, pos_0, slot_0) | X_0`."""

    def __init__(
        self,
        vocab_size: int = 3000,
        d_node: int = 208,
        d_edge: int = 64,
        n_layers: int = 5,
        nhead: int = 8,
        E_dim: int = NUM_BT_CLASSES,
        pos_dim: int = NUM_POS_CLASSES,
        slot_dim: int = NUM_SLOT_CLASSES,
        static_node_feats: np.ndarray | None = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_node = d_node
        self.d_edge = d_edge
        self.E_dim = E_dim
        self.pos_dim = pos_dim
        self.slot_dim = slot_dim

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

        self.edge_in = nn.Linear(E_dim + pos_dim + slot_dim, d_edge)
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
        self.node_pos_ctx = nn.Linear(d_node, d_node // 2)
        self.pos_head = nn.Sequential(
            nn.Linear(d_edge + d_node // 2, d_edge * 2),
            nn.GELU(),
            nn.Linear(d_edge * 2, pos_dim),
        )
        self.slot_head = nn.Sequential(
            nn.Linear(d_edge + d_node // 2, d_edge * 2),
            nn.GELU(),
            nn.Linear(d_edge * 2, slot_dim),
        )

    def forward(
        self,
        X0_ids: torch.Tensor,
        Et_in: torch.Tensor,
        Pt_in: torch.Tensor,
        St_in: torch.Tensor,
        inst_noise: torch.Tensor,
        node_mask: torch.Tensor,
        t_float: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N = X0_ids.shape
        off_diag = ~torch.eye(N, dtype=torch.bool, device=X0_ids.device).unsqueeze(0)
        pair_mask = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off_diag).unsqueeze(-1).float()

        h = self.node_emb(X0_ids)
        h = (
            h
            + self.static_proj(self.static_node_feats[X0_ids].to(h.dtype))
            + self.inst_proj(inst_noise.to(h.dtype))
        ) * node_mask.unsqueeze(-1).to(h.dtype)

        e = self.edge_in(torch.cat([Et_in, Pt_in, St_in], dim=-1).to(h.dtype)) * pair_mask.to(h.dtype)
        lens = node_mask.sum(dim=-1).clamp(0, 63)
        c = (self.t_embedder(t_float) + self.len_emb(lens)).unsqueeze(1)

        for blk in self.blocks:
            h, e = blk(h, e, c, node_mask, pair_mask)

        en = self.e_out_norm(e)
        e_sym = 0.5 * (en + en.transpose(1, 2))
        E_out = self.bond_head(e_sym).float()

        h_src = self.node_pos_ctx(h).unsqueeze(2).expand(B, N, N, -1)
        ep_in = torch.cat([en, h_src], dim=-1)
        pos_out = self.pos_head(ep_in).float()
        slot_out = self.slot_head(ep_in).float()
        return E_out, pos_out, slot_out


def _bond_order_of_bt_cls(bt_cls: int) -> int:
    # bt_cls in 1..5 -> bt_code in 0..4: `0=SINGLE(1), 1=DOUBLE(2), 2=TRIPLE(3), 3=DOUBLE_CIS(2), 4=DOUBLE_TRANS(2)`
    if bt_cls == 1:
        return 1
    if bt_cls == 3:
        return 3
    return 2


@torch.no_grad()
def sample_chiral_graphdit_batch(
    diff: ChiralFactorizedMarginalDiffusion,
    lengths: list[int],
    node_atom_counts: np.ndarray,
    free_valence_table: np.ndarray,
    device: torch.device,
    sample_steps: int = 50,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    single_stage_model: ChiralGraphDiTSingleStage | None = None,
    two_stage_x0_per_item: list[list[int]] | None = None,
    two_stage_edge_model: PermEquivariantChiralEdgeGraphDiT | None = None,
    fixed_subgraphs: list[dict[str, Any]] | None = None,
) -> tuple[list[tuple[list[int], list[tuple[int, int, int, int, int, int, int]]]], list[tuple[list[int], list[tuple[int, int, int, int, int, int, int]]]]]:
    """Batched GPU reverse-diffusion sampler returning `(raw_graphs, valence_projected_graphs)`.

    Each graph is `(node_types, edges_7tuple)` directly consumable by `ChiralNPECodec.decode_to_tuple`.
    `fixed_subgraphs[b]` (optional): `{"node_types": [...], "edges": [(i, j, bt_code, pi, pj, si, sj), ...]}`
    locks the anchor motif nodes `0..k-1` AND their internal anchor-to-anchor edges (`0 <= i < j < k`).
    """
    is_two_stage = (two_stage_edge_model is not None) and (two_stage_x0_per_item is not None)
    enable_slot = True if is_two_stage else bool(single_stage_model.enable_slot_head)
    B = len(lengths)
    if B == 0:
        return [], []
    N = max(1, min(32, max(lengths)))
    arange = torch.arange(N, device=device).unsqueeze(0).expand(B, -1)
    len_t = torch.tensor([min(32, max(1, L)) for L in lengths], device=device, dtype=torch.long)
    node_mask = arange < len_t.unsqueeze(1)
    diag = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)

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

    init_P = fast_categorical_sample(diff.pos_marg.unsqueeze(0).expand(B * N * N, -1)).reshape(B, N, N).masked_fill(diag, 0)
    P_cur = F.one_hot(init_P, num_classes=diff.Dpos).float()

    if enable_slot:
        init_S = fast_categorical_sample(diff.slot_marg.unsqueeze(0).expand(B * N * N, -1)).reshape(B, N, N).masked_fill(diag, 0)
    else:
        init_S = torch.zeros((B, N, N), dtype=torch.long, device=device)
    S_cur = F.one_hot(init_S, num_classes=diff.Dslot).float()

    X_cur, E_cur, P_cur, S_cur = diff.apply_graph_mask(X_cur, E_cur, P_cur, S_cur, node_mask)

    # Optional RePaint anchor subgraph constraint (`nodes 0..k-1` and `edges` inside `0..k-1`)
    has_fixed_nodes = False
    has_fixed_edges = False
    if fixed_subgraphs is not None:
        known_node_mask = torch.zeros((B, N), dtype=torch.bool, device=device)
        known_node_ids = torch.zeros((B, N), dtype=torch.long, device=device)
        known_edge_mask = torch.zeros((B, N, N), dtype=torch.bool, device=device)
        known_E_ids = torch.zeros((B, N, N), dtype=torch.long, device=device)
        known_P_ids = torch.zeros((B, N, N), dtype=torch.long, device=device)
        known_S_ids = torch.zeros((B, N, N), dtype=torch.long, device=device)

        for b, fsub in enumerate(fixed_subgraphs):
            if not fsub:
                continue
            fnodes = fsub.get("node_types", [])
            Lb = int(len_t[b].item())
            k = min(len(fnodes), Lb)
            if k > 0:
                has_fixed_nodes = True
                known_node_mask[b, :k] = True
                known_node_ids[b, :k] = torch.tensor(fnodes[:k], dtype=torch.long, device=device)
            if k >= 2 and fsub.get("lock_internal_edges", True):
                has_fixed_edges = True
                for ui in range(k):
                    for vj in range(k):
                        if ui != vj:
                            known_edge_mask[b, ui, vj] = True
                for (ui, vj, bt_code, pi, pj, si, sj) in fsub.get("edges", []):
                    if 0 <= ui < k and 0 <= vj < k and ui != vj:
                        bt_cls = min(diff.De - 1, int(bt_code) + 1)
                        known_E_ids[b, ui, vj] = bt_cls
                        known_E_ids[b, vj, ui] = bt_cls
                        known_P_ids[b, ui, vj] = min(diff.Dpos - 1, int(pi) + 1)
                        known_P_ids[b, vj, ui] = min(diff.Dpos - 1, int(pj) + 1)
                        if enable_slot:
                            known_S_ids[b, ui, vj] = min(diff.Dslot - 1, int(si))
                            known_S_ids[b, vj, ui] = min(diff.Dslot - 1, int(sj))

        if has_fixed_nodes:
            X_known_oh = F.one_hot(known_node_ids, num_classes=diff.Dx).float()
        if has_fixed_edges:
            E_known_oh = F.one_hot(known_E_ids, num_classes=diff.De).float()
            P_known_oh = F.one_hot(known_P_ids, num_classes=diff.Dpos).float()
            S_known_oh = F.one_hot(known_S_ids, num_classes=diff.Dslot).float()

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
                rE, rP, rS = two_stage_edge_model(X0_ids, E_cur, P_cur, S_cur, inst_t, node_mask, t_vec)
                rX = None
            else:
                rX, rE, rP, rS = single_stage_model(X_cur, E_cur, P_cur, S_cur, node_mask, t_vec)

        if s_i == 0:
            if not is_two_stage:
                pred_X = F.softmax(rX, dim=-1)
                if has_fixed_nodes:
                    pred_X = torch.where(known_node_mask.unsqueeze(-1), X_known_oh, pred_X)
                X_idx = pred_X.argmax(dim=-1)
            else:
                X_idx = X0_ids

            E_probs = F.softmax(rE, dim=-1)
            if has_fixed_edges:
                E_probs = torch.where(known_edge_mask.unsqueeze(-1), E_known_oh, E_probs)
            E_idx_raw = E_probs.argmax(dim=-1)
            E_idx_raw = torch.triu(E_idx_raw, diagonal=1)
            E_idx_raw = E_idx_raw + E_idx_raw.transpose(1, 2)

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
            if has_fixed_edges:
                P_idx_raw = torch.where(known_edge_mask, known_P_ids, P_logits.argmax(dim=-1))
            else:
                P_idx_raw = P_logits.argmax(dim=-1)

            if enable_slot and rS is not None:
                S_idx_raw = rS.argmax(dim=-1)
                if has_fixed_edges:
                    S_idx_raw = torch.where(known_edge_mask, known_S_ids, S_idx_raw)
            else:
                S_idx_raw = torch.zeros_like(E_idx_raw)
            break

        if not is_two_stage:
            pX0 = F.softmax(rX, dim=-1)
            post_X = diff.posterior_step_var(X_cur, pX0, diff.x_marg, alpha_s, alpha_t)
            sX = fast_categorical_sample(post_X.reshape(B * N, diff.Dx)).reshape(B, N)
            X_cur = F.one_hot(sX, num_classes=diff.Dx).float()
            if has_fixed_nodes:
                if idx_step <= clean_lock_idx:
                    X_cur = torch.where(known_node_mask.unsqueeze(-1), X_known_oh, X_cur)
                else:
                    p_kn = alpha_s * X_known_oh + (1.0 - alpha_s) * diff.x_marg.view(1, 1, -1)
                    s_kn = fast_categorical_sample(p_kn.reshape(B * N, diff.Dx)).reshape(B, N)
                    X_cur = torch.where(known_node_mask.unsqueeze(-1), F.one_hot(s_kn, num_classes=diff.Dx).float(), X_cur)

        pE0 = F.softmax(rE, dim=-1)
        post_E = diff.posterior_step_var(E_cur, pE0, diff.e_marg, alpha_s, alpha_t)
        sE = fast_categorical_sample(post_E.reshape(B * N * N, diff.De)).reshape(B, N, N)
        sE = torch.triu(sE, diagonal=1)
        sE = sE + sE.transpose(1, 2)
        E_cur = F.one_hot(sE, num_classes=diff.De).float()

        pP0 = F.softmax(rP, dim=-1)
        post_P = diff.posterior_step_var(P_cur, pP0, diff.pos_marg, alpha_s, alpha_t)
        sP = fast_categorical_sample(post_P.reshape(B * N * N, diff.Dpos)).reshape(B, N, N).masked_fill(diag, 0)
        P_cur = F.one_hot(sP, num_classes=diff.Dpos).float()

        if enable_slot and rS is not None:
            pS0 = F.softmax(rS, dim=-1)
            post_S = diff.posterior_step_var(S_cur, pS0, diff.slot_marg, alpha_s, alpha_t)
            sS = fast_categorical_sample(post_S.reshape(B * N * N, diff.Dslot)).reshape(B, N, N).masked_fill(diag, 0)
            S_cur = F.one_hot(sS, num_classes=diff.Dslot).float()

        if has_fixed_edges:
            if idx_step <= clean_lock_idx:
                E_cur = torch.where(known_edge_mask.unsqueeze(-1), E_known_oh, E_cur)
                P_cur = torch.where(known_edge_mask.unsqueeze(-1), P_known_oh, P_cur)
                if enable_slot:
                    S_cur = torch.where(known_edge_mask.unsqueeze(-1), S_known_oh, S_cur)
            else:
                p_ke = alpha_s * E_known_oh + (1.0 - alpha_s) * diff.e_marg.view(1, 1, 1, -1)
                s_ke = fast_categorical_sample(p_ke.reshape(B * N * N, diff.De)).reshape(B, N, N)
                s_ke = torch.triu(s_ke, diagonal=1)
                s_ke = s_ke + s_ke.transpose(1, 2)
                E_cur = torch.where(known_edge_mask.unsqueeze(-1), F.one_hot(s_ke, num_classes=diff.De).float(), E_cur)

        X_cur, E_cur, P_cur, S_cur = diff.apply_graph_mask(X_cur, E_cur, P_cur, S_cur, node_mask)

    X_np = X_idx.cpu().numpy()
    E_np = E_idx_raw.cpu().numpy()
    E_nonnull_prob = (1.0 - E_probs[:, :, :, 0]).cpu().numpy()
    P_np = (P_idx_raw - 1).clamp(min=0).cpu().numpy()
    S_np = S_idx_raw.cpu().numpy()
    L_np = len_t.cpu().numpy()

    raw_graphs = []
    val_graphs = []
    for b in range(B):
        Lb = int(L_np[b])
        nodes_b = [int(X_np[b, i]) for i in range(Lb)]
        cand_edges = []
        for i in range(Lb):
            for j in range(i + 1, Lb):
                e_cls = int(E_np[b, i, j])
                if e_cls > 0:
                    bt_code = e_cls - 1
                    pi = int(P_np[b, i, j])
                    pj = int(P_np[b, j, i])
                    si = int(S_np[b, i, j]) if enable_slot else 0
                    sj = int(S_np[b, j, i]) if enable_slot else 0
                    conf = float(E_nonnull_prob[b, i, j])
                    is_locked = bool(has_fixed_edges and known_edge_mask[b, i, j].item())
                    cand_edges.append((is_locked, conf, i, j, bt_code, pi, pj, si, sj))

        raw_edges = [(i, j, bt, pi, pj, si, sj) for (_lk, _cf, i, j, bt, pi, pj, si, sj) in cand_edges]
        raw_graphs.append((nodes_b, raw_edges))

        # Valence-projected edges: respect per-atom open valence budget in descending edge confidence order
        rem_val = {}
        for i_n, vid in enumerate(nodes_b):
            ac = int(node_atom_counts[vid])
            for am in range(min(ac, free_valence_table.shape[1])):
                rem_val[(i_n, am)] = int(free_valence_table[vid, am])

        # Adjust remaining valence if a half-edge explicitly carries formal charge (+1 on N/O adds 1, -1 on O/N subtracts 1)
        cand_sorted = sorted(cand_edges, key=lambda x: (1 if x[0] else 0, x[1]), reverse=True)
        val_edges = []
        for (is_lk, _cf, i, j, bt_code, pi, pj, si, sj) in cand_sorted:
            bo = _bond_order_of_bt_cls(bt_code + 1)
            ci, _ = divmod(si, 7)
            cj, _ = divmod(sj, 7)
            adj_i = 1 if ci == 2 else (-1 if ci == 1 else 0)
            adj_j = 1 if cj == 2 else (-1 if cj == 1 else 0)
            avail_i = rem_val.get((i, pi), 0) + adj_i
            avail_j = rem_val.get((j, pj), 0) + adj_j
            if is_lk or (avail_i >= bo and avail_j >= bo):
                val_edges.append((i, j, bt_code, pi, pj, si, sj))
                rem_val[(i, pi)] = max(0, avail_i - bo)
                rem_val[(j, pj)] = max(0, avail_j - bo)
        val_graphs.append((nodes_b, val_edges))

    return raw_graphs, val_graphs
