"""GPU/AMP-ready Permutation-Invariant Models & Constrained Samplers (`++1` SAFE).

Contains:
1. `extract_template_port_metadata`: intrinsic chemical port features for the <= 3,000 Kekule templates.
2. `PortPointerAssembler` (Model 2): zero-positional-encoding symmetric bilinear pointer network with
   2D graph-state relation bias, exact valence + no-duplicate-atom-bond + spanning-tree-first masking.
3. `MaskedSetDiffusion` (Model 1): zero-positional-encoding exchangeable set diffusion model with
   exact port-parity and Havel-Hakimi tree-degree constrained decoding.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem

from codec_ported_safe import assemble_safe_plusplus

ATOM_TYPES = [6, 7, 8, 9, 15, 16, 17, 35, 53]
BOND_ORDER_MAP = {1: 0, 2: 1, 3: 2}  # Pure Kekule: 1=SINGLE, 2=DOUBLE, 3=TRIPLE

MODEL_PRESETS = {
    "small": {"m1_d": 160, "m1_layers": 4, "m1_heads": 4, "m2_d": 128, "m2_layers": 3, "m2_heads": 4},
    "base":  {"m1_d": 384, "m1_layers": 6, "m1_heads": 8, "m2_d": 256, "m2_layers": 5, "m2_heads": 8},
    "large": {"m1_d": 512, "m1_layers": 8, "m1_heads": 8, "m2_d": 384, "m2_layers": 6, "m2_heads": 8},
    "xl":    {"m1_d": 768, "m1_layers": 10, "m1_heads": 12, "m2_d": 512, "m2_layers": 8, "m2_heads": 8},
    "xxl":   {"m1_d": 1024, "m1_layers": 14, "m1_heads": 16, "m2_d": 640, "m2_layers": 10, "m2_heads": 10},
}


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def get_amp_dtype(device: torch.device, use_amp: bool):
    if not use_amp or device.type != "cuda":
        return False, torch.float32
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def extract_template_port_metadata(vocab_json: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract purely intrinsic port-atom chemical descriptors for every template in `vocab_3k.json`."""
    meta = []
    for entry in vocab_json:
        tsmi = entry["template_smiles"]
        borders = tuple(entry["port_bond_orders"])
        n_heavy = int(entry["n_heavy_atoms"])
        m = Chem.MolFromSmiles(tsmi, sanitize=False)
        if m is not None:
            m.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(m)
        n_rings = m.GetRingInfo().NumRings() if m else 0
        ports_info = []
        if m is not None and len(borders) > 0:
            slot_to_dummy = {}
            for a in m.GetAtoms():
                if a.GetAtomicNum() == 0 and a.GetAtomMapNum() > 0:
                    slot_to_dummy[a.GetAtomMapNum() - 1] = a.GetIdx()
            for s0 in range(len(borders)):
                didx = slot_to_dummy[s0]
                da = m.GetAtomWithIdx(didx)
                bnd = da.GetBonds()[0]
                nbr = m.GetAtomWithIdx(bnd.GetOtherAtomIdx(didx))
                z = nbr.GetAtomicNum()
                z_idx = ATOM_TYPES.index(z) if z in ATOM_TYPES else len(ATOM_TYPES)
                hyb_map = {
                    Chem.HybridizationType.SP: 0,
                    Chem.HybridizationType.SP2: 1,
                    Chem.HybridizationType.SP3: 2,
                }
                hyb = hyb_map.get(nbr.GetHybridization(), 3)
                has_pi = int(any(b2.GetBondTypeAsDouble() >= 2.0 for b2 in nbr.GetBonds()))
                in_ring = int(nbr.IsInRing())
                deg = min(nbr.GetTotalDegree(), 5)
                chg = max(-1, min(1, nbr.GetFormalCharge())) + 1
                bk = BOND_ORDER_MAP.get(borders[s0], 0)
                has_exo_het_dbl = int(any(
                    b2.GetBondTypeAsDouble() == 2.0 and m.GetAtomWithIdx(b2.GetOtherAtomIdx(nbr.GetIdx())).GetAtomicNum() in (7, 8, 16)
                    for b2 in nbr.GetBonds() if b2.GetOtherAtomIdx(nbr.GetIdx()) != didx
                ))
                ports_info.append((z_idx, hyb, has_pi, in_ring, deg, chg, bk, min(s0, 15), has_exo_het_dbl, nbr.GetIdx()))
        meta.append({
            "tsmi": tsmi,
            "borders": borders,
            "n_heavy": n_heavy,
            "n_rings": min(n_rings, 8),
            "n_ports": len(borders),
            "ports": ports_info,
        })
    return meta


class PermEquivariantPortLayer(nn.Module):
    """Transformer block with ZERO positional encoding and 2D symmetric graph-state relation bias."""
    def __init__(self, d_model: int = 256, nhead: int = 8, n_rel: int = 7, dropout: float = 0.05):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.d_head = d_model // nhead
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.rel_bias = nn.Embedding(n_rel, nhead)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
        )

    def forward(self, x: torch.Tensor, rel_mat: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        B, P, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, P, 3, self.nhead, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        logits = logits + self.rel_bias(rel_mat).permute(0, 3, 1, 2)
        logits = logits.masked_fill(~pad_mask[:, None, None, :], -1e4)
        attn = torch.softmax(logits.float(), dim=-1).to(v.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, P, D)
        x = x + self.drop(self.proj(out))
        x = x + self.drop(self.ffn(self.norm2(x)))
        x = x * pad_mask.unsqueeze(-1).to(x.dtype)
        return x


class PortPointerAssembler(nn.Module):
    """Model 2: Strictly permutation-equivariant port-pairing pointer network."""
    def __init__(self, vocab_size: int = 3000, d_model: int = 256, n_layers: int = 5, nhead: int = 8, dropout: float = 0.05):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.nhead = nhead

        self.frag_emb = nn.Embedding(vocab_size, d_model)
        self.z_emb = nn.Embedding(len(ATOM_TYPES) + 1, 32)
        self.hyb_emb = nn.Embedding(4, 16)
        self.bk_emb = nn.Embedding(4, 16)
        self.slot_emb = nn.Embedding(16, 16)
        self.feat_proj = nn.Linear(32 + 16 + 16 + 16 + 7, d_model)
        self.matched_emb = nn.Embedding(2, d_model)
        self.inst_proj = nn.Linear(8, d_model, bias=False)

        self.layers = nn.ModuleList([
            PermEquivariantPortLayer(d_model=d_model, nhead=nhead, n_rel=7, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.norm_out = nn.LayerNorm(d_model)
        self.score_q = nn.Linear(d_model, d_model)
        self.score_k = nn.Linear(d_model, d_model)
        self.pair_rel_score = nn.Embedding(7, 1)

    def forward(self, frag_ids, port_feats, matched_flag, inst_noise, rel_mat, pad_mask):
        z_e = self.z_emb(port_feats[:, :, 0])
        h_e = self.hyb_emb(port_feats[:, :, 1])
        b_e = self.bk_emb(port_feats[:, :, 6])
        s_e = self.slot_emb(port_feats[:, :, 7])
        nums = torch.stack([
            port_feats[:, :, 2].float(),
            port_feats[:, :, 3].float(),
            port_feats[:, :, 4].float() / 4.0,
            (port_feats[:, :, 5].float() - 1.0),
            port_feats[:, :, 8].float(),
            (rel_mat == 1).sum(dim=-1).float() / 4.0,
            (rel_mat == 4).sum(dim=-1).float(),
        ], dim=-1).to(z_e.dtype)
        local_h = self.feat_proj(torch.cat([z_e, h_e, b_e, s_e, nums], dim=-1))
        x = self.frag_emb(frag_ids) + local_h + self.matched_emb(matched_flag) + self.inst_proj(inst_noise.to(z_e.dtype))
        x = x * pad_mask.unsqueeze(-1).to(x.dtype)

        for layer in self.layers:
            x = layer(x, rel_mat, pad_mask)
        x = self.norm_out(x)
        q = self.score_q(x).float()
        k = self.score_k(x).float()
        scores = (torch.matmul(q, k.transpose(-2, -1)) + torch.matmul(k, q.transpose(-2, -1))) / (2.0 * math.sqrt(q.shape[-1]))
        scores = scores + self.pair_rel_score(rel_mat).squeeze(-1).float()
        return scores


class PermEquivariantSetLayer(nn.Module):
    """Set-Transformer block with ZERO positional encoding, QK-LayerNorm, and float32 softmax (bf16-safe)."""
    def __init__(self, d_model: int = 384, nhead: int = 8, dropout: float = 0.05):
        super().__init__()
        self.d_model = d_model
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
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
        )

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.nhead, self.d_head)
        q = self.q_norm(qkv[:, :, 0]).transpose(1, 2)
        k = self.k_norm(qkv[:, :, 1]).transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        logits = logits.masked_fill(~pad_mask[:, None, None, :], -1e4)
        attn = torch.softmax(logits.float(), dim=-1).to(v.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop(self.proj(out))
        x = x + self.drop(self.ffn(self.norm2(x)))
        x = x * pad_mask.unsqueeze(-1).to(x.dtype)
        return x


class MaskedSetDiffusion(nn.Module):
    """Model 1: Strictly permutation-equivariant Masked Set Diffusion (ZERO positional encoding, bf16-stable)."""
    def __init__(
        self,
        vocab_size: int = 3000,
        d_model: int = 384,
        nhead: int = 8,
        n_layers: int = 6,
        dropout: float = 0.05,
        static_frag_feats: np.ndarray | None = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.mask_id = vocab_size
        self.d_model = d_model
        self.nhead = nhead
        self.n_layers = n_layers

        self.tok_emb = nn.Embedding(vocab_size + 1, d_model)
        self.len_emb = nn.Embedding(64, d_model)
        self.step_emb = nn.Linear(1, d_model)
        self.noise_proj = nn.Linear(8, d_model, bias=False)
        self.static_proj = nn.Linear(6, d_model)

        if static_frag_feats is None:
            init_sf = torch.zeros((vocab_size + 1, 6), dtype=torch.float32)
        else:
            assert static_frag_feats.shape == (vocab_size + 1, 6)
            init_sf = torch.from_numpy(static_frag_feats.astype(np.float32))
        self.register_buffer("static_frag_feats", init_sf)

        self.layers = nn.ModuleList([
            PermEquivariantSetLayer(d_model=d_model, nhead=nhead, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x_ids: torch.Tensor, pad_mask: torch.Tensor, mask_ratio: torch.Tensor, slot_noise: torch.Tensor) -> torch.Tensor:
        lengths = pad_mask.sum(dim=-1).clamp(max=63)
        t_emb = self.tok_emb(x_ids)
        sf = self.static_frag_feats[x_ids].to(t_emb.dtype)
        h = (
            t_emb
            + self.static_proj(sf)
            + self.len_emb(lengths).unsqueeze(1)
            + self.step_emb(mask_ratio.to(t_emb.dtype)).unsqueeze(1)
            + self.noise_proj(slot_noise.to(t_emb.dtype))
        )
        h = h * pad_mask.unsqueeze(-1).to(h.dtype)
        for layer in self.layers:
            h = layer(h, pad_mask)
        return self.head(self.norm(h)).float()


def compute_state_and_valid_mask(n_frags: int, port_frag: list[int], port_bk: list[int], known_pairs: list[tuple[int, int]], port_atom_id=None):
    """Compute order-invariant 2D relation matrix R(u,v) and exact chemical validity mask for next `++1` step."""
    P = len(port_frag)
    parent = list(range(n_frags))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    matched = [0] * P
    paired_set = set()
    bonded_atoms = set()
    atom_adj: dict[tuple[int, int], list[tuple[tuple[int, int], int]]] = {}
    for u, v in known_pairs:
        matched[u] = 1
        matched[v] = 1
        paired_set.add((u, v))
        paired_set.add((v, u))
        union(port_frag[u], port_frag[v])
        if port_atom_id is not None:
            au, av = port_atom_id[u], port_atom_id[v]
            bonded_atoms.add((au, av))
            bonded_atoms.add((av, au))
            b_ord = port_bk[u]
            atom_adj.setdefault(au, []).append((av, b_ord))
            atom_adj.setdefault(av, []).append((au, b_ord))

    rel = np.zeros((P, P), dtype=np.int64)
    comps = [find(port_frag[u]) for u in range(P)]
    for u in range(P):
        cu = comps[u]
        fu = port_frag[u]
        mu = matched[u]
        for v in range(P):
            if u == v:
                rel[u, v] = 0
            elif (u, v) in paired_set:
                rel[u, v] = 4
            elif fu == port_frag[v]:
                rel[u, v] = 1
            elif mu or matched[v]:
                rel[u, v] = 5
            elif cu != comps[v]:
                rel[u, v] = 2
            else:
                rel[u, v] = 3

    unmatched_indices = [u for u in range(P) if not matched[u]]
    rem_edges = len(unmatched_indices) // 2
    active_comps = {find(f): 0 for f in range(n_frags)}
    for u in unmatched_indices:
        active_comps[find(port_frag[u])] += 1
    num_comps = len(active_comps)

    valid = np.zeros((P, P), dtype=bool)
    for idx_i, u in enumerate(unmatched_indices):
        for v in unmatched_indices[idx_i + 1:]:
            if port_frag[u] == port_frag[v]:
                continue
            if port_bk[u] != port_bk[v]:
                continue
            if port_atom_id is not None:
                au, av = port_atom_id[u], port_atom_id[v]
                if (au, av) in bonded_atoms:
                    continue
                # Avoid strained unsaturated 3-membered rings (cyclopropene / diazirine) across 1-atom fragments
                nbrs_u = atom_adj.get(au)
                if nbrs_u and av in {x[0] for n_u, _ in nbrs_u for x in atom_adj.get(n_u, ())}:
                    unsat_tri = False
                    nbrs_v_dict = dict(atom_adj.get(av, ()))
                    for aw, bk_uw in nbrs_u:
                        if aw in nbrs_v_dict and (port_bk[u] >= 1 or bk_uw >= 1 or nbrs_v_dict[aw] >= 1):
                            unsat_tri = True
                            break
                    if unsat_tri:
                        continue
            cu, cv = comps[u], comps[v]
            new_num_comps = num_comps - 1 if cu != cv else num_comps
            rem_edges_after = rem_edges - 1
            if rem_edges_after < new_num_comps - 1:
                continue
            if new_num_comps > 1:
                merged_open = (active_comps[cu] + active_comps[cv] - 2) if cu != cv else (active_comps[cu] - 2)
                if merged_open <= 0:
                    continue
            valid[u, v] = True
            valid[v, u] = True

    if num_comps > 1:
        bridge = np.zeros_like(valid)
        for idx_i, u in enumerate(unmatched_indices):
            for v in unmatched_indices[idx_i + 1:]:
                if valid[u, v] and comps[u] != comps[v]:
                    bridge[u, v] = bridge[v, u] = True
        if bridge.any():
            valid = bridge

    if rem_edges > 0 and not valid.any():
        for idx_i, u in enumerate(unmatched_indices):
            for v in unmatched_indices[idx_i + 1:]:
                if port_frag[u] != port_frag[v] and port_bk[u] == port_bk[v]:
                    if port_atom_id is None or (port_atom_id[u], port_atom_id[v]) not in bonded_atoms:
                        valid[u, v] = valid[v, u] = True
    return matched, rel, valid


def build_mol_port_instance(item: dict[str, Any], meta: list[dict[str, Any]], rng: random.Random | None = None, shuffle_fragments: bool = False):
    tids = list(item["tids"])
    pairs = list(item["pairs"])
    L = len(tids)
    if shuffle_fragments and L > 1:
        assert rng is not None
        perm = list(range(L))
        rng.shuffle(perm)
        inv = {old: new for new, old in enumerate(perm)}
        tids = [tids[old] for old in perm]
        pairs = [((inv[f1], s1), (inv[f2], s2)) for (f1, s1), (f2, s2) in pairs]

    port_map = {}
    frag_ids, port_frag, port_slot, port_bk, port_feats, port_atom_id = [], [], [], [], [], []
    for fi, tid in enumerate(tids):
        for s0, pf in enumerate(meta[tid]["ports"]):
            p_idx = len(frag_ids)
            port_map[(fi, s0)] = p_idx
            frag_ids.append(tid)
            port_frag.append(fi)
            port_slot.append(s0)
            port_bk.append(pf[6])
            port_feats.append(pf[:9])
            port_atom_id.append((fi, pf[9]))

    flat_pairs = []
    for (f1, s1), (f2, s2) in pairs:
        u, v = port_map[(f1, s1)], port_map[(f2, s2)]
        flat_pairs.append((min(u, v), max(u, v)))
    return tids, frag_ids, port_frag, port_slot, port_bk, port_feats, port_atom_id, flat_pairs


@torch.no_grad()
def sequential_plusplus_decode(
    model: PortPointerAssembler,
    tids: list[int],
    meta: list[dict[str, Any]],
    rng: random.Random,
    device: torch.device,
    temperature: float = 0.0,
):
    """Iterative `++1` SAFE port pairing on `device` (`cuda` or `cpu`)."""
    L = len(tids)
    tsmis = [meta[tid]["tsmi"] for tid in tids]
    if L == 1 and meta[tids[0]]["n_ports"] == 0:
        return tsmis[0], []

    frag_ids, port_frag, port_slot, port_bk, port_feats, port_atom_id = [], [], [], [], [], []
    for fi, tid in enumerate(tids):
        for s0, pf in enumerate(meta[tid]["ports"]):
            frag_ids.append(tid)
            port_frag.append(fi)
            port_slot.append(s0)
            port_bk.append(pf[6])
            port_feats.append(pf[:9])
            port_atom_id.append((fi, pf[9]))

    P = len(frag_ids)
    if P == 0 or P % 2 != 0:
        return None, []
    M = P // 2

    tid_counts = Counter(tids)
    frag_noise = np.array([
        [rng.gauss(0, 0.08) for _ in range(8)] if tid_counts[tids[fi]] > 1 else [0.0] * 8
        for fi in range(L)
    ], dtype=np.float32)

    inst_noise = torch.from_numpy(frag_noise[port_frag]).unsqueeze(0).to(device)
    frag_ids_t = torch.tensor(frag_ids, dtype=torch.long, device=device).unsqueeze(0)
    port_feats_t = torch.tensor(port_feats, dtype=torch.long, device=device).unsqueeze(0)
    pad_mask_t = torch.ones((1, P), dtype=torch.bool, device=device)

    chosen_flat = []
    for _step in range(M):
        matched, rel, valid = compute_state_and_valid_mask(L, port_frag, port_bk, chosen_flat, port_atom_id=port_atom_id)
        if not valid.any():
            return None, []
        matched_t = torch.tensor(matched, dtype=torch.long, device=device).unsqueeze(0)
        rel_t = torch.from_numpy(rel).unsqueeze(0).to(device)
        scores = model(frag_ids_t, port_feats_t, matched_t, inst_noise, rel_t, pad_mask_t)[0].cpu().numpy()

        us, vs = np.where(np.triu(valid, k=1))
        cand_logits = scores[us, vs]
        if temperature <= 1e-6:
            best_i = int(np.argmax(cand_logits))
        else:
            arr = cand_logits.astype(np.float64) / temperature
            arr -= arr.max()
            probs = np.exp(arr)
            probs /= probs.sum()
            best_i = int(rng.choices(range(len(us)), weights=probs.tolist(), k=1)[0])
        chosen_flat.append((int(us[best_i]), int(vs[best_i])))

    port_pairs = [((port_frag[u], port_slot[u]), (port_frag[v], port_slot[v])) for u, v in chosen_flat]
    safe_str = assemble_safe_plusplus(tsmis, port_pairs, start_id=101)
    return safe_str, chosen_flat


def precompute_vocab_port_vectors(meta: list[dict[str, Any]]):
    V = len(meta)
    bk_counts = np.zeros((V, 3), dtype=np.int32)
    tot_ports = np.zeros(V, dtype=np.int32)
    is_multiatom = np.zeros(V, dtype=bool)
    static_feats = np.zeros((V + 1, 6), dtype=np.float32)  # last row V = [MASK] -> all zeros
    for tid, m in enumerate(meta):
        tot_ports[tid] = m["n_ports"]
        is_multiatom[tid] = m["n_heavy"] > 1
        for pf in m["ports"]:
            bk_counts[tid, pf[6]] += 1
        static_feats[tid, 0] = bk_counts[tid, 0] / 4.0
        static_feats[tid, 1] = bk_counts[tid, 1] / 2.0
        static_feats[tid, 2] = float(bk_counts[tid, 2])
        static_feats[tid, 3] = tot_ports[tid] / 4.0
        static_feats[tid, 4] = min(m["n_heavy"], 20) / 10.0
        static_feats[tid, 5] = m["n_rings"] / 4.0
    return bk_counts, tot_ports, is_multiatom, static_feats


@torch.no_grad()
def sample_fragment_set(
    model1: MaskedSetDiffusion,
    L: int,
    bk_counts: np.ndarray,
    tot_ports: np.ndarray,
    rng: random.Random,
    device: torch.device,
    fixed_tids: list[int] | None = None,
    temperature: float = 0.85,
):
    """Unmask an unordered set of L Kekule ported fragments with exact port-parity & Havel-Hakimi closure."""
    fixed_tids = list(fixed_tids or [])
    if len(fixed_tids) >= L:
        return fixed_tids[:L]
    x = [model1.mask_id] * L
    for i, ft in enumerate(fixed_tids):
        x[i] = ft

    if L == 1:
        cand = np.where(tot_ports == 0)[0]
        if len(cand) == 0:
            return None
        slot_nz = torch.randn(1, 1, 8, device=device) * 0.08
        logits = model1(
            torch.tensor([[model1.mask_id]], dtype=torch.long, device=device),
            torch.ones((1, 1), dtype=torch.bool, device=device),
            torch.tensor([[1.0]], dtype=torch.float32, device=device),
            slot_nz,
        )[0, 0].cpu().numpy()
        c_logits = logits[cand] / max(temperature, 1e-3)
        c_logits -= c_logits.max()
        probs = np.exp(c_logits)
        probs /= probs.sum()
        return [int(rng.choices(cand.tolist(), weights=probs.tolist(), k=1)[0])]

    base_allowed = (tot_ports >= 1) & (tot_ports <= 6)
    pad_t = torch.ones((1, L), dtype=torch.bool, device=device)
    masked_positions = [i for i in range(L) if x[i] == model1.mask_id]
    rng.shuffle(masked_positions)

    idx_ptr = 0
    total_to_unmask = len(masked_positions)
    while idx_ptr < total_to_unmask:
        rem = total_to_unmask - idx_ptr
        step_k = 2 if rem > 4 else 1
        mr = torch.tensor([[rem / float(L)]], dtype=torch.float32, device=device)
        slot_nz = torch.tensor(
            [[[rng.gauss(0, 0.08) for _ in range(8)] for _ in range(L)]],
            dtype=torch.float32,
            device=device,
        )
        x_t = torch.tensor([x], dtype=torch.long, device=device)
        logits_all = model1(x_t, pad_t, mr, slot_nz)[0].cpu().numpy()

        for _sub in range(step_k):
            pos = masked_positions[idx_ptr]
            rem_now = total_to_unmask - idx_ptr
            logits = logits_all[pos].copy()

            if rem_now > 1:
                allowed = base_allowed.copy()
                if rem_now == 2:
                    cur_bk = sum((bk_counts[t] for t in x if t != model1.mask_id), np.zeros(3, dtype=np.int32))
                    if cur_bk[2] == 0:
                        allowed &= (bk_counts[:, 2] == 0)
            else:
                unmasked_tids = [t for t in x if t != model1.mask_id]
                cur_bk = sum((bk_counts[t] for t in unmasked_tids), np.zeros(3, dtype=np.int32))
                cur_sum = int(cur_bk.sum())
                cur_max = max(int(tot_ports[t]) for t in unmasked_tids)

                new_bk = cur_bk[None, :] + bk_counts  # (V, 3)
                parity_ok = np.all((new_bk % 2) == 0, axis=1)
                new_sum = cur_sum + tot_ports
                tree_ok = new_sum >= 2 * (L - 1)
                new_max = np.maximum(cur_max, tot_ports)
                no_self_loop_ok = new_max <= (new_sum // 2)
                bk_half_ok = np.ones(len(tot_ports), dtype=bool)
                for b_idx in range(3):
                    cur_b_max = max(int(bk_counts[t, b_idx]) for t in unmasked_tids)
                    new_b_max = np.maximum(cur_b_max, bk_counts[:, b_idx])
                    bk_half_ok &= (new_b_max <= (new_bk[:, b_idx] // 2))

                allowed = (tot_ports >= 1) & parity_ok & tree_ok & no_self_loop_ok & bk_half_ok

            cand = np.where(allowed)[0]
            if len(cand) == 0:
                return None
            c_logits = logits[cand] / max(temperature, 1e-3)
            c_logits -= c_logits.max()
            probs = np.exp(c_logits)
            probs /= probs.sum()
            x[pos] = int(rng.choices(cand.tolist(), weights=probs.tolist(), k=1)[0])
            idx_ptr += 1

    rng.shuffle(x)
    return x
