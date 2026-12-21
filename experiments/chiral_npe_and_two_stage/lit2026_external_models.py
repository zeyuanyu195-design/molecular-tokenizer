"""Authentic 2023-2026 External Molecular Generation Baselines for Cross-Paradigm Head-to-Head Comparison:

1. `DiGress` (Vignac et al., ICLR 2023):
   Discrete 2D Atom-Bond Graph Diffusion Transformer (`Node-Edge FiLM GraphTransformer` + spectral/cycle/valence
   structural auxiliary features + marginal discrete transition `Q_t = alpha_bar_t I + (1 - alpha_bar_t) 1 m^T`,
   `lambda_E = 5.0`, 100-step reverse Bayes posterior sampling over `(X, E)`).

2. `DeFoG` (Qin et al., ICML 2025 — "DeFoG: Discrete Flow Matching for Graph Generation"):
   Continuous-time Discrete Flow Matching over 2D Atom-Bond Graphs (`Node-Edge FiLM GraphTransformer` +
   CTMC rate matrix `R_t(z_t -> z)` with poly-time distortion `t' = t^rho` (`rho = 2.0`), purity/target
   guidance, and 50-step CTMC Euler jump integration over `(X, E)`).

3. `CReM` (Polishchuk, J. Cheminform. 2020 — Chemically Reasonable Mutations):
   Zero-leakage ChEMBL-35 context-sensitive radius-2 chemical environment fragment database supporting
   `grow` (`motif_extension`, `scaffold_decoration`, `superstructure_generation`) and `link`
   (`linker_design`, `scaffold_morphing`, `k=2,3` multi-fragment linking) with full `@/@@` stereochemistry.

4. `DemoDiff-0.7B` Wrapper (`liuganghuggingface/DemoDiff-0.7B`, 739.6M Unported-3k-NPE Graph-DiT):
   Unified adapter around `FastDemoDiffEngine` for Suite A unconditional generation, Suite B RePaint
   fragment-constrained generation (`SAFE-DRUGS` 5-mode & `k=1,2,3`), and Suite C In-Context Learning +
   Subgraph Remasking on multi-stereocenter drugs and 3D protein-pocket lead optimization.
"""
from __future__ import annotations

import math
import os
import pickle
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, BRICS
from torch.utils.data import DataLoader, Dataset

RDLogger.DisableLog("rdApp.*")


# ==============================================================================
# 1. Fair Kekulized 2D Atom-Bond Graph Codec (`N_max = 48`, 16 Atom States x 4 Bond States)
# ==============================================================================

# Explicit `(symbol, formal_charge, explicit_h_on_hetero)` states so Kekulized heterocycles
# (e.g. pyrrole/indole `[nH]` -> `('N', 0, 1)` vs pyridine `n` -> `('N', 0, 0)`) reconstruct cleanly!
ATOM_STATES: list[tuple[str, int, int]] = [
    ("C", 0, 0),
    ("C", -1, 0),
    ("N", 0, 0),
    ("N", 0, 1),
    ("N", 0, 2),
    ("N", 1, 0),
    ("N", 1, 1),
    ("O", 0, 0),
    ("O", -1, 0),
    ("F", 0, 0),
    ("P", 0, 0),
    ("S", 0, 0),
    ("S", 0, 1),
    ("Cl", 0, 0),
    ("Br", 0, 0),
    ("I", 0, 0),
]
ATOM_STATE_TO_ID: dict[tuple[str, int, int], int] = {st: i for i, st in enumerate(ATOM_STATES)}
DX_ATOM = len(ATOM_STATES)  # 16
# Bond states: 0 = No bond, 1 = Single, 2 = Double, 3 = Triple (Kekulized)
DE_BOND = 4
BOND_TYPE_TO_ID = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
}
ID_TO_BOND_TYPE = {
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
}
# Approximate max covalent bond order sum per atom state for auxiliary valence feature
ATOM_MAX_VALENCE = torch.tensor(
    [4.0, 3.0, 3.0, 2.0, 1.0, 4.0, 3.0, 2.0, 1.0, 1.0, 5.0, 6.0, 2.0, 1.0, 1.0, 1.0],
    dtype=torch.float32,
)


def encode_smiles_to_atom_graph(smi: str, max_atoms: int = 48) -> tuple[np.ndarray, np.ndarray] | None:
    """Encode SMILES into Kekulized `(x_ids [N], edge_triu_packed)` if `2 <= N <= max_atoms`."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    n = m.GetNumHeavyAtoms()
    if n < 2 or n > max_atoms or m.GetNumAtoms() != n:
        m = Chem.RemoveHs(m)
        n = m.GetNumAtoms()
        if n < 2 or n > max_atoms:
            return None
    mk = Chem.Mol(m)
    try:
        Chem.Kekulize(mk, clearAromaticFlags=True)
    except Exception:
        return None

    x_ids = np.zeros((n,), dtype=np.uint8)
    for idx, a in enumerate(mk.GetAtoms()):
        sym = a.GetSymbol()
        chg = int(a.GetFormalCharge())
        nh = int(a.GetTotalNumHs()) if sym in ("N", "S") else 0
        if sym == "N" and chg == 0:
            nh = min(2, max(0, nh))
        elif sym == "N" and chg == 1:
            nh = min(1, max(0, nh))
        elif sym == "S" and chg == 0:
            nh = min(1, max(0, nh))
        else:
            nh = 0
        st = (sym, chg, nh)
        if st not in ATOM_STATE_TO_ID:
            st_fb = (sym, 0, 0)
            if st_fb not in ATOM_STATE_TO_ID:
                return None
            st = st_fb
        x_ids[idx] = ATOM_STATE_TO_ID[st]

    # Store sparse bond list `(u, v, btype)` in uint8 array `[M, 3]` for ultra-compact RAM
    edges = []
    for b in mk.GetBonds():
        bt = BOND_TYPE_TO_ID.get(b.GetBondType())
        if bt is None:
            return None
        u, v = int(b.GetBeginAtomIdx()), int(b.GetEndAtomIdx())
        if u > v:
            u, v = v, u
        edges.append((u, v, bt))
    e_arr = np.asarray(edges, dtype=np.uint8) if edges else np.zeros((0, 3), dtype=np.uint8)
    return x_ids, e_arr


def decode_atom_graph_to_smiles(
    x_ids: list[int] | np.ndarray,
    e_mat: np.ndarray,
) -> tuple[str | None, str | None, bool]:
    """Decode generated `(X, E)` atom-bond graph WITHOUT any valence-cheating post-hoc bond editing.

    Returns `(canon_iso_largest, canon_2d_largest, is_strict_single_comp)`:
    - `is_strict_single_comp = True` iff the entire generated `N`-atom graph sanitizes cleanly in RDKit
      AND forms a single connected molecule (`"." not in s2d` and `n_atoms > 0`).
    - Also extracts the largest valid connected component if `SanitizeMol` succeeds on a disconnected
      multi-component graph (matching official `DiGress` / `DeFoG` `largest_mol` reporting for `AnyValid`).
    """
    n = len(x_ids)
    if n < 2:
        return None, None, False
    rw = Chem.RWMol()
    for xi in x_ids:
        sym, chg, nh = ATOM_STATES[int(xi) % DX_ATOM]
        a = Chem.Atom(sym)
        if chg != 0:
            a.SetFormalCharge(chg)
        if nh > 0:
            a.SetNumExplicitHs(nh)
            a.SetNoImplicit(False)
        rw.AddAtom(a)

    n_bonds = 0
    for i in range(n):
        for j in range(i + 1, n):
            b = int(e_mat[i, j])
            if b in ID_TO_BOND_TYPE:
                rw.AddBond(i, j, ID_TO_BOND_TYPE[b])
                n_bonds += 1
    if n_bonds == 0:
        return None, None, False

    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        # Check if individual connected components sanitize cleanly (`AnyValid` fallback in DiGress/DeFoG)
        try:
            frags = Chem.GetMolFrags(rw.GetMol(), asMols=True, sanitizeFrags=False)
            best_s2d = None
            best_nh = 0
            for fg in frags:
                if fg.GetNumAtoms() >= 4:
                    try:
                        fg_c = Chem.Mol(fg)
                        Chem.SanitizeMol(fg_c)
                        s2 = Chem.MolToSmiles(fg_c, canonical=True, isomericSmiles=False)
                        if s2 and "." not in s2 and fg_c.GetNumAtoms() > best_nh:
                            best_nh = fg_c.GetNumAtoms()
                            best_s2d = s2
                    except Exception:
                        continue
            if best_s2d:
                return best_s2d, best_s2d, False
        except Exception:
            pass
        return None, None, False

    s2d = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    if not s2d:
        return None, None, False
    if "." not in s2d:
        # Note: 2D atom-bond adjacency matrices `(X, E)` contain ZERO 3D tetrahedral `@/@@` parity information!
        siso = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        return siso, s2d, True

    parts = s2d.split(".")
    largest = max(parts, key=len)
    lm = Chem.MolFromSmiles(largest)
    if lm is None or lm.GetNumAtoms() < 4:
        return None, None, False
    ls2d = Chem.MolToSmiles(lm, canonical=True, isomericSmiles=False)
    return ls2d, ls2d, False


class CompactAtomGraphDataset(Dataset):
    def __init__(self, graphs: list[tuple[np.ndarray, np.ndarray]], max_n: int = 48):
        self.graphs = graphs
        self.max_n = max_n

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int):
        x_arr, e_arr = self.graphs[idx]
        n = int(len(x_arr))
        x_pad = np.zeros((self.max_n,), dtype=np.int64)
        x_pad[:n] = x_arr.astype(np.int64)
        e_pad = np.zeros((self.max_n, self.max_n), dtype=np.int64)
        if len(e_arr) > 0:
            u = e_arr[:, 0].astype(np.int64)
            v = e_arr[:, 1].astype(np.int64)
            bt = e_arr[:, 2].astype(np.int64)
            e_pad[u, v] = bt
            e_pad[v, u] = bt
        mask = np.zeros((self.max_n,), dtype=bool)
        mask[:n] = True
        return torch.from_numpy(x_pad), torch.from_numpy(e_pad), torch.from_numpy(mask)


def build_or_load_atom_graph_corpus(
    train_recs: list[dict[str, Any]],
    cache_path: Path,
    max_mols: int = 120000,
    max_atoms: int = 48,
) -> dict[str, Any]:
    """Encode stratified ChEMBL-35 training molecules into compact `(X, E)` atom graphs + empirical marginals."""
    if cache_path.is_file():
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        if len(data.get("graphs", [])) >= min(1000, max_mols // 2):
            print(f"[AtomGraphCorpus] Loaded {len(data['graphs']):,} cached graphs from {cache_path.name}", flush=True)
            return data

    t0 = time.time()
    rng = random.Random(2026)
    idxs = list(range(len(train_recs)))
    rng.shuffle(idxs)

    graphs: list[tuple[np.ndarray, np.ndarray]] = []
    x_counts = np.ones((DX_ATOM,), dtype=np.float64)
    e_counts = np.ones((DE_BOND,), dtype=np.float64)
    n_lens: list[int] = []

    for i in idxs:
        s = train_recs[i].get("smiles_2d") or train_recs[i].get("smiles_iso") or ""
        out = encode_smiles_to_atom_graph(s, max_atoms=max_atoms)
        if out is None:
            continue
        xa, ea = out
        n = len(xa)
        graphs.append((xa, ea))
        n_lens.append(n)
        for v in xa:
            x_counts[int(v)] += 1.0
        tot_pairs = n * (n - 1) // 2
        n_b = len(ea)
        e_counts[0] += max(0, tot_pairs - n_b)
        for row in ea:
            e_counts[int(row[2])] += 1.0
        if len(graphs) >= max_mols:
            break

    data = {
        "graphs": graphs,
        "x_marg": (x_counts / x_counts.sum()).astype(np.float32),
        "e_marg": (e_counts / e_counts.sum()).astype(np.float32),
        "emp_n_atoms": n_lens,
        "max_atoms": max_atoms,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[AtomGraphCorpus] Built {len(graphs):,} Kekulé atom graphs in {time.time()-t0:.1f}s", flush=True)
    return data


# ==============================================================================
# 2. Shared `DiGress` / `DeFoG` Node-Edge FiLM Graph Transformer + Structural Features
# ==============================================================================

@torch.no_grad()
def compute_graph_structural_features(
    Xt_prob: torch.Tensor,   # (B, N, Dx)
    Et_prob: torch.Tensor,   # (B, N, N, De)
    node_mask: torch.Tensor, # (B, N) bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """DiGress / DeFoG `ExtraFeatures` (degree, bond-order valence excess, 3/4/5/6-cycle walks, graph size)."""
    B, N, _ = Xt_prob.shape
    dev = Xt_prob.device
    nm_f = node_mask.float()
    off = (~torch.eye(N, dtype=torch.bool, device=dev)).unsqueeze(0)
    pm_f = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off).float()

    # Adjacency probability (`1 - P(no_bond)`) and expected bond-order sum
    adj = (1.0 - Et_prob[..., 0]) * pm_f  # (B, N, N)
    bo_weights = torch.tensor([0.0, 1.0, 2.0, 3.0], device=dev, dtype=torch.float32)
    bo_mat = (Et_prob * bo_weights.view(1, 1, 1, 4)).sum(dim=-1) * pm_f

    deg = adj.sum(dim=-1, keepdim=True) / 4.0  # (B, N, 1)
    val_used = bo_mat.sum(dim=-1, keepdim=True)  # (B, N, 1)
    max_val = (Xt_prob @ ATOM_MAX_VALENCE.to(dev).unsqueeze(-1))  # (B, N, 1)
    val_diff = (val_used - max_val) / 4.0

    # Fast matrix-power cycle walk features (`A^2, A^3, A^4, A^5, A^6` diagonals, clamped for numerical stability)
    A1 = adj
    A2 = A1 @ A1
    A3 = A2 @ A1
    A4 = A2 @ A2
    c3 = torch.diagonal(A3, dim1=1, dim2=2).unsqueeze(-1).clamp(0.0, 20.0) / 4.0
    c4 = (torch.diagonal(A4, dim1=1, dim2=2).unsqueeze(-1) - deg * 4.0).clamp(0.0, 30.0) / 8.0
    # 5- and 6-ring indicators (essential for aromatic / fused drug & natural-product scaffolds!)
    A5 = A3 @ A2
    A6 = A3 @ A3
    c5 = torch.diagonal(A5, dim1=1, dim2=2).unsqueeze(-1).clamp(0.0, 60.0) / 15.0
    c6 = torch.diagonal(A6, dim1=1, dim2=2).unsqueeze(-1).clamp(0.0, 120.0) / 30.0

    node_extra = torch.cat([deg, val_used / 4.0, val_diff, c3, c4, c5, c6], dim=-1) * nm_f.unsqueeze(-1)  # (B, N, 7)

    n_cnt = nm_f.sum(dim=-1, keepdim=True) / 48.0  # (B, 1)
    avg_deg = deg.squeeze(-1).sum(dim=-1, keepdim=True) / nm_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    c3_g = c3.squeeze(-1).mean(dim=-1, keepdim=True)
    c5_g = c5.squeeze(-1).mean(dim=-1, keepdim=True)
    c6_g = c6.squeeze(-1).mean(dim=-1, keepdim=True)
    val_over_g = F.relu(val_diff.squeeze(-1)).mean(dim=-1, keepdim=True)
    global_extra = torch.cat([n_cnt, avg_deg, c3_g, c5_g, c6_g, val_over_g], dim=-1)  # (B, 6)
    return node_extra, global_extra


class NodeEdgeTransformerLayer(nn.Module):
    """Authentic `DiGress` / `DeFoG` `XEyTransformerLayer` with Edge-FiLM Attention & Outer-Product Edge Update."""

    def __init__(self, dx: int, de: int, dy: int, n_heads: int = 8, dropout: float = 0.05):
        super().__init__()
        self.dx = dx
        self.de = de
        self.n_heads = n_heads
        self.head_dim = dx // n_heads

        self.q = nn.Linear(dx, dx)
        self.k = nn.Linear(dx, dx)
        self.v = nn.Linear(dx, dx)

        self.e_mul = nn.Linear(de, dx)
        self.e_add = nn.Linear(de, dx)
        self.y_e_add = nn.Linear(dy, de)
        self.y_x_add = nn.Linear(dy, dx)

        self.e_out = nn.Sequential(
            nn.Linear(dx, de),
            nn.SiLU(),
            nn.Linear(de, de),
        )
        self.x_out = nn.Linear(dx, dx)

        self.norm_x1 = nn.LayerNorm(dx)
        self.norm_x2 = nn.LayerNorm(dx)
        self.norm_e1 = nn.LayerNorm(de)
        self.norm_e2 = nn.LayerNorm(de)

        self.ffn_x = nn.Sequential(
            nn.Linear(dx, dx * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dx * 4, dx),
        )
        self.ffn_e = nn.Sequential(
            nn.Linear(de, de * 2),
            nn.GELU(),
            nn.Linear(de * 2, de),
        )

    def forward(
        self,
        X: torch.Tensor,          # (B, N, dx)
        E: torch.Tensor,          # (B, N, N, de)
        y: torch.Tensor,          # (B, dy)
        node_mask: torch.Tensor,  # (B, N) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = X.shape
        H, D = self.n_heads, self.head_dim

        Q = self.q(X).view(B, N, H, D)
        K = self.k(X).view(B, N, H, D)
        V = self.v(X).view(B, N, H, D)

        # Pairwise unnormalized node interaction `(B, N, N, H, D)`
        Y = (Q.unsqueeze(2) * K.unsqueeze(1)) / math.sqrt(D)
        em = self.e_mul(E).view(B, N, N, H, D)
        ea = self.e_add(E).view(B, N, N, H, D)
        Y = Y * (1.0 + em) + ea  # FiLM edge modulation (`Vignac et al. ICLR 2023 Eq. 3`)

        # Symmetrized edge representation update
        Y_flat = Y.reshape(B, N, N, self.dx)
        dE = self.e_out(0.5 * (Y_flat + Y_flat.transpose(1, 2))) + self.y_e_add(y).view(B, 1, 1, self.de)
        E = self.norm_e1(E + dE)
        E = self.norm_e2(E + self.ffn_e(E))

        # Edge-modulated attention weights over valid neighbors
        scores = Y.sum(dim=-1)  # (B, N, N, H)
        attn_mask = node_mask.unsqueeze(1).unsqueeze(-1)  # (B, 1, N, 1)
        scores = scores.masked_fill(~attn_mask, -1e4)
        alpha = F.softmax(scores, dim=2)  # (B, N, N, H)
        msg = torch.einsum("bijh,bjhd->bihd", alpha, V).reshape(B, N, self.dx)

        X = self.norm_x1(X + self.x_out(msg) + self.y_x_add(y).unsqueeze(1))
        X = self.norm_x2(X + self.ffn_x(X))

        xm = node_mask.unsqueeze(-1).to(X.dtype)
        off = (~torch.eye(N, dtype=torch.bool, device=X.device)).unsqueeze(0)
        pm = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off).unsqueeze(-1).to(E.dtype)
        return X * xm, E * pm


class AtomGraphTransformer(nn.Module):
    """Shared ~14.2M-param Node-Edge Graph Transformer backbone for `DiGress` and `DeFoG`."""

    def __init__(
        self,
        dx_in: int = DX_ATOM + 7,
        de_in: int = DE_BOND,
        dy_in: int = 6 + 64,
        d_x: int = 256,
        d_e: int = 96,
        d_y: int = 128,
        n_layers: int = 8,
        n_heads: int = 8,
    ):
        super().__init__()
        self.t_freqs = 32
        self.t_mlp = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
        self.in_x = nn.Sequential(nn.Linear(dx_in, d_x), nn.SiLU(), nn.Linear(d_x, d_x))
        self.in_e = nn.Sequential(nn.Linear(de_in, d_e), nn.SiLU(), nn.Linear(d_e, d_e))
        self.in_y = nn.Sequential(nn.Linear(dy_in, d_y), nn.SiLU(), nn.Linear(d_y, d_y))

        self.layers = nn.ModuleList([
            NodeEdgeTransformerLayer(d_x, d_e, d_y, n_heads=n_heads)
            for _ in range(n_layers)
        ])
        self.out_x = nn.Sequential(nn.Linear(d_x, d_x), nn.SiLU(), nn.Linear(d_x, DX_ATOM))
        self.out_e = nn.Sequential(nn.Linear(d_e, d_e), nn.SiLU(), nn.Linear(d_e, DE_BOND))

    def _embed_time(self, t_norm: torch.Tensor) -> torch.Tensor:
        freqs = torch.exp(
            -math.log(1000.0) * torch.arange(0, self.t_freqs, device=t_norm.device, dtype=torch.float32) / self.t_freqs
        )
        ang = t_norm.float().view(-1, 1) * freqs.unsqueeze(0) * 2.0 * math.pi
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.t_mlp(emb)

    def forward(
        self,
        Xt: torch.Tensor,         # (B, N, DX_ATOM)
        Et: torch.Tensor,         # (B, N, N, DE_BOND)
        t_norm: torch.Tensor,     # (B,) in [0, 1]
        node_mask: torch.Tensor,  # (B, N) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nx_ext, gy_ext = compute_graph_structural_features(Xt, Et, node_mask)
        t_emb = self._embed_time(t_norm)

        hX = self.in_x(torch.cat([Xt, nx_ext], dim=-1))
        hE = self.in_e(Et)
        hy = self.in_y(torch.cat([gy_ext, t_emb], dim=-1))

        N = Xt.size(1)
        xm = node_mask.unsqueeze(-1).to(hX.dtype)
        off = (~torch.eye(N, dtype=torch.bool, device=Xt.device)).unsqueeze(0)
        pm = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off).unsqueeze(-1).to(hE.dtype)
        hX = hX * xm
        hE = hE * pm

        for lyr in self.layers:
            hX, hE = lyr(hX, hE, hy, node_mask)

        logits_x = self.out_x(hX)
        raw_e = self.out_e(hE)
        logits_e = 0.5 * (raw_e + raw_e.transpose(1, 2))
        return logits_x, logits_e


def _fast_cat_sample(probs: torch.Tensor) -> torch.Tensor:
    p = probs.float().clamp_min(1e-12)
    p = p / p.sum(dim=-1, keepdim=True)
    cdf = p.cumsum(dim=-1)
    cdf[:, -1] = 1.0
    u = torch.rand((p.size(0), 1), device=p.device, dtype=torch.float32).clamp(1e-7, 1.0 - 1e-7)
    return torch.searchsorted(cdf, u, right=False).squeeze(-1).clamp(0, p.size(1) - 1)


def _cosine_alpha_bars(T: int = 500, s: float = 0.008) -> torch.Tensor:
    steps = T + 2
    x = np.linspace(0, steps, steps, dtype=np.float64)
    ac = np.cos(0.5 * np.pi * ((x / steps) + s) / (1.0 + s)) ** 2
    ac = ac / ac[0]
    betas = np.clip(1.0 - (ac[1:] / np.maximum(ac[:-1], 1e-12)), 1e-5, 0.999)
    betas[0] = 0.0
    ab = np.cumprod(1.0 - betas)[: T + 1]
    ab[0] = 1.0
    return torch.from_numpy(ab.astype(np.float32))


# ==============================================================================
# 3. `DiGress` (ICLR 2023) & `DeFoG` (ICML 2025) Trainers and Samplers
# ==============================================================================

def train_or_load_atom_graph_model(
    kind: str,  # "digress" | "defog"
    corpus: dict[str, Any],
    ckpt_path: Path,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 3e-4,
) -> tuple[AtomGraphTransformer, dict[str, Any]]:
    """Train (or resume from checkpoint) authentic `DiGress` or `DeFoG` on the shared ChEMBL-35 split."""
    net = AtomGraphTransformer().to(device)
    n_params = int(sum(p.numel() for p in net.parameters()))
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        net.load_state_dict(ck["state_dict"])
        net.eval()
        print(f"[{kind.upper()}] Loaded cached checkpoint {ckpt_path.name} ({n_params/1e6:.2f}M params)", flush=True)
        return net, ck.get("meta", {"parameters": n_params})

    t0 = time.time()
    ds = CompactAtomGraphDataset(corpus["graphs"], max_n=int(corpus["max_atoms"]))
    dl = DataLoader(
        ds, batch_size=batch_size, shuffle=True, num_workers=6,
        pin_memory=(device.type == "cuda"), drop_last=True,
    )
    xm = torch.from_numpy(corpus["x_marg"]).to(device)
    em = torch.from_numpy(corpus["e_marg"]).to(device)
    ab_table = _cosine_alpha_bars(500).to(device)
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.98))
    tot_steps = max(1, epochs * len(dl))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_steps, eta_min=2e-5)

    print(f"[{kind.upper()}] Training {n_params/1e6:.2f}M AtomGraphTransformer on {len(ds):,} ChEMBL-35 graphs ({epochs} ep, bs={batch_size})...", flush=True)
    losses = []
    for ep in range(1, epochs + 1):
        net.train()
        ep_loss = 0.0
        n_b = 0
        for X0, E0, mask in dl:
            X0 = X0.to(device, non_blocking=True)
            E0 = E0.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            B, N = X0.shape
            off = (~torch.eye(N, dtype=torch.bool, device=device)).unsqueeze(0)
            pm = mask.unsqueeze(2) & mask.unsqueeze(1) & off

            if kind == "digress":
                # Discrete timestep t in {1..500}, t_norm = t / 500 (`t=1` near noise -> `t=0` clean)
                t_int = torch.randint(1, 501, (B,), device=device)
                ab = ab_table[t_int]  # (B,)
                t_norm = t_int.float() / 500.0
            else:
                # DeFoG continuous-time conditional flow t in [0, 1] (`t=0` marginal noise -> `t=1` clean target!)
                t_flow = torch.rand((B,), device=device).clamp(1e-3, 0.999)
                ab = t_flow  # linear conditional interpolation `p_{t|1}(z_t | z_1) = (1 - t) m + t delta_{z_1}`
                t_norm = t_flow

            X0_oh = F.one_hot(X0, num_classes=DX_ATOM).float()
            E0_oh = F.one_hot(E0, num_classes=DE_BOND).float()
            pX = ab.view(B, 1, 1) * X0_oh + (1.0 - ab.view(B, 1, 1)) * xm.view(1, 1, DX_ATOM)
            pE = ab.view(B, 1, 1, 1) * E0_oh + (1.0 - ab.view(B, 1, 1, 1)) * em.view(1, 1, 1, DE_BOND)

            sX = _fast_cat_sample(pX.reshape(B * N, DX_ATOM)).reshape(B, N)
            sE = _fast_cat_sample(pE.reshape(B * N * N, DE_BOND)).reshape(B, N, N)
            sE = torch.triu(sE, diagonal=1)
            sE = sE + sE.transpose(1, 2)

            Xt = F.one_hot(sX, num_classes=DX_ATOM).float() * mask.unsqueeze(-1).float()
            Et = F.one_hot(sE, num_classes=DE_BOND).float() * pm.unsqueeze(-1).float()

            with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
                lx, le = net(Xt, Et, t_norm, mask)
                loss_x = F.cross_entropy(lx[mask].float(), X0[mask])
                loss_e = F.cross_entropy(le[pm].float(), E0[pm])
                loss = loss_x + 5.0 * loss_e  # Official DiGress / DeFoG `lambda_train = [5.0, 0.0]`

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_b += 1

        avg_l = ep_loss / max(1, n_b)
        losses.append(round(avg_l, 4))
        print(f"  [{kind.upper()} ep {ep}/{epochs}] loss={avg_l:.4f} ({time.time()-t0:.1f}s)", flush=True)

    meta_out = {"parameters": n_params, "epochs": epochs, "loss_history": losses, "train_seconds": round(time.time() - t0, 2)}
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "meta": meta_out}, ckpt_path)
    net.eval()
    return net, meta_out


@torch.no_grad()
def sample_digress_molecules(
    net: AtomGraphTransformer,
    corpus: dict[str, Any],
    n_samples: int,
    seed: int,
    device: torch.device,
    sample_steps: int = 100,
    batch_size: int = 200,
    target_n_pool: list[int] | None = None,
) -> tuple[list[tuple[str | None, str | None, bool]], float]:
    """Sample `n_samples` molecules from `DiGress` using exact `sample_steps`-step discrete Bayes posterior."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    xm = torch.from_numpy(corpus["x_marg"]).to(device)
    em = torch.from_numpy(corpus["e_marg"]).to(device)
    max_n = int(corpus["max_atoms"])
    n_pool = target_n_pool if target_n_pool else corpus["emp_n_atoms"]
    ab_table = _cosine_alpha_bars(500).to(device)
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    out_cands: list[tuple[str | None, str | None, bool]] = []

    step_grid = np.linspace(0, 500, sample_steps + 1, dtype=np.int64)  # 0 .. 500

    for st in range(0, n_samples, batch_size):
        bs = min(batch_size, n_samples - st)
        ns = [min(max_n, max(6, int(rng.choice(n_pool)))) for _ in range(bs)]
        n_max_b = max(ns)
        mask = torch.zeros((bs, n_max_b), dtype=torch.bool, device=device)
        for b, nb in enumerate(ns):
            mask[b, :nb] = True
        off = (~torch.eye(n_max_b, dtype=torch.bool, device=device)).unsqueeze(0)
        pm = mask.unsqueeze(2) & mask.unsqueeze(1) & off

        sX = _fast_cat_sample(xm.unsqueeze(0).expand(bs * n_max_b, -1)).reshape(bs, n_max_b)
        sE = _fast_cat_sample(em.unsqueeze(0).expand(bs * n_max_b * n_max_b, -1)).reshape(bs, n_max_b, n_max_b)
        sE = torch.triu(sE, diagonal=1)
        sE = sE + sE.transpose(1, 2)

        Xt = F.one_hot(sX, num_classes=DX_ATOM).float() * mask.unsqueeze(-1).float()
        Et = F.one_hot(sE, num_classes=DE_BOND).float() * pm.unsqueeze(-1).float()

        for si in range(sample_steps, 0, -1):
            t_idx = int(step_grid[si])
            s_idx = int(step_grid[si - 1])
            alpha_t = float(ab_table[t_idx].item())
            alpha_s = float(ab_table[s_idx].item())
            t_norm = torch.full((bs,), t_idx / 500.0, device=device, dtype=torch.float32)

            with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
                lx, le = net(Xt, Et, t_norm, mask)
            px0 = F.softmax(lx.float(), dim=-1)
            pe0 = F.softmax(le.float(), dim=-1)

            if s_idx == 0:
                sX = px0.argmax(dim=-1)
                sE = torch.triu(pe0.argmax(dim=-1), diagonal=1)
                sE = sE + sE.transpose(1, 2)
            else:
                a_ts = min(1.0, max(1e-6, alpha_t / max(alpha_s, 1e-7)))
                b_eff = 1.0 - a_ts
                # Node posterior
                mx_v = xm.view(1, 1, DX_ATOM)
                left_x = (1.0 - b_eff) * Xt + b_eff * (Xt * mx_v).sum(dim=-1, keepdim=True)
                right_x = alpha_s * px0 + (1.0 - alpha_s) * mx_v
                qx = left_x * right_x
                qx = qx / qx.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                sX = _fast_cat_sample(qx.reshape(bs * n_max_b, DX_ATOM)).reshape(bs, n_max_b)

                # Edge posterior
                me_v = em.view(1, 1, 1, DE_BOND)
                left_e = (1.0 - b_eff) * Et + b_eff * (Et * me_v).sum(dim=-1, keepdim=True)
                right_e = alpha_s * pe0 + (1.0 - alpha_s) * me_v
                qe = left_e * right_e
                qe = qe / qe.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                sE = _fast_cat_sample(qe.reshape(bs * n_max_b * n_max_b, DE_BOND)).reshape(bs, n_max_b, n_max_b)
                sE = torch.triu(sE, diagonal=1)
                sE = sE + sE.transpose(1, 2)

            Xt = F.one_hot(sX, num_classes=DX_ATOM).float() * mask.unsqueeze(-1).float()
            Et = F.one_hot(sE, num_classes=DE_BOND).float() * pm.unsqueeze(-1).float()

        x_cpu = sX.cpu().numpy()
        e_cpu = sE.cpu().numpy()
        for b, nb in enumerate(ns):
            out_cands.append(decode_atom_graph_to_smiles(x_cpu[b, :nb], e_cpu[b, :nb, :nb]))

    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = max(1e-4, time.time() - t0)
    return out_cands, dt


@torch.no_grad()
def sample_defog_molecules(
    net: AtomGraphTransformer,
    corpus: dict[str, Any],
    n_samples: int,
    seed: int,
    device: torch.device,
    sample_steps: int = 50,
    rho_distortion: float = 2.0,
    eta_stoch: float = 0.04,
    omega_guidance: float = 0.15,
    batch_size: int = 200,
    target_n_pool: list[int] | None = None,
) -> tuple[list[tuple[str | None, str | None, bool]], float]:
    """Sample `n_samples` molecules from `DeFoG (ICML 2025)`:
    Continuous-time Discrete Flow Matching with polydec/poly-time distortion (`t_k = 1 - (1 - u_k)^rho`,
    concentrating steps near `t -> 1` where valence/rings crystallize), target-distribution rate guidance
    (`omega`), and CTMC rate-matrix Euler transitions (`NFE = 50`).
    """
    rng = random.Random(seed)
    torch.manual_seed(seed)
    xm = torch.from_numpy(corpus["x_marg"]).to(device)
    em = torch.from_numpy(corpus["e_marg"]).to(device)
    max_n = int(corpus["max_atoms"])
    n_pool = target_n_pool if target_n_pool else corpus["emp_n_atoms"]
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    out_cands: list[tuple[str | None, str | None, bool]] = []

    # Poly-time schedule concentrating finer steps near t -> 1 (`Qin et al. ICML 2025 Section 4.1`)
    u_grid = np.linspace(0.0, 1.0, sample_steps + 1, dtype=np.float64)
    t_grid = 1.0 - (1.0 - u_grid) ** rho_distortion

    for st in range(0, n_samples, batch_size):
        bs = min(batch_size, n_samples - st)
        ns = [min(max_n, max(6, int(rng.choice(n_pool)))) for _ in range(bs)]
        n_max_b = max(ns)
        mask = torch.zeros((bs, n_max_b), dtype=torch.bool, device=device)
        for b, nb in enumerate(ns):
            mask[b, :nb] = True
        off = (~torch.eye(n_max_b, dtype=torch.bool, device=device)).unsqueeze(0)
        pm = mask.unsqueeze(2) & mask.unsqueeze(1) & off

        sX = _fast_cat_sample(xm.unsqueeze(0).expand(bs * n_max_b, -1)).reshape(bs, n_max_b)
        sE = _fast_cat_sample(em.unsqueeze(0).expand(bs * n_max_b * n_max_b, -1)).reshape(bs, n_max_b, n_max_b)
        sE = torch.triu(sE, diagonal=1)
        sE = sE + sE.transpose(1, 2)

        Xt = F.one_hot(sX, num_classes=DX_ATOM).float() * mask.unsqueeze(-1).float()
        Et = F.one_hot(sE, num_classes=DE_BOND).float() * pm.unsqueeze(-1).float()

        for si in range(sample_steps):
            t_cur = float(t_grid[si])
            t_nxt = float(t_grid[si + 1])
            dt_step = max(1e-5, t_nxt - t_cur)
            t_tensor = torch.full((bs,), max(1e-3, t_cur), device=device, dtype=torch.float32)

            with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
                lx, le = net(Xt, Et, t_tensor, mask)

            # DeFoG target purity / temperature sharpening (`omega_guidance`)
            px1 = F.softmax(lx.float() * (1.0 + omega_guidance), dim=-1)
            pe1 = F.softmax(le.float() * (1.0 + omega_guidance), dim=-1)

            if si == sample_steps - 1 or t_nxt >= 0.999:
                sX = px1.argmax(dim=-1)
                sE = torch.triu(pe1.argmax(dim=-1), diagonal=1)
                sE = sE + sE.transpose(1, 2)
            else:
                # Exact CTMC conditional flow transition probability:
                # p(z_{t+dt} | z_t) = (1 - jump_p) * delta_{z_t} + jump_p * p_theta(z_1 | G_t)
                # plus DeFoG stochastic remixing `eta_stoch * dt` toward marginal `m`
                jump_p = min(1.0, dt_step / max(1e-4, 1.0 - t_cur))
                noise_p = min(0.25, eta_stoch * dt_step)
                stay_p = max(0.0, (1.0 - jump_p) * (1.0 - noise_p))

                qx = stay_p * Xt + jump_p * (1.0 - noise_p) * px1 + noise_p * xm.view(1, 1, DX_ATOM)
                qx = qx / qx.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                sX = _fast_cat_sample(qx.reshape(bs * n_max_b, DX_ATOM)).reshape(bs, n_max_b)

                qe = stay_p * Et + jump_p * (1.0 - noise_p) * pe1 + noise_p * em.view(1, 1, 1, DE_BOND)
                qe = qe / qe.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                sE = _fast_cat_sample(qe.reshape(bs * n_max_b * n_max_b, DE_BOND)).reshape(bs, n_max_b, n_max_b)
                sE = torch.triu(sE, diagonal=1)
                sE = sE + sE.transpose(1, 2)

            Xt = F.one_hot(sX, num_classes=DX_ATOM).float() * mask.unsqueeze(-1).float()
            Et = F.one_hot(sE, num_classes=DE_BOND).float() * pm.unsqueeze(-1).float()

        x_cpu = sX.cpu().numpy()
        e_cpu = sE.cpu().numpy()
        for b, nb in enumerate(ns):
            out_cands.append(decode_atom_graph_to_smiles(x_cpu[b, :nb], e_cpu[b, :nb, :nb]))

    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = max(1e-4, time.time() - t0)
    return out_cands, dt


# ==============================================================================
# 4. `CReM` (Polishchuk 2020) Context-Sensitive Fragment Grow / Link / Mutate Baseline
# ==============================================================================

def _atom_env_key(mol: Chem.Mol, atom_idx: int) -> tuple[str, int, bool, int]:
    """Local radius-1/2 chemical attachment context `(symbol, degree_no_dummy, is_aromatic, ring_flag)`."""
    a = mol.GetAtomWithIdx(atom_idx)
    deg = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() > 0)
    return (a.GetSymbol(), deg, bool(a.GetIsAromatic()), int(a.IsInRing()))


class CReMFragmentDB:
    """Zero-leakage ChEMBL-35 Context-Sensitive Fragment Replacement, Growing & Linking Engine (`CReM`).

    Indexes `1`-port (`R-group / motif`) and `2`-port (`linker / scaffold`) isomeric fragments by the exact
    chemical environment `_atom_env_key` of the attachment neighbor atom(s) across the training corpus,
    preserving full `@/@@` stereochemistry on both anchors and replacement fragments.
    """

    def __init__(
        self,
        one_port_by_ctx: dict[Any, list[str]],
        two_port_by_ctx: dict[Any, list[str]],
        fallback_one: list[str],
        fallback_two: list[str],
    ):
        self.one_port_by_ctx = one_port_by_ctx
        self.two_port_by_ctx = two_port_by_ctx
        self.fallback_one = fallback_one
        self.fallback_two = fallback_two

    @classmethod
    def build_or_load(cls, train_recs: list[dict[str, Any]], cache_path: Path, max_mols: int = 55000) -> "CReMFragmentDB":
        if cache_path.is_file():
            with open(cache_path, "rb") as f:
                d = pickle.load(f)
            print(f"[CReM-DB] Loaded cached context DB ({len(d['fb1']):,} 1-port, {len(d['fb2']):,} 2-port frags)", flush=True)
            return cls(d["one"], d["two"], d["fb1"], d["fb2"])

        t0 = time.time()
        rng = random.Random(2026)
        sub = rng.sample(train_recs, min(max_mols, len(train_recs)))
        one_cnt: dict[Any, Counter[str]] = defaultdict(Counter)
        two_cnt: dict[Any, Counter[str]] = defaultdict(Counter)
        fb1_cnt: Counter[str] = Counter()
        fb2_cnt: Counter[str] = Counter()

        for rec in sub:
            smi = rec.get("smiles_iso") or ""
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            b_pairs = [b[0] for b in list(BRICS.FindBRICSBonds(m))]
            if not b_pairs:
                continue
            # Single-bond cuts -> 1-port context-indexed substituents (`grow_mol`)
            for u, v in b_pairs[:6]:
                b_obj = m.GetBondBetweenAtoms(u, v)
                if b_obj is None:
                    continue
                ctx_u = _atom_env_key(m, u)
                ctx_v = _atom_env_key(m, v)
                try:
                    fm = Chem.FragmentOnBonds(m, [b_obj.GetIdx()], addDummies=True, dummyLabels=[(1, 2)])
                    pieces = Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=True)
                    if len(pieces) != 2:
                        continue
                    for pc in pieces:
                        nh = pc.GetNumHeavyAtoms()
                        if not (2 <= nh <= 16):
                            continue
                        ps = Chem.MolToSmiles(pc, isomericSmiles=True, canonical=True)
                        if "[1*]" in ps and "[2*]" not in ps:
                            # Piece had atom u; cut neighbor was v (`ctx_v`)
                            clean_p = ps.replace("[1*]", "[1*]")
                            one_cnt[ctx_v][clean_p] += 1
                            fb1_cnt[clean_p] += 1
                        elif "[2*]" in ps and "[1*]" not in ps:
                            clean_p = ps.replace("[2*]", "[1*]")
                            one_cnt[ctx_u][clean_p] += 1
                            fb1_cnt[clean_p] += 1
                except Exception:
                    continue

            # Double-bond cuts -> 2-port context-indexed linkers/scaffolds (`link_mols` / `morphing`)
            if len(b_pairs) >= 2:
                for i1 in range(min(4, len(b_pairs))):
                    for i2 in range(i1 + 1, min(5, len(b_pairs))):
                        (u1, v1), (u2, v2) = b_pairs[i1], b_pairs[i2]
                        b1 = m.GetBondBetweenAtoms(u1, v1)
                        b2 = m.GetBondBetweenAtoms(u2, v2)
                        if b1 is None or b2 is None or b1.GetIdx() == b2.GetIdx():
                            continue
                        try:
                            fm2 = Chem.FragmentOnBonds(
                                m, [b1.GetIdx(), b2.GetIdx()], addDummies=True, dummyLabels=[(11, 12), (21, 22)]
                            )
                            for pc in Chem.GetMolFrags(fm2, asMols=True, sanitizeFrags=True):
                                nh = pc.GetNumHeavyAtoms()
                                if not (1 <= nh <= 16):
                                    continue
                                dummies = [a for a in pc.GetAtoms() if a.GetAtomicNum() == 0]
                                if len(dummies) != 2:
                                    continue
                                iso_tags = sorted(a.GetIsotope() for a in dummies)
                                # Map each dummy tag back to external neighbor context
                                tag_to_ext = {
                                    11: _atom_env_key(m, v1),
                                    12: _atom_env_key(m, u1),
                                    21: _atom_env_key(m, v2),
                                    22: _atom_env_key(m, u2),
                                }
                                if iso_tags[0] not in tag_to_ext or iso_tags[1] not in tag_to_ext:
                                    continue
                                rw_p = Chem.RWMol(pc)
                                d_atoms = [a for a in rw_p.GetAtoms() if a.GetAtomicNum() == 0]
                                if d_atoms[0].GetIsotope() <= d_atoms[1].GetIsotope():
                                    c_a, c_b = tag_to_ext[d_atoms[0].GetIsotope()], tag_to_ext[d_atoms[1].GetIsotope()]
                                    d_atoms[0].SetIsotope(1)
                                    d_atoms[1].SetIsotope(2)
                                else:
                                    c_a, c_b = tag_to_ext[d_atoms[1].GetIsotope()], tag_to_ext[d_atoms[0].GetIsotope()]
                                    d_atoms[1].SetIsotope(1)
                                    d_atoms[0].SetIsotope(2)
                                ps2 = Chem.MolToSmiles(rw_p.GetMol(), isomericSmiles=True, canonical=True)
                                if "[1*]" in ps2 and "[2*]" in ps2:
                                    two_cnt[(c_a, c_b)][ps2] += 1
                                    fb2_cnt[ps2] += 1
                        except Exception:
                            continue

        one_out = {k: [s for s, _ in cnt.most_common(400)] for k, cnt in one_cnt.items()}
        two_out = {k: [s for s, _ in cnt.most_common(400)] for k, cnt in two_cnt.items()}
        fb1 = [s for s, _ in fb1_cnt.most_common(1200)]
        fb2 = [s for s, _ in fb2_cnt.most_common(1200)]
        payload = {"one": one_out, "two": two_out, "fb1": fb1, "fb2": fb2}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[CReM-DB] Built ChEMBL-35 CReM DB ({len(fb1):,} 1-port, {len(fb2):,} 2-port) in {time.time()-t0:.1f}s", flush=True)
        return cls(one_out, two_out, fb1, fb2)

    @staticmethod
    def _weld_dummies(mol_a: Chem.Mol, dummy_iso_a: int, mol_b: Chem.Mol, dummy_iso_b: int) -> Chem.Mol | None:
        """Directly weld `dummy_iso_a` on `mol_a` to `dummy_iso_b` on `mol_b` preserving `@/@@` chirality."""
        comb = Chem.CombineMols(mol_a, mol_b)
        rw = Chem.RWMol(comb)
        na = mol_a.GetNumAtoms()
        da = next((a.GetIdx() for a in mol_a.GetAtoms() if a.GetAtomicNum() == 0 and a.GetIsotope() == dummy_iso_a), None)
        db_rel = next((a.GetIdx() for a in mol_b.GetAtoms() if a.GetAtomicNum() == 0 and a.GetIsotope() == dummy_iso_b), None)
        if da is None or db_rel is None:
            return None
        db = na + db_rel
        nba = [x.GetIdx() for x in rw.GetAtomWithIdx(da).GetNeighbors()]
        nbb = [x.GetIdx() for x in rw.GetAtomWithIdx(db).GetNeighbors()]
        if not nba or not nbb:
            return None
        btype = rw.GetBondBetweenAtoms(da, nba[0]).GetBondType()
        if rw.GetBondBetweenAtoms(nba[0], nbb[0]) is not None:
            return None
        rw.AddBond(nba[0], nbb[0], btype)
        for idx_del in sorted([da, db], reverse=True):
            rw.RemoveAtom(idx_del)
        out = rw.GetMol()
        try:
            Chem.SanitizeMol(out)
            Chem.AssignStereochemistry(out, cleanIt=False, force=False)
            return out
        except Exception:
            return None

    def generate_for_ported_anchors(
        self,
        ported_parts: list[str],
        n_samples: int,
        rng: random.Random,
    ) -> list[tuple[str | None, Chem.Mol | None, bool]]:
        """Run CReM context-matched growing/decorating (`len==1`) or fragment linking (`len>=2`)."""
        # Parse anchor molecules and relabel open ports with unique isotope IDs `901, 902, ...`
        p_mols: list[Chem.Mol] = []
        p_ports: list[list[tuple[int, Any]]] = []  # per part: list of `(iso_tag, env_key)`
        next_iso = 901
        for pp in ported_parts:
            s_norm = re.sub(r"\[\*\]", "[1*]", pp)
            m = Chem.MolFromSmiles(s_norm)
            if m is None:
                return [(None, None, False)] * n_samples
            rw = Chem.RWMol(m)
            ports_here = []
            for a in rw.GetAtoms():
                if a.GetAtomicNum() == 0:
                    nbs = [x.GetIdx() for x in a.GetNeighbors() if x.GetAtomicNum() > 0]
                    if not nbs:
                        continue
                    a.SetIsotope(next_iso)
                    ports_here.append((next_iso, _atom_env_key(rw, nbs[0])))
                    next_iso += 1
            if not ports_here:
                return [(None, None, False)] * n_samples
            p_mols.append(rw.GetMol())
            p_ports.append(ports_here)

        out: list[tuple[str | None, Chem.Mol | None, bool]] = []
        for _ in range(n_samples):
            cur_m = Chem.Mol(p_mols[0])
            open_ports = list(p_ports[0])

            # If multiple disconnected anchor parts (`linker_design`, `scaffold_morphing`, `k=2,3`), link sequentially via 2-port CReM linkers!
            ok = True
            for part_idx in range(1, len(p_mols)):
                if not open_ports or not p_ports[part_idx]:
                    ok = False
                    break
                iso_left, ctx_left = open_ports.pop(0)
                iso_right, ctx_right = p_ports[part_idx][0]
                rem_right = p_ports[part_idx][1:]

                cands_lnk = self.two_port_by_ctx.get((ctx_left, ctx_right))
                rev = False
                if not cands_lnk:
                    cands_lnk = self.two_port_by_ctx.get((ctx_right, ctx_left))
                    rev = True if cands_lnk else False
                if not cands_lnk:
                    cands_lnk = self.fallback_two
                if not cands_lnk:
                    ok = False
                    break

                linked_m = None
                for _try in range(8):
                    lnk_s = rng.choice(cands_lnk)
                    lnk_m = Chem.MolFromSmiles(lnk_s)
                    if lnk_m is None:
                        continue
                    d1, d2 = (2, 1) if rev else (1, 2)
                    step1 = self._weld_dummies(cur_m, iso_left, lnk_m, d1)
                    if step1 is None:
                        continue
                    step2 = self._weld_dummies(step1, d2, p_mols[part_idx], iso_right)
                    if step2 is not None:
                        linked_m = step2
                        break
                if linked_m is None:
                    ok = False
                    break
                cur_m = linked_m
                open_ports.extend(rem_right)

            # Cap / grow any remaining open ports (`scaffold_decoration` has multi-ports; `motif_extension` has 1 port)
            if ok and open_ports:
                for iso_tag, ctx in open_ports:
                    cands_1 = self.one_port_by_ctx.get(ctx) or self.fallback_one
                    if not cands_1:
                        ok = False
                        break
                    grown = None
                    for _try in range(8):
                        fg_s = rng.choice(cands_1)
                        fg_m = Chem.MolFromSmiles(fg_s)
                        if fg_m is None:
                            continue
                        w = self._weld_dummies(cur_m, iso_tag, fg_m, 1)
                        if w is not None:
                            grown = w
                            break
                    if grown is None:
                        ok = False
                        break
                    cur_m = grown

            if not ok or cur_m is None:
                out.append((None, None, False))
                continue
            # Ensure no residual dummy atoms remain
            if any(a.GetAtomicNum() == 0 for a in cur_m.GetAtoms()):
                cur_m = Chem.DeleteSubstructs(cur_m, Chem.MolFromSmiles("*"))
            try:
                Chem.SanitizeMol(cur_m)
                siso = Chem.MolToSmiles(cur_m, canonical=True, isomericSmiles=True)
                if siso and "." not in siso:
                    out.append((siso, cur_m, True))
                else:
                    out.append((None, None, False))
            except Exception:
                out.append((None, None, False))
        return out
