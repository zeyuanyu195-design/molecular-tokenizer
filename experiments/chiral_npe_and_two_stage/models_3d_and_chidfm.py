"""Authentic 3D Coordinate Diffusion (`E(3)-EDM`, `E(3)-MiDi`, `SE(3)-Chiral-MiDi`) &
Atom-Level Chiral Discrete Flow Matching (`ChiDFM`) for Module 3 First-Principles Comparison.

Directly tests Professor Gang Liu's Question 4:
  "Another perspective: we could model molecules in 3D, where chirality may be implicitly captured
   without explicit treatment. How can we justify our model, both theoretically and experimentally,
   in comparison with these 3D models?"

Models implemented under strictly aligned training data & parameter controls:
  1. `E3EDM3DDiffusion` (`E(3)-EDM`, Hoogeboom et al., ICML 2022):
     All-atom `(X_all, R_3D)` zero-CoM $E(3)$-equivariant EGNN diffusion + 3D bond perception
     (`rdDetermineBonds` + covalent-radii fallback) + `AssignStereochemistryFrom3D`.
     Mathematically $O(3)$-equivariant (`det Q = +-1`) -> guaranteed `50:50` racemic blindness (`ee -> 0%`).
  2. `MiDi3DGraphDiffusion(enable_se3_cross=False)` (`E(3)-MiDi`, Vignac et al., ECML-PKDD 2023):
     Mixed 2D+3D heavy-atom `(X, E, R_3D)` $E(3)$-equivariant diffusion + `AssignStereochemistryFrom3D`.
     Eliminates pure-XYZ missing-H bond-inference failure, yet remains $O(3)$ mirror-blind (`ee -> 0%`).
  3. `MiDi3DGraphDiffusion(enable_se3_cross=True)` (`SE(3)-Chiral-MiDi`):
     Reflection-asymmetric $SO(3)$-equivariant (`det Q = +1` only) 2D+3D diffusion incorporating
     cross-product vector updates `(r_j - r_i) x (r_k - r_i)` and signed pyramidal volume features.
     Breaks mirror symmetry in 3D, isolating conformer-configuration entanglement & atom-graph fragility.
  4. `ChiDFMAtomFlowModel` (`ChiDFM`, 2025/2026 `XESy` Chiral Discrete Flow Matching):
     Atom-level 3-channel `(X, E, S_chiral in {None, R, S})` continuous-time discrete flow matching
     (`kappa(t) = t^2`, 50-step CTMC Euler jump integration), isolating motif-level `Chiral-NPE`
     compression & local half-edge parity vs atom-level dense graphs & global CIP sensitivity.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdDetermineBonds
from torch.utils.data import DataLoader, Dataset

from ablation_models import SinusoidalTimestepEmbedder, cosine_alpha_bar_schedule, fast_categorical_sample
from lit2026_external_models import (
    ATOM_MAX_VALENCE,
    ATOM_STATE_TO_ID,
    ATOM_STATES,
    BOND_TYPE_TO_ID,
    DE_BOND,
    DX_ATOM,
    ID_TO_BOND_TYPE,
)

RDLogger.DisableLog("rdApp.*")

ALL_ATOM_ELEMS = ("H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I")
ALL_ELEM_TO_ID = {el: i for i, el in enumerate(ALL_ATOM_ELEMS)}
DX_ALL_ELEM = len(ALL_ATOM_ELEMS)
COORD_SCALE = 2.6  # Angstroms -> ~unit variance

# Standard EDM covalent single/double/triple distance thresholds (Angstroms) for fallback bond lookup
COVALENT_RADII = {
    "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "P": 1.07, "S": 1.05, "Cl": 1.02, "Br": 1.20, "I": 1.39,
}
MAX_ELEM_VALENCE = {"H": 1, "C": 4, "N": 4, "O": 2, "F": 1, "P": 5, "S": 6, "Cl": 1, "Br": 1, "I": 1}


def remove_mean_with_mask(x: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    """Project `(B, N, 3)` coordinates onto the zero-Center-of-Mass subspace over active atoms."""
    m = node_mask.unsqueeze(-1).float()
    denom = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean = (x * m).sum(dim=1, keepdim=True) / denom
    return (x - mean) * m


def extract_primary_cip_label(smi: str) -> str | None:
    """Return `'R'` or `'S'` if molecule has >=1 assigned tetrahedral stereocenter (using canonical first center), else `None`."""
    if not smi or "." in smi:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    centers = Chem.FindMolChiralCenters(m, includeUnassigned=False, useLegacyImplementation=False)
    rs = [lbl for (_idx, lbl) in centers if lbl in ("R", "S")]
    if not rs:
        return None
    return rs[0]


def invert_all_tetrahedral_centers(smi: str) -> str | None:
    """Return exact mirror-image enantiomer SMILES by inverting all `@ <-> @@` tetrahedral tags."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    rw = Chem.Mol(m)
    flipped = False
    for a in rw.GetAtoms():
        ct = a.GetChiralTag()
        if ct == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
            flipped = True
        elif ct == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
            flipped = True
    if not flipped:
        return None
    try:
        Chem.SanitizeMol(rw)
        return Chem.MolToSmiles(rw, canonical=True, isomericSmiles=True)
    except Exception:
        return None


# ==============================================================================
# 1. 3D Conformer + 2D Chiral Graph Encoding & Decoding
# ==============================================================================

def encode_molecule_3d_and_chiral_graph(
    smi: str,
    max_heavy: int = 34,
    max_all_atoms: int = 62,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Embed molecule in 3D via `ETKDGv3(enforceChirality=True) + MMFF94` and extract:
      - All-atom 3D representation `(all_elem_ids [N_all], all_coords [N_all, 3])` for `E(3)-EDM`
      - Heavy-atom 2D+3D representation `(x_ids [N_h], edges [M, 3], heavy_coords [N_h, 3], cip_ids [N_h])`
        for `E(3)-MiDi`, `SE(3)-Chiral-MiDi`, and `ChiDFM`.
    """
    if not smi or "." in smi:
        return None
    m0 = Chem.MolFromSmiles(smi)
    if m0 is None:
        return None
    m0 = Chem.RemoveHs(m0)
    nh = m0.GetNumAtoms()
    if nh < 3 or nh > max_heavy:
        return None

    Chem.AssignStereochemistry(m0, cleanIt=True, force=True)
    canon_iso = Chem.MolToSmiles(m0, canonical=True, isomericSmiles=True)
    m = Chem.MolFromSmiles(canon_iso)
    if m is None:
        return None
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)

    # Extract per-heavy-atom CIP labels (`0=None, 1=R, 2=S`) BEFORE Kekulization
    cip_map = dict(Chem.FindMolChiralCenters(m, includeUnassigned=False, useLegacyImplementation=False))
    cip_ids = np.zeros((m.GetNumAtoms(),), dtype=np.uint8)
    for aidx, lbl in cip_map.items():
        if lbl == "R":
            cip_ids[int(aidx)] = 1
        elif lbl == "S":
            cip_ids[int(aidx)] = 2

    # Kekulize heavy-atom graph for `MiDi` & `ChiDFM`
    mk = Chem.Mol(m)
    try:
        Chem.Kekulize(mk, clearAromaticFlags=True)
    except Exception:
        return None

    x_ids = np.zeros((nh,), dtype=np.uint8)
    for idx, a in enumerate(mk.GetAtoms()):
        sym = a.GetSymbol()
        chg = int(a.GetFormalCharge())
        num_h = int(a.GetTotalNumHs()) if sym in ("N", "S") else 0
        if sym == "N" and chg == 0:
            num_h = min(2, max(0, num_h))
        elif sym == "N" and chg == 1:
            num_h = min(1, max(0, num_h))
        elif sym == "S" and chg == 0:
            num_h = min(1, max(0, num_h))
        else:
            num_h = 0
        st = (sym, chg, num_h)
        if st not in ATOM_STATE_TO_ID:
            st_fb = (sym, 0, 0)
            if st_fb not in ATOM_STATE_TO_ID:
                return None
            st = st_fb
        x_ids[idx] = ATOM_STATE_TO_ID[st]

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

    # 3D embedding with explicit hydrogens (`AddHs` keeps heavy atoms at indices `0..nh-1`!)
    mh = Chem.AddHs(m)
    n_all = mh.GetNumAtoms()
    if n_all > max_all_atoms:
        return None
    all_elems = np.zeros((n_all,), dtype=np.uint8)
    for idx, a in enumerate(mh.GetAtoms()):
        sym = a.GetSymbol()
        if sym not in ALL_ELEM_TO_ID:
            return None
        all_elems[idx] = ALL_ELEM_TO_ID[sym]

    ps = AllChem.ETKDGv3()
    ps.randomSeed = int(seed)
    ps.enforceChirality = True
    ps.useSmallRingTorsions = True
    cid = AllChem.EmbedMolecule(mh, ps)
    if cid < 0:
        ps2 = AllChem.ETKDGv3()
        ps2.randomSeed = int(seed + 17)
        ps2.enforceChirality = True
        ps2.useRandomCoords = True
        cid = AllChem.EmbedMolecule(mh, ps2)
        if cid < 0:
            return None
    try:
        AllChem.MMFFOptimizeMolecule(mh, maxIters=100)
    except Exception:
        pass

    conf = mh.GetConformer()
    coords_all = np.zeros((n_all, 3), dtype=np.float32)
    for idx in range(n_all):
        p = conf.GetAtomPosition(idx)
        coords_all[idx] = (float(p.x), float(p.y), float(p.z))
    coords_all -= coords_all.mean(axis=0, keepdims=True)
    coords_heavy = coords_all[:nh].copy()
    coords_heavy -= coords_heavy.mean(axis=0, keepdims=True)

    return {
        "smiles_iso": canon_iso,
        "smiles_2d": Chem.MolToSmiles(m, canonical=True, isomericSmiles=False),
        "primary_cip": extract_primary_cip_label(canon_iso),
        "x_heavy": x_ids,
        "edges": e_arr,
        "coords_heavy": coords_heavy,
        "cip_ids": cip_ids,
        "all_elems": all_elems,
        "coords_all": coords_all,
    }


def decode_edm_all_atom_3d(
    elem_ids: np.ndarray,
    coords: np.ndarray,
) -> tuple[str | None, bool]:
    """Decode all-atom 3D point cloud `(elem_ids [N_all], coords [N_all, 3])` via:
       1) Primary RDKit `rdDetermineBonds.DetermineBonds` + `AssignStereochemistryFrom3D`
       2) EDM covalent-distance bond-order lookup fallback + `AssignStereochemistryFrom3D`.
       Returns `(canon_isomeric_smiles, is_strict_single_comp)`.
    """
    n = len(elem_ids)
    if n < 3:
        return None, False
    syms = [ALL_ATOM_ELEMS[int(i)] for i in elem_ids]
    if all(s == "H" for s in syms):
        return None, False

    # 1. Try official RDKit XYZ -> DetermineBonds (charge=0)
    xyz_lines = [str(n), "edm_3d"]
    for s, (px, py, pz) in zip(syms, coords):
        if not (np.isfinite(px) and np.isfinite(py) and np.isfinite(pz)):
            return None, False
        xyz_lines.append(f"{s} {float(px):.4f} {float(py):.4f} {float(pz):.4f}")
    raw = Chem.MolFromXYZBlock("\n".join(xyz_lines))
    if raw is not None:
        try:
            rdDetermineBonds.DetermineBonds(raw, charge=0)
            Chem.SanitizeMol(raw)
            Chem.AssignStereochemistryFrom3D(raw)
            clean = Chem.RemoveHs(raw)
            Chem.SanitizeMol(clean)
            siso = Chem.MolToSmiles(clean, canonical=True, isomericSmiles=True)
            if siso:
                is_st = ("." not in siso) and clean.GetNumAtoms() >= 3
                if is_st:
                    return siso, True
        except Exception:
            pass

    # 2. EDM covalent-radius distance table (Hoogeboom et al., ICML 2022 Table 7 margins)
    rw = Chem.RWMol()
    conf = Chem.Conformer(n)
    for i, (s, (px, py, pz)) in enumerate(zip(syms, coords)):
        rw.AddAtom(Chem.Atom(s))
        conf.SetAtomPosition(i, (float(px), float(py), float(pz)))
    rw.AddConformer(conf, assignId=True)

    cand_pairs = []
    for i in range(n):
        ri = COVALENT_RADII[syms[i]]
        for j in range(i + 1, n):
            if syms[i] == "H" and syms[j] == "H":
                continue
            d = float(np.linalg.norm(coords[i] - coords[j]))
            r_sum = ri + COVALENT_RADII[syms[j]]
            if d <= r_sum + 0.30:
                # Infer bond order from bond-length contraction (EDM / QM9 / GEOM-Drugs rules)
                bo = 1
                if syms[i] != "H" and syms[j] != "H":
                    if d < r_sum - 0.24:
                        bo = 3
                    elif d < r_sum - 0.11:
                        bo = 2
                cand_pairs.append((d, i, j, bo))

    cand_pairs.sort(key=lambda x: x[0])
    used_val = [0] * n
    for _d, i, j, bo in cand_pairs:
        rem_i = MAX_ELEM_VALENCE[syms[i]] - used_val[i]
        rem_j = MAX_ELEM_VALENCE[syms[j]] - used_val[j]
        act_bo = min(bo, rem_i, rem_j)
        if act_bo >= 1:
            bt = ID_TO_BOND_TYPE[act_bo]
            rw.AddBond(i, j, bt)
            used_val[i] += act_bo
            used_val[j] += act_bo

    try:
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistryFrom3D(mol)
        clean = Chem.RemoveHs(mol)
        Chem.SanitizeMol(clean)
        siso = Chem.MolToSmiles(clean, canonical=True, isomericSmiles=True)
        if not siso:
            return None, False
        is_st = ("." not in siso) and clean.GetNumAtoms() >= 3
        lg = siso if is_st else max(siso.split("."), key=len)
        return lg, is_st
    except Exception:
        return None, False


def decode_midi_2d3d_to_smiles(
    x_ids: np.ndarray,
    e_mat: np.ndarray,
    coords_heavy: np.ndarray,
) -> tuple[str | None, bool]:
    """Decode `MiDi` `(X_heavy, E_heavy, R_3D)` via RDKit Kekule construction + `AssignStereochemistryFrom3D`."""
    n = len(x_ids)
    if n < 3:
        return None, False
    if not np.all(np.isfinite(coords_heavy)):
        return None, False
    rw = Chem.RWMol()
    conf = Chem.Conformer(n)
    for idx, aid in enumerate(x_ids):
        sym, chg, _nh = ATOM_STATES[int(aid)]
        a = Chem.Atom(sym)
        a.SetFormalCharge(int(chg))
        # Official MiDi / ChiDFM RDKit molecule builder (`rdkit_functions.py`): infer implicit Hs from heavy-atom bond valency
        rw.AddAtom(a)
        px, py, pz = coords_heavy[idx]
        conf.SetAtomPosition(idx, (float(px), float(py), float(pz)))
    for i in range(n):
        for j in range(i + 1, n):
            b = int(e_mat[i, j])
            if b in ID_TO_BOND_TYPE:
                rw.AddBond(i, j, ID_TO_BOND_TYPE[b])
    rw.AddConformer(conf, assignId=True)
    try:
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistryFrom3D(mol)
        siso = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if not siso:
            return None, False
        is_st = ("." not in siso)
        lg = siso if is_st else max(siso.split("."), key=len)
        return lg, is_st
    except Exception:
        return None, False


def decode_chidfm_to_smiles(
    x_ids: np.ndarray,
    e_mat: np.ndarray,
    s_ids: np.ndarray,
) -> tuple[str | None, bool]:
    """Decode `ChiDFM` `(X, E, S_chiral in {0=None, 1=R, 2=S})` into canonical isomeric SMILES."""
    n = len(x_ids)
    if n < 3:
        return None, False
    rw = Chem.RWMol()
    for aid in x_ids:
        sym, chg, _nh = ATOM_STATES[int(aid)]
        a = Chem.Atom(sym)
        a.SetFormalCharge(int(chg))
        # Official ChiDFM RDKit molecule builder (`src/analysis/rdkit_functions.py` lines 455-480): infer implicit Hs from heavy-atom bonds
        rw.AddAtom(a)
    for i in range(n):
        for j in range(i + 1, n):
            b = int(e_mat[i, j])
            if b in ID_TO_BOND_TYPE:
                rw.AddBond(i, j, ID_TO_BOND_TYPE[b])
    try:
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        # Identify true topological stereocenters and set CW / CCW to match predicted CIP R/S
        cand_centers = dict(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False))
        for aidx in cand_centers:
            pred_s = int(s_ids[aidx]) if aidx < len(s_ids) else 0
            if pred_s in (1, 2):
                target_cip = "R" if pred_s == 1 else "S"
                atom = mol.GetAtomWithIdx(int(aidx))
                atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
                Chem.AssignStereochemistry(mol, cleanIt=False, force=True)
                cur_cip = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else ""
                if cur_cip and cur_cip != target_cip:
                    atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
                    Chem.AssignStereochemistry(mol, cleanIt=False, force=True)
        siso = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if not siso:
            return None, False
        is_st = ("." not in siso)
        lg = siso if is_st else max(siso.split("."), key=len)
        return lg, is_st
    except Exception:
        return None, False


# ==============================================================================
# 2. Model A: `E(3)-EDM` (Hoogeboom et al., ICML 2022 All-Atom 3D EGNN Diffusion)
# ==============================================================================

class EGNN3DLayer(nn.Module):
    """Exact $O(3)$-equivariant EGNN message-passing block (`det Q = +-1` equivariant)."""

    def __init__(self, d_h: int = 192, n_rbf: int = 16):
        super().__init__()
        self.n_rbf = n_rbf
        self.register_buffer("rbf_centers", torch.linspace(0.0, 3.5, n_rbf))
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * d_h + n_rbf + 1, d_h),
            nn.SiLU(),
            nn.Linear(d_h, d_h),
            nn.SiLU(),
        )
        self.edge_gate = nn.Sequential(nn.Linear(d_h, 1), nn.Sigmoid())
        self.coord_mlp = nn.Sequential(
            nn.Linear(d_h, d_h // 2),
            nn.SiLU(),
            nn.Linear(d_h // 2, 1, bias=False),
        )
        nn.init.zeros_(self.coord_mlp[-1].weight)
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * d_h, d_h),
            nn.SiLU(),
            nn.Linear(d_h, d_h),
        )
        self.norm = nn.LayerNorm(d_h)

    def forward(self, h: torch.Tensor, r: torch.Tensor, node_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, D = h.shape
        off_diag = ~torch.eye(N, dtype=torch.bool, device=h.device).unsqueeze(0)
        pair_mask = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off_diag).unsqueeze(-1).float()

        diff = r.unsqueeze(2) - r.unsqueeze(1)  # (B, N, N, 3)
        dist2 = (diff * diff).sum(dim=-1, keepdim=True)
        dist = torch.sqrt(dist2 + 1e-8)
        rbf = torch.exp(-4.0 * (dist - self.rbf_centers.view(1, 1, 1, -1)) ** 2)

        hi = h.unsqueeze(2).expand(B, N, N, D)
        hj = h.unsqueeze(1).expand(B, N, N, D)
        m_ij = self.edge_mlp(torch.cat([hi, hj, dist2, rbf], dim=-1)) * pair_mask
        w_ij = self.edge_gate(m_ij) * pair_mask

        coord_w = torch.tanh(self.coord_mlp(m_ij)) * pair_mask
        unit_diff = diff / (dist + 0.05)
        dr = (coord_w * unit_diff).sum(dim=2) / pair_mask.sum(dim=2).clamp(min=1.0)
        r_out = remove_mean_with_mask(r + 0.35 * dr, node_mask)

        agg = (w_ij * m_ij).sum(dim=2)
        h_out = self.norm(h + self.node_mlp(torch.cat([h, agg], dim=-1))) * node_mask.unsqueeze(-1).float()
        return h_out, r_out


class E3EDM3DDiffusion(nn.Module):
    """All-atom $E(3)$-equivariant 3D Diffusion Model (`EDM`, Hoogeboom et al., ICML 2022)."""

    def __init__(self, d_elem: int = DX_ALL_ELEM, d_h: int = 192, n_layers: int = 6, timesteps: int = 250):
        super().__init__()
        self.d_elem = d_elem
        self.T = timesteps
        betas, alpha_bars = cosine_alpha_bar_schedule(timesteps)
        self.register_buffer("betas", torch.from_numpy(betas))
        self.register_buffer("alpha_bars", torch.from_numpy(alpha_bars))

        self.h_in = nn.Linear(d_elem, d_h)
        self.t_emb = SinusoidalTimestepEmbedder(d_h)
        self.len_emb = nn.Embedding(80, d_h)
        self.layers = nn.ModuleList([EGNN3DLayer(d_h=d_h) for _ in range(n_layers)])
        self.h_out = nn.Sequential(nn.LayerNorm(d_h), nn.SiLU(), nn.Linear(d_h, d_elem))

    def forward(
        self,
        h_noisy: torch.Tensor,
        r_noisy: torch.Tensor,
        node_mask: torch.Tensor,
        t_float: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lens = node_mask.sum(dim=-1).clamp(0, 79)
        cond = (self.t_emb(t_float) + self.len_emb(lens)).unsqueeze(1)
        h = (self.h_in(h_noisy) + cond) * node_mask.unsqueeze(-1).float()
        r = remove_mean_with_mask(r_noisy, node_mask)
        r_init = r
        for lyr in self.layers:
            h, r = lyr(h + 0.15 * cond * node_mask.unsqueeze(-1).float(), r, node_mask)
        eps_r_hat = remove_mean_with_mask(r - r_init, node_mask)
        logits_h0 = self.h_out(h)
        return logits_h0, eps_r_hat

    @torch.no_grad()
    def sample_batch(self, lengths: list[int], device: torch.device, sample_steps: int = 80) -> list[tuple[str | None, bool]]:
        B = len(lengths)
        if B == 0:
            return []
        N = max(lengths)
        arange = torch.arange(N, device=device).unsqueeze(0).expand(B, -1)
        len_t = torch.tensor(lengths, device=device, dtype=torch.long)
        node_mask = arange < len_t.unsqueeze(1)

        r_cur = remove_mean_with_mask(torch.randn((B, N, 3), device=device), node_mask)
        h_cur = torch.randn((B, N, self.d_elem), device=device) * node_mask.unsqueeze(-1).float()
        grid = np.linspace(0, self.T, sample_steps + 1, dtype=np.int64)

        for idx in reversed(range(sample_steps)):
            s_i = int(grid[idx])
            t_i = int(grid[idx + 1])
            ab_s = float(self.alpha_bars[s_i].item())
            ab_t = float(self.alpha_bars[t_i].item())
            t_vec = torch.full((B,), float(t_i), device=device)

            logits_h0, eps_r = self.forward(h_cur, r_cur, node_mask, t_vec)
            h0_prob = F.softmax(logits_h0, dim=-1)
            r0_hat = (r_cur - math.sqrt(max(1e-6, 1.0 - ab_t)) * eps_r) / math.sqrt(max(1e-4, ab_t))
            r0_hat = remove_mean_with_mask(r0_hat.clamp(-4.5, 4.5), node_mask)

            if s_i == 0:
                elem_ids = logits_h0.argmax(dim=-1).cpu().numpy()
                coords_np = (r0_hat * COORD_SCALE).cpu().numpy()
                out = []
                for b, Lb in enumerate(lengths):
                    out.append(decode_edm_all_atom_3d(elem_ids[b, :Lb], coords_np[b, :Lb]))
                return out

            # DDPM posterior step in zero-CoM 3D & continuous feature space
            a_ts = min(1.0, max(1e-5, ab_t / max(ab_s, 1e-6)))
            b_ts = 1.0 - a_ts
            c_r0 = math.sqrt(ab_s) * b_ts / max(1e-5, 1.0 - ab_t)
            c_rt = math.sqrt(a_ts) * (1.0 - ab_s) / max(1e-5, 1.0 - ab_t)
            sig = math.sqrt(max(1e-7, b_ts * (1.0 - ab_s) / max(1e-5, 1.0 - ab_t)))

            nz_r = remove_mean_with_mask(torch.randn_like(r_cur), node_mask)
            r_cur = remove_mean_with_mask(c_r0 * r0_hat + c_rt * r_cur + sig * nz_r, node_mask)
            h_cur = (c_r0 * h0_prob + c_rt * h_cur + sig * torch.randn_like(h_cur)) * node_mask.unsqueeze(-1).float()
        return []


# ==============================================================================
# 3. Model B & C: `E(3)-MiDi` (`enable_se3_cross=False`) & `SE(3)-Chiral-MiDi` (`True`)
# ==============================================================================

class MiDi2D3DBlock(nn.Module):
    """Joint 2D-Graph + 3D-Coordinate block; strictly $O(3)$-equivariant when `enable_se3_cross=False`,
    and strictly $SO(3)$-equivariant (reflection-breaking!) when `enable_se3_cross=True`."""

    def __init__(self, d_h: int = 192, d_e: int = 48, n_rbf: int = 12, enable_se3_cross: bool = False):
        super().__init__()
        self.enable_se3_cross = bool(enable_se3_cross)
        self.register_buffer("rbf_centers", torch.linspace(0.0, 3.5, n_rbf))
        self.e_mlp = nn.Sequential(
            nn.Linear(2 * d_h + d_e + n_rbf + 1, d_e),
            nn.SiLU(),
            nn.Linear(d_e, d_e),
        )
        self.e_norm = nn.LayerNorm(d_e)
        self.h_msg = nn.Sequential(nn.Linear(d_h + d_e, d_h), nn.SiLU())
        self.h_gate = nn.Sequential(nn.Linear(d_e, 1), nn.Sigmoid())
        self.coord_rad = nn.Sequential(nn.Linear(d_e, d_e), nn.SiLU(), nn.Linear(d_e, 1, bias=False))
        nn.init.zeros_(self.coord_rad[-1].weight)

        if self.enable_se3_cross:
            # SO(3)-equivariant chiral cross-product head: weights `(r_j - r_i) x (r_k - r_i)`
            self.cross_q = nn.Linear(d_e, 16, bias=False)
            self.cross_k = nn.Linear(d_e, 16, bias=False)
            self.cross_scale = nn.Linear(d_h, 16)
            self.chiral_vol_proj = nn.Linear(16, d_h)

        self.h_upd = nn.Sequential(nn.Linear(2 * d_h, d_h), nn.SiLU(), nn.Linear(d_h, d_h))
        self.h_norm = nn.LayerNorm(d_h)

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        r: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, Dh = h.shape
        off_diag = ~torch.eye(N, dtype=torch.bool, device=h.device).unsqueeze(0)
        pm = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off_diag).unsqueeze(-1).float()

        diff = r.unsqueeze(2) - r.unsqueeze(1)  # r_i - r_j: (B, N, N, 3)
        dist2 = (diff * diff).sum(dim=-1, keepdim=True)
        dist = torch.sqrt(dist2 + 1e-8)
        rbf = torch.exp(-4.0 * (dist - self.rbf_centers.view(1, 1, 1, -1)) ** 2)

        hi = h.unsqueeze(2).expand(B, N, N, Dh)
        hj = h.unsqueeze(1).expand(B, N, N, Dh)
        de = self.e_mlp(torch.cat([hi, hj, e, dist2, rbf], dim=-1))
        e_out = self.e_norm(e + 0.5 * (de + de.transpose(1, 2))) * pm

        unit_diff = diff / (dist + 0.05)  # u_ij = (r_i - r_j) / ||r_i - r_j||
        dr = (torch.tanh(self.coord_rad(e_out)) * pm * unit_diff).sum(dim=2) / pm.sum(dim=2).clamp(min=1.0)

        chiral_h_bonus = 0.0
        if self.enable_se3_cross:
            # Build C=16 learned neighbor vectors per node i:
            # U_i^{(c)} = sum_j q_{ij}^{(c)} u_{ij},  V_i^{(c)} = sum_k k_{ik}^{(c)} u_{ik}
            # Their cross product `U_i^{(c)} x V_i^{(c)}` is strictly SO(3)-equivariant (`det=+1`)
            # and reflection-ANTISYMMETRIC (`det=-1`), running in O(N^2 * C) instead of O(N^3)!
            wq = torch.tanh(self.cross_q(e_out)) * pm  # (B, N, N, 16)
            wk = torch.tanh(self.cross_k(e_out)) * pm  # (B, N, N, 16)
            denom_n = pm.sum(dim=2).clamp(min=1.0).unsqueeze(-1)  # (B, N, 1, 1)
            U_vec = (wq.unsqueeze(-1) * unit_diff.unsqueeze(3)).sum(dim=2) / denom_n  # (B, N, 16, 3)
            V_vec = (wk.unsqueeze(-1) * unit_diff.unsqueeze(3)).sum(dim=2) / denom_n  # (B, N, 16, 3)
            cross_uv = torch.linalg.cross(U_vec, V_vec, dim=-1)  # (B, N, 16, 3)
            gate_c = torch.tanh(self.cross_scale(h)).unsqueeze(-1)  # (B, N, 16, 1)
            dr_cross = (gate_c * cross_uv).mean(dim=2)  # (B, N, 3)
            dr = dr + 0.45 * dr_cross

            # Signed pyramidal triple product `W_i . (U_i x V_i)` -> pseudoscalar chiral invariant!
            W_vec = (0.5 * (wq + wk).unsqueeze(-1) * unit_diff.unsqueeze(3)).sum(dim=2) / denom_n
            signed_vol = (W_vec * cross_uv).sum(dim=-1)  # (B, N, 16)
            chiral_h_bonus = self.chiral_vol_proj(signed_vol)

        r_out = remove_mean_with_mask(r + 0.35 * dr, node_mask)
        agg = (self.h_gate(e_out) * pm * self.h_msg(torch.cat([hj, e_out], dim=-1))).sum(dim=2)
        h_in_upd = h + chiral_h_bonus if isinstance(chiral_h_bonus, torch.Tensor) else h
        h_out = self.h_norm(h + self.h_upd(torch.cat([h_in_upd, agg], dim=-1))) * node_mask.unsqueeze(-1).float()
        return h_out, e_out, r_out


class MiDi3DGraphDiffusion(nn.Module):
    """Mixed 2D+3D Heavy-Atom Diffusion (`E(3)-MiDi` vs `SE(3)-Chiral-MiDi`)."""

    def __init__(
        self,
        x_marg: np.ndarray,
        e_marg: np.ndarray,
        d_h: int = 192,
        d_e: int = 48,
        n_layers: int = 6,
        timesteps: int = 250,
        enable_se3_cross: bool = False,
    ):
        super().__init__()
        self.Dx = DX_ATOM
        self.De = DE_BOND
        self.T = timesteps
        self.enable_se3_cross = bool(enable_se3_cross)

        betas, alpha_bars = cosine_alpha_bar_schedule(timesteps)
        self.register_buffer("betas", torch.from_numpy(betas))
        self.register_buffer("alpha_bars", torch.from_numpy(alpha_bars))
        xm = np.maximum(x_marg.astype(np.float64), 1e-8)
        em = np.maximum(e_marg.astype(np.float64), 1e-8)
        self.register_buffer("x_marg", torch.from_numpy((xm / xm.sum()).astype(np.float32)))
        self.register_buffer("e_marg", torch.from_numpy((em / em.sum()).astype(np.float32)))

        self.x_in = nn.Linear(self.Dx, d_h)
        self.e_in = nn.Linear(self.De, d_e)
        self.t_emb = SinusoidalTimestepEmbedder(d_h)
        self.len_emb = nn.Embedding(64, d_h)
        self.blocks = nn.ModuleList([
            MiDi2D3DBlock(d_h=d_h, d_e=d_e, enable_se3_cross=enable_se3_cross)
            for _ in range(n_layers)
        ])
        self.x_out = nn.Sequential(nn.LayerNorm(d_h), nn.SiLU(), nn.Linear(d_h, self.Dx))
        self.e_out = nn.Sequential(nn.LayerNorm(d_e), nn.SiLU(), nn.Linear(d_e, self.De))

    def forward(
        self,
        Xt: torch.Tensor,
        Et: torch.Tensor,
        Rt: torch.Tensor,
        node_mask: torch.Tensor,
        t_float: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = Xt.shape
        off_diag = ~torch.eye(N, dtype=torch.bool, device=Xt.device).unsqueeze(0)
        pm = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off_diag).unsqueeze(-1).float()
        lens = node_mask.sum(dim=-1).clamp(0, 63)
        cond = (self.t_emb(t_float) + self.len_emb(lens)).unsqueeze(1)

        h = (self.x_in(Xt) + cond) * node_mask.unsqueeze(-1).float()
        e = self.e_in(Et) * pm
        r = remove_mean_with_mask(Rt, node_mask)
        r_init = r
        for blk in self.blocks:
            h, e, r = blk(h + 0.15 * cond * node_mask.unsqueeze(-1).float(), e, r, node_mask)
        eps_r_hat = remove_mean_with_mask(r - r_init, node_mask)
        logits_X = self.x_out(h)
        logits_E = self.e_out(0.5 * (e + e.transpose(1, 2)))
        return logits_X, logits_E, eps_r_hat

    @staticmethod
    def _disc_posterior(Zt_oh: torch.Tensor, pZ0: torch.Tensor, marg: torch.Tensor, ab_s: float, ab_t: float) -> torch.Tensor:
        a_ts = min(1.0, max(1e-6, ab_t / max(ab_s, 1e-7)))
        b_eff = 1.0 - a_ts
        mv = marg.view(*([1] * (Zt_oh.ndim - 1)), -1)
        m_zt = (Zt_oh * mv).sum(dim=-1, keepdim=True)
        un = ((1.0 - b_eff) * Zt_oh + b_eff * m_zt) * (ab_s * pZ0 + (1.0 - ab_s) * mv)
        s = un.sum(dim=-1, keepdim=True)
        un = torch.where(s <= 1e-12, mv.expand_as(un), un)
        return un / un.sum(dim=-1, keepdim=True)

    @torch.no_grad()
    def sample_batch(self, lengths: list[int], device: torch.device, sample_steps: int = 80) -> list[tuple[str | None, bool]]:
        B = len(lengths)
        if B == 0:
            return []
        N = max(lengths)
        arange = torch.arange(N, device=device).unsqueeze(0).expand(B, -1)
        len_t = torch.tensor(lengths, device=device, dtype=torch.long)
        node_mask = arange < len_t.unsqueeze(1)
        off_diag = ~torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
        pm = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off_diag).unsqueeze(-1).float()

        sX = fast_categorical_sample(self.x_marg.unsqueeze(0).expand(B * N, -1)).reshape(B, N)
        X_cur = F.one_hot(sX, num_classes=self.Dx).float() * node_mask.unsqueeze(-1).float()
        sE = fast_categorical_sample(self.e_marg.unsqueeze(0).expand(B * N * N, -1)).reshape(B, N, N)
        sE = torch.triu(sE, diagonal=1)
        sE = sE + sE.transpose(1, 2)
        E_cur = F.one_hot(sE, num_classes=self.De).float() * pm
        R_cur = remove_mean_with_mask(torch.randn((B, N, 3), device=device), node_mask)

        grid = np.linspace(0, self.T, sample_steps + 1, dtype=np.int64)
        for idx in reversed(range(sample_steps)):
            s_i = int(grid[idx])
            t_i = int(grid[idx + 1])
            ab_s = float(self.alpha_bars[s_i].item())
            ab_t = float(self.alpha_bars[t_i].item())
            t_vec = torch.full((B,), float(t_i), device=device)

            lX, lE, eps_r = self.forward(X_cur, E_cur, R_cur, node_mask, t_vec)
            r0_hat = (R_cur - math.sqrt(max(1e-6, 1.0 - ab_t)) * eps_r) / math.sqrt(max(1e-4, ab_t))
            r0_hat = remove_mean_with_mask(r0_hat.clamp(-4.5, 4.5), node_mask)

            if s_i == 0:
                x_np = lX.argmax(dim=-1).cpu().numpy()
                e_idx = torch.triu(lE.argmax(dim=-1), diagonal=1)
                e_np = (e_idx + e_idx.transpose(1, 2)).cpu().numpy()
                r_np = (r0_hat * COORD_SCALE).cpu().numpy()
                out = []
                for b, Lb in enumerate(lengths):
                    out.append(decode_midi_2d3d_to_smiles(x_np[b, :Lb], e_np[b, :Lb, :Lb], r_np[b, :Lb]))
                return out

            post_X = self._disc_posterior(X_cur, F.softmax(lX, dim=-1), self.x_marg, ab_s, ab_t)
            nX = fast_categorical_sample(post_X.reshape(B * N, self.Dx)).reshape(B, N)
            X_cur = F.one_hot(nX, num_classes=self.Dx).float() * node_mask.unsqueeze(-1).float()

            post_E = self._disc_posterior(E_cur, F.softmax(lE, dim=-1), self.e_marg, ab_s, ab_t)
            nE = fast_categorical_sample(post_E.reshape(B * N * N, self.De)).reshape(B, N, N)
            nE = torch.triu(nE, diagonal=1)
            nE = nE + nE.transpose(1, 2)
            E_cur = F.one_hot(nE, num_classes=self.De).float() * pm

            a_ts = min(1.0, max(1e-5, ab_t / max(ab_s, 1e-6)))
            b_ts = 1.0 - a_ts
            c_r0 = math.sqrt(ab_s) * b_ts / max(1e-5, 1.0 - ab_t)
            c_rt = math.sqrt(a_ts) * (1.0 - ab_s) / max(1e-5, 1.0 - ab_t)
            sig = math.sqrt(max(1e-7, b_ts * (1.0 - ab_s) / max(1e-5, 1.0 - ab_t)))
            nz_r = remove_mean_with_mask(torch.randn_like(R_cur), node_mask)
            R_cur = remove_mean_with_mask(c_r0 * r0_hat + c_rt * R_cur + sig * nz_r, node_mask)
        return []


# ==============================================================================
# 4. Model D: `ChiDFM` (`XESy` Atom-Level Chiral Discrete Flow Matching)
# ==============================================================================

class ChiDFMNodeEdgeBlock(nn.Module):
    def __init__(self, d_h: int = 192, d_e: int = 48, nhead: int = 6):
        super().__init__()
        self.nhead = nhead
        self.d_head = d_h // nhead
        self.qkv = nn.Linear(d_h, 3 * d_h, bias=False)
        self.e_bias = nn.Linear(d_e, nhead)
        self.e_gate = nn.Sequential(nn.Linear(d_e, nhead), nn.Sigmoid())
        self.proj = nn.Linear(d_h, d_h)
        self.norm1 = nn.LayerNorm(d_h)
        self.ffn = nn.Sequential(nn.Linear(d_h, d_h * 3), nn.GELU(), nn.Linear(d_h * 3, d_h))
        self.norm2 = nn.LayerNorm(d_h)
        self.e_upd = nn.Sequential(nn.Linear(2 * d_h + d_e, d_e), nn.GELU(), nn.Linear(d_e, d_e))
        self.e_norm = nn.LayerNorm(d_e)

    def forward(self, h: torch.Tensor, e: torch.Tensor, node_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, D = h.shape
        off_diag = ~torch.eye(N, dtype=torch.bool, device=h.device).unsqueeze(0)
        pm = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off_diag).unsqueeze(-1).float()

        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, N, self.nhead, self.d_head).transpose(1, 2)
        k = k.view(B, N, self.nhead, self.d_head).transpose(1, 2)
        v = v.view(B, N, self.nhead, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        scores = scores * self.e_gate(e).permute(0, 3, 1, 2) + self.e_bias(e).permute(0, 3, 1, 2)
        scores = scores.masked_fill(~node_mask.unsqueeze(1).unsqueeze(2), -1e9)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)

        h = self.norm1(h + self.proj(out)) * node_mask.unsqueeze(-1).float()
        h = self.norm2(h + self.ffn(h)) * node_mask.unsqueeze(-1).float()

        hi = h.unsqueeze(2).expand(B, N, N, D)
        hj = h.unsqueeze(1).expand(B, N, N, D)
        de = self.e_upd(torch.cat([hi, hj, e], dim=-1))
        e = self.e_norm(e + 0.5 * (de + de.transpose(1, 2))) * pm
        return h, e


class ChiDFMAtomFlowModel(nn.Module):
    """`ChiDFM` (`XESy` Atom-Level Chiral Discrete Flow Matching over `(X, E, S_chiral)`)."""

    def __init__(
        self,
        x_marg: np.ndarray,
        e_marg: np.ndarray,
        s_marg: np.ndarray,
        d_h: int = 192,
        d_e: int = 48,
        n_layers: int = 6,
    ):
        super().__init__()
        self.Dx = DX_ATOM
        self.De = DE_BOND
        self.Ds = 3  # 0=achiral, 1=R, 2=S

        for name, arr in (("x_marg", x_marg), ("e_marg", e_marg), ("s_marg", s_marg)):
            m = np.maximum(arr.astype(np.float64), 1e-8)
            self.register_buffer(name, torch.from_numpy((m / m.sum()).astype(np.float32)))
        self.register_buffer("max_val", ATOM_MAX_VALENCE.clone())

        self.x_in = nn.Linear(self.Dx + self.Ds + 2, d_h)
        self.e_in = nn.Linear(self.De, d_e)
        self.t_emb = SinusoidalTimestepEmbedder(d_h)
        self.len_emb = nn.Embedding(64, d_h)
        self.blocks = nn.ModuleList([ChiDFMNodeEdgeBlock(d_h=d_h, d_e=d_e) for _ in range(n_layers)])

        self.x_head = nn.Sequential(nn.LayerNorm(d_h), nn.GELU(), nn.Linear(d_h, self.Dx))
        self.e_head = nn.Sequential(nn.LayerNorm(d_e), nn.GELU(), nn.Linear(d_e, self.De))
        # Parity-structured tetrahedral stereo head (`ChiDFM/src/models/chiral_stereo_head.py` semantics)
        self.s_head = nn.Sequential(nn.LayerNorm(d_h), nn.GELU(), nn.Linear(d_h, d_h // 2), nn.GELU(), nn.Linear(d_h // 2, self.Ds))

    def forward(
        self,
        Xt: torch.Tensor,
        Et: torch.Tensor,
        St: torch.Tensor,
        node_mask: torch.Tensor,
        t_cont: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = Xt.shape
        off_diag = ~torch.eye(N, dtype=torch.bool, device=Xt.device).unsqueeze(0)
        pm = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off_diag).unsqueeze(-1).float()

        # Auxiliary valence feature (as in DeFoG / ChiDFM extra features)
        bo = (Et[..., 1] + 2.0 * Et[..., 2] + 3.0 * Et[..., 3]).sum(dim=-1, keepdim=True) / 4.0
        exp_max_v = torch.matmul(Xt, self.max_val).unsqueeze(-1) / 4.0
        x_feat = torch.cat([Xt, St, bo, bo - exp_max_v], dim=-1)

        lens = node_mask.sum(dim=-1).clamp(0, 63)
        cond = (self.t_emb(t_cont * 500.0) + self.len_emb(lens)).unsqueeze(1)
        h = (self.x_in(x_feat) + cond) * node_mask.unsqueeze(-1).float()
        e = self.e_in(Et) * pm
        for blk in self.blocks:
            h, e = blk(h + 0.12 * cond * node_mask.unsqueeze(-1).float(), e, node_mask)
        return self.x_head(h), self.e_head(0.5 * (e + e.transpose(1, 2))), self.s_head(h)

    @staticmethod
    def _ctmc_jump(Zt_idx: torch.Tensor, p1: torch.Tensor, t_val: float, dt: float, rho: float = 2.0) -> torch.Tensor:
        """Exact `DeFoG / ChiDFM` CTMC Euler jump step with polynomial time schedule `kappa(t) = t^rho`."""
        kap = t_val ** rho
        dkap = rho * (max(t_val, 1e-4) ** (rho - 1.0))
        rate_scale = min(1.0, max(0.0, (dkap / max(1e-4, 1.0 - kap)) * dt))
        Zt_oh = F.one_hot(Zt_idx, num_classes=p1.size(-1)).float()
        trans_prob = (1.0 - rate_scale) * Zt_oh + rate_scale * p1
        trans_prob = trans_prob / trans_prob.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        flat = fast_categorical_sample(trans_prob.reshape(-1, p1.size(-1)))
        return flat.reshape(Zt_idx.shape)

    @torch.no_grad()
    def sample_batch(self, lengths: list[int], device: torch.device, sample_steps: int = 50) -> list[tuple[str | None, bool]]:
        B = len(lengths)
        if B == 0:
            return []
        N = max(lengths)
        arange = torch.arange(N, device=device).unsqueeze(0).expand(B, -1)
        len_t = torch.tensor(lengths, device=device, dtype=torch.long)
        node_mask = arange < len_t.unsqueeze(1)
        off_diag = ~torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
        pm = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & off_diag).unsqueeze(-1).float()

        x_idx = fast_categorical_sample(self.x_marg.unsqueeze(0).expand(B * N, -1)).reshape(B, N)
        e_idx = fast_categorical_sample(self.e_marg.unsqueeze(0).expand(B * N * N, -1)).reshape(B, N, N)
        e_idx = torch.triu(e_idx, diagonal=1)
        e_idx = e_idx + e_idx.transpose(1, 2)
        s_idx = fast_categorical_sample(self.s_marg.unsqueeze(0).expand(B * N, -1)).reshape(B, N)

        dt = 1.0 / float(sample_steps)
        for step in range(sample_steps):
            t_val = float(step) * dt
            t_vec = torch.full((B,), t_val, device=device)
            Xt = F.one_hot(x_idx, num_classes=self.Dx).float() * node_mask.unsqueeze(-1).float()
            Et = F.one_hot(e_idx, num_classes=self.De).float() * pm
            St = F.one_hot(s_idx, num_classes=self.Ds).float() * node_mask.unsqueeze(-1).float()

            lX, lE, lS = self.forward(Xt, Et, St, node_mask, t_vec)
            if step == sample_steps - 1:
                x_idx = lX.argmax(dim=-1)
                e_u = torch.triu(lE.argmax(dim=-1), diagonal=1)
                e_idx = e_u + e_u.transpose(1, 2)
                s_idx = lS.argmax(dim=-1)
            else:
                x_idx = self._ctmc_jump(x_idx, F.softmax(lX, dim=-1), t_val, dt)
                e_next = self._ctmc_jump(e_idx, F.softmax(lE, dim=-1), t_val, dt)
                e_u = torch.triu(e_next, diagonal=1)
                e_idx = e_u + e_u.transpose(1, 2)
                s_idx = self._ctmc_jump(s_idx, F.softmax(lS, dim=-1), t_val, dt)

        x_np = x_idx.cpu().numpy()
        e_np = e_idx.cpu().numpy()
        s_np = s_idx.cpu().numpy()
        out = []
        for b, Lb in enumerate(lengths):
            out.append(decode_chidfm_to_smiles(x_np[b, :Lb], e_np[b, :Lb, :Lb], s_np[b, :Lb]))
        return out


# ==============================================================================
# 5. Datasets & Training Loops for `E(3)-EDM`, `MiDi` (`E(3)` & `SE(3)`), and `ChiDFM`
# ==============================================================================

class Chiral3DDataset(Dataset):
    """Random-$SO(3)$-augmented 3D + 2D chiral molecular dataset (strictly proper rotations `det R = +1`!)."""

    def __init__(self, recs: list[dict[str, Any]], augment_so3: bool = True):
        self.recs = recs
        self.augment_so3 = augment_so3

    def __len__(self) -> int:
        return len(self.recs)

    @staticmethod
    def _random_so3_matrix(rng: np.random.Generator) -> np.ndarray:
        """Haar-uniform proper 3D rotation matrix `Q in SO(3)` (`det Q = +1`, NEVER reflects chirality!)."""
        a = rng.normal(size=(3, 3))
        q, r = np.linalg.qr(a)
        d = np.diag(np.sign(np.diag(r)))
        d[d == 0] = 1.0
        q = q @ d
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        return q.astype(np.float32)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.recs[idx]
        rng = np.random.default_rng(202600 + idx * 131 + int(time.time() * 1000) % 65521)
        rot = self._random_so3_matrix(rng) if self.augment_so3 else np.eye(3, dtype=np.float32)

        # Permute all-atom indices randomly (`E(3)-EDM` is permutation-equivariant)
        na = len(r["all_elems"])
        perm_a = rng.permutation(na)
        c_all = (r["coords_all"][perm_a] @ rot.T) / COORD_SCALE
        elems_p = r["all_elems"][perm_a]

        # Permute heavy-atom indices randomly (`MiDi` & `ChiDFM` are permutation-equivariant; CIP labels stay per-atom!)
        nh = len(r["x_heavy"])
        perm_h = rng.permutation(nh)
        inv_h = np.empty(nh, dtype=np.int64)
        inv_h[perm_h] = np.arange(nh, dtype=np.int64)
        c_hvy = (r["coords_heavy"][perm_h] @ rot.T) / COORD_SCALE
        xh_p = r["x_heavy"][perm_h]
        cip_p = r["cip_ids"][perm_h]
        ed = r["edges"]
        if len(ed) > 0:
            ed_p = ed.copy()
            ed_p[:, 0] = inv_h[ed[:, 0]].astype(np.uint8)
            ed_p[:, 1] = inv_h[ed[:, 1]].astype(np.uint8)
        else:
            ed_p = ed

        return {
            "all_elems": elems_p,
            "coords_all": c_all,
            "x_heavy": xh_p,
            "edges": ed_p,
            "coords_heavy": c_hvy,
            "cip_ids": cip_p,
        }


def collate_chiral_3d(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    B = len(batch)
    max_all = max(len(b["all_elems"]) for b in batch)
    max_h = max(len(b["x_heavy"]) for b in batch)

    elem_t = torch.zeros((B, max_all), dtype=torch.long)
    r_all_t = torch.zeros((B, max_all, 3), dtype=torch.float32)
    m_all_t = torch.zeros((B, max_all), dtype=torch.bool)

    xh_t = torch.zeros((B, max_h), dtype=torch.long)
    eh_t = torch.zeros((B, max_h, max_h), dtype=torch.long)
    rh_t = torch.zeros((B, max_h, 3), dtype=torch.float32)
    sh_t = torch.zeros((B, max_h), dtype=torch.long)
    mh_t = torch.zeros((B, max_h), dtype=torch.bool)

    for i, b in enumerate(batch):
        na = len(b["all_elems"])
        elem_t[i, :na] = torch.from_numpy(b["all_elems"].astype(np.int64))
        r_all_t[i, :na] = torch.from_numpy(b["coords_all"])
        m_all_t[i, :na] = True

        nh = len(b["x_heavy"])
        xh_t[i, :nh] = torch.from_numpy(b["x_heavy"].astype(np.int64))
        rh_t[i, :nh] = torch.from_numpy(b["coords_heavy"])
        sh_t[i, :nh] = torch.from_numpy(b["cip_ids"].astype(np.int64))
        mh_t[i, :nh] = True
        for u, v, bt in b["edges"]:
            u_i, v_i, bt_i = int(u), int(v), int(bt)
            eh_t[i, u_i, v_i] = bt_i
            eh_t[i, v_i, u_i] = bt_i

    return {
        "elem": elem_t, "r_all": r_all_t, "m_all": m_all_t,
        "x_h": xh_t, "e_h": eh_t, "r_h": rh_t, "s_h": sh_t, "m_h": mh_t,
    }


def compute_3d_dataset_marginals(recs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int], list[int]]:
    xm = np.ones((DX_ATOM,), dtype=np.float64)
    em = np.ones((DE_BOND,), dtype=np.float64)
    sm = np.ones((3,), dtype=np.float64)
    lens_all, lens_h = [], []
    for r in recs:
        xh = r["x_heavy"]
        nh = len(xh)
        lens_h.append(nh)
        lens_all.append(len(r["all_elems"]))
        for v in xh:
            xm[int(v)] += 1.0
        for s in r["cip_ids"]:
            sm[int(s)] += 1.0
        ed = r["edges"]
        em[0] += max(0, nh * (nh - 1) - 2 * len(ed))
        for _u, _v, bt in ed:
            em[int(bt)] += 2.0
    return xm, em, sm, lens_all, lens_h


def train_e3_edm(
    model: E3EDM3DDiffusion,
    train_recs: list[dict[str, Any]],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> dict[str, Any]:
    ds = Chiral3DDataset(train_recs, augment_so3=True)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_chiral_3d)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(dl)), eta_min=lr * 0.1)
    t0 = time.time()
    last_loss = 0.0
    for _ep in range(1, epochs + 1):
        model.train()
        s_loss, n_b = 0.0, 0
        for batch in dl:
            elem = batch["elem"].to(device)
            r0 = remove_mean_with_mask(batch["r_all"].to(device), batch["m_all"].to(device))
            m = batch["m_all"].to(device)
            B = elem.size(0)
            t_int = torch.randint(1, model.T + 1, (B,), device=device)
            ab = model.alpha_bars[t_int].view(B, 1, 1)

            eps_r = remove_mean_with_mask(torch.randn_like(r0), m)
            rt = math.sqrt(1.0) * torch.sqrt(ab) * r0 + torch.sqrt(1.0 - ab) * eps_r
            h0_oh = F.one_hot(elem, num_classes=model.d_elem).float()
            ht = (torch.sqrt(ab) * h0_oh + torch.sqrt(1.0 - ab) * torch.randn_like(h0_oh)) * m.unsqueeze(-1).float()

            opt.zero_grad(set_to_none=True)
            lh, eps_hat = model(ht, rt, m, t_int.float())
            loss_h = F.cross_entropy(lh[m], elem[m])
            loss_r = F.mse_loss(eps_hat[m], eps_r[m])
            loss = loss_h + 2.0 * loss_r
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            s_loss += float(loss.detach().item())
            n_b += 1
        last_loss = s_loss / max(1, n_b)
    model.eval()
    return {"params": sum(p.numel() for p in model.parameters()), "final_loss": round(last_loss, 5), "wall_seconds": round(time.time() - t0, 2)}


def train_midi_3d(
    model: MiDi3DGraphDiffusion,
    train_recs: list[dict[str, Any]],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> dict[str, Any]:
    ds = Chiral3DDataset(train_recs, augment_so3=True)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_chiral_3d)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(dl)), eta_min=lr * 0.1)
    t0 = time.time()
    last_loss = 0.0
    for _ep in range(1, epochs + 1):
        model.train()
        s_loss, n_b = 0.0, 0
        for batch in dl:
            x0 = batch["x_h"].to(device)
            e0 = batch["e_h"].to(device)
            m = batch["m_h"].to(device)
            r0 = remove_mean_with_mask(batch["r_h"].to(device), m)
            B, N = x0.shape
            off_diag = ~torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
            pm = m.unsqueeze(2) & m.unsqueeze(1) & off_diag

            t_int = torch.randint(1, model.T + 1, (B,), device=device)
            ab = model.alpha_bars[t_int]

            ab_x = ab.view(B, 1, 1)
            pX = ab_x * F.one_hot(x0, num_classes=model.Dx).float() + (1.0 - ab_x) * model.x_marg.view(1, 1, -1)
            sX = fast_categorical_sample(pX.reshape(B * N, model.Dx)).reshape(B, N)
            Xt = F.one_hot(sX, num_classes=model.Dx).float() * m.unsqueeze(-1).float()

            ab_e = ab.view(B, 1, 1, 1)
            pE = ab_e * F.one_hot(e0, num_classes=model.De).float() + (1.0 - ab_e) * model.e_marg.view(1, 1, 1, -1)
            sE = fast_categorical_sample(pE.reshape(B * N * N, model.De)).reshape(B, N, N)
            sE = torch.triu(sE, diagonal=1)
            sE = sE + sE.transpose(1, 2)
            Et = F.one_hot(sE, num_classes=model.De).float() * pm.unsqueeze(-1).float()

            eps_r = remove_mean_with_mask(torch.randn_like(r0), m)
            Rt = torch.sqrt(ab_x) * r0 + torch.sqrt(1.0 - ab_x) * eps_r

            opt.zero_grad(set_to_none=True)
            lX, lE, eps_hat = model(Xt, Et, Rt, m, t_int.float())
            loss_x = F.cross_entropy(lX[m], x0[m])
            loss_e = F.cross_entropy(lE[pm], e0[pm])
            loss_r = F.mse_loss(eps_hat[m], eps_r[m])
            loss = loss_x + 4.0 * loss_e + 2.5 * loss_r
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            s_loss += float(loss.detach().item())
            n_b += 1
        last_loss = s_loss / max(1, n_b)
    model.eval()
    return {"params": sum(p.numel() for p in model.parameters()), "final_loss": round(last_loss, 5), "wall_seconds": round(time.time() - t0, 2)}


def train_chidfm(
    model: ChiDFMAtomFlowModel,
    train_recs: list[dict[str, Any]],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> dict[str, Any]:
    ds = Chiral3DDataset(train_recs, augment_so3=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_chiral_3d)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(dl)), eta_min=lr * 0.1)
    t0 = time.time()
    last_loss = 0.0
    for _ep in range(1, epochs + 1):
        model.train()
        s_loss, n_b = 0.0, 0
        for batch in dl:
            x1 = batch["x_h"].to(device)
            e1 = batch["e_h"].to(device)
            s1 = batch["s_h"].to(device)
            m = batch["m_h"].to(device)
            B, N = x1.shape
            off_diag = ~torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
            pm = m.unsqueeze(2) & m.unsqueeze(1) & off_diag

            t_cont = torch.rand((B,), device=device).clamp(1e-3, 0.999)
            kap = (t_cont ** 2.0)

            kx = kap.view(B, 1, 1)
            pX = kx * F.one_hot(x1, num_classes=model.Dx).float() + (1.0 - kx) * model.x_marg.view(1, 1, -1)
            Xt = F.one_hot(fast_categorical_sample(pX.reshape(B * N, model.Dx)).reshape(B, N), num_classes=model.Dx).float() * m.unsqueeze(-1).float()

            ke = kap.view(B, 1, 1, 1)
            pE = ke * F.one_hot(e1, num_classes=model.De).float() + (1.0 - ke) * model.e_marg.view(1, 1, 1, -1)
            sE = fast_categorical_sample(pE.reshape(B * N * N, model.De)).reshape(B, N, N)
            sE = torch.triu(sE, diagonal=1)
            sE = sE + sE.transpose(1, 2)
            Et = F.one_hot(sE, num_classes=model.De).float() * pm.unsqueeze(-1).float()

            pS = kx * F.one_hot(s1, num_classes=model.Ds).float() + (1.0 - kx) * model.s_marg.view(1, 1, -1)
            St = F.one_hot(fast_categorical_sample(pS.reshape(B * N, model.Ds)).reshape(B, N), num_classes=model.Ds).float() * m.unsqueeze(-1).float()

            opt.zero_grad(set_to_none=True)
            lX, lE, lS = model(Xt, Et, St, m, t_cont)
            loss_x = F.cross_entropy(lX[m], x1[m])
            loss_e = F.cross_entropy(lE[pm], e1[pm])
            # Upweight chiral centers so stereo head learns crisp R/S parity
            s_w = torch.tensor([1.0, 4.0, 4.0], device=device)
            loss_s = F.cross_entropy(lS[m], s1[m], weight=s_w)
            loss = loss_x + 4.0 * loss_e + 2.0 * loss_s
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            s_loss += float(loss.detach().item())
            n_b += 1
        last_loss = s_loss / max(1, n_b)
    model.eval()
    return {"params": sum(p.numel() for p in model.parameters()), "final_loss": round(last_loss, 5), "wall_seconds": round(time.time() - t0, 2)}


def verify_reflection_symmetry_properties() -> dict[str, float]:
    """Numerically verify exact $O(3)$ reflection equivariance of `E(3)-EDM` & `E(3)-MiDi`
    vs explicit reflection symmetry breaking of `SE(3)-Chiral-MiDi`."""
    torch.manual_seed(42)
    B, N = 2, 10
    mask = torch.ones((B, N), dtype=torch.bool)
    r = remove_mean_with_mask(torch.randn((B, N, 3)), mask)
    t = torch.tensor([50.0, 120.0])

    edm = E3EDM3DDiffusion(d_h=64, n_layers=2).eval()
    h = torch.randn((B, N, DX_ALL_ELEM))
    lh1, er1 = edm(h, r, mask, t)
    lh2, er2 = edm(h, -r, mask, t)
    edm_refl_err = float((er2 + er1).abs().max().item() + (lh2 - lh1).abs().max().item())

    xm = np.ones((DX_ATOM,))
    em = np.ones((DE_BOND,))
    midi_e3 = MiDi3DGraphDiffusion(xm, em, d_h=64, d_e=24, n_layers=2, enable_se3_cross=False).eval()
    midi_se3 = MiDi3DGraphDiffusion(xm, em, d_h=64, d_e=24, n_layers=2, enable_se3_cross=True).eval()
    Xt = F.one_hot(torch.randint(0, DX_ATOM, (B, N)), num_classes=DX_ATOM).float()
    e_raw = torch.randint(0, DE_BOND, (B, N, N))
    e_raw = torch.triu(e_raw, 1) + torch.triu(e_raw, 1).transpose(1, 2)
    Et = F.one_hot(e_raw, num_classes=DE_BOND).float()

    lx1, le1, mr1 = midi_e3(Xt, Et, r, mask, t)
    lx2, le2, mr2 = midi_e3(Xt, Et, -r, mask, t)
    midi_e3_refl_err = float((mr2 + mr1).abs().max().item() + (lx2 - lx1).abs().max().item())

    sx1, se1, sr1 = midi_se3(Xt, Et, r, mask, t)
    sx2, se2, sr2 = midi_se3(Xt, Et, -r, mask, t)
    midi_se3_refl_asym = float((sr2 + sr1).abs().max().item())

    return {
        "e3_edm_reflection_equivariance_max_err": edm_refl_err,
        "e3_midi_reflection_equivariance_max_err": midi_e3_refl_err,
        "se3_chiral_midi_reflection_asymmetry_signal": midi_se3_refl_asym,
    }
