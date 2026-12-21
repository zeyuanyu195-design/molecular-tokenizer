"""Controlled 2x2 Orthogonal Ablation & Specialized Claim Benchmarks on 1x RTX 4090:
Isolating [Tokenizer: Unported 3k NPE vs Ported 3k NPE + ++1 SAFE] x [Model: Single-Stage vs Two-Stage].

All 4 models are trained on the EXACT SAME ChEMBL-35 training split (714,866 molecules, L <= 32)
at a strictly matched ~15.4M parameter budget in bf16:
  - `A1` (~15.04M): Unported 3k NPE (`vocab3000ring300`) + Single-Stage Authentic Graph-DiT (`X, E, pos` joint)
  - `A2` (~15.59M): Unported 3k NPE (`vocab3000ring300`) + Two-Stage Graph-DiT (Stage 1 `MaskedSetDiffusion` 11.21M on `X`
                    + Stage 2 Permutation-Equivariant Conditional Graph-DiT 4.38M on `(E, pos) | X`)
  - `B1` (~15.39M): Ported 3k NPE + `++1` SAFE (`vocab_3k.json`) + Single-Stage Causal `SAFE-GPT`
  - `B2` (~15.43M): Ported 3k NPE + `++1` SAFE (`vocab_3k.json`) + Two-Stage Unordered Set Diffusion (11.21M)
                    & `++1` Port Pointer Assembler (4.22M) [Ours]

Runs 6 comprehensive evaluations (`Eval 0`..`Eval 5`):
  - `Eval 0`: Intrinsic Tokenizer Round-Trip & Stereochemistry Audit (5,000 unseen test mols, ordered & shuffled;
              separating 2D topological exactness, tetrahedral `@/@@` CIP stereocenter preservation, and full isomeric exactness).
  - `Eval 1`: De Novo Unconditional Generation (1,000 samples x 3 seeds = 3,000/model: strict single-component validity,
              any-component validity, uniqueness, novelty, diversity, SA, Wasserstein-1 vs unseen test, throughput).
  - `Eval 2`: Two-Stage Shuffled Motif Multiset Assembly (`A2` vs `B2` on 1,000 general unseen test mols + 1,000 unseen
              tetrahedral-chiral `@/@@` test mols + 5-permutation output consistency).
  - `Eval 3`: Unordered Multi-Motif Inpainting / Linker Design (`k = 1, 2, 3` on 400 unseen test mols) + Explicit
              Anchor-Order Swap Sensitivity Test (`[m1, m2]` vs `[m2, m1]` on 300 pairs).
  - `Eval 4`: Specialized Stereochemistry Inverse Design:
              (4A) Chiral Anchor Motif Completion (`useChirality=True` vs `False` retention & stereocenter inversion rate);
              (4B) Enantiomer-Sensitive Chiral Drug MPO (`(R)-Albuterol` [Levalbuterol] vs `(S)-Albuterol` with `useChirality=True`).
  - `Eval 5`: Matched 450-Demo Downstream Inverse Design (`Osimertinib_MPO` with official `sigma=(10, 1)` &
              `GSK3B + JNK3 + QED + SA` Dual-Kinase, reporting both One-Shot 100-call and Closed-Loop 2,560-call metrics
              including Unique Murcko-Scaffold QuadHits).
"""
from __future__ import annotations

import argparse
import gzip
import heapq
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, QED, RWMol
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestRegressor
from torch.utils.data import DataLoader, Dataset

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "upstream") not in sys.path:
    sys.path.insert(0, str(HERE / "upstream"))

import graphbpe as unported_npe  # noqa: E402
from utils.token import bond_type_map, canonicalize, correct_charge, molecule_to_smiles, smiles_to_molecule  # noqa: E402

from ablation_models import (  # noqa: E402
    EOS_TOK,
    FactorizedMarginalDiffusion,
    PAD_TOK,
    PermEquivariantEdgePosGraphDiT,
    SAFEGPT_VOCAB,
    SingleStagePortedSAFEGPT,
    UnportedGraphDiTSingleStage,
    batched_safegpt_generate,
    compute_demodiff_eq4_loss,
    encode_ported_mol_to_safegpt_tokens,
    sample_unported_graphdit_batch,
)
from batched_inference import batched_plusplus_decode, batched_sample_fragment_sets  # noqa: E402
from codec_ported_safe import assemble_safe_plusplus  # noqa: E402
from models import (  # noqa: E402
    MODEL_PRESETS,
    MaskedSetDiffusion,
    PortPointerAssembler,
    build_mol_port_instance,
    extract_template_port_metadata,
    get_amp_dtype,
    precompute_vocab_port_vectors,
    sequential_plusplus_decode,
)
from oracles_and_mining import (  # noqa: E402
    PropertyOracleSuite,
    clean_template_submol,
    compute_raw_descriptors,
    sascorer,
)
from step5_baseline0_and_dual_kinase import DualKinaseEvaluator  # noqa: E402


# ==============================================================================
# Fast Bit-Exact Unported 3k NPE (`vocab3000ring300`) Parallel Encoder & Decoder
# ==============================================================================

_UP_RINGS: set[str] = set()
_UP_NODE_TO_IDX: dict[str, int] = {}
_UP_NODE_FREQS: dict[str, int] = {}
_UP_IDX_TO_SMILES: list[str] = []
_UP_IDX_TO_ATOM_MAPS: list[list[int]] = []
_UP_CACHED_SUBMOLS: list[Chem.Mol | None] = []


def _load_unported_vocab_tables(token_prefix: str):
    rings: set[str] = set()
    if os.path.exists(f"{token_prefix}.ring"):
        with open(f"{token_prefix}.ring", "r", encoding="utf-8") as f:
            rings = set(ln.strip() for ln in f if ln.strip())
    node_to_idx: dict[str, int] = {}
    node_freqs: dict[str, int] = {}
    idx_to_smi: list[str] = []
    idx_to_amaps: list[list[int]] = []
    cached_mols: list[Chem.Mol | None] = []
    atom_counts: list[int] = []

    with open(f"{token_prefix}.node", "r", encoding="utf-8") as f:
        raw_lines = [ln.strip() for ln in f if ln.strip()]
    if raw_lines and raw_lines[0].startswith("{"):
        raw_lines = raw_lines[1:]
    for idx, line in enumerate(raw_lines):
        smi, atom_num, freq, indexed_smi = line.split("\t")
        node_to_idx[smi] = idx
        node_freqs[smi] = int(freq)
        idx_to_smi.append(smi)
        atom_counts.append(int(atom_num))
        vm = smiles_to_molecule(indexed_smi, kekulize=True)
        if vm is not None:
            amaps = [
                int(a.GetProp("molAtomMapNumber")) if a.HasProp("molAtomMapNumber") else a.GetIdx()
                for a in vm.GetAtoms()
            ]
        else:
            amaps = list(range(int(atom_num)))
        atom_counts[-1] = (max(amaps) + 1) if amaps else int(atom_num)
        idx_to_amaps.append(amaps)
        cached_mols.append(vm)
    return rings, node_to_idx, node_freqs, idx_to_smi, idx_to_amaps, cached_mols, np.asarray(atom_counts, dtype=np.int32)


def _init_unported_worker(token_prefix: str) -> None:
    global _UP_RINGS, _UP_NODE_TO_IDX, _UP_NODE_FREQS, _UP_IDX_TO_SMILES, _UP_IDX_TO_ATOM_MAPS, _UP_CACHED_SUBMOLS
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    RDLogger.DisableLog("rdApp.*")
    (
        _UP_RINGS,
        _UP_NODE_TO_IDX,
        _UP_NODE_FREQS,
        _UP_IDX_TO_SMILES,
        _UP_IDX_TO_ATOM_MAPS,
        _UP_CACHED_SUBMOLS,
        _,
    ) = _load_unported_vocab_tables(token_prefix)


def _encode_unported_one(rec: dict[str, Any]) -> dict[str, Any] | None:
    smi = rec["smiles_iso"]
    try:
        smi_cano = canonicalize(smi, kekulize=True)
        orig_mol = smiles_to_molecule(smi_cano, kekulize=True)
        if orig_mol is None or orig_mol.GetNumAtoms() == 0:
            return None
        proc = unported_npe.MolecularSubgraphProcessor(
            smi_cano, orig_mol, kekulize=True, simple_mode=False, allowable_rings=_UP_RINGS
        )
        while True:
            best_f = -1
            best_s = ""
            for ns in proc.get_nei_smis():
                fq = _UP_NODE_FREQS.get(ns, -1)
                if fq > best_f:
                    best_f = fq
                    best_s = ns
            if best_f < 0:
                break
            proc.merge(best_s)

        sub_res = proc.get_smis_subgraphs()
        L = len(sub_res)
        if L == 0 or L > 32:
            return None

        node_types = np.zeros((L,), dtype=np.uint16)
        atom_to_sub_pos: dict[int, tuple[int, int]] = {}
        for s_idx, (sub_smi, _aidxs, new_to_old) in enumerate(sub_res):
            nid = _UP_NODE_TO_IDX.get(sub_smi, -1)
            if nid < 0 or nid >= 3000:
                return None
            node_types[s_idx] = nid
            amaps = _UP_IDX_TO_ATOM_MAPS[nid]
            for local_idx, amap in enumerate(amaps):
                if local_idx in new_to_old:
                    atom_to_sub_pos[new_to_old[local_idx]] = (s_idx, min(49, max(0, amap)))

        # Directed inter-motif edges: `(i, j, bond_cls_1to4, pos_i_1to50)`
        seen_pair: set[tuple[int, int]] = set()
        edge_rows: list[tuple[int, int, int, int]] = []
        for bnd in orig_mol.GetBonds():
            u = bnd.GetBeginAtomIdx()
            v = bnd.GetEndAtomIdx()
            if u not in atom_to_sub_pos or v not in atom_to_sub_pos:
                continue
            si, pi = atom_to_sub_pos[u]
            sj, pj = atom_to_sub_pos[v]
            if si != sj and (si, sj) not in seen_pair:
                seen_pair.add((si, sj))
                seen_pair.add((sj, si))
                bt_cls = int(bond_type_map.get(bnd.GetBondType(), 0)) + 1  # 1=SINGLE, 2=DOUBLE, 3=TRIPLE
                edge_rows.append((si, sj, min(4, bt_cls), min(50, pi + 1)))
                edge_rows.append((sj, si, min(4, bt_cls), min(50, pj + 1)))

        edges_arr = np.asarray(edge_rows, dtype=np.uint8) if edge_rows else np.zeros((0, 4), dtype=np.uint8)
        return {
            "cid": rec["cid"],
            "smiles_iso": rec["smiles_iso"],
            "smiles_2d": rec["smiles_2d"],
            "x": node_types,
            "edges": edges_arr,
        }
    except Exception:
        return None


def decode_unported_graph_worker(args_tup: tuple[list[int], list[list[int]], list[list[int]]]) -> tuple[str | None, str | None, bool]:
    """Fast bit-exact unported NPE graph decoder returning `(canon_iso_largest, canon_2d_largest, is_strict_single_comp)`."""
    node_types, bond_adj, pos_adj = args_tup
    rw = RWMol()
    pos_to_aidx: dict[tuple[int, int], int] = {}

    for s_idx, vid in enumerate(node_types):
        if vid < 0 or vid >= len(_UP_CACHED_SUBMOLS):
            return None, None, False
        smol = _UP_CACHED_SUBMOLS[vid]
        if smol is None:
            return None, None, False
        amaps = _UP_IDX_TO_ATOM_MAPS[vid]
        local_to_global = {}
        for li, atom in enumerate(smol.GetAtoms()):
            na = Chem.Atom(atom.GetSymbol())
            na.SetFormalCharge(atom.GetFormalCharge())
            na.SetChiralTag(atom.GetChiralTag())
            if atom.GetIsotope():
                na.SetIsotope(atom.GetIsotope())
            g_idx = rw.AddAtom(na)
            local_to_global[li] = g_idx
            pos_to_aidx[(s_idx, amaps[li])] = g_idx

        for bnd in smol.GetBonds():
            u = local_to_global[bnd.GetBeginAtomIdx()]
            v = local_to_global[bnd.GetEndAtomIdx()]
            rw.AddBond(u, v, bnd.GetBondType())
            nb = rw.GetBondBetweenAtoms(u, v)
            nb.SetStereo(bnd.GetStereo())
            nb.SetBondDir(bnd.GetBondDir())

    inv_bt = {idx: bt for bt, idx in bond_type_map.items()}
    L = len(node_types)
    for i in range(L):
        for j in range(i + 1, L):
            b_val = bond_adj[i][j]
            if b_val >= 0:
                pi = max(0, pos_adj[i][j])
                pj = max(0, pos_adj[j][i])
                ai = pos_to_aidx.get((i, pi))
                aj = pos_to_aidx.get((j, pj))
                if ai is None or aj is None or ai == aj:
                    continue
                bt = inv_bt.get(b_val, Chem.BondType.SINGLE)
                try:
                    if rw.GetBondBetweenAtoms(ai, aj) is None:
                        rw.AddBond(ai, aj, bt)
                except Exception:
                    pass

    try:
        rw = correct_charge(rw)
        fmol = rw.GetMol()
        Chem.SanitizeMol(fmol)
        full_iso = Chem.MolToSmiles(fmol, canonical=True, isomericSmiles=True)
        if not full_iso:
            return None, None, False
        parts = full_iso.split(".")
        is_single = (len(parts) == 1)
        largest_smi = parts[0] if is_single else max(parts, key=len)
        lmol = Chem.MolFromSmiles(largest_smi)
        if lmol is None:
            return None, None, False
        c_iso = Chem.MolToSmiles(lmol, canonical=True, isomericSmiles=True)
        c_2d = Chem.MolToSmiles(lmol, canonical=True, isomericSmiles=False)
        return c_iso, c_2d, is_single
    except Exception:
        return None, None, False


def prepare_or_load_unported_cache(
    ported_splits: dict[str, list[dict[str, Any]]],
    token_prefix: str,
    cache_path: Path,
    workers: int = 32,
) -> dict[str, Any]:
    if cache_path.is_file():
        print(f"[Unported-Cache] Loading cached unported 3k NPE splits from {cache_path}", flush=True)
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    t0 = time.time()
    # Pre-validate vocab tables in parent process before spawning workers
    _load_unported_vocab_tables(token_prefix)
    out_splits: dict[str, list[dict[str, Any]]] = {}
    n_w = max(2, min(workers, 48))
    print(f"[Unported-Cache] Encoding ChEMBL-35 train/valid/test with DemoDiff 3k NPE across {n_w} workers...", flush=True)
    with mp.Pool(processes=n_w, initializer=_init_unported_worker, initargs=(token_prefix,)) as pool:
        for sp_name in ("valid", "test", "train"):
            src_list = ported_splits[sp_name]
            enc_list = []
            for r in pool.imap(_encode_unported_one, src_list, chunksize=512):
                if r is not None:
                    enc_list.append(r)
            out_splits[sp_name] = enc_list
            print(f"  [{sp_name:5s}] encoded {len(enc_list):,}/{len(src_list):,} (L<=32) in {time.time()-t0:.1f}s", flush=True)

    # Compute empirical training marginals `(x_marg, e_marg, pos_marg)`
    x_cnt = np.ones((3000,), dtype=np.float64)
    e_cnt = np.ones((5,), dtype=np.float64)
    pos_cnt = np.ones((51,), dtype=np.float64)
    for r in out_splits["train"]:
        xs = r["x"]
        L = len(xs)
        for nid in xs:
            x_cnt[int(nid)] += 1.0
        ed = r["edges"]
        n_dir_edges = len(ed)
        n_null = max(0, L * (L - 1) - n_dir_edges)
        e_cnt[0] += float(n_null)
        pos_cnt[0] += float(n_null)
        for row in ed:
            e_cnt[int(row[2])] += 1.0
            pos_cnt[int(row[3])] += 1.0

    payload = {
        "splits": out_splits,
        "x_marg": (x_cnt / x_cnt.sum()).astype(np.float32),
        "e_marg": (e_cnt / e_cnt.sum()).astype(np.float32),
        "pos_marg": (pos_cnt / pos_cnt.sum()).astype(np.float32),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Unported-Cache] Saved cache ({cache_path.stat().st_size / 1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return payload


# ==============================================================================
# PyTorch Datasets & Collators for A1, A2-S1, A2-S2, and B1
# ==============================================================================

class UnportedGraphDataset(Dataset):
    def __init__(self, items: list[dict[str, Any]], permute_nodes: bool = False, seed: int = 101):
        self.items = items
        self.permute_nodes = permute_nodes
        self.seed = seed

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        x = it["x"].astype(np.int64)
        L = len(x)
        edges = it["edges"]
        if self.permute_nodes and L > 1:
            rng = random.Random(self.seed + idx * 7919 + int(time.time() * 1000) % 65521)
            perm = list(range(L))
            rng.shuffle(perm)
            inv = [0] * L
            for ni, oi in enumerate(perm):
                inv[oi] = ni
            x = x[perm]
            if len(edges) > 0:
                new_e = edges.copy()
                for k in range(len(edges)):
                    new_e[k, 0] = inv[int(edges[k, 0])]
                    new_e[k, 1] = inv[int(edges[k, 1])]
                edges = new_e

        inst_nz = np.zeros((L, 8), dtype=np.float32)
        if self.permute_nodes:
            cnt = Counter(x.tolist())
            if any(v > 1 for v in cnt.values()):
                rng_np = np.random.default_rng((self.seed + idx * 131) & 0x7FFFFFFF)
                for fi in range(L):
                    if cnt[int(x[fi])] > 1:
                        inst_nz[fi] = rng_np.normal(0.0, 0.08, size=(8,)).astype(np.float32)
        return x, edges, inst_nz


def collate_unported_graphs(batch):
    B = len(batch)
    max_N = max(len(b[0]) for b in batch)
    X0 = torch.zeros((B, max_N), dtype=torch.long)
    E0 = torch.zeros((B, max_N, max_N), dtype=torch.long)
    P0 = torch.zeros((B, max_N, max_N), dtype=torch.long)
    mask = torch.zeros((B, max_N), dtype=torch.bool)
    inst = torch.zeros((B, max_N, 8), dtype=torch.float32)

    for b, (x, edges, nz) in enumerate(batch):
        L = len(x)
        X0[b, :L] = torch.from_numpy(x)
        mask[b, :L] = True
        inst[b, :L] = torch.from_numpy(nz)
        if len(edges) > 0:
            rows = torch.from_numpy(edges[:, 0].astype(np.int64))
            cols = torch.from_numpy(edges[:, 1].astype(np.int64))
            E0[b, rows, cols] = torch.from_numpy(edges[:, 2].astype(np.int64))
            P0[b, rows, cols] = torch.from_numpy(edges[:, 3].astype(np.int64))
    return X0, E0, P0, mask, inst


class UnportedMaskedSetDataset(Dataset):
    def __init__(self, items: list[dict[str, Any]], mask_id: int = 3000, seed: int = 2026):
        self.items = items
        self.mask_id = mask_id
        self.seed = seed

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed + idx * 7919 + int(time.time() * 1000) % 104729)
        tids = self.items[idx]["x"].astype(np.int64).tolist()
        rng.shuffle(tids)
        L = len(tids)
        m_cnt = rng.randint(1, L)
        m_set = set(rng.sample(range(L), m_cnt))
        x_in = [self.mask_id if i in m_set else tids[i] for i in range(L)]
        y_gt = [tids[i] if i in m_set else -100 for i in range(L)]
        nz = np.random.default_rng((self.seed + idx * 313) & 0x7FFFFFFF).normal(0.0, 0.08, size=(L, 8)).astype(np.float32)
        return x_in, y_gt, m_cnt / float(L), nz


def collate_masked_set(batch, mask_id: int = 3000):
    B = len(batch)
    max_L = max(len(x[0]) for x in batch)
    xt = torch.full((B, max_L), mask_id, dtype=torch.long)
    yt = torch.full((B, max_L), -100, dtype=torch.long)
    pt = torch.zeros((B, max_L), dtype=torch.bool)
    mrt = torch.zeros((B, 1), dtype=torch.float32)
    nzt = torch.zeros((B, max_L, 8), dtype=torch.float32)
    for b, (xi, yg, mr, nz) in enumerate(batch):
        L = len(xi)
        xt[b, :L] = torch.tensor(xi, dtype=torch.long)
        yt[b, :L] = torch.tensor(yg, dtype=torch.long)
        pt[b, :L] = True
        mrt[b, 0] = mr
        nzt[b, :L] = torch.from_numpy(nz)
    return xt, yt, pt, mrt, nzt


class PortedSAFEGPTDataset(Dataset):
    def __init__(self, items: list[dict[str, Any]], n_ports_arr: np.ndarray, max_seq_len: int = 128, augment_order: bool = True, seed: int = 77):
        self.n_ports_arr = n_ports_arr
        self.max_seq_len = max_seq_len
        self.augment_order = augment_order
        self.seed = seed
        # Filter to sequences fitting within `max_seq_len` (`1 + L + 2M + 1 <= max_seq_len`)
        self.items = [
            it for it in items
            if len(it["tids"]) <= 30 and (2 + len(it["tids"]) + 2 * len(it["pairs"])) <= max_seq_len
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        L = len(it["tids"])
        perm = list(range(L))
        if self.augment_order and L > 1:
            rng = random.Random(self.seed + idx * 6151 + int(time.time() * 1000) % 99991)
            if rng.random() < 0.75:
                rng.shuffle(perm)
        seq = encode_ported_mol_to_safegpt_tokens(it["tids"], it["pairs"], self.n_ports_arr, perm=perm)
        if seq is None:
            seq = encode_ported_mol_to_safegpt_tokens(it["tids"], it["pairs"], self.n_ports_arr, perm=None) or [1, 2]
        return seq[:self.max_seq_len]


def collate_safegpt(batch):
    B = len(batch)
    max_T = max(len(s) for s in batch)
    inp = torch.full((B, max_T - 1), PAD_TOK, dtype=torch.long)
    tgt = torch.full((B, max_T - 1), PAD_TOK, dtype=torch.long)
    for b, seq in enumerate(batch):
        L = len(seq) - 1
        if L > 0:
            inp[b, :L] = torch.tensor(seq[:-1], dtype=torch.long)
            tgt[b, :L] = torch.tensor(seq[1:], dtype=torch.long)
    return inp, tgt


# ==============================================================================
# Training Loops for A1, A2 (Stage 1 & Stage 2), and B1
# ==============================================================================

def _make_cosine_scheduler(opt: torch.optim.Optimizer, total_steps: int, warmup_ratio: float = 0.06):
    w_steps = max(1, int(total_steps * warmup_ratio))
    def _lr_lambda(step: int) -> float:
        if step < w_steps:
            return float(step + 1) / float(w_steps)
        prog = (step - w_steps) / float(max(1, total_steps - w_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
    return torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)


def train_a1_single_stage_graphdit(
    model: UnportedGraphDiTSingleStage,
    diff: FactorizedMarginalDiffusion,
    train_items: list[dict[str, Any]],
    valid_items: list[dict[str, Any]],
    ckpt_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    num_workers: int = 4,
) -> dict[str, Any]:
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        print(f"[Train A1] Loaded existing checkpoint {ckpt_path} (best_val={ck.get('best_val_loss'):.4f})", flush=True)
        return {"best_val_loss": ck.get("best_val_loss"), "loaded_cached": True}

    tr_loader = DataLoader(
        UnportedGraphDataset(train_items, permute_nodes=False),
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=True, collate_fn=collate_unported_graphs, drop_last=True,
    )
    va_loader = DataLoader(
        UnportedGraphDataset(valid_items[:20000], permute_nodes=False),
        batch_size=batch_size, shuffle=False, num_workers=max(1, num_workers // 2),
        pin_memory=True, collate_fn=collate_unported_graphs,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = _make_cosine_scheduler(opt, max(1, epochs * len(tr_loader)))
    best_val = float("inf")
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        tr_sum, tr_n = 0.0, 0
        for X0, E0, P0, mask, _ in tr_loader:
            X0, E0, P0, mask = X0.to(device, non_blocking=True), E0.to(device, non_blocking=True), P0.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            t_int = torch.randint(1, diff.T + 1, (X0.size(0),), device=device)
            Xt, Et, Pt = diff.sample_forward_noisy(X0, E0, P0, mask, t_int, noise_X=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                rX, rE, rP = model(Xt, Et, Pt, mask, t_int.float())
                loss, _ = compute_demodiff_eq4_loss(rX, rE, rP, X0, E0, P0, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_sum += float(loss.item()) * X0.size(0)
            tr_n += X0.size(0)

        model.eval()
        va_sum, va_n = 0.0, 0
        with torch.no_grad():
            for i_b, (X0, E0, P0, mask, _) in enumerate(va_loader):
                X0, E0, P0, mask = X0.to(device, non_blocking=True), E0.to(device, non_blocking=True), P0.to(device, non_blocking=True), mask.to(device, non_blocking=True)
                # Deterministic grid of timesteps for stable validation loss
                t_int = ((torch.arange(X0.size(0), device=device) + i_b * 17) % diff.T) + 1
                Xt, Et, Pt = diff.sample_forward_noisy(X0, E0, P0, mask, t_int, noise_X=True)
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    rX, rE, rP = model(Xt, Et, Pt, mask, t_int.float())
                    vloss, _ = compute_demodiff_eq4_loss(rX, rE, rP, X0, E0, P0, mask)
                va_sum += float(vloss.item()) * X0.size(0)
                va_n += X0.size(0)

        val_l = va_sum / max(1, va_n)
        tag = ""
        if val_l < best_val:
            best_val = val_l
            torch.save({"state_dict": model.state_dict(), "best_val_loss": best_val, "epoch": ep}, ckpt_path)
            tag = " [saved best]"
        print(f"  [A1 Single-GraphDiT] Ep {ep:02d}/{epochs} ({time.time()-t0:.1f}s) | train={tr_sum/max(1,tr_n):.4f} | val={val_l:.4f}{tag}", flush=True)

    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return {"best_val_loss": round(best_val, 4), "wall_seconds": round(time.time() - t0, 2)}


def train_a2_two_stage_graphdit(
    m_s1: MaskedSetDiffusion,
    m_s2: PermEquivariantEdgePosGraphDiT,
    diff: FactorizedMarginalDiffusion,
    train_items: list[dict[str, Any]],
    valid_items: list[dict[str, Any]],
    ckpt_s1: Path,
    ckpt_s2: Path,
    epochs_s1: int,
    epochs_s2: int,
    batch_size: int,
    lr_s1: float,
    lr_s2: float,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    num_workers: int = 4,
) -> dict[str, Any]:
    info: dict[str, Any] = {}

    # --- Stage 1: Unported 3k NPE MaskedSetDiffusion ---
    if ckpt_s1.is_file():
        ck1 = torch.load(ckpt_s1, map_location=device, weights_only=True)
        m_s1.load_state_dict(ck1["state_dict"])
        m_s1.eval()
        info["s1_best_val_nll"] = ck1.get("best_val_nll")
        print(f"[Train A2-S1] Loaded existing checkpoint {ckpt_s1} (best_val={info['s1_best_val_nll']:.4f})", flush=True)
    else:
        tr1 = DataLoader(
            UnportedMaskedSetDataset(train_items, mask_id=3000),
            batch_size=batch_size, shuffle=True, num_workers=num_workers,
            pin_memory=True, collate_fn=collate_masked_set, drop_last=True,
        )
        va1 = DataLoader(
            UnportedMaskedSetDataset(valid_items[:20000], mask_id=3000),
            batch_size=batch_size, shuffle=False, num_workers=max(1, num_workers // 2),
            pin_memory=True, collate_fn=collate_masked_set,
        )
        opt1 = torch.optim.AdamW(m_s1.parameters(), lr=lr_s1, weight_decay=1e-2)
        sch1 = _make_cosine_scheduler(opt1, max(1, epochs_s1 * len(tr1)))
        best1 = float("inf")
        t0 = time.time()
        for ep in range(1, epochs_s1 + 1):
            m_s1.train()
            ts, tn = 0.0, 0
            for xt, yt, pt, mrt, nzt in tr1:
                xt, yt, pt, mrt, nzt = [z.to(device, non_blocking=True) for z in (xt, yt, pt, mrt, nzt)]
                opt1.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    lg = m_s1(xt, pt, mrt, nzt)
                    loss = F.cross_entropy(lg.view(-1, m_s1.vocab_size), yt.view(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m_s1.parameters(), 1.0)
                opt1.step()
                sch1.step()
                n_tok = int((yt >= 0).sum().item())
                ts += float(loss.item()) * n_tok
                tn += n_tok
            m_s1.eval()
            vs, vn = 0.0, 0
            with torch.no_grad():
                for xt, yt, pt, mrt, nzt in va1:
                    xt, yt, pt, mrt, nzt = [z.to(device, non_blocking=True) for z in (xt, yt, pt, mrt, nzt)]
                    with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                        lg = m_s1(xt, pt, mrt, nzt)
                        vl = F.cross_entropy(lg.view(-1, m_s1.vocab_size), yt.view(-1), ignore_index=-100)
                    nt = int((yt >= 0).sum().item())
                    vs += float(vl.item()) * nt
                    vn += nt
            val1 = vs / max(1, vn)
            tag = ""
            if val1 < best1:
                best1 = val1
                torch.save({"state_dict": m_s1.state_dict(), "best_val_nll": best1, "epoch": ep}, ckpt_s1)
                tag = " [saved best]"
            print(f"  [A2-S1 SetDiff] Ep {ep:02d}/{epochs_s1} ({time.time()-t0:.1f}s) | train={ts/max(1,tn):.4f} | val={val1:.4f}{tag}", flush=True)
        ck1 = torch.load(ckpt_s1, map_location=device, weights_only=True)
        m_s1.load_state_dict(ck1["state_dict"])
        m_s1.eval()
        info["s1_best_val_nll"] = round(best1, 4)
        info["s1_wall_seconds"] = round(time.time() - t0, 2)

    # --- Stage 2: Permutation-Equivariant Conditional Edge/Pos Graph-DiT `(E, pos) | X` ---
    # Verify exact permutation equivariance first
    m_s2.eval()
    with torch.no_grad():
        X_t = torch.tensor([[10, 42, 7, 42]], device=device)
        E_t = torch.randn(1, 4, 4, 5, device=device)
        E_t = 0.5 * (E_t + E_t.transpose(1, 2))
        P_t = torch.randn(1, 4, 4, 51, device=device)
        nz_t = torch.randn(1, 4, 8, device=device) * 0.08
        msk_t = torch.ones(1, 4, dtype=torch.bool, device=device)
        tv_t = torch.tensor([120.0], device=device)
        perm = [2, 0, 3, 1]
        e1, p1 = m_s2(X_t, E_t, P_t, nz_t, msk_t, tv_t)
        e2, p2 = m_s2(X_t[:, perm], E_t[:, perm][:, :, perm], P_t[:, perm][:, :, perm], nz_t[:, perm], msk_t[:, perm], tv_t)
        eq_err = float(max((e1[:, perm][:, :, perm] - e2).abs().max().item(), (p1[:, perm][:, :, perm] - p2).abs().max().item()))
    info["s2_permutation_equivariance_max_error"] = eq_err
    print(f"[A2-S2] Verified permutation equivariance max error = {eq_err:.2e}", flush=True)

    if ckpt_s2.is_file():
        ck2 = torch.load(ckpt_s2, map_location=device, weights_only=True)
        m_s2.load_state_dict(ck2["state_dict"])
        m_s2.eval()
        info["s2_best_val_loss"] = ck2.get("best_val_loss")
        print(f"[Train A2-S2] Loaded existing checkpoint {ckpt_s2} (best_val={info['s2_best_val_loss']:.4f})", flush=True)
    else:
        tr2 = DataLoader(
            UnportedGraphDataset(train_items, permute_nodes=True),
            batch_size=batch_size, shuffle=True, num_workers=num_workers,
            pin_memory=True, collate_fn=collate_unported_graphs, drop_last=True,
        )
        va2 = DataLoader(
            UnportedGraphDataset(valid_items[:20000], permute_nodes=True),
            batch_size=batch_size, shuffle=False, num_workers=max(1, num_workers // 2),
            pin_memory=True, collate_fn=collate_unported_graphs,
        )
        opt2 = torch.optim.AdamW(m_s2.parameters(), lr=lr_s2, weight_decay=1e-2)
        sch2 = _make_cosine_scheduler(opt2, max(1, epochs_s2 * len(tr2)))
        best2 = float("inf")
        t0 = time.time()
        for ep in range(1, epochs_s2 + 1):
            m_s2.train()
            ts, tn = 0.0, 0
            for X0, E0, P0, mask, inst in tr2:
                X0, E0, P0, mask, inst = [z.to(device, non_blocking=True) for z in (X0, E0, P0, mask, inst)]
                t_int = torch.randint(1, diff.T + 1, (X0.size(0),), device=device)
                _, Et, Pt = diff.sample_forward_noisy(X0, E0, P0, mask, t_int, noise_X=False)
                opt2.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    rE, rP = m_s2(X0, Et, Pt, inst, mask, t_int.float())
                    loss, _ = compute_demodiff_eq4_loss(None, rE, rP, X0, E0, P0, mask)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m_s2.parameters(), 1.0)
                opt2.step()
                sch2.step()
                ts += float(loss.item()) * X0.size(0)
                tn += X0.size(0)

            m_s2.eval()
            vs, vn = 0.0, 0
            with torch.no_grad():
                for i_b, (X0, E0, P0, mask, inst) in enumerate(va2):
                    X0, E0, P0, mask, inst = [z.to(device, non_blocking=True) for z in (X0, E0, P0, mask, inst)]
                    t_int = ((torch.arange(X0.size(0), device=device) + i_b * 19) % diff.T) + 1
                    _, Et, Pt = diff.sample_forward_noisy(X0, E0, P0, mask, t_int, noise_X=False)
                    with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                        rE, rP = m_s2(X0, Et, Pt, inst, mask, t_int.float())
                        vl, _ = compute_demodiff_eq4_loss(None, rE, rP, X0, E0, P0, mask)
                    vs += float(vl.item()) * X0.size(0)
                    vn += X0.size(0)

            val2 = vs / max(1, vn)
            tag = ""
            if val2 < best2:
                best2 = val2
                torch.save({"state_dict": m_s2.state_dict(), "best_val_loss": best2, "epoch": ep}, ckpt_s2)
                tag = " [saved best]"
            print(f"  [A2-S2 EdgePos] Ep {ep:02d}/{epochs_s2} ({time.time()-t0:.1f}s) | train={ts/max(1,tn):.4f} | val={val2:.4f}{tag}", flush=True)
        ck2 = torch.load(ckpt_s2, map_location=device, weights_only=True)
        m_s2.load_state_dict(ck2["state_dict"])
        m_s2.eval()
        info["s2_best_val_loss"] = round(best2, 4)
        info["s2_wall_seconds"] = round(time.time() - t0, 2)

    return info


def train_b1_single_stage_safegpt(
    model: SingleStagePortedSAFEGPT,
    train_items: list[dict[str, Any]],
    valid_items: list[dict[str, Any]],
    n_ports_arr: np.ndarray,
    ckpt_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    num_workers: int = 4,
) -> dict[str, Any]:
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        print(f"[Train B1] Loaded existing checkpoint {ckpt_path} (best_val={ck.get('best_val_nll'):.4f})", flush=True)
        return {"best_val_nll": ck.get("best_val_nll"), "loaded_cached": True}

    tr_loader = DataLoader(
        PortedSAFEGPTDataset(train_items, n_ports_arr, max_seq_len=model.max_seq_len, augment_order=True),
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=True, collate_fn=collate_safegpt, drop_last=True,
    )
    va_loader = DataLoader(
        PortedSAFEGPTDataset(valid_items[:20000], n_ports_arr, max_seq_len=model.max_seq_len, augment_order=False),
        batch_size=batch_size, shuffle=False, num_workers=max(1, num_workers // 2),
        pin_memory=True, collate_fn=collate_safegpt,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sch = _make_cosine_scheduler(opt, max(1, epochs * len(tr_loader)))
    best_val = float("inf")
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        ts, tn = 0.0, 0
        for inp, tgt in tr_loader:
            inp, tgt = inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                lg = model(inp)
                loss = F.cross_entropy(lg.view(-1, model.vocab_size), tgt.view(-1), ignore_index=PAD_TOK)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            nt = int((tgt != PAD_TOK).sum().item())
            ts += float(loss.item()) * nt
            tn += nt

        model.eval()
        vs, vn = 0.0, 0
        with torch.no_grad():
            for inp, tgt in va_loader:
                inp, tgt = inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    lg = model(inp)
                    vl = F.cross_entropy(lg.view(-1, model.vocab_size), tgt.view(-1), ignore_index=PAD_TOK)
                nt = int((tgt != PAD_TOK).sum().item())
                vs += float(vl.item()) * nt
                vn += nt
        val_l = vs / max(1, vn)
        tag = ""
        if val_l < best_val:
            best_val = val_l
            torch.save({"state_dict": model.state_dict(), "best_val_nll": best_val, "epoch": ep}, ckpt_path)
            tag = " [saved best]"
        print(f"  [B1 Single-SAFEGPT] Ep {ep:02d}/{epochs} ({time.time()-t0:.1f}s) | train={ts/max(1,tn):.4f} | val={val_l:.4f}{tag}", flush=True)

    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return {"best_val_nll": round(best_val, 4), "wall_seconds": round(time.time() - t0, 2)}


# ==============================================================================
# Stereochemistry & Evaluation Helper Functions
# ==============================================================================

def tetrahedral_cip_signature(mol: Chem.Mol) -> tuple[str, ...]:
    """Return canonical rank-ordered CIP `(R)/(S)` tetrahedral stereocenter labels independent of `E/Z` bonds."""
    m = Chem.Mol(mol)
    # Neutralize double-bond stereo so canonical atom ranks depend strictly on constitution + tetrahedral centers
    for b in m.GetBonds():
        if b.GetStereo() != Chem.BondStereo.STEREONONE:
            b.SetStereo(Chem.BondStereo.STEREONONE)
        if b.GetBondDir() != Chem.BondDir.NONE:
            b.SetBondDir(Chem.BondDir.NONE)
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    ranks = list(Chem.CanonicalRankAtoms(m, breakTies=False, includeChirality=False))
    centers = Chem.FindMolChiralCenters(m, includeUnassigned=False)
    sig = sorted((ranks[a_idx], str(lbl)) for a_idx, lbl in centers)
    return tuple(f"{rk}:{lb}" for rk, lb in sig)


def wasserstein_1d(u: list[float], v: list[float]) -> float:
    if not u or not v:
        return 0.0
    q = np.linspace(0.0, 1.0, 400)
    return float(np.mean(np.abs(np.quantile(np.asarray(u), q) - np.quantile(np.asarray(v), q))))


def compute_intdiv(smiles_list: list[str], max_n: int = 500) -> tuple[float, float]:
    fps = []
    for s in smiles_list[:max_n]:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048))
    G = len(fps)
    if G < 2:
        return 0.0, 0.0
    s1, s2 = 0.0, 0.0
    for i in range(G):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
        for j, v in enumerate(sims):
            s2 += v * v
            if i != j:
                s1 += v
    return round(1.0 - s1 / float(G * (G - 1)), 4), round(1.0 - math.sqrt(max(0.0, s2 / float(G * G))), 4)


def sparse_record_to_adj(rec: dict[str, Any], perm: list[int] | None = None) -> tuple[list[int], list[list[int]], list[list[int]]]:
    x = rec["x"].astype(np.int64).tolist()
    L = len(x)
    if perm is None:
        perm = list(range(L))
    inv = [0] * L
    for ni, oi in enumerate(perm):
        inv[oi] = ni
    x_p = [x[oi] for oi in perm]
    b_adj = [[-1] * L for _ in range(L)]
    p_adj = [[-1] * L for _ in range(L)]
    for row in rec["edges"]:
        ni = inv[int(row[0])]
        nj = inv[int(row[1])]
        b_adj[ni][nj] = int(row[2]) - 1
        p_adj[ni][nj] = int(row[3]) - 1
    return x_p, b_adj, p_adj


# ==============================================================================
# EVAL 0: Intrinsic Tokenizer Round-Trip & Stereochemistry Preservation Audit
# ==============================================================================

def run_eval0_tokenizer_audit(
    ported_test: list[dict[str, Any]],
    unported_test: list[dict[str, Any]],
    ported_meta: list[dict[str, Any]],
    dec_pool: mp.Pool,
    n_eval: int = 5000,
) -> dict[str, Any]:
    rng = random.Random(2026)
    up_by_cid = {r["cid"]: r for r in unported_test}
    paired = [r for r in ported_test if len(r["tids"]) <= 32 and r["cid"] in up_by_cid]
    sample = rng.sample(paired, min(n_eval, len(paired)))

    # 1. Ported 3k NPE + `++1` SAFE (Ordered & Shuffled)
    p_ord_2d = p_ord_iso = p_shuf_2d = p_shuf_iso = 0
    p_chiral_tot = p_ord_cip = p_shuf_cip = 0

    # 2. Unported 3k NPE (`vocab3000ring300`) (Ordered & Shuffled)
    ord_jobs = []
    shuf_jobs = []
    gt_mols = []
    gt_cips = []
    has_chiral_flags = []

    for r in sample:
        m_gt = Chem.MolFromSmiles(r["smiles_iso"])
        gt_mols.append(m_gt)
        cip_gt = tetrahedral_cip_signature(m_gt) if (m_gt is not None and "@" in r["smiles_iso"]) else ()
        has_ch = len(cip_gt) > 0
        gt_cips.append(cip_gt)
        has_chiral_flags.append(has_ch)
        if has_ch:
            p_chiral_tot += 1

        # Ported Ordered
        sf_o = assemble_safe_plusplus([ported_meta[t]["tsmi"] for t in r["tids"]], r["pairs"])
        mo = Chem.MolFromSmiles(sf_o)
        if mo is not None:
            if Chem.MolToSmiles(mo, canonical=True, isomericSmiles=False) == r["smiles_2d"]:
                p_ord_2d += 1
            if Chem.MolToSmiles(mo, canonical=True, isomericSmiles=True) == r["smiles_iso"]:
                p_ord_iso += 1
            if has_ch and tetrahedral_cip_signature(mo) == cip_gt:
                p_ord_cip += 1

        # Ported Shuffled
        L_p = len(r["tids"])
        perm_p = list(range(L_p))
        rng.shuffle(perm_p)
        inv_p = {old_i: new_i for new_i, old_i in enumerate(perm_p)}
        shuf_tsmis = [ported_meta[r["tids"][oi]]["tsmi"] for oi in perm_p]
        shuf_pairs = [((inv_p[f1], s1), (inv_p[f2], s2)) for (f1, s1), (f2, s2) in r["pairs"]]
        rng.shuffle(shuf_pairs)
        sf_s = assemble_safe_plusplus(shuf_tsmis, shuf_pairs)
        ms = Chem.MolFromSmiles(sf_s)
        if ms is not None:
            if Chem.MolToSmiles(ms, canonical=True, isomericSmiles=False) == r["smiles_2d"]:
                p_shuf_2d += 1
            if Chem.MolToSmiles(ms, canonical=True, isomericSmiles=True) == r["smiles_iso"]:
                p_shuf_iso += 1
            if has_ch and tetrahedral_cip_signature(ms) == cip_gt:
                p_shuf_cip += 1

        # Unported jobs
        ur = up_by_cid[r["cid"]]
        ord_jobs.append(sparse_record_to_adj(ur, perm=None))
        perm_u = list(range(len(ur["x"])))
        rng.shuffle(perm_u)
        shuf_jobs.append(sparse_record_to_adj(ur, perm=perm_u))

    u_ord_dec = dec_pool.map(decode_unported_graph_worker, ord_jobs, chunksize=128)
    u_shuf_dec = dec_pool.map(decode_unported_graph_worker, shuf_jobs, chunksize=128)

    u_ord_2d = u_ord_iso = u_shuf_2d = u_shuf_iso = 0
    u_ord_cip = u_shuf_cip = 0
    for idx, r in enumerate(sample):
        has_ch = has_chiral_flags[idx]
        cip_gt = gt_cips[idx]
        c_iso_o, c_2d_o, is_s_o = u_ord_dec[idx]
        if c_2d_o == r["smiles_2d"] and is_s_o:
            u_ord_2d += 1
        if c_iso_o == r["smiles_iso"] and is_s_o:
            u_ord_iso += 1
        if has_ch and c_iso_o and is_s_o:
            mo_u = Chem.MolFromSmiles(c_iso_o)
            if mo_u is not None and tetrahedral_cip_signature(mo_u) == cip_gt:
                u_ord_cip += 1

        c_iso_s, c_2d_s, is_s_s = u_shuf_dec[idx]
        if c_2d_s == r["smiles_2d"] and is_s_s:
            u_shuf_2d += 1
        if c_iso_s == r["smiles_iso"] and is_s_s:
            u_shuf_iso += 1
        if has_ch and c_iso_s and is_s_s:
            ms_u = Chem.MolFromSmiles(c_iso_s)
            if ms_u is not None and tetrahedral_cip_signature(ms_u) == cip_gt:
                u_shuf_cip += 1

    N = max(1, len(sample))
    Nc = max(1, p_chiral_tot)
    res = {
        "n_evaluated": len(sample),
        "n_tetrahedral_chiral_subset": p_chiral_tot,
        "unported_3k_npe": {
            "ordered_2d_exact_rate": round(u_ord_2d / N, 4),
            "shuffled_2d_exact_rate": round(u_shuf_2d / N, 4),
            "ordered_tetrahedral_chiral_cip_rate": round(u_ord_cip / Nc, 4),
            "shuffled_tetrahedral_chiral_cip_rate": round(u_shuf_cip / Nc, 4),
            "ordered_full_isomeric_exact_rate": round(u_ord_iso / N, 4),
            "shuffled_full_isomeric_exact_rate": round(u_shuf_iso / N, 4),
        },
        "ported_3k_npe_plusplus_safe": {
            "ordered_2d_exact_rate": round(p_ord_2d / N, 4),
            "shuffled_2d_exact_rate": round(p_shuf_2d / N, 4),
            "ordered_tetrahedral_chiral_cip_rate": round(p_ord_cip / Nc, 4),
            "shuffled_tetrahedral_chiral_cip_rate": round(p_shuf_cip / Nc, 4),
            "ordered_full_isomeric_exact_rate": round(p_ord_iso / N, 4),
            "shuffled_full_isomeric_exact_rate": round(p_shuf_iso / N, 4),
        },
    }
    print(f"[Eval 0 Tokenizer Audit] Unported shuffled chiral CIP={res['unported_3k_npe']['shuffled_tetrahedral_chiral_cip_rate']*100:.2f}% vs Ported={res['ported_3k_npe_plusplus_safe']['shuffled_tetrahedral_chiral_cip_rate']*100:.2f}%", flush=True)
    return res


# ==============================================================================
# Unified Model Generation Dispatch (`A1`, `A2`, `B1`, `B2`)
# ==============================================================================

@torch.no_grad()
def sample_unported_set_stage1(
    m_s1: MaskedSetDiffusion,
    specs: list[tuple[int, list[int]]],
    rng: random.Random,
    device: torch.device,
    temperature: float = 0.85,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> list[list[int]]:
    """Unconstrained MaskedSetDiffusion sampler for unported 3k NPE nodes (`A2 Stage 1` — no port counts exist)."""
    B = len(specs)
    mask_id = m_s1.mask_id
    xs = []
    queues = []
    ptrs = [0] * B
    Ls = []
    for L_b, fixed_b in specs:
        Lb = max(1, min(32, int(L_b)))
        Ls.append(Lb)
        row = [mask_id] * Lb
        for i, nid in enumerate(fixed_b[:Lb]):
            row[i] = int(nid)
        xs.append(row)
        mp_idx = [i for i in range(Lb) if row[i] == mask_id]
        rng.shuffle(mp_idx)
        queues.append(mp_idx)

    while True:
        active = [b for b in range(B) if ptrs[b] < len(queues[b])]
        if not active:
            break
        B_a = len(active)
        max_L = max(Ls[b] for b in active)
        xt = torch.full((B_a, max_L), mask_id, dtype=torch.long, device=device)
        pt = torch.zeros((B_a, max_L), dtype=torch.bool, device=device)
        mrt = torch.zeros((B_a, 1), dtype=torch.float32, device=device)
        nz = torch.from_numpy(
            np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, 0.08, size=(B_a, max_L, 8)).astype(np.float32)
        ).to(device)
        for i_a, b in enumerate(active):
            Lb = Ls[b]
            rem = len(queues[b]) - ptrs[b]
            xt[i_a, :Lb] = torch.tensor(xs[b], dtype=torch.long, device=device)
            pt[i_a, :Lb] = True
            mrt[i_a, 0] = rem / float(Lb)
        with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
            lg_batch = m_s1(xt, pt, mrt, nz).cpu().numpy()
        for i_a, b in enumerate(active):
            q = queues[b]
            rem = len(q) - ptrs[b]
            step_k = 2 if rem > 4 else 1
            for _ in range(step_k):
                if ptrs[b] >= len(q):
                    break
                pos = q[ptrs[b]]
                cl = lg_batch[i_a, pos] / max(temperature, 1e-3)
                cl -= cl.max()
                pr = np.exp(cl.astype(np.float64))
                pr /= pr.sum()
                xs[b][pos] = int(rng.choices(range(m_s1.vocab_size), weights=pr.tolist(), k=1)[0])
                ptrs[b] += 1
    for row in xs:
        rng.shuffle(row)
    return xs


def generate_batch_for_ablation_model(
    model_key: str,
    n_samples: int,
    seed_rng: random.Random,
    bundle: dict[str, Any],
    anchors_per_item: list[list[int]] | None = None,
    lengths_per_item: list[int] | None = None,
) -> list[tuple[str | None, str | None, bool]]:
    """Generate `n_samples` molecules for `model_key` in `{'A1', 'A2', 'B1', 'B2'}`.
    Returns list of `(canon_iso_largest, canon_2d_largest, is_strict_single_component)`.
    """
    device = bundle["device"]
    amp_en, amp_dt = bundle["amp_enabled"], bundle["amp_dtype"]
    dec_pool = bundle["dec_pool"]

    if model_key in ("A1", "A2"):
        emp_lens = bundle["unported_emp_lengths"]
        Ls = lengths_per_item if lengths_per_item is not None else [int(seed_rng.choice(emp_lens)) for _ in range(n_samples)]
        ancs = anchors_per_item if anchors_per_item is not None else [[] for _ in range(n_samples)]
        Ls = [min(30, max(L, len(a) + 2, 3)) for L, a in zip(Ls, ancs)]

        raw_graphs = []
        bs = 256
        for st in range(0, n_samples, bs):
            ed = min(n_samples, st + bs)
            sub_L = Ls[st:ed]
            sub_a = ancs[st:ed]
            if model_key == "A1":
                g_sub = sample_unported_graphdit_batch(
                    diff=bundle["diff"], lengths=sub_L, node_atom_counts=bundle["unported_atom_counts"],
                    device=device, sample_steps=bundle["sample_steps"],
                    amp_enabled=amp_en, amp_dtype=amp_dt,
                    single_stage_model=bundle["A1"], fixed_nodes_per_item=sub_a,
                )
            else:
                x0_bags = sample_unported_set_stage1(
                    m_s1=bundle["A2_S1"], specs=list(zip(sub_L, sub_a)),
                    rng=seed_rng, device=device, temperature=0.85,
                    amp_enabled=amp_en, amp_dtype=amp_dt,
                )
                g_sub = sample_unported_graphdit_batch(
                    diff=bundle["diff"], lengths=[len(x) for x in x0_bags],
                    node_atom_counts=bundle["unported_atom_counts"],
                    device=device, sample_steps=bundle["sample_steps"],
                    amp_enabled=amp_en, amp_dtype=amp_dt,
                    two_stage_x0_per_item=x0_bags, two_stage_edge_model=bundle["A2_S2"],
                )
            raw_graphs.extend(g_sub)
        return dec_pool.map(decode_unported_graph_worker, raw_graphs, chunksize=max(8, len(raw_graphs) // 24))

    elif model_key == "B1":
        ancs = anchors_per_item
        raw_safes = []
        bs = 256
        for st in range(0, n_samples, bs):
            ed = min(n_samples, st + bs)
            sub_pref = ancs[st:ed] if ancs is not None else None
            sf_sub = batched_safegpt_generate(
                model=bundle["B1"], meta=bundle["ported_meta"], batch_size=(ed - st),
                rng=seed_rng, device=device, temperature=0.85,
                amp_enabled=amp_en, amp_dtype=amp_dt, prefix_frags_per_item=sub_pref,
            )
            raw_safes.extend(sf_sub)
    elif model_key == "B2":
        emp_lens = bundle["ported_emp_lengths"]
        Ls = lengths_per_item if lengths_per_item is not None else [int(seed_rng.choice(emp_lens)) for _ in range(n_samples)]
        ancs = anchors_per_item if anchors_per_item is not None else [[] for _ in range(n_samples)]
        specs = [(min(30, max(L, len(a) + 2, 2)), list(a)) for L, a in zip(Ls, ancs)]
        raw_safes = []
        bs = 256
        for st in range(0, n_samples, bs):
            ed = min(n_samples, st + bs)
            sub_sp = specs[st:ed]
            bags = batched_sample_fragment_sets(
                model1=bundle["B2_S1"], specs=sub_sp, bk_counts=bundle["bk_counts"], tot_ports=bundle["tot_ports"],
                rng=seed_rng, device=device, temperature=0.85, amp_enabled=amp_en, amp_dtype=amp_dt,
            )
            v_i = [i for i, bg in enumerate(bags) if bg is not None]
            sfs = batched_plusplus_decode(
                model2=bundle["B2_S2"], bags=[bags[i] for i in v_i], meta=bundle["ported_meta"],
                rng=seed_rng, device=device, temperature=0.18, amp_enabled=amp_en, amp_dtype=amp_dt,
            )
            mp_sf = dict(zip(v_i, sfs))
            raw_safes.extend([mp_sf.get(i) for i in range(len(sub_sp))])
    else:
        raise ValueError(model_key)

    out_ported: list[tuple[str | None, str | None, bool]] = []
    for sf in raw_safes:
        if not sf:
            out_ported.append((None, None, False))
            continue
        m = Chem.MolFromSmiles(sf)
        if m is None:
            out_ported.append((None, None, False))
            continue
        full_iso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
        if not full_iso:
            out_ported.append((None, None, False))
            continue
        parts = full_iso.split(".")
        is_single = (len(parts) == 1)
        lg_smi = parts[0] if is_single else max(parts, key=len)
        lm = Chem.MolFromSmiles(lg_smi)
        if lm is None:
            out_ported.append((None, None, False))
            continue
        out_ported.append((
            Chem.MolToSmiles(lm, canonical=True, isomericSmiles=True),
            Chem.MolToSmiles(lm, canonical=True, isomericSmiles=False),
            is_single,
        ))
    return out_ported


# ==============================================================================
# EVAL 1: De Novo Unconditional Generation (3 Seeds x 1,000 Molecules)
# ==============================================================================

def run_eval1_denovo(
    bundle: dict[str, Any],
    test_ref_props: dict[str, list[float]],
    train_s2d: set[str],
    n_gen: int,
    seeds: list[int],
) -> dict[str, Any]:
    results = {}
    for mk in ("A1", "A2", "B1", "B2"):
        seed_runs = []
        for sd in seeds:
            rng = random.Random(sd)
            np.random.seed(sd)
            torch.manual_seed(sd)
            t0 = time.time()
            dec = generate_batch_for_ablation_model(mk, n_gen, rng, bundle)
            wall = time.time() - t0

            n_any = 0
            n_single = 0
            strict_s2d = []
            strict_siso = []
            qeds, sas, mws, lps = [], [], [], []
            for c_iso, c_2d, is_s in dec:
                if c_2d:
                    n_any += 1
                if c_2d and is_s:
                    n_single += 1
                    strict_s2d.append(c_2d)
                    strict_siso.append(c_iso)
                    m = Chem.MolFromSmiles(c_iso)
                    if m is not None:
                        qeds.append(float(QED.qed(m)))
                        sas.append(float(sascorer.calculateScore(m)))
                        mws.append(float(Descriptors.MolWt(m)))
                        lps.append(float(Crippen.MolLogP(m)))

            uniq_s2d = set(strict_s2d)
            uniq_rate = len(uniq_s2d) / float(max(1, len(strict_s2d)))
            nov_rate = sum(1 for s in uniq_s2d if s not in train_s2d) / float(max(1, len(uniq_s2d)))
            d1, d2 = compute_intdiv(list(set(strict_siso)))

            seed_runs.append({
                "seed": sd,
                "attempted": n_gen,
                "any_component_valid_rate": round(n_any / float(n_gen), 4),
                "strict_single_component_valid_rate": round(n_single / float(n_gen), 4),
                "uniqueness_rate": round(uniq_rate, 4),
                "novelty_vs_715k_rate": round(nov_rate, 4),
                "intdiv1": d1,
                "intdiv2": d2,
                "mean_qed": round(float(np.mean(qeds)) if qeds else 0.0, 4),
                "mean_sa": round(float(np.mean(sas)) if sas else 10.0, 3),
                "w1_qed": round(wasserstein_1d(qeds, test_ref_props["qed"]), 4) if qeds else 9.9,
                "w1_sa": round(wasserstein_1d(sas, test_ref_props["sa"]), 4) if sas else 9.9,
                "w1_mw": round(wasserstein_1d(mws, test_ref_props["mw"]), 2) if mws else 999.0,
                "w1_logp": round(wasserstein_1d(lps, test_ref_props["logp"]), 4) if lps else 9.9,
                "molecules_per_sec": round(n_gen / max(wall, 1e-3), 2),
            })
        agg = {}
        for k in seed_runs[0]:
            if k == "seed":
                continue
            vs = [float(r[k]) for r in seed_runs]
            agg[f"{k}_mean"] = round(float(np.mean(vs)), 4)
            agg[f"{k}_std"] = round(float(np.std(vs)), 4)
        agg["per_seed"] = seed_runs
        results[mk] = agg
        print(
            f"[Eval 1 DeNovo | {mk}] StrictSingle={agg['strict_single_component_valid_rate_mean']*100:.2f}% "
            f"(AnyValid={agg['any_component_valid_rate_mean']*100:.2f}%) | Uniq={agg['uniqueness_rate_mean']*100:.1f}% "
            f"| SA={agg['mean_sa_mean']:.2f} | W1_QED={agg['w1_qed_mean']:.4f} | {agg['molecules_per_sec_mean']:.1f} mol/s",
            flush=True,
        )
    return results


# ==============================================================================
# EVAL 2: Stage-2 Unordered Multiset Assembly (`A2` vs `B2` General + Chiral Subset)
# ==============================================================================

def run_eval2_stage2_assembly(
    bundle: dict[str, Any],
    ported_test: list[dict[str, Any]],
    unported_test: list[dict[str, Any]],
    n_general: int = 1000,
    n_chiral: int = 1000,
    n_perm_check: int = 200,
) -> dict[str, Any]:
    rng = random.Random(303)
    up_by_cid = {r["cid"]: r for r in unported_test if 2 <= len(r["x"]) <= 30}
    elig = [r for r in ported_test if 2 <= len(r["tids"]) <= 30 and r["cid"] in up_by_cid]
    gen_sub = rng.sample(elig, min(n_general, len(elig)))

    chiral_elig = []
    for r in elig:
        if "@" in r["smiles_iso"]:
            m = Chem.MolFromSmiles(r["smiles_iso"])
            if m is not None and len(tetrahedral_cip_signature(m)) >= 1:
                chiral_elig.append(r)
    chi_sub = rng.sample(chiral_elig, min(n_chiral, len(chiral_elig)))

    device = bundle["device"]
    amp_en, amp_dt = bundle["amp_enabled"], bundle["amp_dtype"]
    dec_pool = bundle["dec_pool"]

    def _eval_subset(sub_list: list[dict[str, Any]], check_chiral: bool) -> dict[str, dict[str, float]]:
        N = max(1, len(sub_list))
        gt_cips = [tetrahedral_cip_signature(Chem.MolFromSmiles(r["smiles_iso"])) if check_chiral else () for r in sub_list]

        # --- B2 Stage 2 (`PortPointerAssembler`, K=8 parallel samples per molecule via batched_plusplus_decode!) ---
        b2_bags_k8 = []
        for r in sub_list:
            for k_try in range(8):
                bg = list(r["tids"])
                rng.shuffle(bg)
                b2_bags_k8.append(bg)
        b2_sfs = []
        for st in range(0, len(b2_bags_k8), 512):
            ed = min(len(b2_bags_k8), st + 512)
            # First sample of each molecule uses greedy/low-temp 0.05, remaining 7 use diversity temp 0.35
            b2_sfs.extend(batched_plusplus_decode(
                model2=bundle["B2_S2"], bags=b2_bags_k8[st:ed], meta=bundle["ported_meta"],
                rng=rng, device=device, temperature=0.25, amp_enabled=amp_en, amp_dtype=amp_dt,
            ))

        b2_val1 = b2_t1_2d = b2_t8_2d = b2_t1_cip = b2_t8_cip = b2_t1_iso = b2_t8_iso = 0
        for idx, r in enumerate(sub_list):
            k_sfs = b2_sfs[idx * 8:(idx + 1) * 8]
            hit8_2d = hit8_cip = hit8_iso = False
            for ki, sf in enumerate(k_sfs):
                if not sf:
                    continue
                m = Chem.MolFromSmiles(sf)
                if m is None:
                    continue
                s_iso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                if "." in s_iso:
                    continue
                s_2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                if ki == 0:
                    b2_val1 += 1
                is_2d = (s_2d == r["smiles_2d"])
                is_iso = (s_iso == r["smiles_iso"])
                is_cip = (is_2d and tetrahedral_cip_signature(m) == gt_cips[idx]) if check_chiral else is_2d
                if ki == 0:
                    if is_2d: b2_t1_2d += 1
                    if is_iso: b2_t1_iso += 1
                    if is_cip: b2_t1_cip += 1
                if is_2d: hit8_2d = True
                if is_iso: hit8_iso = True
                if is_cip: hit8_cip = True
            if hit8_2d: b2_t8_2d += 1
            if hit8_iso: b2_t8_iso += 1
            if hit8_cip: b2_t8_cip += 1

        # --- A2 Stage 2 (`PermEquivariantEdgePosGraphDiT`, K=8 parallel samples per molecule!) ---
        a2_x0_k8 = []
        for r in sub_list:
            ur = up_by_cid[r["cid"]]
            for _ in range(8):
                bg = ur["x"].astype(np.int64).tolist()
                rng.shuffle(bg)
                a2_x0_k8.append(bg)
        a2_graphs = []
        for st in range(0, len(a2_x0_k8), 256):
            ed = min(len(a2_x0_k8), st + 256)
            sub_x = a2_x0_k8[st:ed]
            a2_graphs.extend(sample_unported_graphdit_batch(
                diff=bundle["diff"], lengths=[len(x) for x in sub_x],
                node_atom_counts=bundle["unported_atom_counts"],
                device=device, sample_steps=bundle["sample_steps"],
                amp_enabled=amp_en, amp_dtype=amp_dt,
                two_stage_x0_per_item=sub_x, two_stage_edge_model=bundle["A2_S2"],
            ))
        a2_decs = dec_pool.map(decode_unported_graph_worker, a2_graphs, chunksize=128)

        a2_val1 = a2_t1_2d = a2_t8_2d = a2_t1_cip = a2_t8_cip = a2_t1_iso = a2_t8_iso = 0
        for idx, r in enumerate(sub_list):
            k_decs = a2_decs[idx * 8:(idx + 1) * 8]
            hit8_2d = hit8_cip = hit8_iso = False
            for ki, (s_iso, s_2d, is_s) in enumerate(k_decs):
                if not s_2d or not is_s:
                    continue
                if ki == 0:
                    a2_val1 += 1
                is_2d = (s_2d == r["smiles_2d"])
                is_iso = (s_iso == r["smiles_iso"])
                is_cip = False
                if check_chiral and is_2d and s_iso:
                    m = Chem.MolFromSmiles(s_iso)
                    is_cip = (m is not None and tetrahedral_cip_signature(m) == gt_cips[idx])
                elif not check_chiral:
                    is_cip = is_2d
                if ki == 0:
                    if is_2d: a2_t1_2d += 1
                    if is_iso: a2_t1_iso += 1
                    if is_cip: a2_t1_cip += 1
                if is_2d: hit8_2d = True
                if is_iso: hit8_iso = True
                if is_cip: hit8_cip = True
            if hit8_2d: a2_t8_2d += 1
            if hit8_iso: a2_t8_iso += 1
            if hit8_cip: a2_t8_cip += 1

        return {
            "A2_unported_two_stage": {
                "n_evaluated": len(sub_list),
                "strict_single_component_valid_rate": round(a2_val1 / N, 4),
                "top1_2d_exact_rate": round(a2_t1_2d / N, 4),
                "top8_2d_exact_rate": round(a2_t8_2d / N, 4),
                "top1_tetrahedral_chiral_exact_rate": round(a2_t1_cip / N, 4),
                "top8_tetrahedral_chiral_exact_rate": round(a2_t8_cip / N, 4),
                "top1_full_isomeric_exact_rate": round(a2_t1_iso / N, 4),
                "top8_full_isomeric_exact_rate": round(a2_t8_iso / N, 4),
                "stereocenter_retention_given_top1_2d": round(a2_t1_cip / max(1, a2_t1_2d), 4),
            },
            "B2_ported_two_stage_ours": {
                "n_evaluated": len(sub_list),
                "strict_single_component_valid_rate": round(b2_val1 / N, 4),
                "top1_2d_exact_rate": round(b2_t1_2d / N, 4),
                "top8_2d_exact_rate": round(b2_t8_2d / N, 4),
                "top1_tetrahedral_chiral_exact_rate": round(b2_t1_cip / N, 4),
                "top8_tetrahedral_chiral_exact_rate": round(b2_t8_cip / N, 4),
                "top1_full_isomeric_exact_rate": round(b2_t1_iso / N, 4),
                "top8_full_isomeric_exact_rate": round(b2_t8_iso / N, 4),
                "stereocenter_retention_given_top1_2d": round(b2_t1_cip / max(1, b2_t1_2d), 4),
            },
        }

    gen_res = _eval_subset(gen_sub, check_chiral=False)
    chi_res = _eval_subset(chi_sub, check_chiral=True)

    # 5-Permutation deterministic greedy consistency on `B2`
    perm_sub = gen_sub[:min(n_perm_check, len(gen_sub))]
    cons_ok = 0
    for r in perm_sub:
        outs = set()
        for p_i in range(5):
            bg = list(r["tids"])
            random.Random(900 + p_i).shuffle(bg)
            sf, _ = sequential_plusplus_decode(bundle["B2_S2"], bg, bundle["ported_meta"], random.Random(0), device, temperature=0.0)
            m = Chem.MolFromSmiles(sf) if sf else None
            outs.add(Chem.MolToSmiles(m, canonical=True, isomericSmiles=True) if m else f"INV_{p_i}")
        if len(outs) == 1:
            cons_ok += 1
    gen_res["B2_ported_two_stage_ours"]["five_permutation_greedy_consistency_rate"] = round(cons_ok / max(1, len(perm_sub)), 4)

    print(
        f"[Eval 2 Assembly] General Top-8 2D: A2={gen_res['A2_unported_two_stage']['top8_2d_exact_rate']*100:.1f}% vs "
        f"B2={gen_res['B2_ported_two_stage_ours']['top8_2d_exact_rate']*100:.1f}% | "
        f"Chiral Top-8 Stereo: A2={chi_res['A2_unported_two_stage']['top8_tetrahedral_chiral_exact_rate']*100:.1f}% "
        f"(retain|2D={chi_res['A2_unported_two_stage']['stereocenter_retention_given_top1_2d']*100:.1f}%) vs "
        f"B2={chi_res['B2_ported_two_stage_ours']['top8_tetrahedral_chiral_exact_rate']*100:.1f}% "
        f"(retain|2D={chi_res['B2_ported_two_stage_ours']['stereocenter_retention_given_top1_2d']*100:.1f}%)",
        flush=True,
    )
    return {"general_unseen_test": gen_res, "tetrahedral_chiral_unseen_test": chi_res}


# ==============================================================================
# EVAL 3: Multi-Motif Inpainting (`k=1,2,3`) & Anchor-Order Swap Sensitivity
# ==============================================================================

def run_eval3_multimotif_and_orderswap(
    bundle: dict[str, Any],
    ported_test: list[dict[str, Any]],
    unported_test: list[dict[str, Any]],
    n_inpaint: int = 400,
    n_swap: int = 300,
) -> dict[str, Any]:
    rng = random.Random(404)
    p_meta = bundle["ported_meta"]
    p_submols = bundle["ported_submols"]
    u_submols = bundle["unported_submols"]
    u_acnts = bundle["unported_atom_counts"]

    up_by_cid = {r["cid"]: r for r in unported_test}
    rich = []
    for r in ported_test:
        if r["cid"] not in up_by_cid or len(r["tids"]) > 24:
            continue
        ur = up_by_cid[r["cid"]]
        if len(ur["x"]) > 24:
            continue
        p_multi = [t for t in set(r["tids"]) if p_meta[t]["n_heavy"] >= 4 and p_meta[t]["n_ports"] >= 1 and p_submols[t] is not None]
        u_multi = [int(n) for n in set(ur["x"].tolist()) if int(u_acnts[int(n)]) >= 4 and u_submols[int(n)] is not None]
        if len(p_multi) >= 3 and len(u_multi) >= 3:
            rich.append((r, ur, p_multi, u_multi))

    sub_items = rng.sample(rich, min(n_inpaint, len(rich)))
    out_k: dict[str, Any] = {}

    for k in (1, 2, 3):
        p_ancs, p_lens, u_ancs, u_lens = [], [], [], []
        for r, ur, pm, um in sub_items:
            pa = rng.sample(pm, k)
            ua = rng.sample(um, k)
            p_ancs.append(pa)
            p_lens.append(max(len(r["tids"]), k + 2))
            u_ancs.append(ua)
            u_lens.append(max(len(ur["x"]), k + 2))

        k_res = {}
        for mk in ("A1", "A2", "B1", "B2"):
            is_u = mk in ("A1", "A2")
            anc_use = u_ancs if is_u else p_ancs
            len_use = u_lens if is_u else p_lens
            sm_cache = u_submols if is_u else p_submols

            dec = generate_batch_for_ablation_model(mk, len(sub_items), random.Random(500 + k), bundle, anc_use, len_use)
            n_val = 0
            n_ret = 0
            for idx, (c_iso, c_2d, is_s) in enumerate(dec):
                if c_iso and is_s:
                    m = Chem.MolFromSmiles(c_iso)
                    if m is not None:
                        n_val += 1
                        if all(m.HasSubstructMatch(sm_cache[a]) for a in anc_use[idx]):
                            n_ret += 1
            N = max(1, len(sub_items))
            k_res[mk] = {
                "strict_single_component_valid_rate": round(n_val / N, 4),
                "co_retention_of_valid_rate": round(n_ret / max(1, n_val), 4),
                "co_retention_overall_rate": round(n_ret / N, 4),
            }
        out_k[f"k={k}"] = k_res
        print(
            f"[Eval 3 Inpaint k={k}] Overall Valid+Retained: "
            + " | ".join(f"{mk}={k_res[mk]['co_retention_overall_rate']*100:.1f}% (val={k_res[mk]['strict_single_component_valid_rate']*100:.1f}%)" for mk in ("A1", "A2", "B1", "B2")),
            flush=True,
        )

    # Explicit Anchor-Order Swap Test (`[m1, m2]` vs `[m2, m1]` across 5 seeds per pair)
    swap_items = sub_items[:min(n_swap, len(sub_items))]
    swap_res = {}
    p_ord1 = [rng.sample(pm, 2) for _, _, pm, _ in swap_items]
    p_ord2 = [[a[1], a[0]] for a in p_ord1]
    p_ls = [max(len(r["tids"]), 4) for r, _, _, _ in swap_items]

    u_ord1 = [rng.sample(um, 2) for _, _, _, um in swap_items]
    u_ord2 = [[a[1], a[0]] for a in u_ord1]
    u_ls = [max(len(ur["x"]), 4) for _, ur, _, _ in swap_items]

    for mk in ("A1", "A2", "B1", "B2"):
        is_u = mk in ("A1", "A2")
        o1 = u_ord1 if is_u else p_ord1
        o2 = u_ord2 if is_u else p_ord2
        ls = u_ls if is_u else p_ls
        sm_c = u_submols if is_u else p_submols

        # Average retention rate per pair across 3 matched seeds under Order 1 vs Order 2
        pair_r1 = np.zeros(len(swap_items), dtype=np.float64)
        pair_r2 = np.zeros(len(swap_items), dtype=np.float64)
        for s_try in range(3):
            d1 = generate_batch_for_ablation_model(mk, len(swap_items), random.Random(700 + s_try), bundle, o1, ls)
            d2 = generate_batch_for_ablation_model(mk, len(swap_items), random.Random(700 + s_try), bundle, o2, ls)
            for i in range(len(swap_items)):
                m1 = Chem.MolFromSmiles(d1[i][0]) if (d1[i][0] and d1[i][2]) else None
                m2 = Chem.MolFromSmiles(d2[i][0]) if (d2[i][0] and d2[i][2]) else None
                if m1 is not None and all(m1.HasSubstructMatch(sm_c[a]) for a in o1[i]):
                    pair_r1[i] += 1.0 / 3.0
                if m2 is not None and all(m2.HasSubstructMatch(sm_c[a]) for a in o2[i]):
                    pair_r2[i] += 1.0 / 3.0

        swap_res[mk] = {
            "order_ab_retention": round(float(pair_r1.mean()), 4),
            "order_ba_retention": round(float(pair_r2.mean()), 4),
            "mean_abs_pair_retention_gap": round(float(np.abs(pair_r1 - pair_r2).mean()), 4),
        }
    out_k["order_swap_k2"] = swap_res
    return out_k


# ==============================================================================
# EVAL 4: Specialized Stereochemistry-Preserving Inverse Design (4A + 4B)
# ==============================================================================

def _build_chiral_template_submol(smi_or_tsmi: str, is_ported: bool) -> Chem.Mol | None:
    """Build aromatized RDKit substructure query preserving `@/@@` chirality on internal chiral centers."""
    import re
    if "@" not in smi_or_tsmi:
        return None
    if is_ported:
        capped = re.sub(r"\[\*:(\d+)\]", lambda m: f"[{14 + int(m.group(1))}CH3]", smi_or_tsmi)
        m = Chem.MolFromSmiles(capped)
        if m is None or len(Chem.FindMolChiralCenters(m, includeUnassigned=False)) == 0:
            return None
        wild = Chem.MolFromSmarts("[!#1]").GetAtomWithIdx(0)
        rw = Chem.RWMol(m)
        for a in list(rw.GetAtoms()):
            if a.GetIsotope() >= 14:
                rw.ReplaceAtom(a.GetIdx(), wild)
        return rw.GetMol()
    else:
        m = Chem.MolFromSmiles(smi_or_tsmi)
        if m is None or len(Chem.FindMolChiralCenters(m, includeUnassigned=False)) == 0:
            return None
        return m


def run_eval4_stereochemistry_tasks(
    bundle: dict[str, Any],
    ported_train: list[dict[str, Any]],
    ported_test: list[dict[str, Any]],
    unported_train: list[dict[str, Any]],
    unported_test: list[dict[str, Any]],
    seeds: list[int],
    n_inpaint_chiral: int = 400,
    chiral_mpo_budget: int = 1280,
) -> dict[str, Any]:
    rng = random.Random(808)
    p_meta = bundle["ported_meta"]
    u_smis = bundle["unported_idx_to_smi"]
    u_acnts = bundle["unported_atom_counts"]

    p_chiral_q = [
        _build_chiral_template_submol(m["tsmi"], is_ported=True) if ("@" in m["tsmi"] and m["n_heavy"] >= 4 and m["n_ports"] >= 1) else None
        for m in p_meta
    ]
    u_chiral_q = [
        _build_chiral_template_submol(s, is_ported=False) if ("@" in s and int(u_acnts[i]) >= 4) else None
        for i, s in enumerate(u_smis)
    ]

    def _strictly_discriminates_enantiomer(mol_gt: Chem.Mol, siso_gt: str, q_sub: Chem.Mol) -> bool:
        if not mol_gt.HasSubstructMatch(q_sub, useChirality=True):
            return False
        flipped = siso_gt.replace("@@", "__TMP__").replace("@", "@@").replace("__TMP__", "@")
        mf = Chem.MolFromSmiles(flipped)
        if mf is not None and mf.HasSubstructMatch(q_sub, useChirality=True):
            return False
        return True

    # --- Eval 4A: Chiral Anchor Motif Completion (`useChirality=True` vs `False`) ---
    p_cand_items = []
    for r in ported_test:
        if len(r["tids"]) > 24:
            continue
        ch_tids = [t for t in set(r["tids"]) if p_chiral_q[t] is not None]
        if ch_tids:
            m_gt = Chem.MolFromSmiles(r["smiles_iso"])
            valid_ch = [t for t in ch_tids if m_gt is not None and _strictly_discriminates_enantiomer(m_gt, r["smiles_iso"], p_chiral_q[t])]
            if valid_ch:
                p_cand_items.append((r, valid_ch[0]))

    u_cand_items = []
    for ur in unported_test:
        if len(ur["x"]) > 24:
            continue
        ch_nids = [int(n) for n in set(ur["x"].tolist()) if u_chiral_q[int(n)] is not None]
        if ch_nids:
            m_gt = Chem.MolFromSmiles(ur["smiles_iso"])
            valid_ch = [n for n in ch_nids if m_gt is not None and _strictly_discriminates_enantiomer(m_gt, ur["smiles_iso"], u_chiral_q[n])]
            if valid_ch:
                u_cand_items.append((ur, valid_ch[0]))

    p_sel = rng.sample(p_cand_items, min(n_inpaint_chiral, len(p_cand_items)))
    u_sel = rng.sample(u_cand_items, min(n_inpaint_chiral, len(u_cand_items)))

    res_4a = {}
    for mk in ("A1", "A2", "B1", "B2"):
        is_u = mk in ("A1", "A2")
        sel = u_sel if is_u else p_sel
        q_arr = u_chiral_q if is_u else p_chiral_q
        ancs = [[a] for _, a in sel]
        lens = [max(len(r["x"] if is_u else r["tids"]), 4) for r, _ in sel]

        dec = generate_batch_for_ablation_model(mk, len(sel), random.Random(888), bundle, ancs, lens)
        n_val = n_2d_ret = n_3d_ret = 0
        for idx, (c_iso, _c2d, is_s) in enumerate(dec):
            if c_iso and is_s:
                m = Chem.MolFromSmiles(c_iso)
                if m is not None:
                    n_val += 1
                    q_sub = q_arr[ancs[idx][0]]
                    if q_sub is not None and m.HasSubstructMatch(q_sub, useChirality=False):
                        n_2d_ret += 1
                        if m.HasSubstructMatch(q_sub, useChirality=True):
                            n_3d_ret += 1
        N = max(1, len(sel))
        res_4a[mk] = {
            "n_evaluated": len(sel),
            "strict_single_component_valid_rate": round(n_val / N, 4),
            "constitutional_2d_retention_rate": round(n_2d_ret / N, 4),
            "chiral_config_exact_retention_rate": round(n_3d_ret / N, 4),
            "stereocenter_fidelity_given_2d_match": round(n_3d_ret / max(1, n_2d_ret), 4),
            "stereocenter_inversion_or_loss_rate": round(1.0 - (n_3d_ret / max(1, n_2d_ret)), 4),
        }
        print(
            f"[Eval 4A Chiral-Inpaint | {mk}] Valid={res_4a[mk]['strict_single_component_valid_rate']*100:.1f}% | "
            f"ChiralRetain={res_4a[mk]['chiral_config_exact_retention_rate']*100:.1f}% "
            f"(Fidelity|2D={res_4a[mk]['stereocenter_fidelity_given_2d_match']*100:.1f}%)",
            flush=True,
        )

    # --- Eval 4B: Enantiomer-Sensitive Chiral Drug Rediscovery / MPO (`(R)-Albuterol` [Levalbuterol]) ---
    r_alb_smi = "CC(C)(C)NC[C@H](O)c1ccc(O)c(CO)c1"
    s_alb_smi = "CC(C)(C)NC[C@@H](O)c1ccc(O)c(CO)c1"
    r_mol = Chem.MolFromSmiles(r_alb_smi)
    s_mol = Chem.MolFromSmiles(s_alb_smi)
    fp_r = AllChem.GetMorganFingerprintAsBitVect(r_mol, 2, nBits=2048, useChirality=True)
    fp_s = AllChem.GetMorganFingerprintAsBitVect(s_mol, 2, nBits=2048, useChirality=True)

    def _score_chiral_levalbuterol(mol: Chem.Mol) -> tuple[float, float, float]:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048, useChirality=True)
        sim_r = float(DataStructs.TanimotoSimilarity(fp, fp_r))
        sim_s = float(DataStructs.TanimotoSimilarity(fp, fp_s))
        qv = float(QED.qed(mol))
        sv = float(sascorer.calculateScore(mol))
        # Chiral MPO rewarding (R)-enantiomer match + drug-likeness + synthesizability while penalizing wrong (S)-enantiomer
        enantio_bonus = max(0.0, min(1.0, 0.5 + 2.5 * (sim_r - sim_s))) if sim_r != sim_s else 0.5
        sc = (sim_r * min(1.0, qv / 0.65) * min(1.0, max(0.0, (5.5 - sv) / 2.5)) * (0.7 + 0.3 * enantio_bonus)) ** 0.5
        return float(sc), sim_r, sim_s

    # Build deterministic 450-demo stratified pool from ChEMBL train (excluding exact Albuterol)
    alb_2d = Chem.MolToSmiles(r_mol, canonical=True, isomericSmiles=False)
    up_tr_by_cid = {r["cid"]: r for r in unported_train}
    rng_pool = np.random.default_rng(42)
    sub_idx = rng_pool.choice(len(ported_train), size=min(40000, len(ported_train)), replace=False)
    scored_tr = []
    for ii in sub_idx.tolist():
        pr = ported_train[ii]
        if pr["smiles_2d"] == alb_2d or pr["cid"] not in up_tr_by_cid:
            continue
        m = Chem.MolFromSmiles(pr["smiles_iso"])
        if m is None:
            continue
        sc, sr, ss = _score_chiral_levalbuterol(m)
        scored_tr.append((sc, sr - ss, pr, up_tr_by_cid[pr["cid"]]))
    scored_tr.sort(key=lambda x: x[0], reverse=True)
    pos_150 = scored_tr[:150]
    med_cands = [x for x in scored_tr[300:] if 0.28 <= x[0] < pos_150[-1][0]]
    neg_cands = [x for x in scored_tr if x[0] < 0.25]
    med_150 = [med_cands[i] for i in rng_pool.choice(len(med_cands), size=min(150, len(med_cands)), replace=False)]
    neg_150 = [neg_cands[i] for i in rng_pool.choice(len(neg_cands), size=min(150, len(neg_cands)), replace=False)]
    demo450_all = pos_150 + med_150 + neg_150
    demo450_siso = {x[2]["smiles_iso"] for x in demo450_all}
    demo450_siso.add(Chem.MolToSmiles(r_mol, canonical=True, isomericSmiles=True))

    # Mine Top-10 enriched motifs strictly from the 450 chiral demos for Ported (B1/B2) and Unported (A1/A2)
    def _mine_top_ids(pos_rows, all_rows, get_ids_fn, min_heavy_fn):
        p_df = Counter()
        a_df = Counter()
        for r in all_rows:
            for tid in set(get_ids_fn(r)):
                a_df[tid] += 1
        for r in pos_rows:
            for tid in set(get_ids_fn(r)):
                p_df[tid] += 1
        cands = []
        n_p, n_a = max(1, len(pos_rows)), max(1, len(all_rows))
        for tid, pc in p_df.items():
            if pc < 2 or not min_heavy_fn(tid):
                continue
            enr = ((pc + 0.5) / (n_p + 1.0)) / ((a_df[tid] + 1.0) / (n_a + 2.0))
            cands.append((enr * math.log1p(pc), enr, int(tid)))
        cands.sort(reverse=True)
        return [(tid, max(1.0, enr)) for _, enr, tid in cands[:12]]

    p_bank = _mine_top_ids(
        [x[2] for x in pos_150], [x[2] for x in demo450_all],
        lambda r: r["tids"], lambda t: 3 <= p_meta[t]["n_heavy"] <= 16 and 1 <= p_meta[t]["n_ports"] <= 3,
    )
    u_bank = _mine_top_ids(
        [x[3] for x in pos_150], [x[3] for x in demo450_all],
        lambda r: r["x"].tolist(), lambda t: 3 <= int(u_acnts[t]) <= 16,
    )

    res_4b = {}
    round_sz = 128
    n_rounds = max(1, chiral_mpo_budget // round_sz)
    for mk in ("A1", "A2", "B1", "B2"):
        is_u = mk in ("A1", "A2")
        bank = u_bank if is_u else p_bank
        b_ids = [x[0] for x in bank] or [0]
        b_ws = [x[1] for x in bank] or [1.0]
        seed_runs = []

        for sd in seeds:
            rng_s = random.Random(sd)
            seen: dict[str, tuple[float, float]] = {}  # siso -> (score, sim_r - sim_s)
            elites_bags: list[tuple[float, list[int]]] = [
                (x[0], (x[3]["x"].astype(np.int64).tolist() if is_u else list(x[2]["tids"])))
                for x in pos_150[:20]
            ]
            n_calls = 0
            n_strict = 0
            for r_i in range(n_rounds):
                cur_bs = min(round_sz, chiral_mpo_budget - n_calls)
                if cur_bs <= 0:
                    break
                ancs, lens = [], []
                for _ in range(cur_bs):
                    if r_i > 0 and elites_bags and mk in ("A2", "B2") and rng_s.random() < 0.70:
                        _, p_bag = rng_s.choice(elites_bags[:16])
                        k_keep = max(1, int(round(len(p_bag) * rng_s.uniform(0.4, 0.65))))
                        ancs.append(rng_s.sample(p_bag, min(len(p_bag), k_keep)))
                        lens.append(max(4, min(18, len(p_bag) + rng_s.choice([-1, 0, 1]))))
                    else:
                        ancs.append([int(rng_s.choices(b_ids, weights=b_ws, k=1)[0])])
                        lens.append(rng_s.randint(5, 13))

                dec = generate_batch_for_ablation_model(mk, cur_bs, rng_s, bundle, ancs, lens)
                for c_iso, _c2d, is_s in dec:
                    n_calls += 1
                    if c_iso and is_s and c_iso not in demo450_siso:
                        n_strict += 1
                        if c_iso not in seen:
                            m = Chem.MolFromSmiles(c_iso)
                            if m is not None:
                                sc, sr, ss = _score_chiral_levalbuterol(m)
                                seen[c_iso] = (sc, sr - ss)

            ranked = sorted(seen.items(), key=lambda kv: kv[1][0], reverse=True)
            top10 = ranked[:10]
            t10_mean = float(np.mean([x[1][0] for x in top10])) if top10 else 0.0
            t1 = float(top10[0][1][0]) if top10 else 0.0
            e_prefer = float(np.mean([1.0 if x[1][1] > 0 else (0.0 if x[1][1] < 0 else 0.5) for x in top10])) if top10 else 0.0
            seed_runs.append({
                "seed": sd,
                "top1": round(t1, 4),
                "top10_mean": round(t10_mean, 4),
                "r_over_s_enantiomer_preference_top10": round(e_prefer, 4),
                "strict_single_component_rate": round(n_strict / float(max(1, n_calls)), 4),
            })

        res_4b[mk] = {
            "top1_mean": round(float(np.mean([r["top1"] for r in seed_runs])), 4),
            "top10_mean": round(float(np.mean([r["top10_mean"] for r in seed_runs])), 4),
            "top10_std": round(float(np.std([r["top10_mean"] for r in seed_runs])), 4),
            "r_over_s_enantiomer_preference_mean": round(float(np.mean([r["r_over_s_enantiomer_preference_top10"] for r in seed_runs])), 4),
            "strict_single_component_rate_mean": round(float(np.mean([r["strict_single_component_rate"] for r in seed_runs])), 4),
            "per_seed": seed_runs,
        }
        print(
            f"[Eval 4B Chiral-(R)-Albuterol | {mk}] Top10={res_4b[mk]['top10_mean']:.4f}+/-{res_4b[mk]['top10_std']:.4f} "
            f"| R>S Pref={res_4b[mk]['r_over_s_enantiomer_preference_mean']*100:.1f}%",
            flush=True,
        )
    return {"eval_4a_chiral_motif_inpainting": res_4a, "eval_4b_chiral_levalbuterol_mpo": res_4b}


# ==============================================================================
# EVAL 5: Controlled 2x2 Downstream Optimization (Fixed Official Osimertinib + Dual-Kinase)
# ==============================================================================

def run_eval5_downstream_2x2(
    bundle: dict[str, Any],
    shared_pools: dict[str, dict[str, list[dict[str, Any]]]],
    dual_eval: DualKinaseEvaluator,
    token_prefix: str,
    safe_exp_dir: Path,
    vocab_json: list[dict[str, Any]],
    seeds: list[int],
    budget: int = 2560,
    oneshot_cands: int = 1000,
) -> dict[str, Any]:
    from run_fair_warmstart_benchmark import encode_450_pool_for_safe

    rings_set = set((safe_exp_dir / "config" / "trained-token.ring").read_text(encoding="utf-8").splitlines()[:300])
    raw_merges = [json.loads(ln) for ln in (safe_exp_dir / "config" / "merges.jsonl").read_text(encoding="utf-8").splitlines()]
    merge_freqs = {rule: int(freq) for _, rule, freq, _ in raw_merges[:2663]}

    p_meta = bundle["ported_meta"]
    u_acnts = bundle["unported_atom_counts"]

    # Re-score Osimertinib 450 pool with the FIXED official GuacaMol/TDC `(sigma_TPSA=10.0, sigma_LogP=1.0)` formula!
    for sk in ("pos", "med", "neg"):
        for r in shared_pools["osimertinib_mpo"][sk]:
            m = Chem.MolFromSmiles(r["smiles_iso"])
            if m is not None:
                _, _, _, _, _, osi_fixed = compute_raw_descriptors(m)
                r["score"] = round(float(osi_fixed), 6)

    out_eval5: dict[str, Any] = {"oneshot_100calls": {}, "closedloop_2560budget": {}}

    for task in ("osimertinib_mpo", "gsk3b_jnk3_mpo"):
        is_dual = (task == "gsk3b_jnk3_mpo")
        pd = shared_pools[task]
        demo_s2d = {r["smiles_2d"] for sk in ("pos", "med", "neg") for r in pd[sk]}

        # Encode the 450 demonstrations in BOTH Ported 3k NPE and Unported 3k NPE (zero 715k access!)
        p_enc450 = encode_450_pool_for_safe(pd, vocab_json, rings_set, merge_freqs)
        _init_unported_worker(token_prefix)
        u_enc450 = []
        for sk in ("pos", "med", "neg"):
            for r in pd[sk]:
                er = _encode_unported_one({"cid": "D", "smiles_iso": r["smiles_iso"], "smiles_2d": r["smiles_2d"]})
                if er is not None:
                    rc = dict(r)
                    rc["split"] = sk
                    rc["nids"] = er["x"].astype(np.int64).tolist()
                    u_enc450.append(rc)

        def _mine450(recs, id_key, filt_fn):
            p_recs = [r for r in recs if r["split"] == "pos"]
            n_p, n_a = max(1, len(p_recs)), max(1, len(recs))
            p_df, a_df = Counter(), Counter()
            for r in recs:
                for tid in set(r[id_key]): a_df[tid] += 1
            for r in p_recs:
                for tid in set(r[id_key]): p_df[tid] += 1
            cands = []
            for tid, pc in p_df.items():
                if pc < 2 or not filt_fn(tid): continue
                enr = ((pc + 0.5) / (n_p + 1.0)) / ((a_df[tid] + 1.0) / (n_a + 2.0))
                cands.append((enr * math.log1p(pc), max(1.0, enr), int(tid)))
            cands.sort(reverse=True)
            return [x[2] for x in cands[:14]], [x[1] for x in cands[:14]]

        p_ids, p_ws = _mine450(p_enc450, "tids", lambda t: 4 <= p_meta[t]["n_heavy"] <= 18 and 1 <= p_meta[t]["n_ports"] <= 4 and (not is_dual or p_meta[t]["n_rings"] >= 1))
        u_ids, u_ws = _mine450(u_enc450, "nids", lambda t: 4 <= int(u_acnts[t]) <= 18)

        # Fit 450-demo RF surrogate for One-Shot Setting II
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

        def _score_valid_mols(mols_list: list[Chem.Mol]) -> list[dict[str, Any]]:
            if not mols_list:
                return []
            if is_dual:
                return dual_eval.score_mols_batch(mols_list)
            out_s = []
            for m in mols_list:
                qv, _, sv, _, _, ov = compute_raw_descriptors(m)
                out_s.append({"osimertinib_mpo": ov, "qed": qv, "sa": sv})
            return out_s

        out_eval5["oneshot_100calls"][task] = {}
        out_eval5["closedloop_2560budget"][task] = {}

        for mk in ("A1", "A2", "B1", "B2"):
            is_u = mk in ("A1", "A2")
            b_ids = u_ids if is_u else p_ids
            b_ws = u_ws if is_u else p_ws

            # 1) Setting II: One-Shot (1,000 raw attempts -> RF-450 Top-100 -> 100 true oracle calls)
            os_runs = []
            for sd in seeds:
                rf = RandomForestRegressor(n_estimators=200, random_state=sd, n_jobs=16)
                rf.fit(X_rf_np, y_rf_np)
                rf.n_jobs = 1
                rng_s = random.Random(sd)
                ancs = [[int(rng_s.choices(b_ids, weights=b_ws, k=1)[0])] for _ in range(oneshot_cands)]
                lens = [rng_s.randint(5, 14) for _ in range(oneshot_cands)]
                dec = generate_batch_for_ablation_model(mk, oneshot_cands, rng_s, bundle, ancs, lens)

                uniq_cands = {}
                n_str = 0
                for c_iso, c_2d, is_s in dec:
                    if c_2d and is_s:
                        n_str += 1
                        if c_2d not in demo_s2d and c_2d not in uniq_cands:
                            m = Chem.MolFromSmiles(c_iso)
                            if m is not None:
                                bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
                                arr = np.zeros((2048,), dtype=np.uint8)
                                DataStructs.ConvertToNumpyArray(bv, arr)
                                uniq_cands[c_2d] = (m, c_iso, arr)

                cand_vals = list(uniq_cands.values())
                if cand_vals:
                    preds = rf.predict(np.stack([x[2] for x in cand_vals], axis=0))
                    order = np.argsort(-preds)[:100]
                    sel = [cand_vals[i] for i in order]
                    sc_dicts = _score_valid_mols([x[0] for x in sel])
                    scs = sorted([float(d[task]) for d in sc_dicts], reverse=True)
                    qh = sum(1 for d in sc_dicts if is_dual and d.get("is_quad_hit", 0.0) > 0.5)
                else:
                    scs = [0.0]
                    qh = 0
                os_runs.append({
                    "seed": sd,
                    "top1": round(float(scs[0]), 4),
                    "top10_mean": round(float(np.mean(scs[:10])), 4),
                    "strict_single_component_rate": round(n_str / float(oneshot_cands), 4),
                    "quad_hits_in_top100": qh,
                })
            out_eval5["oneshot_100calls"][task][mk] = {
                "top10_mean": round(float(np.mean([r["top10_mean"] for r in os_runs])), 4),
                "top10_std": round(float(np.std([r["top10_mean"] for r in os_runs])), 4),
                "top1_mean": round(float(np.mean([r["top1"] for r in os_runs])), 4),
                "strict_single_component_rate_mean": round(float(np.mean([r["strict_single_component_rate"] for r in os_runs])), 4),
                "quad_hits_in_top100_mean": round(float(np.mean([r["quad_hits_in_top100"] for r in os_runs])), 2),
                "per_seed": os_runs,
            }

            # 2) Setting III: Closed-Loop (`2,560` matched budget = 10 rounds x 256, identical 450 warm-start!)
            cl_runs = []
            r_sz = 256
            n_r = max(1, budget // r_sz)
            prior_bags = (
                [(float(r["score"]), list(r["nids"])) for r in sorted([x for x in u_enc450 if x["split"] == "pos"], key=lambda z: z["score"], reverse=True)[:24] if len(r["nids"]) >= 3]
                if is_u else
                [(float(r["score"]), list(r["tids"])) for r in sorted([x for x in p_enc450 if x["split"] == "pos"], key=lambda z: z["score"], reverse=True)[:24] if len(r["tids"]) >= 3]
            )

            for sd in seeds:
                rng_s = random.Random(sd)
                seen_mols: dict[str, dict[str, Any]] = {}
                quad_s2d: dict[str, Chem.Mol] = {}
                elites: list[tuple[float, list[int]]] = list(prior_bags)
                heap10: list[tuple[float, str]] = []
                auc_trace: list[float] = []
                n_att = 0
                n_str = 0
                t0_cl = time.time()

                for r_idx in range(n_r):
                    cur_n = min(r_sz, budget - n_att)
                    if cur_n <= 0:
                        break
                    ancs, lens = [], []
                    for _ in range(cur_n):
                        use_el = (len(elites) > 0) and ((r_idx == 0 and rng_s.random() < 0.45) or (r_idx > 0 and rng_s.random() < 0.80))
                        if use_el:
                            _, p_bg = rng_s.choice(elites[:24])
                            if mk == "B1":
                                # Single-stage prefix conditioning keeps 1..2 anchor motifs from elite parent
                                k_k = min(len(p_bg), rng_s.choice([1, 2]))
                            else:
                                k_k = max(1, int(round(len(p_bg) * rng_s.uniform(0.35, 0.65))))
                            kept = rng_s.sample(p_bg, min(len(p_bg), k_k))
                            L_n = min(16 if is_dual else 18, max(4, len(kept) + 2, len(p_bg) + rng_s.choice([-1, 0, 0, 1])))
                            ancs.append(kept)
                            lens.append(L_n)
                        else:
                            ancs.append([int(rng_s.choices(b_ids, weights=b_ws, k=1)[0])])
                            lens.append(rng_s.randint(5, 14))

                    # For two-stage models we also track the full generated bag so new elites can remask!
                    if mk == "B2":
                        specs = [(min(24, max(L, len(a) + 2)), list(a)) for L, a in zip(lens, ancs)]
                        bags = batched_sample_fragment_sets(
                            model1=bundle["B2_S1"], specs=specs, bk_counts=bundle["bk_counts"], tot_ports=bundle["tot_ports"],
                            rng=rng_s, device=bundle["device"], temperature=(0.85 if r_idx == 0 else 0.80),
                            amp_enabled=bundle["amp_enabled"], amp_dtype=bundle["amp_dtype"],
                        )
                        vi = [i for i, bg in enumerate(bags) if bg is not None]
                        sfs = batched_plusplus_decode(
                            model2=bundle["B2_S2"], bags=[bags[i] for i in vi], meta=p_meta,
                            rng=rng_s, device=bundle["device"], temperature=0.18,
                            amp_enabled=bundle["amp_enabled"], amp_dtype=bundle["amp_dtype"],
                        )
                        mp_sf = dict(zip(vi, sfs))
                        dec = []
                        gen_bags = []
                        for i in range(cur_n):
                            sf = mp_sf.get(i)
                            m = Chem.MolFromSmiles(sf) if sf else None
                            if m is not None:
                                siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                                s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                                dec.append((siso, s2d, "." not in siso))
                            else:
                                dec.append((None, None, False))
                            gen_bags.append(bags[i] or ancs[i])
                    elif mk == "A2":
                        x0_bags = sample_unported_set_stage1(
                            m_s1=bundle["A2_S1"], specs=list(zip(lens, ancs)), rng=rng_s, device=bundle["device"],
                            temperature=(0.85 if r_idx == 0 else 0.80),
                            amp_enabled=bundle["amp_enabled"], amp_dtype=bundle["amp_dtype"],
                        )
                        raw_g = sample_unported_graphdit_batch(
                            diff=bundle["diff"], lengths=[len(x) for x in x0_bags], node_atom_counts=u_acnts,
                            device=bundle["device"], sample_steps=bundle["sample_steps"],
                            amp_enabled=bundle["amp_enabled"], amp_dtype=bundle["amp_dtype"],
                            two_stage_x0_per_item=x0_bags, two_stage_edge_model=bundle["A2_S2"],
                        )
                        dec = bundle["dec_pool"].map(decode_unported_graph_worker, raw_g, chunksize=32)
                        gen_bags = x0_bags
                    else:
                        dec = generate_batch_for_ablation_model(mk, cur_n, rng_s, bundle, ancs, lens)
                        gen_bags = ancs

                    valid_slots = []
                    valid_mols = []
                    for i, (c_iso, c_2d, is_s) in enumerate(dec):
                        if c_2d and is_s:
                            m = Chem.MolFromSmiles(c_iso)
                            if m is not None:
                                valid_slots.append((i, m, c_iso, c_2d))
                                valid_mols.append(m)
                    sc_list = _score_valid_mols(valid_mols)
                    slot_to_sc = {valid_slots[k][0]: (valid_slots[k][1], valid_slots[k][2], valid_slots[k][3], sc_list[k]) for k in range(len(valid_slots))}

                    for i in range(cur_n):
                        n_att += 1
                        if i in slot_to_sc:
                            n_str += 1
                            m, c_iso, c_2d, sd_dict = slot_to_sc[i]
                            sc = float(sd_dict[task])
                            if c_2d not in demo_s2d and c_2d not in seen_mols:
                                seen_mols[c_2d] = {
                                    "score": sc,
                                    "sa": float(sd_dict["sa"]),
                                    "qed": float(sd_dict["qed"]),
                                    "bag": gen_bags[i],
                                }
                                if is_dual and sd_dict.get("is_quad_hit", 0.0) > 0.5:
                                    quad_s2d[c_2d] = m
                                if len(heap10) < 10:
                                    heapq.heappush(heap10, (sc, c_2d))
                                elif sc > heap10[0][0]:
                                    heapq.heapreplace(heap10, (sc, c_2d))
                        auc_trace.append(float(np.mean([x[0] for x in heap10])) if heap10 else 0.25)

                    # Update Top-32 elites
                    new_el = [(v["score"], v["bag"]) for v in seen_mols.values() if len(v["bag"]) >= 2]
                    elites = sorted(new_el + list(prior_bags), key=lambda x: x[0], reverse=True)[:32]

                ranked = sorted(seen_mols.values(), key=lambda x: x["score"], reverse=True)
                t1 = float(ranked[0]["score"]) if ranked else 0.0
                t10 = float(np.mean([x["score"] for x in ranked[:10]])) if ranked else 0.0
                sa10 = float(np.mean([x["sa"] for x in ranked[:10]])) if ranked else 10.0

                # De-duplicate QuadHits by Murcko scaffold AND check `ECFP6 < 0.4` novelty vs `dual_actives.txt`!
                murcko_set = set()
                nov_ref_cnt = 0
                nov_murcko_set = set()
                if is_dual:
                    for s2d_q, mq in quad_s2d.items():
                        try:
                            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mq)
                        except Exception:
                            scaf = s2d_q
                        murcko_set.add(scaf)
                        if dual_eval.is_novel_vs_dual_ref(mq):
                            nov_ref_cnt += 1
                            nov_murcko_set.add(scaf)

                cl_runs.append({
                    "seed": sd,
                    "top1": round(t1, 4),
                    "top10_mean": round(t10, 4),
                    "auc_top10": round(float(np.mean(auc_trace[:budget])), 4),
                    "mean_sa_top10": round(sa10, 3),
                    "strict_single_component_rate": round(n_str / float(max(1, n_att)), 4),
                    "quad_hit_total": len(quad_s2d),
                    "quad_hit_unique_murcko_scaffolds": len(murcko_set),
                    "novel_quad_hit_total_ecfp6_lt_04": nov_ref_cnt,
                    "novel_quad_hit_unique_murcko_scaffolds": len(nov_murcko_set),
                    "wall_seconds": round(time.time() - t0_cl, 2),
                })

            agg_cl = {}
            for k in cl_runs[0]:
                if k == "seed": continue
                vs = [float(r[k]) for r in cl_runs]
                agg_cl[f"{k}_mean"] = round(float(np.mean(vs)), 4)
                agg_cl[f"{k}_std"] = round(float(np.std(vs)), 4)
            agg_cl["per_seed"] = cl_runs
            out_eval5["closedloop_2560budget"][task][mk] = agg_cl
            print(
                f"[Eval 5 ClosedLoop | {task} | {mk}] Top10={agg_cl['top10_mean_mean']:.4f}+/-{agg_cl['top10_mean_std']:.4f} "
                f"| SA={agg_cl['mean_sa_top10_mean']:.2f} | Single={agg_cl['strict_single_component_rate_mean']*100:.1f}% "
                + (f"| QuadHits={agg_cl['quad_hit_total_mean']:.1f} (UniqueScaffolds={agg_cl['quad_hit_unique_murcko_scaffolds_mean']:.1f}, NovScaffolds={agg_cl['novel_quad_hit_unique_murcko_scaffolds_mean']:.1f})" if is_dual else ""),
                flush=True,
            )

    return out_eval5


# ==============================================================================
# Main Entrypoint
# ==============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("/root/rivermind-data/mol_warmstart"))
    ap.add_argument("--mode", choices=["smoke", "full"], default="full")
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--epochs-m1", type=int, default=25)
    ap.add_argument("--epochs-m2", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--sample-steps", type=int, default=50)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    root = args.root.resolve()
    ab_dir = root / ("ablation_2x2_smoke" if args.mode == "smoke" else "ablation_2x2")
    ab_dir.mkdir(parents=True, exist_ok=True)
    safe_data = root / "safe_data"
    safe_exp = root / "safe_exp"
    bio_dir = root / "bio_oracles"
    tok_prefix = str(root / "DemoDiff-main" / "data" / "tokenizer" / "vocab3000ring300" / "pretrain-token")

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype = get_amp_dtype(device, True)
    print(f"[2x2-Ablation] Mode={args.mode} | Device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}, AMP={amp_dtype})", flush=True)

    # 1. Load Vocabulary & Aligned ChEMBL-35 Ported Splits
    vocab_json = json.loads((safe_data / "vocab_3k.json").read_text(encoding="utf-8"))
    ported_meta = extract_template_port_metadata(vocab_json)
    ported_submols = [clean_template_submol(m["tsmi"]) for m in ported_meta]
    bk_counts, tot_ports, _, static_feats = precompute_vocab_port_vectors(ported_meta)
    n_ports_arr = np.asarray([m["n_ports"] for m in ported_meta], dtype=np.int32)

    t_l = time.time()
    ported_splits: dict[str, list[dict[str, Any]]] = {}
    for sp in ("valid", "test", "train"):
        with gzip.open(safe_data / f"aligned_{sp}.pkl.gz", "rb") as gz:
            full_sp = pickle.load(gz)
        if args.mode == "smoke":
            lim = 3000 if sp == "train" else 600
            ported_splits[sp] = full_sp[:lim]
        else:
            ported_splits[sp] = full_sp
    print(f"[2x2-Ablation] Loaded aligned splits ({len(ported_splits['train']):,} / {len(ported_splits['valid']):,} / {len(ported_splits['test']):,}) in {time.time()-t_l:.1f}s", flush=True)

    # 2. Prepare or Load Cached Unported 3k NPE (`vocab3000ring300`) Splits & Marginals
    unported_cache_path = ab_dir / "unported_npe_cache.pkl"
    up_cache = prepare_or_load_unported_cache(ported_splits, tok_prefix, unported_cache_path, workers=args.workers)
    unported_splits = up_cache["splits"]
    _, _, _, up_idx_to_smi, _, _, up_atom_counts = _load_unported_vocab_tables(tok_prefix)

    # Build sanitized substructure queries + 6D static node features for unported 3k motifs
    unported_submols: list[Chem.Mol | None] = []
    up_static = np.zeros((3001, 6), dtype=np.float32)
    for nid, smi in enumerate(up_idx_to_smi):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            try:
                m = Chem.MolFromSmiles(smi, sanitize=False)
                if m is not None: Chem.SanitizeMol(m)
            except Exception:
                m = None
        if m is not None:
            s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            unported_submols.append(Chem.MolFromSmiles(s2d))
            nr = m.GetRingInfo().NumRings()
        else:
            unported_submols.append(None)
            nr = 0
        nh = int(up_atom_counts[nid])
        up_static[nid] = np.array([nh / 16.0, nr / 4.0, float(nh == 1), 0.0, 0.0, 0.0], dtype=np.float32)

    # 3. Instantiate All 4 Matched ~15.4M Models (`A1`, `A2`, `B1`, `B2`)
    diff = FactorizedMarginalDiffusion(up_cache["x_marg"], up_cache["e_marg"], up_cache["pos_marg"], timesteps=500).to(device)
    m_a1 = UnportedGraphDiTSingleStage(max_n_nodes=32, hidden_size=320, depth=7, num_heads=8, X_dim=3000, E_dim=5, pos_dim=51).to(device)
    m_a2_s1 = MaskedSetDiffusion(3000, d_model=384, nhead=8, n_layers=6, static_frag_feats=up_static).to(device)
    m_a2_s2 = PermEquivariantEdgePosGraphDiT(3000, d_node=208, d_edge=64, n_layers=5, nhead=8, E_dim=5, pos_dim=51, static_node_feats=up_static[:3000]).to(device)
    m_b1 = SingleStagePortedSAFEGPT(vocab_size=SAFEGPT_VOCAB, max_seq_len=128, d_model=384, n_layers=8, nhead=8, ffn_dim=1344).to(device)

    ck_b2_1 = torch.load(safe_data / "model1_best.pt", map_location=device, weights_only=True)
    c1 = MODEL_PRESETS[ck_b2_1["preset"]]
    m_b2_s1 = MaskedSetDiffusion(len(vocab_json), c1["m1_d"], c1["m1_heads"], c1["m1_layers"], static_frag_feats=static_feats).to(device)
    m_b2_s1.load_state_dict(ck_b2_1["state_dict"])
    m_b2_s1.eval()

    ck_b2_2 = torch.load(safe_data / "model2_best.pt", map_location=device, weights_only=True)
    c2 = MODEL_PRESETS[ck_b2_2["preset"]]
    m_b2_s2 = PortPointerAssembler(len(vocab_json), c2["m2_d"], c2["m2_layers"], c2["m2_heads"]).to(device)
    m_b2_s2.load_state_dict(ck_b2_2["state_dict"])
    m_b2_s2.eval()

    p_cnt = lambda m: int(sum(p.numel() for p in m.parameters()))
    param_summary = {
        "A1_unported_single_stage_graphdit": p_cnt(m_a1),
        "A2_unported_two_stage_graphdit": {"total": p_cnt(m_a2_s1) + p_cnt(m_a2_s2), "stage1": p_cnt(m_a2_s1), "stage2": p_cnt(m_a2_s2)},
        "B1_ported_single_stage_safegpt": p_cnt(m_b1),
        "B2_ported_two_stage_safe_ours": {"total": p_cnt(m_b2_s1) + p_cnt(m_b2_s2), "stage1": p_cnt(m_b2_s1), "stage2": p_cnt(m_b2_s2)},
    }
    print(f"[2x2-Ablation] Parameter Counts: {json.dumps(param_summary)}", flush=True)

    if args.mode == "smoke":
        ep1, ep2 = 2, 2
        bs_train = 128
        s_steps = 20
        seeds_use = [101]
        n_e0, n_e1, n_e2, n_e3, n_e4, b_e4, b_e5, c_e5 = 200, 64, 64, 48, 48, 128, 128, 128
    else:
        ep1, ep2 = args.epochs_m1, args.epochs_m2
        bs_train = args.batch_size
        s_steps = args.sample_steps
        seeds_use = args.seeds
        n_e0, n_e1, n_e2, n_e3, n_e4, b_e4, b_e5, c_e5 = 5000, 1000, 1000, 400, 400, 1280, 2560, 1000

    report_path = ab_dir / "ablation_2x2_report.json"
    report: dict[str, Any] = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.is_file()
        else {"mode": args.mode, "parameters": param_summary, "training": {}}
    )
    report["parameters"] = param_summary

    def _save_report() -> None:
        tmp = report_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(report_path)

    # 4. Train A1, A2 (S1 + S2), and B1 on Identical ChEMBL-35 Training Split
    nw_dl = 4 if args.mode == "full" else 2
    report["training"]["A1"] = train_a1_single_stage_graphdit(
        m_a1, diff, unported_splits["train"], unported_splits["valid"],
        ab_dir / "a1_single_graphdit_best.pt", epochs=ep1, batch_size=bs_train, lr=6e-4,
        device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype, num_workers=nw_dl,
    )
    _save_report()

    report["training"]["A2"] = train_a2_two_stage_graphdit(
        m_a2_s1, m_a2_s2, diff, unported_splits["train"], unported_splits["valid"],
        ab_dir / "a2_stage1_setdiff_best.pt", ab_dir / "a2_stage2_edgepos_best.pt",
        epochs_s1=ep1, epochs_s2=ep2, batch_size=bs_train, lr_s1=6e-4, lr_s2=5e-4,
        device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype, num_workers=nw_dl,
    )
    _save_report()

    report["training"]["B1"] = train_b1_single_stage_safegpt(
        m_b1, ported_splits["train"], ported_splits["valid"], n_ports_arr,
        ab_dir / "b1_single_safegpt_best.pt", epochs=ep1, batch_size=bs_train, lr=6e-4,
        device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype, num_workers=nw_dl,
    )
    _save_report()

    # 5. Spawn Parallel Unported Graph Decode Pool & Run Evals 0..5
    dec_pool = mp.get_context("spawn").Pool(
        processes=min(16, max(2, args.workers // 2)),
        initializer=_init_unported_worker,
        initargs=(tok_prefix,),
    )
    try:
        bundle = {
            "device": device,
            "amp_enabled": amp_enabled,
            "amp_dtype": amp_dtype,
            "sample_steps": s_steps,
            "diff": diff,
            "A1": m_a1,
            "A2_S1": m_a2_s1,
            "A2_S2": m_a2_s2,
            "B1": m_b1,
            "B2_S1": m_b2_s1,
            "B2_S2": m_b2_s2,
            "ported_meta": ported_meta,
            "ported_submols": ported_submols,
            "bk_counts": bk_counts,
            "tot_ports": tot_ports,
            "unported_atom_counts": up_atom_counts,
            "unported_idx_to_smi": up_idx_to_smi,
            "unported_submols": unported_submols,
            "ported_emp_lengths": [len(r["tids"]) for r in ported_splits["train"][:50000] if 2 <= len(r["tids"]) <= 24],
            "unported_emp_lengths": [len(r["x"]) for r in unported_splits["train"][:50000] if 2 <= len(r["x"]) <= 24],
            "dec_pool": dec_pool,
        }

        if "eval0_tokenizer_audit" not in report:
            report["eval0_tokenizer_audit"] = run_eval0_tokenizer_audit(
                ported_splits["test"], unported_splits["test"], ported_meta, dec_pool, n_eval=n_e0,
            )
            _save_report()

        if "eval1_denovo_generation" not in report:
            rng_ref = random.Random(123)
            ref_sub = rng_ref.sample(ported_splits["test"], min(3000, len(ported_splits["test"])))
            ref_props: dict[str, list[float]] = {"qed": [], "sa": [], "mw": [], "logp": []}
            for r in ref_sub:
                m = Chem.MolFromSmiles(r["smiles_iso"])
                if m is not None:
                    ref_props["qed"].append(float(QED.qed(m)))
                    ref_props["sa"].append(float(sascorer.calculateScore(m)))
                    ref_props["mw"].append(float(Descriptors.MolWt(m)))
                    ref_props["logp"].append(float(Crippen.MolLogP(m)))
            train_s2d = {r["smiles_2d"] for r in ported_splits["train"]}
            report["eval1_denovo_generation"] = run_eval1_denovo(bundle, ref_props, train_s2d, n_gen=n_e1, seeds=seeds_use)
            _save_report()

        if "eval2_stage2_assembly" not in report:
            report["eval2_stage2_assembly"] = run_eval2_stage2_assembly(
                bundle, ported_splits["test"], unported_splits["test"], n_general=n_e2, n_chiral=n_e2,
            )
            _save_report()

        if "eval3_multimotif_inpainting_and_orderswap" not in report:
            report["eval3_multimotif_inpainting_and_orderswap"] = run_eval3_multimotif_and_orderswap(
                bundle, ported_splits["test"], unported_splits["test"], n_inpaint=n_e3, n_swap=min(300, n_e3),
            )
            _save_report()

        if "eval4_stereochemistry_inverse_design" not in report:
            report["eval4_stereochemistry_inverse_design"] = run_eval4_stereochemistry_tasks(
                bundle, ported_splits["train"], ported_splits["test"],
                unported_splits["train"], unported_splits["test"],
                seeds=seeds_use, n_inpaint_chiral=n_e4, chiral_mpo_budget=b_e4,
            )
            _save_report()

        if "eval5_downstream_2x2" not in report:
            pools_json = root / "results" / "shared_450_pools.json"
            shared_pools = json.loads(pools_json.read_text(encoding="utf-8"))
            dual_eval = DualKinaseEvaluator(bio_dir / "gsk3_rf.pkl", bio_dir / "jnk3_rf.pkl", bio_dir / "dual_actives.txt")
            report["eval5_downstream_2x2"] = run_eval5_downstream_2x2(
                bundle, shared_pools, dual_eval, tok_prefix, safe_exp, vocab_json,
                seeds=seeds_use, budget=b_e5, oneshot_cands=c_e5,
            )
            _save_report()
    finally:
        dec_pool.close()
        dec_pool.join()

    print(f"\n[2x2-Ablation] ALL COMPLETE! Report saved to {report_path}", flush=True)


if __name__ == "__main__":
    main()
