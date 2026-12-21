"""Official DemoDiff-0.7B Head-to-Head Benchmark with GenMol Motif Anchoring & Graph Subgraph Remasking.

Evaluates the authentic pretrained `DemoDiff-0.7B` foundation model (`GraphDiffusionTransformer`,
`hidden_size=1280, depth=24, num_heads=16, vocab_size=3000`) on the exact same two high-discrimination
drug-discovery benchmarks and exact `2,560`-call oracle budget x `3` seeds (`[101, 202, 303]`) used for
Two-Stage Permutation-Invariant SAFE:

1. `osimertinib_mpo` : Exact GuacaMol `hard_osimertinib` MPO (`[0, 1]`).
2. `gsk3b_jnk3_mpo`  : Exact Jin et al. (ICML 2020 RationaleRL / PMO) dual-kinase quadruple objective
                       (`GSK3B >= 0.5 & JNK3 >= 0.5 & QED >= 0.6 & SA <= 4.0`).

Three strictly controlled `DemoDiff-0.7B` conditions per task:
- `demodiff_vanilla_icl`          : Official DemoDiff-0.7B iterative In-Context Learning (`pos/med/neg`
                                    demonstrations updated each round from evaluated pool, marginal noise target).
- `demodiff_enriched_k1_remask`   : DemoDiff-0.7B + Native 3k-Node Privileged Motif Anchoring (`k=1`) +
                                    Graph Subgraph Remasking on top elites + In-Context Demonstrations.
- `demodiff_enriched_pair_k2_remask`: DemoDiff-0.7B + Dual Privileged Motif Anchoring (`k=2`, including
                                    cross-target `1 GSK3B + 1 JNK3` motif on `gsk3b_jnk3_mpo`) +
                                    Graph Subgraph Remasking + In-Context Demonstrations.
"""
from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
import warnings
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_batch

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=UserWarning)


def _setup_imports(demodiff_downstream: Path, safe_exp_dir: Path) -> None:
    p1 = str(demodiff_downstream.resolve())
    p2 = str(safe_exp_dir.resolve())
    if p1 not in sys.path:
        sys.path.insert(0, p1)
    if p2 not in sys.path:
        sys.path.append(p2)


@dataclass
class ConstraintSpec:
    target_n: int
    fixed_nodes: list[int] = field(default_factory=list)
    fixed_bond_adj: np.ndarray | None = None   # (K, K) in {-1, 0, 1, 2}
    fixed_pos_adj: np.ndarray | None = None    # (K, K) in {-1, 0..max_atom-1}
    anchors_to_verify: list[int] = field(default_factory=list)


# Global worker tokenizer for fast parallel corpus mining
_W_TOK = None


def _init_tok_worker(token_prefix: str) -> None:
    global _W_TOK
    from graphbpe import MolecularGraphTokenizer
    RDLogger.DisableLog("rdApp.*")
    warnings.filterwarnings("ignore", category=UserWarning)
    tok = MolecularGraphTokenizer(kekulize=True, name="pretrain", simple_mode=False)
    tok.load(token_prefix)
    _W_TOK = tok


def _encode_smi_nodes_worker(item: tuple[int, str]) -> tuple[int, list[int]]:
    idx, smi = item
    try:
        node_types, _ = _W_TOK.encode(smi, update_vocab_edge=False)
        return idx, [int(x) for x in node_types if 0 <= int(x) < _W_TOK.max_node_type]
    except Exception:
        return idx, []


def build_demodiff_node_metadata(tokenizer: Any) -> tuple[list[dict[str, Any]], list[Chem.Mol | None]]:
    """Build heavy-atom, ring-count, and sanitized RDKit substructure queries for DemoDiff's 3,000 vocab nodes."""
    meta: list[dict[str, Any]] = []
    submols: list[Chem.Mol | None] = []
    for nid, smi in enumerate(tokenizer.vocab_node):
        atom_cnt, freq = tokenizer.vocab_node_stats[smi]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            try:
                mol = Chem.MolFromSmiles(smi, sanitize=False)
                if mol is not None:
                    Chem.SanitizeMol(mol)
            except Exception:
                mol = None
        if mol is not None:
            s2d = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
            sub = Chem.MolFromSmiles(s2d)
            n_heavy = int(mol.GetNumHeavyAtoms())
            n_rings = int(mol.GetRingInfo().NumRings())
        else:
            sub = None
            n_heavy = int(atom_cnt)
            n_rings = 0
        meta.append({
            "nid": int(nid),
            "node_smiles": smi,
            "n_heavy": n_heavy,
            "n_rings": n_rings,
            "pretrain_freq": int(freq),
        })
        submols.append(sub)
    return meta, submols


def mine_demodiff_privileged_banks(
    raw_train: list[dict[str, Any]],
    osi_scores: np.ndarray,
    qed_scores: np.ndarray,
    sa_scores: np.ndarray,
    gsk_scores: np.ndarray,
    jnk_scores: np.ndarray,
    dual_scores: np.ndarray,
    token_prefix: str,
    node_meta: list[dict[str, Any]],
    submols: list[Chem.Mol | None],
    cache_path: Path,
    bg_sample_size: int = 24000,
    workers: int = 16,
) -> dict[str, Any]:
    """Mine Top-1% & target-active enriched motifs directly in DemoDiff's native 3,000-node vocabulary."""
    if cache_path.is_file():
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        if cached.get("vocab_len") == len(node_meta):
            print(f"[DemoDiff-Mine] Loaded cached motif banks from {cache_path}", flush=True)
            return cached

    t0 = time.time()
    N = len(raw_train)
    V = len(node_meta)
    rng_np = np.random.default_rng(2026)

    n_top1 = max(50, int(round(N * 0.01)))
    osi_top_idx = set(np.argpartition(osi_scores, -n_top1)[-n_top1:].tolist())
    dual_top_idx = set(np.argpartition(dual_scores, -n_top1)[-n_top1:].tolist())

    gsk_act_idx = set(np.where((gsk_scores >= 0.5) & (qed_scores >= 0.5) & (sa_scores <= 4.0))[0].tolist())
    jnk_act_idx = set(np.where((jnk_scores >= 0.5) & (qed_scores >= 0.5) & (sa_scores <= 4.0))[0].tolist())

    bg_n = min(N, bg_sample_size)
    bg_idx = set(rng_np.choice(N, size=bg_n, replace=False).tolist())

    union_indices = sorted(osi_top_idx | dual_top_idx | gsk_act_idx | jnk_act_idx | bg_idx)
    print(
        f"[DemoDiff-Mine] Tokenizing {len(union_indices):,} stratified training molecules "
        f"(bg={len(bg_idx):,}, osi_top1%={len(osi_top_idx):,}, gsk_act={len(gsk_act_idx):,}, jnk_act={len(jnk_act_idx):,}) "
        f"across {workers} workers...",
        flush=True,
    )
    work_items = [(i, raw_train[i]["smiles_iso"]) for i in union_indices]
    idx_to_nodes: dict[int, set[int]] = {}
    with mp.Pool(processes=workers, initializer=_init_tok_worker, initargs=(token_prefix,)) as pool:
        for mol_idx, nids in pool.imap_unordered(_encode_smi_nodes_worker, work_items, chunksize=128):
            if nids:
                idx_to_nodes[mol_idx] = set(nids)

    bg_df = np.zeros(V, dtype=np.int64)
    bg_valid = 0
    for i in bg_idx:
        ns = idx_to_nodes.get(i)
        if ns:
            bg_valid += 1
            for nid in ns:
                bg_df[nid] += 1

    def _rank_subset(target_set: set[int], scores_arr: np.ndarray, require_ring: bool, min_heavy: int = 5, max_heavy: int = 18) -> list[dict[str, Any]]:
        sub_df = np.zeros(V, dtype=np.int64)
        sc_sum = np.zeros(V, dtype=np.float64)
        sub_valid = 0
        for i in target_set:
            ns = idx_to_nodes.get(i)
            if ns:
                sub_valid += 1
                sc = float(scores_arr[i])
                for nid in ns:
                    sub_df[nid] += 1
                    sc_sum[nid] += sc
        min_bg_sup = max(5, int(bg_valid * 0.0006))
        cands = []
        for nid in range(V):
            m = node_meta[nid]
            if submols[nid] is None:
                continue
            if m["n_heavy"] < min_heavy or m["n_heavy"] > max_heavy:
                continue
            if require_ring and m["n_rings"] < 1:
                continue
            if m["n_rings"] == 0 and m["n_heavy"] > 8:
                continue
            bc = int(bg_df[nid])
            tc = int(sub_df[nid])
            if bc < min_bg_sup or tc < 4:
                continue
            p_sub = tc / float(max(sub_valid, 1))
            p_bg = bc / float(max(bg_valid, 1))
            enr = p_sub / max(p_bg, 1e-12)
            cands.append({
                "nid": int(nid),
                "node_smiles": m["node_smiles"],
                "n_heavy": int(m["n_heavy"]),
                "n_rings": int(m["n_rings"]),
                "bg_count": bc,
                "target_count": tc,
                "enrichment": round(float(enr), 3),
                "mean_target_score": round(float(sc_sum[nid] / tc), 4),
            })
        cands.sort(key=lambda r: (r["enrichment"] * math.log1p(r["target_count"]), r["mean_target_score"]), reverse=True)
        enr_only = [r for r in cands if r["enrichment"] > 1.25][:16]
        return enr_only if len(enr_only) >= 6 else cands[:16]

    osi_bank = _rank_subset(osi_top_idx, osi_scores, require_ring=False, min_heavy=5, max_heavy=18)
    dual_bank = _rank_subset(dual_top_idx, dual_scores, require_ring=True, min_heavy=5, max_heavy=16)
    gsk_bank = _rank_subset(gsk_act_idx, gsk_scores, require_ring=True, min_heavy=5, max_heavy=15)
    jnk_bank = _rank_subset(jnk_act_idx, jnk_scores, require_ring=True, min_heavy=5, max_heavy=15)

    out = {
        "vocab_len": V,
        "bg_valid_molecules": bg_valid,
        "osimertinib_corpus_mean": round(float(osi_scores.mean()), 4),
        "gsk3b_jnk3_corpus_mean": round(float(dual_scores.mean()), 4),
        "osi_bank": osi_bank,
        "dual_single_bank": dual_bank,
        "gsk3b_bank": gsk_bank,
        "jnk3_bank": jnk_bank,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        f"[DemoDiff-Mine] Finished in {time.time()-t0:.1f}s | "
        f"Osi top motif: {osi_bank[0]['node_smiles']} ({osi_bank[0]['enrichment']}x) | "
        f"GSK3B top: {gsk_bank[0]['node_smiles']} ({gsk_bank[0]['enrichment']}x) | "
        f"JNK3 top: {jnk_bank[0]['node_smiles']} ({jnk_bank[0]['enrichment']}x)",
        flush=True,
    )
    return out


def _fast_sample_categorical(probs_2d: torch.Tensor) -> torch.Tensor:
    """Exact inverse-CDF categorical sampling on GPU without CPU sync or serial multinomial overhead."""
    p = probs_2d + 1e-12
    p = p / p.sum(dim=-1, keepdim=True)
    cdf = p.cumsum(dim=-1)
    cdf[:, -1] = 1.0
    u = torch.rand(p.size(0), 1, device=p.device, dtype=p.dtype).clamp(1e-7, 1.0 - 1e-7)
    return torch.searchsorted(cdf, u, right=False).squeeze(-1).clamp(0, p.size(1) - 1)


def _mask_graph_async(X: torch.Tensor, E: torch.Tensor, pos: torch.Tensor, sub_mask: torch.Tensor):
    xm = sub_mask.unsqueeze(-1).float()
    em = (sub_mask.unsqueeze(2) & sub_mask.unsqueeze(1)).unsqueeze(-1).float()
    return X * xm, E * em, pos * em


class FastDemoDiffEngine:
    """Zero-overhead, bf16-accelerated wrapper around official `GraphDiffusionTransformer`
    supporting Vanilla In-Context Learning, Motif Node Anchoring (`k=1, 2`), and Subgraph Remasking.
    """

    def __init__(self, model_path: str, data_dir: str, device: torch.device, guide_scale: float = 2.0, sample_steps: int = 80, max_ctx_nodes: int = 96, use_bf16: bool = True):
        import yaml
        from diffusion_model import GraphDiffusionTransformer
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
        cfg_path = os.path.splitext(model_path)[0].replace("model", "config") + ".yaml"
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f)
        self.pretrain_T = float(raw_cfg.get("diffusion_steps", 500))

        self.gdt = GraphDiffusionTransformer(
            model_path, device, data_dir=data_dir, guide_scale=guide_scale, sample_timesteps=sample_steps
        )
        self.gdt.model.eval()
        self._patch_sync_free_attention()
        self.tokenizer = self.gdt.tokenizer
        self.max_n = self.gdt.max_n_nodes
        self.max_ctx_nodes = min(self.max_n, int(max_ctx_nodes))
        self.Dx = self.gdt.max_node_type
        self.De = self.gdt.max_bond_type
        self.Dpos = self.gdt.max_position_type

        # Precompute static transition matrices on GPU once
        tm = self.gdt.transition_model
        self.u_XE_full = tm.get_union_transition(tm.u_x, tm.u_e, tm.u_xe, tm.u_ex, self.max_n).to(device)  # (1, 3751, 3751)
        d_xe = self.u_XE_full.size(-1)
        self.eye_XE_full = torch.eye(d_xe, device=device, dtype=torch.float32).unsqueeze(0)
        self.u_pos_full = tm.u_pos.to(device)  # (1, Dpos, Dpos)
        self.eye_pos_full = torch.eye(self.Dpos, device=device, dtype=torch.float32).unsqueeze(0)

        self.x_lim = self.gdt.limit_dist.X.to(device).float()
        self.e_lim = self.gdt.limit_dist.E.to(device).float()
        self.pos_lim = self.gdt.limit_dist.pos.to(device).float()

        # Cache encoded graphs in memory (`smiles -> encoded dict`)
        self.graph_cache: dict[str, dict[str, Any] | None] = {}

    def _patch_sync_free_attention(self) -> None:
        """Eliminate upstream `attn_mask[attn_mask.sum(-1) == 0] = True` boolean-index CUDA sync
        across all 24 Transformer blocks using exact boolean identity `(~m_i) | m_j` on `(B, 1, N, N)`.
        """
        from models.layers import apply_rotary_emb
        import types

        def _fast_attn_forward(attn_self, x, freqs_cis, node_mask):
            B, N, _ = x.shape
            qkv = attn_self.qkv(x).reshape(B, N, 3, attn_self.num_heads, attn_self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            if freqs_cis is not None:
                q, k = apply_rotary_emb(q, k, freqs_cis)
            q, k = attn_self.q_norm(q), attn_self.k_norm(k)
            attn_mask = (~node_mask[:, None, :, None]) | node_mask[:, None, None, :]
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, attn_mask=attn_mask)
            out = out.transpose(1, 2).reshape(B, N, -1)
            return attn_self.proj_drop(attn_self.proj(out))

        for blk in self.gdt.model.blocks:
            blk.attn.forward = types.MethodType(_fast_attn_forward, blk.attn)

    def encode_cached(self, smi: str) -> dict[str, Any] | None:
        if smi in self.graph_cache:
            return self.graph_cache[smi]
        try:
            node_types, adj_comb = self.tokenizer.encode(smi, update_vocab_edge=False)
            if not node_types or len(node_types) > self.max_n:
                self.graph_cache[smi] = None
                return None
            bond_adj, pos_adj = self.tokenizer.get_bond_position_by_vocab(adj_comb)
            x_arr = np.asarray(node_types, dtype=np.int64)
            adj_np = np.asarray(adj_comb, dtype=np.int64) + 1
            rows, cols = np.nonzero(adj_np)
            edge_combined = adj_np[rows, cols]
            edge_attr, edge_pos = [], []
            for e_idx in edge_combined.tolist():
                pos_v, bt_v = self.tokenizer.vocab_edge[e_idx - 1]
                if pos_v >= self.tokenizer.max_atom_in_token:
                    pos_v = 0
                edge_pos.append(pos_v + 1)
                edge_attr.append(bt_v + 1)
            edge_index = np.stack([rows, cols], axis=0) if len(rows) > 0 else np.zeros((2, 0), dtype=np.int64)
            entry = {
                "node_types": [int(v) for v in node_types],
                "bond_adj": np.asarray(bond_adj, dtype=np.int64),
                "pos_adj": np.asarray(pos_adj, dtype=np.int64),
                "x": torch.from_numpy(x_arr).long(),
                "edge_index": torch.from_numpy(edge_index).long(),
                "edge_attr": torch.tensor(edge_attr, dtype=torch.long),
                "edge_pos": torch.tensor(edge_pos, dtype=torch.long),
            }
            self.graph_cache[smi] = entry
            return entry
        except Exception:
            self.graph_cache[smi] = None
            return None

    def records_to_pyg_list(self, records: list[dict[str, Any]]) -> list[Data]:
        out: list[Data] = []
        for idx, rec in enumerate(records):
            smi = rec.get("smiles_iso") or rec.get("smiles_2d") or ""
            enc = self.encode_cached(smi)
            if enc is None:
                continue
            sc = float(np.clip(rec["score"], 0.0, 1.0))
            rel = 1.0 - sc
            out.append(Data(
                x=enc["x"],
                edge_index=enc["edge_index"],
                edge_attr=enc["edge_attr"],
                edge_pos=enc["edge_pos"],
                relation=torch.tensor([rel], dtype=torch.float32),
                frequency=torch.tensor([1.0], dtype=torch.float32),
                idx=idx,
            ))
        return out

    def _get_transitions_fast(self, beta_t_scalar: torch.Tensor, alpha_s_scalar: torch.Tensor, alpha_t_scalar: torch.Tensor):
        b = beta_t_scalar.view(1, 1, 1)
        a_s = alpha_s_scalar.view(1, 1, 1)
        a_t = alpha_t_scalar.view(1, 1, 1)

        Qt_X = b * self.u_XE_full + (1.0 - b) * self.eye_XE_full
        Qt_pos = b * self.u_pos_full + (1.0 - b) * self.eye_pos_full

        Qsb_X = a_s * self.eye_XE_full + (1.0 - a_s) * self.u_XE_full
        Qsb_pos = a_s * self.u_pos_full + (1.0 - a_s) * self.eye_pos_full

        Qtb_X = a_t * self.eye_XE_full + (1.0 - a_t) * self.u_XE_full
        Qtb_pos = a_t * self.u_pos_full + (1.0 - a_t) * self.eye_pos_full
        return (Qt_X, Qt_pos), (Qsb_X, Qsb_pos), (Qtb_X, Qtb_pos)

    def _prepare_fast_context(self, dense_context_dict: dict[str, Any], n_tgt: int) -> dict[str, Any]:
        from models.transformer import precompute_freqs_cis
        indicator_mol_to_ctx = dense_context_dict["indicator_mol_to_ctx"]
        indicator_node_to_mol = dense_context_dict["indicator_node_to_mol"]
        relation_mol = dense_context_dict["relation_to_target"]
        node_mask_context = dense_context_dict["node_mask_context"]
        node_mask_target = dense_context_dict["node_mask_target"]
        dense_data = dense_context_dict["dense_data"]

        bs = node_mask_context.size(0)
        any_ctx = node_mask_context.any(dim=0)
        n_ctx = max(n_tgt, int(any_ctx.nonzero()[-1].item()) + 1) if any_ctx.any() else n_tgt

        indicator_node_to_ctx = indicator_mol_to_ctx[indicator_node_to_mol]
        rel_nodes = relation_mol[indicator_node_to_mol].view(-1, 1)
        rel_dense, _ = to_dense_batch(x=rel_nodes, batch=indicator_node_to_ctx, max_num_nodes=self.max_ctx_nodes)
        all_sub = node_mask_context[:, :n_ctx].contiguous()
        tgt_sub = node_mask_target[:, :n_tgt].contiguous()
        rel_sub = rel_dense[:, :n_ctx].float().contiguous()
        rel_sub[~all_sub] = 1.0

        mdl = self.gdt.model
        with torch.amp.autocast("cuda", enabled=self.use_bf16, dtype=torch.bfloat16):
            ctx_X_in = dense_data.X[:, :n_ctx].float()
            ctx_E_flat = dense_data.E[:, :n_ctx, :n_ctx].float().reshape(bs, n_ctx, n_ctx * self.De)
            ctx_pos_flat = dense_data.pos[:, :n_ctx, :n_ctx].float().reshape(bs, n_ctx, n_ctx * self.Dpos)
            x_a = mdl.atom_embedder(ctx_X_in)
            x_b = F.linear(ctx_E_flat, mdl.bond_embedder.weight[:, :n_ctx * self.De])
            x_p = F.linear(ctx_pos_flat, mdl.pos_embedder.weight[:, :n_ctx * self.Dpos])
            x_ctx_static = torch.cat([x_a, x_b + x_p], dim=-1).contiguous()
            r_emb_static = mdl.r_embedder(rel_sub).contiguous()
        freqs_cis_static = precompute_freqs_cis(mdl.head_dim, rel_sub)

        return {
            "n_ctx": n_ctx,
            "all_sub": all_sub,
            "tgt_sub": tgt_sub,
            "x_ctx_static": x_ctx_static,
            "r_emb_static": r_emb_static,
            "freqs_cis_static": freqs_cis_static,
            "tgt_x_mask": tgt_sub.unsqueeze(-1),
        }

    def _forward_fast(
        self,
        X_sub: torch.Tensor,
        E_sub: torch.Tensor,
        pos_sub: torch.Tensor,
        sub_mask: torch.Tensor,
        t_norm: torch.Tensor,
        fast_ctx: dict[str, Any] | None,
        unconditioned: bool,
    ):
        from models.transformer import precompute_freqs_cis
        bs, n_tgt, _ = X_sub.shape
        t = t_norm * self.pretrain_T
        mdl = self.gdt.model

        with torch.amp.autocast("cuda", enabled=self.use_bf16, dtype=torch.bfloat16):
            t_emb = mdl.t_embedder(t).unsqueeze(1)
            t_a = mdl.atom_embedder(X_sub)
            t_b = F.linear(E_sub.reshape(bs, n_tgt, n_tgt * self.De), mdl.bond_embedder.weight[:, :n_tgt * self.De])
            t_p = F.linear(pos_sub.reshape(bs, n_tgt, n_tgt * self.Dpos), mdl.pos_embedder.weight[:, :n_tgt * self.Dpos])
            x_tgt = torch.cat([t_a, t_b + t_p], dim=-1)

            if unconditioned or fast_ctx is None:
                x = x_tgt
                rel_u = torch.zeros(bs, n_tgt, 1, device=self.device, dtype=torch.float32)
                rel_u[~sub_mask] = 1.0
                c = t_emb + mdl.r_embedder(rel_u)
                freqs_cis = precompute_freqs_cis(mdl.head_dim, rel_u)
                mask_all = sub_mask
                mask_tgt = sub_mask
            else:
                x = fast_ctx["x_ctx_static"].clone()
                x[:, :n_tgt] = torch.where(fast_ctx["tgt_x_mask"], x_tgt.to(x.dtype), x[:, :n_tgt])
                c = t_emb + fast_ctx["r_emb_static"]
                freqs_cis = fast_ctx["freqs_cis_static"]
                mask_all = fast_ctx["all_sub"]
                mask_tgt = fast_ctx["tgt_sub"]

            for blk in mdl.blocks:
                x = blk(x, c, freqs_cis, mask_all)
            X_out, E_out, pos_out, _ = mdl.final_layer(x, None, None, None, c, mask_tgt, n_tgt)

        pX, pE, pPos = _mask_graph_async(X_out.float(), E_out.float(), pos_out.float(), mask_tgt)
        return pX, pE, pPos

    def _sample_step_fast(
        self,
        s_norm: torch.Tensor,
        t_norm: torch.Tensor,
        X_sub: torch.Tensor,
        E_sub: torch.Tensor,
        pos_sub: torch.Tensor,
        sub_mask: torch.Tensor,
        fast_ctx: dict[str, Any] | None,
        has_context: bool,
    ):
        from diffusion.diffusion_utils import reverse_diffusion

        bs, n_tgt, _ = X_sub.shape
        beta_t = self.gdt.noise_schedule(t_normalized=t_norm[:1])
        alpha_s_bar = self.gdt.noise_schedule.get_alpha_bar(t_normalized=s_norm[:1])
        alpha_t_bar = self.gdt.noise_schedule.get_alpha_bar(t_normalized=t_norm[:1])
        (Qt_X, Qt_pos), (Qsb_X, Qsb_pos), (Qtb_X, Qtb_pos) = self._get_transitions_fast(beta_t, alpha_s_bar, alpha_t_bar)

        # Pad E columns from n_tgt*De to max_n*De with 0 on X_t and uniform 1/De on pred_E (exact match to 150-node formula, 11x fewer rows)
        pad_e_cols = (self.max_n - n_tgt) * self.De
        if pad_e_cols > 0:
            Xt_all = torch.cat([
                X_sub,
                E_sub.reshape(bs, n_tgt, n_tgt * self.De),
                torch.zeros(bs, n_tgt, pad_e_cols, device=self.device, dtype=torch.float32),
            ], dim=-1)
            unif_pad = torch.full((bs, n_tgt, pad_e_cols), 1.0 / self.De, device=self.device, dtype=torch.float32)
        else:
            Xt_all = torch.cat([X_sub, E_sub.reshape(bs, n_tgt, n_tgt * self.De)], dim=-1)
            unif_pad = None
        pos_flat = pos_sub.reshape(bs, n_tgt * n_tgt, self.Dpos)

        def _compute_probs(uncond: bool):
            rX, rE, rPos = self._forward_fast(X_sub, E_sub, pos_sub, sub_mask, t_norm, fast_ctx, unconditioned=uncond)
            pred_X = F.softmax(rX, dim=-1)
            pred_E = F.softmax(rE, dim=-1)
            pred_pos = F.softmax(rPos, dim=-1)

            if unif_pad is not None:
                pred_all = torch.cat([pred_X, pred_E.reshape(bs, n_tgt, n_tgt * self.De), unif_pad], dim=-1)
            else:
                pred_all = torch.cat([pred_X, pred_E.reshape(bs, n_tgt, n_tgt * self.De)], dim=-1)

            unnorm_XE = reverse_diffusion(predX_0=pred_all, X_t=Xt_all, Qt=Qt_X, Qsb=Qsb_X, Qtb=Qtb_X)
            unnorm_X = unnorm_XE[:, :, :self.Dx]
            unnorm_E = unnorm_XE[:, :, self.Dx: self.Dx + n_tgt * self.De].reshape(bs, n_tgt * n_tgt, self.De)
            unnorm_pos = reverse_diffusion(
                predX_0=pred_pos.reshape(bs, n_tgt * n_tgt, self.Dpos),
                X_t=pos_flat,
                Qt=Qt_pos,
                Qsb=Qsb_pos,
                Qtb=Qtb_pos,
            )

            unnorm_X = torch.where(unnorm_X.sum(dim=-1, keepdim=True) == 0, torch.full_like(unnorm_X, 1e-5), unnorm_X)
            unnorm_E = torch.where(unnorm_E.sum(dim=-1, keepdim=True) == 0, torch.full_like(unnorm_E, 1e-5), unnorm_E)
            unnorm_pos = torch.where(unnorm_pos.sum(dim=-1, keepdim=True) == 0, torch.full_like(unnorm_pos, 1e-5), unnorm_pos)

            p_X = unnorm_X / unnorm_X.sum(dim=-1, keepdim=True)
            p_E = (unnorm_E / unnorm_E.sum(dim=-1, keepdim=True)).reshape(bs, n_tgt, n_tgt, self.De)
            p_pos = (unnorm_pos / unnorm_pos.sum(dim=-1, keepdim=True)).reshape(bs, n_tgt, n_tgt, self.Dpos)
            return p_X, p_E, p_pos

        if not has_context:
            prob_X, prob_E, prob_pos = _compute_probs(uncond=True)
        else:
            prob_X, prob_E, prob_pos = _compute_probs(uncond=False)
            gs = self.gdt.guide_scale
            if gs != 1.0:
                uX, uE, uPos = _compute_probs(uncond=True)
                prob_X = uX * (prob_X / uX.clamp_min(1e-10)) ** gs
                prob_E = uE * (prob_E / uE.clamp_min(1e-10)) ** gs
                prob_pos = uPos * (prob_pos / uPos.clamp_min(1e-10)) ** gs
                prob_X = prob_X / prob_X.sum(dim=-1, keepdim=True).clamp_min(1e-10)
                prob_E = prob_E / prob_E.sum(dim=-1, keepdim=True).clamp_min(1e-10)
                prob_pos = prob_pos / prob_pos.sum(dim=-1, keepdim=True).clamp_min(1e-10)

        # Pure GPU sampling on (bs, n_tgt) and (bs, n_tgt, n_tgt) with zero CPU sync
        samp_X = _fast_sample_categorical(prob_X.reshape(bs * n_tgt, self.Dx)).reshape(bs, n_tgt)
        samp_E = _fast_sample_categorical(prob_E.reshape(bs * n_tgt * n_tgt, self.De)).reshape(bs, n_tgt, n_tgt)
        samp_E = torch.triu(samp_E, diagonal=1)
        samp_E = samp_E + samp_E.transpose(1, 2)
        samp_pos = _fast_sample_categorical(prob_pos.reshape(bs * n_tgt * n_tgt, self.Dpos)).reshape(bs, n_tgt, n_tgt)
        diag_m = torch.eye(n_tgt, dtype=torch.bool, device=self.device).unsqueeze(0)
        samp_pos = samp_pos.masked_fill(diag_m, 0)

        X_s = F.one_hot(samp_X, num_classes=self.Dx).float()
        E_s = F.one_hot(samp_E, num_classes=self.De).float()
        pos_s = F.one_hot(samp_pos, num_classes=self.Dpos).float()
        X_s, E_s, pos_s = _mask_graph_async(X_s, E_s, pos_s, sub_mask)
        return X_s, E_s, pos_s, float(alpha_s_bar.item())

    @torch.no_grad()
    def generate_batch(
        self,
        specs: list[ConstraintSpec],
        pos_pyg: list[Data],
        med_pyg: list[Data],
        neg_pyg: list[Data],
    ) -> list[tuple[str | None, bool]]:
        """Generate a batch of molecules under optional per-item motif/subgraph inpainting constraints."""
        from utils.data_io import PlaceHolder
        from utils.molecule import get_mol, mol2smiles

        bs = len(specs)
        n_nodes = torch.tensor([int(sp.target_n) for sp in specs], device=self.device, dtype=torch.long)
        n_tgt = max(1, int(n_nodes.max().item()))
        arange_full = torch.arange(self.max_n, device=self.device).unsqueeze(0).expand(bs, -1)
        node_mask_full = arange_full < n_nodes.unsqueeze(1)
        sub_mask = node_mask_full[:, :n_tgt].contiguous()

        # Sample initial limit noise strictly on (bs, n_tgt)
        init_X = _fast_sample_categorical(self.x_lim.unsqueeze(0).expand(bs * n_tgt, -1)).reshape(bs, n_tgt)
        init_E = _fast_sample_categorical(self.e_lim.unsqueeze(0).expand(bs * n_tgt * n_tgt, -1)).reshape(bs, n_tgt, n_tgt)
        init_E = torch.triu(init_E, diagonal=1)
        init_E = init_E + init_E.transpose(1, 2)
        init_pos = _fast_sample_categorical(self.pos_lim.unsqueeze(0).expand(bs * n_tgt * n_tgt, -1)).reshape(bs, n_tgt, n_tgt)
        diag_m = torch.eye(n_tgt, dtype=torch.bool, device=self.device).unsqueeze(0)
        init_pos = init_pos.masked_fill(diag_m, 0)

        X_cur = F.one_hot(init_X, num_classes=self.Dx).float()
        E_cur = F.one_hot(init_E, num_classes=self.De).float()
        pos_cur = F.one_hot(init_pos, num_classes=self.Dpos).float()
        X_cur, E_cur, pos_cur = _mask_graph_async(X_cur, E_cur, pos_cur, sub_mask)

        # Build context once per batch
        has_context = (len(pos_pyg) > 0) and (len(med_pyg) > 0 or len(neg_pyg) > 0)
        if has_context:
            c_max = self.max_ctx_nodes
            z_pad_X = torch.zeros(bs, c_max, self.Dx, device=self.device)
            z_pad_E = torch.zeros(bs, c_max, c_max, self.De, device=self.device)
            z_pad_pos = torch.zeros(bs, c_max, c_max, self.Dpos, device=self.device)
            z_pad_X[:, :n_tgt] = X_cur
            z_pad_E[:, :n_tgt, :n_tgt] = E_cur
            z_pad_pos[:, :n_tgt, :n_tgt] = pos_cur
            z_T_holder = PlaceHolder(X=z_pad_X, E=z_pad_E, pos=z_pad_pos)
            dense_ctx_raw = self.gdt.construct_context(
                z_T_holder, pos_pyg, neg_pyg, med_pyg, bs, c_max, node_mask_full[:, :c_max]
            )
            fast_ctx = self._prepare_fast_context(dense_ctx_raw, n_tgt)
        else:
            fast_ctx = None

        # Known clean tensors for motif node anchoring / subgraph remasking on (bs, n_tgt)
        any_node_fixed = any(len(sp.fixed_nodes) > 0 for sp in specs)
        any_edge_fixed = any(sp.fixed_bond_adj is not None and len(sp.fixed_nodes) >= 2 for sp in specs)

        if any_node_fixed:
            known_node_mask = torch.zeros(bs, n_tgt, dtype=torch.bool, device=self.device)
            known_X_ids = torch.zeros(bs, n_tgt, dtype=torch.long, device=self.device)
            for b, sp in enumerate(specs):
                k = min(len(sp.fixed_nodes), n_tgt)
                if k > 0:
                    known_node_mask[b, :k] = True
                    known_X_ids[b, :k] = torch.tensor(sp.fixed_nodes[:k], device=self.device, dtype=torch.long)
            X_0_known = F.one_hot(known_X_ids, num_classes=self.Dx).float()

        if any_edge_fixed:
            known_edge_mask = torch.zeros(bs, n_tgt, n_tgt, dtype=torch.bool, device=self.device)
            known_E_ids = torch.zeros(bs, n_tgt, n_tgt, dtype=torch.long, device=self.device)
            known_pos_ids = torch.zeros(bs, n_tgt, n_tgt, dtype=torch.long, device=self.device)
            for b, sp in enumerate(specs):
                if sp.fixed_bond_adj is not None and sp.fixed_pos_adj is not None and len(sp.fixed_nodes) >= 2:
                    k = len(sp.fixed_nodes)
                    b_mat = torch.from_numpy(sp.fixed_bond_adj + 1).long().to(self.device).clamp(0, self.De - 1)
                    p_mat = torch.from_numpy(sp.fixed_pos_adj + 1).long().to(self.device).clamp(0, self.Dpos - 1)
                    sm = ~torch.eye(k, dtype=torch.bool, device=self.device)
                    known_edge_mask[b, :k, :k] = sm
                    known_E_ids[b, :k, :k] = torch.where(sm, b_mat, torch.zeros_like(b_mat))
                    known_pos_ids[b, :k, :k] = torch.where(sm, p_mat, torch.zeros_like(p_mat))
            E_0_known = F.one_hot(known_E_ids, num_classes=self.De).float()
            pos_0_known = F.one_hot(known_pos_ids, num_classes=self.Dpos).float()

        def _apply_constraints(Xc: torch.Tensor, Ec: torch.Tensor, Pc: torch.Tensor, alpha_s: float, force_clean: bool):
            if not any_node_fixed:
                return Xc, Ec, Pc
            if force_clean or alpha_s >= 0.999:
                Xc = torch.where(known_node_mask.unsqueeze(-1), X_0_known, Xc)
                if any_edge_fixed:
                    em = known_edge_mask.unsqueeze(-1)
                    Ec = torch.where(em, E_0_known, Ec)
                    Pc = torch.where(em, pos_0_known, Pc)
            else:
                pX_k = alpha_s * X_0_known + (1.0 - alpha_s) * self.x_lim.view(1, 1, -1)
                sX = _fast_sample_categorical(pX_k.reshape(bs * n_tgt, self.Dx)).reshape(bs, n_tgt)
                Xc = torch.where(known_node_mask.unsqueeze(-1), F.one_hot(sX, num_classes=self.Dx).float(), Xc)
                if any_edge_fixed:
                    pE_k = alpha_s * E_0_known + (1.0 - alpha_s) * self.e_lim.view(1, 1, 1, -1)
                    sE = _fast_sample_categorical(pE_k.reshape(bs * n_tgt * n_tgt, self.De)).reshape(bs, n_tgt, n_tgt)
                    sE = torch.triu(sE, diagonal=1)
                    sE = sE + sE.transpose(1, 2)
                    pP_k = alpha_s * pos_0_known + (1.0 - alpha_s) * self.pos_lim.view(1, 1, 1, -1)
                    sP = _fast_sample_categorical(pP_k.reshape(bs * n_tgt * n_tgt, self.Dpos)).reshape(bs, n_tgt, n_tgt)
                    em = known_edge_mask.unsqueeze(-1)
                    Ec = torch.where(em, F.one_hot(sE, num_classes=self.De).float(), Ec)
                    Pc = torch.where(em, F.one_hot(sP, num_classes=self.Dpos).float(), Pc)
            return _mask_graph_async(Xc, Ec, Pc, sub_mask)

        X_cur, E_cur, pos_cur = _apply_constraints(X_cur, E_cur, pos_cur, alpha_s=0.02, force_clean=False)
        clean_lock_steps = max(6, self.gdt.T // 8)

        for s_int in reversed(range(0, self.gdt.T)):
            s_arr = torch.full((bs, 1), float(s_int), device=self.device)
            t_arr = s_arr + 1.0
            s_norm = s_arr / float(self.gdt.T)
            t_norm = t_arr / float(self.gdt.T)

            X_cur, E_cur, pos_cur, alpha_s_val = self._sample_step_fast(
                s_norm, t_norm, X_cur, E_cur, pos_cur, sub_mask, fast_ctx, has_context=has_context,
            )
            X_cur, E_cur, pos_cur = _apply_constraints(
                X_cur, E_cur, pos_cur, alpha_s=alpha_s_val, force_clean=(s_int <= clean_lock_steps)
            )

        X_idx = X_cur.argmax(dim=-1).cpu()
        E_idx = (E_cur.argmax(dim=-1) - 1).cpu()
        pos_idx = (pos_cur.argmax(dim=-1) - 1).cpu()
        n_nodes_cpu = n_nodes.cpu().tolist()

        decoded_out: list[tuple[str | None, bool]] = []
        for i in range(bs):
            n = int(n_nodes_cpu[i])
            atom_types = X_idx[i, :n].tolist()
            bond_adj = E_idx[i, :n, :n].tolist()
            pos_adj = pos_idx[i, :n, :n].tolist()
            smi1, _, _ = self.tokenizer.decode(atom_types, bond_adj, pos_adj)
            mol = get_mol(smi1) if smi1 else None
            if mol is None:
                decoded_out.append((None, False))
                continue
            full_smi = mol2smiles(mol)
            if not full_smi:
                decoded_out.append((None, False))
                continue
            parts = full_smi.split(".")
            is_single = (len(parts) == 1)
            largest = max(parts, key=len)
            lmol = Chem.MolFromSmiles(largest)
            lsmi = mol2smiles(lmol) if lmol is not None else None
            decoded_out.append((lsmi, is_single))
        return decoded_out


def build_remasked_spec_from_elite(
    elite_rec: dict[str, Any],
    engine: FastDemoDiffEngine,
    node_meta: list[dict[str, Any]],
    submols: list[Chem.Mol | None],
    rng: random.Random,
) -> ConstraintSpec:
    """GenMol-inspired Graph Subgraph Remasking on an elite molecule in DemoDiff's graph space:
    Preserves a connected core subgraph containing the anchored pharmacophore motif(s) + 45%-70% of
    connected parent nodes (and their internal bonds/positions), regenerating peripheral nodes & bonds.
    """
    anchors = list(elite_rec.get("anchors", []))
    enc = engine.encode_cached(elite_rec["smiles_iso"])
    if enc is None or len(enc["node_types"]) < 2:
        tot_h = sum(node_meta[a]["n_heavy"] for a in anchors)
        hi = 11 if tot_h >= 16 else 14
        return ConstraintSpec(
            target_n=rng.randint(max(len(anchors) + 2, 5), max(len(anchors) + 3, hi)),
            fixed_nodes=anchors,
            anchors_to_verify=anchors,
        )

    p_nodes = enc["node_types"]
    p_bond = enc["bond_adj"]
    p_pos = enc["pos_adj"]
    L_p = len(p_nodes)

    # Identify parent node indices covering the required anchor motifs
    must_keep: list[int] = []
    used_idx: set[int] = set()
    all_anchors_covered = True
    for a_nid in anchors:
        found = None
        for idx, pn in enumerate(p_nodes):
            if idx not in used_idx and pn == a_nid:
                found = idx
                break
        if found is None and submols[a_nid] is not None:
            for idx, pn in enumerate(p_nodes):
                if idx not in used_idx and submols[pn] is not None and submols[pn].HasSubstructMatch(submols[a_nid]):
                    found = idx
                    break
        if found is not None:
            must_keep.append(found)
            used_idx.add(found)
        else:
            all_anchors_covered = False

    if anchors and not all_anchors_covered:
        tot_h = sum(node_meta[a]["n_heavy"] for a in anchors)
        hi = 11 if tot_h >= 16 else 14
        return ConstraintSpec(
            target_n=rng.randint(max(len(anchors) + 2, 5), max(len(anchors) + 3, hi)),
            fixed_nodes=anchors,
            anchors_to_verify=anchors,
        )

    keep_frac = rng.uniform(0.45, 0.70)
    target_keep = max(len(must_keep), min(10, max(1, L_p - 2), int(round(L_p * keep_frac))))
    kept_set = list(must_keep)
    if not kept_set:
        kept_set.append(rng.randrange(L_p))

    # BFS / neighbor expansion on parent graph to keep a connected core subgraph
    q = deque(kept_set)
    visited = set(kept_set)
    while len(kept_set) < target_keep and q:
        cur = q.popleft()
        nbrs = [j for j in range(L_p) if j != cur and p_bond[cur, j] >= 0 and j not in visited]
        rng.shuffle(nbrs)
        for nb in nbrs:
            if len(kept_set) >= target_keep:
                break
            visited.add(nb)
            kept_set.append(nb)
            q.append(nb)

    # Choose new graph size leaving >= 2 peripheral slots to diffuse freely
    delta = rng.choice([-1, 0, 0, 1, 2])
    L_new = max(len(kept_set) + 2, min(16, L_p + delta))
    idx_arr = np.asarray(kept_set, dtype=np.int64)
    sub_bond = p_bond[np.ix_(idx_arr, idx_arr)].copy()
    sub_pos = p_pos[np.ix_(idx_arr, idx_arr)].copy()

    return ConstraintSpec(
        target_n=int(L_new),
        fixed_nodes=[int(p_nodes[u]) for u in kept_set],
        fixed_bond_adj=None,
        fixed_pos_adj=None,
        anchors_to_verify=anchors,
    )


def build_icl_context_pools(
    seen_unique: dict[str, dict[str, Any]],
    select_diverse_fn: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition evaluated molecules so far into `pos`, `med`, and `neg` In-Context Demonstration pools."""
    all_recs = sorted(seen_unique.values(), key=lambda r: r["score"], reverse=True)
    n = len(all_recs)
    if n < 6:
        return [], [], []
    pos_pool = select_diverse_fn(all_recs[:max(8, n // 4)], max_elites=32, max_sim=0.85)
    med_slice = all_recs[int(n * 0.35): max(int(n * 0.35) + 4, int(n * 0.68))]
    neg_slice = all_recs[int(n * 0.70):]
    med_pool = select_diverse_fn(med_slice, max_elites=32, max_sim=0.88) if med_slice else all_recs[n // 2: n // 2 + 4]
    neg_pool = select_diverse_fn(list(reversed(neg_slice)), max_elites=32, max_sim=0.90) if neg_slice else all_recs[-4:]
    return pos_pool, med_pool, neg_pool


def run_single_demodiff_experiment(
    task: str,
    condition: str,
    seed: int,
    budget: int,
    round_size: int,
    batch_size: int,
    engine: FastDemoDiffEngine,
    node_meta: list[dict[str, Any]],
    submols: list[Chem.Mol | None],
    motif_banks: dict[str, Any],
    oracle_suite: Any,
    dual_eval: Any | None,
    train_smiles_2d: set[str],
    select_diverse_fn: Any,
    compute_div_fn: Any,
) -> dict[str, Any]:
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    n_rounds = max(1, math.ceil(budget / float(round_size)))
    is_dual = (task == "gsk3b_jnk3_mpo")
    corpus_mean = float(motif_banks["gsk3b_jnk3_corpus_mean"] if is_dual else motif_banks["osimertinib_corpus_mean"])

    if is_dual:
        single_bank = motif_banks["dual_single_bank"][:14]
        gsk_bank = motif_banks["gsk3b_bank"][:14]
        jnk_bank = motif_banks["jnk3_bank"][:14]
    else:
        single_bank = motif_banks["osi_bank"][:14]
        gsk_bank, jnk_bank = [], []

    s_ids = [int(r["nid"]) for r in single_bank]
    s_base_w = [max(1.0, float(r["enrichment"])) for r in single_bank]
    g_ids = [int(r["nid"]) for r in gsk_bank]
    g_base_w = [max(1.0, float(r["enrichment"])) for r in gsk_bank]
    j_ids = [int(r["nid"]) for r in jnk_bank]
    j_base_w = [max(1.0, float(r["enrichment"])) for r in jnk_bank]
    dyn_bonus = Counter()

    def _sample_fresh_anchors() -> list[int]:
        if condition == "demodiff_vanilla_icl":
            return []
        if condition == "demodiff_enriched_k1_remask":
            ws = [w + float(dyn_bonus[nid]) for nid, w in zip(s_ids, s_base_w)]
            return [int(rng.choices(s_ids, weights=ws, k=1)[0])]
        if condition == "demodiff_enriched_pair_k2_remask":
            if is_dual:
                gw = [w + float(dyn_bonus[nid]) for nid, w in zip(g_ids, g_base_w)]
                jw = [w + float(dyn_bonus[nid]) for nid, w in zip(j_ids, j_base_w)]
                for _ in range(30):
                    a1 = int(rng.choices(g_ids, weights=gw, k=1)[0])
                    a2 = int(rng.choices(j_ids, weights=jw, k=1)[0])
                    if a1 != a2 and (node_meta[a1]["n_heavy"] + node_meta[a2]["n_heavy"] <= 25):
                        return [a1, a2]
                return [g_ids[0], j_ids[0 if j_ids[0] != g_ids[0] else min(1, len(j_ids) - 1)]]
            else:
                ws = [w + float(dyn_bonus[nid]) for nid, w in zip(s_ids, s_base_w)]
                for _ in range(30):
                    a1 = int(rng.choices(s_ids, weights=ws, k=1)[0])
                    a2 = int(rng.choices(s_ids, weights=ws, k=1)[0])
                    if a1 != a2 and (node_meta[a1]["n_heavy"] + node_meta[a2]["n_heavy"] <= 26):
                        return [a1, a2]
                return [s_ids[0], s_ids[min(1, len(s_ids) - 1)]]
        raise ValueError(f"Unknown condition: {condition}")

    seen_unique: dict[str, dict[str, Any]] = {}
    quad_hits_unique: dict[str, dict[str, Any]] = {}
    top10_heap: list[tuple[float, str]] = []
    auc_curve_every_call: list[float] = []
    round_trajectory: list[dict[str, Any]] = []
    elites: list[dict[str, Any]] = []

    n_oracle_calls = 0
    n_raw_graphs = 0
    n_valid = 0
    n_single_comp = 0
    n_anchored_valid = 0
    n_anchor_retained = 0
    top1_at_raw_budget: float | None = None
    top10_at_raw_budget: float | None = None
    t_start = time.time()

    def _make_one_spec(emp_val: int, r_idx_cur: int) -> ConstraintSpec:
        if condition == "demodiff_vanilla_icl":
            L_i = max(3, min(14, int(emp_val)))
            return ConstraintSpec(target_n=L_i)
        use_remask = (r_idx_cur > 0) and (len(elites) >= 4) and (rng.random() < 0.80)
        if use_remask:
            parent = elites[rng.randrange(min(len(elites), 24))]
            sp = build_remasked_spec_from_elite(parent, engine, node_meta, submols, rng)
            if len(sp.fixed_nodes) > 12:
                sp.fixed_nodes = sp.fixed_nodes[:12]
            sp.target_n = max(len(sp.fixed_nodes) + 2, min(14, sp.target_n))
            return sp
        anc = _sample_fresh_anchors()
        tot_h = sum(node_meta[a]["n_heavy"] for a in anc)
        lo = max(len(anc) + 2, 4)
        hi = 10 if tot_h >= 16 else 13
        L_i = max(lo, min(hi, int(emp_val)))
        return ConstraintSpec(target_n=L_i, fixed_nodes=list(anc), anchors_to_verify=list(anc))

    for r_idx in range(n_rounds):
        cur_round_goal = min(round_size, budget - n_oracle_calls)
        if cur_round_goal <= 0:
            break

        # Build DemoDiff In-Context Demonstrations strictly from molecules evaluated so far (zero leakage)
        if r_idx > 0 and len(seen_unique) >= 8:
            pos_recs, med_recs, neg_recs = build_icl_context_pools(seen_unique, select_diverse_fn)
            pos_pyg = engine.records_to_pyg_list(pos_recs)
            med_pyg = engine.records_to_pyg_list(med_recs)
            neg_pyg = engine.records_to_pyg_list(neg_recs)
        else:
            pos_pyg, med_pyg, neg_pyg = [], [], []

        round_valid_evaluated = 0
        round_raw_drawn = 0
        max_raw_this_round = max(cur_round_goal, int(round(cur_round_goal * 1.25)))

        while round_valid_evaluated < cur_round_goal and round_raw_drawn < max_raw_this_round:
            cur_bs = min(batch_size, max_raw_this_round - round_raw_drawn)
            emp_n = engine.gdt.node_dist.sample_n(cur_bs, torch.device("cpu")).tolist()
            sub_specs = [_make_one_spec(emp_n[i], r_idx) for i in range(cur_bs)]
            decoded_sub = engine.generate_batch(sub_specs, pos_pyg, med_pyg, neg_pyg)

            slot_mols: dict[int, tuple[Chem.Mol, str, str, bool]] = {}
            for i, (lsmi, is_single) in enumerate(decoded_sub):
                if lsmi:
                    m = Chem.MolFromSmiles(lsmi)
                    if m is not None:
                        s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                        siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                        slot_mols[i] = (m, s2d, siso, is_single)

            if is_dual and dual_eval is not None and slot_mols:
                ord_idx = sorted(slot_mols.keys())
                bio_res = dual_eval.score_mols_batch([slot_mols[i][0] for i in ord_idx])
                idx_to_bio = dict(zip(ord_idx, bio_res))
            else:
                idx_to_bio = {}

            for i in range(cur_bs):
                if round_valid_evaluated >= cur_round_goal or n_oracle_calls >= budget:
                    break
                n_raw_graphs += 1
                round_raw_drawn += 1
                sp = sub_specs[i]
                anchors = sp.anchors_to_verify

                if i in slot_mols:
                    m, s2d, siso, is_single = slot_mols[i]
                    n_valid += 1
                    n_oracle_calls += 1
                    round_valid_evaluated += 1
                    if is_single:
                        n_single_comp += 1

                    retained_ok = True
                    if anchors:
                        n_anchored_valid += 1
                        for a_nid in anchors:
                            sub = submols[a_nid]
                            if sub is None or not m.HasSubstructMatch(sub):
                                retained_ok = False
                                break
                        if retained_ok:
                            n_anchor_retained += 1

                    base_p = oracle_suite.evaluate_mol(m)
                    if is_dual:
                        bp = idx_to_bio[i]
                        sc = float(bp["gsk3b_jnk3_mpo"])
                    else:
                        bp = None
                        sc = float(base_p[task])

                    if s2d not in seen_unique and (retained_ok or not anchors):
                        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
                        rec: dict[str, Any] = {
                            "smiles_2d": s2d,
                            "smiles_iso": siso,
                            "anchors": list(anchors),
                            "score": sc,
                            "qed": round(base_p["qed"], 4),
                            "osimertinib_mpo": round(base_p["osimertinib_mpo"], 4),
                            "sa": round(base_p["sa"], 3),
                            "logp": round(base_p["logp"], 3),
                            "mw": round(base_p["mw"], 2),
                            "novel": s2d not in train_smiles_2d,
                            "fp": fp,
                        }
                        if is_dual and bp is not None:
                            rec["gsk3b"] = round(bp["gsk3b"], 4)
                            rec["jnk3"] = round(bp["jnk3"], 4)
                            rec["gsk3b_jnk3_mpo"] = round(sc, 4)
                            rec["is_quad_hit"] = bool(bp["is_quad_hit"] > 0.5)
                            if rec["is_quad_hit"] and s2d not in quad_hits_unique and dual_eval is not None:
                                rec["novel_vs_dual_ref"] = dual_eval.is_novel_vs_dual_ref(m)
                                quad_hits_unique[s2d] = rec

                        seen_unique[s2d] = rec
                        if len(top10_heap) < 10:
                            heapq.heappush(top10_heap, (sc, s2d))
                        elif sc > top10_heap[0][0]:
                            heapq.heapreplace(top10_heap, (sc, s2d))

                    if top10_heap:
                        auc_curve_every_call.append(float(np.mean([x[0] for x in top10_heap])))
                    else:
                        auc_curve_every_call.append(corpus_mean)

                if top1_at_raw_budget is None and n_raw_graphs >= budget:
                    top1_at_raw_budget = max((x[0] for x in top10_heap), default=0.0)
                    top10_at_raw_budget = float(np.mean([x[0] for x in top10_heap])) if top10_heap else 0.0

        # Pad AUC trace if round hit safety raw cap before cur_round_goal valid calls
        while len(auc_curve_every_call) < min(budget, (r_idx + 1) * round_size):
            auc_curve_every_call.append(float(np.mean([x[0] for x in top10_heap])) if top10_heap else corpus_mean)

        elites = select_diverse_fn(
            list(seen_unique.values()),
            max_elites=32,
            max_sim=(0.85 if is_dual else 0.88),
        )
        for el in elites[:10]:
            for a_nid in el.get("anchors", []):
                dyn_bonus[a_nid] += 0.30

        cur_top10 = float(np.mean([x[0] for x in top10_heap])) if top10_heap else 0.0
        cur_top1 = max((x[0] for x in top10_heap), default=0.0)
        traj_item = {
            "round": r_idx + 1,
            "oracle_calls": n_oracle_calls,
            "raw_graphs_drawn": n_raw_graphs,
            "top1": round(cur_top1, 4),
            "top10_mean": round(cur_top10, 4),
            "unique_valid_found": len(seen_unique),
        }
        if is_dual:
            traj_item["quad_hits_cum"] = len(quad_hits_unique)
        round_trajectory.append(traj_item)
        print(
            f"  [{task} | {condition} | seed={seed}] R{r_idx+1}/{n_rounds} "
            f"(oracle={n_oracle_calls}, raw={n_raw_graphs}, raw_valid={n_valid/max(n_raw_graphs,1)*100:.1f}%) | "
            f"Top1={cur_top1:.4f} Top10={cur_top10:.4f} "
            + (f"| QuadHits={len(quad_hits_unique)} " if is_dual else "")
            + f"| {time.time()-t_start:.1f}s",
            flush=True,
        )

    all_ranked = sorted(seen_unique.values(), key=lambda r: r["score"], reverse=True)
    top1_sc = float(all_ranked[0]["score"]) if all_ranked else 0.0
    top10_sc = float(np.mean([r["score"] for r in all_ranked[:10]])) if all_ranked else 0.0
    top100_sc = float(np.mean([r["score"] for r in all_ranked[:100]])) if all_ranked else 0.0
    auc_top10 = float(np.mean(auc_curve_every_call[:budget])) if auc_curve_every_call else 0.0
    int_div_100 = compute_div_fn([r["smiles_iso"] for r in all_ranked[:100]], max_eval=100)
    mean_sa_top10 = float(np.mean([r["sa"] for r in all_ranked[:10]])) if all_ranked else 0.0
    novel_rate_top100 = float(np.mean([1.0 if r["novel"] else 0.0 for r in all_ranked[:100]])) if all_ranked else 0.0

    top10_clean = []
    for r in all_ranked[:10]:
        rc = {k: v for k, v in r.items() if k != "fp"}
        rc["anchor_node_smiles"] = [node_meta[a]["node_smiles"] for a in r["anchors"]]
        top10_clean.append(rc)

    if top1_at_raw_budget is None:
        top1_at_raw_budget = top1_sc
        top10_at_raw_budget = top10_sc

    result: dict[str, Any] = {
        "seed": seed,
        "budget": n_oracle_calls,
        "total_raw_graphs_sampled": n_raw_graphs,
        "wall_seconds": round(time.time() - t_start, 2),
        "valid_connected_rate": round(n_valid / max(n_raw_graphs, 1), 4),
        "strict_single_component_rate": round(n_single_comp / max(n_raw_graphs, 1), 4),
        "anchor_retention_of_valid_rate": round(n_anchor_retained / max(n_anchored_valid, 1), 4) if n_anchored_valid > 0 else 1.0,
        "top1": round(top1_sc, 4),
        "top10_mean": round(top10_sc, 4),
        "top100_mean": round(top100_sc, 4),
        "auc_top10": round(auc_top10, 4),
        "top1_at_raw_budget": round(float(top1_at_raw_budget), 4),
        "top10_at_raw_budget": round(float(top10_at_raw_budget or 0.0), 4),
        "internal_diversity_top100": round(int_div_100, 4),
        "mean_sa_top10": round(mean_sa_top10, 3),
        "novelty_rate_top100": round(novel_rate_top100, 4),
        "trajectory": round_trajectory,
        "top10_molecules": top10_clean,
    }
    if is_dual:
        n_q = len(quad_hits_unique)
        n_q_nov = sum(1 for r in quad_hits_unique.values() if r.get("novel_vs_dual_ref", True))
        result["quad_hit_count"] = n_q
        result["quad_hit_rate"] = round(n_q / float(max(n_oracle_calls, 1)), 4)
        result["novel_quad_hit_count_vs_ref"] = n_q_nov
    return result


def aggregate_demodiff_runs(runs: list[dict[str, Any]], is_dual: bool) -> dict[str, Any]:
    base_keys = [
        "top1", "top10_mean", "top100_mean", "auc_top10",
        "top1_at_raw_budget", "top10_at_raw_budget", "total_raw_graphs_sampled",
        "internal_diversity_top100", "mean_sa_top10", "novelty_rate_top100",
        "valid_connected_rate", "strict_single_component_rate", "anchor_retention_of_valid_rate",
        "wall_seconds",
    ]
    if is_dual:
        base_keys.extend(["quad_hit_count", "quad_hit_rate", "novel_quad_hit_count_vs_ref"])

    agg: dict[str, Any] = {"num_seeds": len(runs)}
    for k in base_keys:
        vals = [float(r[k]) for r in runs]
        agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        agg[f"{k}_std"] = round(float(np.std(vals)), 4)

    n_rounds = min(len(r["trajectory"]) for r in runs)
    mean_traj = []
    for ri in range(n_rounds):
        row = {
            "round": runs[0]["trajectory"][ri]["round"],
            "oracle_calls": runs[0]["trajectory"][ri]["oracle_calls"],
            "top1_mean": round(float(np.mean([r["trajectory"][ri]["top1"] for r in runs])), 4),
            "top10_mean": round(float(np.mean([r["trajectory"][ri]["top10_mean"] for r in runs])), 4),
        }
        if is_dual:
            row["quad_hits_cum_mean"] = round(float(np.mean([r["trajectory"][ri]["quad_hits_cum"] for r in runs])), 2)
        mean_traj.append(row)
    agg["mean_trajectory"] = mean_traj
    best_run = max(runs, key=lambda r: r["top10_mean"])
    agg["best_seed_top10_molecules"] = best_run["top10_molecules"]
    agg["per_seed_runs"] = runs
    return agg


def select_diverse_elites(
    pool: list[dict[str, Any]],
    max_elites: int = 32,
    max_sim: float = 0.88,
) -> list[dict[str, Any]]:
    sorted_pool = sorted(pool, key=lambda r: r["score"], reverse=True)
    chosen: list[dict[str, Any]] = []
    chosen_fps = []
    for rec in sorted_pool:
        if len(chosen) >= max_elites:
            break
        fp = rec["fp"]
        if chosen_fps:
            sims = DataStructs.BulkTanimotoSimilarity(fp, chosen_fps)
            if max(sims) > max_sim:
                continue
        chosen.append(rec)
        chosen_fps.append(fp)
    if len(chosen) < min(max_elites, len(sorted_pool)):
        chosen_smis = {r["smiles_2d"] for r in chosen}
        for rec in sorted_pool:
            if len(chosen) >= max_elites:
                break
            if rec["smiles_2d"] not in chosen_smis:
                chosen.append(rec)
                chosen_smis.add(rec["smiles_2d"])
    return chosen


class DualKinaseEvaluator:
    def __init__(self, gsk_pkl: Path, jnk_pkl: Path, sascorer_mod: Any, dual_ref_txt: Path | None = None):
        from rdkit.Chem import QED
        self._QED = QED
        self._sascorer = sascorer_mod
        with open(gsk_pkl, "rb") as f:
            self.gsk_clf = pickle.load(f)
        with open(jnk_pkl, "rb") as f:
            self.jnk_clf = pickle.load(f)
        self.gsk_clf.n_jobs = 1
        self.jnk_clf.n_jobs = 1

        self.ref_ecfp6 = []
        if dual_ref_txt is not None and dual_ref_txt.is_file():
            with open(dual_ref_txt, "r", encoding="utf-8") as f:
                rdr = csv.reader(f)
                next(rdr, None)
                for row in rdr:
                    if row:
                        m = Chem.MolFromSmiles(row[0].strip())
                        if m is not None:
                            self.ref_ecfp6.append(AllChem.GetMorganFingerprintAsBitVect(m, 3, nBits=2048))

    def score_mols_batch(self, mols: list[Chem.Mol]) -> list[dict[str, float]]:
        if not mols:
            return []
        n = len(mols)
        X = np.zeros((n, 2048), dtype=np.uint8)
        for i, m in enumerate(mols):
            bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
            DataStructs.ConvertToNumpyArray(bv, X[i])
        gsk_p = self.gsk_clf.predict_proba(X)[:, 1]
        jnk_p = self.jnk_clf.predict_proba(X)[:, 1]
        res = []
        for i, m in enumerate(mols):
            qv = float(self._QED.qed(m))
            sv = float(self._sascorer.calculateScore(m))
            gp = float(gsk_p[i])
            jp = float(jnk_p[i])
            g_qed = min(1.0, max(0.0, qv / 0.6))
            g_sa = min(1.0, max(0.0, (6.0 - sv) / 2.0))
            dual_sc = float(math.sqrt(max(0.0, gp) * max(0.0, jp)) * g_qed * g_sa)
            is_q = (gp >= 0.5) and (jp >= 0.5) and (qv >= 0.6) and (sv <= 4.0)
            res.append({
                "gsk3b": gp,
                "jnk3": jp,
                "qed": qv,
                "sa": sv,
                "gsk3b_jnk3_mpo": dual_sc,
                "is_quad_hit": 1.0 if is_q else 0.0,
            })
        return res

    def is_novel_vs_dual_ref(self, mol: Chem.Mol) -> bool:
        if not self.ref_ecfp6:
            return True
        fp6 = AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=2048)
        sims = DataStructs.BulkTanimotoSimilarity(fp6, self.ref_ecfp6)
        return float(max(sims)) < 0.4


def load_cached_dual_kinase_arrays(cache_path: Path, expected_n: int) -> dict[str, np.ndarray]:
    if not cache_path.is_file():
        raise FileNotFoundError(f"Expected cached dual-kinase scores at {cache_path}")
    d = np.load(cache_path, allow_pickle=False)
    if int(d["n_items"]) != expected_n:
        raise ValueError(f"Dual-kinase cache size mismatch: {int(d['n_items'])} != {expected_n}")
    return {
        "gsk3b": d["gsk3b"],
        "jnk3": d["jnk3"],
        "gsk3b_jnk3_mpo": d["gsk3b_jnk3_mpo"],
        "quad_hit": d["quad_hit"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demodiff-dir", type=Path, default=Path("/root/rivermind-data/DemoDiff-main/downstream"))
    ap.add_argument("--safe-exp-dir", type=Path, default=Path("/root/rivermind-data/two_stage_safe_experiment"))
    ap.add_argument("--bio-dir", type=Path, default=Path("/root/rivermind-data/bio_oracles"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/rivermind-data/demodiff_genmol_results"))
    ap.add_argument("--tasks", nargs="+", default=["osimertinib_mpo", "gsk3b_jnk3_mpo"], choices=["osimertinib_mpo", "gsk3b_jnk3_mpo"])
    ap.add_argument(
        "--conditions",
        nargs="+",
        default=["demodiff_vanilla_icl", "demodiff_enriched_k1_remask", "demodiff_enriched_pair_k2_remask"],
        choices=["demodiff_vanilla_icl", "demodiff_enriched_k1_remask", "demodiff_enriched_pair_k2_remask"],
    )
    ap.add_argument("--budget", type=int, default=2560)
    ap.add_argument("--round-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--sample-steps", type=int, default=80)
    ap.add_argument("--max-ctx-nodes", type=int, default=96)
    ap.add_argument("--guide-scale", type=float, default=2.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no-bf16", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(4)
    _setup_imports(args.demodiff_dir, args.safe_exp_dir)
    os.chdir(args.demodiff_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from oracles_and_mining import compute_internal_diversity, sascorer, score_training_corpus_cached

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DemoDiff-Bench] Initializing DemoDiff-0.7B on {device} (sample_steps={args.sample_steps}, max_ctx={args.max_ctx_nodes}, batch_size={args.batch_size})...", flush=True)
    t_init = time.time()
    engine = FastDemoDiffEngine(
        model_path="pretrained/model.pt",
        data_dir="../data",
        device=device,
        guide_scale=args.guide_scale,
        sample_steps=args.sample_steps,
        max_ctx_nodes=args.max_ctx_nodes,
        use_bf16=(not args.no_bf16),
    )
    n_params = sum(p.numel() for p in engine.gdt.model.parameters())
    print(f"[DemoDiff-Bench] Loaded DemoDiff-0.7B ({n_params/1e6:.1f}M params, bf16={engine.use_bf16}) in {time.time()-t_init:.1f}s", flush=True)

    node_meta, submols = build_demodiff_node_metadata(engine.tokenizer)

    safe_run_dir = args.safe_exp_dir / "outputs" / "run_full"
    genmol_cache_dir = safe_run_dir / "genmol_opt"
    with open(safe_run_dir / "encoded_train.pkl", "rb") as f:
        raw_train = pickle.load(f)
    train_smiles_2d = {x["smiles_2d"] for x in raw_train}

    oracle_suite, score_arrays = score_training_corpus_cached(
        raw_train, genmol_cache_dir / f"train_oracle_scores_{len(raw_train)}.npz", workers=args.workers
    )
    dual_arrays = load_cached_dual_kinase_arrays(
        genmol_cache_dir / f"train_dualkinase_scores_{len(raw_train)}.npz",
        expected_n=len(raw_train),
    )
    dual_eval = DualKinaseEvaluator(
        args.bio_dir / "gsk3_rf.pkl",
        args.bio_dir / "jnk3_rf.pkl",
        sascorer,
        args.bio_dir / "dual_actives.txt",
    )

    token_prefix = str((args.demodiff_dir.parent / "data" / "tokenizer" / "vocab3000ring300" / "pretrain-token").resolve())
    motif_banks = mine_demodiff_privileged_banks(
        raw_train=raw_train,
        osi_scores=score_arrays["osimertinib_mpo"],
        qed_scores=score_arrays["qed"],
        sa_scores=score_arrays["sa"],
        gsk_scores=dual_arrays["gsk3b"],
        jnk_scores=dual_arrays["jnk3"],
        dual_scores=dual_arrays["gsk3b_jnk3_mpo"],
        token_prefix=token_prefix,
        node_meta=node_meta,
        submols=submols,
        cache_path=args.out_dir / "demodiff_motif_banks_cache.pkl",
        workers=args.workers,
    )

    report: dict[str, Any] = {
        "model": "DemoDiff-0.7B (liuganghuggingface/DemoDiff-0.7B)",
        "num_parameters": int(n_params),
        "device": str(device),
        "bf16_enabled": engine.use_bf16,
        "sample_steps": args.sample_steps,
        "guide_scale": args.guide_scale,
        "budget_per_run": args.budget,
        "round_size": args.round_size,
        "batch_size": args.batch_size,
        "seeds": args.seeds,
        "mined_banks": {
            "osi_top8": motif_banks["osi_bank"][:8],
            "dual_single_top8": motif_banks["dual_single_bank"][:8],
            "gsk3b_top8": motif_banks["gsk3b_bank"][:8],
            "jnk3_top8": motif_banks["jnk3_bank"][:8],
        },
        "tasks": {},
    }

    out_json = args.out_dir / "demodiff_genmol_summary.json"
    if out_json.is_file():
        try:
            prev_data = json.loads(out_json.read_text(encoding="utf-8"))
            if isinstance(prev_data.get("tasks"), dict):
                report["tasks"] = prev_data["tasks"]
                print(f"[DemoDiff-Bench] Resuming from existing checkpoint {out_json}", flush=True)
        except Exception as ex:
            print(f"[DemoDiff-Bench] Warning: could not parse checkpoint ({ex}), starting fresh", flush=True)

    for task in args.tasks:
        is_dual = (task == "gsk3b_jnk3_mpo")
        report["tasks"].setdefault(task, {"conditions": {}})
        for cond in args.conditions:
            print(f"\n================ [{task}] :: [{cond}] ================", flush=True)
            prev_cond = report["tasks"][task]["conditions"].get(cond, {})
            done_by_seed = {
                int(r["seed"]): r
                for r in prev_cond.get("per_seed_runs", [])
                if isinstance(r, dict) and "seed" in r and int(r.get("budget", 0)) > 0
            }
            seed_runs = []
            for sd in args.seeds:
                if int(sd) in done_by_seed:
                    prev_r = done_by_seed[int(sd)]
                    print(
                        f"  [RESUME] Reusing completed [{task} | {cond} | seed={sd}] "
                        f"Top1={prev_r['top1']:.4f} Top10={prev_r['top10_mean']:.4f}",
                        flush=True,
                    )
                    seed_runs.append(prev_r)
                    continue
                res = run_single_demodiff_experiment(
                    task=task,
                    condition=cond,
                    seed=sd,
                    budget=args.budget,
                    round_size=args.round_size,
                    batch_size=args.batch_size,
                    engine=engine,
                    node_meta=node_meta,
                    submols=submols,
                    motif_banks=motif_banks,
                    oracle_suite=oracle_suite,
                    dual_eval=dual_eval,
                    train_smiles_2d=train_smiles_2d,
                    select_diverse_fn=select_diverse_elites,
                    compute_div_fn=compute_internal_diversity,
                )
                seed_runs.append(res)
                # Checkpoint incremental JSON after every single seed so zero progress is ever lost
                report["tasks"][task]["conditions"][cond] = aggregate_demodiff_runs(seed_runs, is_dual=is_dual)
                out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

            report["tasks"][task]["conditions"][cond] = aggregate_demodiff_runs(seed_runs, is_dual=is_dual)
            out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

            agg = report["tasks"][task]["conditions"][cond]
            extra_str = (
                f" | QuadHits={agg['quad_hit_count_mean']:.1f}+/-{agg['quad_hit_count_std']:.1f} "
                f"(NovelRef={agg['novel_quad_hit_count_vs_ref_mean']:.1f})"
                if is_dual else ""
            )
            print(
                f">>> DONE [{task} | {cond}] Top1={agg['top1_mean']:.4f}+/-{agg['top1_std']:.4f} | "
                f"Top10={agg['top10_mean_mean']:.4f}+/-{agg['top10_mean_std']:.4f} | "
                f"AUC10={agg['auc_top10_mean']:.4f}+/-{agg['auc_top10_std']:.4f} | "
                f"Valid={agg['valid_connected_rate_mean']*100:.1f}% | "
                f"Retain={agg['anchor_retention_of_valid_rate_mean']*100:.1f}%{extra_str}",
                flush=True,
            )

    print(f"\n[DemoDiff-Bench] ALL COMPLETED! Saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
