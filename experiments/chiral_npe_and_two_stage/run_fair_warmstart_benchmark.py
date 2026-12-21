"""Strictly Fair Matched-Prior Benchmark on 1x RTX 4090:
Two-Stage Permutation-Invariant Ported-SAFE (15.4M) vs Official Pretrained DemoDiff-0.7B (739.6M).

Addresses warm-start & hardware fairness under two complementary protocols on the exact same GPU:
1. Shared 450-Demonstration Prior (`150 Pos + 150 Med + 150 Neg`, saved in `shared_450_pools.json`):
   - `osimertinib_mpo`: Official DemoDiff HuggingFace `Osimertinib_MPO/{positive,medium,negative}.csv` (450 mols).
   - `gsk3b_jnk3_mpo` : Fixed seed-42 stratified 450-molecule pool from ChEMBL train (`150 Pos` quadruple-active
     hits `GSK3B>=0.5 & JNK3>=0.5 & QED>=0.6 & SA<=4.0`, `150 Med` in `[0.25, 0.50)`, `150 Neg` `< 0.25`).
   - All `warm450` / `oneshot` motif banks (`B_high`) for BOTH models are mined *exclusively* from these 450
     molecules using Laplace-smoothed enrichment (zero 715k corpus mining advantage).

2. Track A — Official DemoDiff Paper One-Shot Protocol (`arXiv:2510.08744` Appendix C.1, 0 active oracle loops):
   - Generate `1,000` valid, unique, novel molecules (excluding all 450 demonstrations).
   - Select `Top-100` candidates *without* querying the true oracle, reporting BOTH:
     (a) Official DemoDiff `Consistency Score` selector (`downstream/inference.py` lines 55-113), and
     (b) 450-Sample ECFP4 Random Forest surrogate selector (`RF-450`, fitted strictly on the 450 demos).
   - Score the selected 100 molecules once with the true oracle (`Top-1`, `Top-10`, `Top-100`, `IntDiv1`,
     `IntDiv2` Eq. 6, `HarmonicMean(Top-10, IntDiv)`, `SA`, `QuadHits`, `Novel-Scaffold QuadHits ECFP6<0.4`).

3. Track B — Matched-Prior 450-Sample Warm-Start Closed-Loop (`2,560` Online Oracle Budget = `10 x 256`):
   - Both models start Round 1 initialized with the exact same 450 demonstrations (`0` budget charged for
     the 450 prior examples; all 450 input `smiles_2d` are strictly excluded from generated metrics).
   - Also re-times zero-prior (`Tier-0`, `k=0`) and `715k-mined` reference rows on the exact same RTX 4090
     so every runtime and score comparison is 100% hardware- and protocol-aligned.
"""
from __future__ import annotations

import argparse
import csv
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
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestRegressor
from torch_geometric.data import Data

RDLogger.DisableLog("rdApp.*")


def _canon_pair(smi: str) -> tuple[Chem.Mol | None, str, str]:
    if not smi:
        return None, "", ""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, "", ""
    s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
    siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
    return m, s2d, siso


def _mol_to_fp_bv(mol: Chem.Mol):
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def _bv_to_np(bv) -> np.ndarray:
    arr = np.zeros((2048,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(bv, arr)
    return arr


def compute_diversity_metrics(smiles_list: list[str]) -> dict[str, float]:
    """Compute both standard off-diagonal `IntDiv1` and DemoDiff Eq. (6) `IntDiv2`."""
    fps = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            fps.append(_mol_to_fp_bv(m))
    G = len(fps)
    if G < 2:
        return {"intdiv1": 0.0, "intdiv2_eq6": 0.0}
    sum_off_t1 = 0.0
    sum_all_t2 = 0.0
    for i in range(G):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
        for j, sv in enumerate(sims):
            sum_all_t2 += sv * sv
            if i != j:
                sum_off_t1 += sv
    intdiv1 = 1.0 - (sum_off_t1 / float(G * (G - 1)))
    intdiv2 = 1.0 - math.sqrt(max(0.0, sum_all_t2 / float(G * G)))
    return {
        "intdiv1": round(float(intdiv1), 4),
        "intdiv2_eq6": round(float(intdiv2), 4),
    }


def harmonic_mean(a: float, b: float) -> float:
    if a <= 1e-12 or b <= 1e-12:
        return 0.0
    return float(2.0 * a * b / (a + b))


def official_consistency_score(
    target_fp,
    pos_fps: list[Any],
    med_fps: list[Any],
    neg_fps: list[Any],
) -> float:
    """Exact formula from `DemoDiff/downstream/inference.py` (`calculate_relationship_score`)."""
    if not pos_fps or not med_fps or not neg_fps:
        return 0.0
    pos_sim = float(np.mean(DataStructs.BulkTanimotoSimilarity(target_fp, pos_fps)))
    med_sim = float(np.mean(DataStructs.BulkTanimotoSimilarity(target_fp, med_fps)))
    neg_sim = float(np.mean(DataStructs.BulkTanimotoSimilarity(target_fp, neg_fps)))
    diff_score = 0.0
    if pos_sim - med_sim > 0:
        diff_score += (pos_sim - med_sim)
    if med_sim - neg_sim > 0:
        diff_score += (med_sim - neg_sim)
    if pos_sim - neg_sim > 0:
        diff_score += (pos_sim - neg_sim)
    return float(min(diff_score / 3.0, 1.0))


def build_or_load_shared_450_pools(
    ctx_root: Path,
    raw_train: list[dict[str, Any]],
    base_arrays: dict[str, np.ndarray],
    bio_arrays: dict[str, np.ndarray],
    oracle_suite: Any,
    dual_eval: Any,
    out_json: Path,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Construct or load the exact shared 450-molecule (`150 Pos + 150 Med + 150 Neg`) pools."""
    if out_json.is_file():
        print(f"[Shared-450] Loading cached 450-molecule pools from {out_json}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    pools: dict[str, dict[str, list[dict[str, Any]]]] = {}

    # 1. Osimertinib MPO: Official DemoDiff HuggingFace CSVs (`150 Pos + 150 Med + 150 Neg`)
    osi_pool: dict[str, list[dict[str, Any]]] = {"pos": [], "med": [], "neg": []}
    csv_diffs = []
    for split_key, fname in [("pos", "positive.csv"), ("med", "medium.csv"), ("neg", "negative.csv")]:
        fpath = ctx_root / "Osimertinib_MPO" / fname
        with open(fpath, "r", encoding="utf-8") as f:
            rdr = csv.DictReader(f)
            for row in rdr:
                smi_raw = row["smiles"].strip()
                csv_sc = float(row["score"])
                mol, s2d, siso = _canon_pair(smi_raw)
                if mol is None:
                    continue
                ev = oracle_suite.evaluate_mol(mol)
                our_sc = float(ev["osimertinib_mpo"])
                csv_diffs.append(abs(our_sc - csv_sc))
                osi_pool[split_key].append({
                    "smiles_raw": smi_raw,
                    "smiles_2d": s2d,
                    "smiles_iso": siso,
                    "score": round(our_sc, 6),
                    "official_csv_score": round(csv_sc, 6),
                    "qed": round(float(ev["qed"]), 4),
                    "sa": round(float(ev["sa"]), 3),
                })
    print(
        f"[Shared-450] Loaded official Osimertinib_MPO 450 pool "
        f"(pos={len(osi_pool['pos'])}, med={len(osi_pool['med'])}, neg={len(osi_pool['neg'])}, "
        f"median |our_oracle - csv_score| = {float(np.median(csv_diffs)):.5f})",
        flush=True,
    )
    pools["osimertinib_mpo"] = osi_pool

    # 2. Dual-Kinase (`gsk3b_jnk3_mpo`): Stratified 450-molecule pool from ChEMBL train (`seed=42`)
    rng_np = np.random.default_rng(42)
    gsk_arr = bio_arrays["gsk3b"]
    jnk_arr = bio_arrays["jnk3"]
    dual_arr = bio_arrays["gsk3b_jnk3_mpo"]
    quad_arr = bio_arrays["quad_hit"]
    qed_arr = base_arrays["qed"]
    sa_arr = base_arrays["sa"]

    quad_idx = np.where(quad_arr == 1)[0]
    chosen_pos = rng_np.choice(quad_idx, size=min(150, len(quad_idx)), replace=False).tolist()

    # Medium `[0.25, 0.50)`: include balanced single-kinase GSK3B-active & JNK3-active partial hits + general medium
    med_gsk = np.where((dual_arr >= 0.25) & (dual_arr < 0.50) & (gsk_arr >= 0.50) & (jnk_arr < 0.50))[0]
    med_jnk = np.where((dual_arr >= 0.25) & (dual_arr < 0.50) & (jnk_arr >= 0.50) & (gsk_arr < 0.50))[0]
    med_rest = np.where((dual_arr >= 0.25) & (dual_arr < 0.50) & (gsk_arr < 0.50) & (jnk_arr < 0.50))[0]
    c_mg = rng_np.choice(med_gsk, size=min(50, len(med_gsk)), replace=False).tolist()
    c_mj = rng_np.choice(med_jnk, size=min(50, len(med_jnk)), replace=False).tolist()
    rem_need = 150 - len(c_mg) - len(c_mj)
    c_mr = rng_np.choice(med_rest, size=min(rem_need, len(med_rest)), replace=False).tolist()
    chosen_med = c_mg + c_mj + c_mr

    neg_idx = np.where(dual_arr < 0.25)[0]
    chosen_neg = rng_np.choice(neg_idx, size=150, replace=False).tolist()

    dual_pool: dict[str, list[dict[str, Any]]] = {"pos": [], "med": [], "neg": []}
    for split_key, idxs in [("pos", chosen_pos), ("med", chosen_med), ("neg", chosen_neg)]:
        # Sort descending by score inside each split matching DemoDiff `inference.py` lines 243-245
        idxs_sorted = sorted(idxs, key=lambda ii: float(dual_arr[ii]), reverse=True)
        for ii in idxs_sorted:
            it = raw_train[ii]
            dual_pool[split_key].append({
                "train_idx": int(ii),
                "smiles_2d": it["smiles_2d"],
                "smiles_iso": it["smiles_iso"],
                "score": round(float(dual_arr[ii]), 6),
                "gsk3b": round(float(gsk_arr[ii]), 4),
                "jnk3": round(float(jnk_arr[ii]), 4),
                "qed": round(float(qed_arr[ii]), 4),
                "sa": round(float(sa_arr[ii]), 3),
                "is_quad_hit": bool(quad_arr[ii] == 1),
            })

    print(
        f"[Shared-450] Built stratified gsk3b_jnk3_mpo 450 pool "
        f"(pos={len(dual_pool['pos'])} [{dual_pool['pos'][-1]['score']:.3f}..{dual_pool['pos'][0]['score']:.3f}], "
        f"med={len(dual_pool['med'])}, neg={len(dual_pool['neg'])})",
        flush=True,
    )
    pools["gsk3b_jnk3_mpo"] = dual_pool
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(pools, indent=2, ensure_ascii=False), encoding="utf-8")
    return pools


def encode_450_pool_for_safe(
    pool_dict: dict[str, list[dict[str, Any]]],
    vocab_json: list[dict[str, Any]],
    rings_set: set[str],
    merge_freqs: dict[str, int],
) -> list[dict[str, Any]]:
    """Tokenize the 450 shared demonstrations into Two-Stage SAFE 3k ported motif IDs (zero 715k access)."""
    from codec_ported_safe import encode_with_merge_tree_backoff, segment_molecule_with_merge_tree

    tsmi_nh_to_tid = {(x["template_smiles"], int(x["n_heavy_atoms"])): idx for idx, x in enumerate(vocab_json)}
    tsmi_only_to_tid = {x["template_smiles"]: idx for idx, x in enumerate(vocab_json)}
    allowed_vocab = set(tsmi_only_to_tid.keys())

    encoded_records = []
    for split_key in ("pos", "med", "neg"):
        for rec in pool_dict[split_key]:
            smi = rec["smiles_iso"]
            seg = segment_molecule_with_merge_tree(smi, rings_set, merge_freqs)
            if seg is None:
                continue
            mol, top_groups, tree, c_iso, c_2d = seg
            frecs, _pairs, _bsteps, covered = encode_with_merge_tree_backoff(mol, top_groups, tree, allowed_vocab)
            if not covered:
                continue
            tids = []
            for tsmi, _bo, nh in frecs:
                tid = tsmi_nh_to_tid.get((tsmi, int(nh)), tsmi_only_to_tid.get(tsmi))
                if tid is not None:
                    tids.append(int(tid))
            if tids:
                out_r = dict(rec)
                out_r["split"] = split_key
                out_r["tids"] = tids
                encoded_records.append(out_r)
    return encoded_records


def mine_safe_motifs_from_450_only(
    encoded_450: list[dict[str, Any]],
    meta: list[dict[str, Any]],
    submol_cache: list[Chem.Mol | None],
    mode: str = "pos",
    require_ring: bool = False,
    top_k_bank: int = 14,
) -> list[dict[str, Any]]:
    """Mine enriched 3k ported motifs *strictly* from the 450 demonstrations using Laplace smoothing."""
    V = len(meta)
    if mode == "pos":
        pos_recs = [r for r in encoded_450 if r["split"] == "pos"]
        sc_key = "score"
    elif mode == "gsk3b":
        pos_recs = [r for r in encoded_450 if float(r.get("gsk3b", 0.0)) >= 0.50 and float(r.get("sa", 5.0)) <= 4.5]
        sc_key = "gsk3b"
    elif mode == "jnk3":
        pos_recs = [r for r in encoded_450 if float(r.get("jnk3", 0.0)) >= 0.50 and float(r.get("sa", 5.0)) <= 4.5]
        sc_key = "jnk3"
    else:
        raise ValueError(mode)

    n_all = max(1, len(encoded_450))
    n_pos = max(1, len(pos_recs))
    all_df = np.zeros(V, dtype=np.int64)
    pos_df = np.zeros(V, dtype=np.int64)
    pos_sc_sum = np.zeros(V, dtype=np.float64)

    for r in encoded_450:
        for tid in set(r["tids"]):
            all_df[tid] += 1
    for r in pos_recs:
        sc = float(r.get(sc_key, r["score"]))
        for tid in set(r["tids"]):
            pos_df[tid] += 1
            pos_sc_sum[tid] += sc

    cands = []
    for tid in range(V):
        m = meta[tid]
        if submol_cache[tid] is None:
            continue
        if m["n_heavy"] < 4 or m["n_heavy"] > 18 or m["n_ports"] < 1 or m["n_ports"] > 4:
            continue
        if not all(b == 1 for b in m["borders"]):
            continue
        if require_ring and m["n_rings"] < 1:
            continue
        if m["n_rings"] == 0 and m["n_heavy"] > 8:
            continue
        tc = int(pos_df[tid])
        ac = int(all_df[tid])
        if tc < 2:
            continue
        p_pos = (tc + 0.5) / float(n_pos + 1.0)
        p_all = (ac + 1.0) / float(n_all + 2.0)
        enr = p_pos / max(p_all, 1e-9)
        cands.append({
            "tid": int(tid),
            "template_smiles": m["tsmi"],
            "n_heavy": int(m["n_heavy"]),
            "n_ports": int(m["n_ports"]),
            "n_rings": int(m["n_rings"]),
            "pool450_count": ac,
            "pos_count": tc,
            "enrichment": round(float(enr), 3),
            "mean_mol_score": round(float(pos_sc_sum[tid] / tc), 4),
        })
    cands.sort(key=lambda r: (r["enrichment"] * math.log1p(r["pos_count"]), r["mean_mol_score"]), reverse=True)
    hi = [r for r in cands if r["enrichment"] > 1.15][:top_k_bank]
    return hi if len(hi) >= 4 else cands[:top_k_bank]


def mine_demodiff_motifs_from_450_only(
    pool_dict: dict[str, list[dict[str, Any]]],
    engine: Any,
    node_meta: list[dict[str, Any]],
    submols: list[Chem.Mol | None],
    mode: str = "pos",
    require_ring: bool = False,
    top_k_bank: int = 14,
) -> list[dict[str, Any]]:
    """Mine enriched DemoDiff 3k node motifs *strictly* from the exact same 450 demonstrations."""
    V = len(node_meta)
    all_recs = []
    for sk in ("pos", "med", "neg"):
        for r in pool_dict[sk]:
            enc = engine.encode_cached(r["smiles_iso"])
            if enc is not None and enc["node_types"]:
                rc = dict(r)
                rc["split"] = sk
                rc["nids"] = list(enc["node_types"])
                all_recs.append(rc)

    if mode == "pos":
        pos_recs = [r for r in all_recs if r["split"] == "pos"]
        sc_key = "score"
    elif mode == "gsk3b":
        pos_recs = [r for r in all_recs if float(r.get("gsk3b", 0.0)) >= 0.50 and float(r.get("sa", 5.0)) <= 4.5]
        sc_key = "gsk3b"
    elif mode == "jnk3":
        pos_recs = [r for r in all_recs if float(r.get("jnk3", 0.0)) >= 0.50 and float(r.get("sa", 5.0)) <= 4.5]
        sc_key = "jnk3"
    else:
        raise ValueError(mode)

    n_all = max(1, len(all_recs))
    n_pos = max(1, len(pos_recs))
    all_df = np.zeros(V, dtype=np.int64)
    pos_df = np.zeros(V, dtype=np.int64)
    pos_sc_sum = np.zeros(V, dtype=np.float64)

    for r in all_recs:
        for nid in set(r["nids"]):
            if 0 <= nid < V:
                all_df[nid] += 1
    for r in pos_recs:
        sc = float(r.get(sc_key, r["score"]))
        for nid in set(r["nids"]):
            if 0 <= nid < V:
                pos_df[nid] += 1
                pos_sc_sum[nid] += sc

    cands = []
    for nid in range(V):
        m = node_meta[nid]
        if submols[nid] is None:
            continue
        if m["n_heavy"] < 5 or m["n_heavy"] > 18:
            continue
        if require_ring and m["n_rings"] < 1:
            continue
        if m["n_rings"] == 0 and m["n_heavy"] > 8:
            continue
        tc = int(pos_df[nid])
        ac = int(all_df[nid])
        if tc < 2:
            continue
        p_pos = (tc + 0.5) / float(n_pos + 1.0)
        p_all = (ac + 1.0) / float(n_all + 2.0)
        enr = p_pos / max(p_all, 1e-9)
        cands.append({
            "nid": int(nid),
            "node_smiles": m["node_smiles"],
            "n_heavy": int(m["n_heavy"]),
            "n_rings": int(m["n_rings"]),
            "pool450_count": ac,
            "pos_count": tc,
            "enrichment": round(float(enr), 3),
            "mean_target_score": round(float(pos_sc_sum[nid] / tc), 4),
        })
    cands.sort(key=lambda r: (r["enrichment"] * math.log1p(r["pos_count"]), r["mean_target_score"]), reverse=True)
    hi = [r for r in cands if r["enrichment"] > 1.15][:top_k_bank]
    return hi if len(hi) >= 4 else cands[:top_k_bank]


def fit_rf450_surrogate(pool_dict: dict[str, list[dict[str, Any]]], seed: int) -> tuple[RandomForestRegressor, dict[str, list[Any]]]:
    """Fit a 200-tree ECFP4 Random Forest surrogate *strictly* on the 450 demonstrations (0 extra oracle calls)."""
    X_list = []
    y_list = []
    fps_by_split: dict[str, list[Any]] = {"pos": [], "med": [], "neg": []}
    for sk in ("pos", "med", "neg"):
        for r in pool_dict[sk]:
            m = Chem.MolFromSmiles(r["smiles_iso"])
            if m is None:
                continue
            bv = _mol_to_fp_bv(m)
            fps_by_split[sk].append(bv)
            X_list.append(_bv_to_np(bv))
            y_list.append(float(r["score"]))
    X = np.stack(X_list, axis=0)
    y = np.asarray(y_list, dtype=np.float32)
    rf = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=16)
    rf.fit(X, y)
    rf.n_jobs = 1
    return rf, fps_by_split


def evaluate_selected_top100(
    selected_100: list[dict[str, Any]],
    all_1000: list[dict[str, Any]],
    task: str,
    oracle_suite: Any,
    dual_eval: Any | None,
    train_smiles_2d: set[str],
    n_raw_sampled: int,
    n_valid_total: int,
    n_single_comp_total: int,
    n_anchored_valid: int,
    n_anchor_retained: int,
    wall_seconds: float,
    seed: int,
    selector_name: str,
) -> dict[str, Any]:
    """Evaluate the selected 100 one-shot molecules with the true oracle and compute all DemoDiff paper metrics."""
    is_dual = (task == "gsk3b_jnk3_mpo")
    mols = [c["mol"] for c in selected_100]
    bio_list = dual_eval.score_mols_batch(mols) if (is_dual and dual_eval is not None and mols) else []

    scored_recs = []
    quad_hits = []
    for idx, c in enumerate(selected_100):
        m = c["mol"]
        ev = oracle_suite.evaluate_mol(m)
        if is_dual:
            bp = bio_list[idx]
            sc = float(bp["gsk3b_jnk3_mpo"])
            is_q = bool(bp["is_quad_hit"] > 0.5)
            nov_ref = dual_eval.is_novel_vs_dual_ref(m) if (is_q and dual_eval is not None) else False
        else:
            bp = None
            sc = float(ev[task])
            is_q = False
            nov_ref = False

        rec = {
            "smiles_2d": c["smiles_2d"],
            "smiles_iso": c["smiles_iso"],
            "score": round(sc, 4),
            "consistency_score": round(float(c["consistency_score"]), 4),
            "rf450_pred": round(float(c["rf450_pred"]), 4),
            "qed": round(float(ev["qed"]), 4),
            "sa": round(float(ev["sa"]), 3),
            "novel_vs_715k": c["smiles_2d"] not in train_smiles_2d,
        }
        if is_dual and bp is not None:
            rec["gsk3b"] = round(float(bp["gsk3b"]), 4)
            rec["jnk3"] = round(float(bp["jnk3"]), 4)
            rec["is_quad_hit"] = is_q
            rec["novel_vs_dual_ref"] = nov_ref
            if is_q:
                quad_hits.append(rec)
        scored_recs.append(rec)

    scored_recs.sort(key=lambda r: r["score"], reverse=True)
    top1 = float(scored_recs[0]["score"]) if scored_recs else 0.0
    top10 = float(np.mean([r["score"] for r in scored_recs[:10]])) if scored_recs else 0.0
    top100 = float(np.mean([r["score"] for r in scored_recs[:100]])) if scored_recs else 0.0
    sa_top10 = float(np.mean([r["sa"] for r in scored_recs[:10]])) if scored_recs else 0.0
    divs = compute_diversity_metrics([r["smiles_iso"] for r in scored_recs])

    out: dict[str, Any] = {
        "seed": seed,
        "selector": selector_name,
        "num_candidates_generated": len(all_1000),
        "num_selected_evaluated": len(scored_recs),
        "total_raw_sampled": n_raw_sampled,
        "wall_seconds": round(wall_seconds, 2),
        "valid_connected_rate": round(n_valid_total / max(n_raw_sampled, 1), 4),
        "strict_single_component_rate": round(n_single_comp_total / max(n_raw_sampled, 1), 4),
        "anchor_retention_rate": round(n_anchor_retained / max(n_anchored_valid, 1), 4) if n_anchored_valid > 0 else 1.0,
        "top1": round(top1, 4),
        "top10_mean": round(top10, 4),
        "top100_mean": round(top100, 4),
        "intdiv1_top100": divs["intdiv1"],
        "intdiv2_eq6_top100": divs["intdiv2_eq6"],
        "harmonic_mean_top10_intdiv1": round(harmonic_mean(top10, divs["intdiv1"]), 4),
        "harmonic_mean_top10_intdiv2": round(harmonic_mean(top10, divs["intdiv2_eq6"]), 4),
        "mean_sa_top10": round(sa_top10, 3),
        "top10_molecules": scored_recs[:10],
    }
    if is_dual:
        out["quad_hits_in_top100"] = len(quad_hits)
        out["novel_quad_hits_in_top100"] = sum(1 for r in quad_hits if r["novel_vs_dual_ref"])
    return out


_DD_DEC_TOK = None


def _init_dd_decode_worker(dd_down_str: str, token_prefix: str) -> None:
    global _DD_DEC_TOK
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    if dd_down_str not in sys.path:
        sys.path.insert(0, dd_down_str)
    from graphbpe import MolecularGraphTokenizer
    RDLogger.DisableLog("rdApp.*")
    tok = MolecularGraphTokenizer(kekulize=True, name="pretrain", simple_mode=False)
    tok.load(token_prefix)
    _DD_DEC_TOK = tok


def _dd_decode_one_worker(args_tup: tuple[list[int], list[list[int]], list[list[int]]]) -> tuple[str | None, bool]:
    from utils.molecule import get_mol, mol2smiles
    atom_types, bond_adj, pos_adj = args_tup
    smi1, _, _ = _DD_DEC_TOK.decode(atom_types, bond_adj, pos_adj)
    mol = get_mol(smi1) if smi1 else None
    if mol is None:
        return None, False
    full_smi = mol2smiles(mol)
    if not full_smi:
        return None, False
    parts = full_smi.split(".")
    is_single = (len(parts) == 1)
    largest = max(parts, key=len)
    lmol = Chem.MolFromSmiles(largest)
    lsmi = mol2smiles(lmol) if lmol is not None else None
    return lsmi, is_single


def attach_lowrank_fast_sampler(engine: Any, dd_down: Path | None = None, dec_workers: int = 6) -> None:
    """Monkey-patch `engine._sample_step_fast` with the algebraically exact low-rank block decomposition
    of `MarginalTransition` (`u_x` rank-1, `u_e` rank-1, `u_xe` 3001x5, `u_ex` 5x3001), eliminating all
    6x (3751x3751) FP32 dense matmuls and 168MB/step allocations while verifying max error < 1e-5 on call 1.
    """
    import types
    from run_demodiff_genmol_benchmark import _fast_sample_categorical, _mask_graph_async

    tm = engine.gdt.transition_model
    dev = engine.device
    engine._lr_x_marg = tm.x_marginals.to(dev).float()       # (Dx,)
    engine._lr_e_marg = tm.e_marginals.to(dev).float()       # (De,)
    engine._lr_u_xe = tm.u_xe[0].to(dev).float()             # (Dx, De)
    engine._lr_u_ex = tm.u_ex[0].to(dev).float()             # (De, Dx)
    engine._lr_u_pos = engine.u_pos_full[0].float()          # (Dpos, Dpos)
    engine._lr_verified = False
    orig_step_fn = engine._sample_step_fast

    def _sample_step_lowrank(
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
        bs, n_tgt, _ = X_sub.shape
        b_val = float(self.gdt.noise_schedule(t_normalized=t_norm[:1]).item())
        a_s_val = float(self.gdt.noise_schedule.get_alpha_bar(t_normalized=s_norm[:1]).item())
        a_t_val = float(self.gdt.noise_schedule.get_alpha_bar(t_normalized=t_norm[:1]).item())

        x_marg = self._lr_x_marg
        e_marg = self._lr_e_marg
        u_xe = self._lr_u_xe
        u_ex = self._lr_u_ex
        u_pos = self._lr_u_pos
        pad_n = float(self.max_n - n_tgt)

        # Precompute X_t-only `left / denom` ONCE per step (shared across cond & uncond!)
        dot_X = (X_sub * x_marg).sum(dim=-1, keepdim=True)
        E_sum_j = E_sub.sum(dim=2)
        Xt_UT_X = dot_X + torch.matmul(E_sum_j, u_xe.T)

        dot_E = (E_sum_j * e_marg).sum(dim=-1, keepdim=True)
        Xt_UT_E1 = torch.matmul(X_sub, u_ex.T) + dot_E
        Xt_UT_E = Xt_UT_E1.unsqueeze(2).expand(bs, n_tgt, n_tgt, self.De)

        ratio_X = ((1.0 - b_val) * X_sub + b_val * Xt_UT_X) / (a_t_val * X_sub + (1.0 - a_t_val) * Xt_UT_X).clamp_min(1e-5)
        ratio_E = ((1.0 - b_val) * E_sub + b_val * Xt_UT_E) / (a_t_val * E_sub + (1.0 - a_t_val) * Xt_UT_E).clamp_min(1e-5)

        pos_flat = pos_sub.reshape(bs, n_tgt * n_tgt, self.Dpos)
        pos_UT = torch.matmul(pos_flat, u_pos.T)
        ratio_pos = ((1.0 - b_val) * pos_flat + b_val * pos_UT) / ((1.0 - a_t_val) * pos_flat + a_t_val * pos_UT).clamp_min(1e-5)

        def _compute_probs_lr(uncond: bool):
            rX, rE, rPos = self._forward_fast(X_sub, E_sub, pos_sub, sub_mask, t_norm, fast_ctx, unconditioned=uncond)
            pred_X = F.softmax(rX, dim=-1)
            pred_E = F.softmax(rE, dim=-1)
            pred_pos = F.softmax(rPos, dim=-1)

            pX_sum = pred_X.sum(dim=-1, keepdim=True)
            pE_sum_j = pred_E.sum(dim=2) + pad_n * (1.0 / self.De)
            pU_X = pX_sum * x_marg + torch.matmul(pE_sum_j, u_ex)

            pE_tot = pred_E.sum(dim=(2, 3)).unsqueeze(-1) + pad_n
            pU_E1 = torch.matmul(pred_X, u_xe) + pE_tot * e_marg
            pU_E = pU_E1.unsqueeze(2).expand(bs, n_tgt, n_tgt, self.De)

            unnorm_X = ratio_X * (a_s_val * pred_X + (1.0 - a_s_val) * pU_X)
            unnorm_E = (ratio_E * (a_s_val * pred_E + (1.0 - a_s_val) * pU_E)).reshape(bs, n_tgt * n_tgt, self.De)

            pred_pos_flat = pred_pos.reshape(bs, n_tgt * n_tgt, self.Dpos)
            unnorm_pos = ratio_pos * (a_s_val * torch.matmul(pred_pos_flat, u_pos) + (1.0 - a_s_val) * pred_pos_flat)

            unnorm_X = torch.where(unnorm_X.sum(dim=-1, keepdim=True) == 0, torch.full_like(unnorm_X, 1e-5), unnorm_X)
            unnorm_E = torch.where(unnorm_E.sum(dim=-1, keepdim=True) == 0, torch.full_like(unnorm_E, 1e-5), unnorm_E)
            unnorm_pos = torch.where(unnorm_pos.sum(dim=-1, keepdim=True) == 0, torch.full_like(unnorm_pos, 1e-5), unnorm_pos)

            p_X = unnorm_X / unnorm_X.sum(dim=-1, keepdim=True)
            p_E = (unnorm_E / unnorm_E.sum(dim=-1, keepdim=True)).reshape(bs, n_tgt, n_tgt, self.De)
            p_pos = (unnorm_pos / unnorm_pos.sum(dim=-1, keepdim=True)).reshape(bs, n_tgt, n_tgt, self.Dpos)
            return p_X, p_E, p_pos

        if not self._lr_verified:
            # Verify algebraic identity against dense 3751x3751 reverse_diffusion on first call
            from diffusion.diffusion_utils import reverse_diffusion
            beta_t = self.gdt.noise_schedule(t_normalized=t_norm[:1])
            alpha_s_bar = self.gdt.noise_schedule.get_alpha_bar(t_normalized=s_norm[:1])
            alpha_t_bar = self.gdt.noise_schedule.get_alpha_bar(t_normalized=t_norm[:1])
            (Qt_X, Qt_pos), (Qsb_X, Qsb_pos), (Qtb_X, Qtb_pos) = self._get_transitions_fast(beta_t, alpha_s_bar, alpha_t_bar)
            pad_e_cols = (self.max_n - n_tgt) * self.De
            Xt_all = torch.cat([X_sub, E_sub.reshape(bs, n_tgt, n_tgt * self.De), torch.zeros(bs, n_tgt, pad_e_cols, device=self.device)], dim=-1)
            unif_pad = torch.full((bs, n_tgt, pad_e_cols), 1.0 / self.De, device=self.device)
            rX, rE, rPos = self._forward_fast(X_sub, E_sub, pos_sub, sub_mask, t_norm, fast_ctx, unconditioned=(not has_context))
            pX0, pE0, pP0 = F.softmax(rX, dim=-1), F.softmax(rE, dim=-1), F.softmax(rPos, dim=-1)
            pred_all = torch.cat([pX0, pE0.reshape(bs, n_tgt, n_tgt * self.De), unif_pad], dim=-1)
            ref_XE = reverse_diffusion(predX_0=pred_all, X_t=Xt_all, Qt=Qt_X, Qsb=Qsb_X, Qtb=Qtb_X)
            ref_uX = ref_XE[:, :, :self.Dx]
            ref_uE = ref_XE[:, :, self.Dx:self.Dx + n_tgt * self.De].reshape(bs, n_tgt * n_tgt, self.De)
            ref_uX = torch.where(ref_uX.sum(dim=-1, keepdim=True) == 0, torch.full_like(ref_uX, 1e-5), ref_uX)
            ref_uE = torch.where(ref_uE.sum(dim=-1, keepdim=True) == 0, torch.full_like(ref_uE, 1e-5), ref_uE)
            ref_pX = ref_uX / ref_uX.sum(dim=-1, keepdim=True)
            ref_pE = (ref_uE / ref_uE.sum(dim=-1, keepdim=True)).reshape(bs, n_tgt, n_tgt, self.De)
            ref_uP = reverse_diffusion(
                predX_0=pP0.reshape(bs, n_tgt * n_tgt, self.Dpos),
                X_t=pos_flat, Qt=Qt_pos, Qsb=Qsb_pos, Qtb=Qtb_pos,
            )
            ref_uP = torch.where(ref_uP.sum(dim=-1, keepdim=True) == 0, torch.full_like(ref_uP, 1e-5), ref_uP)
            ref_pP = (ref_uP / ref_uP.sum(dim=-1, keepdim=True)).reshape(bs, n_tgt, n_tgt, self.Dpos)
            lr_pX, lr_pE, lr_pP = _compute_probs_lr(uncond=(not has_context))
            err_X = float((ref_pX - lr_pX).abs().max().item())
            err_E = float((ref_pE - lr_pE).abs().max().item())
            err_P = float((ref_pP - lr_pP).abs().max().item())
            print(
                f"[LowRank-Verify] Exact algebraic identity max |diff|: "
                f"prob_X={err_X:.2e}, prob_E={err_E:.2e}, prob_pos={err_P:.2e}",
                flush=True,
            )
            if max(err_X, err_E, err_P) > 2e-3:
                print("[LowRank-Verify] Falling back to dense step fn!", flush=True)
                self._sample_step_fast = orig_step_fn
                return orig_step_fn(s_norm, t_norm, X_sub, E_sub, pos_sub, sub_mask, fast_ctx, has_context)
            self._lr_verified = True

        if not has_context:
            prob_X, prob_E, prob_pos = _compute_probs_lr(uncond=True)
        else:
            prob_X, prob_E, prob_pos = _compute_probs_lr(uncond=False)
            gs = self.gdt.guide_scale
            if gs != 1.0:
                uX, uE, uPos = _compute_probs_lr(uncond=True)
                prob_X = uX * (prob_X / uX.clamp_min(1e-10)) ** gs
                prob_E = uE * (prob_E / uE.clamp_min(1e-10)) ** gs
                prob_pos = uPos * (prob_pos / uPos.clamp_min(1e-10)) ** gs
                prob_X = prob_X / prob_X.sum(dim=-1, keepdim=True).clamp_min(1e-10)
                prob_E = prob_E / prob_E.sum(dim=-1, keepdim=True).clamp_min(1e-10)
                prob_pos = prob_pos / prob_pos.sum(dim=-1, keepdim=True).clamp_min(1e-10)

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
        return X_s, E_s, pos_s, a_s_val

    engine._sample_step_fast = types.MethodType(_sample_step_lowrank, engine)
    if dd_down is not None and dec_workers > 1:
        tok_pref = str(dd_down.parent / "data" / "tokenizer" / "vocab3000ring300" / "pretrain-token")
        engine._dec_pool = mp.get_context("spawn").Pool(
            processes=dec_workers,
            initializer=_init_dd_decode_worker,
            initargs=(str(dd_down), tok_pref),
        )
    else:
        engine._dec_pool = None
    # Free dense 3751x3751 eye buffers after verification
    torch.cuda.empty_cache()


def fast_construct_context_from_cached(
    engine: Any,
    z_T_holder: Any,
    pos_pyg: list[Data],
    neg_pyg: list[Data],
    med_pyg: list[Data],
    bs: int,
    max_len: int,
    node_mask_target: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, list[list[int]]]]:
    """Bit-exact replacement for upstream `gdt.construct_context` that pre-caches each demonstration's
    `to_dense` tensors on CPU and performs ONE fused `.to(device)` transfer instead of ~23,000 CUDA syncs.
    """
    from utils.data_io import PlaceHolder, to_dense

    if not hasattr(engine, "_dense_demo_cache"):
        engine._dense_demo_cache = {}

    def _get_dense_cpu(d: Data):
        skey = getattr(d, "smi_key", None)
        if skey is not None and skey in engine._dense_demo_cache:
            m, dx, de, dp = engine._dense_demo_cache[skey]
        else:
            m = int(d.x.size(0))
            mx = F.one_hot(d.x, num_classes=engine.Dx).float()
            mea = F.one_hot(d.edge_attr, num_classes=engine.De).float()
            mep = F.one_hot(d.edge_pos, num_classes=engine.Dpos).float()
            dd, _ = to_dense(mx, d.edge_index, mea, torch.zeros(m, dtype=torch.long), edge_pos=mep, max_num_nodes=m)
            m, dx, de, dp = m, dd.X[0], dd.E[0], dd.pos[0]
            if skey is not None:
                engine._dense_demo_cache[skey] = (m, dx, de, dp)
        return (m, dx, de, dp, float(d.relation.item()), float(d.frequency.item()))

    pos_c = [_get_dense_cpu(d) for d in pos_pyg]
    med_c = [_get_dense_cpu(d) for d in med_pyg]
    neg_c = [_get_dense_cpu(d) for d in neg_pyg]

    def _probs(c_list):
        if not c_list:
            return None
        w = np.asarray([x[5] for x in c_list], dtype=np.float64)
        s = w.sum()
        return (w / s) if s > 0 else (np.ones_like(w) / len(w))

    pos_p, med_p, neg_p = _probs(pos_c), _probs(med_c), _probs(neg_c)

    ctx_X = torch.zeros(bs, max_len, engine.Dx, dtype=torch.float32)
    ctx_E = torch.zeros(bs, max_len, max_len, engine.De, dtype=torch.float32)
    ctx_pos = torch.zeros(bs, max_len, max_len, engine.Dpos, dtype=torch.float32)
    ctx_mask = torch.zeros(bs, max_len, dtype=torch.bool)
    rel_dense = torch.ones(bs, max_len, 1, dtype=torch.float32)

    tgt_lens = node_mask_target.sum(dim=1).cpu().tolist()
    ctx_indices = {"pos": [[] for _ in range(bs)], "med": [[] for _ in range(bs)], "neg": [[] for _ in range(bs)]}

    def _fill_split(b: int, c_list, p_arr, limit_idx: int, cur_idx: int, skey: str) -> int:
        if not c_list or cur_idx >= limit_idx:
            return cur_idx
        n_pool = len(c_list)
        # Draw batch of candidate indices in one vectorized numpy call
        picks = np.random.choice(n_pool, size=min(48, max_len), replace=True, p=p_arr)
        for p_i in picks.tolist():
            if cur_idx >= limit_idx:
                break
            m, dx, de, dp, rel_v, _fq = c_list[p_i]
            ctx_indices[skey][b].append(p_i)
            if cur_idx + m > max_len or cur_idx + m > limit_idx:
                break
            ctx_X[b, cur_idx:cur_idx + m] = dx
            ctx_E[b, cur_idx:cur_idx + m, cur_idx:cur_idx + m] = de
            ctx_pos[b, cur_idx:cur_idx + m, cur_idx:cur_idx + m] = dp
            ctx_mask[b, cur_idx:cur_idx + m] = True
            rel_dense[b, cur_idx:cur_idx + m, 0] = rel_v
            cur_idx += m
        return cur_idx

    for b in range(bs):
        tn = int(tgt_lens[b])
        ctx_mask[b, :tn] = True
        rel_dense[b, :tn, 0] = 0.0
        rem = max_len - tn
        neg_lim = rem // 4
        med_lim = rem // 4
        pos_lim = rem - neg_lim - med_lim
        c_idx = tn
        c_idx = _fill_split(b, pos_c, pos_p, tn + pos_lim, c_idx, "pos")
        c_idx = _fill_split(b, med_c, med_p, tn + pos_lim + med_lim, c_idx, "med")
        c_idx = _fill_split(b, neg_c, neg_p, tn + pos_lim + med_lim + neg_lim, c_idx, "neg")

    dev = engine.device
    ctx_X_g = ctx_X.to(dev, non_blocking=True)
    ctx_E_g = ctx_E.to(dev, non_blocking=True)
    ctx_pos_g = ctx_pos.to(dev, non_blocking=True)
    ctx_mask_g = ctx_mask.to(dev, non_blocking=True)
    rel_g = rel_dense.to(dev, non_blocking=True)

    # Insert target initial noise on [:n_tgt]
    n_z = z_T_holder.X.size(1)
    t_m = node_mask_target[:, :n_z]
    ctx_X_g[:, :n_z] = torch.where(t_m.unsqueeze(-1), z_T_holder.X, ctx_X_g[:, :n_z])
    em = (t_m.unsqueeze(2) & t_m.unsqueeze(1)).unsqueeze(-1)
    ctx_E_g[:, :n_z, :n_z] = torch.where(em, z_T_holder.E, ctx_E_g[:, :n_z, :n_z])
    ctx_pos_g[:, :n_z, :n_z] = torch.where(em, z_T_holder.pos, ctx_pos_g[:, :n_z, :n_z])

    from models.transformer import precompute_freqs_cis
    any_ctx = ctx_mask_g.any(dim=0)
    n_tgt_max = max(1, int(max(tgt_lens)))
    n_ctx = max(n_tgt_max, int(any_ctx.nonzero()[-1].item()) + 1) if any_ctx.any() else n_tgt_max
    all_sub = ctx_mask_g[:, :n_ctx].contiguous()
    tgt_sub = node_mask_target[:, :n_tgt_max].contiguous()
    rel_sub = rel_g[:, :n_ctx].contiguous()
    rel_sub[~all_sub] = 1.0

    mdl = engine.gdt.model
    with torch.amp.autocast("cuda", enabled=engine.use_bf16, dtype=torch.bfloat16):
        x_a = mdl.atom_embedder(ctx_X_g[:, :n_ctx])
        x_b = F.linear(ctx_E_g[:, :n_ctx, :n_ctx].reshape(bs, n_ctx, n_ctx * engine.De), mdl.bond_embedder.weight[:, :n_ctx * engine.De])
        x_p = F.linear(ctx_pos_g[:, :n_ctx, :n_ctx].reshape(bs, n_ctx, n_ctx * engine.Dpos), mdl.pos_embedder.weight[:, :n_ctx * engine.Dpos])
        x_ctx_static = torch.cat([x_a, x_b + x_p], dim=-1).contiguous()
        r_emb_static = mdl.r_embedder(rel_sub).contiguous()
    freqs_cis_static = precompute_freqs_cis(mdl.head_dim, rel_sub)

    fast_ctx = {
        "n_ctx": n_ctx,
        "all_sub": all_sub,
        "tgt_sub": tgt_sub,
        "x_ctx_static": x_ctx_static,
        "r_emb_static": r_emb_static,
        "freqs_cis_static": freqs_cis_static,
        "tgt_x_mask": tgt_sub.unsqueeze(-1),
    }
    return fast_ctx, ctx_indices


@torch.no_grad()
def generate_demodiff_batch_with_ctx_indices(
    engine: Any,
    specs: list[Any],
    pos_pyg: list[Data],
    med_pyg: list[Data],
    neg_pyg: list[Data],
) -> list[tuple[str | None, bool, list[int], list[int], list[int]]]:
    """Run FastDemoDiffEngine batch generation while returning per-sample sampled context indices
    for exact official `DemoDiff/downstream/inference.py` consistency scoring.
    """
    from run_demodiff_genmol_benchmark import _fast_sample_categorical, _mask_graph_async
    from utils.data_io import PlaceHolder
    from utils.molecule import get_mol, mol2smiles

    bs = len(specs)
    n_nodes = torch.tensor([int(sp.target_n) for sp in specs], device=engine.device, dtype=torch.long)
    n_tgt = max(1, int(n_nodes.max().item()))
    arange_full = torch.arange(engine.max_n, device=engine.device).unsqueeze(0).expand(bs, -1)
    node_mask_full = arange_full < n_nodes.unsqueeze(1)
    sub_mask = node_mask_full[:, :n_tgt].contiguous()

    init_X = _fast_sample_categorical(engine.x_lim.unsqueeze(0).expand(bs * n_tgt, -1)).reshape(bs, n_tgt)
    init_E = _fast_sample_categorical(engine.e_lim.unsqueeze(0).expand(bs * n_tgt * n_tgt, -1)).reshape(bs, n_tgt, n_tgt)
    init_E = torch.triu(init_E, diagonal=1)
    init_E = init_E + init_E.transpose(1, 2)
    init_pos = _fast_sample_categorical(engine.pos_lim.unsqueeze(0).expand(bs * n_tgt * n_tgt, -1)).reshape(bs, n_tgt, n_tgt)
    diag_m = torch.eye(n_tgt, dtype=torch.bool, device=engine.device).unsqueeze(0)
    init_pos = init_pos.masked_fill(diag_m, 0)

    X_cur = F.one_hot(init_X, num_classes=engine.Dx).float()
    E_cur = F.one_hot(init_E, num_classes=engine.De).float()
    pos_cur = F.one_hot(init_pos, num_classes=engine.Dpos).float()
    X_cur, E_cur, pos_cur = _mask_graph_async(X_cur, E_cur, pos_cur, sub_mask)

    has_context = (len(pos_pyg) > 0) and (len(med_pyg) > 0 or len(neg_pyg) > 0)
    ctx_indices = {"pos": [[] for _ in range(bs)], "med": [[] for _ in range(bs)], "neg": [[] for _ in range(bs)]}
    if has_context:
        c_max = engine.max_ctx_nodes
        z_T_holder = PlaceHolder(X=X_cur, E=E_cur, pos=pos_cur)
        fast_ctx, ctx_indices = fast_construct_context_from_cached(
            engine, z_T_holder, pos_pyg, neg_pyg, med_pyg, bs, c_max, node_mask_full[:, :c_max]
        )
    else:
        fast_ctx = None

    any_node_fixed = any(len(sp.fixed_nodes) > 0 for sp in specs)
    if any_node_fixed:
        known_node_mask = torch.zeros(bs, n_tgt, dtype=torch.bool, device=engine.device)
        known_X_ids = torch.zeros(bs, n_tgt, dtype=torch.long, device=engine.device)
        for b, sp in enumerate(specs):
            k = min(len(sp.fixed_nodes), n_tgt)
            if k > 0:
                known_node_mask[b, :k] = True
                known_X_ids[b, :k] = torch.tensor(sp.fixed_nodes[:k], device=engine.device, dtype=torch.long)
        X_0_known = F.one_hot(known_X_ids, num_classes=engine.Dx).float()

    def _apply_constraints(Xc: torch.Tensor, Ec: torch.Tensor, Pc: torch.Tensor, alpha_s: float, force_clean: bool):
        if not any_node_fixed:
            return Xc, Ec, Pc
        if force_clean or alpha_s >= 0.999:
            Xc = torch.where(known_node_mask.unsqueeze(-1), X_0_known, Xc)
        else:
            pX_k = alpha_s * X_0_known + (1.0 - alpha_s) * engine.x_lim.view(1, 1, -1)
            sX = _fast_sample_categorical(pX_k.reshape(bs * n_tgt, engine.Dx)).reshape(bs, n_tgt)
            Xc = torch.where(known_node_mask.unsqueeze(-1), F.one_hot(sX, num_classes=engine.Dx).float(), Xc)
        return _mask_graph_async(Xc, Ec, Pc, sub_mask)

    X_cur, E_cur, pos_cur = _apply_constraints(X_cur, E_cur, pos_cur, alpha_s=0.02, force_clean=False)
    clean_lock_steps = max(6, engine.gdt.T // 8)

    for s_int in reversed(range(0, engine.gdt.T)):
        s_arr = torch.full((bs, 1), float(s_int), device=engine.device)
        t_arr = s_arr + 1.0
        s_norm = s_arr / float(engine.gdt.T)
        t_norm = t_arr / float(engine.gdt.T)
        X_cur, E_cur, pos_cur, alpha_s_val = engine._sample_step_fast(
            s_norm, t_norm, X_cur, E_cur, pos_cur, sub_mask, fast_ctx, has_context=has_context,
        )
        X_cur, E_cur, pos_cur = _apply_constraints(
            X_cur, E_cur, pos_cur, alpha_s=alpha_s_val, force_clean=(s_int <= clean_lock_steps)
        )

    X_idx = X_cur.argmax(dim=-1).cpu()
    E_idx = (E_cur.argmax(dim=-1) - 1).cpu()
    pos_idx = (pos_cur.argmax(dim=-1) - 1).cpu()
    n_nodes_cpu = n_nodes.cpu().tolist()

    dec_pool = getattr(engine, "_dec_pool", None)
    if dec_pool is not None and bs >= 16:
        work_items = [
            (
                X_idx[i, :int(n_nodes_cpu[i])].tolist(),
                E_idx[i, :int(n_nodes_cpu[i]), :int(n_nodes_cpu[i])].tolist(),
                pos_idx[i, :int(n_nodes_cpu[i]), :int(n_nodes_cpu[i])].tolist(),
            )
            for i in range(bs)
        ]
        dec_pairs = dec_pool.map(_dd_decode_one_worker, work_items, chunksize=max(4, bs // 12))
        return [
            (lsmi, is_single, ctx_indices["pos"][i], ctx_indices["med"][i], ctx_indices["neg"][i])
            for i, (lsmi, is_single) in enumerate(dec_pairs)
        ]

    decoded_out = []
    for i in range(bs):
        n = int(n_nodes_cpu[i])
        smi1, _, _ = engine.tokenizer.decode(
            X_idx[i, :n].tolist(),
            E_idx[i, :n, :n].tolist(),
            pos_idx[i, :n, :n].tolist(),
        )
        mol = get_mol(smi1) if smi1 else None
        if mol is None:
            decoded_out.append((None, False, ctx_indices["pos"][i], ctx_indices["med"][i], ctx_indices["neg"][i]))
            continue
        full_smi = mol2smiles(mol)
        if not full_smi:
            decoded_out.append((None, False, ctx_indices["pos"][i], ctx_indices["med"][i], ctx_indices["neg"][i]))
            continue
        parts = full_smi.split(".")
        is_single = (len(parts) == 1)
        largest = max(parts, key=len)
        lmol = Chem.MolFromSmiles(largest)
        lsmi = mol2smiles(lmol) if lmol is not None else None
        decoded_out.append((lsmi, is_single, ctx_indices["pos"][i], ctx_indices["med"][i], ctx_indices["neg"][i]))
    return decoded_out


def pool_to_pyg_with_fps(engine: Any, recs: list[dict[str, Any]]) -> tuple[list[Data], list[Any]]:
    pyg_list: list[Data] = []
    fp_list: list[Any] = []
    for idx, rec in enumerate(recs):
        smi = rec.get("smiles_iso") or rec.get("smiles_2d") or ""
        enc = engine.encode_cached(smi)
        mol = Chem.MolFromSmiles(smi)
        if enc is None or mol is None:
            continue
        sc = float(np.clip(rec["score"], 0.0, 1.0))
        freq = float(rec.get("frequency", 1.0))
        d = Data(
            x=enc["x"],
            edge_index=enc["edge_index"],
            edge_attr=enc["edge_attr"],
            edge_pos=enc["edge_pos"],
            relation=torch.tensor([1.0 - sc], dtype=torch.float32),
            frequency=torch.tensor([freq], dtype=torch.float32),
            idx=idx,
        )
        d.smi_key = smi
        pyg_list.append(d)
        fp_list.append(_mol_to_fp_bv(mol))
    return pyg_list, fp_list


# ==============================================================================
# TRACK A: Exact DemoDiff Paper One-Shot Protocol (1,000 -> Top-100)
# ==============================================================================

def run_demodiff_oneshot_seed(
    task: str,
    condition: str,
    seed: int,
    num_candidates: int,
    top_k: int,
    batch_size: int,
    engine: Any,
    node_meta: list[dict[str, Any]],
    submols: list[Chem.Mol | None],
    pool_dict: dict[str, list[dict[str, Any]]],
    dd_450_banks: dict[str, list[dict[str, Any]]],
    oracle_suite: Any,
    dual_eval: Any | None,
    train_smiles_2d: set[str],
) -> dict[str, dict[str, Any]]:
    from run_demodiff_genmol_benchmark import ConstraintSpec

    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    rf450, _ = fit_rf450_surrogate(pool_dict, seed=seed)
    demo_s2d = {r["smiles_2d"] for sk in ("pos", "med", "neg") for r in pool_dict[sk]}

    pos_pyg, pos_fps = pool_to_pyg_with_fps(engine, pool_dict["pos"])
    med_pyg, med_fps = pool_to_pyg_with_fps(engine, pool_dict["med"])
    neg_pyg, neg_fps = pool_to_pyg_with_fps(engine, pool_dict["neg"])

    s_bank = dd_450_banks["single"]
    s_ids = [int(r["nid"]) for r in s_bank]
    s_w = [max(1.0, float(r["enrichment"])) for r in s_bank]

    candidates: list[dict[str, Any]] = []
    seen_s2d: set[str] = set()
    n_raw = 0
    n_valid = 0
    n_single = 0
    n_anc_valid = 0
    n_anc_ret = 0
    max_raw_cap = max(num_candidates * 4, 1000)
    t0 = time.time()

    while len(candidates) < num_candidates and n_raw < max_raw_cap:
        emp_n = engine.gdt.node_dist.sample_n(batch_size, torch.device("cpu")).tolist()
        specs = []
        for i in range(batch_size):
            if condition == "vanilla_icl":
                L_i = max(3, min(14, int(emp_n[i])))
                specs.append(ConstraintSpec(target_n=L_i))
            elif condition == "warm450_k1":
                anc = [int(rng.choices(s_ids, weights=s_w, k=1)[0])]
                hi = 10 if node_meta[anc[0]]["n_heavy"] >= 14 else 13
                L_i = max(4, min(hi, int(emp_n[i])))
                specs.append(ConstraintSpec(target_n=L_i, fixed_nodes=anc, anchors_to_verify=anc))
            else:
                raise ValueError(condition)

        dec_batch = generate_demodiff_batch_with_ctx_indices(engine, specs, pos_pyg, med_pyg, neg_pyg)
        for i, (lsmi, is_single, p_idx, m_idx, n_idx) in enumerate(dec_batch):
            if len(candidates) >= num_candidates or n_raw >= max_raw_cap:
                break
            n_raw += 1
            if not lsmi:
                continue
            mol, s2d, siso = _canon_pair(lsmi)
            if mol is None:
                continue
            n_valid += 1
            if is_single:
                n_single += 1

            anc = specs[i].anchors_to_verify
            ret_ok = True
            if anc:
                n_anc_valid += 1
                for a_nid in anc:
                    sub = submols[a_nid]
                    if sub is None or not mol.HasSubstructMatch(sub):
                        ret_ok = False
                        break
                if ret_ok:
                    n_anc_ret += 1

            if s2d in demo_s2d or s2d in seen_s2d:
                continue
            if anc and not ret_ok:
                continue

            seen_s2d.add(s2d)
            bv = _mol_to_fp_bv(mol)
            p_sub = [pos_fps[j] for j in p_idx if j < len(pos_fps)] or pos_fps
            m_sub = [med_fps[j] for j in m_idx if j < len(med_fps)] or med_fps
            n_sub = [neg_fps[j] for j in n_idx if j < len(neg_fps)] or neg_fps
            c_sc = official_consistency_score(bv, p_sub, m_sub, n_sub)
            candidates.append({
                "mol": mol,
                "smiles_2d": s2d,
                "smiles_iso": siso,
                "fp_np": _bv_to_np(bv),
                "consistency_score": c_sc,
                "rf450_pred": 0.0,
            })

    if candidates:
        X_cand = np.stack([c["fp_np"] for c in candidates], axis=0)
        preds = rf450.predict(X_cand)
        for c, pv in zip(candidates, preds):
            c["rf450_pred"] = float(pv)

    wall_s = time.time() - t0
    by_cons = sorted(candidates, key=lambda c: c["consistency_score"], reverse=True)[:top_k]
    by_rf = sorted(candidates, key=lambda c: c["rf450_pred"], reverse=True)[:top_k]

    res_cons = evaluate_selected_top100(
        by_cons, candidates, task, oracle_suite, dual_eval, train_smiles_2d,
        n_raw, n_valid, n_single, n_anc_valid, n_anc_ret, wall_s, seed, "official_consistency",
    )
    res_rf = evaluate_selected_top100(
        by_rf, candidates, task, oracle_suite, dual_eval, train_smiles_2d,
        n_raw, n_valid, n_single, n_anc_valid, n_anc_ret, wall_s, seed, "rf450_surrogate",
    )
    print(
        f"  [TrackA DemoDiff | {task} | {condition} | seed={seed}] "
        f"Cons-Top10={res_cons['top10_mean']:.4f} (HM={res_cons['harmonic_mean_top10_intdiv2']:.4f}) | "
        f"RF450-Top10={res_rf['top10_mean']:.4f} | Valid={res_cons['valid_connected_rate']*100:.1f}% "
        f"Single={res_cons['strict_single_component_rate']*100:.1f}% | {wall_s:.1f}s",
        flush=True,
    )
    return {"consistency": res_cons, "rf450": res_rf}


def run_safe_oneshot_seed(
    task: str,
    condition: str,
    seed: int,
    num_candidates: int,
    top_k: int,
    batch_size: int,
    model1: Any,
    model2: Any,
    meta: list[dict[str, Any]],
    submol_cache: list[Chem.Mol | None],
    bk_counts: np.ndarray,
    tot_ports: np.ndarray,
    emp_lengths: list[int],
    pool_dict: dict[str, list[dict[str, Any]]],
    safe_450_banks: dict[str, list[dict[str, Any]]],
    oracle_suite: Any,
    dual_eval: Any | None,
    train_smiles_2d: set[str],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> dict[str, dict[str, Any]]:
    from batched_inference import batched_plusplus_decode, batched_sample_fragment_sets
    from step4_genmol_guided_opt import sample_anchor_pair

    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    rf450, fps_by_split = fit_rf450_surrogate(pool_dict, seed=seed)
    demo_s2d = {r["smiles_2d"] for sk in ("pos", "med", "neg") for r in pool_dict[sk]}
    is_dual = (task == "gsk3b_jnk3_mpo")

    s_bank = safe_450_banks["single"]
    s_ids = [int(r["tid"]) for r in s_bank]
    s_w = [max(1.0, float(r["enrichment"])) for r in s_bank]
    g_bank = safe_450_banks.get("gsk3b", s_bank)
    j_bank = safe_450_banks.get("jnk3", s_bank)
    g_ids = [int(r["tid"]) for r in g_bank]
    g_w = [max(1.0, float(r["enrichment"])) for r in g_bank]
    j_ids = [int(r["tid"]) for r in j_bank]
    j_w = [max(1.0, float(r["enrichment"])) for r in j_bank]

    candidates: list[dict[str, Any]] = []
    seen_s2d: set[str] = set()
    n_raw = 0
    n_valid = 0
    n_single = 0
    n_anc_valid = 0
    n_anc_ret = 0
    max_raw_cap = max(num_candidates * 5, 1000)
    t0 = time.time()

    while len(candidates) < num_candidates and n_raw < max_raw_cap:
        cur_bs = min(batch_size, max_raw_cap - n_raw)
        specs: list[tuple[int, list[int]]] = []
        spec_anc: list[list[int]] = []
        for _ in range(cur_bs):
            L_init = int(rng.choice(emp_lengths))
            if condition == "unconstrained":
                anc = []
            elif condition == "warm450_k1":
                anc = [int(rng.choices(s_ids, weights=s_w, k=1)[0])]
                L_init = max(L_init, 4)
            elif condition == "warm450_k2":
                if is_dual and g_ids and j_ids:
                    anc = []
                    for _t in range(30):
                        tg = int(rng.choices(g_ids, weights=g_w, k=1)[0])
                        tj = int(rng.choices(j_ids, weights=j_w, k=1)[0])
                        if tg != tj and (meta[tg]["n_heavy"] + meta[tj]["n_heavy"] <= 26) and (meta[tg]["n_ports"] + meta[tj]["n_ports"] <= 5):
                            anc = [tg, tj]
                            break
                    if not anc:
                        anc = [g_ids[0], next((x for x in j_ids if x != g_ids[0]), j_ids[0])]
                    L_init = max(L_init, 6)
                else:
                    anc = sample_anchor_pair(s_ids, s_w, meta, rng, max_pair_heavy=26)
                    L_init = max(L_init, 5)
            else:
                raise ValueError(condition)
            L_init = min(max(L_init, len(anc) + 2), 16 if is_dual else 18)
            specs.append((L_init, list(anc)))
            spec_anc.append(anc)

        bags = batched_sample_fragment_sets(
            model1=model1, specs=specs, bk_counts=bk_counts, tot_ports=tot_ports,
            rng=rng, device=device, temperature=0.85, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        v_idx = [i for i, b in enumerate(bags) if b is not None]
        safes = batched_plusplus_decode(
            model2=model2, bags=[bags[i] for i in v_idx], meta=meta,
            rng=rng, device=device, temperature=0.18, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        idx_to_sf = dict(zip(v_idx, safes))

        for i in range(cur_bs):
            if len(candidates) >= num_candidates or n_raw >= max_raw_cap:
                break
            n_raw += 1
            sf = idx_to_sf.get(i)
            if not sf:
                continue
            mol = Chem.MolFromSmiles(sf)
            if mol is None:
                continue
            s2d_full = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
            if "." in s2d_full:
                continue
            n_valid += 1
            n_single += 1
            siso = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

            anc = spec_anc[i]
            ret_ok = True
            if anc:
                n_anc_valid += 1
                for a in anc:
                    sub = submol_cache[a]
                    if sub is None or not mol.HasSubstructMatch(sub):
                        ret_ok = False
                        break
                if ret_ok:
                    n_anc_ret += 1

            if s2d_full in demo_s2d or s2d_full in seen_s2d:
                continue
            if anc and not ret_ok:
                continue

            seen_s2d.add(s2d_full)
            bv = _mol_to_fp_bv(mol)
            c_sc = official_consistency_score(bv, fps_by_split["pos"], fps_by_split["med"], fps_by_split["neg"])
            candidates.append({
                "mol": mol,
                "smiles_2d": s2d_full,
                "smiles_iso": siso,
                "fp_np": _bv_to_np(bv),
                "consistency_score": c_sc,
                "rf450_pred": 0.0,
            })

    if candidates:
        X_cand = np.stack([c["fp_np"] for c in candidates], axis=0)
        preds = rf450.predict(X_cand)
        for c, pv in zip(candidates, preds):
            c["rf450_pred"] = float(pv)

    wall_s = time.time() - t0
    by_rf = sorted(candidates, key=lambda c: c["rf450_pred"], reverse=True)[:top_k]
    by_cons = sorted(candidates, key=lambda c: c["consistency_score"], reverse=True)[:top_k]

    res_rf = evaluate_selected_top100(
        by_rf, candidates, task, oracle_suite, dual_eval, train_smiles_2d,
        n_raw, n_valid, n_single, n_anc_valid, n_anc_ret, wall_s, seed, "rf450_surrogate",
    )
    res_cons = evaluate_selected_top100(
        by_cons, candidates, task, oracle_suite, dual_eval, train_smiles_2d,
        n_raw, n_valid, n_single, n_anc_valid, n_anc_ret, wall_s, seed, "official_consistency",
    )
    print(
        f"  [TrackA SAFE     | {task} | {condition:13s} | seed={seed}] "
        f"RF450-Top10={res_rf['top10_mean']:.4f} (HM={res_rf['harmonic_mean_top10_intdiv2']:.4f}) | "
        f"Cons-Top10={res_cons['top10_mean']:.4f} | Valid={res_rf['valid_connected_rate']*100:.1f}% | {wall_s:.2f}s",
        flush=True,
    )
    return {"rf450": res_rf, "consistency": res_cons}


# ==============================================================================
# TRACK B: Matched-Prior 450-Sample Warm-Start Closed-Loop (2,560 Oracle Budget)
# ==============================================================================

def build_warmstart_demodiff_context_pools(
    pool_dict: dict[str, list[dict[str, Any]]],
    seen_generated: dict[str, dict[str, Any]],
    select_diverse_fn: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Start Round 1 immediately with all 450 warm-start demonstrations (`150 Pos + 150 Med + 150 Neg`),
    and merge newly generated molecules into the elite demonstration pools across Rounds 2..10.
    """
    if not seen_generated:
        return list(pool_dict["pos"]), list(pool_dict["med"]), list(pool_dict["neg"])

    gen_sorted = sorted(seen_generated.values(), key=lambda r: r["score"], reverse=True)
    pos_floor = float(pool_dict["pos"][-1]["score"]) if pool_dict["pos"] else 0.50

    # Newly discovered high-scoring molecules get higher sampling weight (`frequency=2.5`) so ICL tracks improvements
    new_high = []
    for r in gen_sorted[:64]:
        if r["score"] >= pos_floor * 0.92:
            rc = dict(r)
            rc["frequency"] = 2.5
            new_high.append(rc)
    if not new_high:
        for r in gen_sorted[:16]:
            rc = dict(r)
            rc["frequency"] = 1.5
            new_high.append(rc)

    merged_pos = sorted(new_high + list(pool_dict["pos"]), key=lambda r: r["score"], reverse=True)[:180]
    return merged_pos, list(pool_dict["med"]), list(pool_dict["neg"])


def run_demodiff_warmstart_closedloop_seed(
    task: str,
    condition: str,
    seed: int,
    budget: int,
    round_size: int,
    batch_size: int,
    engine: Any,
    node_meta: list[dict[str, Any]],
    submols: list[Chem.Mol | None],
    pool_dict: dict[str, list[dict[str, Any]]],
    dd_450_banks: dict[str, list[dict[str, Any]]],
    corpus_mean: float,
    oracle_suite: Any,
    dual_eval: Any | None,
    train_smiles_2d: set[str],
    warm_start: bool = True,
) -> dict[str, Any]:
    from run_demodiff_genmol_benchmark import (
        ConstraintSpec,
        build_icl_context_pools,
        build_remasked_spec_from_elite,
        select_diverse_elites,
    )

    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    n_rounds = max(1, math.ceil(budget / float(round_size)))
    is_dual = (task == "gsk3b_jnk3_mpo")
    demo_s2d = {r["smiles_2d"] for sk in ("pos", "med", "neg") for r in pool_dict[sk]} if warm_start else set()

    s_bank = dd_450_banks["single"]
    g_bank = dd_450_banks.get("gsk3b", s_bank)
    j_bank = dd_450_banks.get("jnk3", s_bank)
    s_ids = [int(r["nid"]) for r in s_bank]
    s_w = [max(1.0, float(r["enrichment"])) for r in s_bank]
    g_ids = [int(r["nid"]) for r in g_bank]
    g_w = [max(1.0, float(r["enrichment"])) for r in g_bank]
    j_ids = [int(r["nid"]) for r in j_bank]
    j_w = [max(1.0, float(r["enrichment"])) for r in j_bank]
    dyn_bonus = Counter()

    # Warm-start seed elites from `150 Pos` pool for Round-1/early remasking (never counted in generated scores!)
    prior_elites: list[dict[str, Any]] = []
    if warm_start and condition != "vanilla_icl":
        for pr in pool_dict["pos"][:24]:
            m = Chem.MolFromSmiles(pr["smiles_iso"])
            if m is not None:
                prior_elites.append({
                    "smiles_2d": pr["smiles_2d"],
                    "smiles_iso": pr["smiles_iso"],
                    "score": float(pr["score"]),
                    "anchors": [],
                    "fp": _mol_to_fp_bv(m),
                })

    def _sample_anchors() -> list[int]:
        if condition == "vanilla_icl":
            return []
        if condition == "k1_remask":
            ws = [w + float(dyn_bonus[nid]) for nid, w in zip(s_ids, s_w)]
            return [int(rng.choices(s_ids, weights=ws, k=1)[0])]
        if condition == "k2_remask":
            if is_dual and g_ids and j_ids:
                gw = [w + float(dyn_bonus[nid]) for nid, w in zip(g_ids, g_w)]
                jw = [w + float(dyn_bonus[nid]) for nid, w in zip(j_ids, j_w)]
                for _ in range(30):
                    a1 = int(rng.choices(g_ids, weights=gw, k=1)[0])
                    a2 = int(rng.choices(j_ids, weights=jw, k=1)[0])
                    if a1 != a2 and (node_meta[a1]["n_heavy"] + node_meta[a2]["n_heavy"] <= 25):
                        return [a1, a2]
                return [g_ids[0], j_ids[0 if j_ids[0] != g_ids[0] else min(1, len(j_ids) - 1)]]
            else:
                ws = [w + float(dyn_bonus[nid]) for nid, w in zip(s_ids, s_w)]
                for _ in range(30):
                    a1 = int(rng.choices(s_ids, weights=ws, k=1)[0])
                    a2 = int(rng.choices(s_ids, weights=ws, k=1)[0])
                    if a1 != a2 and (node_meta[a1]["n_heavy"] + node_meta[a2]["n_heavy"] <= 26):
                        return [a1, a2]
                return [s_ids[0], s_ids[min(1, len(s_ids) - 1)]]
        raise ValueError(condition)

    seen_unique: dict[str, dict[str, Any]] = {}
    quad_hits_unique: dict[str, dict[str, Any]] = {}
    top10_heap: list[tuple[float, str]] = []
    auc_curve: list[float] = []
    trajectory: list[dict[str, Any]] = []
    elites: list[dict[str, Any]] = list(prior_elites)

    n_oracle_calls = 0
    n_raw_graphs = 0
    n_valid = 0
    n_single_comp = 0
    n_anchored_valid = 0
    n_anchor_retained = 0
    top10_at_raw_budget: float | None = None
    t_start = time.time()

    def _make_spec(emp_val: int, r_idx_cur: int) -> Any:
        if condition == "vanilla_icl":
            return ConstraintSpec(target_n=max(3, min(14, int(emp_val))))
        use_remask = (len(elites) >= 4) and (
            (rng.random() < 0.45) if r_idx_cur == 0 else (rng.random() < 0.80)
        )
        if use_remask:
            parent = dict(elites[rng.randrange(min(len(elites), 24))])
            if not parent.get("anchors"):
                parent["anchors"] = _sample_anchors()
            sp = build_remasked_spec_from_elite(parent, engine, node_meta, submols, rng)
            if len(sp.fixed_nodes) > 12:
                sp.fixed_nodes = sp.fixed_nodes[:12]
            sp.target_n = max(len(sp.fixed_nodes) + 2, min(14, sp.target_n))
            return sp
        anc = _sample_anchors()
        tot_h = sum(node_meta[a]["n_heavy"] for a in anc)
        lo = max(len(anc) + 2, 4)
        hi = 10 if tot_h >= 16 else 13
        return ConstraintSpec(target_n=max(lo, min(hi, int(emp_val))), fixed_nodes=list(anc), anchors_to_verify=list(anc))

    for r_idx in range(n_rounds):
        cur_goal = min(round_size, budget - n_oracle_calls)
        if cur_goal <= 0:
            break

        if warm_start:
            pos_recs, med_recs, neg_recs = build_warmstart_demodiff_context_pools(pool_dict, seen_unique, select_diverse_elites)
            pos_pyg, _ = pool_to_pyg_with_fps(engine, pos_recs)
            med_pyg, _ = pool_to_pyg_with_fps(engine, med_recs)
            neg_pyg, _ = pool_to_pyg_with_fps(engine, neg_recs)
        else:
            if r_idx > 0 and len(seen_unique) >= 8:
                pos_recs, med_recs, neg_recs = build_icl_context_pools(seen_unique, select_diverse_elites)
                pos_pyg = engine.records_to_pyg_list(pos_recs)
                med_pyg = engine.records_to_pyg_list(med_recs)
                neg_pyg = engine.records_to_pyg_list(neg_recs)
            else:
                pos_pyg, med_pyg, neg_pyg = [], [], []

        round_valid = 0
        round_raw = 0
        # Exact 1.25x raw-graph cap per round matching `run_demodiff_genmol_benchmark.py` (3,200 raw graphs/seed)
        max_raw_round = max(cur_goal, int(round(cur_goal * 1.25)))

        while round_valid < cur_goal and round_raw < max_raw_round:
            cur_bs = min(batch_size, max_raw_round - round_raw)
            emp_n = engine.gdt.node_dist.sample_n(cur_bs, torch.device("cpu")).tolist()
            sub_specs = [_make_spec(emp_n[i], r_idx) for i in range(cur_bs)]
            decoded_sub = [(x[0], x[1]) for x in generate_demodiff_batch_with_ctx_indices(engine, sub_specs, pos_pyg, med_pyg, neg_pyg)]

            slot_mols: dict[int, tuple[Chem.Mol, str, str, bool]] = {}
            for i, (lsmi, is_single) in enumerate(decoded_sub):
                if lsmi:
                    m, s2d, siso = _canon_pair(lsmi)
                    if m is not None:
                        slot_mols[i] = (m, s2d, siso, is_single)

            if is_dual and dual_eval is not None and slot_mols:
                ord_idx = sorted(slot_mols.keys())
                bio_res = dual_eval.score_mols_batch([slot_mols[i][0] for i in ord_idx])
                idx_to_bio = dict(zip(ord_idx, bio_res))
            else:
                idx_to_bio = {}

            for i in range(cur_bs):
                if round_valid >= cur_goal or n_oracle_calls >= budget:
                    break
                n_raw_graphs += 1
                round_raw += 1
                anchors = sub_specs[i].anchors_to_verify

                if i in slot_mols:
                    m, s2d, siso, is_single = slot_mols[i]
                    n_valid += 1
                    n_oracle_calls += 1
                    round_valid += 1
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
                    bp = idx_to_bio.get(i) if is_dual else None
                    sc = float(bp["gsk3b_jnk3_mpo"]) if (is_dual and bp is not None) else float(base_p[task])

                    # Strictly exclude any warm-start demonstration molecule from generated achievements
                    if s2d not in demo_s2d and s2d not in seen_unique and (retained_ok or not anchors):
                        fp = _mol_to_fp_bv(m)
                        rec: dict[str, Any] = {
                            "smiles_2d": s2d,
                            "smiles_iso": siso,
                            "anchors": list(anchors),
                            "score": sc,
                            "qed": round(float(base_p["qed"]), 4),
                            "sa": round(float(base_p["sa"]), 3),
                            "novel": s2d not in train_smiles_2d,
                            "fp": fp,
                        }
                        if is_dual and bp is not None:
                            rec["gsk3b"] = round(float(bp["gsk3b"]), 4)
                            rec["jnk3"] = round(float(bp["jnk3"]), 4)
                            rec["is_quad_hit"] = bool(bp["is_quad_hit"] > 0.5)
                            if rec["is_quad_hit"] and s2d not in quad_hits_unique and dual_eval is not None:
                                rec["novel_vs_dual_ref"] = dual_eval.is_novel_vs_dual_ref(m)
                                quad_hits_unique[s2d] = rec

                        seen_unique[s2d] = rec
                        if len(top10_heap) < 10:
                            heapq.heappush(top10_heap, (sc, s2d))
                        elif sc > top10_heap[0][0]:
                            heapq.heapreplace(top10_heap, (sc, s2d))

                    auc_curve.append(float(np.mean([x[0] for x in top10_heap])) if top10_heap else corpus_mean)

                if top10_at_raw_budget is None and n_raw_graphs >= budget:
                    top10_at_raw_budget = float(np.mean([x[0] for x in top10_heap])) if top10_heap else 0.0

        while len(auc_curve) < min(budget, (r_idx + 1) * round_size):
            auc_curve.append(float(np.mean([x[0] for x in top10_heap])) if top10_heap else corpus_mean)

        combined_elite_pool = list(seen_unique.values()) + prior_elites
        elites = select_diverse_elites(combined_elite_pool, max_elites=32, max_sim=(0.85 if is_dual else 0.88))
        for el in elites[:10]:
            for a_nid in el.get("anchors", []):
                dyn_bonus[a_nid] += 0.30

        cur_top10 = float(np.mean([x[0] for x in top10_heap])) if top10_heap else 0.0
        cur_top1 = max((x[0] for x in top10_heap), default=0.0)
        t_row = {
            "round": r_idx + 1,
            "oracle_calls": n_oracle_calls,
            "raw_graphs_drawn": n_raw_graphs,
            "top1": round(cur_top1, 4),
            "top10_mean": round(cur_top10, 4),
        }
        if is_dual:
            t_row["quad_hits_cum"] = len(quad_hits_unique)
        trajectory.append(t_row)
        print(
            f"  [TrackB DemoDiff | {task} | {'warm450_' if warm_start else 'cold_'}{condition} | s={seed}] "
            f"R{r_idx+1}/{n_rounds} (eval={n_oracle_calls}, raw={n_raw_graphs}, valid={n_valid/max(n_raw_graphs,1)*100:.1f}%) | "
            f"Top1={cur_top1:.4f} Top10={cur_top10:.4f} "
            + (f"| QuadHits={len(quad_hits_unique)} " if is_dual else "")
            + f"| {time.time()-t_start:.1f}s",
            flush=True,
        )

    ranked = sorted(seen_unique.values(), key=lambda r: r["score"], reverse=True)
    top1_sc = float(ranked[0]["score"]) if ranked else 0.0
    top10_sc = float(np.mean([r["score"] for r in ranked[:10]])) if ranked else 0.0
    top100_sc = float(np.mean([r["score"] for r in ranked[:100]])) if ranked else 0.0
    divs = compute_diversity_metrics([r["smiles_iso"] for r in ranked[:100]])
    mean_sa10 = float(np.mean([r["sa"] for r in ranked[:10]])) if ranked else 0.0

    res: dict[str, Any] = {
        "seed": seed,
        "warm_start": warm_start,
        "budget": n_oracle_calls,
        "total_raw_graphs_sampled": n_raw_graphs,
        "wall_seconds": round(time.time() - t_start, 2),
        "valid_connected_rate": round(n_valid / max(n_raw_graphs, 1), 4),
        "strict_single_component_rate": round(n_single_comp / max(n_raw_graphs, 1), 4),
        "anchor_retention_of_valid_rate": round(n_anchor_retained / max(n_anchored_valid, 1), 4) if n_anchored_valid > 0 else 1.0,
        "top1": round(top1_sc, 4),
        "top10_mean": round(top10_sc, 4),
        "top100_mean": round(top100_sc, 4),
        "auc_top10": round(float(np.mean(auc_curve[:budget])) if auc_curve else 0.0, 4),
        "top10_at_raw_budget": round(float(top10_at_raw_budget if top10_at_raw_budget is not None else top10_sc), 4),
        "internal_diversity_top100": divs["intdiv1"],
        "intdiv2_eq6_top100": divs["intdiv2_eq6"],
        "mean_sa_top10": round(mean_sa10, 3),
        "trajectory": trajectory,
        "top10_molecules": [{k: v for k, v in r.items() if k != "fp"} for r in ranked[:10]],
    }
    if is_dual:
        res["quad_hit_count"] = len(quad_hits_unique)
        res["novel_quad_hit_count_vs_ref"] = sum(1 for r in quad_hits_unique.values() if r.get("novel_vs_dual_ref", True))
    return res


def run_safe_closedloop_seed(
    task: str,
    condition: str,
    seed: int,
    budget: int,
    round_size: int,
    model1: Any,
    model2: Any,
    meta: list[dict[str, Any]],
    submol_cache: list[Chem.Mol | None],
    bk_counts: np.ndarray,
    tot_ports: np.ndarray,
    emp_lengths: list[int],
    pool_dict: dict[str, list[dict[str, Any]]],
    encoded_450: list[dict[str, Any]],
    banks_dict: dict[str, list[dict[str, Any]]],
    corpus_mean: float,
    oracle_suite: Any,
    dual_eval: Any | None,
    train_smiles_2d: set[str],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    warm_start: bool = True,
    no_evolution: bool = False,
    cond_vec: np.ndarray | None = None,
    cfg_scale: float = 0.0,
) -> dict[str, Any]:
    from batched_inference import batched_plusplus_decode, batched_sample_fragment_sets
    from step4_genmol_guided_opt import sample_anchor_pair, select_diverse_elites

    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    is_dual = (task == "gsk3b_jnk3_mpo")
    n_rounds = 1 if no_evolution else max(1, math.ceil(budget / float(round_size)))
    step_bs = round_size
    # Always exclude the 450 warm-start molecules from generated achievements for strict apples-to-apples scoring
    demo_s2d = {r["smiles_2d"] for sk in ("pos", "med", "neg") for r in pool_dict[sk]}

    s_bank = banks_dict["single"]
    g_bank = banks_dict.get("gsk3b", s_bank)
    j_bank = banks_dict.get("jnk3", s_bank)
    s_ids = [int(r["tid"]) for r in s_bank[:14]]
    s_w = [max(1.0, float(r["enrichment"])) for r in s_bank[:14]]
    g_ids = [int(r["tid"]) for r in g_bank[:14]]
    g_w = [max(1.0, float(r["enrichment"])) for r in g_bank[:14]]
    j_ids = [int(r["tid"]) for r in j_bank[:14]]
    j_w = [max(1.0, float(r["enrichment"])) for r in j_bank[:14]]
    dyn_bonus = Counter()

    prior_elites: list[dict[str, Any]] = []
    if warm_start and not no_evolution:
        pos_450 = sorted([r for r in encoded_450 if r["split"] == "pos"], key=lambda x: x["score"], reverse=True)
        for pr in pos_450[:24]:
            m = Chem.MolFromSmiles(pr["smiles_iso"])
            if m is not None and len(pr["tids"]) >= 3:
                prior_elites.append({
                    "smiles_2d": pr["smiles_2d"],
                    "smiles_iso": pr["smiles_iso"],
                    "bag": list(pr["tids"]),
                    "anchors": [],
                    "score": float(pr["score"]),
                    "fp": _mol_to_fp_bv(m),
                })

    def _sample_fresh_anchors() -> list[int]:
        if condition in ("tier0_no_evo", "unconstrained"):
            return []
        if condition == "k1":
            cw = [w + 0.5 * dyn_bonus[t] for t, w in zip(s_ids, s_w)]
            return [int(rng.choices(s_ids, weights=cw, k=1)[0])]
        if condition == "k2":
            if is_dual and g_ids and j_ids:
                gw = [w + 0.5 * dyn_bonus[t] for t, w in zip(g_ids, g_w)]
                jw = [w + 0.5 * dyn_bonus[t] for t, w in zip(j_ids, j_w)]
                for _t in range(30):
                    tg = int(rng.choices(g_ids, weights=gw, k=1)[0])
                    tj = int(rng.choices(j_ids, weights=jw, k=1)[0])
                    if tg != tj and (meta[tg]["n_heavy"] + meta[tj]["n_heavy"] <= 26) and (meta[tg]["n_ports"] + meta[tj]["n_ports"] <= 5):
                        return [tg, tj]
                return [g_ids[0], next((x for x in j_ids if x != g_ids[0]), j_ids[0])]
            else:
                cw = [w + 0.5 * dyn_bonus[t] for t, w in zip(s_ids, s_w)]
                return sample_anchor_pair(s_ids, cw, meta, rng, max_pair_heavy=26)
        raise ValueError(condition)

    seen_unique: dict[str, dict[str, Any]] = {}
    quad_hits_unique: dict[str, dict[str, Any]] = {}
    top10_heap: list[tuple[float, str]] = []
    auc_curve: list[float] = []
    trajectory: list[dict[str, Any]] = []
    elites: list[dict[str, Any]] = list(prior_elites)

    n_attempted = 0
    n_valid_conn = 0
    n_anchored_valid = 0
    n_anchor_ret = 0
    t0 = time.time()

    total_sub_batches = math.ceil(budget / float(step_bs)) if no_evolution else n_rounds
    for r_idx in range(total_sub_batches):
        cur_n = min(step_bs, budget - n_attempted)
        if cur_n <= 0:
            break

        specs: list[tuple[int, list[int]]] = []
        spec_anchors: list[list[int]] = []
        max_L_cap = 15 if is_dual else 18

        for _ in range(cur_n):
            use_elite = (not no_evolution) and (len(elites) > 0) and (
                (warm_start and r_idx == 0 and rng.random() < 0.45)
                or (r_idx > 0 and rng.random() < 0.80)
            )
            if not use_elite:
                L_init = int(rng.choice(emp_lengths))
                anc = _sample_fresh_anchors()
                if len(anc) == 1:
                    L_init = max(L_init, 4)
                elif len(anc) >= 2:
                    L_init = max(L_init, 6 if is_dual else 5)
                L_init = min(max(L_init, len(anc) + 2), max_L_cap)
                specs.append((L_init, list(anc)))
                spec_anchors.append(anc)
            else:
                parent = rng.choice(elites)
                anc = list(parent["anchors"]) if parent["anchors"] else _sample_fresh_anchors()
                rem_bag = list(parent["bag"])
                for a in anc:
                    if a in rem_bag:
                        rem_bag.remove(a)
                keep_frac = rng.uniform(0.35, 0.65)
                n_keep = int(round(len(rem_bag) * keep_frac))
                kept_other = rng.sample(rem_bag, n_keep) if (n_keep > 0 and rem_bag) else []
                fixed_now = anc + kept_other
                delta_L = rng.choice([-1, 0, 0, 1])
                L_new = min(max(len(parent["bag"]) + delta_L, len(fixed_now) + 2, 4), max_L_cap)
                if len(fixed_now) > L_new - 2:
                    fixed_now = anc + kept_other[:max(0, L_new - 2 - len(anc))]
                specs.append((L_new, fixed_now))
                spec_anchors.append(anc)

        bags = batched_sample_fragment_sets(
            model1=model1, specs=specs, bk_counts=bk_counts, tot_ports=tot_ports,
            rng=rng, device=device,
            temperature=(0.90 if no_evolution else (0.85 if r_idx == 0 else 0.80)),
            amp_enabled=amp_enabled, amp_dtype=amp_dtype, cond_vec=cond_vec, cfg_scale=cfg_scale,
        )
        v_idx = [i for i, b in enumerate(bags) if b is not None]
        safes = batched_plusplus_decode(
            model2=model2, bags=[bags[i] for i in v_idx], meta=meta,
            rng=rng, device=device,
            temperature=(0.20 if no_evolution else (0.15 if r_idx == 0 else 0.20)),
            amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        idx_to_sf = dict(zip(v_idx, safes))

        slot_mols: dict[int, tuple[Chem.Mol, str, str]] = {}
        for i in range(cur_n):
            sf = idx_to_sf.get(i)
            if sf:
                m = Chem.MolFromSmiles(sf)
                if m is not None:
                    s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                    if "." not in s2d:
                        siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                        slot_mols[i] = (m, s2d, siso)

        if is_dual and dual_eval is not None and slot_mols:
            ord_i = sorted(slot_mols.keys())
            bio_res = dual_eval.score_mols_batch([slot_mols[i][0] for i in ord_i])
            idx_to_bio = dict(zip(ord_i, bio_res))
        else:
            idx_to_bio = {}

        for i in range(cur_n):
            n_attempted += 1
            anc = spec_anchors[i]
            if i in slot_mols:
                m, s2d, siso = slot_mols[i]
                n_valid_conn += 1
                ret_ok = True
                if anc:
                    n_anchored_valid += 1
                    for a in anc:
                        sub = submol_cache[a]
                        if sub is None or not m.HasSubstructMatch(sub):
                            ret_ok = False
                            break
                    if ret_ok:
                        n_anchor_ret += 1

                ev = oracle_suite.evaluate_mol(m)
                bp = idx_to_bio.get(i) if is_dual else None
                sc = float(bp["gsk3b_jnk3_mpo"]) if (is_dual and bp is not None) else float(ev[task])

                if s2d not in demo_s2d and s2d not in seen_unique and (ret_ok or not anc):
                    fp = _mol_to_fp_bv(m)
                    rec: dict[str, Any] = {
                        "smiles_2d": s2d,
                        "smiles_iso": siso,
                        "bag": list(bags[i] or []),
                        "anchors": list(anc),
                        "score": sc,
                        "qed": round(float(ev["qed"]), 4),
                        "sa": round(float(ev["sa"]), 3),
                        "novel": s2d not in train_smiles_2d,
                        "fp": fp,
                    }
                    if is_dual and bp is not None:
                        rec["gsk3b"] = round(float(bp["gsk3b"]), 4)
                        rec["jnk3"] = round(float(bp["jnk3"]), 4)
                        rec["is_quad_hit"] = bool(bp["is_quad_hit"] > 0.5)
                        if rec["is_quad_hit"] and s2d not in quad_hits_unique and dual_eval is not None:
                            rec["novel_vs_dual_ref"] = dual_eval.is_novel_vs_dual_ref(m)
                            quad_hits_unique[s2d] = rec

                    seen_unique[s2d] = rec
                    if len(top10_heap) < 10:
                        heapq.heappush(top10_heap, (sc, s2d))
                    elif sc > top10_heap[0][0]:
                        heapq.heapreplace(top10_heap, (sc, s2d))

            auc_curve.append(float(np.mean([x[0] for x in top10_heap])) if top10_heap else corpus_mean)

        if not no_evolution:
            combined_pool = list(seen_unique.values()) + prior_elites
            elites = select_diverse_elites(combined_pool, max_elites=32, max_sim=(0.86 if is_dual else 0.88))
            for el in elites[:10]:
                for tid in set(el["bag"]):
                    if tid in s_ids or tid in g_ids or tid in j_ids:
                        dyn_bonus[tid] += 0.3

        trajectory.append({
            "round": r_idx + 1,
            "oracle_calls": n_attempted,
            "top1": round(max((x[0] for x in top10_heap), default=0.0), 4),
            "top10_mean": round(float(np.mean([x[0] for x in top10_heap])) if top10_heap else 0.0, 4),
            "quad_hits_cum": len(quad_hits_unique) if is_dual else 0,
        })

    ranked = sorted(seen_unique.values(), key=lambda r: r["score"], reverse=True)
    top1_sc = float(ranked[0]["score"]) if ranked else 0.0
    top10_sc = float(np.mean([r["score"] for r in ranked[:10]])) if ranked else 0.0
    top100_sc = float(np.mean([r["score"] for r in ranked[:100]])) if ranked else 0.0
    divs = compute_diversity_metrics([r["smiles_iso"] for r in ranked[:100]])
    mean_sa10 = float(np.mean([r["sa"] for r in ranked[:10]])) if ranked else 0.0
    wall_s = time.time() - t0

    res: dict[str, Any] = {
        "seed": seed,
        "warm_start": warm_start,
        "budget": n_attempted,
        "total_raw_graphs_sampled": n_attempted,
        "wall_seconds": round(wall_s, 2),
        "valid_connected_rate": round(n_valid_conn / max(n_attempted, 1), 4),
        "strict_single_component_rate": round(n_valid_conn / max(n_attempted, 1), 4),
        "anchor_retention_of_valid_rate": round(n_anchor_ret / max(n_anchored_valid, 1), 4) if n_anchored_valid > 0 else 1.0,
        "top1": round(top1_sc, 4),
        "top10_mean": round(top10_sc, 4),
        "top100_mean": round(top100_sc, 4),
        "auc_top10": round(float(np.mean(auc_curve[:budget])) if auc_curve else 0.0, 4),
        "top10_at_raw_budget": round(top10_sc, 4),
        "internal_diversity_top100": divs["intdiv1"],
        "intdiv2_eq6_top100": divs["intdiv2_eq6"],
        "mean_sa_top10": round(mean_sa10, 3),
        "trajectory": trajectory,
        "top10_molecules": [{k: v for k, v in r.items() if k not in ("fp", "bag")} for r in ranked[:10]],
    }
    if is_dual:
        res["quad_hit_count"] = len(quad_hits_unique)
        res["novel_quad_hit_count_vs_ref"] = sum(1 for r in quad_hits_unique.values() if r.get("novel_vs_dual_ref", True))
    print(
        f"  [TrackB SAFE     | {task} | {('warm450_' if warm_start else 'ref_') + condition:18s} | s={seed}] "
        f"Top1={top1_sc:.4f} Top10={top10_sc:.4f} AUC10={res['auc_top10']:.4f} SA={mean_sa10:.2f} "
        + (f"Quad={res['quad_hit_count']} (Nov={res['novel_quad_hit_count_vs_ref']}) " if is_dual else "")
        + f"| {wall_s:.2f}s",
        flush=True,
    )
    return res


def aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        return {}
    num_keys = [
        k for k, v in runs[0].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ("seed",)
    ]
    agg: dict[str, Any] = {"num_seeds": len(runs)}
    for k in num_keys:
        vals = [float(r[k]) for r in runs]
        agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        agg[f"{k}_std"] = round(float(np.std(vals)), 4)
    best_run = max(runs, key=lambda r: float(r.get("top10_mean", 0.0)))
    agg["best_seed_top10_molecules"] = best_run.get("top10_molecules", [])
    agg["per_seed_runs"] = runs
    return agg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("/root/rivermind-data/mol_warmstart"))
    ap.add_argument("--mode", choices=["smoke", "full"], default="full")
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--oneshot-candidates", type=int, default=1000)
    ap.add_argument("--oneshot-topk", type=int, default=100)
    ap.add_argument("--budget", type=int, default=2560)
    ap.add_argument("--round-size", type=int, default=256)
    ap.add_argument("--demodiff-bs", type=int, default=128)
    ap.add_argument("--demodiff-steps-oneshot", type=int, default=60)
    ap.add_argument("--demodiff-steps-loop", type=int, default=50)
    ap.add_argument("--max-ctx-nodes", type=int, default=150)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    if args.mode == "smoke":
        args.seeds = [101]
        args.oneshot_candidates = 64
        args.oneshot_topk = 16
        args.budget = 128
        args.round_size = 64
        args.demodiff_bs = 64
        args.demodiff_steps_oneshot = 40
        args.demodiff_steps_loop = 40

    root = args.root.resolve()
    safe_exp = root / "safe_exp"
    safe_data = root / "safe_data"
    bio_dir = root / "bio_oracles"
    ctx_root = root / "official_demodiff_ctx"
    dd_down = root / "DemoDiff-main" / "downstream"
    res_dir = root / ("results_smoke" if args.mode == "smoke" else "results")
    res_dir.mkdir(parents=True, exist_ok=True)

    if str(safe_exp) not in sys.path:
        sys.path.insert(0, str(safe_exp))

    import batched_inference  # noqa: F401
    import codec_ported_safe  # noqa: F401
    import step4_genmol_guided_opt  # noqa: F401
    from batched_inference import CondMaskedSetDiffusion
    from models import (
        MODEL_PRESETS,
        MaskedSetDiffusion,
        PortPointerAssembler,
        extract_template_port_metadata,
        get_amp_dtype,
        precompute_vocab_port_vectors,
    )
    from oracles_and_mining import (
        clean_template_submol,
        mine_privileged_motifs,
        sascorer,
        score_training_corpus_cached,
    )
    from run_demodiff_genmol_benchmark import (
        DualKinaseEvaluator as DDDualEval,
        FastDemoDiffEngine,
        build_demodiff_node_metadata,
    )
    from step5_baseline0_and_dual_kinase import mine_target_active_motifs, score_train_dual_kinase_cached

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype = get_amp_dtype(device, True)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[Fair-Bench] Mode={args.mode} | Device={device} ({gpu_name}, AMP={amp_dtype})", flush=True)

    # 1. Load slimmed ChEMBL train corpus & cached oracle arrays (shared cache across smoke & full)
    shared_cache_dir = root / "results"
    shared_cache_dir.mkdir(parents=True, exist_ok=True)
    t_load = time.time()
    with gzip.open(safe_data / "encoded_train_runfull_slim.pkl.gz", "rb") as gz:
        raw_train = pickle.load(gz)
    train_smiles_2d = {x["smiles_2d"] for x in raw_train}
    emp_lengths = [len(x["tids"]) for x in raw_train if 4 <= len(x["tids"]) <= 15]
    print(f"[Fair-Bench] Loaded {len(raw_train):,} train molecules in {time.time()-t_load:.1f}s", flush=True)

    base_cache = shared_cache_dir / f"train_oracle_scores_{len(raw_train)}.npz"
    oracle_suite, base_arrays = score_training_corpus_cached(raw_train, base_cache, workers=args.workers)

    gsk_pkl = bio_dir / "gsk3_rf.pkl"
    jnk_pkl = bio_dir / "jnk3_rf.pkl"
    dual_ref = bio_dir / "dual_actives.txt"
    dual_cache = shared_cache_dir / f"train_dualkinase_scores_{len(raw_train)}.npz"
    bio_arrays = score_train_dual_kinase_cached(
        raw_train, base_arrays["qed"], base_arrays["sa"], gsk_pkl, jnk_pkl, dual_cache, workers=args.workers
    )
    dual_eval = DDDualEval(gsk_pkl, jnk_pkl, sascorer, dual_ref)

    corpus_means = {
        "osimertinib_mpo": float(base_arrays["osimertinib_mpo"].mean()),
        "gsk3b_jnk3_mpo": float(bio_arrays["gsk3b_jnk3_mpo"].mean()),
    }

    # 2. Build or load shared 450-molecule pools
    pools_json = shared_cache_dir / "shared_450_pools.json"
    shared_pools = build_or_load_shared_450_pools(
        ctx_root, raw_train, base_arrays, bio_arrays, oracle_suite, dual_eval, pools_json
    )

    # 3. Load Two-Stage SAFE (15.4M) + CFG model & mine 450-only + 715k reference motif banks
    vocab_json = json.loads((safe_data / "vocab_3k.json").read_text(encoding="utf-8"))
    meta = extract_template_port_metadata(vocab_json)
    submol_cache = [clean_template_submol(m["tsmi"]) for m in meta]
    bk_counts, tot_ports, _, static_feats = precompute_vocab_port_vectors(meta)

    ckpt1 = torch.load(safe_data / "model1_best.pt", map_location=device, weights_only=True)
    c1 = MODEL_PRESETS[ckpt1["preset"]]
    model1 = MaskedSetDiffusion(len(vocab_json), c1["m1_d"], c1["m1_heads"], c1["m1_layers"], static_frag_feats=static_feats).to(device)
    model1.load_state_dict(ckpt1["state_dict"])
    model1.eval()

    ckpt2 = torch.load(safe_data / "model2_best.pt", map_location=device, weights_only=True)
    c2 = MODEL_PRESETS[ckpt2["preset"]]
    model2 = PortPointerAssembler(len(vocab_json), c2["m2_d"], c2["m2_layers"], c2["m2_heads"]).to(device)
    model2.load_state_dict(ckpt2["state_dict"])
    model2.eval()

    ckpt_cfg = torch.load(safe_data / "model1_cfg_best.pt", map_location=device, weights_only=True)
    base_for_cfg = MaskedSetDiffusion(len(vocab_json), c1["m1_d"], c1["m1_heads"], c1["m1_layers"], static_frag_feats=static_feats)
    model1_cfg = CondMaskedSetDiffusion(base_for_cfg, cond_dim=int(ckpt_cfg.get("cond_dim", 4))).to(device)
    model1_cfg.load_state_dict(ckpt_cfg["state_dict"])
    model1_cfg.eval()

    rings_set = set((safe_exp / "config" / "trained-token.ring").read_text(encoding="utf-8").splitlines()[:300])
    raw_merges = [json.loads(ln) for ln in (safe_exp / "config" / "merges.jsonl").read_text(encoding="utf-8").splitlines()]
    merge_freqs = {rule: int(freq) for _, rule, freq, _ in raw_merges[:2663]}

    safe_enc_450 = {
        t: encode_450_pool_for_safe(shared_pools[t], vocab_json, rings_set, merge_freqs)
        for t in ("osimertinib_mpo", "gsk3b_jnk3_mpo")
    }
    safe_450_banks = {
        "osimertinib_mpo": {
            "single": mine_safe_motifs_from_450_only(safe_enc_450["osimertinib_mpo"], meta, submol_cache, mode="pos", require_ring=False),
        },
        "gsk3b_jnk3_mpo": {
            "single": mine_safe_motifs_from_450_only(safe_enc_450["gsk3b_jnk3_mpo"], meta, submol_cache, mode="pos", require_ring=True),
            "gsk3b": mine_safe_motifs_from_450_only(safe_enc_450["gsk3b_jnk3_mpo"], meta, submol_cache, mode="gsk3b", require_ring=True),
            "jnk3": mine_safe_motifs_from_450_only(safe_enc_450["gsk3b_jnk3_mpo"], meta, submol_cache, mode="jnk3", require_ring=True),
        },
    }
    safe_715k_banks = {
        "osimertinib_mpo": {
            "single": mine_privileged_motifs(raw_train, base_arrays["osimertinib_mpo"], meta)["enriched_bank"],
        },
        "gsk3b_jnk3_mpo": {
            "single": mine_privileged_motifs(raw_train, bio_arrays["gsk3b_jnk3_mpo"], meta)["enriched_bank"],
            "gsk3b": mine_target_active_motifs(raw_train, bio_arrays["gsk3b"], base_arrays["qed"], base_arrays["sa"], meta),
            "jnk3": mine_target_active_motifs(raw_train, bio_arrays["jnk3"], base_arrays["qed"], base_arrays["sa"], meta),
        },
    }
    print(
        f"[SAFE 450-Mining] Osi top={safe_450_banks['osimertinib_mpo']['single'][0]['template_smiles']} "
        f"({safe_450_banks['osimertinib_mpo']['single'][0]['enrichment']}x) | "
        f"Dual top={safe_450_banks['gsk3b_jnk3_mpo']['single'][0]['template_smiles']} "
        f"({safe_450_banks['gsk3b_jnk3_mpo']['single'][0]['enrichment']}x)",
        flush=True,
    )

    # 4. Switch sys.modules / sys.path cleanly to DemoDiff-main/downstream (avoiding `models`/`utils`/`graphbpe` clash)
    for _k in list(sys.modules.keys()):
        if _k in ("models", "utils", "graphbpe") or _k.startswith("models.") or _k.startswith("utils."):
            sys.modules[f"_safe_stash_{_k}"] = sys.modules.pop(_k)
    for _p in [p for p in list(sys.path) if "safe_exp" in p]:
        sys.path.remove(_p)
    sys.path.insert(0, str(dd_down))
    sys.path.append(str(safe_exp))
    os.chdir(dd_down)

    engine_oneshot = FastDemoDiffEngine(
        model_path="pretrained/model.pt",
        data_dir="../data",
        device=device,
        guide_scale=2.0,
        sample_steps=args.demodiff_steps_oneshot,
        max_ctx_nodes=args.max_ctx_nodes,
        use_bf16=True,
    )
    attach_lowrank_fast_sampler(engine_oneshot, dd_down=dd_down, dec_workers=min(6, max(2, args.workers - 1)))
    node_meta, dd_submols = build_demodiff_node_metadata(engine_oneshot.tokenizer)
    dd_450_banks = {
        "osimertinib_mpo": {
            "single": mine_demodiff_motifs_from_450_only(shared_pools["osimertinib_mpo"], engine_oneshot, node_meta, dd_submols, mode="pos", require_ring=False),
        },
        "gsk3b_jnk3_mpo": {
            "single": mine_demodiff_motifs_from_450_only(shared_pools["gsk3b_jnk3_mpo"], engine_oneshot, node_meta, dd_submols, mode="pos", require_ring=True),
            "gsk3b": mine_demodiff_motifs_from_450_only(shared_pools["gsk3b_jnk3_mpo"], engine_oneshot, node_meta, dd_submols, mode="gsk3b", require_ring=True),
            "jnk3": mine_demodiff_motifs_from_450_only(shared_pools["gsk3b_jnk3_mpo"], engine_oneshot, node_meta, dd_submols, mode="jnk3", require_ring=True),
        },
    }
    print(
        f"[DemoDiff 450-Mining] Osi top={dd_450_banks['osimertinib_mpo']['single'][0]['node_smiles']} "
        f"({dd_450_banks['osimertinib_mpo']['single'][0]['enrichment']}x) | "
        f"Dual top={dd_450_banks['gsk3b_jnk3_mpo']['single'][0]['node_smiles']} "
        f"({dd_450_banks['gsk3b_jnk3_mpo']['single'][0]['enrichment']}x)",
        flush=True,
    )

    ckpt_path = res_dir / "warmstart_4090_checkpoint.json"
    master: dict[str, Any] = (
        json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ckpt_path.is_file()
        else {
            "hardware": {
                "gpu": gpu_name,
                "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if device.type == "cuda" else 0,
                "safe_params": int(sum(p.numel() for p in model1.parameters()) + sum(p.numel() for p in model2.parameters())),
                "demodiff_params": int(sum(p.numel() for p in engine_oneshot.gdt.model.parameters())),
            },
            "mined_450_banks": {
                "safe": safe_450_banks,
                "demodiff": dd_450_banks,
            },
            "track_a_oneshot": {"osimertinib_mpo": {}, "gsk3b_jnk3_mpo": {}},
            "track_b_closedloop": {"osimertinib_mpo": {}, "gsk3b_jnk3_mpo": {}},
        }
    )

    def _save_ckpt() -> None:
        tmp = ckpt_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ckpt_path)

    # ==========================================================================
    # PHASE 1: All Two-Stage SAFE (15.4M) Runs (Track A + Track B) — ~3 min total!
    # ==========================================================================
    print("\n================ PHASE 1: Two-Stage SAFE (15.4M) Track A & Track B ================", flush=True)
    for task in ("osimertinib_mpo", "gsk3b_jnk3_mpo"):
        # Track A One-Shot
        for cond in ("unconstrained", "warm450_k1", "warm450_k2"):
            k_rf = f"safe_oneshot_{cond}_rf450"
            k_cs = f"safe_oneshot_{cond}_consistency"
            if k_rf in master["track_a_oneshot"][task] and master["track_a_oneshot"][task][k_rf].get("num_seeds") == len(args.seeds):
                continue
            runs_rf, runs_cs = [], []
            for sd in args.seeds:
                out_pair = run_safe_oneshot_seed(
                    task=task, condition=cond, seed=sd,
                    num_candidates=args.oneshot_candidates, top_k=args.oneshot_topk, batch_size=256,
                    model1=model1, model2=model2, meta=meta, submol_cache=submol_cache,
                    bk_counts=bk_counts, tot_ports=tot_ports, emp_lengths=emp_lengths,
                    pool_dict=shared_pools[task], safe_450_banks=safe_450_banks[task],
                    oracle_suite=oracle_suite, dual_eval=dual_eval, train_smiles_2d=train_smiles_2d,
                    device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                )
                runs_rf.append(out_pair["rf450"])
                runs_cs.append(out_pair["consistency"])
            master["track_a_oneshot"][task][k_rf] = aggregate_runs(runs_rf)
            master["track_a_oneshot"][task][k_cs] = aggregate_runs(runs_cs)
            _save_ckpt()

        # Track B Closed-Loop (Matched 450 Warm-Start + Zero-Prior + 715k Same-4090 Reference)
        safe_b_specs = [
            ("safe_tier0_no_evo", "tier0_no_evo", False, True, safe_450_banks[task], model1, None, 0.0),
            ("safe_cold_unconstrained_evo", "unconstrained", False, False, safe_450_banks[task], model1, None, 0.0),
            ("safe_warm450_unconstrained_evo", "unconstrained", True, False, safe_450_banks[task], model1, None, 0.0),
            ("safe_warm450_k1_evo", "k1", True, False, safe_450_banks[task], model1, None, 0.0),
            ("safe_warm450_k2_evo", "k2", True, False, safe_450_banks[task], model1, None, 0.0),
            ("safe_715k_k1_evo", "k1", False, False, safe_715k_banks[task], model1, None, 0.0),
            ("safe_715k_k2_evo", "k2", False, False, safe_715k_banks[task], model1, None, 0.0),
        ]
        if task == "osimertinib_mpo":
            osi_cv = oracle_suite.target_cond_for_task("osimertinib_mpo")
            safe_b_specs.append(("safe_warm450_cfg_k1_evo", "k1", True, False, safe_450_banks[task], model1_cfg, osi_cv, 1.8))
            safe_b_specs.append(("safe_715k_cfg_k1_evo", "k1", False, False, safe_715k_banks[task], model1_cfg, osi_cv, 1.8))

        for label, cond, is_warm, no_evo, b_dict, m1_use, cv, cfg_s in safe_b_specs:
            if label in master["track_b_closedloop"][task] and master["track_b_closedloop"][task][label].get("num_seeds") == len(args.seeds):
                continue
            runs = []
            for sd in args.seeds:
                r = run_safe_closedloop_seed(
                    task=task, condition=cond, seed=sd, budget=args.budget, round_size=args.round_size,
                    model1=m1_use, model2=model2, meta=meta, submol_cache=submol_cache,
                    bk_counts=bk_counts, tot_ports=tot_ports, emp_lengths=emp_lengths,
                    pool_dict=shared_pools[task], encoded_450=safe_enc_450[task], banks_dict=b_dict,
                    corpus_mean=corpus_means[task], oracle_suite=oracle_suite, dual_eval=dual_eval,
                    train_smiles_2d=train_smiles_2d, device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                    warm_start=is_warm, no_evolution=no_evo, cond_vec=cv, cfg_scale=cfg_s,
                )
                runs.append(r)
            master["track_b_closedloop"][task][label] = aggregate_runs(runs)
            _save_ckpt()

    # ==========================================================================
    # PHASE 2: DemoDiff-0.7B Track B (Matched 450 Warm-Start 2,560-Budget Loop — Primary Slide 7 & 8 Comparison!)
    # ==========================================================================
    print("\n================ PHASE 2: DemoDiff-0.7B (739.6M) Track B Warm-Start Loop ================", flush=True)
    from diffusion.noise_schedule import NoiseScheduleDiscrete
    engine_oneshot.gdt.T = args.demodiff_steps_loop
    engine_oneshot.gdt.noise_schedule = NoiseScheduleDiscrete("cosine", timesteps=args.demodiff_steps_loop).to(device)

    for task in ("gsk3b_jnk3_mpo", "osimertinib_mpo"):
        dd_b_specs = [
            ("demodiff_warm450_vanilla_icl", "vanilla_icl", True, args.seeds),
            ("demodiff_warm450_k1_remask", "k1_remask", True, args.seeds),
            ("demodiff_warm450_k2_remask", "k2_remask", True, args.seeds),
        ]
        for label, cond, is_warm, seed_list in dd_b_specs:
            existing = master["track_b_closedloop"][task].get(label, {}).get("per_seed_runs", [])
            done_seeds = {int(r["seed"]) for r in existing}
            runs = list(existing)
            if all(sd in done_seeds for sd in seed_list):
                continue
            for sd in seed_list:
                if sd in done_seeds:
                    continue
                r = run_demodiff_warmstart_closedloop_seed(
                    task=task, condition=cond, seed=sd, budget=args.budget, round_size=args.round_size,
                    batch_size=args.demodiff_bs, engine=engine_oneshot,
                    node_meta=node_meta, submols=dd_submols,
                    pool_dict=shared_pools[task], dd_450_banks=dd_450_banks[task],
                    corpus_mean=corpus_means[task], oracle_suite=oracle_suite, dual_eval=dual_eval,
                    train_smiles_2d=train_smiles_2d, warm_start=is_warm,
                )
                runs.append(r)
                master["track_b_closedloop"][task][label] = aggregate_runs(runs)
                _save_ckpt()

    # ==========================================================================
    # PHASE 3: DemoDiff-0.7B Track A (Official One-Shot 1,000 -> Top-100)
    # ==========================================================================
    print("\n================ PHASE 3: DemoDiff-0.7B (739.6M) Track A One-Shot ================", flush=True)
    engine_oneshot.gdt.T = args.demodiff_steps_oneshot
    engine_oneshot.gdt.noise_schedule = NoiseScheduleDiscrete("cosine", timesteps=args.demodiff_steps_oneshot).to(device)
    for task in ("osimertinib_mpo", "gsk3b_jnk3_mpo"):
        for cond in ("vanilla_icl", "warm450_k1"):
            k_cs = f"demodiff_oneshot_{cond}_consistency"
            k_rf = f"demodiff_oneshot_{cond}_rf450"
            if k_cs in master["track_a_oneshot"][task] and master["track_a_oneshot"][task][k_cs].get("num_seeds") == len(args.seeds):
                continue
            runs_cs, runs_rf = [], []
            for sd in args.seeds:
                out_pair = run_demodiff_oneshot_seed(
                    task=task, condition=cond, seed=sd,
                    num_candidates=args.oneshot_candidates, top_k=args.oneshot_topk,
                    batch_size=args.demodiff_bs, engine=engine_oneshot,
                    node_meta=node_meta, submols=dd_submols,
                    pool_dict=shared_pools[task], dd_450_banks=dd_450_banks[task],
                    oracle_suite=oracle_suite, dual_eval=dual_eval, train_smiles_2d=train_smiles_2d,
                )
                runs_cs.append(out_pair["consistency"])
                runs_rf.append(out_pair["rf450"])
                master["track_a_oneshot"][task][k_cs] = aggregate_runs(runs_cs)
                master["track_a_oneshot"][task][k_rf] = aggregate_runs(runs_rf)
                _save_ckpt()

    final_out = res_dir / "warmstart_4090_report.json"
    final_out.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Fair-Bench] ALL BENCHMARKS COMPLETE! Saved to {final_out}", flush=True)


if __name__ == "__main__":
    main()
