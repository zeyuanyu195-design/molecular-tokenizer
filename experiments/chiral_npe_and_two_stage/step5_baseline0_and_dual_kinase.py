"""Step 5: Tier-0 Pure De Novo Baseline (No Evolution) & Sparse Dual-Kinase Benchmark (`GSK3B + JNK3 + QED + SA`).

Directly addresses two key diagnostic questions:
1. Tier-0 Baseline (`pure_denovo_no_evo`): Evaluates `2,560` pure de novo sampled molecules WITHOUT
   fragment-remasking evolution across `qed`, `plogp_drug`, `osimertinib_mpo`, and `gsk3b_jnk3_mpo`,
   cleanly separating the gain of (a) Fragment-Remasking Evolution vs (b) Privileged Motif Mining & Pairing.
2. Sparse Dual-Target Benchmark (`gsk3b_jnk3_mpo`, Jin et al. ICML 2020 RationaleRL / PMO):
   Simultaneously optimizes `GSK3B >= 0.5`, `JNK3 >= 0.5`, `QED >= 0.6`, and `SA <= 4.0`.
   Tests `cross_target_pair_k2`: placing 1 `GSK3B`-enriched motif + 1 `JNK3`-enriched motif together
   into the unordered set (`MaskedSetDiffusion` + `++1` Pointer SAFE) with zero positional encoding.
"""
from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import multiprocessing as mp
import pickle
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, QED

from batched_inference import (
    batched_plusplus_decode,
    batched_sample_fragment_sets,
)
from models import (
    MODEL_PRESETS,
    MaskedSetDiffusion,
    PortPointerAssembler,
    extract_template_port_metadata,
    get_amp_dtype,
    precompute_vocab_port_vectors,
    resolve_device,
)
from oracles_and_mining import (
    PropertyOracleSuite,
    clean_template_submol,
    compute_internal_diversity,
    mine_privileged_motifs,
    sascorer,
    score_training_corpus_cached,
)
from step4_genmol_guided_opt import (
    aggregate_seed_runs,
    select_diverse_elites,
)

RDLogger.DisableLog("rdApp.*")

_W_GSK_CLF = None
_W_JNK_CLF = None


def _init_bio_worker(gsk_pkl: str, jnk_pkl: str):
    global _W_GSK_CLF, _W_JNK_CLF
    with open(gsk_pkl, "rb") as f:
        _W_GSK_CLF = pickle.load(f)
    with open(jnk_pkl, "rb") as f:
        _W_JNK_CLF = pickle.load(f)
    _W_GSK_CLF.n_jobs = 1
    _W_JNK_CLF.n_jobs = 1


def _score_bio_batch(smiles_chunk: list[str]) -> np.ndarray:
    """Batch-predict `(gsk3b, jnk3)` probabilities on a chunk of SMILES."""
    n = len(smiles_chunk)
    fps = np.zeros((n, 2048), dtype=np.uint8)
    valid_mask = np.zeros(n, dtype=bool)
    for i, smi in enumerate(smiles_chunk):
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
            DataStructs.ConvertToNumpyArray(bv, fps[i])
            valid_mask[i] = True
    out = np.zeros((n, 2), dtype=np.float32)
    if valid_mask.any():
        X = fps[valid_mask]
        out[valid_mask, 0] = _W_GSK_CLF.predict_proba(X)[:, 1].astype(np.float32)
        out[valid_mask, 1] = _W_JNK_CLF.predict_proba(X)[:, 1].astype(np.float32)
    return out


def compute_dual_mpo_score(gsk: float, jnk: float, qed_v: float, sa_v: float) -> float:
    """Continuous `[0, 1]` quadruple-objective score rewarding balanced dual-kinase potency + QED>=0.6 + SA<=4."""
    g_qed = min(1.0, max(0.0, qed_v / 0.6))
    g_sa = min(1.0, max(0.0, (6.0 - sa_v) / 2.0))
    return float(math.sqrt(max(0.0, gsk) * max(0.0, jnk)) * g_qed * g_sa)


def is_quadruple_hit(gsk: float, jnk: float, qed_v: float, sa_v: float) -> bool:
    """Exact Jin et al. (ICML 2020 RationaleRL) success criterion."""
    return (gsk >= 0.5) and (jnk >= 0.5) and (qed_v >= 0.6) and (sa_v <= 4.0)


class DualKinaseEvaluator:
    def __init__(self, gsk_pkl: Path, jnk_pkl: Path, dual_ref_txt: Path | None = None):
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
            qv = float(QED.qed(m))
            sv = float(sascorer.calculateScore(m))
            gp = float(gsk_p[i])
            jp = float(jnk_p[i])
            dual_sc = compute_dual_mpo_score(gp, jp, qv, sv)
            res.append({
                "gsk3b": gp,
                "jnk3": jp,
                "qed": qv,
                "sa": sv,
                "gsk3b_jnk3_mpo": dual_sc,
                "is_quad_hit": 1.0 if is_quadruple_hit(gp, jp, qv, sv) else 0.0,
            })
        return res

    def is_novel_vs_dual_ref(self, mol: Chem.Mol) -> bool:
        """Exact RationaleRL novelty check: max ECFP6 Tanimoto < 0.4 against reference dual actives."""
        if not self.ref_ecfp6:
            return True
        fp6 = AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=2048)
        sims = DataStructs.BulkTanimotoSimilarity(fp6, self.ref_ecfp6)
        return float(max(sims)) < 0.4


def score_train_dual_kinase_cached(
    train_items: list[dict[str, Any]],
    qed_arr: np.ndarray,
    sa_arr: np.ndarray,
    gsk_pkl: Path,
    jnk_pkl: Path,
    cache_path: Path,
    workers: int = 16,
) -> dict[str, np.ndarray]:
    N = len(train_items)
    if cache_path.is_file():
        d = np.load(cache_path, allow_pickle=False)
        if int(d["n_items"]) == N:
            return {
                "gsk3b": d["gsk3b"],
                "jnk3": d["jnk3"],
                "gsk3b_jnk3_mpo": d["gsk3b_jnk3_mpo"],
                "quad_hit": d["quad_hit"],
            }

    t0 = time.time()
    smis = [it["smiles_iso"] for it in train_items]
    chunks = [smis[i:i + 1024] for i in range(0, N, 1024)]
    print(f"[DualKinase] Scoring {N:,} training molecules for GSK3B & JNK3 across {workers} workers...", flush=True)
    with mp.Pool(workers, initializer=_init_bio_worker, initargs=(str(gsk_pkl), str(jnk_pkl))) as pool:
        parts = pool.map(_score_bio_batch, chunks)
    mat = np.concatenate(parts, axis=0)  # (N, 2)
    gsk_arr = mat[:, 0]
    jnk_arr = mat[:, 1]

    g_qed = np.clip(qed_arr / 0.6, 0.0, 1.0)
    g_sa = np.clip((6.0 - sa_arr) / 2.0, 0.0, 1.0)
    dual_mpo = (np.sqrt(np.maximum(0.0, gsk_arr) * np.maximum(0.0, jnk_arr)) * g_qed * g_sa).astype(np.float32)
    quad_hit = ((gsk_arr >= 0.5) & (jnk_arr >= 0.5) & (qed_arr >= 0.6) & (sa_arr <= 4.0)).astype(np.uint8)

    np.savez_compressed(
        cache_path,
        n_items=np.int64(N),
        gsk3b=gsk_arr,
        jnk3=jnk_arr,
        gsk3b_jnk3_mpo=dual_mpo,
        quad_hit=quad_hit,
    )
    print(
        f"[DualKinase] Cached {N:,} scores in {time.time()-t0:.1f}s | "
        f"Train GSK3B>=0.5: {int((gsk_arr>=0.5).sum()):,} | JNK3>=0.5: {int((jnk_arr>=0.5).sum()):,} | "
        f"Quadruple Hits: {int(quad_hit.sum()):,} ({quad_hit.mean()*100:.3f}%)",
        flush=True,
    )
    return {"gsk3b": gsk_arr, "jnk3": jnk_arr, "gsk3b_jnk3_mpo": dual_mpo, "quad_hit": quad_hit}


def mine_target_active_motifs(
    train_items: list[dict[str, Any]],
    target_probs: np.ndarray,
    qed_arr: np.ndarray,
    sa_arr: np.ndarray,
    meta: list[dict[str, Any]],
    active_thresh: float = 0.5,
    top_k_bank: int = 16,
) -> list[dict[str, Any]]:
    """Mine privileged 3k motifs enriched in drug-like target actives (`prob >= 0.5 & QED >= 0.5 & SA <= 4.0`)."""
    N = len(train_items)
    V = len(meta)
    active_mask = (target_probs >= active_thresh) & (qed_arr >= 0.5) & (sa_arr <= 4.0)
    n_act = int(active_mask.sum())
    if n_act < 30:
        n_act = max(30, int(N * 0.005))
        top_idx = np.argpartition(target_probs, -n_act)[-n_act:]
        active_mask = np.zeros(N, dtype=bool)
        active_mask[top_idx] = True

    glob_df = np.zeros(V, dtype=np.int64)
    act_df = np.zeros(V, dtype=np.int64)
    prob_sum = np.zeros(V, dtype=np.float64)

    for idx, it in enumerate(train_items):
        is_a = bool(active_mask[idx])
        p = float(target_probs[idx])
        for tid in set(it["tids"]):
            glob_df[tid] += 1
            prob_sum[tid] += p
            if is_a:
                act_df[tid] += 1

    min_sup = min(50, max(3, int(N * 0.0005)))
    submol_ok = [clean_template_submol(m["tsmi"]) is not None for m in meta]
    cands = []
    for tid in range(V):
        m = meta[tid]
        if m["n_heavy"] < 5 or m["n_ports"] < 1 or m["n_ports"] > 3:
            continue
        if m["n_rings"] < 1 or not all(b == 1 for b in m["borders"]) or not submol_ok[tid]:
            continue
        gc = int(glob_df[tid])
        ac = int(act_df[tid])
        if gc < min_sup or ac < 3:
            continue
        enr = (ac / float(n_act)) / (gc / float(N))
        cands.append({
            "tid": int(tid),
            "template_smiles": m["tsmi"],
            "n_heavy": int(m["n_heavy"]),
            "n_ports": int(m["n_ports"]),
            "global_mol_count": gc,
            "active_mol_count": ac,
            "enrichment": round(float(enr), 3),
            "mean_target_prob": round(float(prob_sum[tid] / gc), 4),
        })
    cands.sort(key=lambda r: (r["enrichment"] * math.log1p(r["active_mol_count"]), r["mean_target_prob"]), reverse=True)
    return cands[:top_k_bank]


def run_pure_denovo_no_evo_all_tasks(
    seed: int,
    budget: int,
    batch_size: int,
    model1: MaskedSetDiffusion,
    model2: PortPointerAssembler,
    meta: list[dict[str, Any]],
    bk_counts: np.ndarray,
    tot_ports: np.ndarray,
    emp_lengths: list[int],
    oracle_suite: PropertyOracleSuite,
    dual_eval: DualKinaseEvaluator,
    corpus_means: dict[str, float],
    train_smiles_2d: set[str],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> dict[str, dict[str, Any]]:
    """Sample exact `budget` molecules PURELY DE NOVO (0 remasking evolution, 0 motif anchors)
    and evaluate all 4 tasks (`qed`, `plogp_drug`, `osimertinib_mpo`, `gsk3b_jnk3_mpo`) simultaneously!
    """
    rng = random.Random(seed)
    tasks = ("qed", "plogp_drug", "osimertinib_mpo", "gsk3b_jnk3_mpo")
    seen_per_task: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in tasks}
    heaps: dict[str, list[tuple[float, str]]] = {t: [] for t in tasks}
    auc_traces: dict[str, list[float]] = {t: [] for t in tasks}
    trajectories: dict[str, list[dict[str, Any]]] = {t: [] for t in tasks}

    n_attempted = 0
    n_valid_conn = 0
    quad_hits_2d: dict[str, dict[str, Any]] = {}
    t0 = time.time()

    n_batches = math.ceil(budget / float(batch_size))
    for b_idx in range(n_batches):
        cur_n = min(batch_size, budget - n_attempted)
        specs = [(int(rng.choice(emp_lengths)), []) for _ in range(cur_n)]
        bags = batched_sample_fragment_sets(
            model1, specs, bk_counts, tot_ports, rng, device,
            temperature=0.85, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        valid_idx = [i for i, bg in enumerate(bags) if bg is not None]
        safes = batched_plusplus_decode(
            model2, [bags[i] for i in valid_idx], meta, rng, device,  # type: ignore
            temperature=0.15, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        idx_to_safe = dict(zip(valid_idx, safes))

        # Collect valid connected molecules in this batch for vectorized RF scoring
        slot_mols: dict[int, tuple[Chem.Mol, str, str, str]] = {}
        for i in range(cur_n):
            sf = idx_to_safe.get(i)
            if sf:
                m = Chem.MolFromSmiles(sf)
                if m is not None:
                    s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                    if "." not in s2d:
                        siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                        slot_mols[i] = (m, s2d, siso, sf)

        ordered_i = sorted(slot_mols.keys())
        bio_batch = dual_eval.score_mols_batch([slot_mols[i][0] for i in ordered_i])
        i_to_bio = dict(zip(ordered_i, bio_batch))

        for i in range(cur_n):
            n_attempted += 1
            if i in slot_mols:
                n_valid_conn += 1
                m, s2d, siso, sf = slot_mols[i]
                base_p = oracle_suite.evaluate_mol(m)
                bio_p = i_to_bio[i]
                merged = {
                    "smiles_2d": s2d,
                    "smiles_iso": siso,
                    "safe_plusplus": sf,
                    "qed": round(base_p["qed"], 4),
                    "plogp_drug": round(base_p["plogp_drug"], 4),
                    "osimertinib_mpo": round(base_p["osimertinib_mpo"], 4),
                    "gsk3b_jnk3_mpo": round(bio_p["gsk3b_jnk3_mpo"], 4),
                    "gsk3b": round(bio_p["gsk3b"], 4),
                    "jnk3": round(bio_p["jnk3"], 4),
                    "sa": round(base_p["sa"], 3),
                    "mw": round(base_p["mw"], 2),
                    "novel": s2d not in train_smiles_2d,
                }
                if bio_p["is_quad_hit"] > 0.5 and s2d not in quad_hits_2d:
                    merged["novel_vs_dual_ref"] = dual_eval.is_novel_vs_dual_ref(m)
                    quad_hits_2d[s2d] = merged

                for t in tasks:
                    sc = float(merged[t])
                    if s2d not in seen_per_task[t]:
                        rec_t = dict(merged)
                        rec_t["score"] = sc
                        seen_per_task[t][s2d] = rec_t
                        hp = heaps[t]
                        if len(hp) < 10:
                            heapq.heappush(hp, (sc, s2d))
                        elif sc > hp[0][0]:
                            heapq.heapreplace(hp, (sc, s2d))

            for t in tasks:
                hp = heaps[t]
                auc_traces[t].append(float(np.mean([x[0] for x in hp])) if hp else corpus_means[t])

        for t in tasks:
            hp = heaps[t]
            trajectories[t].append({
                "round": b_idx + 1,
                "oracle_calls": n_attempted,
                "top1": round(max((x[0] for x in hp), default=0.0), 4),
                "top10_mean": round(float(np.mean([x[0] for x in hp])) if hp else 0.0, 4),
                "unique_valid_found": len(seen_per_task[t]),
            })

    wall = round(time.time() - t0, 2)
    results_by_task = {}
    for t in tasks:
        ranked = sorted(seen_per_task[t].values(), key=lambda r: r["score"], reverse=True)
        res_t = {
            "seed": seed,
            "budget": n_attempted,
            "wall_seconds": wall,
            "valid_connected_rate": round(n_valid_conn / max(n_attempted, 1), 4),
            "anchor_retention_of_valid_rate": 1.0,
            "top1": round(float(ranked[0]["score"]) if ranked else 0.0, 4),
            "top10_mean": round(float(np.mean([r["score"] for r in ranked[:10]])) if ranked else 0.0, 4),
            "top100_mean": round(float(np.mean([r["score"] for r in ranked[:100]])) if ranked else 0.0, 4),
            "auc_top10": round(float(np.mean(auc_traces[t])), 4),
            "internal_diversity_top100": round(compute_internal_diversity([r["smiles_iso"] for r in ranked[:100]], 100), 4),
            "mean_sa_top10": round(float(np.mean([r["sa"] for r in ranked[:10]])) if ranked else 0.0, 3),
            "novelty_rate_top100": round(float(np.mean([1.0 if r["novel"] else 0.0 for r in ranked[:100]])) if ranked else 0.0, 4),
            "trajectory": trajectories[t],
            "top10_molecules": ranked[:10],
        }
        if t == "gsk3b_jnk3_mpo":
            res_t["quad_hit_count"] = len(quad_hits_2d)
            res_t["quad_hit_rate"] = round(len(quad_hits_2d) / max(n_attempted, 1), 4)
            res_t["novel_quad_hit_count_vs_ref"] = sum(1 for r in quad_hits_2d.values() if r.get("novel_vs_dual_ref", True))
        results_by_task[t] = res_t
    return results_by_task


def run_dual_kinase_evolution(
    condition: str,
    seed: int,
    budget: int,
    round_size: int,
    model1: MaskedSetDiffusion,
    model2: PortPointerAssembler,
    meta: list[dict[str, Any]],
    submol_cache: list[Chem.Mol | None],
    bk_counts: np.ndarray,
    tot_ports: np.ndarray,
    emp_lengths: list[int],
    gsk_bank: list[dict[str, Any]],
    jnk_bank: list[dict[str, Any]],
    joint_bank: list[dict[str, Any]],
    rnd_pool: list[dict[str, Any]],
    corpus_mean_dual: float,
    dual_eval: DualKinaseEvaluator,
    train_smiles_2d: set[str],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> dict[str, Any]:
    """Run controlled GenMol Fragment-Remasking evolution on `GSK3B + JNK3 + QED + SA`."""
    rng = random.Random(seed)
    n_rounds = max(1, math.ceil(budget / float(round_size)))

    gsk_ids = [int(r["tid"]) for r in gsk_bank[:14]]
    gsk_w = [max(float(r["enrichment"]), 1.0) for r in gsk_bank[:14]]
    jnk_ids = [int(r["tid"]) for r in jnk_bank[:14]]
    jnk_w = [max(float(r["enrichment"]), 1.0) for r in jnk_bank[:14]]
    jnt_ids = [int(r["tid"]) for r in joint_bank[:14]]
    jnt_w = [max(float(r["enrichment"]), 1.0) for r in joint_bank[:14]]
    dyn_bonus = Counter()

    rnd_ids = [int(r["tid"]) for r in rnd_pool]
    seed_rnd = rng.sample(rnd_ids, min(6, len(rnd_ids)))

    seen_unique: dict[str, dict[str, Any]] = {}
    quad_hits_2d: dict[str, dict[str, Any]] = {}
    top10_heap: list[tuple[float, str]] = []
    auc_every_call: list[float] = []
    trajectory: list[dict[str, Any]] = []
    elites: list[dict[str, Any]] = []

    n_attempted = n_valid_conn = n_anchored_valid = n_anchor_ret = 0
    t0 = time.time()

    for r_idx in range(n_rounds):
        cur_n = min(round_size, budget - n_attempted)
        if cur_n <= 0:
            break

        cur_gw = [w + 0.5 * dyn_bonus[t] for t, w in zip(gsk_ids, gsk_w)]
        cur_jw = [w + 0.5 * dyn_bonus[t] for t, w in zip(jnk_ids, jnk_w)]
        cur_dw = [w + 0.5 * dyn_bonus[t] for t, w in zip(jnt_ids, jnt_w)]

        specs: list[tuple[int, list[int]]] = []
        spec_anchors: list[list[int]] = []

        for _ in range(cur_n):
            use_elite = (r_idx > 0) and (len(elites) > 0) and (rng.random() < 0.80)
            if not use_elite:
                L_init = int(rng.choice(emp_lengths))
                if condition == "unconstrained":
                    anchors = []
                elif condition == "random_k1":
                    anchors = [int(rng.choice(seed_rnd))]
                    L_init = max(L_init, 5)
                elif condition == "enriched_single_k1":
                    # Alternate 50/50 between GSK3B-enriched and JNK3-enriched single motif
                    if rng.random() < 0.5:
                        anchors = [int(rng.choices(gsk_ids, weights=cur_gw, k=1)[0])]
                    else:
                        anchors = [int(rng.choices(jnk_ids, weights=cur_jw, k=1)[0])]
                    L_init = max(L_init, 5)
                elif condition == "cross_target_pair_k2":
                    # Pure cross-target recombination: 1 GSK3B motif + 1 JNK3 motif placed into unordered set simultaneously
                    anchors = []
                    for _try in range(30):
                        tg = int(rng.choices(gsk_ids, weights=cur_gw, k=1)[0])
                        tj = int(rng.choices(jnk_ids, weights=cur_jw, k=1)[0])
                        if tg != tj and (meta[tg]["n_heavy"] + meta[tj]["n_heavy"] <= 26) and (meta[tg]["n_ports"] + meta[tj]["n_ports"] <= 5):
                            anchors = [tg, tj]
                            break
                    if not anchors:
                        anchors = [gsk_ids[0], next((x for x in jnk_ids if x != gsk_ids[0]), jnk_ids[0])]
                    L_init = max(L_init, 6)
                elif condition == "dual_enriched_pair_k2":
                    # Joint dual-enriched pair recombination
                    anchors = []
                    for _try in range(30):
                        t1 = int(rng.choices(jnt_ids, weights=cur_dw, k=1)[0])
                        t2 = int(rng.choices(jnt_ids, weights=cur_dw, k=1)[0])
                        if t1 != t2 and (meta[t1]["n_heavy"] + meta[t2]["n_heavy"] <= 26) and (meta[t1]["n_ports"] + meta[t2]["n_ports"] <= 5):
                            anchors = [t1, t2]
                            break
                    if not anchors:
                        anchors = [jnt_ids[0], next((x for x in jnt_ids if x != jnt_ids[0]), jnt_ids[0])]
                    L_init = max(L_init, 6)
                else:
                    raise ValueError(condition)
                L_init = min(max(L_init, len(anchors) + 2), 14)
                specs.append((L_init, list(anchors)))
                spec_anchors.append(anchors)
            else:
                parent = rng.choice(elites)
                anchors = list(parent["anchors"])
                rem_bag = list(parent["bag"])
                for a in anchors:
                    if a in rem_bag:
                        rem_bag.remove(a)
                keep_frac = rng.uniform(0.35, 0.65)
                n_keep = int(round(len(rem_bag) * keep_frac))
                kept_other = rng.sample(rem_bag, n_keep) if n_keep > 0 and rem_bag else []
                fixed_now = anchors + kept_other
                delta_L = rng.choice([-1, 0, 0, 1])
                L_new = min(max(len(parent["bag"]) + delta_L, len(fixed_now) + 2, 4), 15)
                if len(fixed_now) > L_new - 2:
                    fixed_now = anchors + kept_other[:max(0, L_new - 2 - len(anchors))]
                specs.append((L_new, fixed_now))
                spec_anchors.append(anchors)

        bags = batched_sample_fragment_sets(
            model1, specs, bk_counts, tot_ports, rng, device,
            temperature=0.85 if r_idx == 0 else 0.80, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        valid_idx = [i for i, bg in enumerate(bags) if bg is not None]
        safes = batched_plusplus_decode(
            model2, [bags[i] for i in valid_idx], meta, rng, device,  # type: ignore
            temperature=0.15 if r_idx == 0 else 0.20, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        idx_to_safe = dict(zip(valid_idx, safes))

        slot_mols: dict[int, tuple[Chem.Mol, str, str, str]] = {}
        for i in range(cur_n):
            sf = idx_to_safe.get(i)
            if sf:
                m = Chem.MolFromSmiles(sf)
                if m is not None:
                    s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                    if "." not in s2d:
                        siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                        slot_mols[i] = (m, s2d, siso, sf)

        ordered_i = sorted(slot_mols.keys())
        bio_batch = dual_eval.score_mols_batch([slot_mols[i][0] for i in ordered_i])
        i_to_bio = dict(zip(ordered_i, bio_batch))

        for i in range(cur_n):
            n_attempted += 1
            anchors = spec_anchors[i]
            if i in slot_mols:
                n_valid_conn += 1
                m, s2d, siso, sf = slot_mols[i]
                ret_ok = True
                if anchors:
                    n_anchored_valid += 1
                    for a_tid in anchors:
                        sb = submol_cache[a_tid]
                        if sb is None or not m.HasSubstructMatch(sb):
                            ret_ok = False
                            break
                    if ret_ok:
                        n_anchor_ret += 1

                bp = i_to_bio[i]
                sc = float(bp["gsk3b_jnk3_mpo"])
                if bp["is_quad_hit"] > 0.5 and s2d not in quad_hits_2d and (ret_ok or not anchors):
                    quad_hits_2d[s2d] = {
                        "smiles_2d": s2d,
                        "smiles_iso": siso,
                        "gsk3b": round(bp["gsk3b"], 4),
                        "jnk3": round(bp["jnk3"], 4),
                        "qed": round(bp["qed"], 4),
                        "sa": round(bp["sa"], 3),
                        "score": round(sc, 4),
                        "novel_vs_train": s2d not in train_smiles_2d,
                        "novel_vs_dual_ref": dual_eval.is_novel_vs_dual_ref(m),
                    }

                if s2d not in seen_unique and (ret_ok or not anchors):
                    fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
                    rec = {
                        "smiles_2d": s2d,
                        "smiles_iso": siso,
                        "safe_plusplus": sf,
                        "bag": list(bags[i] or []),
                        "anchors": list(anchors),
                        "score": sc,
                        "gsk3b": round(bp["gsk3b"], 4),
                        "jnk3": round(bp["jnk3"], 4),
                        "qed": round(bp["qed"], 4),
                        "sa": round(bp["sa"], 3),
                        "is_quad_hit": bool(bp["is_quad_hit"] > 0.5),
                        "novel": s2d not in train_smiles_2d,
                        "fp": fp,
                    }
                    seen_unique[s2d] = rec
                    if len(top10_heap) < 10:
                        heapq.heappush(top10_heap, (sc, s2d))
                    elif sc > top10_heap[0][0]:
                        heapq.heapreplace(top10_heap, (sc, s2d))

            if top10_heap:
                auc_every_call.append(float(np.mean([x[0] for x in top10_heap])))
            else:
                auc_every_call.append(corpus_mean_dual)

        elites = select_diverse_elites(list(seen_unique.values()), max_elites=32, max_sim=0.86)
        for el in elites[:10]:
            for tid in set(el["bag"]):
                if tid in gsk_ids or tid in jnk_ids:
                    dyn_bonus[tid] += 0.3

        trajectory.append({
            "round": r_idx + 1,
            "oracle_calls": n_attempted,
            "top1": round(max((x[0] for x in top10_heap), default=0.0), 4),
            "top10_mean": round(float(np.mean([x[0] for x in top10_heap])) if top10_heap else 0.0, 4),
            "quad_hits_so_far": len(quad_hits_2d),
        })

    ranked = sorted(seen_unique.values(), key=lambda r: r["score"], reverse=True)
    top_clean = []
    for r in ranked[:10]:
        rc = {k: v for k, v in r.items() if k not in ("fp", "bag")}
        rc["anchor_templates"] = [meta[a]["tsmi"] for a in r["anchors"]]
        top_clean.append(rc)

    return {
        "seed": seed,
        "budget": n_attempted,
        "wall_seconds": round(time.time() - t0, 2),
        "valid_connected_rate": round(n_valid_conn / max(n_attempted, 1), 4),
        "anchor_retention_of_valid_rate": round(n_anchor_ret / max(n_anchored_valid, 1), 4) if n_anchored_valid > 0 else 1.0,
        "top1": round(float(ranked[0]["score"]) if ranked else 0.0, 4),
        "top10_mean": round(float(np.mean([r["score"] for r in ranked[:10]])) if ranked else 0.0, 4),
        "top100_mean": round(float(np.mean([r["score"] for r in ranked[:100]])) if ranked else 0.0, 4),
        "auc_top10": round(float(np.mean(auc_every_call)), 4),
        "quad_hit_count": len(quad_hits_2d),
        "quad_hit_rate": round(len(quad_hits_2d) / max(n_attempted, 1), 4),
        "novel_quad_hit_count_vs_ref": sum(1 for r in quad_hits_2d.values() if r["novel_vs_dual_ref"]),
        "internal_diversity_top100": round(compute_internal_diversity([r["smiles_iso"] for r in ranked[:100]], 100), 4),
        "mean_sa_top10": round(float(np.mean([r["sa"] for r in ranked[:10]])) if ranked else 0.0, 3),
        "novelty_rate_top100": round(float(np.mean([1.0 if r["novel"] else 0.0 for r in ranked[:100]])) if ranked else 0.0, 4),
        "trajectory": trajectory,
        "top10_molecules": top_clean,
    }


def aggregate_dual_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    agg = aggregate_seed_runs(runs)
    for extra_k in ("quad_hit_count", "quad_hit_rate", "novel_quad_hit_count_vs_ref"):
        if extra_k in runs[0]:
            vals = [float(r[extra_k]) for r in runs]
            agg[f"{extra_k}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{extra_k}_std"] = round(float(np.std(vals)), 4)
    return agg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=Path("outputs/run_full"))
    ap.add_argument("--bio-dir", type=Path, default=Path("/root/rivermind-data/bio_oracles"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--budget", type=int, default=2560)
    ap.add_argument("--round-size", type=int, default=256)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    out_dir = args.out_dir or (args.work_dir / "genmol_opt")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    amp_enabled, amp_dtype = get_amp_dtype(device, True)

    vocab_json = json.loads((args.work_dir / "vocab_3k.json").read_text(encoding="utf-8"))
    meta = extract_template_port_metadata(vocab_json)
    submol_cache = [clean_template_submol(m["tsmi"]) for m in meta]
    bk_counts, tot_ports, _, static_feats = precompute_vocab_port_vectors(meta)

    with open(args.work_dir / "encoded_train.pkl", "rb") as f:
        raw_train = pickle.load(f)
    train_smiles_2d = {x["smiles_2d"] for x in raw_train}
    emp_lengths = [len(x["tids"]) for x in raw_train if 4 <= len(x["tids"]) <= 15]

    # Reuse cached QED / pLogP / Osimertinib / SA scores from Step 4A
    base_cache = out_dir / f"train_oracle_scores_{len(raw_train)}.npz"
    oracle_suite, base_arrays = score_training_corpus_cached(raw_train, base_cache, workers=args.workers)

    gsk_pkl = args.bio_dir / "gsk3_rf.pkl"
    jnk_pkl = args.bio_dir / "jnk3_rf.pkl"
    dual_ref = args.bio_dir / "dual_actives.txt"
    dual_cache = out_dir / f"train_dualkinase_scores_{len(raw_train)}.npz"
    bio_arrays = score_train_dual_kinase_cached(
        raw_train, base_arrays["qed"], base_arrays["sa"], gsk_pkl, jnk_pkl, dual_cache, workers=args.workers
    )
    dual_eval = DualKinaseEvaluator(gsk_pkl, jnk_pkl, dual_ref)

    # Mine GSK3B-active motifs, JNK3-active motifs, and neutral control pool
    gsk_bank = mine_target_active_motifs(raw_train, bio_arrays["gsk3b"], base_arrays["qed"], base_arrays["sa"], meta)
    jnk_bank = mine_target_active_motifs(raw_train, bio_arrays["jnk3"], base_arrays["qed"], base_arrays["sa"], meta)
    dual_mining = mine_privileged_motifs(raw_train, bio_arrays["gsk3b_jnk3_mpo"], meta)
    rnd_pool = dual_mining["random_control_pool"]

    print(f"[Mining] Top GSK3B motif: {gsk_bank[0]['template_smiles']} (enr={gsk_bank[0]['enrichment']}x)", flush=True)
    print(f"[Mining] Top JNK3  motif: {jnk_bank[0]['template_smiles']} (enr={jnk_bank[0]['enrichment']}x)", flush=True)

    # Load Model 1 & Model 2
    ckpt1 = torch.load(args.work_dir / "model1_best.pt", map_location=device, weights_only=True)
    c1 = MODEL_PRESETS[ckpt1["preset"]]
    model1 = MaskedSetDiffusion(len(vocab_json), c1["m1_d"], c1["m1_heads"], c1["m1_layers"], static_frag_feats=static_feats).to(device)
    model1.load_state_dict(ckpt1["state_dict"])
    model1.eval()

    ckpt2 = torch.load(args.work_dir / "model2_best.pt", map_location=device, weights_only=True)
    c2 = MODEL_PRESETS[ckpt2["preset"]]
    model2 = PortPointerAssembler(len(vocab_json), c2["m2_d"], c2["m2_layers"], c2["m2_heads"]).to(device)
    model2.load_state_dict(ckpt2["state_dict"])
    model2.eval()

    corpus_means = {
        "qed": float(base_arrays["qed"].mean()),
        "plogp_drug": float(base_arrays["plogp_drug"].mean()),
        "osimertinib_mpo": float(base_arrays["osimertinib_mpo"].mean()),
        "gsk3b_jnk3_mpo": float(bio_arrays["gsk3b_jnk3_mpo"].mean()),
    }

    # ---------------- PART 1: Tier-0 Pure De Novo (No Evolution) across ALL 4 tasks ----------------
    print("\n=== PART 1: Running Tier-0 Baseline (Pure De Novo 2,560 calls, NO Evolution) across all 4 tasks ===", flush=True)
    tier0_per_task: dict[str, list[dict[str, Any]]] = {t: [] for t in corpus_means}
    for sd in args.seeds:
        by_t = run_pure_denovo_no_evo_all_tasks(
            seed=sd,
            budget=args.budget,
            batch_size=args.round_size,
            model1=model1,
            model2=model2,
            meta=meta,
            bk_counts=bk_counts,
            tot_ports=tot_ports,
            emp_lengths=emp_lengths,
            oracle_suite=oracle_suite,
            dual_eval=dual_eval,
            corpus_means=corpus_means,
            train_smiles_2d=train_smiles_2d,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        for t, res_t in by_t.items():
            tier0_per_task[t].append(res_t)
        d0 = by_t["gsk3b_jnk3_mpo"]
        o0 = by_t["osimertinib_mpo"]
        p0 = by_t["plogp_drug"]
        print(
            f"  [Tier0 No-Evo | seed={sd}] Osimertinib Top10={o0['top10_mean']:.4f} AUC10={o0['auc_top10']:.4f} | "
            f"pLogP Top10={p0['top10_mean']:.4f} | DualKinase Top10={d0['top10_mean']:.4f} QuadHits={d0['quad_hit_count']}",
            flush=True,
        )

    tier0_agg = {t: aggregate_dual_runs(runs) for t, runs in tier0_per_task.items()}

    # ---------------- PART 2: Sparse Dual-Kinase (`GSK3B + JNK3 + QED + SA`) Controlled Evolution ----------------
    print("\n=== PART 2: Sparse Dual-Kinase (`GSK3B + JNK3 + QED + SA`) Controlled Evolution ===", flush=True)
    dual_conditions = {"pure_denovo_no_evo": tier0_agg["gsk3b_jnk3_mpo"]}
    for cond in ("unconstrained", "random_k1", "enriched_single_k1", "cross_target_pair_k2", "dual_enriched_pair_k2"):
        runs = []
        for sd in args.seeds:
            r = run_dual_kinase_evolution(
                condition=cond,
                seed=sd,
                budget=args.budget,
                round_size=args.round_size,
                model1=model1,
                model2=model2,
                meta=meta,
                submol_cache=submol_cache,
                bk_counts=bk_counts,
                tot_ports=tot_ports,
                emp_lengths=emp_lengths,
                gsk_bank=gsk_bank,
                jnk_bank=jnk_bank,
                joint_bank=dual_mining["enriched_bank"],
                rnd_pool=rnd_pool,
                corpus_mean_dual=corpus_means["gsk3b_jnk3_mpo"],
                dual_eval=dual_eval,
                train_smiles_2d=train_smiles_2d,
                device=device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )
            runs.append(r)
            print(
                f"  [DualKinase | {cond:20s} | seed={sd}] Top1={r['top1']:.4f} | Top10={r['top10_mean']:.4f} | "
                f"AUC10={r['auc_top10']:.4f} | QuadHits={r['quad_hit_count']:3d} (NovelRef={r['novel_quad_hit_count_vs_ref']:3d}) | "
                f"SA={r['mean_sa_top10']:.2f} | Ret={r['anchor_retention_of_valid_rate']*100:.1f}% ({r['wall_seconds']:.1f}s)",
                flush=True,
            )
        dual_conditions[cond] = aggregate_dual_runs(runs)

    step5_report = {
        "train_corpus_stats": {
            "total_train_molecules": len(raw_train),
            "gsk3b_actives_ge_05": int((bio_arrays["gsk3b"] >= 0.5).sum()),
            "jnk3_actives_ge_05": int((bio_arrays["jnk3"] >= 0.5).sum()),
            "quadruple_hits_in_715k_train": int(bio_arrays["quad_hit"].sum()),
            "quadruple_hit_prevalence_pct": round(float(bio_arrays["quad_hit"].mean() * 100.0), 4),
            "corpus_mean_dual_mpo": round(corpus_means["gsk3b_jnk3_mpo"], 4),
        },
        "mined_gsk3b_bank": gsk_bank,
        "mined_jnk3_bank": jnk_bank,
        "tier0_pure_denovo_no_evolution": tier0_agg,
        "gsk3b_jnk3_mpo_conditions": dual_conditions,
    }
    out_file = out_dir / "genmol_step5_dual_and_tier0.json"
    out_file.write_text(json.dumps(step5_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Step 5] Saved complete report to {out_file}", flush=True)


if __name__ == "__main__":
    main()
