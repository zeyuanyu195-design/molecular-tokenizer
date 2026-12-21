"""Offline Drug-Discovery Property Oracles & Privileged 3k-Motif Mining (GenMol-Style).

Implements 3 zero-external-dependency benchmarks using pure RDKit + bundled `SA_Score`:
1. `qed`             : Quantitative Estimate of Drug-likeness (`[0, 0.948]`).
2. `plogp_drug`      : Drug-Filtered Standardized Penalized LogP (`z(LogP) - z(SA) - z(RingPenalty) - MW_cap`),
                       fitted strictly on the training split to prevent polymer/grease-chain degeneration.
3. `osimertinib_mpo` : Exact GuacaMol `hard_osimertinib` Multi-Parameter Optimization (`[0, 1.0]`),
                       combining FCFP4 pharmacophore similarity, ECFP6 anti-copy cap, TPSA >= 100, and LogP <= 1.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, QED

RDLogger.DisableLog("rdApp.*")

# Load RDKit built-in SA_Score module
_SA_DIR = os.path.join(RDConfig.RDContribDir, "SA_Score")
if _SA_DIR not in sys.path:
    sys.path.append(_SA_DIR)
import sascorer  # type: ignore

OSIMERTINIB_SMILES = "COc1cc(N(C)CCN(C)C)c(NC(=O)C=C)cc1Nc2nccc(n2)c3cn(C)c4ccccc34"
_OSI_MOL = Chem.MolFromSmiles(OSIMERTINIB_SMILES)
_OSI_FCFP4 = AllChem.GetMorganFingerprint(_OSI_MOL, 2, useFeatures=True)
_OSI_ECFP6 = AllChem.GetMorganFingerprint(_OSI_MOL, 3, useFeatures=False)

TASK_NAMES = ("qed", "plogp_drug", "osimertinib_mpo")


def _max_gaussian(x: float, mu: float, sigma: float) -> float:
    if x >= mu:
        return 1.0
    z = (x - mu) / sigma
    return float(math.exp(-0.5 * z * z))


def _min_gaussian(x: float, mu: float, sigma: float) -> float:
    if x <= mu:
        return 1.0
    z = (x - mu) / sigma
    return float(math.exp(-0.5 * z * z))


def compute_raw_descriptors(mol: Chem.Mol) -> tuple[float, float, float, float, float, float]:
    """Return `(qed, logp, sa, ring_penalty, mw, osimertinib_mpo)` for a valid RDKit `Mol`."""
    qed_val = float(QED.qed(mol))
    logp_val = float(Crippen.MolLogP(mol))
    sa_val = float(sascorer.calculateScore(mol))
    mw_val = float(Descriptors.MolWt(mol))
    tpsa_val = float(Descriptors.TPSA(mol))

    ring_info = mol.GetRingInfo().AtomRings()
    max_ring = max((len(r) for r in ring_info), default=0)
    ring_pen = float(max(0, max_ring - 6))

    fp_fcfp4 = AllChem.GetMorganFingerprint(mol, 2, useFeatures=True)
    fp_ecfp6 = AllChem.GetMorganFingerprint(mol, 3, useFeatures=False)
    sim_fcfp4 = float(DataStructs.TanimotoSimilarity(fp_fcfp4, _OSI_FCFP4))
    sim_ecfp6 = float(DataStructs.TanimotoSimilarity(fp_ecfp6, _OSI_ECFP6))

    s1 = min(sim_fcfp4, 0.8) / 0.8
    s2 = _min_gaussian(sim_ecfp6, mu=0.85, sigma=0.10)
    s3 = _max_gaussian(tpsa_val, mu=100.0, sigma=10.0)
    s4 = _min_gaussian(logp_val, mu=1.0, sigma=1.0)
    osi_mpo = float((max(s1, 0.0) * max(s2, 0.0) * max(s3, 0.0) * max(s4, 0.0)) ** 0.25)

    return qed_val, logp_val, sa_val, ring_pen, mw_val, osi_mpo


def _worker_score_smiles(smi: str) -> tuple[float, float, float, float, float, float]:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return (0.0, 0.0, 10.0, 0.0, 0.0, 0.0)
    return compute_raw_descriptors(m)


class PropertyOracleSuite:
    """Standardized multi-task oracle suite fitted strictly on training-split statistics."""

    def __init__(self, norm_stats: dict[str, float]):
        self.lp_mean = float(norm_stats["lp_mean"])
        self.lp_std = max(float(norm_stats["lp_std"]), 1e-6)
        self.sa_mean = float(norm_stats["sa_mean"])
        self.sa_std = max(float(norm_stats["sa_std"]), 1e-6)
        self.rp_mean = float(norm_stats["rp_mean"])
        self.rp_std = max(float(norm_stats["rp_std"]), 1e-6)
        self.plogp_mean = float(norm_stats.get("plogp_mean", 0.0))
        self.plogp_std = max(float(norm_stats.get("plogp_std", 1.0)), 1e-6)
        self.qed_mean = float(norm_stats.get("qed_mean", 0.65))
        self.qed_std = max(float(norm_stats.get("qed_std", 0.20)), 1e-6)
        self.osi_mean = float(norm_stats.get("osi_mean", 0.15))
        self.osi_std = max(float(norm_stats.get("osi_std", 0.15)), 1e-6)

    def raw_to_plogp_drug(self, logp: float, sa: float, ring_pen: float, mw: float) -> float:
        z_lp = (logp - self.lp_mean) / self.lp_std
        z_sa = (sa - self.sa_mean) / self.sa_std
        z_rp = (ring_pen - self.rp_mean) / self.rp_std
        mw_pen = 0.025 * max(0.0, mw - 500.0)
        return float(z_lp - z_sa - z_rp - mw_pen)

    def evaluate_mol(self, mol: Chem.Mol) -> dict[str, float]:
        qed_v, lp_v, sa_v, rp_v, mw_v, osi_v = compute_raw_descriptors(mol)
        plogp_v = self.raw_to_plogp_drug(lp_v, sa_v, rp_v, mw_v)
        return {
            "qed": qed_v,
            "plogp_drug": plogp_v,
            "osimertinib_mpo": osi_v,
            "logp": lp_v,
            "sa": sa_v,
            "mw": mw_v,
            "ring_pen": rp_v,
        }

    def make_cond_vector(self, qed_v: float, plogp_v: float, osi_v: float, sa_v: float) -> np.ndarray:
        """4D standardized conditioning vector `[z_qed, z_plogp, z_osi, -z_sa]` for CFG Model 1."""
        return np.array([
            (qed_v - self.qed_mean) / self.qed_std,
            (plogp_v - self.plogp_mean) / self.plogp_std,
            (osi_v - self.osi_mean) / self.osi_std,
            -(sa_v - self.sa_mean) / self.sa_std,
        ], dtype=np.float32)

    def target_cond_for_task(self, task: str) -> np.ndarray:
        """High-quantile target conditioning vector for Classifier-Free Guidance inference."""
        if task == "qed":
            return self.make_cond_vector(0.945, self.plogp_mean + 0.3 * self.plogp_std, self.osi_mean, 2.1)
        if task == "plogp_drug":
            return self.make_cond_vector(0.65, self.plogp_mean + 3.2 * self.plogp_std, self.osi_mean, 2.0)
        if task == "osimertinib_mpo":
            return self.make_cond_vector(0.55, self.plogp_mean - 0.5 * self.plogp_std, 0.85, 2.6)
        raise ValueError(f"Unknown task: {task}")


def score_training_corpus_cached(
    train_items: list[dict[str, Any]],
    cache_path: Path,
    workers: int = 8,
) -> tuple[PropertyOracleSuite, dict[str, np.ndarray]]:
    """Compute or load cached oracle descriptors for `train_items` (strictly train-only)."""
    N = len(train_items)
    if cache_path.is_file():
        data = np.load(cache_path, allow_pickle=False)
        if int(data["n_items"]) == N:
            norm_stats = {k: float(data[k]) for k in (
                "lp_mean", "lp_std", "sa_mean", "sa_std", "rp_mean", "rp_std",
                "plogp_mean", "plogp_std", "qed_mean", "qed_std", "osi_mean", "osi_std",
            )}
            suite = PropertyOracleSuite(norm_stats)
            arrays = {
                "qed": data["qed"],
                "plogp_drug": data["plogp_drug"],
                "osimertinib_mpo": data["osimertinib_mpo"],
                "sa": data["sa"],
                "logp": data["logp"],
                "mw": data["mw"],
            }
            return suite, arrays

    t0 = time.time()
    smiles_list = [it["smiles_iso"] for it in train_items]
    n_workers = max(1, min(workers, mp.cpu_count()))
    print(f"[Mining] Scoring {N:,} training molecules across {n_workers} workers...", flush=True)
    if n_workers > 1 and N >= 1000:
        with mp.Pool(processes=n_workers) as pool:
            rows = pool.map(_worker_score_smiles, smiles_list, chunksize=512)
    else:
        rows = [_worker_score_smiles(s) for s in smiles_list]

    arr = np.asarray(rows, dtype=np.float32)  # (N, 6): qed, logp, sa, rp, mw, osi
    qed_arr = arr[:, 0]
    lp_arr = arr[:, 1]
    sa_arr = arr[:, 2]
    rp_arr = arr[:, 3]
    mw_arr = arr[:, 4]
    osi_arr = arr[:, 5]

    norm_stats = {
        "lp_mean": float(lp_arr.mean()),
        "lp_std": float(lp_arr.std() + 1e-6),
        "sa_mean": float(sa_arr.mean()),
        "sa_std": float(sa_arr.std() + 1e-6),
        "rp_mean": float(rp_arr.mean()),
        "rp_std": float(rp_arr.std() + 1e-6),
    }
    z_lp = (lp_arr - norm_stats["lp_mean"]) / norm_stats["lp_std"]
    z_sa = (sa_arr - norm_stats["sa_mean"]) / norm_stats["sa_std"]
    z_rp = (rp_arr - norm_stats["rp_mean"]) / norm_stats["rp_std"]
    mw_pen = 0.025 * np.maximum(0.0, mw_arr - 500.0)
    plogp_arr = (z_lp - z_sa - z_rp - mw_pen).astype(np.float32)

    norm_stats["plogp_mean"] = float(plogp_arr.mean())
    norm_stats["plogp_std"] = float(plogp_arr.std() + 1e-6)
    norm_stats["qed_mean"] = float(qed_arr.mean())
    norm_stats["qed_std"] = float(qed_arr.std() + 1e-6)
    norm_stats["osi_mean"] = float(osi_arr.mean())
    norm_stats["osi_std"] = float(osi_arr.std() + 1e-6)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        n_items=np.int64(N),
        qed=qed_arr,
        plogp_drug=plogp_arr,
        osimertinib_mpo=osi_arr,
        sa=sa_arr,
        logp=lp_arr,
        mw=mw_arr,
        **{k: np.float64(v) for k, v in norm_stats.items()},
    )
    print(f"[Mining] Scored & cached {N:,} molecules in {time.time() - t0:.1f}s -> {cache_path}", flush=True)
    return PropertyOracleSuite(norm_stats), {
        "qed": qed_arr,
        "plogp_drug": plogp_arr,
        "osimertinib_mpo": osi_arr,
        "sa": sa_arr,
        "logp": lp_arr,
        "mw": mw_arr,
    }


def clean_template_submol(tsmi: str) -> Chem.Mol | None:
    """Strip `[*:s]` dummy port atoms to obtain a sanitized RDKit substructure query."""
    m = Chem.MolFromSmiles(tsmi, sanitize=False)
    if m is None:
        return None
    rw = Chem.RWMol(m)
    for d in sorted([a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0], reverse=True):
        rw.RemoveAtom(d)
    sub = rw.GetMol()
    try:
        Chem.SanitizeMol(sub)
        return sub
    except Exception:
        return None


def mine_privileged_motifs(
    train_items: list[dict[str, Any]],
    scores: np.ndarray,
    meta: list[dict[str, Any]],
    top_frac: float = 0.01,
    min_heavy_atoms: int = 4,
    max_ports: int = 4,
    top_k_bank: int = 16,
) -> dict[str, Any]:
    """Mine Top-1% enriched multi-atom ported motifs & a matched neutral/random control bank."""
    N = len(train_items)
    V = len(meta)
    n_top = max(20, int(round(N * top_frac)))
    top_indices = np.argpartition(scores, -n_top)[-n_top:]
    top_mask = np.zeros(N, dtype=bool)
    top_mask[top_indices] = True

    glob_doc_freq = np.zeros(V, dtype=np.int64)
    top_doc_freq = np.zeros(V, dtype=np.int64)
    score_sum = np.zeros(V, dtype=np.float64)

    for idx, it in enumerate(train_items):
        uniq_tids = set(it["tids"])
        sc = float(scores[idx])
        is_top = bool(top_mask[idx])
        for tid in uniq_tids:
            glob_doc_freq[tid] += 1
            score_sum[tid] += sc
            if is_top:
                top_doc_freq[tid] += 1

    # Adaptive minimum support: >= 100 on full 715k train, scaled gracefully on small smoke subsets
    min_support = min(100, max(3, int(N * 0.0015)))
    submol_ok = [clean_template_submol(m["tsmi"]) is not None for m in meta]

    candidates = []
    neutral_pool = []
    for tid in range(V):
        m = meta[tid]
        if m["n_heavy"] < min_heavy_atoms or m["n_ports"] < 1 or m["n_ports"] > max_ports:
            continue
        # Restrict privileged scaffolds/pharmacophores to intact single-bond-attached motifs
        # and exclude long unbranched aliphatic grease chains (n_rings == 0 and n_heavy > 8)
        if not all(b == 1 for b in m["borders"]):
            continue
        if m["n_rings"] == 0 and m["n_heavy"] > 8:
            continue
        if not submol_ok[tid]:
            continue
        g_cnt = int(glob_doc_freq[tid])
        if g_cnt < min_support:
            continue
        t_cnt = int(top_doc_freq[tid])
        p_top = t_cnt / float(n_top)
        p_glob = g_cnt / float(N)
        enrichment = p_top / max(p_glob, 1e-12)
        mean_mol_score = float(score_sum[tid] / g_cnt)
        rec = {
            "tid": int(tid),
            "template_smiles": m["tsmi"],
            "n_heavy": int(m["n_heavy"]),
            "n_ports": int(m["n_ports"]),
            "n_rings": int(m["n_rings"]),
            "global_mol_count": g_cnt,
            "top_mol_count": t_cnt,
            "enrichment": round(float(enrichment), 3),
            "mean_mol_score": round(mean_mol_score, 4),
        }
        candidates.append(rec)
        if 0.45 <= enrichment <= 1.15:
            neutral_pool.append(rec)

    # Sort privileged motifs by enrichment * log1p(top_mol_count) to balance purity & statistical support
    candidates.sort(key=lambda r: (r["enrichment"] * math.log1p(r["top_mol_count"]), r["mean_mol_score"]), reverse=True)
    enriched_bank = [r for r in candidates if r["enrichment"] > 1.25][:top_k_bank]
    if len(enriched_bank) < min(6, len(candidates)):
        enriched_bank = candidates[:top_k_bank]

    if len(neutral_pool) < 6:
        # Fallback on tiny smoke datasets: non-top half of eligible multi-atom motifs
        enriched_ids = {r["tid"] for r in enriched_bank[:6]}
        neutral_pool = [r for r in candidates if r["tid"] not in enriched_ids] or candidates[-6:]

    return {
        "corpus_mean_score": round(float(scores.mean()), 4),
        "top_1pct_mean_score": round(float(scores[top_indices].mean()), 4),
        "top_1pct_threshold": round(float(scores[top_indices].min()), 4),
        "min_support_used": min_support,
        "enriched_bank": enriched_bank,
        "random_control_pool": neutral_pool[:max(top_k_bank, 20)],
    }


def compute_internal_diversity(smiles_list: list[str], max_eval: int = 100) -> float:
    """Mean pairwise `1 - Tanimoto(ECFP4)` over up to `max_eval` top unique molecules."""
    cands = smiles_list[:max_eval]
    fps = []
    for s in cands:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048))
    if len(fps) < 2:
        return 0.0
    sims = []
    for i in range(len(fps)):
        s_row = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])
        sims.extend(s_row)
    return float(1.0 - np.mean(sims)) if sims else 0.0
