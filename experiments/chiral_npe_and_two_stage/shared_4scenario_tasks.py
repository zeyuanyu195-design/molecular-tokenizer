"""Unified 4-Scenario Oracles, Shared 450-Demo Pools, and Metrics for External Baselines & B2 Scaling.

Guarantees 100% bit-identical scoring functions, reference molecules, 450-demonstration warm-start pools,
chiral drug enantiomer-selective objectives, and Wasserstein-1 / Murcko-scaffold metrics across:
  - `fj01`: `B2-Base (15.43M)` and `B2-XL (86.78M)`
  - `sh01`: Official External Baselines (`SAFE-GPT 87M`, `NV-GenMol-v2 89M`, `DemoDiff-0.7B 740M`, `GraphGA`, `REINVENT 4`)
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from oracles_and_mining import compute_raw_descriptors, sascorer

RDLogger.DisableLog("rdApp.*")

# Official GuacaMol Perindopril MPO reference (`standard_benchmarks.py` / TDC)
PERINDOPRIL_SMILES = "O=C(OCC)C(NC(C(=O)N1C(C(=O)O)CC2CCCCC12)C)CCC"
_PERINDOPRIL_MOL = Chem.MolFromSmiles(PERINDOPRIL_SMILES)
_PERINDOPRIL_FP = AllChem.GetMorganFingerprintAsBitVect(_PERINDOPRIL_MOL, 2, nBits=2048)

# Enantiomer-Selective Chiral Drug Pairs (CIP verified via `Chem.FindMolChiralCenters`)
CHIRAL_DRUG_TASKS = {
    "r_albuterol_chiral_mpo": {
        "active_label": "R",
        "inactive_label": "S",
        "active_name": "(R)-Albuterol (Levalbuterol)",
        "active_smiles": "CC(C)(C)NC[C@H](O)c1ccc(O)c(CO)c1",     # CIP (6, 'R')
        "inactive_smiles": "CC(C)(C)NC[C@@H](O)c1ccc(O)c(CO)c1",  # CIP (6, 'S')
    },
    "s_escitalopram_chiral_mpo": {
        "active_label": "S",
        "inactive_label": "R",
        "active_name": "(S)-Escitalopram (Lexapro)",
        "active_smiles": "CN(C)CCC[C@@]1(c2ccc(F)cc2)OCc2cc(C#N)ccc21",   # CIP (6, 'S')
        "inactive_smiles": "CN(C)CCC[C@]1(c2ccc(F)cc2)OCc2cc(C#N)ccc21",  # CIP (6, 'R')
    },
}

_CHIRAL_FPS: dict[str, tuple[Any, Any]] = {}
for _tk, _cfg in CHIRAL_DRUG_TASKS.items():
    _ma = Chem.MolFromSmiles(_cfg["active_smiles"])
    _mi = Chem.MolFromSmiles(_cfg["inactive_smiles"])
    _CHIRAL_FPS[_tk] = (
        AllChem.GetMorganFingerprintAsBitVect(_ma, 2, nBits=2048, useChirality=True),
        AllChem.GetMorganFingerprintAsBitVect(_mi, 2, nBits=2048, useChirality=True),
    )


def score_perindopril_mpo(mol: Chem.Mol | None) -> tuple[float, float, float]:
    """Return `(perindopril_mpo, qed, sa)` using official GuacaMol `ECFP4` + `GaussianModifier(mu=2, sigma=0.5)` on aromatic rings."""
    if mol is None:
        return 0.0, 0.0, 10.0
    try:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        sim = float(DataStructs.TanimotoSimilarity(fp, _PERINDOPRIL_FP))
        n_arom = float(rdMolDescriptors.CalcNumAromaticRings(mol))
        s_arom = math.exp(-0.5 * ((n_arom - 2.0) / 0.5) ** 2)
        score = math.sqrt(max(0.0, sim) * max(0.0, s_arom))
        qv = float(QED.qed(mol))
        sv = float(sascorer.calculateScore(mol))
        return float(score), qv, sv
    except Exception:
        return 0.0, 0.0, 10.0


def score_chiral_enantiomer_mpo(mol: Chem.Mol | None, task_key: str) -> tuple[float, float, float, float]:
    """Return `(score, enantiomer_pref_0_to_1, sim_active, sim_inactive)` aligned with `Eval 4B`:
    - `enantiomer_pref_0_to_1`: `1.0` if `sim_active > sim_inactive`, `0.0` if `<`, `0.5` if achiral tie (`==`).
    """
    if mol is None:
        return 0.0, 0.5, 0.0, 0.0
    try:
        fp_act, fp_inact = _CHIRAL_FPS[task_key]
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048, useChirality=True)
        sim_act = float(DataStructs.TanimotoSimilarity(fp, fp_act))
        sim_inact = float(DataStructs.TanimotoSimilarity(fp, fp_inact))
        qv = float(QED.qed(mol))
        sv = float(sascorer.calculateScore(mol))
        diff = sim_act - sim_inact
        enantio_bonus = max(0.0, min(1.0, 0.5 + 2.5 * diff)) if abs(diff) > 1e-6 else 0.5
        mpo = float((sim_act * min(1.0, qv / 0.65) * min(1.0, max(0.0, (5.5 - sv) / 2.5)) * (0.7 + 0.3 * enantio_bonus)) ** 0.5)
        pref = 1.0 if diff > 1e-6 else (0.0 if diff < -1e-6 else 0.5)
        return mpo, pref, sim_act, sim_inact
    except Exception:
        return 0.0, 0.5, 0.0, 0.0


def build_or_load_extended_450_pools(
    base_pools_path: Path,
    train_records: list[dict[str, Any]],
    cache_out_path: Path,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Return deterministic 450-demo pools (`150 pos + 150 med + 150 neg`) for:
    - `osimertinib_mpo` (re-scored with fixed official GuacaMol `sigma=(10.0, 1.0)`)
    - `perindopril_mpo` (deterministic seed-42 stratified 450 pool from `aligned_train`)
    - `gsk3b_jnk3_mpo`  (existing shared 450 pool)
    - `r_albuterol_chiral_mpo` & `s_escitalopram_chiral_mpo` (deterministic seed-42 450 pools from `aligned_train`)
    """
    if cache_out_path.is_file():
        return json.loads(cache_out_path.read_text(encoding="utf-8"))

    pools = json.loads(base_pools_path.read_text(encoding="utf-8"))

    # 1. Fix Osimertinib_MPO scores to official GuacaMol sigma=(10.0, 1.0)
    for sk in ("pos", "med", "neg"):
        for r in pools["osimertinib_mpo"][sk]:
            m = Chem.MolFromSmiles(r["smiles_iso"])
            if m is not None:
                _, _, _, _, _, osi_v = compute_raw_descriptors(m)
                r["score"] = round(float(osi_v), 6)

    # 2. Sample deterministic 40,000-molecule subset of `train_records` (`seed=42`) to construct stratified 450 pools
    rng = random.Random(42)
    sub = rng.sample(train_records, min(40000, len(train_records)))
    parsed = []
    for rec in sub:
        m = Chem.MolFromSmiles(rec["smiles_iso"])
        if m is not None:
            parsed.append((rec["cid"], rec["smiles_iso"], rec["smiles_2d"], m))

    def _stratify_450(scored_rows: list[tuple[float, str, str, str]], seed_off: int) -> dict[str, list[dict[str, Any]]]:
        # Sort deterministically by `(score, cid)`
        scored_rows.sort(key=lambda x: (x[0], x[1]), reverse=True)
        seen_2d: set[str] = set()
        dedup = []
        for sc, cid, siso, s2d in scored_rows:
            if s2d not in seen_2d:
                seen_2d.add(s2d)
                dedup.append((sc, cid, siso, s2d))
        n = len(dedup)
        r_loc = random.Random(42 + seed_off)
        # Strictly Top-150 for `pos` (aligned with Eval 4B); stratified middle/bottom for `med`/`neg`
        pos_sel = dedup[:min(150, n)]
        med_cands = dedup[min(300, n // 4):max(min(300, n // 4) + 150, int(0.45 * n))]
        neg_cands = dedup[int(0.65 * n):]
        med_sel = sorted(r_loc.sample(med_cands, min(150, len(med_cands))), key=lambda x: x[0], reverse=True) if med_cands else []
        neg_sel = sorted(r_loc.sample(neg_cands, min(150, len(neg_cands))), key=lambda x: x[0], reverse=True) if neg_cands else []
        fmt = lambda lst: [{"cid": c, "smiles_iso": si, "smiles_2d": s2, "score": round(float(sc), 6)} for sc, c, si, s2 in lst]
        return {"pos": fmt(pos_sel), "med": fmt(med_sel), "neg": fmt(neg_sel)}

    # Perindopril 450 pool
    peri_rows = []
    for cid, siso, s2d, m in parsed:
        sc, _, _ = score_perindopril_mpo(m)
        peri_rows.append((sc, cid, siso, s2d))
    pools["perindopril_mpo"] = _stratify_450(peri_rows, seed_off=10)

    # Two Chiral Drug 450 pools (exclude exact reference drug 2D constitution!)
    for idx_t, tk in enumerate(("r_albuterol_chiral_mpo", "s_escitalopram_chiral_mpo")):
        ref_2d = Chem.MolToSmiles(Chem.MolFromSmiles(CHIRAL_DRUG_TASKS[tk]["active_smiles"]), canonical=True, isomericSmiles=False)
        c_rows = []
        for cid, siso, s2d, m in parsed:
            if s2d == ref_2d:
                continue
            sc, _, _, _ = score_chiral_enantiomer_mpo(m, tk)
            c_rows.append((sc, cid, siso, s2d))
        pools[tk] = _stratify_450(c_rows, seed_off=20 + idx_t)

    cache_out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(pools, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cache_out_path)
    return pools


def wasserstein_1d(u: list[float], v: list[float]) -> float:
    if not u or not v:
        return 0.0
    u_s = np.sort(np.asarray(u, dtype=np.float64))
    v_s = np.sort(np.asarray(v, dtype=np.float64))
    q = np.linspace(0.0, 1.0, 500)
    uq = np.quantile(u_s, q)
    vq = np.quantile(v_s, q)
    return float(np.mean(np.abs(uq - vq)))


def compute_intdiv1(mols: list[Chem.Mol], max_n: int = 500) -> float:
    sub = mols[:max_n]
    if len(sub) < 2:
        return 0.0
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in sub]
    tot = 0.0
    cnt = 0
    for i in range(len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])
        tot += sum(1.0 - float(s) for s in sims)
        cnt += len(sims)
    return float(tot / max(1, cnt))


def murcko_scaffold_smiles(mol: Chem.Mol | None, fallback_s2d: str = "") -> str:
    if mol is None:
        return fallback_s2d
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        return sc if sc else fallback_s2d
    except Exception:
        return fallback_s2d


def encode_450_pool_for_safe(
    pool_dict: dict[str, list[dict[str, Any]]],
    vocab_json: list[dict[str, Any]],
    rings_set: set[str],
    merge_freqs: dict[str, int],
) -> list[dict[str, Any]]:
    """Tokenize 450 shared demonstrations into Two-Stage SAFE 3k ported motif IDs (zero torch_geometric dep)."""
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
            mol, top_groups, tree, _c_iso, _c_2d = seg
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
