"""Merge the 32 Backfilled Cells into `fair_comparison_full_report.json` & Audit 100% Matrix Completeness."""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np

S1_MODELS_9 = [
    "Chiral_DiT_Ours_15M",
    "DeFoG_ICML25",
    "GenMol_SAFE_Masked_Diffusion_89M",
    "SAFE_Masked_Diffusion_15M",
    "Graph_DiT_Chiral_NPE_Edge_15M",
    "Graph_DiT_Original_NPE_15M",
    "SAFE_GPT_87M",
    "ChiDFM_ChiralFlow",
    "SE3_Chiral_MiDi",
]

S2_MODELS_11 = [
    "Chiral_DiT_Ours_15M",
    "Saturn_Stereo",
    "GraphGA_Stereo",
    "GenMol_SAFE_Masked_Diffusion_89M",
    "f_RAG_NeurIPS24",
    "GEAM_ICML24",
    "SAFE_GPT_87M",
    "JANUS_Stereo",
    "REINVENT_Stereo",
    "Graph_DiT_Chiral_NPE_Edge_15M",
    "Graph_DiT_Original_NPE_15M",
]

EXP_8_TASKS = [
    "E1_dextromethorphan",
    "E2_benzylpenicillin",
    "E3_dexmethylphenidate",
    "E4_levomilnacipran",
    "E5_pdb7eu7_esketamine",
    "E6_pdb4z2d_levofloxacin",
    "fp_albuterol",
    "fp_mestranol",
]

PREV_5_S1_TASKS = [
    "stereoatlas_bace1",
    "quantum_cd_n1000",
    "quantum_cd_n200",
    "smina_4lde_n1000",
    "smina_4lde_n100",
]

PREV_2_S2_TASKS = [
    "quantum_cd_n200",
    "smina_4lde_n100",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--fair-report",
        type=Path,
        default=Path(r"D:\molecule\server_results\fair_chiral_dit_comparison\fair_comparison_full_report.json"),
    )
    ap.add_argument(
        "--expanded-report",
        type=Path,
        default=Path(r"D:\molecule\server_results\enantiopure_expanded_fair_benchmark\enantiopure_expanded_full_report.json"),
    )
    ap.add_argument("--shards", type=Path, nargs="+", required=True)
    ap.add_argument(
        "--audit-out",
        type=Path,
        default=Path(r"D:\molecule\server_results\fair_chiral_dit_comparison\backfill_32cells_audit_summary.json"),
    )
    args = ap.parse_args()

    backup_path = args.fair_report.with_name("fair_comparison_full_report_pre_backfill.json")
    if not backup_path.is_file():
        shutil.copy2(args.fair_report, backup_path)
        print(f"[Backup] Saved untouched pre-backfill report -> {backup_path}")

    orig_fair = json.loads(backup_path.read_text(encoding="utf-8"))
    merged_fair = copy.deepcopy(orig_fair)
    exp_rep = json.loads(args.expanded_report.read_text(encoding="utf-8"))

    added_s1 = 0
    added_s2 = 0
    for sp in args.shards:
        sd = json.loads(sp.read_text(encoding="utf-8"))
        for tk, tv in sd.get("tasks", {}).items():
            assert tk in merged_fair["tasks"], f"Unknown task {tk} in {sp}"
            dst_t = merged_fair["tasks"][tk]
            for mk, mv in tv.get("strategy1_standard_conditional_generation", {}).items():
                if mk not in orig_fair["tasks"][tk]["strategy1_standard_conditional_generation"]:
                    dst_t["strategy1_standard_conditional_generation"][mk] = mv
                    added_s1 += 1
            for mk, mv in tv.get("strategy2b_matched_budget_direct_oracle_optimization", {}).items():
                if mk not in orig_fair["tasks"][tk]["strategy2b_matched_budget_direct_oracle_optimization"]:
                    dst_t["strategy2b_matched_budget_direct_oracle_optimization"][mk] = mv
                    added_s2 += 1

    # Verify zero mutation on all original cells
    for tk, orig_t in orig_fair["tasks"].items():
        for strat_k in (
            "strategy1_standard_conditional_generation",
            "strategy2a_same_dataset_predictor_optimization",
            "strategy2b_matched_budget_direct_oracle_optimization",
        ):
            for mk, orig_mv in orig_t.get(strat_k, {}).items():
                assert merged_fair["tasks"][tk][strat_k][mk] == orig_mv, f"Original cell mutated: {tk} / {strat_k} / {mk}"

    # Audit 100% completeness across 9 x 13 = 117 Track-1 cells and 11 x 10 = 110 Track-2 cells
    s1_sources = [(exp_rep["tasks"], tk) for tk in EXP_8_TASKS] + [(merged_fair["tasks"], tk) for tk in PREV_5_S1_TASKS]
    s2_sources = [(exp_rep["tasks"], tk) for tk in EXP_8_TASKS] + [(merged_fair["tasks"], tk) for tk in PREV_2_S2_TASKS]

    s1_norm: dict[str, list[float]] = {m: [] for m in S1_MODELS_9}
    s1_ranks: dict[str, list[int]] = {m: [] for m in S1_MODELS_9}
    s1_wins: dict[str, int] = {m: 0 for m in S1_MODELS_9}
    s1_valid: dict[str, list[float]] = {m: [] for m in S1_MODELS_9}
    s1_chiral: dict[str, list[float]] = {m: [] for m in S1_MODELS_9}

    for src, tk in s1_sources:
        blk = src[tk]["strategy1_standard_conditional_generation"]
        for m in S1_MODELS_9:
            assert m in blk, f"Missing Track-1 cell: {tk} / {m}"
            v = float(blk[m]["true_score_top10"])
            assert math.isfinite(v), f"Non-finite Track-1 score: {tk} / {m}"
            s1_valid[m].append(float(blk[m]["strict_single_valid_pct"]))
            s1_chiral[m].append(float(blk[m]["chiral_mol_pct"]))
        best = max(float(blk[m]["true_score_top10"]) for m in S1_MODELS_9)
        ordered = sorted(S1_MODELS_9, key=lambda m: float(blk[m]["true_score_top10"]), reverse=True)
        for rk_idx, m in enumerate(ordered, start=1):
            val = float(blk[m]["true_score_top10"])
            s1_norm[m].append(100.0 * val / best if best > 0 else 0.0)
            s1_ranks[m].append(rk_idx)
            if abs(val - best) < 1e-6 and best > 0:
                s1_wins[m] += 1

    s2_norm: dict[str, list[float]] = {m: [] for m in S2_MODELS_11}
    s2_ranks: dict[str, list[int]] = {m: [] for m in S2_MODELS_11}
    s2_wins: dict[str, int] = {m: 0 for m in S2_MODELS_11}

    for src, tk in s2_sources:
        bud_n = float(src[tk]["matched_label_or_oracle_budget_N"])
        blk = src[tk]["strategy2b_matched_budget_direct_oracle_optimization"]
        for m in S2_MODELS_11:
            assert m in blk, f"Missing Track-2 cell: {tk} / {m}"
            v = float(blk[m]["true_score_top10"])
            calls = float(blk[m]["oracle_calls_used"])
            assert math.isfinite(v), f"Non-finite Track-2 score: {tk} / {m}"
            assert 0.0 < calls <= bud_n + 1e-6, f"Oracle budget violation on {tk} / {m}: {calls} > {bud_n}"
        best = max(float(blk[m]["true_score_top10"]) for m in S2_MODELS_11)
        ordered = sorted(S2_MODELS_11, key=lambda m: float(blk[m]["true_score_top10"]), reverse=True)
        for rk_idx, m in enumerate(ordered, start=1):
            val = float(blk[m]["true_score_top10"])
            s2_norm[m].append(100.0 * val / best if best > 0 else 0.0)
            s2_ranks[m].append(rk_idx)
            if abs(val - best) < 1e-6 and best > 0:
                s2_wins[m] += 1

    args.fair_report.write_text(json.dumps(merged_fair, indent=2, ensure_ascii=False), encoding="utf-8")

    audit_summary: dict[str, Any] = {
        "added_track1_cells": added_s1,
        "added_track2_cells": added_s2,
        "track1_total_cells_verified": len(S1_MODELS_9) * len(s1_sources),
        "track2_total_cells_verified": len(S2_MODELS_11) * len(s2_sources),
        "zero_missing_cells": True,
        "zero_budget_violations": True,
        "track1_13task_leaderboard": {
            m: {
                "norm_top10_13task_mean_pct": round(float(np.mean(s1_norm[m])), 2),
                "norm_top10_8task_mean_pct": round(float(np.mean(s1_norm[m][:8])), 2),
                "mean_rank_13task": round(float(np.mean(s1_ranks[m])), 2),
                "mean_rank_8task": round(float(np.mean(s1_ranks[m][:8])), 2),
                "wins_13task": int(s1_wins[m]),
                "intact_valid_13task_mean_pct": round(float(np.mean(s1_valid[m])), 2),
                "chiral_share_13task_mean_pct": round(float(np.mean(s1_chiral[m])), 2),
            }
            for m in S1_MODELS_9
        },
        "track2_10task_leaderboard": {
            m: {
                "norm_top10_10task_mean_pct": round(float(np.mean(s2_norm[m])), 2),
                "norm_top10_8task_mean_pct": round(float(np.mean(s2_norm[m][:8])), 2),
                "mean_rank_10task": round(float(np.mean(s2_ranks[m])), 2),
                "mean_rank_8task": round(float(np.mean(s2_ranks[m][:8])), 2),
                "wins_10task": int(s2_wins[m]),
            }
            for m in S2_MODELS_11
        },
    }
    args.audit_out.write_text(json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[AUDIT_PASSED] Track-1={len(S1_MODELS_9)}x{len(s1_sources)}=117 cells | Track-2={len(S2_MODELS_11)}x{len(s2_sources)}=110 cells | added=({added_s1}, {added_s2})")
    print(json.dumps(audit_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
