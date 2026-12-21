"""Aggregate `overnight_master_report.json` from the 6-stage H100 scaling & literature benchmark suite
into clean macro-averaged tables (`overnight_aggregated_summary.json`) and a concise Chinese report
(`OVERNIGHT_H100_SCALING_AND_BENCHMARKS_ZH.md`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _safe_get(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def summarize_overnight_report(raw: dict[str, Any]) -> dict[str, Any]:
    stages = raw.get("stages", {})
    st0 = stages.get("stage0_literature_baselines", {})
    st1 = stages.get("stage1_b2_xl_2p5m", {})
    st2 = stages.get("stage2_b2_xl_multim", {})
    st3 = stages.get("stage3_b2_xxl_multim", {})
    st4 = stages.get("stage4_vocab_granularity_models", {})
    st5 = stages.get("stage5_3d_docking_and_enantioselectivity", {})
    tok_aud = stages.get("tokenizer_vocab_and_multichiral_audit", {})

    # 1. Collect GenMol Table 2 (SAFE-DRUGS 5-mode) macro averages across all evaluated models
    t2_models: dict[str, dict[str, Any]] = {}
    for mk, mdata in st0.get("genmol_table2_5modes", {}).items():
        t2_models[mk] = mdata
    for sk, sdict in [("b2_xl_2p5m", st1), ("b2_xl_multim", st2), ("b2_xxl_multim", st3)]:
        t2_s = _safe_get(sdict, "eval", "genmol_table2_5modes")
        if isinstance(t2_s, dict) and t2_s:
            t2_models[sk] = t2_s

    t2_macro: dict[str, Any] = {}
    for mk, modes_d in t2_models.items():
        if not modes_d:
            continue
        vals_list = list(modes_d.values())
        t2_macro[mk] = {
            "per_mode": modes_d,
            "macro_validity_pct": round(float(np.mean([v.get("validity_pct", 0.0) for v in vals_list])), 2),
            "macro_strict_single_pct": round(float(np.mean([v.get("strict_single_pct", 0.0) for v in vals_list])), 2),
            "macro_anchor_match_pct": round(float(np.mean([v.get("anchor_match_pct", 0.0) for v in vals_list])), 2),
            "macro_chiral_anchor_retention_pct": round(float(np.mean([
                v.get("chiral_anchor_retention_pct", 0.0) for k_m, v in modes_d.items()
                if k_m != "superstructure_generation"
            ])), 2),
            "macro_quality_pct": round(float(np.mean([v.get("quality_pct", 0.0) for v in vals_list])), 2),
            "macro_diversity": round(float(np.mean([v.get("diversity", 0.0) for v in vals_list])), 3),
        }

    # 2. Collect Standard Distribution (`Morgan-FCD`, `SNN`, `Frag`, `Scaf`, `W1_SA`, `17-Filter`)
    dist_all: dict[str, Any] = dict(st0.get("standard_distribution", {}))
    for sk, sdict in [("b2_xl_2p5m", st1), ("b2_xl_multim", st2), ("b2_xxl_multim", st3)]:
        ds = _safe_get(sdict, "eval", "standard_distribution")
        if isinstance(ds, dict) and ds:
            dist_all[sk] = ds

    # 3. Collect PNAS Nexus 2025 Multi-Stereocenter (`Mestranol` 5-chiral + `>=3`-chiral shuffled assembly)
    pnas_all: dict[str, Any] = dict(st0.get("pnas25_multichiral", {}))
    for sk, sdict in [("b2_xl_2p5m", st1), ("b2_xl_multim", st2), ("b2_xxl_multim", st3)]:
        ps = _safe_get(sdict, "eval", "pnas25_multichiral")
        if isinstance(ps, dict) and ps:
            pnas_all[sk] = ps

    # 4. Data & Parameter Scaling Progression (`0.71M -> 2.50M -> ~6.2M -> XXL-197M`)
    scaling_rungs: dict[str, Any] = {}
    for sk, sdict in [("b2_xl_2p5m", st1), ("b2_xl_multim", st2), ("b2_xxl_multim", st3)]:
        if not sdict:
            continue
        ev4 = _safe_get(sdict, "eval", "four_scenarios", default={})
        scaling_rungs[sk] = {
            "n_train_molecules": sdict.get("n_train_molecules"),
            "params_total_millions": sdict.get("params_total_millions", 86.89),
            "stage1_best_val_nll": _safe_get(sdict, "stage1_train", "best_val_nll"),
            "stage2_best_val_loss": _safe_get(sdict, "stage2_train", "best_val_loss"),
            "assembly_general_top1_2d": _safe_get(ev4, "stage2_assembly", "general_unseen_test", "top1_2d_exact_rate"),
            "assembly_complex_ge14_top1_2d": _safe_get(ev4, "stage2_assembly", "complex_polycyclic_ge14_fragments", "top1_2d_exact_rate"),
            "assembly_complex_ge14_top8_2d": _safe_get(ev4, "stage2_assembly", "complex_polycyclic_ge14_fragments", "top8_2d_exact_rate"),
            "assembly_chiral_top1_exact": _safe_get(ev4, "stage2_assembly", "tetrahedral_chiral_unseen_test", "top1_tetrahedral_chiral_exact_rate"),
            "denovo_strict_single": _safe_get(ev4, "scenario1_denovo_and_inpainting", "denovo", "strict_single_component_valid_rate_mean"),
            "inpaint_k3": _safe_get(ev4, "scenario1_denovo_and_inpainting", "inpainting", "k=3", "co_retention_overall_rate"),
            "order_swap_gap": _safe_get(ev4, "scenario1_denovo_and_inpainting", "inpainting", "order_swap_k2", "mean_abs_pair_retention_gap"),
            "r_albuterol_top10": _safe_get(ev4, "scenario2_stereochemistry", "r_albuterol_chiral_mpo", "top10_mean"),
            "r_albuterol_pref": _safe_get(ev4, "scenario2_stereochemistry", "r_albuterol_chiral_mpo", "active_enantiomer_preference_mean"),
            "oneshot_osimertinib": _safe_get(ev4, "scenario3_oneshot_100calls", "osimertinib_mpo", "top10_mean"),
            "oneshot_perindopril": _safe_get(ev4, "scenario3_oneshot_100calls", "perindopril_mpo", "top10_mean"),
            "oneshot_dual_kinase": _safe_get(ev4, "scenario3_oneshot_100calls", "gsk3b_jnk3_mpo", "top10_mean"),
            "closedloop_perindopril": _safe_get(ev4, "scenario4_closedloop_2560budget", "perindopril_mpo", "top10_mean_mean"),
            "closedloop_dual_kinase": _safe_get(ev4, "scenario4_closedloop_2560budget", "gsk3b_jnk3_mpo", "top10_mean_mean"),
            "closedloop_dual_novel_scaffolds": _safe_get(ev4, "scenario4_closedloop_2560budget", "gsk3b_jnk3_mpo", "novel_quad_hit_unique_murcko_scaffolds_mean"),
        }

    # 5. Stage 5: 3D Docking Scaling (`LeadOpt`, `HitGen`, `Tartarus`) & 3D Enantioselectivity
    lead_raw = st5.get("genmol_lead_scaling", {})
    lead_summary: dict[str, Any] = {}
    all_lead_mks = sorted({mk for td in lead_raw.values() for mk in td.get("models", {})})
    for mk in all_lead_mks:
        d04_succ, d06_succ, strict_rates = [], [], []
        for td in lead_raw.values():
            sthr = float(td.get("sim_thr", 0.4))
            runs = list(td.get("models", {}).get(mk, {}).values())
            if not runs:
                continue
            for r in runs:
                strict_rates.append(100.0 * float(r.get("strict_single_rate", 0.0)))
                if sthr < 0.5:
                    d04_succ.append(100.0 if r.get("succeeded") else 0.0)
                else:
                    d06_succ.append(100.0 if r.get("succeeded") else 0.0)
        lead_summary[mk] = {
            "n_runs_d04": len(d04_succ),
            "n_runs_d06": len(d06_succ),
            "success_delta04_pct": round(float(np.mean(d04_succ)) if d04_succ else 0.0, 2),
            "success_delta06_pct": round(float(np.mean(d06_succ)) if d06_succ else 0.0, 2),
            "strict_single_pct": round(float(np.mean(strict_rates)) if strict_rates else 0.0, 2),
        }

    hit_raw = st5.get("genmol_hit_scaling", {})
    hit_summary: dict[str, Any] = {}
    all_hit_mks = sorted({mk for td in hit_raw.values() for mk in td.get("models", {})})
    for mk in all_hit_mks:
        t_nov, t_circ, t_scaf = [], [], []
        per_tgt = {}
        for gt, gd in hit_raw.items():
            runs = list(gd.get("models", {}).get(mk, {}).values())
            if not runs:
                continue
            nh = float(np.mean([r["novel_hit_ratio_pct"] for r in runs]))
            nc = float(np.mean([r["ncircles_hits"] for r in runs]))
            ns = float(np.mean([r["novel_hit_unique_scaffolds"] for r in runs]))
            per_tgt[gt] = {"novel_hit_ratio_pct": round(nh, 2), "ncircles_hits": round(nc, 1), "novel_scaffolds": round(ns, 1)}
            t_nov.append(nh)
            t_circ.append(nc)
            t_scaf.append(ns)
        hit_summary[mk] = {
            "macro_novel_hit_ratio_pct": round(float(np.mean(t_nov)) if t_nov else 0.0, 2),
            "macro_ncircles_hits": round(float(np.mean(t_circ)) if t_circ else 0.0, 1),
            "macro_novel_scaffolds": round(float(np.mean(t_scaf)) if t_scaf else 0.0, 1),
            "per_target": per_tgt,
        }

    tart_raw = st5.get("tartarus_scaling", {})
    tart_summary: dict[str, Any] = {}
    all_tart_mks = sorted({mk for td in tart_raw.values() for mk in td.get("models", {})})
    for mk in all_tart_mks:
        t500, t1500, p17 = [], [], []
        per_tgt = {}
        for tt, td in tart_raw.items():
            runs = list(td.get("models", {}).get(mk, {}).values())
            if not runs:
                continue
            v500 = float(np.mean([r["top10_mean_vina_kcal"] for r in runs]))
            f17 = 100.0 * float(np.mean([r["tartarus_17filter_pass_rate"] for r in runs]))
            r1500 = [r["by_budget"]["1500"]["top10_mean_vina_kcal"] for r in runs if "1500" in r.get("by_budget", {})]
            per_tgt[tt] = {
                "top10_500_kcal": round(v500, 2),
                "top10_1500_kcal": round(float(np.mean(r1500)), 2) if r1500 else None,
                "pass17_pct": round(f17, 1),
            }
            t500.append(v500)
            p17.append(f17)
            if r1500:
                t1500.append(float(np.mean(r1500)))
        tart_summary[mk] = {
            "macro_top10_500_kcal": round(float(np.mean(t500)) if t500 else 0.0, 2),
            "macro_top10_1500_kcal": round(float(np.mean(t1500)), 2) if t1500 else None,
            "macro_pass17_pct": round(float(np.mean(p17)) if p17 else 0.0, 1),
            "per_target": per_tgt,
        }

    return {
        "all_done": bool(raw.get("all_done", False)),
        "completed_stages": list(stages.keys()),
        "genmol_table2_macro": t2_macro,
        "standard_distribution": dist_all,
        "step_pareto": st0.get("step_pareto", {}),
        "pnas25_multichiral": pnas_all,
        "tokenizer_vocab_and_multichiral_audit": tok_aud,
        "scaling_rungs": scaling_rungs,
        "vocab_granularity_models": st4,
        "enantiomer_3d_selectivity": st5.get("enantiomer_3d_selectivity", {}),
        "docking_3d_scaling": {
            "genmol_lead_opt": lead_summary,
            "genmol_hit_gen": hit_summary,
            "tartarus": tart_summary,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    raw = json.loads(args.report.read_text(encoding="utf-8"))
    agg = summarize_overnight_report(raw)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Saved aggregated overnight summary ({len(agg['completed_stages'])} stages) -> {args.out_json}")


if __name__ == "__main__":
    main()
