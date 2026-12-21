"""Merge sharded 3D docking JSON reports across all servers (`sh01`, `fj01`, `h100`) into unified
10-model multi-seed summary tables (including `Tartarus` `500 -> 1,000 -> 1,500` budget convergence)
and generate `UNIFIED_3D_DOCKING_REPORT_ZH.md`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

MODEL_LABELS = {
    "b2_base": "Ours B2-Base (15.4M, 0-FT)",
    "b2_xl": "Ours B2-XL (86.9M, 0-FT)",
    "safe_gpt": "SAFE-GPT (87.3M, 1D-AR SAFE, 0-FT)",
    "genmol_v2": "NV-GenMol-v2 (89.0M, Default Pop100)",
    "genmol_v2_aligned": "NV-GenMol-v2 (89.0M, Aligned Top-24 + Gate)",
    "lstm_hc": "SMILES-LSTM-HC (GuacaMol Hill-Climb FT)",
    "reinvent4": "REINVENT 4 (Policy-Gradient RL FT)",
    "geam": "GEAM (ICML'24 FGIB-BRICS + SAC + GA)",
    "janus": "JANUS (Tartarus SELFIES-GA + MLP)",
    "graphga": "GraphGA (Atom/Bond GA, 0-Grad)",
}

MODELS_ORDER = [
    "safe_gpt",
    "genmol_v2",
    "genmol_v2_aligned",
    "reinvent4",
    "lstm_hc",
    "geam",
    "janus",
    "graphga",
    "b2_base",
    "b2_xl",
]

GENMOL_TARGETS = ["parp1", "fa7", "5ht1b", "braf", "jak2"]
TARTARUS_TARGETS = ["1syh", "4lde", "6y2f"]


def merge_reports(paths: list[Path]) -> dict[str, Any]:
    merged: dict[str, Any] = {
        "config": {},
        "genmol_lead_opt": {},
        "genmol_hit_gen": {},
        "tartarus_docking": {},
    }
    for p in paths:
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if not merged["config"]:
            merged["config"] = d.get("config", {})
        for sec in ("genmol_lead_opt", "genmol_hit_gen", "tartarus_docking"):
            for t_key, t_val in d.get(sec, {}).items():
                dst_t = merged[sec].setdefault(t_key, {k: v for k, v in t_val.items() if k != "models"})
                dst_m = dst_t.setdefault("models", {})
                for mk, mv in t_val.get("models", {}).items():
                    dm = dst_m.setdefault(mk, {"per_seed": {}})
                    for sd_k, sd_v in mv.get("per_seed", {}).items():
                        # Keep higher-budget Tartarus trajectory if both 500 and 1500/2000 exist
                        if sec == "tartarus_docking" and sd_k in dm["per_seed"]:
                            old_b = int(dm["per_seed"][sd_k].get("max_budget_evaluated", dm["per_seed"][sd_k].get("budget", 0)))
                            new_b = int(sd_v.get("max_budget_evaluated", sd_v.get("budget", 0)))
                            if new_b >= old_b:
                                dm["per_seed"][sd_k] = sd_v
                        else:
                            dm["per_seed"][sd_k] = sd_v
    return merged


def compute_aggregates(merged: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "completion_counts": {},
        "lead_opt_summary": {},
        "genmol_hit_summary": {},
        "genmol_hit_macro_5targets": {},
        "tartarus_summary": {},
        "tartarus_macro_3targets": {},
        "tartarus_budget_curve_macro": {},
    }

    n_lead_runs = sum(len(m["per_seed"]) for t in merged["genmol_lead_opt"].values() for m in t.get("models", {}).values())
    n_hit_runs = sum(len(m["per_seed"]) for t in merged["genmol_hit_gen"].values() for m in t.get("models", {}).values())
    n_tart_runs = sum(len(m["per_seed"]) for t in merged["tartarus_docking"].values() for m in t.get("models", {}).values())
    summary["completion_counts"] = {
        "lead_opt_runs_done": n_lead_runs,
        "lead_opt_runs_target_10models_3seed": 900,
        "genmol_hit_runs_done": n_hit_runs,
        "genmol_hit_runs_target_10models_3seed": 150,
        "tartarus_runs_done": n_tart_runs,
        "tartarus_runs_target_10models_3seed": 90,
    }

    # 1. GenMol Lead Optimization (30 tasks)
    lead_tasks = sorted(merged["genmol_lead_opt"].keys())
    for mk in MODELS_ORDER:
        succ_flags_all = []
        succ_d04, succ_d06 = [], []
        task_succ_any = 0
        gains_penalized = []
        best_kcal_succ = []
        strict_rates = []
        min_seeds = 99
        for tk in lead_tasks:
            td = merged["genmol_lead_opt"][tk]
            delta = float(td["sim_thr"])
            ps = td.get("models", {}).get(mk, {}).get("per_seed", {})
            min_seeds = min(min_seeds, len(ps))
            if not ps:
                continue
            s_runs = list(ps.values())
            if any(r.get("succeeded", False) for r in s_runs):
                task_succ_any += 1
            for r in s_runs:
                ok = 1.0 if r.get("succeeded", False) else 0.0
                succ_flags_all.append(ok)
                if delta < 0.5:
                    succ_d04.append(ok)
                else:
                    succ_d06.append(ok)
                gains_penalized.append(float(r.get("delta_ds_gain", 0.0)))
                strict_rates.append(float(r.get("strict_single_rate", 0.0)))
                if r.get("succeeded") and r.get("best_vina_kcal") is not None:
                    best_kcal_succ.append(float(r["best_vina_kcal"]))
        if not succ_flags_all:
            continue
        summary["lead_opt_summary"][mk] = {
            "label": MODEL_LABELS[mk],
            "min_seeds_per_task": 0 if min_seeds == 99 else min_seeds,
            "total_runs": len(succ_flags_all),
            "num_tasks_present": len(lead_tasks),
            "task_level_success_count": task_succ_any,
            "task_level_success_rate_pct": round(100.0 * task_succ_any / float(max(1, len(lead_tasks))), 2),
            "run_level_success_rate_pct": round(100.0 * float(np.mean(succ_flags_all)), 2),
            "run_success_delta04_pct": round(100.0 * float(np.mean(succ_d04)) if succ_d04 else 0.0, 2),
            "run_success_delta06_pct": round(100.0 * float(np.mean(succ_d06)) if succ_d06 else 0.0, 2),
            "mean_ds_gain_penalized_kcal": round(float(np.mean(gains_penalized)) if gains_penalized else 0.0, 3),
            "mean_best_vina_kcal_on_succeeded": round(float(np.mean(best_kcal_succ)) if best_kcal_succ else 0.0, 3),
            "strict_single_rate_pct": round(100.0 * float(np.mean(strict_rates)) if strict_rates else 0.0, 2),
        }

    # 2. GenMol / MOOD 5-Target De Novo Hit Generation
    for tgt in GENMOL_TARGETS:
        if tgt not in merged["genmol_hit_gen"]:
            continue
        summary["genmol_hit_summary"][tgt] = {}
        for mk in MODELS_ORDER:
            ps = list(merged["genmol_hit_gen"][tgt].get("models", {}).get(mk, {}).get("per_seed", {}).values())
            if not ps:
                continue
            summary["genmol_hit_summary"][tgt][mk] = {
                "n_seeds": len(ps),
                "novel_hit_ratio_pct_mean": round(float(np.mean([r["novel_hit_ratio_pct"] for r in ps])), 3),
                "novel_hit_ratio_pct_std": round(float(np.std([r["novel_hit_ratio_pct"] for r in ps])), 3),
                "strict_sa4_novel_hit_ratio_pct_mean": round(float(np.mean([r["strict_sa4_novel_hit_ratio_pct"] for r in ps])), 3),
                "strict_sa4_novel_hit_ratio_pct_std": round(float(np.std([r["strict_sa4_novel_hit_ratio_pct"] for r in ps])), 3),
                "novel_top5pct_ds_mean": round(float(np.mean([r["novel_top5pct_ds"] for r in ps])), 3),
                "novel_top5pct_ds_std": round(float(np.std([r["novel_top5pct_ds"] for r in ps])), 3),
                "ncircles_hits_mean": round(float(np.mean([r["ncircles_hits"] for r in ps])), 2),
                "novel_hit_unique_scaffolds_mean": round(float(np.mean([r["novel_hit_unique_scaffolds"] for r in ps])), 2),
                "strict_sa4_top10_ds_mean": round(float(np.mean([r["strict_sa4_top10_ds"] for r in ps])), 3),
                "strict_single_rate_pct_mean": round(100.0 * float(np.mean([r["strict_single_component_rate"] for r in ps])), 2),
            }

    for mk in MODELS_ORDER:
        t_rows = [summary["genmol_hit_summary"][t][mk] for t in GENMOL_TARGETS if t in summary["genmol_hit_summary"] and mk in summary["genmol_hit_summary"][t]]
        if len(t_rows) == len(GENMOL_TARGETS):
            summary["genmol_hit_macro_5targets"][mk] = {
                "min_seeds": min(r["n_seeds"] for r in t_rows),
                "macro_novel_hit_ratio_pct": round(float(np.mean([r["novel_hit_ratio_pct_mean"] for r in t_rows])), 3),
                "macro_strict_sa4_novel_hit_ratio_pct": round(float(np.mean([r["strict_sa4_novel_hit_ratio_pct_mean"] for r in t_rows])), 3),
                "macro_novel_top5pct_ds": round(float(np.mean([r["novel_top5pct_ds_mean"] for r in t_rows])), 3),
                "macro_ncircles_hits": round(float(np.mean([r["ncircles_hits_mean"] for r in t_rows])), 2),
                "macro_novel_hit_unique_scaffolds": round(float(np.mean([r["novel_hit_unique_scaffolds_mean"] for r in t_rows])), 2),
                "macro_strict_single_rate_pct": round(float(np.mean([r["strict_single_rate_pct_mean"] for r in t_rows])), 2),
            }

    # 3. Tartarus 3-Target Protein-Ligand Design (`500`-call baseline + `500/1000/1500/2000` curve)
    for tgt in TARTARUS_TARGETS:
        if tgt not in merged["tartarus_docking"]:
            continue
        summary["tartarus_summary"][tgt] = {}
        for mk in MODELS_ORDER:
            ps_raw = list(merged["tartarus_docking"][tgt].get("models", {}).get(mk, {}).get("per_seed", {}).values())
            if not ps_raw:
                continue
            ps500 = [r.get("by_budget", {}).get("500", r) for r in ps_raw]
            entry: dict[str, Any] = {
                "n_seeds": len(ps500),
                "top1_vina_kcal_mean": round(float(np.mean([r["top1_vina_kcal"] for r in ps500])), 3),
                "top1_vina_kcal_std": round(float(np.std([r["top1_vina_kcal"] for r in ps500])), 3),
                "top10_vina_kcal_mean": round(float(np.mean([r["top10_mean_vina_kcal"] for r in ps500])), 3),
                "top10_vina_kcal_std": round(float(np.std([r["top10_mean_vina_kcal"] for r in ps500])), 3),
                "tartarus_17filter_pass_pct_mean": round(100.0 * float(np.mean([r["tartarus_17filter_pass_rate"] for r in ps500])), 2),
                "top10_sa_mean": round(float(np.mean([r["top10_mean_sa"] for r in ps500])), 2),
                "top10_qed_mean": round(float(np.mean([r["top10_mean_qed"] for r in ps500])), 3),
                "novel_top1pct_hits_mean": round(float(np.mean([r["novel_top1pct_hit_count"] for r in ps500])), 2),
                "novel_top1pct_scaffolds_mean": round(float(np.mean([r["novel_top1pct_hit_unique_scaffolds"] for r in ps500])), 2),
                "top100_unique_scaffolds_mean": round(float(np.mean([r["top100_unique_scaffolds"] for r in ps500])), 2),
                "by_budget": {},
            }
            for b_str in ("500", "1000", "1500", "2000"):
                sub_list = [
                    r["by_budget"][b_str]
                    for r in ps_raw
                    if "by_budget" in r and b_str in r["by_budget"]
                ]
                if not sub_list and b_str == "500":
                    sub_list = ps500
                if sub_list:
                    entry["by_budget"][b_str] = {
                        "n_seeds": len(sub_list),
                        "top10_vina_kcal_mean": round(float(np.mean([x["top10_mean_vina_kcal"] for x in sub_list])), 3),
                        "top1_vina_kcal_mean": round(float(np.mean([x["top1_vina_kcal"] for x in sub_list])), 3),
                        "top10_sa_mean": round(float(np.mean([x["top10_mean_sa"] for x in sub_list])), 2),
                        "novel_top1pct_hits_mean": round(float(np.mean([x["novel_top1pct_hit_count"] for x in sub_list])), 2),
                        "novel_top1pct_scaffolds_mean": round(float(np.mean([x["novel_top1pct_hit_unique_scaffolds"] for x in sub_list])), 2),
                    }
            summary["tartarus_summary"][tgt][mk] = entry

    for mk in MODELS_ORDER:
        t_rows = [summary["tartarus_summary"][t][mk] for t in TARTARUS_TARGETS if t in summary["tartarus_summary"] and mk in summary["tartarus_summary"][t]]
        if len(t_rows) == len(TARTARUS_TARGETS):
            summary["tartarus_macro_3targets"][mk] = {
                "min_seeds": min(r["n_seeds"] for r in t_rows),
                "macro_top1_vina_kcal": round(float(np.mean([r["top1_vina_kcal_mean"] for r in t_rows])), 3),
                "macro_top10_vina_kcal": round(float(np.mean([r["top10_vina_kcal_mean"] for r in t_rows])), 3),
                "macro_tartarus_17filter_pass_pct": round(float(np.mean([r["tartarus_17filter_pass_pct_mean"] for r in t_rows])), 2),
                "macro_top10_sa": round(float(np.mean([r["top10_sa_mean"] for r in t_rows])), 2),
                "macro_top10_qed": round(float(np.mean([r["top10_qed_mean"] for r in t_rows])), 3),
                "macro_top100_unique_scaffolds": round(float(np.mean([r["top100_unique_scaffolds_mean"] for r in t_rows])), 2),
                "sum_novel_top1pct_hits": round(float(np.sum([r["novel_top1pct_hits_mean"] for r in t_rows])), 2),
                "sum_novel_top1pct_scaffolds": round(float(np.sum([r["novel_top1pct_scaffolds_mean"] for r in t_rows])), 2),
            }
            curve_mk = {}
            for b_str in ("500", "1000", "1500", "2000"):
                b_rows = [r["by_budget"][b_str] for r in t_rows if b_str in r.get("by_budget", {})]
                if len(b_rows) == len(TARTARUS_TARGETS):
                    curve_mk[b_str] = {
                        "min_seeds": min(x["n_seeds"] for x in b_rows),
                        "macro_top10_vina_kcal": round(float(np.mean([x["top10_vina_kcal_mean"] for x in b_rows])), 3),
                        "macro_top1_vina_kcal": round(float(np.mean([x["top1_vina_kcal_mean"] for x in b_rows])), 3),
                        "macro_top10_sa": round(float(np.mean([x["top10_sa_mean"] for x in b_rows])), 2),
                        "sum_novel_top1pct_hits": round(float(np.sum([x["novel_top1pct_hits_mean"] for x in b_rows])), 2),
                    }
            if curve_mk:
                summary["tartarus_budget_curve_macro"][mk] = curve_mk

    merged["aggregated_summary"] = summary
    return merged


def write_markdown_report(merged: dict[str, Any], md_path: Path) -> None:
    s = merged["aggregated_summary"]
    cc = s["completion_counts"]
    lines = [
        "# GenMol (ICML 2025) 与 Tartarus (NeurIPS 2023) 10 模型真实 3D 蛋白对接基准完整实测报告",
        "",
        f"- 当前已完成运行组数：先导优化 `{cc['lead_opt_runs_done']}/{cc['lead_opt_runs_target_10models_3seed']}` | "
        f"5 靶点从头苗头发现 `{cc['genmol_hit_runs_done']}/{cc['genmol_hit_runs_target_10models_3seed']}` | "
        f"Tartarus 3 靶点物理对接 `{cc['tartarus_runs_done']}/{cc['tartarus_runs_target_10models_3seed']}`",
        "",
        "## 一（A）、Tartarus (NeurIPS 2023) 3 靶点物理对接 + 17 项严苛药化与 3D UFF 力场过滤（`500` 次低评估预算，检验样本效率）",
        "",
        "| 模型 | `1SYH` Top-10 / Top-1 (kcal/mol ↓) | `4LDE` Top-10 / Top-1 (kcal/mol ↓) | `6Y2F` Top-10 / Top-1 (kcal/mol ↓) | **3 靶点平均 Top-10 (↓)** | 17 项过滤通过率 | Top-10 平均 SA (↓) | 3 靶点新颖 Top-1% 命中 (骨架) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mk in MODELS_ORDER:
        tm = s["tartarus_macro_3targets"].get(mk, {})
        t1 = s["tartarus_summary"].get("1syh", {}).get(mk, {})
        t2 = s["tartarus_summary"].get("4lde", {}).get(mk, {})
        t3 = s["tartarus_summary"].get("6y2f", {}).get(mk, {})
        if not tm:
            continue
        lines.append(
            f"| **{MODEL_LABELS[mk]}** | "
            f"`{t1.get('top10_vina_kcal_mean', 0):.2f}` / `{t1.get('top1_vina_kcal_mean', 0):.2f}` | "
            f"`{t2.get('top10_vina_kcal_mean', 0):.2f}` / `{t2.get('top1_vina_kcal_mean', 0):.2f}` | "
            f"`{t3.get('top10_vina_kcal_mean', 0):.2f}` / `{t3.get('top1_vina_kcal_mean', 0):.2f}` | "
            f"**`{tm.get('macro_top10_vina_kcal', 0):.2f}`** | "
            f"`{tm.get('macro_tartarus_17filter_pass_pct', 0):.1f}%` | "
            f"`{tm.get('macro_top10_sa', 0):.2f}` | "
            f"`{tm.get('sum_novel_top1pct_hits', 0):.1f}` (`{tm.get('sum_novel_top1pct_scaffolds', 0):.1f}`) |"
        )

    if any("1500" in v or "1000" in v for v in s["tartarus_budget_curve_macro"].values()):
        lines += [
            "",
            "## 一（B）、Tartarus 评估预算扩展收敛曲线（`500 -> 1,000 -> 1,500` 次在线评估，检验高预算下演化/RL 基线追赶趋势）",
            "",
            "| 模型 | `500` 次 3 靶点均值 Top-10 | `1,000` 次 3 靶点均值 Top-10 | `1,500` 次 3 靶点均值 Top-10 (Top-1) | `1,500` 次新颖 Top-1% 命中总数 | `1,500` 次平均 SA (↓) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for mk in MODELS_ORDER:
            cm = s["tartarus_budget_curve_macro"].get(mk, {})
            if "1000" not in cm and "1500" not in cm:
                continue
            b5 = cm.get("500", {})
            b10 = cm.get("1000", {})
            b15 = cm.get("1500", cm.get("2000", b10))
            lines.append(
                f"| **{MODEL_LABELS[mk]}** | `{b5.get('macro_top10_vina_kcal', 0):.2f}` | "
                f"`{b10.get('macro_top10_vina_kcal', 0):.2f}` | "
                f"**`{b15.get('macro_top10_vina_kcal', 0):.2f}`** (`{b15.get('macro_top1_vina_kcal', 0):.2f}`) | "
                f"`{b15.get('sum_novel_top1pct_hits', 0):.1f}` | `{b15.get('macro_top10_sa', 0):.2f}` |"
            )

    lines += [
        "",
        "## 二、GenMol / MOOD / GEAM 5 靶点从头多约束苗头发现 (`3,000` 次零热启动评估/种子, `ZINC250k Tanimoto < 0.4`)",
        "",
        "| 模型 | `parp1` Novel Hit % | `fa7` Novel Hit % | `5ht1b` Novel Hit % | `braf` Novel Hit % | `jak2` Novel Hit % | **5 靶点平均 Novel Hit % (SA<=4 严格版)** | **平均 `#Circles` 多样性** | **平均新颖命中唯一骨架数** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mk in MODELS_ORDER:
        gm = s["genmol_hit_macro_5targets"].get(mk, {})
        if not gm:
            continue
        vals = [s["genmol_hit_summary"].get(t, {}).get(mk, {}).get("novel_hit_ratio_pct_mean", 0.0) for t in GENMOL_TARGETS]
        lines.append(
            f"| **{MODEL_LABELS[mk]}** | "
            + " | ".join(f"`{v:.2f}%`" for v in vals)
            + f" | **`{gm['macro_novel_hit_ratio_pct']:.2f}%`** (`{gm['macro_strict_sa4_novel_hit_ratio_pct']:.2f}%`) | "
            f"**`{gm['macro_ncircles_hits']:.1f}`** | **`{gm['macro_novel_hit_unique_scaffolds']:.1f}`** |"
        )

    lines += [
        "",
        "## 三、GenMol (ICML 2025 Section 5.4 / Table 4) 30 项活性先导化合物 3D 对接优化 (`1,000` 次评估/任务, `QED >= 0.6, SA <= 4.0, SIM >= δ, DS > DS_seed`)",
        "",
        "| 模型 | `δ = 0.4` 成功率 (宽松骨架跃迁) | `δ = 0.6` 成功率 (紧邻母核微调) | 全 30 项单次运行成功率 | 任务级达成数 (/30) | 成功任务最优亲和力均值 (kcal/mol ↓) | 严格无后处理单连通率 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mk in MODELS_ORDER:
        lo = s["lead_opt_summary"].get(mk, {})
        if not lo:
            continue
        lines.append(
            f"| **{MODEL_LABELS[mk]}** | `{lo['run_success_delta04_pct']:.1f}%` | `{lo['run_success_delta06_pct']:.1f}%` | "
            f"`{lo['run_level_success_rate_pct']:.1f}%` | `{lo['task_level_success_count']}/30` (`{lo['task_level_success_rate_pct']:.1f}%`) | "
            f"`{lo['mean_best_vina_kcal_on_succeeded']:.2f}` | `{lo['strict_single_rate_pct']:.1f}%` |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    out_dir = Path(sys.argv[1])
    in_paths = [Path(p) for p in sys.argv[2:]]
    m = compute_aggregates(merge_reports(in_paths))
    out_json = out_dir / "unified_3d_docking_report.json"
    out_md = out_dir / "UNIFIED_3D_DOCKING_REPORT_ZH.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(m, out_md)
    print(f"[AGGREGATED] Saved {out_json} and {out_md}")
    print(json.dumps(m["aggregated_summary"]["completion_counts"], indent=2))
    print("=== TARTARUS MACRO 3 TARGETS (500 CALLS) ===")
    print(json.dumps(m["aggregated_summary"]["tartarus_macro_3targets"], indent=2))
    if m["aggregated_summary"]["tartarus_budget_curve_macro"]:
        print("=== TARTARUS MULTI-BUDGET CURVE ===")
        print(json.dumps(m["aggregated_summary"]["tartarus_budget_curve_macro"], indent=2))
    print("=== GENMOL HIT MACRO 5 TARGETS ===")
    print(json.dumps(m["aggregated_summary"]["genmol_hit_macro_5targets"], indent=2))
