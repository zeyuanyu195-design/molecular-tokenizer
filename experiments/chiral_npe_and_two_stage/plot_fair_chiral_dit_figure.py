"""Generate bright, light-palette 4-panel summary figures separated strictly by evaluation strategy.

Each panel summarizes ONE evaluation strategy on its own (zero cross-strategy mixing):
  - Panel a: Strategy 1 — Standard conditional generation (0 test-time scoring calls, all 7 tasks)
  - Panel b: Strategy 2A — Same-dataset predictor optimization (0 online scoring calls, all 6 tasks)
  - Panel c: Strategy 2B — Matched-budget direct scoring optimization (calls = N, all 4 tasks)
  - Panel d: Zero-scoring architecture capabilities & sulfoxide vocabulary boundary (all 4 tests)

Exports:
  - Source data CSV: fig_chiral_dit_source_data.csv
  - English publication bundle (183 mm): fig_chiral_dit_fair_comparison.{svg,pdf,tiff,png}
  - Plain-Chinese slide/report bundle (183 mm): Chiral_DiT按考法分开汇总四面板图.{pdf,png}
    and Chiral_DiT同预算对比四面板汇总图.{pdf,png}
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
import numpy as np

import os as _os
_SKILL_DIR = _os.environ.get("NATURE_FIGURE_SCRIPTS", "")
if _SKILL_DIR and Path(_SKILL_DIR).exists():
    if _SKILL_DIR not in sys.path:
        sys.path.insert(0, _SKILL_DIR)
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment  # type: ignore
except ImportError:
    def require_matplotlib_panel_alignment(*_args, **_kwargs):
        return None


# Bright, crisp light-theme palette matching the interactive UI (zero dark charcoal or swamp tones)
COLORS = {
    "Graph DiT (Orig NPE)": "#CBD5E1",
    "Graph DiT + Chiral NPE": "#3B82F6",
    "SAFE Diffusion (15.4M)": "#F59E0B",
    "GenMol (89M SAFE)": "#94A3B8",
    "REINVENT-Stereo": "#8B5CF6",
    "JANUS-Stereo": "#14B8A6",
    "Chiral DiT (Ours)": "#E03E3E",
}


def apply_style(lang: str = "en") -> None:
    fonts = (
        ["Microsoft YaHei", "SimHei", "Arial", "Helvetica", "sans-serif"]
        if lang == "zh"
        else ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"]
    )
    mpl.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "font.family": "sans-serif",
        "font.sans-serif": fonts,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 6.6,
        "axes.titlesize": 7.4,
        "axes.labelsize": 6.6,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "legend.fontsize": 6.0,
        "text.color": "#1E293B",
        "axes.labelcolor": "#334155",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "axes.edgecolor": "#94A3B8",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "legend.frameon": False,
    })


def add_panel_letter(ax: plt.Axes, letter: str) -> None:
    offset = ScaledTranslation(-26.0 / 72.0, 6.0 / 72.0, ax.figure.dpi_scale_trans)
    ax.text(
        0.0, 1.0, letter,
        transform=ax.transAxes + offset,
        fontsize=8.5,
        fontweight="bold",
        color="#0F172A",
        ha="left",
        va="bottom",
    )


def style_axes(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#F1F5F9", linewidth=0.75)
    ax.set_axisbelow(True)


def load_authoritative_data(fair_dir: Path, fp_dir: Path) -> dict:
    fair = json.loads((fair_dir / "fair_comparison_full_report.json").read_text(encoding="utf-8"))
    mod2 = json.loads((fp_dir / "module2_backbone_ablation_report.json").read_text(encoding="utf-8"))
    return {"fair": fair, "mod2": mod2}


def export_source_csv(data: dict, csv_path: Path) -> None:
    rows = []
    tasks = data["fair"]["tasks"]
    for tkey, tval in tasks.items():
        bud = tval["matched_label_or_oracle_budget_N"]
        for skey, slabel in (
            ("strategy1_standard_conditional_generation", "Strategy1_CondGen_0Calls"),
            ("strategy2a_same_dataset_predictor_optimization", "Strategy2A_Predictor_0OnlineCalls"),
            ("strategy2b_matched_budget_direct_oracle_optimization", "Strategy2B_DirectOracle_MatchedN"),
        ):
            sblock = tval.get(skey, {})
            for mkey, mval in sblock.items():
                rows.append({
                    "task": tkey,
                    "budget_N": bud,
                    "strategy": slabel,
                    "model": mkey,
                    "top10_mean": mval.get("true_score_top10", 0.0),
                    "top10_sd": mval.get("true_score_top10_std", 0.0),
                    "top1_mean": mval.get("true_score_top1", 0.0),
                    "valid_pct": mval.get("strict_single_valid_pct", 100.0),
                })
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["task", "budget_N", "strategy", "model", "top10_mean", "top10_sd", "top1_mean", "valid_pct"],
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_normalized_strategy_panel(
    ax: plt.Axes,
    tasks_dict: dict,
    strategy_key: str,
    task_specs: list[tuple[str, str]],
    model_specs: list[tuple[str, str]],
    bar_width: float,
) -> float:
    x = np.arange(len(task_specs))
    max_extent = 100.0
    for idx, (mkey, mColorKey) in enumerate(model_specs):
        means_norm, sds_norm = [], []
        for tkey, _ in task_specs:
            sblk = tasks_dict[tkey][strategy_key]
            tmax = max(float(v["true_score_top10"]) for v in sblk.values())
            if mkey in sblk and tmax > 0:
                val = float(sblk[mkey]["true_score_top10"])
                sd = float(sblk[mkey]["true_score_top10_std"])
                yn = 100.0 * val / tmax
                en = 100.0 * sd / tmax
            else:
                yn, en = 0.0, 0.0
            means_norm.append(yn)
            sds_norm.append(en)
            max_extent = max(max_extent, yn + en)
        off = (idx - (len(model_specs) - 1) / 2.0) * bar_width
        ax.bar(
            x + off,
            means_norm,
            width=bar_width * 0.90,
            yerr=sds_norm,
            error_kw={"elinewidth": 0.55, "capthick": 0.55, "capsize": 1.4, "ecolor": "#475569"},
            color=COLORS[mColorKey],
            edgecolor="none",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in task_specs])
    ax.set_yticks([0, 25, 50, 75, 100])
    style_axes(ax)
    return max_extent


def render_bundle(data: dict, lang: str, out_paths: dict[str, Path]) -> None:
    apply_style(lang=lang)
    tasks = data["fair"]["tasks"]
    mod2 = data["mod2"]

    # Double-column journal width: 183 mm = 7.205 in
    fig = plt.figure(figsize=(7.205, 5.45), dpi=300, facecolor="#FFFFFF")
    gs = fig.add_gridspec(
        2, 2,
        left=0.082, right=0.988, top=0.875, bottom=0.102,
        wspace=0.26, hspace=0.43,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    if lang == "zh":
        legend_labels = [
            ("Chiral DiT (Ours)", "Chiral DiT (我们 15.4M)"),
            ("Graph DiT + Chiral NPE", "Graph DiT + Chiral NPE"),
            ("REINVENT-Stereo", "REINVENT-Stereo (手性)"),
            ("JANUS-Stereo", "JANUS-Stereo (手性)"),
            ("SAFE Diffusion (15.4M)", "SAFE 掩码扩散 (15.4M)"),
            ("GenMol (89M SAFE)", "GenMol (89M 无手性)"),
            ("Graph DiT (Orig NPE)", "Graph DiT (原版 NPE)"),
        ]
    else:
        legend_labels = [
            ("Chiral DiT (Ours)", "Chiral DiT (Ours)"),
            ("Graph DiT + Chiral NPE", "Graph DiT + Chiral NPE"),
            ("REINVENT-Stereo", "REINVENT-Stereo"),
            ("JANUS-Stereo", "JANUS-Stereo"),
            ("SAFE Diffusion (15.4M)", "SAFE Diffusion (15.4M)"),
            ("GenMol (89M SAFE)", "GenMol (89M SAFE)"),
            ("Graph DiT (Orig NPE)", "Graph DiT (Orig NPE)"),
        ]

    handles = [
        mpl.patches.Patch(facecolor=COLORS[ckey], edgecolor="none", label=disp)
        for ckey, disp in legend_labels
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.988),
        ncol=4,
        columnspacing=1.05,
        handlelength=1.15,
        handletextpad=0.45,
    )

    # -------------------------------------------------------------------------
    # Panel a: ONLY Strategy 1 — Standard Conditional Generation (all 7 tasks)
    # -------------------------------------------------------------------------
    s1_tasks = [
        ("fp_albuterol", "Albut.\n(5k)"),
        ("fp_mestranol", "Mestr.\n(5k)"),
        ("stereoatlas_bace1", "BACE1\n(624)"),
        ("quantum_cd_n1000", "CD\n(1k)"),
        ("quantum_cd_n200", "CD\n(200)"),
        ("smina_4lde_n1000", "4LDE\n(1k)"),
        ("smina_4lde_n100", "4LDE\n(100)"),
    ]
    s1_models = [
        ("Graph_DiT_Original_NPE_15M", "Graph DiT (Orig NPE)"),
        ("Graph_DiT_Chiral_NPE_Edge_15M", "Graph DiT + Chiral NPE"),
        ("SAFE_Masked_Diffusion_15M", "SAFE Diffusion (15.4M)"),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M SAFE)"),
        ("Chiral_DiT_Ours_15M", "Chiral DiT (Ours)"),
    ]
    ext_a = plot_normalized_strategy_panel(
        ax_a, tasks, "strategy1_standard_conditional_generation", s1_tasks, s1_models, bar_width=0.155
    )
    ax_a.set_ylim(0, max(124.0, ext_a + 10.0))
    ax_a.set_ylabel("相对最高分 (%)" if lang == "zh" else "Normalized Top-10 (% of best)")
    ax_a.set_title(
        "考法一：标准条件生成（0次查分，6/7第一）"
        if lang == "zh"
        else "Strategy 1: Conditional generation (0 test calls)",
        pad=6,
        fontweight="bold" if lang == "zh" else "normal",
    )
    add_panel_letter(ax_a, "a")

    # -------------------------------------------------------------------------
    # Panel b: ONLY Strategy 2A — Same-Dataset Predictor Optimization (all 6 tasks)
    # -------------------------------------------------------------------------
    s2a_tasks = [
        ("fp_mestranol", "Mestranol\n(5k)"),
        ("quantum_cd_n1000", "CD\n(1k)"),
        ("quantum_cd_n200", "CD\n(200)"),
        ("fp_albuterol", "Albuterol\n(5k)"),
        ("stereoatlas_bace1", "BACE1\n(624)"),
        ("smina_4lde_n1000", "4LDE\n(1k)"),
    ]
    s2_models = [
        ("Graph_DiT_Original_NPE_15M", "Graph DiT (Orig NPE)"),
        ("Graph_DiT_Chiral_NPE_Edge_15M", "Graph DiT + Chiral NPE"),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M SAFE)"),
        ("REINVENT_Stereo", "REINVENT-Stereo"),
        ("Chiral_DiT_Ours_15M", "Chiral DiT (Ours)"),
    ]
    ext_b = plot_normalized_strategy_panel(
        ax_b, tasks, "strategy2a_same_dataset_predictor_optimization", s2a_tasks, s2_models, bar_width=0.155
    )
    ax_b.set_ylim(0, max(132.0, ext_b + 10.0))
    ax_b.set_ylabel("相对最高分 (%)" if lang == "zh" else "Normalized Top-10 (% of best)")
    ax_b.set_title(
        "考法二：同数据集训预测器优化（0次在线查真分）"
        if lang == "zh"
        else "Strategy 2A: Same-dataset predictor optimization",
        pad=6,
        fontweight="bold" if lang == "zh" else "normal",
    )
    add_panel_letter(ax_b, "b")

    # -------------------------------------------------------------------------
    # Panel c: ONLY Strategy 2B — Matched-Budget Direct Scoring Optimization (all 4 tasks)
    # -------------------------------------------------------------------------
    s2b_tasks = [
        ("fp_albuterol", "Albuterol\n(5,000)"),
        ("fp_mestranol", "Mestranol\n(5,000)"),
        ("quantum_cd_n200", "Quant. CD\n(200)"),
        ("smina_4lde_n100", "4LDE dock\n(100)"),
    ]
    ext_c = plot_normalized_strategy_panel(
        ax_c, tasks, "strategy2b_matched_budget_direct_oracle_optimization", s2b_tasks, s2_models, bar_width=0.155
    )
    alb_2b = tasks["fp_albuterol"]["strategy2b_matched_budget_direct_oracle_optimization"]["Chiral_DiT_Ours_15M"]
    alb_2b_norm_top = 100.0 + 100.0 * float(alb_2b["true_score_top10_std"]) / float(alb_2b["true_score_top10"])
    ax_c.text(
        0 + 2.0 * 0.155,
        alb_2b_norm_top + 4.0,
        "0.732\n(Top-1=1.0)",
        fontsize=5.6,
        fontweight="bold",
        color="#C53030",
        ha="center",
        va="bottom",
    )
    ax_c.set_ylim(0, max(136.0, ext_c + 16.0))
    ax_c.set_ylabel("相对最高分 (%)" if lang == "zh" else "Normalized Top-10 (% of best)")
    ax_c.set_title(
        "考法三：同次数在线查分优化（3/4手性任务第一）"
        if lang == "zh"
        else "Strategy 2B: Matched-budget direct scoring (calls = N)",
        pad=6,
        fontweight="bold" if lang == "zh" else "normal",
    )
    add_panel_letter(ax_c, "c")

    # -------------------------------------------------------------------------
    # Panel d: ONLY Zero-Scoring Architecture Tests & Sulfoxide Boundary (all 4 tests)
    # -------------------------------------------------------------------------
    cats_d = (
        ["单连通\n完整分子", "5种碳手性\n临床药补全", "双片段\n手性连接", "非碳亚砜\n词表短板"]
        if lang == "zh"
        else ["Intact single\nmolecule", "5 carbon\nclinical drugs", "Dual-fragment\nchiral linking", "Sulfoxide\nboundary"]
    )
    e2a = mod2["eval2a_unconditional_denovo"]
    vals_d = {
        "Graph DiT (Orig NPE)": [float(e2a["M1_orig_single_valproj"]["strict_single_pct"]), 0.0, 0.0, 0.0],
        "Graph DiT + Chiral NPE": [float(e2a["M2_chiral_single_valproj"]["strict_single_pct"]), 52.56, 2.29, 15.83],
        "GenMol (89M SAFE)": [100.0, 0.0, 0.0, 0.0],
        "JANUS-Stereo": [0.0, 80.28, 13.75, 84.72],
        "Chiral DiT (Ours)": [float(e2a["M4_port_twostage"]["strict_single_pct"]), 79.83, 58.26, 0.0],
    }
    models_d = [
        "Graph DiT (Orig NPE)",
        "Graph DiT + Chiral NPE",
        "GenMol (89M SAFE)",
        "JANUS-Stereo",
        "Chiral DiT (Ours)",
    ]
    xd = np.arange(len(cats_d))
    wd = 0.155
    for idx, mname in enumerate(models_d):
        off = (idx - (len(models_d) - 1) / 2.0) * wd
        ax_d.bar(
            xd + off,
            vals_d[mname],
            width=wd * 0.90,
            color=COLORS[mname],
            edgecolor="none",
        )
    ax_d.text(0 + 2 * wd, max(102.0, vals_d["Chiral DiT (Ours)"][0] + 5.5), "96.3%", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color="#C53030")
    ax_d.text(2 + 2 * wd, vals_d["Chiral DiT (Ours)"][2] + 3.0, "58.3%", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color="#C53030")
    ax_d.text(3 + 1 * wd, vals_d["JANUS-Stereo"][3] + 3.0, "84.7%", ha="center", va="bottom", fontsize=5.7, color="#0F766E")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(cats_d)
    ax_d.set_ylim(0, 122)
    ax_d.set_yticks([0, 25, 50, 75, 100])
    style_axes(ax_d)
    ax_d.set_ylabel("成功率 / 产率 (%)" if lang == "zh" else "Success / yield (%)")
    ax_d.set_title(
        "基础测试：0打分纯架构能力与亚砜短板"
        if lang == "zh"
        else "Zero-scoring architecture & vocabulary boundary",
        pad=6,
        fontweight="bold" if lang == "zh" else "normal",
    )
    add_panel_letter(ax_d, "d")

    align_base = out_paths["align_base"]
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(align_base) + ".alignment.json",
        overlay_svg=str(align_base) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )

    if "svg" in out_paths:
        fig.savefig(str(out_paths["svg"]))
    if "pdf" in out_paths:
        fig.savefig(str(out_paths["pdf"]))
    if "tiff" in out_paths:
        fig.savefig(str(out_paths["tiff"]), dpi=600)
    if "png" in out_paths:
        fig.savefig(str(out_paths["png"]), dpi=600)
    for extra_pdf in out_paths.get("extra_pdfs", []):
        fig.savefig(str(extra_pdf))
    for extra_png in out_paths.get("extra_pngs", []):
        fig.savefig(str(extra_png), dpi=600)
    plt.close(fig)


def build_figure() -> None:
    fair_dir = Path(r"D:\molecule\server_results\fair_chiral_dit_comparison")
    fp_dir = Path(r"D:\molecule\server_results\chiral_npe_first_principles")
    slide_dir = Path(r"D:\molecule\汇报材料")
    slide_dir.mkdir(parents=True, exist_ok=True)

    data = load_authoritative_data(fair_dir, fp_dir)
    export_source_csv(data, fair_dir / "fig_chiral_dit_source_data.csv")

    en_base = fair_dir / "fig_chiral_dit_fair_comparison"
    render_bundle(
        data,
        lang="en",
        out_paths={
            "align_base": en_base,
            "svg": Path(str(en_base) + ".svg"),
            "pdf": Path(str(en_base) + ".pdf"),
            "tiff": Path(str(en_base) + ".tiff"),
            "png": Path(str(en_base) + ".png"),
        },
    )

    zh_base = slide_dir / "Chiral_DiT按考法分开汇总四面板图"
    render_bundle(
        data,
        lang="zh",
        out_paths={
            "align_base": fair_dir / "fig_chiral_dit_fair_comparison_zh",
            "pdf": Path(str(zh_base) + ".pdf"),
            "png": Path(str(zh_base) + ".png"),
            "extra_pdfs": [slide_dir / "Chiral_DiT同预算对比四面板汇总图.pdf"],
            "extra_pngs": [slide_dir / "Chiral_DiT同预算对比四面板汇总图.png"],
        },
    )
    print("Saved bright per-strategy EN and ZH 4-panel figures.")


if __name__ == "__main__":
    build_figure()
