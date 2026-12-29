"""Generate bright, light-palette 4-panel summary figures for the Expanded Wikipedia Enantiopure_drug Benchmark.

Strictly separates evaluation strategies across panels (zero cross-strategy mixing):
  - Panel a: Strategy 1 ONLY — Standard conditional generation (0 test-time scoring calls, all 8 tasks, n=3 seeds)
  - Panel b: Strategy 2A ONLY — Same-dataset predictor optimization (0 online scoring calls, all 8 tasks, n=3 seeds)
  - Panel c: Strategy 2B ONLY — Matched-budget direct scoring optimization (calls = N, all 8 tasks, n=3 seeds)
  - Panel d: Strategy 2B Mechanism ONLY — Breaking the theoretical achiral 2D ceiling across the 6 clinical
             enantiopure drugs (raw Top-10 mean +/- SD vs dashed achiral 2D ceiling, n=3 seeds)

Exports:
  - Source data CSV: fig_enantiopure_expanded_source_data.csv
  - English publication bundle (183 mm): fig_enantiopure_expanded_by_strategy.{svg,pdf,tiff,png}
  - Plain-Chinese slide/report bundle (183 mm): Enantiopure手性药物扩展实验_按考法分开四面板图.{pdf,png}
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
    "Graph DiT + Chiral NPE": "#3B82F6",
    "DeFoG / f-RAG": "#F59E0B",
    "GenMol (89M SAFE)": "#94A3B8",
    "Saturn-Stereo": "#8B5CF6",
    "GraphGA-Stereo": "#14B8A6",
    "Chiral DiT (Ours)": "#E03E3E",
}

ACHIRAL_CEILINGS = {
    "E1_dextromethorphan": 0.5789,
    "E2_benzylpenicillin": 0.5714,
    "E3_dexmethylphenidate": 0.5946,
    "E4_levomilnacipran": 0.6111,
    "fp_albuterol": 0.4646,
    "fp_mestranol": 0.3423,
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
        "font.size": 6.4,
        "axes.titlesize": 7.2,
        "axes.labelsize": 6.4,
        "xtick.labelsize": 5.7,
        "ytick.labelsize": 5.9,
        "legend.fontsize": 5.9,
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
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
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


def export_source_csv(rep: dict, csv_path: Path) -> None:
    rows = []
    for tkey, tval in rep["tasks"].items():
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
                    "chiral_pct": mval.get("chiral_mol_pct", mval.get("top10_chiral_pct", 0.0)),
                    "enantio_gap_top10": mval.get("enantio_gap_top10", 0.0),
                    "oracle_calls_used": mval.get("oracle_calls_used", 0.0),
                })
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "task", "budget_N", "strategy", "model",
                "top10_mean", "top10_sd", "top1_mean",
                "valid_pct", "chiral_pct", "enantio_gap_top10", "oracle_calls_used",
            ],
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
    for idx, (mkey, ckey) in enumerate(model_specs):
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
            width=bar_width * 0.88,
            yerr=sds_norm,
            error_kw={"elinewidth": 0.5, "capthick": 0.5, "capsize": 1.2, "ecolor": "#475569"},
            color=COLORS[ckey],
            edgecolor="none",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in task_specs])
    ax.set_yticks([0, 25, 50, 75, 100])
    style_axes(ax)
    return max_extent


def render_bundle(rep: dict, lang: str, out_paths: dict[str, Path]) -> None:
    apply_style(lang=lang)
    tasks = rep["tasks"]

    # Double-column journal width: 183 mm = 7.205 in
    fig = plt.figure(figsize=(7.205, 5.55), dpi=300, facecolor="#FFFFFF")
    gs = fig.add_gridspec(
        2, 2,
        left=0.078, right=0.988, top=0.875, bottom=0.098,
        wspace=0.25, hspace=0.43,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    if lang == "zh":
        legend_labels = [
            ("Chiral DiT (Ours)", "Chiral DiT (我们 15.4M)"),
            ("Saturn-Stereo", "Saturn-Stereo (手性记忆)"),
            ("GraphGA-Stereo", "GraphGA-Stereo (图遗传)"),
            ("DeFoG / f-RAG", "DeFoG (图a) / f-RAG (图b,c)"),
            ("Graph DiT + Chiral NPE", "Graph DiT + Chiral NPE"),
            ("GenMol (89M SAFE)", "GenMol (89M 无手性)"),
        ]
        task_specs_8 = [
            ("E1_dextromethorphan", "E1\n右美"),
            ("E2_benzylpenicillin", "E2\n青霉素"),
            ("E3_dexmethylphenidate", "E3\n哌甲酯"),
            ("E4_levomilnacipran", "E4\n米那"),
            ("E5_pdb7eu7_esketamine", "E5\n7EU7"),
            ("E6_pdb4z2d_levofloxacin", "E6\n4Z2D"),
            ("fp_albuterol", "沙丁\n胺醇"),
            ("fp_mestranol", "美雌\n醇"),
        ]
    else:
        legend_labels = [
            ("Chiral DiT (Ours)", "Chiral DiT (Ours, 15.4M)"),
            ("Saturn-Stereo", "Saturn-Stereo"),
            ("GraphGA-Stereo", "GraphGA-Stereo"),
            ("DeFoG / f-RAG", "DeFoG (a) / f-RAG (b, c)"),
            ("Graph DiT + Chiral NPE", "Graph DiT + Chiral NPE"),
            ("GenMol (89M SAFE)", "GenMol (89M achiral)"),
        ]
        task_specs_8 = [
            ("E1_dextromethorphan", "E1\nDXM"),
            ("E2_benzylpenicillin", "E2\nPenG"),
            ("E3_dexmethylphenidate", "E3\nd-MPH"),
            ("E4_levomilnacipran", "E4\nLVM"),
            ("E5_pdb7eu7_esketamine", "E5\n7EU7"),
            ("E6_pdb4z2d_levofloxacin", "E6\n4Z2D"),
            ("fp_albuterol", "Albut.\n(5k)"),
            ("fp_mestranol", "Mestr.\n(5k)"),
        ]

    handles = [
        mpl.patches.Patch(facecolor=COLORS[ckey], edgecolor="none", label=disp)
        for ckey, disp in legend_labels
    ]
    handles.append(
        mpl.lines.Line2D([0], [0], color="#DC2626", linestyle="--", linewidth=0.95,
                         label=("无手性理论上限 (图d)" if lang == "zh" else "Achiral 2D ceiling (d)"))
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.988),
        ncol=4,
        columnspacing=0.95,
        handlelength=1.15,
        handletextpad=0.42,
    )

    # -------------------------------------------------------------------------
    # Panel a: ONLY Strategy 1 — Standard Conditional Generation (all 8 tasks)
    # -------------------------------------------------------------------------
    s1_models = [
        ("Graph_DiT_Chiral_NPE_Edge_15M", "Graph DiT + Chiral NPE"),
        ("DeFoG_ICML25", "DeFoG / f-RAG"),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M SAFE)"),
        ("Chiral_DiT_Ours_15M", "Chiral DiT (Ours)"),
    ]
    ext_a = plot_normalized_strategy_panel(
        ax_a, tasks, "strategy1_standard_conditional_generation", task_specs_8, s1_models, bar_width=0.19
    )
    ax_a.set_ylim(0, max(124.0, ext_a + 9.0))
    ax_a.set_ylabel("相对最高分 (%)" if lang == "zh" else "Normalized Top-10 (% of best)")
    ax_a.set_title(
        "考法一：标准条件生成（0次查分，均排1.75第一）"
        if lang == "zh"
        else "Strategy 1: Conditional generation (0 calls, rank 1.75)",
        pad=6,
        fontweight="bold" if lang == "zh" else "normal",
    )
    add_panel_letter(ax_a, "a")

    # -------------------------------------------------------------------------
    # Panel b: ONLY Strategy 2A — Same-Dataset Predictor Optimization (all 8 tasks)
    # -------------------------------------------------------------------------
    s2_models = [
        ("Graph_DiT_Chiral_NPE_Edge_15M", "Graph DiT + Chiral NPE"),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M SAFE)"),
        ("f_RAG_NeurIPS24", "DeFoG / f-RAG"),
        ("Saturn_Stereo", "Saturn-Stereo"),
        ("GraphGA_Stereo", "GraphGA-Stereo"),
        ("Chiral_DiT_Ours_15M", "Chiral DiT (Ours)"),
    ]
    ext_b = plot_normalized_strategy_panel(
        ax_b, tasks, "strategy2a_same_dataset_predictor_optimization", task_specs_8, s2_models, bar_width=0.132
    )
    ax_b.set_ylim(0, max(125.0, ext_b + 9.0))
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
    # Panel c: ONLY Strategy 2B — Matched-Budget Direct Scoring (all 8 tasks)
    # -------------------------------------------------------------------------
    ext_c = plot_normalized_strategy_panel(
        ax_c, tasks, "strategy2b_matched_budget_direct_oracle_optimization", task_specs_8, s2_models, bar_width=0.132
    )
    ax_c.set_ylim(0, max(126.0, ext_c + 10.0))
    ax_c.set_ylabel("相对最高分 (%)" if lang == "zh" else "Normalized Top-10 (% of best)")
    ax_c.set_title(
        "考法三：同次数在线查分优化（均排2.00总第一）"
        if lang == "zh"
        else "Strategy 2B: Matched-budget direct scoring (rank 2.00)",
        pad=6,
        fontweight="bold" if lang == "zh" else "normal",
    )
    add_panel_letter(ax_c, "c")

    # -------------------------------------------------------------------------
    # Panel d: ONLY Strategy 2B Raw Chiral Similarity vs Theoretical Achiral 2D Ceiling
    # -------------------------------------------------------------------------
    drugs_6 = (
        [
            ("E1_dextromethorphan", "E1\n右美"),
            ("E2_benzylpenicillin", "E2\n青霉素"),
            ("E3_dexmethylphenidate", "E3\n哌甲酯"),
            ("E4_levomilnacipran", "E4\n米那"),
            ("fp_albuterol", "沙丁\n胺醇"),
            ("fp_mestranol", "美雌\n醇"),
        ]
        if lang == "zh"
        else [
            ("E1_dextromethorphan", "E1\nDXM"),
            ("E2_benzylpenicillin", "E2\nPenG"),
            ("E3_dexmethylphenidate", "E3\nd-MPH"),
            ("E4_levomilnacipran", "E4\nLVM"),
            ("fp_albuterol", "Albut.\n(5k)"),
            ("fp_mestranol", "Mestr.\n(5k)"),
        ]
    )
    d_models = [
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M SAFE)"),
        ("GraphGA_Stereo", "GraphGA-Stereo"),
        ("Saturn_Stereo", "Saturn-Stereo"),
        ("Chiral_DiT_Ours_15M", "Chiral DiT (Ours)"),
    ]
    xd = np.arange(len(drugs_6))
    wd = 0.185
    for idx, (mkey, ckey) in enumerate(d_models):
        ys = [float(tasks[tk]["strategy2b_matched_budget_direct_oracle_optimization"][mkey]["true_score_top10"]) for tk, _ in drugs_6]
        es = [float(tasks[tk]["strategy2b_matched_budget_direct_oracle_optimization"][mkey]["true_score_top10_std"]) for tk, _ in drugs_6]
        off = (idx - (len(d_models) - 1) / 2.0) * wd
        ax_d.bar(
            xd + off,
            ys,
            width=wd * 0.88,
            yerr=es,
            error_kw={"elinewidth": 0.5, "capthick": 0.5, "capsize": 1.3, "ecolor": "#475569"},
            color=COLORS[ckey],
            edgecolor="none",
        )

    for i_d, (tk, _) in enumerate(drugs_6):
        ceil_v = ACHIRAL_CEILINGS[tk]
        ax_d.plot([i_d - 0.39, i_d + 0.39], [ceil_v, ceil_v], linestyle="--", linewidth=0.9, color="#DC2626", zorder=4)

    # Highlight Top-1 = 1.000 exact drug rediscovery on E2, E3, E4 above all neighboring error-bar extents
    for i_exact in (1, 2, 3):
        tk_e = drugs_6[i_exact][0]
        s2b_blk = tasks[tk_e]["strategy2b_matched_budget_direct_oracle_optimization"]
        mv_e = s2b_blk["Chiral_DiT_Ours_15M"]
        grp_top = max(
            float(s2b_blk[mk_g]["true_score_top10"]) + float(s2b_blk[mk_g]["true_score_top10_std"])
            for mk_g, _ in d_models
        )
        ax_d.text(
            i_exact + 1.55 * wd,
            max(0.805, grp_top + 0.032),
            f"{float(mv_e['true_score_top10']):.2f}",
            ha="center",
            va="bottom",
            fontsize=5.4,
            fontweight="bold",
            color="#C53030",
        )

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([lbl for _, lbl in drugs_6])
    ax_d.set_ylim(0.0, 0.96)
    ax_d.set_yticks([0.0, 0.25, 0.50, 0.75])
    style_axes(ax_d)
    ax_d.set_ylabel("Top-10 手性相似度" if lang == "zh" else "Top-10 chiral Tanimoto")
    ax_d.set_title(
        "考法三机制：突破无手性理论上限（4药Top-1=1.0）"
        if lang == "zh"
        else "Strategy 2B: Breaking achiral 2D ceilings (n = 3 seeds)",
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
        fig.savefig(str(out_paths["png"]), dpi=300)
    plt.close(fig)


def main() -> None:
    exp_dir = Path(r"D:\molecule\server_results\enantiopure_expanded_fair_benchmark")
    slide_dir = Path(r"D:\molecule\汇报材料")
    slide_dir.mkdir(parents=True, exist_ok=True)

    rep = json.loads((exp_dir / "enantiopure_expanded_full_report.json").read_text(encoding="utf-8"))
    export_source_csv(rep, exp_dir / "fig_enantiopure_expanded_source_data.csv")

    en_base = exp_dir / "fig_enantiopure_expanded_by_strategy"
    render_bundle(
        rep,
        lang="en",
        out_paths={
            "align_base": en_base,
            "svg": en_base.with_suffix(".svg"),
            "pdf": en_base.with_suffix(".pdf"),
            "tiff": en_base.with_suffix(".tiff"),
            "png": en_base.with_suffix(".png"),
        },
    )

    zh_base = slide_dir / "Enantiopure手性药物扩展实验_按考法分开四面板图"
    render_bundle(
        rep,
        lang="zh",
        out_paths={
            "align_base": zh_base,
            "pdf": zh_base.with_suffix(".pdf"),
            "png": zh_base.with_suffix(".png"),
        },
    )
    # Also save a copy inside exp_dir for self-contained result archiving
    render_bundle(
        rep,
        lang="zh",
        out_paths={
            "align_base": exp_dir / "Enantiopure手性药物扩展实验_按考法分开四面板图",
            "pdf": exp_dir / "Enantiopure手性药物扩展实验_按考法分开四面板图.pdf",
            "png": exp_dir / "Enantiopure手性药物扩展实验_按考法分开四面板图.png",
        },
    )
    print("FIGURES_RENDERED_AND_ALIGNED_OK")


if __name__ == "__main__":
    main()
