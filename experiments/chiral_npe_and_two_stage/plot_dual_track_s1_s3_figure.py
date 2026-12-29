"""Generate clean dual-track bright 4-panel figures keeping ONLY Standard Conditional Generation & Matched-Budget Optimization.

Top Row — Track 1 (Standard Conditional Generation, 0 test-time scoring calls):
  - Panel a: Track 1 performance across all 8 chiral drug benchmarks (mean +/- SD across n=3 seeds; Chiral DiT mean rank 1.75 #1)
  - Panel b: Track 1 structural mechanism — Intact single-molecule validity (%) vs Chiral molecule ratio (%) across paradigms
             (mean +/- SD across the 8 tasks), demonstrating why Chiral DiT uniquely combines 95.8% connectivity with chirality

Bottom Row — Track 2 (Structure Optimization with Scoring Functions, strictly capped at <= N online calls):
  - Panel c: Track 2 performance across all 8 chiral drug benchmarks (mean +/- SD across n=3 seeds; Chiral DiT mean rank 2.00 #1)
  - Panel d: Track 2 stereochemical mechanism — Raw Top-10 chiral similarity (mean +/- SD, n=3 seeds) vs theoretical achiral
             2D ceilings (red dashed lines) across the 6 clinical enantiopure drugs, showing achiral GenMol trapped below every
             ceiling while Chiral DiT breaks past and achieves Top-1 = 1.000 exact drug rediscovery on 4 clinical drugs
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


COLORS = {
    "Graph DiT + Chiral NPE": "#3B82F6",
    "DeFoG / f-RAG": "#F59E0B",
    "GenMol (89M SAFE)": "#94A3B8",
    "Saturn-Stereo": "#8B5CF6",
    "GraphGA-Stereo": "#14B8A6",
    "Chiral DiT (Ours)": "#E03E3E",
    "Chiral Ratio": "#FDA4AF",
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


def export_dual_track_csv(rep: dict, csv_path: Path) -> None:
    rows = []
    for tkey, tval in rep["tasks"].items():
        bud = tval["matched_label_or_oracle_budget_N"]
        for skey, slabel in (
            ("strategy1_standard_conditional_generation", "Track1_StandardConditionalGen_0Calls"),
            ("strategy2b_matched_budget_direct_oracle_optimization", "Track2_MatchedBudgetOptimization_CallsLeqN"),
        ):
            sblock = tval.get(skey, {})
            for mkey, mval in sblock.items():
                rows.append({
                    "task": tkey,
                    "budget_N": bud,
                    "track": slabel,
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
                "task", "budget_N", "track", "model",
                "top10_mean", "top10_sd", "top1_mean",
                "valid_pct", "chiral_pct", "enantio_gap_top10", "oracle_calls_used",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_normalized_track_panel(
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
            ("DeFoG / f-RAG", "DeFoG (图a) / f-RAG (图c)"),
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
            ("DeFoG / f-RAG", "DeFoG (a) / f-RAG (c)"),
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
    # Panel a: Track 1 — Standard Conditional Generation (0 test calls, 8 tasks)
    # -------------------------------------------------------------------------
    s1_models = [
        ("Graph_DiT_Chiral_NPE_Edge_15M", "Graph DiT + Chiral NPE"),
        ("DeFoG_ICML25", "DeFoG / f-RAG"),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M SAFE)"),
        ("Chiral_DiT_Ours_15M", "Chiral DiT (Ours)"),
    ]
    ext_a = plot_normalized_track_panel(
        ax_a, tasks, "strategy1_standard_conditional_generation", task_specs_8, s1_models, bar_width=0.19
    )
    ax_a.set_ylim(0, max(124.0, ext_a + 9.0))
    ax_a.set_ylabel("相对最高分 (%)" if lang == "zh" else "Normalized Top-10 (% of best)")
    ax_a.set_title(
        "赛道一：标准条件生成（0次查分，均排1.75第一）"
        if lang == "zh"
        else "Track 1: Standard conditional generation (0 calls, rank 1.75)",
        pad=6,
        fontweight="bold" if lang == "zh" else "normal",
    )
    add_panel_letter(ax_a, "a")

    # -------------------------------------------------------------------------
    # Panel b: Track 1 Structural Mechanism — Intact Single-Molecule % vs Chiral %
    # -------------------------------------------------------------------------
    mech_specs = (
        [
            ("Chiral_DiT_Ours_15M", "Chiral DiT\n(我们)", "#E03E3E"),
            ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol\n(89M)", "#94A3B8"),
            ("Graph_DiT_Chiral_NPE_Edge_15M", "Graph DiT\n+Chiral", "#3B82F6"),
            ("DeFoG_ICML25", "DeFoG\n(ICML25)", "#F59E0B"),
            ("Graph_DiT_Original_NPE_15M", "原版\nGraph DiT", "#CBD5E1"),
            ("ChiDFM_ChiralFlow", "ChiDFM\n(原子流)", "#8B5CF6"),
            ("SAFE_Masked_Diffusion_15M", "SAFE扩散\n(15.4M)", "#64748B"),
        ]
        if lang == "zh"
        else [
            ("Chiral_DiT_Ours_15M", "Chiral DiT\n(Ours)", "#E03E3E"),
            ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol\n(89M)", "#94A3B8"),
            ("Graph_DiT_Chiral_NPE_Edge_15M", "Graph DiT\n+Chiral", "#3B82F6"),
            ("DeFoG_ICML25", "DeFoG\n(ICML25)", "#F59E0B"),
            ("Graph_DiT_Original_NPE_15M", "Orig.\nGraph DiT", "#CBD5E1"),
            ("ChiDFM_ChiralFlow", "ChiDFM\n(Atom)", "#8B5CF6"),
            ("SAFE_Masked_Diffusion_15M", "SAFE Diff.\n(15.4M)", "#64748B"),
        ]
    )
    xb = np.arange(len(mech_specs))
    wb = 0.34
    val_means, val_sds, chi_means, chi_sds = [], [], [], []
    for mk_b, _, _ in mech_specs:
        vs = [float(tasks[t]["strategy1_standard_conditional_generation"][mk_b]["strict_single_valid_pct"]) for t in tasks]
        cs = [float(tasks[t]["strategy1_standard_conditional_generation"][mk_b]["chiral_mol_pct"]) for t in tasks]
        val_means.append(float(np.mean(vs)))
        val_sds.append(float(np.std(vs)))
        chi_means.append(float(np.mean(cs)))
        chi_sds.append(float(np.std(cs)))

    for i_b, (_mk_b, _lb_b, _col_b) in enumerate(mech_specs):
        ax_b.bar(
            xb[i_b] - wb / 2.0,
            val_means[i_b],
            width=wb * 0.88,
            yerr=val_sds[i_b],
            error_kw={"elinewidth": 0.5, "capthick": 0.5, "capsize": 1.3, "ecolor": "#475569"},
            color="#E03E3E" if i_b == 0 else "#64748B",
            edgecolor="none",
        )
        ax_b.bar(
            xb[i_b] + wb / 2.0,
            chi_means[i_b],
            width=wb * 0.88,
            yerr=chi_sds[i_b],
            error_kw={"elinewidth": 0.5, "capthick": 0.5, "capsize": 1.3, "ecolor": "#475569"},
            color="#F97316" if i_b == 0 else "#38BDF8",
            edgecolor="none",
        )

    ax_b.text(
        xb[0] - wb / 2.0,
        max(102.5, val_means[0] + val_sds[0] + 4.5),
        f"{val_means[0]:.1f}%",
        ha="center",
        va="bottom",
        fontsize=5.5,
        fontweight="bold",
        color="#C53030",
    )
    in_h1 = mpl.patches.Patch(
        facecolor="#64748B",
        edgecolor="none",
        label=("左柱：单连通完整分子率 (红=我们)" if lang == "zh" else "Left: Intact single-mol % (red=Ours)"),
    )
    in_h2 = mpl.patches.Patch(
        facecolor="#38BDF8",
        edgecolor="none",
        label=("右柱：生成手性分子率 (橙=我们)" if lang == "zh" else "Right: Chiral mol % (orange=Ours)"),
    )
    ax_b.legend(handles=[in_h1, in_h2], loc="upper right", fontsize=5.4, handlelength=1.05, handletextpad=0.38)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lb for _, lb, _ in mech_specs])
    ax_b.set_ylim(0, 126)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    style_axes(ax_b)
    ax_b.set_ylabel("跨8任务均值 (%)" if lang == "zh" else "Mean across 8 tasks (%)")
    ax_b.set_title(
        "赛道一机制：唯一兼顾高单连通率与高立体保留"
        if lang == "zh"
        else "Track 1 mechanism: Intact connectivity vs chirality",
        pad=6,
        fontweight="bold" if lang == "zh" else "normal",
    )
    add_panel_letter(ax_b, "b")

    # -------------------------------------------------------------------------
    # Panel c: Track 2 — Matched-Budget Direct Scoring Optimization (all 8 tasks)
    # -------------------------------------------------------------------------
    s2_models = [
        ("Graph_DiT_Chiral_NPE_Edge_15M", "Graph DiT + Chiral NPE"),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M SAFE)"),
        ("f_RAG_NeurIPS24", "DeFoG / f-RAG"),
        ("GraphGA_Stereo", "GraphGA-Stereo"),
        ("Saturn_Stereo", "Saturn-Stereo"),
        ("Chiral_DiT_Ours_15M", "Chiral DiT (Ours)"),
    ]
    ext_c = plot_normalized_track_panel(
        ax_c, tasks, "strategy2b_matched_budget_direct_oracle_optimization", task_specs_8, s2_models, bar_width=0.132
    )
    ax_c.set_ylim(0, max(126.0, ext_c + 10.0))
    ax_c.set_ylabel("相对最高分 (%)" if lang == "zh" else "Normalized Top-10 (% of best)")
    ax_c.set_title(
        "赛道二：同预算结构优化（固定N次查分，均排2.00第一）"
        if lang == "zh"
        else "Track 2: Matched-budget optimization (calls = N, rank 2.00)",
        pad=6,
        fontweight="bold" if lang == "zh" else "normal",
    )
    add_panel_letter(ax_c, "c")

    # -------------------------------------------------------------------------
    # Panel d: Track 2 Mechanism — Breaking Theoretical Achiral 2D Ceilings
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
        "赛道二机制：突破无手性理论上限（4药Top-1=1.0）"
        if lang == "zh"
        else "Track 2 mechanism: Breaking achiral 2D ceilings",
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
    export_dual_track_csv(rep, exp_dir / "fig_dual_track_s1_s3_source_data.csv")

    en_base = exp_dir / "fig_dual_track_s1_s3"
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

    zh_base = slide_dir / "Chiral_DiT双主线汇总图_仅条件生成与同预算优化"
    render_bundle(
        rep,
        lang="zh",
        out_paths={
            "align_base": zh_base,
            "pdf": zh_base.with_suffix(".pdf"),
            "png": zh_base.with_suffix(".png"),
        },
    )
    render_bundle(
        rep,
        lang="zh",
        out_paths={
            "align_base": exp_dir / "Chiral_DiT双主线汇总图_仅条件生成与同预算优化",
            "pdf": exp_dir / "Chiral_DiT双主线汇总图_仅条件生成与同预算优化.pdf",
            "png": exp_dir / "Chiral_DiT双主线汇总图_仅条件生成与同预算优化.png",
        },
    )
    print("DUAL_TRACK_FIGURES_RENDERED_OK")


if __name__ == "__main__":
    main()
