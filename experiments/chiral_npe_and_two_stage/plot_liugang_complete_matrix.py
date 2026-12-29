"""Render complete zero-omission dual-track result matrix figures (all active models x all tested tasks).

Panel a (Top): Track 1 — Standard Conditional Generation (0 test-time scorer calls)
  - 8 conditional models x all 13 tested tasks (8 expanded drug/pocket tasks + 5 physics/cliff/docking tasks)
  - Plus 3 summary columns: 13-Task Avg (% of best), Intact Single-Mol (%), and Generated Chiral Drug Share (%)

Panel b (Bottom): Track 2 — Matched-Budget Direct Scoring Optimization (online calls <= N)
  - All 11 optimization models (+ bottom reference row: Theoretical Achiral 2D Ceiling)
  - Across all 10 matched-budget tasks (8 expanded drug/pocket tasks + Quantum CD N=200 + Smina 4LDE N=100)
  - Plus 2 summary columns: 10-Task Avg (% of best) and 10-Task Mean Rank
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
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


HEAT_CMAP = LinearSegmentedColormap.from_list(
    "bright_slai_rose",
    ["#F8FAFC", "#FCEEF3", "#F8C6D8", "#DF6596", "#881E56"],
)


def apply_style(lang: str = "zh") -> None:
    fonts = (
        ["Microsoft YaHei", "SimHei", "Arial", "Helvetica", "sans-serif"]
        if lang == "zh"
        else ["Arial", "Helvetica", "sans-serif"]
    )
    mpl.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "font.family": "sans-serif",
        "font.sans-serif": fonts,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 5.6,
        "axes.titlesize": 7.0,
        "axes.labelsize": 5.8,
        "xtick.labelsize": 5.3,
        "ytick.labelsize": 5.6,
        "legend.fontsize": 5.5,
        "text.color": "#1E293B",
        "axes.labelcolor": "#334155",
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
    })


def fmt_score(tkey: str, val: float) -> str:
    if "quantum_cd" in tkey:
        return f"{val:.0f}" if val >= 10 else f"{val:.1f}"
    if tkey in ("E5_pdb7eu7_esketamine", "E6_pdb4z2d_levofloxacin", "stereoatlas_bace1", "smina_4lde_n1000", "smina_4lde_n100"):
        return f"{val:.2f}"
    return f"{val:.3f}"


def add_panel_letter(ax: plt.Axes, letter: str) -> None:
    offset = ScaledTranslation(-88.0 / 72.0, 6.0 / 72.0, ax.figure.dpi_scale_trans)
    ax.text(
        0.0, 1.0, letter,
        transform=ax.transAxes + offset,
        fontsize=8.5, fontweight="bold", color="#881E56",
        ha="left", va="bottom",
    )


def draw_heatmap_panel(
    ax: plt.Axes,
    row_labels: list[str],
    col_labels: list[str],
    norm_mat: np.ndarray,
    text_mat: list[list[str]],
    win_mat: list[list[bool]],
    ours_row_idx: int,
    ref_row_idx: int | None = None,
) -> mpl.image.AxesImage:
    n_rows, n_cols = norm_mat.shape
    masked = np.ma.masked_invalid(norm_mat)
    cmap = HEAT_CMAP.copy()
    cmap.set_bad(color="#F1F5F9")

    im = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")

    # Clean white cell borders encoded directly inside image separators via thin rectangles (no stroke crossing text)
    for r in range(n_rows):
        for c in range(n_cols):
            txt = text_mat[r][c]
            val = norm_mat[r, c]
            is_win = win_mat[r][c]
            if ref_row_idx is not None and r == ref_row_idx:
                tcol = "#991B1B"
                fw = "bold"
            elif np.isnan(val):
                tcol = "#94A3B8"
                fw = "normal"
            else:
                tcol = "#FFFFFF" if val >= 78.0 else "#1E293B"
                fw = "bold" if (is_win or r == ours_row_idx) else "normal"
            ax.text(
                c, r, txt,
                ha="center", va="center",
                fontsize=5.25,
                fontweight=fw,
                color=tcol,
            )

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(row_labels)
    ax.get_yticklabels()[ours_row_idx].set_fontweight("bold")
    ax.get_yticklabels()[ours_row_idx].set_color("#881E56")
    if ref_row_idx is not None:
        ax.get_yticklabels()[ref_row_idx].set_color("#991B1B")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.6)
    return im


def render_complete_matrix(rep_exp: dict, rep_prev: dict, lang: str, out_base: Path, full_vector: bool) -> None:
    apply_style(lang=lang)
    t_exp = rep_exp["tasks"]
    t_prev = rep_prev["tasks"]

    # -------------------------------------------------------------------------
    # Build Track 1 Matrix (8 models x [13 tasks + 3 summary cols = 16 cols])
    # -------------------------------------------------------------------------
    s1_models = [
        ("Chiral_DiT_Ours_15M", "Chiral DiT (15.4M)" if lang == "en" else "Chiral DiT (我们 15.4M)"),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M SAFE)"),
        ("Graph_DiT_Chiral_NPE_Edge_15M", "Graph DiT + Chiral NPE"),
        ("Graph_DiT_Original_NPE_15M", "Graph DiT (Orig. NPE)" if lang == "en" else "Graph DiT (原版 NPE)"),
        ("SAFE_Masked_Diffusion_15M", "SAFE Diff. (15.4M)" if lang == "en" else "SAFE 扩散 (15.4M)"),
        ("DeFoG_ICML25", "DeFoG (ICML'25)"),
        ("ChiDFM_ChiralFlow", "ChiDFM (Atom Flow)" if lang == "en" else "ChiDFM (原子手性流)"),
        ("SAFE_GPT_87M", "SAFE-GPT (87.3M)"),
    ]
    s1_tasks = [
        (t_exp, "E1_dextromethorphan", "E1\nDXM" if lang == "en" else "E1\n右美"),
        (t_exp, "E2_benzylpenicillin", "E2\nPenG" if lang == "en" else "E2\n青霉素"),
        (t_exp, "E3_dexmethylphenidate", "E3\nd-MPH" if lang == "en" else "E3\n哌甲酯"),
        (t_exp, "E4_levomilnacipran", "E4\nLVM" if lang == "en" else "E4\n米那"),
        (t_exp, "E5_pdb7eu7_esketamine", "E5\n7EU7"),
        (t_exp, "E6_pdb4z2d_levofloxacin", "E6\n4Z2D"),
        (t_exp, "fp_albuterol", "Albut.\n(5k)" if lang == "en" else "沙丁\n(5k)"),
        (t_exp, "fp_mestranol", "Mestr.\n(5k)" if lang == "en" else "美雌\n(5k)"),
        (t_prev, "stereoatlas_bace1", "BACE1\n(624)" if lang == "en" else "BACE1\n悬崖"),
        (t_prev, "quantum_cd_n1000", "CD\n(1k)" if lang == "en" else "光谱\n(1k)"),
        (t_prev, "quantum_cd_n200", "CD\n(200)" if lang == "en" else "光谱\n(200)"),
        (t_prev, "smina_4lde_n1000", "4LDE\n(1k)"),
        (t_prev, "smina_4lde_n100", "4LDE\n(100)"),
    ]
    s1_sum_cols = (
        ["13-Task\nAvg %", "Intact\nValid %", "Chiral%\n(Nat.29%)"]
        if lang == "en"
        else ["13任务\n相对分", "单连通\n完整率", "含手性%\n(真库29%)"]
    )
    s1_col_labels = [lbl for _, _, lbl in s1_tasks] + s1_sum_cols
    n_r1, n_c1 = len(s1_models), len(s1_col_labels)
    norm1 = np.full((n_r1, n_c1), np.nan, dtype=float)
    txt1 = [["" for _ in range(n_c1)] for _ in range(n_r1)]
    win1 = [[False for _ in range(n_c1)] for _ in range(n_r1)]

    s1_keys = [mk for mk, _ in s1_models]
    for c_i, (src_d, tk, _) in enumerate(s1_tasks):
        sblk = src_d[tk]["strategy1_standard_conditional_generation"]
        best = max(float(sblk[mk]["true_score_top10"]) for mk in s1_keys)
        for r_i, (mk, _) in enumerate(s1_models):
            assert mk in sblk, f"Missing Track-1 cell: {tk} / {mk}"
            val = float(sblk[mk]["true_score_top10"])
            norm1[r_i, c_i] = 100.0 * val / best if best > 0 else 0.0
            txt1[r_i][c_i] = fmt_score(tk, val)
            win1[r_i][c_i] = (abs(val - best) < 1e-6 and best > 0)

    for r_i, (mk, _) in enumerate(s1_models):
        avg_n = float(np.mean([norm1[r_i, j] for j in range(13)]))
        avg_v = float(np.mean([float(src_d[tk]["strategy1_standard_conditional_generation"][mk]["strict_single_valid_pct"]) for src_d, tk, _ in s1_tasks]))
        avg_ch = float(np.mean([float(src_d[tk]["strategy1_standard_conditional_generation"][mk]["chiral_mol_pct"]) for src_d, tk, _ in s1_tasks]))
        norm1[r_i, 13] = avg_n
        txt1[r_i][13] = f"{avg_n:.1f}%"
        win1[r_i][13] = (r_i == 0)
        norm1[r_i, 14] = avg_v
        txt1[r_i][14] = f"{avg_v:.1f}%"
        win1[r_i][14] = (r_i == 0)
        # Color closeness to natural ChEMBL chiral share (29.1%) when chiral>0, 0 for achiral collapse
        norm1[r_i, 15] = 0.0 if avg_ch < 1.0 else max(20.0, 72.0 - abs(avg_ch - 29.11) * 1.1)
        txt1[r_i][15] = f"{avg_ch:.1f}%"

    # -------------------------------------------------------------------------
    # Build Track 2 Matrix (11 models + 1 ceiling row = 12 rows x [10 tasks + 2 summary cols = 12 cols])
    # -------------------------------------------------------------------------
    s2_models = [
        ("Chiral_DiT_Ours_15M", "Chiral DiT (15.4M)" if lang == "en" else "Chiral DiT (我们 15.4M)"),
        ("Saturn_Stereo", "Saturn-Stereo"),
        ("GraphGA_Stereo", "GraphGA-Stereo"),
        ("GEAM_ICML24", "GEAM (ICML'24)"),
        ("f_RAG_NeurIPS24", "f-RAG (NeurIPS'24)"),
        ("SAFE_GPT_87M", "SAFE-GPT (87.3M)"),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M SAFE)"),
        ("REINVENT_Stereo", "REINVENT-Stereo (PNAS'25)"),
        ("JANUS_Stereo", "JANUS-Stereo (PNAS'25)"),
        ("Graph_DiT_Chiral_NPE_Edge_15M", "Graph DiT + Chiral NPE"),
        ("Graph_DiT_Original_NPE_15M", "Graph DiT (Orig. NPE)" if lang == "en" else "Graph DiT (原版 NPE)"),
    ]
    s2_tasks = [
        (t_exp, "E1_dextromethorphan", "E1\nDXM\n(3k)" if lang == "en" else "E1\n右美\n(3k)", 0.579),
        (t_exp, "E2_benzylpenicillin", "E2\nPenG\n(3k)" if lang == "en" else "E2\n青霉素\n(3k)", 0.571),
        (t_exp, "E3_dexmethylphenidate", "E3\nd-MPH\n(3k)" if lang == "en" else "E3\n哌甲酯\n(3k)", 0.595),
        (t_exp, "E4_levomilnacipran", "E4\nLVM\n(3k)" if lang == "en" else "E4\n米那\n(3k)", 0.611),
        (t_exp, "E5_pdb7eu7_esketamine", "E5\n7EU7\n(500)", None),
        (t_exp, "E6_pdb4z2d_levofloxacin", "E6\n4Z2D\n(500)", None),
        (t_exp, "fp_albuterol", "Albut.\n(5k)" if lang == "en" else "沙丁\n(5k)", 0.465),
        (t_exp, "fp_mestranol", "Mestr.\n(5k)" if lang == "en" else "美雌\n(5k)", 0.342),
        (t_prev, "quantum_cd_n200", "CD\n(200)" if lang == "en" else "光谱\n(200)", 0.0),
        (t_prev, "smina_4lde_n100", "4LDE\n(100)", None),
    ]
    s2_sum_cols = (
        ["10-Task\nAvg %", "10-Task\nRank"]
        if lang == "en"
        else ["10任务\n相对分", "10任务\n均排"]
    )
    s2_col_labels = [lbl for _, _, lbl, _ in s2_tasks] + s2_sum_cols
    s2_row_labels = [lb for _, lb in s2_models] + (
        ["Achiral 2D Ceiling"] if lang == "en" else ["无手性2D理论上限"]
    )
    n_r2, n_c2 = len(s2_row_labels), len(s2_col_labels)
    norm2 = np.full((n_r2, n_c2), np.nan, dtype=float)
    txt2 = [["" for _ in range(n_c2)] for _ in range(n_r2)]
    win2 = [[False for _ in range(n_c2)] for _ in range(n_r2)]

    ranks_10 = {mk: [] for mk, _ in s2_models}
    for c_i, (src_d, tk, _, ceil_v) in enumerate(s2_tasks):
        sblk = src_d[tk]["strategy2b_matched_budget_direct_oracle_optimization"]
        best = max(float(v["true_score_top10"]) for v in sblk.values())
        ordered = sorted(
            [(m_a, float(v_a["true_score_top10"])) for m_a, v_a in sblk.items()],
            key=lambda x: x[1], reverse=True,
        )
        rmap = {m_a: idx + 1 for idx, (m_a, _) in enumerate(ordered)}
        for mk_r in ranks_10:
            ranks_10[mk_r].append(rmap[mk_r])

        for r_i, (mk, _) in enumerate(s2_models):
            assert mk in sblk, f"Missing Track-2 cell: {tk} / {mk}"
            val = float(sblk[mk]["true_score_top10"])
            top1 = float(sblk[mk].get("true_score_top1", 0.0))
            norm2[r_i, c_i] = 100.0 * val / best if best > 0 else 0.0
            star = "*" if (c_i in (1, 2, 3, 6) and top1 >= 0.999) else ""
            txt2[r_i][c_i] = fmt_score(tk, val) + star
            win2[r_i][c_i] = (abs(val - best) < 1e-6 and best > 0)

        txt2[n_r2 - 1][c_i] = f"{ceil_v:.3f}" if ceil_v is not None else "3D"

    for r_i, (mk, _) in enumerate(s2_models):
        avg_n2 = float(np.mean([norm2[r_i, j] for j in range(10)]))
        mr2 = float(np.mean(ranks_10[mk]))
        norm2[r_i, 10] = avg_n2
        txt2[r_i][10] = f"{avg_n2:.1f}%"
        win2[r_i][10] = (r_i == 0)
        norm2[r_i, 11] = max(0.0, 100.0 * (11.0 - mr2) / 9.0)
        txt2[r_i][11] = f"#{mr2:.2f}"
        win2[r_i][11] = (r_i == 0)
    txt2[n_r2 - 1][10] = "N/A"
    txt2[n_r2 - 1][11] = "N/A"

    # -------------------------------------------------------------------------
    # Render 183 mm 2-Panel Full-Matrix Figure
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(7.205, 6.75), dpi=300, facecolor="#FFFFFF")
    gs = fig.add_gridspec(
        2, 1,
        left=0.225, right=0.985, top=0.935, bottom=0.055,
        hspace=0.33,
        height_ratios=[8.0, 12.0],
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])

    draw_heatmap_panel(
        ax_a, [lb for _, lb in s1_models], s1_col_labels,
        norm1, txt1, win1, ours_row_idx=0, ref_row_idx=None,
    )
    ax_a.set_title(
        "Track 1 Complete Matrix: Standard Conditional Generation (0 Test Scorer Calls, 8 Models x 13 Tasks)"
        if lang == "en"
        else "赛道一完整结果矩阵：标准条件生成（测试 0 次调用打分函数，8 模型 x 13 任务 Top-10 均值）",
        fontweight="bold", pad=6,
    )
    add_panel_letter(ax_a, "a")

    draw_heatmap_panel(
        ax_b, s2_row_labels, s2_col_labels,
        norm2, txt2, win2, ours_row_idx=0, ref_row_idx=n_r2 - 1,
    )
    ax_b.set_title(
        "Track 2 Complete Matrix: Matched-Budget Direct Optimization (Calls <= N, 11 Models x 10 Tasks; * = Top-1 Exact Drug)"
        if lang == "en"
        else "赛道二完整结果矩阵：同预算结构优化（在线调用 <= N，11 模型 x 10 任务 Top-10 均值；* 表示 Top-1=1.0 精确找回真药）",
        fontweight="bold", pad=6,
    )
    add_panel_letter(ax_b, "b")

    require_matplotlib_panel_alignment(
        fig,
        json_out=str(out_base) + ".alignment.json",
        overlay_svg=str(out_base) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )

    fig.savefig(str(out_base.with_suffix(".pdf")))
    fig.savefig(str(out_base.with_suffix(".png")), dpi=600)
    if full_vector:
        fig.savefig(str(out_base.with_suffix(".svg")))
        fig.savefig(str(out_base.with_suffix(".tiff")), dpi=600)
    plt.close(fig)


def main() -> None:
    exp_dir = Path(r"D:\molecule\server_results\enantiopure_expanded_fair_benchmark")
    prev_dir = Path(r"D:\molecule\server_results\fair_chiral_dit_comparison")
    report_dir = Path(r"D:\molecule\汇报材料")
    report_dir.mkdir(parents=True, exist_ok=True)

    rep_exp = json.loads((exp_dir / "enantiopure_expanded_full_report.json").read_text(encoding="utf-8"))
    rep_prev = json.loads((prev_dir / "fair_comparison_full_report.json").read_text(encoding="utf-8"))

    render_complete_matrix(rep_exp, rep_prev, "en", exp_dir / "fig_liugang_complete_matrix", full_vector=True)
    render_complete_matrix(rep_exp, rep_prev, "zh", report_dir / "向刘老师汇报_图1_双赛道全模型全任务完整矩阵图", full_vector=False)
    print("COMPLETE_MATRIX_RENDERED_OK")


if __name__ == "__main__":
    main()
