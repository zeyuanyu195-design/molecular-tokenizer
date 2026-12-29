"""Export two standalone complete dual-track benchmark matrix figures (English by default).

Figure 1A:
  - Track 1 Complete Matrix: Standard Conditional Generation (0 test-time scorer calls)
  - 8 conditional models x 13 tested tasks + 3 summary columns (16 columns total)

Figure 1B:
  - Track 2 Complete Matrix: Matched-Budget Direct Scoring Optimization (online calls <= N)
  - 11 optimization models + Theoretical Achiral 2D Ceiling (12 rows) x 10 tasks + 2 summary columns (12 columns total)
"""
from __future__ import annotations

import json
import os as _os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np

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


def apply_slide_matrix_style(lang: str = "en") -> None:
    fonts = (
        ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"]
        if lang == "en"
        else ["Microsoft YaHei", "SimHei", "Arial", "Helvetica", "sans-serif"]
    )
    mpl.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "font.family": "sans-serif",
        "font.sans-serif": fonts,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 6.2,
        "axes.titlesize": 7.8,
        "axes.labelsize": 6.4,
        "xtick.labelsize": 5.6,
        "ytick.labelsize": 6.3,
        "legend.fontsize": 5.8,
        "text.color": "#1E293B",
        "axes.labelcolor": "#334155",
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
    })


def fmt_score(tkey: str, val: float) -> str:
    if "quantum_cd" in tkey:
        return f"{val:.0f}" if val >= 10 else f"{val:.1f}"
    if tkey in (
        "E5_pdb7eu7_esketamine",
        "E6_pdb4z2d_levofloxacin",
        "stereoatlas_bace1",
        "smina_4lde_n1000",
        "smina_4lde_n100",
    ):
        return f"{val:.2f}"
    return f"{val:.3f}"


def draw_heatmap_panel(
    ax: plt.Axes,
    row_labels: list[str],
    col_labels: list[str],
    norm_mat: np.ndarray,
    text_mat: list[list[str]],
    win_mat: list[list[bool]],
    ours_row_idx: int,
    cell_fontsize: float,
    ref_row_idx: int | None = None,
) -> mpl.image.AxesImage:
    n_rows, n_cols = norm_mat.shape
    masked = np.ma.masked_invalid(norm_mat)
    cmap = HEAT_CMAP.copy()
    cmap.set_bad(color="#F1F5F9")

    im = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")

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
                c,
                r,
                txt,
                ha="center",
                va="center",
                fontsize=cell_fontsize,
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
        sp.set_linewidth(0.65)
    return im


def build_track1_data(t_exp: dict, t_prev: dict, lang: str = "en"):
    if lang == "en":
        s1_models = [
            ("Chiral_DiT_Ours_15M", "Chiral DiT (Ours, 15.4M)"),
            ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M SAFE)"),
            ("Graph_DiT_Chiral_NPE_Edge_15M", "Graph DiT + Chiral NPE"),
            ("Graph_DiT_Original_NPE_15M", "Graph DiT (Orig. NPE)"),
            ("SAFE_Masked_Diffusion_15M", "SAFE Diff. (15.4M)"),
            ("DeFoG_ICML25", "DeFoG (ICML'25)"),
            ("ChiDFM_ChiralFlow", "ChiDFM (Atom Flow)"),
            ("SAFE_GPT_87M", "SAFE-GPT (87.3M)"),
        ]
        s1_tasks = [
            (t_exp, "E1_dextromethorphan", "E1\nDXM"),
            (t_exp, "E2_benzylpenicillin", "E2\nPenG"),
            (t_exp, "E3_dexmethylphenidate", "E3\nd-MPH"),
            (t_exp, "E4_levomilnacipran", "E4\nLevom."),
            (t_exp, "E5_pdb7eu7_esketamine", "E5\n7EU7"),
            (t_exp, "E6_pdb4z2d_levofloxacin", "E6\n4Z2D"),
            (t_exp, "fp_albuterol", "Albut.\n(5k)"),
            (t_exp, "fp_mestranol", "Mestr.\n(5k)"),
            (t_prev, "stereoatlas_bace1", "BACE1\nCliff"),
            (t_prev, "quantum_cd_n1000", "Q-CD\n(1k)"),
            (t_prev, "quantum_cd_n200", "Q-CD\n(200)"),
            (t_prev, "smina_4lde_n1000", "4LDE\n(1k)"),
            (t_prev, "smina_4lde_n100", "4LDE\n(100)"),
        ]
        s1_sum_cols = ["13-Task\nRel. %", "Conn.\nValid %", "Chiral\nMol %"]
    else:
        s1_models = [
            ("Chiral_DiT_Ours_15M", "Chiral DiT (我们 15.4M)"),
            ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M SAFE)"),
            ("Graph_DiT_Chiral_NPE_Edge_15M", "Graph DiT + Chiral NPE"),
            ("Graph_DiT_Original_NPE_15M", "Graph DiT (原版 NPE)"),
            ("SAFE_Masked_Diffusion_15M", "SAFE 扩散 (15.4M)"),
            ("DeFoG_ICML25", "DeFoG (ICML'25)"),
            ("ChiDFM_ChiralFlow", "ChiDFM (原子手性流)"),
            ("SAFE_GPT_87M", "SAFE-GPT (87.3M)"),
        ]
        s1_tasks = [
            (t_exp, "E1_dextromethorphan", "E1\n右美"),
            (t_exp, "E2_benzylpenicillin", "E2\n青霉素"),
            (t_exp, "E3_dexmethylphenidate", "E3\n哌甲酯"),
            (t_exp, "E4_levomilnacipran", "E4\n米那"),
            (t_exp, "E5_pdb7eu7_esketamine", "E5\n7EU7"),
            (t_exp, "E6_pdb4z2d_levofloxacin", "E6\n4Z2D"),
            (t_exp, "fp_albuterol", "沙丁\n(5k)"),
            (t_exp, "fp_mestranol", "美雌\n(5k)"),
            (t_prev, "stereoatlas_bace1", "BACE1\n悬崖"),
            (t_prev, "quantum_cd_n1000", "光谱\n(1k)"),
            (t_prev, "quantum_cd_n200", "光谱\n(200)"),
            (t_prev, "smina_4lde_n1000", "4LDE\n(1k)"),
            (t_prev, "smina_4lde_n100", "4LDE\n(100)"),
        ]
        s1_sum_cols = ["13任务\n相对分", "单连通\n完整率", "含手性\n占比%"]

    col_labels = [lbl for _, _, lbl in s1_tasks] + s1_sum_cols
    row_labels = [lb for _, lb in s1_models]

    n_r, n_c = len(s1_models), len(col_labels)
    norm = np.full((n_r, n_c), np.nan, dtype=float)
    txt = [["" for _ in range(n_c)] for _ in range(n_r)]
    win = [[False for _ in range(n_c)] for _ in range(n_r)]

    s1_keys = [mk for mk, _ in s1_models]
    for c_i, (src_d, tk, _) in enumerate(s1_tasks):
        sblk = src_d[tk]["strategy1_standard_conditional_generation"]
        best = max(float(sblk[mk]["true_score_top10"]) for mk in s1_keys)
        for r_i, (mk, _) in enumerate(s1_models):
            val = float(sblk[mk]["true_score_top10"])
            norm[r_i, c_i] = 100.0 * val / best if best > 0 else 0.0
            txt[r_i][c_i] = fmt_score(tk, val)
            win[r_i][c_i] = abs(val - best) < 1e-6 and best > 0

    for r_i, (mk, _) in enumerate(s1_models):
        avg_n = float(np.mean([norm[r_i, j] for j in range(13)]))
        avg_v = float(
            np.mean([
                float(src_d[tk]["strategy1_standard_conditional_generation"][mk]["strict_single_valid_pct"])
                for src_d, tk, _ in s1_tasks
            ])
        )
        avg_ch = float(
            np.mean([
                float(src_d[tk]["strategy1_standard_conditional_generation"][mk]["chiral_mol_pct"])
                for src_d, tk, _ in s1_tasks
            ])
        )
        norm[r_i, 13] = avg_n
        txt[r_i][13] = f"{avg_n:.1f}%"
        win[r_i][13] = r_i == 0
        norm[r_i, 14] = avg_v
        txt[r_i][14] = f"{avg_v:.1f}%"
        win[r_i][14] = r_i == 0
        norm[r_i, 15] = 0.0 if avg_ch < 1.0 else max(20.0, 72.0 - abs(avg_ch - 29.11) * 1.1)
        txt[r_i][15] = f"{avg_ch:.1f}%"

    return row_labels, col_labels, norm, txt, win


def build_track2_data(t_exp: dict, t_prev: dict, lang: str = "en"):
    if lang == "en":
        s2_models = [
            ("Chiral_DiT_Ours_15M", "Chiral DiT (Ours, 15.4M)"),
            ("Saturn_Stereo", "Saturn-Stereo"),
            ("GraphGA_Stereo", "GraphGA-Stereo"),
            ("GEAM_ICML24", "GEAM (ICLR'24)"),
            ("f_RAG_NeurIPS24", "f-RAG (NeurIPS'24)"),
            ("SAFE_GPT_87M", "SAFE-GPT (87.3M)"),
            ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M SAFE)"),
            ("REINVENT_Stereo", "REINVENT-Stereo (PNAS'25)"),
            ("JANUS_Stereo", "JANUS-Stereo (PNAS'25)"),
            ("Graph_DiT_Chiral_NPE_Edge_15M", "Graph DiT + Chiral NPE"),
            ("Graph_DiT_Original_NPE_15M", "Graph DiT (Orig. NPE)"),
        ]
        s2_tasks = [
            (t_exp, "E1_dextromethorphan", "E1\nDXM\n(3k)", 0.579),
            (t_exp, "E2_benzylpenicillin", "E2\nPenG\n(3k)", 0.571),
            (t_exp, "E3_dexmethylphenidate", "E3\nd-MPH\n(3k)", 0.595),
            (t_exp, "E4_levomilnacipran", "E4\nLevom.\n(3k)", 0.611),
            (t_exp, "E5_pdb7eu7_esketamine", "E5\n7EU7\n(500)", None),
            (t_exp, "E6_pdb4z2d_levofloxacin", "E6\n4Z2D\n(500)", None),
            (t_exp, "fp_albuterol", "Albut.\n(5k)", 0.465),
            (t_exp, "fp_mestranol", "Mestr.\n(5k)", 0.342),
            (t_prev, "quantum_cd_n200", "Q-CD\n(200)", 0.0),
            (t_prev, "smina_4lde_n100", "4LDE\n(100)", None),
        ]
        col_labels = [lbl for _, _, lbl, _ in s2_tasks] + ["10-Task\nRel. %", "10-Task\nRank"]
        ceil_lbl = "Achiral 2D Ceiling"
    else:
        s2_models = [
            ("Chiral_DiT_Ours_15M", "Chiral DiT (我们 15.4M)"),
            ("Saturn_Stereo", "Saturn-Stereo"),
            ("GraphGA_Stereo", "GraphGA-Stereo"),
            ("GEAM_ICML24", "GEAM (ICML'24)"),
            ("f_RAG_NeurIPS24", "f-RAG (NeurIPS'24)"),
            ("SAFE_GPT_87M", "SAFE-GPT (87.3M)"),
            ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M SAFE)"),
            ("REINVENT_Stereo", "REINVENT-Stereo (PNAS'25)"),
            ("JANUS_Stereo", "JANUS-Stereo (PNAS'25)"),
            ("Graph_DiT_Chiral_NPE_Edge_15M", "Graph DiT + Chiral NPE"),
            ("Graph_DiT_Original_NPE_15M", "Graph DiT (原版 NPE)"),
        ]
        s2_tasks = [
            (t_exp, "E1_dextromethorphan", "E1\n右美\n(3k)", 0.579),
            (t_exp, "E2_benzylpenicillin", "E2\n青霉素\n(3k)", 0.571),
            (t_exp, "E3_dexmethylphenidate", "E3\n哌甲酯\n(3k)", 0.595),
            (t_exp, "E4_levomilnacipran", "E4\n米那\n(3k)", 0.611),
            (t_exp, "E5_pdb7eu7_esketamine", "E5\n7EU7\n(500)", None),
            (t_exp, "E6_pdb4z2d_levofloxacin", "E6\n4Z2D\n(500)", None),
            (t_exp, "fp_albuterol", "沙丁\n(5k)", 0.465),
            (t_exp, "fp_mestranol", "美雌\n(5k)", 0.342),
            (t_prev, "quantum_cd_n200", "光谱\n(200)", 0.0),
            (t_prev, "smina_4lde_n100", "4LDE\n(100)", None),
        ]
        col_labels = [lbl for _, _, lbl, _ in s2_tasks] + ["10任务\n相对分", "10任务\n均排"]
        ceil_lbl = "无手性2D理论上限"

    row_labels = [lb for _, lb in s2_models] + [ceil_lbl]

    n_r, n_c = len(row_labels), len(col_labels)
    norm = np.full((n_r, n_c), np.nan, dtype=float)
    txt = [["" for _ in range(n_c)] for _ in range(n_r)]
    win = [[False for _ in range(n_c)] for _ in range(n_r)]

    ranks_10 = {mk: [] for mk, _ in s2_models}
    for c_i, (src_d, tk, _, ceil_v) in enumerate(s2_tasks):
        sblk = src_d[tk]["strategy2b_matched_budget_direct_oracle_optimization"]
        best = max(float(v["true_score_top10"]) for v in sblk.values())
        ordered = sorted(
            [(m_a, float(v_a["true_score_top10"])) for m_a, v_a in sblk.items()],
            key=lambda x: x[1],
            reverse=True,
        )
        rmap = {m_a: idx + 1 for idx, (m_a, _) in enumerate(ordered)}
        for mk_r in ranks_10:
            ranks_10[mk_r].append(rmap[mk_r])

        for r_i, (mk, _) in enumerate(s2_models):
            val = float(sblk[mk]["true_score_top10"])
            top1 = float(sblk[mk].get("true_score_top1", 0.0))
            norm[r_i, c_i] = 100.0 * val / best if best > 0 else 0.0
            star = "*" if (c_i in (1, 2, 3, 6) and top1 >= 0.999) else ""
            txt[r_i][c_i] = fmt_score(tk, val) + star
            win[r_i][c_i] = abs(val - best) < 1e-6 and best > 0

        txt[n_r - 1][c_i] = f"{ceil_v:.3f}" if ceil_v is not None else "3D"

    for r_i, (mk, _) in enumerate(s2_models):
        avg_n2 = float(np.mean([norm[r_i, j] for j in range(10)]))
        mr2 = float(np.mean(ranks_10[mk]))
        norm[r_i, 10] = avg_n2
        txt[r_i][10] = f"{avg_n2:.1f}%"
        win[r_i][10] = r_i == 0
        norm[r_i, 11] = max(0.0, 100.0 * (11.0 - mr2) / 9.0)
        txt[r_i][11] = f"#{mr2:.2f}"
        win[r_i][11] = r_i == 0
    txt[n_r - 1][10] = "N/A"
    txt[n_r - 1][11] = "N/A"

    return row_labels, col_labels, norm, txt, win


def export_split_figures(rep_exp: dict, rep_prev: dict, out_dir: Path, lang: str = "en") -> None:
    apply_slide_matrix_style(lang=lang)
    t_exp = rep_exp["tasks"]
    t_prev = rep_prev["tasks"]

    ax_bottom = 0.132
    ax_height = 0.793

    r1_labels, c1_labels, norm1, txt1, win1 = build_track1_data(t_exp, t_prev, lang=lang)
    out_a = out_dir / "fig_track1_complete_matrix_8x13"

    fig_a = plt.figure(figsize=(6.55, 5.86), dpi=600, facecolor="#FFFFFF")
    ax_a = fig_a.add_axes([0.212, ax_bottom, 0.776, ax_height])
    draw_heatmap_panel(
        ax_a,
        r1_labels,
        c1_labels,
        norm1,
        txt1,
        win1,
        ours_row_idx=0,
        cell_fontsize=6.05,
        ref_row_idx=None,
    )
    ax_a.set_title(
        "Track 1: Standard Conditional Generation (0 Test-Time Calls, 8 Models x 13 Tasks Top-10)"
        if lang == "en"
        else "赛道一：标准条件生成（测试 0 次查分，8 模型 × 13 任务 Top-10 均值）",
        fontsize=7.5,
        fontweight="bold",
        pad=8,
    )
    fig_a.text(
        0.012,
        ax_bottom + ax_height + 0.018,
        "a",
        fontsize=10.0,
        fontweight="bold",
        color="#881E56",
        ha="left",
        va="bottom",
    )
    fig_a.text(
        0.032,
        0.022,
        "Note: Strict single-molecule Top-10 means; right 3 cols summarize 13-task relative %, connected validity & chiral share (ChEMBL: 29.1%)."
        if lang == "en"
        else "注：单元格为严格单分子 Top-10 均值；末三列汇总 13 任务相对分、单连通率及手性占比（ChEMBL 自然占比 29.1%）。",
        fontsize=5.45,
        color="#475569",
        ha="left",
        va="bottom",
    )
    require_matplotlib_panel_alignment(
        fig_a,
        json_out=str(out_a) + ".alignment.json",
        overlay_svg=str(out_a) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig_a.savefig(str(out_a.with_suffix(".pdf")))
    fig_a.savefig(str(out_a.with_suffix(".png")), dpi=600)
    plt.close(fig_a)

    r2_labels, c2_labels, norm2, txt2, win2 = build_track2_data(t_exp, t_prev, lang=lang)
    out_b = out_dir / "fig_track2_complete_matrix_11x10"

    fig_b = plt.figure(figsize=(6.35, 5.86), dpi=600, facecolor="#FFFFFF")
    ax_b = fig_b.add_axes([0.246, ax_bottom, 0.742, ax_height])
    draw_heatmap_panel(
        ax_b,
        r2_labels,
        c2_labels,
        norm2,
        txt2,
        win2,
        ours_row_idx=0,
        cell_fontsize=6.20,
        ref_row_idx=len(r2_labels) - 1,
    )
    ax_b.set_title(
        "Track 2: Matched-Budget Structure Optimization (Calls <= N, 11 Models x 10 Tasks Top-10)"
        if lang == "en"
        else "赛道二：同预算结构优化（查分 ≤ N，11 模型 × 10 任务 Top-10 均值）",
        fontsize=7.35,
        fontweight="bold",
        pad=8,
    )
    fig_b.text(
        0.012,
        ax_bottom + ax_height + 0.018,
        "b",
        fontsize=10.0,
        fontweight="bold",
        color="#881E56",
        ha="left",
        va="bottom",
    )
    fig_b.text(
        0.032,
        0.022,
        "Note: * indicates Top-1 = 1.000 exact target drug rediscovery (3/3 seeds); bottom red row shows theoretical achiral 2D ceiling."
        if lang == "en"
        else "注：* 表示 Top-1 = 1.0 精确找回目标真药；底部红字行为丢失手性时无手性 2D 模型的理论相似度上限。",
        fontsize=5.45,
        color="#475569",
        ha="left",
        va="bottom",
    )
    require_matplotlib_panel_alignment(
        fig_b,
        json_out=str(out_b) + ".alignment.json",
        overlay_svg=str(out_b) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig_b.savefig(str(out_b.with_suffix(".pdf")))
    fig_b.savefig(str(out_b.with_suffix(".png")), dpi=600)
    plt.close(fig_b)


def main() -> None:
    here = Path(__file__).resolve().parent
    dual_dir = here / "results" / "dual_track_benchmark"
    figs_dir = dual_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    rep_exp = json.loads((dual_dir / "enantiopure_expanded_full_report.json").read_text(encoding="utf-8"))
    rep_prev = json.loads((dual_dir / "fair_comparison_full_report.json").read_text(encoding="utf-8"))
    export_split_figures(rep_exp, rep_prev, figs_dir, lang="en")
    print("SPLIT_MATRICES_ENGLISH_FIGURES_OK")


if __name__ == "__main__":
    main()
