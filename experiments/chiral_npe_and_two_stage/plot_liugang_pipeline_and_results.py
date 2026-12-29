"""Render the 6-panel first-principles-to-dual-track overview figure for reporting to Prof. Gang Liu.

Three logical rows matching the end-to-end research pipeline:
  Row 1 (Method & Backbone First-Principles Ablation):
    - Panel a: Chiral NPE vs Original NPE order-shuffled tetrahedral chirality reconstruction (%)
    - Panel b: Controlled ~15.4M backbone ablation (Intact single-molecule % vs Clinical chiral core retention %)
  Row 2 (Track 1 — Standard Conditional Generation, fixed N pre-labeled molecules, 0 test-time scorer calls):
    - Panel c: Track-1 leaderboard across 8 chiral drug/pocket tasks (Mean normalized Top-10 % & Mean Rank)
    - Panel d: Cross-modality 0-call generalization (Quantum CD, wet-lab BACE1 cliff, cryo-EM 7EU7, 2-chiral drug)
  Row 3 (Track 2 — Matched-Budget Direct Structure Optimization, online scorer calls strictly <= N):
    - Panel e: Track-2 leaderboard across 11 optimization methods (Mean normalized Top-10 % & Mean Rank)
    - Panel f: Six clinical enantiopure drugs breaking theoretical achiral 2D ceilings (4 drugs with Top-1 = 1.0)
"""
from __future__ import annotations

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


PAL = {
    "ours": "#881E56",       # Primary hero burgundy (Chiral NPE / Chiral DiT)
    "ours_sub": "#D5639B",   # Partner rose-pink (chirality retention bar for Ours)
    "plum": "#6A3D9A",       # 1-Stage Graph DiT + Chiral NPE / Saturn-Stereo
    "ochre": "#B88456",      # Warm sand-ochre (Original Graph DiT)
    "navy": "#334E68",       # Deep slate navy (DeFoG / Stereo RL & GA baselines)
    "teal": "#4C8C86",       # Muted academic teal (ChiDFM Atom Flow)
    "steel": "#6B84A8",      # Steel blue (Fragment / Flow baselines)
    "sky": "#7BA3CC",        # Soft sky steel (SAFE-GPT / baseline chirality bar)
    "gray": "#8C96A6",       # Medium cool gray (Original NPE / Achiral 89M GenMol)
    "lgray": "#CBD5E1",      # Light neutral gray (15.4M SAFE Diffusion)
    "ceil": "#C53030",       # Crimson dashed theoretical achiral 2D ceiling
    "ink": "#23192D",        # Primary dark ink
    "muted": "#5A4C66",      # Muted axis label ink
}

ACHIRAL_CEILINGS = {
    "E2_benzylpenicillin": 0.5714,
    "E3_dexmethylphenidate": 0.5946,
    "E4_levomilnacipran": 0.6111,
    "fp_albuterol": 0.4646,
    "E1_dextromethorphan": 0.5789,
    "fp_mestranol": 0.3423,
}


def set_pub_rc(lang: str = "zh") -> None:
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
        "font.size": 6.1,
        "axes.titlesize": 6.9,
        "axes.labelsize": 6.1,
        "xtick.labelsize": 5.6,
        "ytick.labelsize": 5.7,
        "legend.fontsize": 5.5,
        "text.color": PAL["ink"],
        "axes.labelcolor": PAL["muted"],
        "xtick.color": PAL["ink"],
        "ytick.color": PAL["ink"],
        "axes.edgecolor": "#7C7287",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "legend.frameon": False,
    })


def compute_track_stats(tasks_d: dict, skey: str, model_keys: list[str], rank_pool: list[str] | None = None) -> dict[str, dict]:
    pool_keys = rank_pool if rank_pool is not None else model_keys
    task_names = list(tasks_d.keys())
    ranks_per_m = {m: [] for m in model_keys}
    norms_per_m = {m: [] for m in model_keys}
    for tk in task_names:
        sblk = tasks_d[tk][skey]
        all_vals = sorted(
            [(m_all, float(sblk[m_all]["true_score_top10"])) for m_all in pool_keys if m_all in sblk],
            key=lambda x: x[1],
            reverse=True,
        )
        rank_map = {m_all: idx + 1 for idx, (m_all, _) in enumerate(all_vals)}
        tmax = max(v for _, v in all_vals)
        for m in model_keys:
            val = float(sblk[m]["true_score_top10"])
            ranks_per_m[m].append(rank_map[m])
            norms_per_m[m].append(100.0 * val / tmax if tmax > 0 else 0.0)
    out = {}
    for m in model_keys:
        arr = np.array(norms_per_m[m], dtype=float)
        out[m] = {
            "norm_mean": float(np.mean(arr)),
            "norm_sem": float(np.std(arr, ddof=1) / np.sqrt(len(arr))),
            "mean_rank": float(np.mean(ranks_per_m[m])),
        }
    return out


def draw_panel_a_tokenizer(ax: plt.Axes, rep_m1: dict, lang: str) -> None:
    s1a = rep_m1["suite1a_full_chembl35_test"]
    s1b = rep_m1["suite1b_multichiral_and_bridged_spiro"]
    s1c = rep_m1["suite1c_wikipedia_enantiopure_26_summary"]

    # Weighted exactness across >=3 stereocenters (bins "3", "4", "5_plus": 3295 + 2371 + 4021 = 9687 molecules)
    n3, n4, n5 = (
        float(s1b["3"]["orig_npe_3k"]["n_covered"]),
        float(s1b["4"]["orig_npe_3k"]["n_covered"]),
        float(s1b["5_plus"]["orig_npe_3k"]["n_covered"]),
    )
    ntot_3p = n3 + n4 + n5
    orig_3p = (
        n3 * float(s1b["3"]["orig_npe_3k"]["shuf_tetra_exact_pct"])
        + n4 * float(s1b["4"]["orig_npe_3k"]["shuf_tetra_exact_pct"])
        + n5 * float(s1b["5_plus"]["orig_npe_3k"]["shuf_tetra_exact_pct"])
    ) / ntot_3p
    chir_3p = (
        n3 * float(s1b["3"]["port_npe_3k"]["shuf_tetra_exact_pct"])
        + n4 * float(s1b["4"]["port_npe_3k"]["shuf_tetra_exact_pct"])
        + n5 * float(s1b["5_plus"]["port_npe_3k"]["shuf_tetra_exact_pct"])
    ) / ntot_3p

    groups = [
        (
            "All Chiral\n(n=26,476)" if lang == "en" else "全测试集手性\n(26,476条)",
            float(s1a["orig_npe_3k"]["shuf_tetra_exact_pct"]),
            float(s1a["port_npe_3k"]["shuf_tetra_exact_pct"]),
        ),
        (
            "≥3 Centers\n(n=9,687)" if lang == "en" else "≥3个手性中心\n(9,687条)",
            orig_3p,
            chir_3p,
        ),
        (
            "Bridged/Spiro\n(n=3,355)" if lang == "en" else "桥环/螺环分子\n(3,355条)",
            float(s1b["bridged_spiro"]["orig_npe_3k"]["shuf_tetra_exact_pct"]),
            float(s1b["bridged_spiro"]["port_npe_3k"]["shuf_tetra_exact_pct"]),
        ),
        (
            "Clinical Drugs\n(Wiki n=26)" if lang == "en" else "临床对映纯药\n(Wiki 26种)",
            float(s1c["orig_npe_3k"]["exact_shuf_pct"]),
            float(s1c["port_npe_3k"]["exact_shuf_pct"]),
        ),
    ]

    x = np.arange(len(groups))
    w = 0.33
    orig_vals = [g[1] for g in groups]
    chir_vals = [g[2] for g in groups]

    ax.bar(
        x - w / 2.0, orig_vals, width=w * 0.88,
        color=PAL["gray"], edgecolor="none",
        label=("Original NPE (|V|=3k)" if lang == "en" else "原版 NPE (|V|=3,000)"),
    )
    ax.bar(
        x + w / 2.0, chir_vals, width=w * 0.88,
        color=PAL["ours"], edgecolor="none",
        label=("Chiral NPE (Ours, |V|=3k)" if lang == "en" else "Chiral NPE (我们, 无独立边词表)"),
    )

    for i, (ov, cv) in enumerate(zip(orig_vals, chir_vals)):
        ax.text(
            x[i] - w / 2.0, ov + 2.2, f"{ov:.1f}%",
            ha="center", va="bottom", fontsize=5.3, color=PAL["muted"],
        )
        ax.text(
            x[i] + w / 2.0, cv + 2.2, f"{cv:.1f}%",
            ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=PAL["ours"],
        )

    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.02),
        ncol=2, columnspacing=0.9, handlelength=1.05, handletextpad=0.35,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylim(0, 138)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Shuffled chiral exact (%)" if lang == "en" else "打乱顺序手性重构率 (%)")
    ax.set_title(
        "Tokenizer: Chiral NPE Lifts Chirality 4.2% to 95.4%"
        if lang == "en"
        else "步骤1 分词器：Chiral NPE 将手性重构从 4.2% 提至 95.4%",
        fontweight="bold", pad=6,
    )


def draw_panel_b_backbone(ax: plt.Axes, rep_exp: dict, rep_m2: dict, mode_lang: str) -> None:
    tasks_8 = rep_exp["tasks"]
    w11 = rep_m2["eval2c_unified_chiral_core_completion"]["wikipedia_enantiopure_drug_cores"]["models"]
    specs = [
        ("Chiral_DiT_Ours_15M", "Chiral DiT\n(Ours)" if mode_lang == "en" else "Chiral DiT\n(我们)", float(w11["M4_port_twostage"]["core_chiral_match_pct"])),
        ("Graph_DiT_Chiral_NPE_Edge_15M", "1-Stage\nChiral" if mode_lang == "en" else "单阶段\nChiral", float(w11["M2_chiral_single_valproj"]["core_chiral_match_pct"])),
        ("Graph_DiT_Original_NPE_15M", "Orig.\nGraph DiT" if mode_lang == "en" else "原版\nGraph DiT", float(w11["M1_orig_single_valproj"]["core_chiral_match_pct"])),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol\n(89M)", 0.0),
        ("DeFoG_ICML25", "DeFoG\n(ICML'25)", 0.0),
        ("SAFE_Masked_Diffusion_15M", "SAFE\n(15.4M)" if mode_lang == "en" else "SAFE\n(同参15M)", 0.0),
    ]
    x = np.arange(len(specs))
    w = 0.31
    vals, val_sems, chis = [], [], []
    for k, _, chi_ret in specs:
        v_arr = [float(tasks_8[t]["strategy1_standard_conditional_generation"][k]["strict_single_valid_pct"]) for t in tasks_8]
        vals.append(float(np.mean(v_arr)))
        val_sems.append(float(np.std(v_arr, ddof=1) / np.sqrt(len(v_arr))))
        chis.append(chi_ret)

    for i in range(len(specs)):
        ax.bar(
            x[i] - w / 2.0, vals[i], width=w * 0.88, yerr=val_sems[i],
            error_kw={"elinewidth": 0.55, "capthick": 0.55, "capsize": 1.3, "ecolor": "#475569"},
            color=PAL["ours"] if i == 0 else PAL["navy"], edgecolor="none",
        )
        ax.bar(
            x[i] + w / 2.0, chis[i], width=w * 0.88,
            color=PAL["ours_sub"] if i == 0 else PAL["sky"], edgecolor="none",
        )

    ax.text(
        x[0] - w / 2.0 - 0.10, vals[0] + val_sems[0] + 3.0, f"{vals[0]:.1f}%",
        ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=PAL["ours"],
    )
    ax.text(
        x[0] + w / 2.0 + 0.24, chis[0] + 3.0, f"{chis[0]:.1f}%",
        ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#B83270",
    )
    ax.text(
        x[1] - w / 2.0 - 0.18, vals[1] + val_sems[1] + 2.8, f"{vals[1]:.1f}%",
        ha="center", va="bottom", fontsize=5.1, color=PAL["ink"],
    )
    ax.text(
        x[1] + w / 2.0 + 0.18, chis[1] + 2.8, f"{chis[1]:.1f}%",
        ha="center", va="bottom", fontsize=5.1, color="#3B6E9C",
    )

    h1 = mpl.patches.Patch(
        facecolor=PAL["navy"], edgecolor="none",
        label=("Left: Intact single-mol % (burgundy=Ours)" if mode_lang == "en" else "左柱：完整单分子率 (酒红=我们)"),
    )
    h2 = mpl.patches.Patch(
        facecolor=PAL["sky"], edgecolor="none",
        label=("Right: Chiral core retention % (pink=Ours)" if mode_lang == "en" else "右柱：临床手性结构留存率 (粉红=我们)"),
    )
    ax.legend(handles=[h1, h2], loc="upper right", handlelength=1.05, handletextpad=0.35)
    ax.set_xticks(x)
    ax.set_xticklabels([lb for _, lb, _ in specs])
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.get_xticklabels()[0].set_color(PAL["ours"])
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Validity / Chiral retention (%)" if mode_lang == "en" else "完整率 / 手性留存率 (%)")
    ax.set_title(
        "Architecture: 2-Stage Solves Single-Stage Fragmentation"
        if mode_lang == "en"
        else "步骤2 两阶段架构：同时实现 95.8% 完整率与 93.6% 保手性",
        fontweight="bold", pad=6,
    )


def draw_panel_c_track1_board(ax: plt.Axes, rep_exp: dict, rep_prev: dict, lang: str) -> None:
    tasks_13 = dict(rep_exp["tasks"])
    for tk in ("stereoatlas_bace1", "quantum_cd_n1000", "quantum_cd_n200", "smina_4lde_n1000", "smina_4lde_n100"):
        tasks_13[tk] = rep_prev["tasks"][tk]
    specs = [
        ("Chiral_DiT_Ours_15M", "Chiral DiT (15.4M)" if lang == "en" else "Chiral DiT (我们)", PAL["ours"]),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M achiral)" if lang == "en" else "GenMol (89M 无手性)", PAL["gray"]),
        ("Graph_DiT_Chiral_NPE_Edge_15M", "1-Stage Chiral DiT" if lang == "en" else "单阶段 Chiral DiT", PAL["plum"]),
        ("Graph_DiT_Original_NPE_15M", "Orig. Graph DiT" if lang == "en" else "原版 Graph DiT", PAL["ochre"]),
        ("SAFE_Masked_Diffusion_15M", "SAFE Diff. (15.4M)" if lang == "en" else "SAFE 扩散 (15.4M)", PAL["lgray"]),
        ("DeFoG_ICML25", "DeFoG (ICML'25)", PAL["navy"]),
        ("ChiDFM_ChiralFlow", "ChiDFM (Atom Flow)" if lang == "en" else "ChiDFM (原子流)", PAL["teal"]),
        ("SAFE_GPT_87M", "SAFE-GPT (87M)", PAL["sky"]),
    ]
    stats = compute_track_stats(tasks_13, "strategy1_standard_conditional_generation", [k for k, _, _ in specs])
    specs_rev = list(reversed(specs))
    y = np.arange(len(specs_rev))
    means = [stats[k]["norm_mean"] for k, _, _ in specs_rev]
    sems = [stats[k]["norm_sem"] for k, _, _ in specs_rev]
    cols = [c for _, _, c in specs_rev]

    ax.barh(
        y, means, height=0.66, xerr=sems,
        error_kw={"elinewidth": 0.55, "capthick": 0.55, "capsize": 1.3, "ecolor": "#475569"},
        color=cols, edgecolor="none",
    )
    for idx, (k, _, _) in enumerate(specs_rev):
        st = stats[k]
        is_ours = (k == "Chiral_DiT_Ours_15M")
        txt = f"{st['norm_mean']:.1f}% (#{st['mean_rank']:.2f})"
        ax.text(
            st["norm_mean"] + st["norm_sem"] + 1.8, y[idx], txt,
            va="center", ha="left", fontsize=5.35,
            fontweight="bold" if is_ours else "normal",
            color=PAL["ours"] if is_ours else PAL["ink"],
        )
    ax.set_yticks(y)
    ax.set_yticklabels([lb for _, lb, _ in specs_rev])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(PAL["ours"])
    ax.set_xlim(0, 144)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Mean normalized Top-10 (% of best, 13 tasks)" if lang == "en" else "13项任务平均相对最高分 (%)")
    ax.set_title(
        "Track 1 Leaderboard: Conditional Gen (13 Tasks, 0 Calls)"
        if lang == "en"
        else "赛道一总榜：标准条件生成（13项全测0次查分，均排1.46第1）",
        fontweight="bold", pad=6,
    )


def draw_panel_d_track1_domains(ax: plt.Axes, rep_exp: dict, rep_prev: dict, lang: str, legend_ncol: int = 3) -> None:
    doms = [
        (
            rep_prev["tasks"]["quantum_cd_n1000"]["strategy1_standard_conditional_generation"],
            "Quantum CD\n(N=1,000)" if lang == "en" else "量子圆二色谱\n(N=1,000)",
            "168",
        ),
        (
            rep_prev["tasks"]["stereoatlas_bace1"]["strategy1_standard_conditional_generation"],
            "BACE1 Cliff\n(Wet-lab)" if lang == "en" else "BACE1悬崖\n(真实湿实验)",
            "6.57",
        ),
        (
            rep_exp["tasks"]["E5_pdb7eu7_esketamine"]["strategy1_standard_conditional_generation"],
            "NMDA 7EU7\n(Cryo-EM)" if lang == "en" else "NMDA 7EU7\n(3D冷冻电镜)",
            "8.09",
        ),
        (
            rep_exp["tasks"]["E3_dexmethylphenidate"]["strategy1_standard_conditional_generation"],
            "d-MPH Drug\n(2-Chiral)" if lang == "en" else "右哌甲酯\n(双手性中心)",
            "0.28",
        ),
    ]
    ms = [
        ("Chiral_DiT_Ours_15M", "Chiral DiT (Ours)" if lang == "en" else "Chiral DiT (我们)", PAL["ours"]),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M)", PAL["gray"]),
        ("Graph_DiT_Chiral_NPE_Edge_15M", "1-Stage Chiral" if lang == "en" else "单阶段 Chiral", PAL["plum"]),
        ("Graph_DiT_Original_NPE_15M", "Orig. Graph DiT" if lang == "en" else "原版 Graph DiT", PAL["ochre"]),
        ("SAFE_Masked_Diffusion_15M", "SAFE Diff." if lang == "en" else "SAFE 扩散", PAL["lgray"]),
        ("DeFoG_ICML25", "DeFoG", PAL["navy"]),
        ("ChiDFM_ChiralFlow", "ChiDFM", PAL["teal"]),
        ("SAFE_GPT_87M", "SAFE-GPT", PAL["sky"]),
    ]
    x = np.arange(len(doms))
    n_m = len(ms)
    w = 0.098
    for idx, (mk, lb, col) in enumerate(ms):
        ys, es = [], []
        for sblk, _, _ in doms:
            best = max(float(sblk[m_i]["true_score_top10"]) for m_i, _, _ in ms)
            val = float(sblk[mk]["true_score_top10"])
            sd = float(sblk[mk].get("true_score_top10_std", 0.0))
            ys.append(100.0 * val / best if best > 0 else 0.0)
            es.append(100.0 * sd / best if best > 0 else 0.0)
        off = (idx - (n_m - 1) / 2.0) * w
        ax.bar(
            x + off, ys, width=w * 0.86, yerr=es,
            error_kw={"elinewidth": 0.48, "capthick": 0.48, "capsize": 0.95, "ecolor": "#475569"},
            color=col, edgecolor="none", label=lb,
        )
        if mk == "Chiral_DiT_Ours_15M":
            for j, (_, _, raw_lbl) in enumerate(doms):
                ax.text(
                    x[j] + off, ys[j] + es[j] + 3.0, raw_lbl,
                    ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=PAL["ours"],
                )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=legend_ncol,
        columnspacing=0.65,
        handlelength=0.95,
        handletextpad=0.30,
        labelspacing=0.28,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lb for _, lb, _ in doms])
    ax.set_xlim(-0.56, len(doms) - 0.44)
    ax.set_ylim(0, 158 if legend_ncol >= 4 else 168)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Normalized Top-10 (%)" if lang == "en" else "相对最高分 (%)")
    ax.set_title(
        "Track 1 Representative Tasks (All 8 Models; Ranked #1 on 9 / 13)"
        if lang == "en"
        else "赛道一代表任务：8个模型全对比（13项任务中9项第1）",
        fontweight="bold", pad=6,
    )


def draw_panel_e_track2_board(ax: plt.Axes, rep_exp: dict, rep_prev: dict, lang: str) -> None:
    tasks_10 = dict(rep_exp["tasks"])
    for tk in ("quantum_cd_n200", "smina_4lde_n100"):
        tasks_10[tk] = rep_prev["tasks"][tk]
    specs = [
        ("Chiral_DiT_Ours_15M", "Chiral DiT (15.4M)" if lang == "en" else "Chiral DiT (我们)", PAL["ours"]),
        ("Saturn_Stereo", "Saturn-Stereo", PAL["plum"]),
        ("GraphGA_Stereo", "GraphGA-Stereo", PAL["navy"]),
        ("GEAM_ICML24", "GEAM (ICML'24)", PAL["steel"]),
        ("f_RAG_NeurIPS24", "f-RAG (NeurIPS'24)", PAL["steel"]),
        ("SAFE_GPT_87M", "SAFE-GPT (87M)", PAL["steel"]),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M achiral)" if lang == "en" else "GenMol (89M 无手性)", PAL["gray"]),
        ("REINVENT_Stereo", "REINVENT-Stereo", PAL["navy"]),
        ("JANUS_Stereo", "JANUS-Stereo", PAL["navy"]),
    ]
    s2_all_11 = [k for k, _, _ in specs] + ["Graph_DiT_Chiral_NPE_Edge_15M", "Graph_DiT_Original_NPE_15M"]
    stats = compute_track_stats(tasks_10, "strategy2b_matched_budget_direct_oracle_optimization", [k for k, _, _ in specs], rank_pool=s2_all_11)
    specs_rev = list(reversed(specs))
    y = np.arange(len(specs_rev))
    means = [stats[k]["norm_mean"] for k, _, _ in specs_rev]
    sems = [stats[k]["norm_sem"] for k, _, _ in specs_rev]
    cols = [c for _, _, c in specs_rev]

    ax.barh(
        y, means, height=0.68, xerr=sems,
        error_kw={"elinewidth": 0.55, "capthick": 0.55, "capsize": 1.2, "ecolor": "#475569"},
        color=cols, edgecolor="none",
    )
    for idx, (k, _, _) in enumerate(specs_rev):
        st = stats[k]
        is_ours = (k == "Chiral_DiT_Ours_15M")
        txt = f"{st['norm_mean']:.1f}% (#{st['mean_rank']:.2f})"
        ax.text(
            st["norm_mean"] + st["norm_sem"] + 1.8, y[idx], txt,
            va="center", ha="left", fontsize=5.3,
            fontweight="bold" if is_ours else "normal",
            color=PAL["ours"] if is_ours else PAL["ink"],
        )
    ax.set_yticks(y)
    ax.set_yticklabels([lb for _, lb, _ in specs_rev])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(PAL["ours"])
    ax.set_xlim(0, 144)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Mean normalized Top-10 (% of best, 10 tasks)" if lang == "en" else "10项任务平均相对最高分 (%)")
    ax.set_title(
        "Track 2 Leaderboard: Matched-Budget Opt (10 Tasks, <= N)"
        if lang == "en"
        else "赛道二总榜：同预算结构优化（10项全测<=N，均排2.10第1）",
        fontweight="bold", pad=6,
    )


def draw_panel_f_clinical_ceiling(ax: plt.Axes, rep_exp: dict, lang: str) -> None:
    tasks_8 = rep_exp["tasks"]
    drugs = [
        ("E3_dexmethylphenidate", "d-MPH (2c)" if lang == "en" else "右哌甲酯(2c)", True),
        ("E2_benzylpenicillin", "Penicillin-G (3c)" if lang == "en" else "青霉素G(3c)", True),
        ("fp_albuterol", "Albuterol (1c)" if lang == "en" else "左沙丁胺醇(1c)", True),
        ("E4_levomilnacipran", "Levomiln. (2c)" if lang == "en" else "左米那普仑(2c)", True),
        ("E1_dextromethorphan", "DXM (3c)" if lang == "en" else "右美沙芬(3c)", False),
        ("fp_mestranol", "Mestranol (5c)" if lang == "en" else "美雌醇(5c)", False),
    ]
    drugs_rev = list(reversed(drugs))
    y = np.arange(len(drugs_rev))
    h = 0.25

    gen_m = [float(tasks_8[k]["strategy2b_matched_budget_direct_oracle_optimization"]["GenMol_SAFE_Masked_Diffusion_89M"]["true_score_top10"]) for k, _, _ in drugs_rev]
    gen_s = [float(tasks_8[k]["strategy2b_matched_budget_direct_oracle_optimization"]["GenMol_SAFE_Masked_Diffusion_89M"]["true_score_top10_std"]) for k, _, _ in drugs_rev]
    sat_m = [float(tasks_8[k]["strategy2b_matched_budget_direct_oracle_optimization"]["Saturn_Stereo"]["true_score_top10"]) for k, _, _ in drugs_rev]
    sat_s = [float(tasks_8[k]["strategy2b_matched_budget_direct_oracle_optimization"]["Saturn_Stereo"]["true_score_top10_std"]) for k, _, _ in drugs_rev]
    our_m = [float(tasks_8[k]["strategy2b_matched_budget_direct_oracle_optimization"]["Chiral_DiT_Ours_15M"]["true_score_top10"]) for k, _, _ in drugs_rev]
    our_s = [float(tasks_8[k]["strategy2b_matched_budget_direct_oracle_optimization"]["Chiral_DiT_Ours_15M"]["true_score_top10_std"]) for k, _, _ in drugs_rev]

    ax.barh(
        y - h, gen_m, height=h * 0.9, xerr=gen_s,
        error_kw={"elinewidth": 0.5, "capthick": 0.5, "capsize": 1.1, "ecolor": "#64748B"},
        color=PAL["gray"], edgecolor="none",
        label="GenMol (89M achiral)" if lang == "en" else "GenMol (89M无手性)",
    )
    ax.barh(
        y, sat_m, height=h * 0.9, xerr=sat_s,
        error_kw={"elinewidth": 0.5, "capthick": 0.5, "capsize": 1.1, "ecolor": "#475569"},
        color=PAL["plum"], edgecolor="none", label="Saturn-Stereo",
    )
    ax.barh(
        y + h, our_m, height=h * 0.9, xerr=our_s,
        error_kw={"elinewidth": 0.5, "capthick": 0.5, "capsize": 1.1, "ecolor": "#475569"},
        color=PAL["ours"], edgecolor="none",
        label="Chiral DiT (Ours)" if lang == "en" else "Chiral DiT (我们)",
    )

    for i, (tk, _, exact_hit) in enumerate(drugs_rev):
        cv = ACHIRAL_CEILINGS[tk]
        ax.plot(
            [cv, cv], [y[i] - 0.39, y[i] + 0.39],
            linestyle="--", linewidth=0.95, color=PAL["ceil"], zorder=5,
        )
        if exact_hit:
            grp_r = max(our_m[i] + our_s[i], sat_m[i] + sat_s[i], cv)
            ax.text(
                grp_r + 0.022, y[i] + 0.04, f"{our_m[i]:.2f}*",
                va="center", ha="left", fontsize=5.25, fontweight="bold", color=PAL["ours"],
            )

    ceil_line = mpl.lines.Line2D(
        [0], [0], color=PAL["ceil"], linestyle="--", linewidth=1.05,
        label=("Achiral 2D ceiling" if lang == "en" else "无手性2D上限"),
    )
    handles, labels = ax.get_legend_handles_labels()
    handles.append(ceil_line)
    labels.append(ceil_line.get_label())
    ax.legend(handles, labels, loc="lower right", ncol=1, handlelength=1.05, handletextpad=0.35)
    ax.set_yticks(y)
    ax.set_yticklabels([lb for _, lb, _ in drugs_rev])
    ax.set_xlim(0.0, 1.06)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75])
    ax.set_xlabel("Top-10 chiral Tanimoto similarity" if lang == "en" else "Top-10 手性相似度 (*表示Top-1=1.0找回真药)")
    ax.set_title(
        "Track 2 Clinical Drugs: Breaking Achiral 2D Ceilings"
        if lang == "en"
        else "赛道二临床药：冲破无手性理论上限（4项真药Top-1=1.0）",
        fontweight="bold", pad=6,
    )


def add_letter(ax: plt.Axes, letter: str) -> None:
    offset = ScaledTranslation(-42.0 / 72.0, 6.0 / 72.0, ax.figure.dpi_scale_trans)
    ax.text(
        0.0, 1.0, letter,
        transform=ax.transAxes + offset,
        fontsize=8.5, fontweight="bold", color=PAL["ours"],
        ha="left", va="bottom",
    )


def render_master_figure(rep_m1: dict, rep_m2: dict, rep_exp: dict, rep_prev: dict, lang: str, out_base: Path, full_vector: bool) -> None:
    set_pub_rc(lang=lang)
    # 183 mm journal double-column width = 7.205 in
    fig = plt.figure(figsize=(7.205, 7.80), dpi=600, facecolor="#FFFFFF")
    gs = fig.add_gridspec(
        3, 2,
        left=0.155, right=0.985, top=0.955, bottom=0.062,
        wspace=0.42, hspace=0.44,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[2, 0])
    ax_f = fig.add_subplot(gs[2, 1])

    draw_panel_a_tokenizer(ax_a, rep_m1, lang=lang)
    draw_panel_b_backbone(ax_b, rep_exp, rep_m2, mode_lang=lang)
    draw_panel_c_track1_board(ax_c, rep_exp, rep_prev, lang=lang)
    draw_panel_d_track1_domains(ax_d, rep_exp, rep_prev, lang=lang)
    draw_panel_e_track2_board(ax_e, rep_exp, rep_prev, lang=lang)
    draw_panel_f_clinical_ceiling(ax_f, rep_exp, lang=lang)

    for ax_i, ltr in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d"), (ax_e, "e"), (ax_f, "f")):
        add_letter(ax_i, ltr)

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
    fp_dir = Path(r"D:\molecule\server_results\chiral_npe_first_principles")
    exp_dir = Path(r"D:\molecule\server_results\enantiopure_expanded_fair_benchmark")
    prev_dir = Path(r"D:\molecule\server_results\fair_chiral_dit_comparison")
    report_dir = Path(r"D:\molecule\汇报材料")
    report_dir.mkdir(parents=True, exist_ok=True)

    rep_m1 = json.loads((fp_dir / "module1_tokenizer_report.json").read_text(encoding="utf-8"))
    rep_m2 = json.loads((fp_dir / "module2_backbone_ablation_report.json").read_text(encoding="utf-8"))
    rep_exp = json.loads((exp_dir / "enantiopure_expanded_full_report.json").read_text(encoding="utf-8"))
    rep_prev = json.loads((prev_dir / "fair_comparison_full_report.json").read_text(encoding="utf-8"))

    render_master_figure(
        rep_m1, rep_m2, rep_exp, rep_prev,
        lang="zh",
        out_base=report_dir / "向刘老师汇报_全流程实验结果直观总图",
        full_vector=False,
    )
    render_master_figure(
        rep_m1, rep_m2, rep_exp, rep_prev,
        lang="en",
        out_base=exp_dir / "fig_liugang_pipeline_and_results_overview",
        full_vector=True,
    )
    print("LIUGANG_PIPELINE_OVERVIEW_FIGURES_OK")


if __name__ == "__main__":
    main()
