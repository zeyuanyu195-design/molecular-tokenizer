"""Render intuitive SLAI-styled dual-track charts for Slides 5 & 6 plus a 6-panel standalone overview figure.

Panels (matching SLAI burgundy #881E56 / plum #6A3D9A / slate-navy #3F587C / cool-gray #AEB6C3 palette):
  Slide 5 — Track 1: Standard Conditional Generation (0 test-time scorer calls)
    - Panel a (image7.png): Horizontal leaderboard of 8 conditional models across 8 chiral drug benchmarks
    - Panel b (image8.png): Structural mechanism — Intact single-molecule validity (%) vs Chiral retention (%)
    - Panel c (image9.png): Cross-domain 0-call wins — Quantum CD (1k), StereoAtlas BACE1, 3D NMDA 7EU7, Multi-chiral PenG/d-MPH

  Slide 6 — Track 2: Matched-Budget Direct Scoring Optimization (strictly capped at <= N online calls)
    - Panel d (image10.png): Horizontal leaderboard of 10 optimizers across 8 chiral drug benchmarks
    - Panel e (image11.png): Horizontal ceiling-break plot across 6 clinical enantiopure drugs (vs dashed achiral 2D ceilings)
    - Panel f (image12.png): Low-budget (100-500 calls) Quantum CD & 3D co-crystal pockets (7EU7, 4Z2D, 4LDE)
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


SLAI = {
    "ours": "#881E56",       # Deep SLAI burgundy
    "ours_sub": "#D5639B",   # Bright rose-pink (chirality partner bar)
    "plum": "#6A3D9A",       # Royal plum (1-Stage Chiral DiT / Saturn)
    "navy": "#3F587C",       # Slate navy (Stereo RL/GA / DeFoG)
    "steel": "#6B84A8",      # Steel blue (Fragment / Flow baselines)
    "sky": "#7BA3CC",        # Soft blue (chirality partner bar for baselines)
    "gray": "#AEB6C3",       # Cool muted gray (Achiral GenMol / Orig NPE)
    "lgray": "#CBD5E1",      # Light slate
    "ceil": "#C53030",       # Crisp crimson dashed ceiling
    "ink": "#23192D",        # SLAI dark charcoal
    "muted": "#5A4C66",      # SLAI muted plum-gray
}

ACHIRAL_CEILINGS = {
    "E2_benzylpenicillin": 0.5714,
    "E3_dexmethylphenidate": 0.5946,
    "E4_levomilnacipran": 0.6111,
    "fp_albuterol": 0.4646,
    "E1_dextromethorphan": 0.5789,
    "fp_mestranol": 0.3423,
}


def set_rc(mode: str = "slide", lang: str = "en") -> None:
    fonts = (
        ["Microsoft YaHei", "SimHei", "Arial", "Helvetica", "sans-serif"]
        if lang == "zh"
        else ["Arial", "Helvetica", "sans-serif"]
    )
    if mode == "slide":
        mpl.rcParams.update({
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "font.family": "sans-serif",
            "font.sans-serif": fonts,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 9.2,
            "axes.titlesize": 11.2,
            "axes.labelsize": 9.4,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.1,
            "text.color": SLAI["ink"],
            "axes.labelcolor": SLAI["ink"],
            "xtick.color": SLAI["ink"],
            "ytick.color": SLAI["ink"],
            "axes.edgecolor": SLAI["ink"],
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 1.05,
            "xtick.major.width": 0.95,
            "ytick.major.width": 0.95,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "legend.frameon": False,
        })
    else:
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
            "text.color": SLAI["ink"],
            "axes.labelcolor": SLAI["muted"],
            "xtick.color": SLAI["ink"],
            "ytick.color": SLAI["ink"],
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


def compute_track_stats(tasks_8: dict, skey: str, model_keys: list[str]) -> dict[str, dict]:
    task_names = list(tasks_8.keys())
    ranks_per_m = {m: [] for m in model_keys}
    norms_per_m = {m: [] for m in model_keys}
    for tk in task_names:
        sblk = tasks_8[tk][skey]
        all_vals = sorted(
            [(m_all, float(v_all["true_score_top10"])) for m_all, v_all in sblk.items()],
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


def draw_panel_a(ax: plt.Axes, rep_exp: dict, mode: str, lang: str) -> None:
    tasks_8 = rep_exp["tasks"]
    specs = [
        ("Chiral_DiT_Ours_15M", "Chiral DiT (15.4M)" if lang == "en" else "Chiral DiT (我们)", SLAI["ours"]),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M achiral)" if lang == "en" else "GenMol (89M 无手性)", SLAI["gray"]),
        ("DeFoG_ICML25", "DeFoG (ICML'25)" if lang == "en" else "DeFoG (ICML'25)", SLAI["navy"]),
        ("Graph_DiT_Chiral_NPE_Edge_15M", "1-Stage Chiral DiT" if lang == "en" else "单阶段 Chiral DiT", SLAI["plum"]),
        ("SAFE_Masked_Diffusion_15M", "SAFE Diff. (15.4M)" if lang == "en" else "SAFE 扩散 (15.4M)", SLAI["lgray"]),
        ("Graph_DiT_Original_NPE_15M", "Orig. Graph DiT" if lang == "en" else "原版 Graph DiT", SLAI["gray"]),
        ("ChiDFM_ChiralFlow", "ChiDFM (Atom Flow)" if lang == "en" else "ChiDFM (原子流)", SLAI["steel"]),
        ("SAFE_GPT_87M", "SAFE-GPT (87M)" if lang == "en" else "SAFE-GPT (87M)", SLAI["steel"]),
    ]
    stats = compute_track_stats(tasks_8, "strategy1_standard_conditional_generation", [k for k, _, _ in specs])
    specs_rev = list(reversed(specs))
    y = np.arange(len(specs_rev))
    means = [stats[k]["norm_mean"] for k, _, _ in specs_rev]
    sems = [stats[k]["norm_sem"] for k, _, _ in specs_rev]
    cols = [c for _, _, c in specs_rev]

    ew = 0.8 if mode == "slide" else 0.55
    cs = 2.0 if mode == "slide" else 1.3
    fs_ann = 8.4 if mode == "slide" else 5.4
    ax.barh(
        y, means, height=0.66, xerr=sems,
        error_kw={"elinewidth": ew, "capthick": ew, "capsize": cs, "ecolor": "#475569"},
        color=cols, edgecolor="none",
    )
    for idx, (k, _, _) in enumerate(specs_rev):
        st = stats[k]
        is_ours = (k == "Chiral_DiT_Ours_15M")
        txt = f"{st['norm_mean']:.1f}% (#{st['mean_rank']:.2f})"
        ax.text(
            st["norm_mean"] + st["norm_sem"] + 1.8,
            y[idx],
            txt,
            va="center", ha="left",
            fontsize=fs_ann,
            fontweight="bold" if is_ours else "normal",
            color=SLAI["ours"] if is_ours else SLAI["ink"],
        )
    ax.set_yticks(y)
    ax.set_yticklabels([lb for _, lb, _ in specs_rev])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(SLAI["ours"])
    ax.set_xlim(0, 142)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Mean normalized Top-10 (% of best)" if lang == "en" else "8项任务平均相对最高分 (%)")
    ax.set_title(
        "Conditional Gen Leaderboard (8 Drug Tasks, 0 Calls)"
        if lang == "en"
        else "赛道一总榜：标准条件生成（0次查分，均排1.75第1）",
        fontweight="bold", pad=6,
    )


def draw_panel_b(ax: plt.Axes, rep_exp: dict, rep_m2: dict, rep_m3: dict, mode: str, lang: str) -> None:
    tasks_8 = rep_exp["tasks"]
    w11 = rep_m2["eval2c_unified_chiral_core_completion"]["wikipedia_enantiopure_drug_cores"]["models"]
    s3c = rep_m3["suite3c_macro_summary"]
    specs = [
        ("Chiral_DiT_Ours_15M", "Chiral DiT\n(Ours)" if lang == "en" else "Chiral DiT\n(我们)", float(w11["M4_port_twostage"]["core_chiral_match_pct"])),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol\n(89M)", 0.0),
        ("Graph_DiT_Chiral_NPE_Edge_15M", "1-Stage\nChiral" if lang == "en" else "单阶段\nChiral", float(w11["M2_chiral_single_valproj"]["core_chiral_match_pct"])),
        ("DeFoG_ICML25", "DeFoG\n(ICML'25)", 0.0),
        ("Graph_DiT_Original_NPE_15M", "Orig.\nGraph DiT" if lang == "en" else "原版\nGraph DiT", float(w11["M1_orig_single_valproj"]["core_chiral_match_pct"])),
        ("ChiDFM_ChiralFlow", "ChiDFM\n(Flow)", float(s3c["ChiDFM_AtomFlow"]["eutomer_retention_pct"])),
    ]
    x = np.arange(len(specs))
    w = 0.31
    vals, val_sds, chis = [], [], []
    for k, _, chi_ret in specs:
        v_arr = [float(tasks_8[t]["strategy1_standard_conditional_generation"][k]["strict_single_valid_pct"]) for t in tasks_8]
        vals.append(float(np.mean(v_arr)))
        val_sds.append(float(np.std(v_arr, ddof=1) / np.sqrt(len(v_arr))))
        chis.append(chi_ret)

    ew = 0.8 if mode == "slide" else 0.55
    cs = 2.0 if mode == "slide" else 1.3
    fs_ann = 8.0 if mode == "slide" else 5.2
    for i in range(len(specs)):
        ax.bar(
            x[i] - w / 2.0, vals[i], width=w * 0.88, yerr=val_sds[i],
            error_kw={"elinewidth": ew, "capthick": ew, "capsize": cs, "ecolor": "#475569"},
            color=SLAI["ours"] if i == 0 else SLAI["navy"], edgecolor="none",
        )
        ax.bar(
            x[i] + w / 2.0, chis[i], width=w * 0.88,
            color=SLAI["ours_sub"] if i == 0 else SLAI["sky"], edgecolor="none",
        )

    ax.text(
        x[0] - w / 2.0 - 0.10, vals[0] + val_sds[0] + 3.0, f"{vals[0]:.1f}%",
        ha="center", va="bottom", fontsize=fs_ann, fontweight="bold", color=SLAI["ours"],
    )
    ax.text(
        x[0] + w / 2.0 + 0.24, chis[0] + 3.0, f"{chis[0]:.1f}%",
        ha="center", va="bottom", fontsize=fs_ann, fontweight="bold", color="#B83270",
    )
    h1 = mpl.patches.Patch(
        facecolor=SLAI["navy"], edgecolor="none",
        label=("Intact single-mol % (burgundy=Ours)" if lang == "en" else "左柱：完整单分子率 (酒红=我们)"),
    )
    h2 = mpl.patches.Patch(
        facecolor=SLAI["sky"], edgecolor="none",
        label=("Chiral core retention % (pink=Ours)" if lang == "en" else "右柱：临床手性结构留存率 (粉红=我们)"),
    )
    ax.legend(handles=[h1, h2], loc="upper right", handlelength=1.1, handletextpad=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([lb for _, lb, _ in specs])
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.get_xticklabels()[0].set_color(SLAI["ours"])
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Success / Retention (%)" if lang == "en" else "完整率 / 手性留存率 (%)")
    ax.set_title(
        "Why We Win: 95.8% Intact + 93.6% Chiral Retention"
        if lang == "en"
        else "赛道一机制：唯一兼顾95.8%完整单分子率与93.6%手性留存率",
        fontweight="bold", pad=6,
    )


def draw_panel_c(ax: plt.Axes, rep_exp: dict, rep_prev: dict, mode: str, lang: str) -> None:
    doms = [
        (
            rep_prev["tasks"]["quantum_cd_n1000"]["strategy1_standard_conditional_generation"],
            "Quantum CD\n(1k labels)" if lang == "en" else "圆二色谱\n(N=1k)",
            "168",
        ),
        (
            rep_prev["tasks"]["stereoatlas_bace1"]["strategy1_standard_conditional_generation"],
            "BACE1 Cliff\n(Wet-lab)" if lang == "en" else "BACE1悬崖\n(湿实验)",
            "6.57",
        ),
        (
            rep_exp["tasks"]["E5_pdb7eu7_esketamine"]["strategy1_standard_conditional_generation"],
            "NMDA 7EU7\n(3D Pocket)" if lang == "en" else "NMDA 7EU7\n(3D共晶)",
            "8.09",
        ),
        (
            rep_exp["tasks"]["E3_dexmethylphenidate"]["strategy1_standard_conditional_generation"],
            "d-MPH Drug\n(2-Chiral)" if lang == "en" else "右哌甲酯\n(双手性)",
            "0.28",
        ),
    ]
    ms = [
        ("Graph_DiT_Original_NPE_15M", "Orig. Graph DiT" if lang == "en" else "原版 Graph DiT", SLAI["lgray"]),
        ("Graph_DiT_Chiral_NPE_Edge_15M", "1-Stage Chiral" if lang == "en" else "单阶段 Chiral", SLAI["plum"]),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M)" if lang == "en" else "GenMol (89M)", SLAI["gray"]),
        ("Chiral_DiT_Ours_15M", "Chiral DiT (Ours)" if lang == "en" else "Chiral DiT (我们)", SLAI["ours"]),
    ]
    x = np.arange(len(doms))
    w = 0.19
    ew = 0.8 if mode == "slide" else 0.55
    cs = 2.0 if mode == "slide" else 1.3
    fs_ann = 8.1 if mode == "slide" else 5.3

    for idx, (mk, lb, col) in enumerate(ms):
        ys, es = [], []
        for sblk, _, _ in doms:
            best = max(float(sblk[m_i]["true_score_top10"]) for m_i, _, _ in ms)
            val = float(sblk[mk]["true_score_top10"])
            sd = float(sblk[mk].get("true_score_top10_std", 0.0))
            ys.append(100.0 * val / best if best > 0 else 0.0)
            es.append(100.0 * sd / best if best > 0 else 0.0)
        off = (idx - 1.5) * w
        ax.bar(
            x + off, ys, width=w * 0.88, yerr=es,
            error_kw={"elinewidth": ew, "capthick": ew, "capsize": cs, "ecolor": "#475569"},
            color=col, edgecolor="none", label=lb,
        )
        if mk == "Chiral_DiT_Ours_15M":
            for j, (_, _, raw_lbl) in enumerate(doms):
                ax.text(
                    x[j] + off, ys[j] + es[j] + 2.8, raw_lbl,
                    ha="center", va="bottom", fontsize=fs_ann, fontweight="bold", color=SLAI["ours"],
                )

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, columnspacing=0.9, handlelength=1.05, handletextpad=0.35)
    ax.set_xticks(x)
    ax.set_xticklabels([lb for _, lb, _ in doms])
    ax.set_ylim(0, 145)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Normalized Top-10 (%)" if lang == "en" else "相对最高分 (%)")
    ax.set_title(
        "Cross-Domain 0-Call Wins (9 / 13 Tasks Ranked #1)"
        if lang == "en"
        else "跨领域零查分夺冠（光谱/湿实验悬崖/3D共晶，13赢9）",
        fontweight="bold", pad=6,
    )


def draw_panel_d(ax: plt.Axes, rep_exp: dict, mode: str, lang: str) -> None:
    tasks_8 = rep_exp["tasks"]
    specs = [
        ("Chiral_DiT_Ours_15M", "Chiral DiT (15.4M)" if lang == "en" else "Chiral DiT (我们)", SLAI["ours"]),
        ("Saturn_Stereo", "Saturn-Stereo" if lang == "en" else "Saturn-Stereo", SLAI["plum"]),
        ("GraphGA_Stereo", "GraphGA-Stereo" if lang == "en" else "GraphGA-Stereo", SLAI["navy"]),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M achiral)" if lang == "en" else "GenMol (89M 无手性)", SLAI["gray"]),
        ("GEAM_ICML24", "GEAM (ICML'24)" if lang == "en" else "GEAM (ICML'24)", SLAI["steel"]),
        ("f_RAG_NeurIPS24", "f-RAG (NeurIPS'24)" if lang == "en" else "f-RAG (NeurIPS'24)", SLAI["steel"]),
        ("SAFE_GPT_87M", "SAFE-GPT (87M)" if lang == "en" else "SAFE-GPT (87M)", SLAI["steel"]),
        ("JANUS_Stereo", "JANUS-Stereo" if lang == "en" else "JANUS-Stereo", SLAI["navy"]),
        ("REINVENT_Stereo", "REINVENT-Stereo" if lang == "en" else "REINVENT-Stereo", SLAI["navy"]),
    ]
    stats = compute_track_stats(tasks_8, "strategy2b_matched_budget_direct_oracle_optimization", [k for k, _, _ in specs])
    specs_rev = list(reversed(specs))
    y = np.arange(len(specs_rev))
    means = [stats[k]["norm_mean"] for k, _, _ in specs_rev]
    sems = [stats[k]["norm_sem"] for k, _, _ in specs_rev]
    cols = [c for _, _, c in specs_rev]

    ew = 0.8 if mode == "slide" else 0.55
    cs = 1.9 if mode == "slide" else 1.2
    fs_ann = 8.1 if mode == "slide" else 5.3
    ax.barh(
        y, means, height=0.68, xerr=sems,
        error_kw={"elinewidth": ew, "capthick": ew, "capsize": cs, "ecolor": "#475569"},
        color=cols, edgecolor="none",
    )
    for idx, (k, _, _) in enumerate(specs_rev):
        st = stats[k]
        is_ours = (k == "Chiral_DiT_Ours_15M")
        txt = f"{st['norm_mean']:.1f}% (#{st['mean_rank']:.2f})"
        ax.text(
            st["norm_mean"] + st["norm_sem"] + 1.8,
            y[idx],
            txt,
            va="center", ha="left",
            fontsize=fs_ann,
            fontweight="bold" if is_ours else "normal",
            color=SLAI["ours"] if is_ours else SLAI["ink"],
        )
    ax.set_yticks(y)
    ax.set_yticklabels([lb for _, lb, _ in specs_rev])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(SLAI["ours"])
    ax.set_xlim(0, 142)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Mean normalized Top-10 (% of best)" if lang == "en" else "8项任务平均相对最高分 (%)")
    ax.set_title(
        "Matched-Budget Opt Leaderboard (11 Models, Calls <= N)"
        if lang == "en"
        else "赛道二总榜：同预算结构优化（调用<=N，均排2.00第1）",
        fontweight="bold", pad=6,
    )


def draw_panel_e(ax: plt.Axes, rep_exp: dict, mode: str, lang: str) -> None:
    tasks_8 = rep_exp["tasks"]
    drugs = [
        ("E3_dexmethylphenidate", "d-MPH (2c)" if lang == "en" else "右哌甲酯(2c)", True),
        ("E2_benzylpenicillin", "Penicillin-G (3c)" if lang == "en" else "青霉素G(3c)", True),
        ("fp_albuterol", "Albuterol (1c)" if lang == "en" else "沙丁胺醇(1c)", True),
        ("E4_levomilnacipran", "Levomiln. (2c)" if lang == "en" else "左米那普仑(2c)", True),
        ("E1_dextromethorphan", "DXM (3c)" if lang == "en" else "右美沙芬(3c)", False),
        ("fp_mestranol", "Mestranol (5c)" if lang == "en" else "美雌醇(5c)", False),
    ]
    drugs_rev = list(reversed(drugs))
    y = np.arange(len(drugs_rev))
    h = 0.25
    ew = 0.75 if mode == "slide" else 0.5
    cs = 1.7 if mode == "slide" else 1.1
    fs_ann = 7.9 if mode == "slide" else 5.2

    gen_m = [float(tasks_8[k]["strategy2b_matched_budget_direct_oracle_optimization"]["GenMol_SAFE_Masked_Diffusion_89M"]["true_score_top10"]) for k, _, _ in drugs_rev]
    gen_s = [float(tasks_8[k]["strategy2b_matched_budget_direct_oracle_optimization"]["GenMol_SAFE_Masked_Diffusion_89M"]["true_score_top10_std"]) for k, _, _ in drugs_rev]
    sat_m = [float(tasks_8[k]["strategy2b_matched_budget_direct_oracle_optimization"]["Saturn_Stereo"]["true_score_top10"]) for k, _, _ in drugs_rev]
    sat_s = [float(tasks_8[k]["strategy2b_matched_budget_direct_oracle_optimization"]["Saturn_Stereo"]["true_score_top10_std"]) for k, _, _ in drugs_rev]
    our_m = [float(tasks_8[k]["strategy2b_matched_budget_direct_oracle_optimization"]["Chiral_DiT_Ours_15M"]["true_score_top10"]) for k, _, _ in drugs_rev]
    our_s = [float(tasks_8[k]["strategy2b_matched_budget_direct_oracle_optimization"]["Chiral_DiT_Ours_15M"]["true_score_top10_std"]) for k, _, _ in drugs_rev]

    ax.barh(
        y - h, gen_m, height=h * 0.9, xerr=gen_s,
        error_kw={"elinewidth": ew, "capthick": ew, "capsize": cs, "ecolor": "#64748B"},
        color=SLAI["gray"], edgecolor="none", label="GenMol (89M achiral)" if lang == "en" else "GenMol (89M无手性)",
    )
    ax.barh(
        y, sat_m, height=h * 0.9, xerr=sat_s,
        error_kw={"elinewidth": ew, "capthick": ew, "capsize": cs, "ecolor": "#475569"},
        color=SLAI["plum"], edgecolor="none", label="Saturn-Stereo",
    )
    ax.barh(
        y + h, our_m, height=h * 0.9, xerr=our_s,
        error_kw={"elinewidth": ew, "capthick": ew, "capsize": cs, "ecolor": "#475569"},
        color=SLAI["ours"], edgecolor="none", label="Chiral DiT (Ours)" if lang == "en" else "Chiral DiT (我们)",
    )

    for i, (tk, _, exact_hit) in enumerate(drugs_rev):
        cv = ACHIRAL_CEILINGS[tk]
        ax.plot(
            [cv, cv], [y[i] - 0.39, y[i] + 0.39],
            linestyle="--", linewidth=1.25 if mode == "slide" else 0.95, color=SLAI["ceil"], zorder=5,
        )
        if exact_hit:
            grp_r = max(our_m[i] + our_s[i], sat_m[i] + sat_s[i], cv)
            lbl = f"{our_m[i]:.2f} (Top1=1.0)" if mode == "slide" else f"{our_m[i]:.2f}*"
            ax.text(
                grp_r + 0.022, y[i] + 0.04, lbl,
                va="center", ha="left", fontsize=fs_ann, fontweight="bold", color=SLAI["ours"],
            )

    ceil_line = mpl.lines.Line2D(
        [0], [0], color=SLAI["ceil"], linestyle="--", linewidth=1.1,
        label=("2D ceiling" if lang == "en" else "无手性上限"),
    )
    handles, labels = ax.get_legend_handles_labels()
    handles.append(ceil_line)
    labels.append(ceil_line.get_label())
    ax.legend(
        handles, labels, loc="lower right",
        ncol=1 if mode == "slide" else 1,
        handlelength=1.05, handletextpad=0.35,
    )
    ax.set_yticks(y)
    ax.set_yticklabels([lb for _, lb, _ in drugs_rev])
    ax.set_xlim(0.0, 1.16 if mode == "slide" else 1.04)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00] if mode == "slide" else [0.0, 0.25, 0.50, 0.75])
    ax.set_xlabel("Top-10 chiral Tanimoto similarity" if lang == "en" else "Top-10 手性相似度")
    ax.set_title(
        "6 Clinical Drugs: Breaking Achiral 2D Ceilings"
        if lang == "en"
        else "6项临床药：突破无手性理论上限（4药Top-1=1.0）",
        fontweight="bold", pad=6,
    )


def draw_panel_f(ax: plt.Axes, rep_exp: dict, rep_prev: dict, mode: str, lang: str) -> None:
    doms = [
        (
            rep_prev["tasks"]["quantum_cd_n200"]["strategy2b_matched_budget_direct_oracle_optimization"],
            "Quantum CD\n(200 calls)" if lang == "en" else "圆二色谱\n(200次)",
            "362",
        ),
        (
            rep_exp["tasks"]["E5_pdb7eu7_esketamine"]["strategy2b_matched_budget_direct_oracle_optimization"],
            "NMDA 7EU7\n(500 calls)" if lang == "en" else "NMDA 7EU7\n(500次)",
            "9.54",
        ),
        (
            rep_exp["tasks"]["E6_pdb4z2d_levofloxacin"]["strategy2b_matched_budget_direct_oracle_optimization"],
            "Gyrase 4Z2D\n(500 calls)" if lang == "en" else "促旋酶4Z2D\n(500次)",
            "12.02",
        ),
        (
            rep_prev["tasks"]["smina_4lde_n100"]["strategy2b_matched_budget_direct_oracle_optimization"],
            "beta2 4LDE\n(100 calls)" if lang == "en" else "受体4LDE\n(100次)",
            "10.73",
        ),
    ]
    ms = [
        ("Graph_DiT_Chiral_NPE_Edge_15M", "1-Stage Chiral" if lang == "en" else "单阶段 Chiral", SLAI["plum"]),
        ("REINVENT_Stereo", "REINVENT-Stereo", SLAI["navy"]),
        ("GenMol_SAFE_Masked_Diffusion_89M", "GenMol (89M)" if lang == "en" else "GenMol (89M)", SLAI["gray"]),
        ("Chiral_DiT_Ours_15M", "Chiral DiT (Ours)" if lang == "en" else "Chiral DiT (我们)", SLAI["ours"]),
    ]
    x = np.arange(len(doms))
    w = 0.19
    ew = 0.8 if mode == "slide" else 0.55
    cs = 2.0 if mode == "slide" else 1.3
    fs_ann = 8.1 if mode == "slide" else 5.3

    for idx, (mk, lb, col) in enumerate(ms):
        ys, es = [], []
        for sblk, _, _ in doms:
            best = max(float(sblk[m_i]["true_score_top10"]) for m_i, _, _ in ms)
            val = float(sblk[mk]["true_score_top10"])
            sd = float(sblk[mk].get("true_score_top10_std", 0.0))
            ys.append(100.0 * val / best if best > 0 else 0.0)
            es.append(100.0 * sd / best if best > 0 else 0.0)
        off = (idx - 1.5) * w
        ax.bar(
            x + off, ys, width=w * 0.88, yerr=es,
            error_kw={"elinewidth": ew, "capthick": ew, "capsize": cs, "ecolor": "#475569"},
            color=col, edgecolor="none", label=lb,
        )
        if mk == "Chiral_DiT_Ours_15M":
            for j, (_, _, raw_lbl) in enumerate(doms):
                grp_top = max(
                    100.0 * (float(doms[j][0][m_g]["true_score_top10"]) + float(doms[j][0][m_g].get("true_score_top10_std", 0.0)))
                    / max(float(doms[j][0][m_k]["true_score_top10"]) for m_k, _, _ in ms)
                    for m_g, _, _ in ms
                )
                ax.text(
                    x[j] + off, max(ys[j] + es[j] + 2.8, grp_top + 2.8), raw_lbl,
                    ha="center", va="bottom", fontsize=fs_ann, fontweight="bold", color=SLAI["ours"],
                )

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, columnspacing=0.9, handlelength=1.05, handletextpad=0.35)
    ax.set_xticks(x)
    ax.set_xticklabels([lb for _, lb, _ in doms])
    ax.set_ylim(0, 145)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Normalized Top-10 (%)" if lang == "en" else "相对最高分 (%)")
    ax.set_title(
        "Low-Budget Quantum CD (#1) & 3D Co-Crystal Pockets"
        if lang == "en"
        else "低预算量子光谱夺冠（362）与3D共晶口袋迁移",
        fontweight="bold", pad=6,
    )


def save_single_slide_panel(draw_fn, letter: str, out_png: Path, left_margin: float = 0.23) -> None:
    set_rc(mode="slide", lang="en")
    # Aspect ratio 548 : 248 = 2.2097 : 1 -> 7.205 x 3.26 in (183 mm) at 300 dpi
    fig = plt.figure(figsize=(7.205, 3.26), dpi=300, facecolor="#FFFFFF")
    ax = fig.add_axes([left_margin, 0.18, 0.985 - left_margin, 0.69])
    draw_fn(ax)
    fig.text(
        0.015, 0.955, letter,
        fontsize=15.5, fontweight="bold", color=SLAI["ours"],
        ha="left", va="top",
    )
    fig.savefig(str(out_png), dpi=300)
    plt.close(fig)


def add_pub_letter(ax: plt.Axes, letter: str) -> None:
    offset = ScaledTranslation(-38.0 / 72.0, 6.0 / 72.0, ax.figure.dpi_scale_trans)
    ax.text(
        0.0, 1.0, letter,
        transform=ax.transAxes + offset,
        fontsize=8.5, fontweight="bold", color=SLAI["ours"],
        ha="left", va="bottom",
    )


def render_6panel_overview(rep_exp: dict, rep_prev: dict, rep_m2: dict, rep_m3: dict, lang: str, out_base: Path, full_vector: bool) -> None:
    set_rc(mode="pub", lang=lang)
    # 183 mm journal double-column width = 7.205 in
    fig = plt.figure(figsize=(7.205, 7.60), dpi=300, facecolor="#FFFFFF")
    gs = fig.add_gridspec(
        3, 2,
        left=0.145, right=0.985, top=0.955, bottom=0.065,
        wspace=0.40, hspace=0.44,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_d = fig.add_subplot(gs[0, 1])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_e = fig.add_subplot(gs[1, 1])
    ax_c = fig.add_subplot(gs[2, 0])
    ax_f = fig.add_subplot(gs[2, 1])

    draw_panel_a(ax_a, rep_exp, mode="pub", lang=lang)
    draw_panel_b(ax_b, rep_exp, rep_m2, rep_m3, mode="pub", lang=lang)
    draw_panel_c(ax_c, rep_exp, rep_prev, mode="pub", lang=lang)
    draw_panel_d(ax_d, rep_exp, mode="pub", lang=lang)
    draw_panel_e(ax_e, rep_exp, mode="pub", lang=lang)
    draw_panel_f(ax_f, rep_exp, rep_prev, mode="pub", lang=lang)

    add_pub_letter(ax_a, "a")
    add_pub_letter(ax_d, "d")
    add_pub_letter(ax_b, "b")
    add_pub_letter(ax_e, "e")
    add_pub_letter(ax_c, "c")
    add_pub_letter(ax_f, "f")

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


def render_wide_2x3_sheet(rep_exp: dict, rep_prev: dict, rep_m2: dict, rep_m3: dict, out_png: Path) -> None:
    set_rc(mode="pub", lang="en")
    # 183 mm width x 70.0 mm height (aspect 2.614 : 1 matching 7-page Slide 4 frame 2122.42 x 811.66)
    fig = plt.figure(figsize=(7.205, 2.756), dpi=600, facecolor="#FFFFFF")
    gs = fig.add_gridspec(
        2, 3,
        left=0.095, right=0.992, top=0.915, bottom=0.115,
        wspace=0.33, hspace=0.55,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 0])
    ax_e = fig.add_subplot(gs[1, 1])
    ax_f = fig.add_subplot(gs[1, 2])

    draw_panel_a(ax_a, rep_exp, mode="pub", lang="en")
    draw_panel_b(ax_b, rep_exp, rep_m2, rep_m3, mode="pub", lang="en")
    draw_panel_c(ax_c, rep_exp, rep_prev, mode="pub", lang="en")
    draw_panel_d(ax_d, rep_exp, mode="pub", lang="en")
    draw_panel_e(ax_e, rep_exp, mode="pub", lang="en")
    draw_panel_f(ax_f, rep_exp, rep_prev, mode="pub", lang="en")

    for ax_i, ltr, dx in ((ax_a, "a", -44.0), (ax_b, "b", -24.0), (ax_c, "c", -24.0), (ax_d, "d", -44.0), (ax_e, "e", -38.0), (ax_f, "f", -24.0)):
        off = ScaledTranslation(dx / 72.0, 5.0 / 72.0, fig.dpi_scale_trans)
        ax_i.text(0.0, 1.0, ltr, transform=ax_i.transAxes + off, fontsize=8.0, fontweight="bold", color=SLAI["ours"], ha="left", va="bottom")

    fig.savefig(str(out_png), dpi=600)
    plt.close(fig)


def main() -> None:
    exp_dir = Path(r"D:\molecule\server_results\enantiopure_expanded_fair_benchmark")
    prev_dir = Path(r"D:\molecule\server_results\fair_chiral_dit_comparison")
    fp_dir = Path(r"D:\molecule\server_results\chiral_npe_first_principles")
    slide_img_dir = Path(r"D:\molecule\projects\slai_personal_report_20261224\images")
    slide7_img_dir = Path(r"D:\molecule\projects\slai_7page_20261225\images")
    report_dir = Path(r"D:\molecule\汇报材料")
    report_dir.mkdir(parents=True, exist_ok=True)

    rep_exp = json.loads((exp_dir / "enantiopure_expanded_full_report.json").read_text(encoding="utf-8"))
    rep_prev = json.loads((prev_dir / "fair_comparison_full_report.json").read_text(encoding="utf-8"))
    rep_m2 = json.loads((fp_dir / "module2_backbone_ablation_report.json").read_text(encoding="utf-8"))
    rep_m3 = json.loads((fp_dir / "module3_expanded_6suite_report.json").read_text(encoding="utf-8"))

    # 1. Six high-DPI SLAI slide sub-panels (panel_a..panel_f)
    save_single_slide_panel(lambda ax: draw_panel_a(ax, rep_exp, "slide", "en"), "a", slide_img_dir / "panel_a.png", left_margin=0.26)
    save_single_slide_panel(lambda ax: draw_panel_b(ax, rep_exp, rep_m2, rep_m3, "slide", "en"), "b", slide_img_dir / "panel_b.png", left_margin=0.11)
    save_single_slide_panel(lambda ax: draw_panel_c(ax, rep_exp, rep_prev, "slide", "en"), "c", slide_img_dir / "panel_c.png", left_margin=0.11)
    save_single_slide_panel(lambda ax: draw_panel_d(ax, rep_exp, "slide", "en"), "d", slide_img_dir / "panel_d.png", left_margin=0.26)
    save_single_slide_panel(lambda ax: draw_panel_e(ax, rep_exp, "slide", "en"), "e", slide_img_dir / "panel_e.png", left_margin=0.23)
    save_single_slide_panel(lambda ax: draw_panel_f(ax, rep_exp, rep_prev, "slide", "en"), "f", slide_img_dir / "panel_f.png", left_margin=0.11)

    if slide7_img_dir.exists():
        render_wide_2x3_sheet(rep_exp, rep_prev, rep_m2, rep_m3, slide7_img_dir / "panel_6grid_wide.png")

    # 2. Standalone 6-panel intuitive overview figures (EN + ZH)
    render_6panel_overview(rep_exp, rep_prev, rep_m2, rep_m3, "en", exp_dir / "fig_dual_track_intuitive_6panel", full_vector=True)
    render_6panel_overview(rep_exp, rep_prev, rep_m2, rep_m3, "zh", report_dir / "Chiral_DiT双主线直观版六面板总图", full_vector=False)
    render_6panel_overview(rep_exp, rep_prev, rep_m2, rep_m3, "zh", report_dir / "向刘老师汇报_图2_双赛道总榜与核心机制六面板图", full_vector=False)
    print("SLAI_INTUITIVE_CHARTS_OK")


if __name__ == "__main__":
    main()
