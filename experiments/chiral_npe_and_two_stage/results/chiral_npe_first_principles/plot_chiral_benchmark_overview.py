import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 6.8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "legend.frameon": False,
})

SKILL_SCRIPTS = Path(r"C:\Users\zeyua.ELAINA\.gemini\config\skills\nature-figure\scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment

RES_DIR = Path(r"D:\molecule\server_results\chiral_npe_first_principles")


def add_panel_label(ax, label: str) -> None:
    ax.text(
        -0.23,
        1.10,
        label,
        transform=ax.transAxes,
        fontsize=8.8,
        fontweight="bold",
        va="top",
        ha="left",
        color="#1F1F1F",
    )


def _sem(vals: list[float]) -> float:
    if len(vals) <= 1:
        return 0.0
    return float(np.std(vals, ddof=1) / np.sqrt(len(vals)))


def main() -> None:
    m1 = json.loads((RES_DIR / "module1_tokenizer_report.json").read_text(encoding="utf-8"))
    m2 = json.loads((RES_DIR / "module2_backbone_ablation_report.json").read_text(encoding="utf-8"))
    m3 = json.loads((RES_DIR / "module3_expanded_6suite_report.json").read_text(encoding="utf-8"))

    # Nature restrained muted palette (1 primary accent family + neutral baselines)
    C_ACHIRAL = "#B8BCC2"
    C_BASE_SOFT = "#8FA3C8"
    C_BASE_DARK = "#4A608A"
    C_OURS_M2 = "#E09A7A"
    C_OURS_M2_HSF = "#C96A44"
    C_OURS_M4 = "#CE6868"
    C_OURS_M4_FULL = "#A62828"

    # 183 mm Nature double-column width = 7.20 in; 3x2 grid (3 rows x 2 cols) gives generous horizontal label space!
    fig, axes = plt.subplots(3, 2, figsize=(7.20, 8.60))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.94, bottom=0.06, wspace=0.50, hspace=0.44)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]
    ax_e, ax_f = axes[2, 0], axes[2, 1]

    err_kw = {"elinewidth": 0.60, "capsize": 1.5, "ecolor": "#272727"}

    # ==========================================================================
    # Panel a: Zero-Oracle First-Principles Ablation (Module 1 Stereo + Module 2 M1-M4)
    # ==========================================================================
    e2a = m2["eval2a_unconditional_denovo"]
    e2b = m2["eval2b_shuffled_set_edge_assembly"]["chiral_unseen"]
    e2c = m2["eval2c_unified_chiral_core_completion"]["wikipedia_enantiopure_drug_cores"]["models"]
    e2d = m2["eval2d_multi_pharmacophore_k123"]["k=3"]["models"]

    tasks_a = ["De Novo\nValid", "Shuffled\nAssembly", "Wiki-11\nCore", "Multi-Frag\nk=3 Chiral"]
    m1_v = [
        e2a["M1_orig_single_valproj"]["strict_single_pct"],
        e2b["M1_orig_single_valproj"]["exact_isomeric_chiral_pct"],
        e2c["M1_orig_single_valproj"]["core_chiral_match_pct"],
        e2d["M1_orig_single_valproj"]["co_retention_chiral_pct"],
    ]
    m2_v = [
        e2a["M2_chiral_single_valproj"]["strict_single_pct"],
        e2b["M2_chiral_single_valproj"]["exact_isomeric_chiral_pct"],
        e2c["M2_chiral_single_valproj"]["core_chiral_match_pct"],
        e2d["M2_chiral_single_valproj"]["co_retention_chiral_pct"],
    ]
    m3_v = [
        e2a["M3_chiral_twostage_valproj"]["strict_single_pct"],
        e2b["M3_chiral_stage2_valproj"]["exact_isomeric_chiral_pct"],
        e2c["M3_chiral_twostage_valproj"]["core_chiral_match_pct"],
        e2d["M3_chiral_twostage_valproj"]["co_retention_chiral_pct"],
    ]
    m4_v = [
        e2a["M4_port_twostage"]["strict_single_pct"],
        e2b["M4_port_stage2"]["exact_isomeric_chiral_pct"],
        e2c["M4_port_twostage"]["core_chiral_match_pct"],
        e2d["M4_port_twostage"]["co_retention_chiral_pct"],
    ]
    m1_err = [e2a["M1_orig_single_valproj"]["strict_single_std"], 0.0, 0.0, 0.0]
    m2_err = [e2a["M2_chiral_single_valproj"]["strict_single_std"], 0.0, 0.0, 0.0]
    m3_err = [e2a["M3_chiral_twostage_valproj"]["strict_single_std"], 0.0, 0.0, 0.0]
    m4_err = [e2a["M4_port_twostage"]["strict_single_std"], 0.0, 0.0, 0.0]

    xa = np.arange(len(tasks_a))
    wa = 0.19
    ax_a.bar(xa - 1.5 * wa, m1_v, yerr=m1_err, error_kw=err_kw, width=wa, color=C_ACHIRAL, label="M1 Orig-NPE (4.2% stereo)")
    ax_a.bar(xa - 0.5 * wa, m2_v, yerr=m2_err, error_kw=err_kw, width=wa, color=C_OURS_M2_HSF, label="M2 Chiral-NPE (95.2%)")
    ax_a.bar(xa + 0.5 * wa, m3_v, yerr=m3_err, error_kw=err_kw, width=wa, color=C_BASE_SOFT, label="M3 2-Stage EdgeDiT")
    bars_m4 = ax_a.bar(xa + 1.5 * wa, m4_v, yerr=m4_err, error_kw=err_kw, width=wa, color=C_OURS_M4_FULL, label="M4 Port 2-Stage (95.4%)")

    for idx_a, b_rect in enumerate(bars_m4):
        hv = b_rect.get_height()
        ax_a.text(
            b_rect.get_x() + b_rect.get_width() / 2.0,
            hv + m4_err[idx_a] + 3.0,
            f"{hv:.0f}",
            ha="center",
            va="bottom",
            fontsize=5.6,
            fontweight="bold",
            color=C_OURS_M4_FULL,
        )

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(tasks_a, fontsize=5.9)
    ax_a.set_ylim(0, 152)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_ylabel("Zero-Oracle Success (%)", fontsize=6.6)
    ax_a.set_title("Zero-Oracle Backbone Ablation (~15.4M)", fontsize=7.0, pad=5)
    ax_a.legend(loc="upper left", ncol=2, fontsize=5.1, handlelength=0.9, columnspacing=0.6, labelspacing=0.20)
    add_panel_label(ax_a, "a")

    # ==========================================================================
    # Panel b: Suite 3B — PNAS Nexus (2025) Quantum sTDA-xTB CD & Symmetric +HSF
    # ==========================================================================
    s3b = m3["suite3b_pnas_nexus_2025_stereogeneration"]
    order_b = [
        ("NV_GenMol_v2_89M", "NV-GenMol-v2*", C_ACHIRAL),
        ("Orig_NPE_GraphDiT_M1_15M", "Orig-NPE M1", C_ACHIRAL),
        ("Orig_NPE_GraphDiT_M1_HSF_15M", "Orig-NPE M1+HSF", C_ACHIRAL),
        ("Ours_M2_ChiralNPE_GraphDiT_15M", "Ours M2", C_OURS_M2),
        ("SE3_Chiral_MiDi_3D", "SE(3)-MiDi (3D)", C_BASE_SOFT),
        ("ChiDFM_AtomFlow", "ChiDFM (Flow)", C_BASE_SOFT),
        ("JANUS_Stereo", "JANUS-Stereo", C_BASE_DARK),
        ("REINVENT_Stereo", "REINVENT-Stereo", C_BASE_DARK),
        ("Ours_M2_ChiralNPE_GraphDiT_HSF_15M", "Ours M2+HSF", C_OURS_M2_HSF),
        ("Ours_M4_PortNPE_TwoStage_15M", "Ours M4", C_OURS_M4),
        ("SAFE_GPT_87M", "SAFE-GPT (87M)", C_BASE_DARK),
        ("Ours_M4_Full_PortNPE_TwoStage_HSF_15M", "Ours M4 Full (+HSF)", C_OURS_M4_FULL),
    ]
    yb = np.arange(len(order_b))
    cd_vals = [s3b[k]["cd_quantum_stda"]["rotatory_strength_top10"] for k, _, _ in order_b]
    ax_b.barh(yb, cd_vals, height=0.66, color=[c for _, _, c in order_b])
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([lb for _, lb, _ in order_b], fontsize=5.6)
    ax_b.set_xlim(0, 560)
    ax_b.set_xlabel("Quantum sTDA-xTB CD Top-10 (R_vel)", fontsize=6.5)
    ax_b.set_title("Suite 3B: PNAS Nexus Quantum CD & Mestranol", fontsize=7.0, pad=5)

    highlight_b = {
        "NV_GenMol_v2_89M", "Orig_NPE_GraphDiT_M1_HSF_15M", "REINVENT_Stereo",
        "Ours_M2_ChiralNPE_GraphDiT_HSF_15M", "Ours_M4_PortNPE_TwoStage_15M",
        "SAFE_GPT_87M", "Ours_M4_Full_PortNPE_TwoStage_HSF_15M",
    }
    for idx, (k, _, col) in enumerate(order_b):
        if k in highlight_b:
            v_cd = cd_vals[idx]
            v_mes = s3b[k]["fp-mestranol"]["direct_chiral_top1"]
            is_ours = k.startswith("Ours_")
            ax_b.text(
                v_cd + 8.0,
                idx,
                f"{v_cd:.0f} (Mes:{v_mes:.2f})",
                va="center",
                ha="left",
                fontsize=5.3,
                fontweight="bold" if k == "Ours_M4_Full_PortNPE_TwoStage_HSF_15M" else "normal",
                color=col if is_ours else "#3A3A3A",
            )
    add_panel_label(ax_b, "b")

    # ==========================================================================
    # Panel c: Suite 3C — Wikipedia Clinical Eutomer Unique Yield (5 Carbon-Chiral Drugs + +HSF)
    # ==========================================================================
    p3c = m3["suite3c_wikipedia_enantiopure_clinical_panel"]
    c5 = ["levalbuterol_beta2", "arformoterol_beta2", "s_carvedilol_beta2", "escitalopram_sert", "ethambutol_antitb"]
    order_c = [
        ("Orig_NPE_GraphDiT_M1_HSF_15M", "Orig-NPE M1+HSF", C_ACHIRAL),
        ("NV_GenMol_v2_89M", "NV-GenMol-v2*", C_ACHIRAL),
        ("ChiDFM_AtomFlow", "ChiDFM (Flow)", C_BASE_SOFT),
        ("SE3_Chiral_MiDi_2D3D", "SE(3)-MiDi (3D)", C_BASE_SOFT),
        ("REINVENT_Stereo", "REINVENT-Stereo", C_BASE_DARK),
        ("Ours_M2_ChiralNPE_GraphDiT_15M", "Ours M2", C_OURS_M2),
        ("Ours_M2_ChiralNPE_GraphDiT_HSF_15M", "Ours M2+HSF", C_OURS_M2_HSF),
        ("SAFE_GPT_87M", "SAFE-GPT (87M)", C_BASE_DARK),
        ("Ours_M4_PortNPE_TwoStage_15M", "Ours M4", C_OURS_M4),
        ("JANUS_Stereo", "JANUS-Stereo", C_BASE_DARK),
        ("Ours_M4_Full_PortNPE_TwoStage_HSF_15M", "Ours M4 Full (+HSF)", C_OURS_M4_FULL),
    ]
    yc = np.arange(len(order_c))
    tot_c = [float(np.mean([p3c[k][c]["eutomer_retention_pct"] for c in c5])) for k, _, _ in order_c]
    uniq_arrs_c = [[p3c[k][c]["unique_novel_eutomer_yield_pct"] for c in c5] for k, _, _ in order_c]
    uniq_c = [float(np.mean(a)) for a in uniq_arrs_c]
    sem_c = [_sem(a) for a in uniq_arrs_c]

    ax_c.barh(yc, tot_c, height=0.66, color="#E6E8EE", edgecolor="#B5BCC9", linewidth=0.45, label="Total Eutomer (%)")
    ax_c.barh(yc, uniq_c, xerr=sem_c, error_kw=err_kw, height=0.66, color=[c for _, _, c in order_c], label="Unique Eutomer (%)")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([lb for _, lb, _ in order_c], fontsize=5.6)
    ax_c.set_xlim(0, 168)
    ax_c.set_xticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("5 Carbon-Chiral Clinical Drugs Yield (%)", fontsize=6.5)
    ax_c.set_title("Suite 3C: Clinical Eutomer Yield (Wiki Drugs)", fontsize=7.0, pad=5)
    ax_c.legend(loc="lower right", bbox_to_anchor=(0.98, 0.02), fontsize=5.0, handlelength=0.9, labelspacing=0.18)

    for idx, (k, _, col) in enumerate(order_c):
        if k in ("REINVENT_Stereo", "Ours_M2_ChiralNPE_GraphDiT_HSF_15M", "SAFE_GPT_87M", "Ours_M4_PortNPE_TwoStage_15M", "JANUS_Stereo", "Ours_M4_Full_PortNPE_TwoStage_HSF_15M"):
            edge_r = max(tot_c[idx], uniq_c[idx] + sem_c[idx])
            eso_v = p3c[k]["esomeprazole_sulfoxide"]["unique_novel_eutomer_yield_pct"]
            lbl = f"{uniq_c[idx]:.1f}% (Eso:{eso_v:.0f}%)" if k == "Ours_M2_ChiralNPE_GraphDiT_HSF_15M" else f"{uniq_c[idx]:.1f}%"
            ax_c.text(
                edge_r + 2.8,
                idx,
                lbl,
                va="center",
                ha="left",
                fontsize=5.3,
                fontweight="bold" if k == "Ours_M4_Full_PortNPE_TwoStage_HSF_15M" else "normal",
                color=col if k.startswith("Ours_") else "#3A3A3A",
            )
    add_panel_label(ax_c, "c")

    # ==========================================================================
    # Panel d: Suite 3D — StereoAtlas (2026) 4-Target Wet-Lab Chiral Cliff Optimization
    # ==========================================================================
    s3d = m3["suite3d_stereoatlas_2026_chiral_cliff"]
    t_3d = ["FXIa", "BACE1", "P2X7R", "MDM2"]
    order_d = [
        ("DemoDiff_07B_740M", "DemoDiff-0.7B", C_ACHIRAL),
        ("Orig_NPE_GraphDiT_M1_15M", "Orig-NPE M1", C_ACHIRAL),
        ("ChiDFM_AtomFlow", "ChiDFM (Flow)", C_BASE_SOFT),
        ("Ours_M2_ChiralNPE_GraphDiT_15M", "Ours M2", C_OURS_M2),
        ("JANUS_Stereo", "JANUS-Stereo", C_BASE_DARK),
        ("Orig_NPE_GraphDiT_M1_HSF_15M", "Orig-NPE M1+HSF", C_ACHIRAL),
        ("Ours_M2_ChiralNPE_GraphDiT_HSF_15M", "Ours M2+HSF", C_OURS_M2_HSF),
        ("REINVENT_Stereo", "REINVENT-Stereo", C_BASE_DARK),
        ("SE3_Chiral_MiDi_3D", "SE(3)-MiDi (3D)", C_BASE_SOFT),
        ("SAFE_GPT_87M", "SAFE-GPT (87M)", C_BASE_DARK),
        ("Ours_M4_PortNPE_TwoStage_15M", "Ours M4", C_OURS_M4),
        ("NV_GenMol_v2_89M", "NV-GenMol-v2*", C_ACHIRAL),
        ("Ours_M4_Full_PortNPE_TwoStage_HSF_15M", "Ours M4 Full (+HSF)", C_OURS_M4_FULL),
    ]
    yd = np.arange(len(order_d))
    arrs_d = [[s3d[k][t]["mpo_top10"] for t in t_3d] for k, _, _ in order_d]
    vals_d = [float(np.mean(a)) for a in arrs_d]
    sems_d = [_sem(a) for a in arrs_d]
    cols_d = [c for _, _, c in order_d]

    xmin_d = 6.95
    ax_d.hlines(yd, xmin_d, vals_d, color="#D5DAE3", linewidth=1.1, zorder=1)
    for idx_d in range(len(order_d)):
        ax_d.errorbar(
            vals_d[idx_d], yd[idx_d], xerr=sems_d[idx_d],
            fmt="o", markersize=4.0, color=cols_d[idx_d],
            ecolor="#272727", elinewidth=0.60, capsize=1.5, zorder=3,
        )
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([lb for _, lb, _ in order_d], fontsize=5.5)
    ax_d.set_xlim(xmin_d, 8.95)
    ax_d.set_xticks([7.0, 7.5, 8.0, 8.5])
    ax_d.set_xlabel("StereoAtlas Chiral-Cliff MPO Top-10 (4 Targets)", fontsize=6.4)
    ax_d.set_title("Suite 3D: StereoAtlas (2026) Chiral-Cliff MPO", fontsize=7.0, pad=5)

    for idx, (k, _, col) in enumerate(order_d):
        if k in ("Orig_NPE_GraphDiT_M1_HSF_15M", "REINVENT_Stereo", "SE3_Chiral_MiDi_3D", "NV_GenMol_v2_89M", "Ours_M4_Full_PortNPE_TwoStage_HSF_15M"):
            lck = s3d[k]["macro_average"]["eutomer_lock_rate_top10_pct"]
            ax_d.text(
                vals_d[idx] + sems_d[idx] + 0.04,
                idx,
                f"{vals_d[idx]:.2f} (Lock:{lck:.0f}%)",
                va="center",
                ha="left",
                fontsize=5.2,
                fontweight="bold" if k == "Ours_M4_Full_PortNPE_TwoStage_HSF_15M" else "normal",
                color=col if k.startswith("Ours_") else "#3A3A3A",
            )
    add_panel_label(ax_d, "d")

    # ==========================================================================
    # Panel e: Suite 3E — Bioactive SO(3) 3D Shape & Pharmacophore Scaffold Hopping
    # ==========================================================================
    s3e = m3["suite3e_so3_3d_pharmacophore_scaffold_hopping"]
    t_3e = ["4LDE_BI167107_Beta2", "Escitalopram_5I73_SERT", "1SYH_GluR2_Agonist", "Levobupivacaine_NaV"]
    order_e = [
        ("Orig_NPE_GraphDiT_M1_15M", "Orig-NPE M1", C_ACHIRAL),
        ("DemoDiff_07B_740M", "DemoDiff-0.7B", C_ACHIRAL),
        ("Ours_M2_ChiralNPE_GraphDiT_15M", "Ours M2", C_OURS_M2),
        ("Orig_NPE_GraphDiT_M1_HSF_15M", "Orig-NPE M1+HSF", C_ACHIRAL),
        ("Ours_M2_ChiralNPE_GraphDiT_HSF_15M", "Ours M2+HSF", C_OURS_M2_HSF),
        ("ChiDFM_AtomFlow", "ChiDFM (Flow)", C_BASE_SOFT),
        ("Ours_M4_PortNPE_TwoStage_15M", "Ours M4", C_OURS_M4),
        ("JANUS_Stereo", "JANUS-Stereo", C_BASE_DARK),
        ("REINVENT_Stereo", "REINVENT-Stereo", C_BASE_DARK),
        ("NV_GenMol_v2_89M", "NV-GenMol-v2*", C_ACHIRAL),
        ("SE3_Chiral_MiDi_3D", "SE(3)-MiDi (3D)", C_BASE_SOFT),
        ("Ours_M4_Full_PortNPE_TwoStage_HSF_15M", "Ours M4 Full (+HSF)", C_OURS_M4_FULL),
        ("SAFE_GPT_87M", "SAFE-GPT (87M)", C_BASE_DARK),
    ]
    ye = np.arange(len(order_e))
    arrs_e = [[s3e[k][t]["so3_selective_top10"] for t in t_3e] for k, _, _ in order_e]
    vals_e = [float(np.mean(a)) for a in arrs_e]
    sems_e = [_sem(a) for a in arrs_e]
    cols_e = [c for _, _, c in order_e]

    xmin_e = 0.32
    ax_e.hlines(ye, xmin_e, vals_e, color="#D5DAE3", linewidth=1.1, zorder=1)
    for idx_e in range(len(order_e)):
        ax_e.errorbar(
            vals_e[idx_e], ye[idx_e], xerr=sems_e[idx_e],
            fmt="o", markersize=4.0, color=cols_e[idx_e],
            ecolor="#272727", elinewidth=0.60, capsize=1.5, zorder=3,
        )
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([lb for _, lb, _ in order_e], fontsize=5.5)
    ax_e.set_xlim(xmin_e, 0.62)
    ax_e.set_xticks([0.35, 0.40, 0.45, 0.50, 0.55])
    ax_e.set_xlabel("SO(3) Selective 3D Overlap Top-10 (Novel Murcko)", fontsize=6.4)
    ax_e.set_title("Suite 3E: Bioactive SO(3) 3D Scaffold Hopping", fontsize=7.0, pad=5)

    for idx, (k, _, col) in enumerate(order_e):
        if k in ("Orig_NPE_GraphDiT_M1_HSF_15M", "Ours_M2_ChiralNPE_GraphDiT_HSF_15M", "NV_GenMol_v2_89M", "Ours_M4_Full_PortNPE_TwoStage_HSF_15M", "SAFE_GPT_87M"):
            egap = s3e[k]["macro_average"]["so3_enantioselective_gap_top10"]
            ax_e.text(
                vals_e[idx] + sems_e[idx] + 0.007,
                idx,
                f"{vals_e[idx]:.3f} ({egap:+.3f})",
                va="center",
                ha="left",
                fontsize=5.2,
                fontweight="bold" if k == "Ours_M4_Full_PortNPE_TwoStage_HSF_15M" else "normal",
                color=col if k.startswith("Ours_") else "#3A3A3A",
            )
    add_panel_label(ax_e, "e")

    # ==========================================================================
    # Panel f: Suite 3F — Stereospecific Dual-Chiral-Warhead Fragment Linking
    # ==========================================================================
    p3f = m3["suite3f_stereospecific_dual_warhead_linking"]
    t_3f = ["vhl_protac_dual", "nirmatrelvir_paxlovid_dual", "indinavir_hiv_dual", "perindopril_ace_dual"]
    order_f = [
        ("DemoDiff_07B_740M", "DemoDiff-0.7B", C_ACHIRAL),
        ("REINVENT_Stereo", "REINVENT-Stereo", C_BASE_DARK),
        ("Orig_NPE_GraphDiT_M1_HSF_15M", "Orig-NPE M1+HSF", C_ACHIRAL),
        ("NV_GenMol_v2_89M", "NV-GenMol-v2*", C_ACHIRAL),
        ("SAFE_GPT_87M", "SAFE-GPT (87M)", C_BASE_DARK),
        ("SE3_Chiral_MiDi_2D3D", "SE(3)-MiDi (3D)", C_BASE_SOFT),
        ("Ours_M2_ChiralNPE_GraphDiT_15M", "Ours M2", C_OURS_M2),
        ("Ours_M2_ChiralNPE_GraphDiT_HSF_15M", "Ours M2+HSF", C_OURS_M2_HSF),
        ("JANUS_Stereo", "JANUS-Stereo", C_BASE_DARK),
        ("Ours_M4_PortNPE_TwoStage_15M", "Ours M4", C_OURS_M4),
        ("Ours_M4_Full_PortNPE_TwoStage_HSF_15M", "Ours M4 Full (+HSF)", C_OURS_M4_FULL),
    ]
    yf = np.arange(len(order_f))
    link2d_f = [float(np.mean([p3f[k][t]["dual_2d_linked_pct"] for t in t_3f])) for k, _, _ in order_f]
    uniq_arrs_f = [[p3f[k][t]["unique_novel_dual_eutomer_yield_pct"] for t in t_3f] for k, _, _ in order_f]
    uniq_f = [float(np.mean(a)) for a in uniq_arrs_f]
    sem_f = [_sem(a) for a in uniq_arrs_f]

    ax_f.barh(yf, link2d_f, height=0.66, color="#E6E8EE", edgecolor="#B5BCC9", linewidth=0.45, label="2D Achiral Linked (%)")
    ax_f.barh(yf, uniq_f, xerr=sem_f, error_kw=err_kw, height=0.66, color=[c for _, _, c in order_f], label="Unique Chiral Eutomer (%)")
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels([lb for _, lb, _ in order_f], fontsize=5.6)
    ax_f.set_xlim(0, 165)
    ax_f.set_xticks([0, 25, 50, 75, 100])
    ax_f.set_xlabel("4 Dual-Chiral-Warhead Targets Yield (%)", fontsize=6.5)
    ax_f.set_title("Suite 3F: Dual-Warhead Linking (PROTAC/Paxlovid)", fontsize=7.0, pad=5)
    ax_f.legend(loc="center right", bbox_to_anchor=(0.98, 0.45), fontsize=5.0, handlelength=0.9, labelspacing=0.18)

    for idx, (k, _, col) in enumerate(order_f):
        if k in ("NV_GenMol_v2_89M", "SAFE_GPT_87M", "Ours_M2_ChiralNPE_GraphDiT_HSF_15M", "JANUS_Stereo", "Ours_M4_PortNPE_TwoStage_15M", "Ours_M4_Full_PortNPE_TwoStage_HSF_15M"):
            edge_r = max(link2d_f[idx], uniq_f[idx] + sem_f[idx])
            lbl = f"0% (2D:{link2d_f[idx]:.0f}%)" if k == "NV_GenMol_v2_89M" else f"{uniq_f[idx]:.1f}%"
            ax_f.text(
                edge_r + 2.8,
                idx,
                lbl,
                va="center",
                ha="left",
                fontsize=5.3,
                fontweight="bold" if k == "Ours_M4_Full_PortNPE_TwoStage_HSF_15M" else "normal",
                color=col if k.startswith("Ours_") else "#3A3A3A",
            )
    add_panel_label(ax_f, "f")

    out_base = RES_DIR / "fig_chiral_benchmark_overview"
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        axes=[ax_a, ax_b, ax_c, ax_d, ax_e, ax_f],
        panel_ids=["a", "b", "c", "d", "e", "f"],
        row_groups=[["a", "b"], ["c", "d"], ["e", "f"]],
        column_groups=[["a", "c", "e"], ["b", "d", "f"]],
        json_out=str(out_base) + ".alignment.json",
        overlay_svg=str(out_base) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(str(out_base) + ".pdf")
    fig.savefig(str(out_base) + ".svg")
    fig.savefig(str(out_base) + ".tiff", dpi=600)
    fig.savefig(str(out_base) + ".png", dpi=600)
    plt.close(fig)
    print("SIX_PANEL_FIGURE_EXPORTED_AND_ALIGNMENT_PASSED_OK")


if __name__ == "__main__":
    main()
