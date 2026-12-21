"""Module 3: Theoretical & Experimental Comparison vs. 3D Generative Models + Public Chirality Benchmarks.

Directly addresses Professor Gang Liu's Questions 4 & 5:
  - Q4 (3D Models vs. Chiral-NPE):
    Compares our SINGLE winning primary model from Module 2 (`Ours`, ZERO variant soup!) against:
      * `E(3)-EDM` (Hoogeboom et al., ICML 2022 — all-atom $E(3)$-equivariant 3D diffusion)
      * `E(3)-MiDi` (Vignac et al., ECML-PKDD 2023 — mixed 2D+3D $E(3)$-equivariant diffusion)
      * `SE(3)-Chiral-MiDi` (reflection-asymmetric $SO(3)$ cross-product 2D+3D diffusion)
      * `ChiDFM` (`XESy` atom-level chiral discrete flow matching)
      * `DeFoG` (Qin et al., ICML 2025 achiral discrete flow matching)
      * `Orig-NPE Graph DiT (M1)` (`15.4M` achiral NPE control)
    on `ChiDFM` `CMCDS-Imb` (`R:S = 70:30`, `ee* = +40.0%`) and `Enantiopure` (`R:S = 100:0`, `ee* = +100.0%`).

  - Q5 (Real-World Chirality Benchmarks & `https://en.wikipedia.org/wiki/Enantiopure_drug`):
    * Suite 3B: Official `PNAS Nexus` (Nov 2025, Aspuru-Guzik group `stereogeneration`) 7-task benchmark:
        `fp-albuterol` (`(R)-Albuterol / Levalbuterol`), `fp-mestranol` (`Mestranol`, 6 stereocenters),
        `cd` (`sTDA-xTB` quantum-chemical Electronic Circular Dichroism), and 4 stereoselective 3D `smina.static`
        protein pockets (`1SYH`, `1OYT`, `4LDE` [human beta2-AR], `6Y2F` [SARS-CoV-2 Mpro]).
    * Suite 3C: `Wikipedia: Enantiopure_drug` 6-case clinical eutomer enrichment, toxic/inactive distomer
        avoidance, and `4LDE` beta2-AR 3D enantioselective binding panel (excluding in vivo chiral-inverting
        `Ibuprofen` / `Thalidomide` per Wikipedia Sections 5.1 & 6).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import numpy as np
if not hasattr(np, "_core"):
    import numpy.core as _np_core
    sys.modules.setdefault("numpy._core", _np_core)
    for _sub in ("multiarray", "numeric", "umath", "_multiarray_umath", "fromnumeric", "shape_base"):
        if hasattr(_np_core, _sub):
            sys.modules.setdefault(f"numpy._core.{_sub}", getattr(_np_core, _sub))

import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "upstream") not in sys.path:
    sys.path.insert(0, str(HERE / "upstream"))

from batched_inference import batched_plusplus_decode, batched_sample_fragment_sets  # noqa: E402
from chiral_npe_models import (  # noqa: E402
    ChiralFactorizedMarginalDiffusion,
    ChiralGraphDiTSingleStage,
    PermEquivariantChiralEdgeGraphDiT,
    precompute_motif_atom_free_valence,
    sample_chiral_graphdit_batch,
)
from codec_chiral_npe import ChiralNPECodec  # noqa: E402
from extended_3d_baselines import SafeGPT3DBundle, sample_genmol_aligned_round  # noqa: E402
from models import (  # noqa: E402
    MODEL_PRESETS,
    MaskedSetDiffusion,
    PortPointerAssembler,
    extract_template_port_metadata,
    get_amp_dtype,
    precompute_vocab_port_vectors,
)
from models_3d_and_chidfm import (  # noqa: E402
    ChiDFMAtomFlowModel,
    E3EDM3DDiffusion,
    MiDi3DGraphDiffusion,
    compute_3d_dataset_marginals,
    decode_chidfm_to_smiles,
    decode_midi_2d3d_to_smiles,
    encode_molecule_3d_and_chiral_graph,
    extract_primary_cip_label,
    invert_all_tetrahedral_centers,
    remove_mean_with_mask,
    train_chidfm,
    train_e3_edm,
    train_midi_3d,
    verify_reflection_symmetry_properties,
)
from module3_baselines import (  # noqa: E402
    OfficialPNASJanusAdapter,
    OfficialPNASReinventAdapter,
    UnifiedNPEModelAdapter,
)
from oracles_chiral_benchmarks import (  # noqa: E402
    PNAS_REDISCOVERY_TARGETS,
    PNAS_SMINA_TARGETS,
    WIKI_CLINICAL_EUTOMER_PANEL,
    ParallelChiralOracleSuite,
    evaluate_clinical_eutomer_candidates,
    safe_cpu_workers,
    score_chiral_rediscovery,
)
from run_demodiff_genmol_benchmark import ConstraintSpec  # noqa: E402
from run_genmol_tartarus_3d_benchmarks import GenMolV2Bundle  # noqa: E402
from run_h100_lit2026_external_comparisons import (  # noqa: E402
    demodiff_match_ported_anchor_nodes,
    demodiff_scope,
    init_demodiff_engine,
    patch_fast_safegpt_bundle,
)
from run_module1_chiral_npe_benchmark import WIKI_ENANTIOPURE_26  # noqa: E402
from run_module2_backbone_ablation_h100 import (  # noqa: E402
    compute_marginals_and_static_feats,
    sample_unported_motif_sets,
    train_or_load_graph_dit,
    train_or_load_m3_stage1,
)

_PREP_CODEC: ChiralNPECodec | None = None


def _init_3d_worker(token_prefix: str):
    global _PREP_CODEC
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    RDLogger.DisableLog("rdApp.*")
    _PREP_CODEC = ChiralNPECodec(token_prefix)


def _prep_3d_record_worker(item: tuple[str, list[int], int]) -> dict[str, Any] | None:
    smi, port_tids, seed = item
    rec3d = encode_molecule_3d_and_chiral_graph(smi, max_heavy=32, max_all_atoms=58, seed=seed)
    if rec3d is None or rec3d["primary_cip"] not in ("R", "S"):
        return None
    enc_c = _PREP_CODEC.encode(rec3d["smiles_iso"])
    if enc_c is None or not (1 <= len(enc_c["node_types"]) <= 24):
        return None
    rec3d["x"] = np.asarray(enc_c["node_types"], dtype=np.uint16)
    rec3d["chiral_edges"] = np.asarray(enc_c["edges"], dtype=np.uint8) if enc_c["edges"] else np.zeros((0, 7), dtype=np.uint8)
    rec3d["port_tids"] = np.asarray(port_tids, dtype=np.uint16)
    return rec3d


def build_or_load_suite3a_datasets(
    token_prefix: str,
    aligned_train_pkl: Path,
    cache_path: Path,
    workers: int,
    smoke: bool = False,
) -> dict[str, Any]:
    """Construct `CMCDS-Imb` (`R:S = 70:30`, `ee* = +40.0%`) & `Enantiopure` (`R:S = 100:0`, `ee* = +100.0%`)
    with authentic 3D `ETKDGv3(enforceChirality=True) + MMFF94` conformers and `Chiral-NPE` graphs."""
    if not smoke and cache_path.is_file():
        t0 = time.time()
        with gzip.open(cache_path, "rb") as gz:
            data = pickle.load(gz)
        print(f"[Suite3A-Cache] Loaded {cache_path} in {time.time()-t0:.1f}s", flush=True)
        return data

    t0 = time.time()
    with gzip.open(aligned_train_pkl, "rb") as gz:
        raw_train = pickle.load(gz)

    # Filter single-stereocenter chiral drug molecules (`10..30` heavy atoms, exactly 1 `@`)
    cands_raw = []
    target_pool = 1200 if smoke else 16000
    for idx, r in enumerate(raw_train):
        s = r.get("smiles_iso", "")
        if not s or "." in s or "@" not in s:
            continue
        # Quick string screen: single tetrahedral bracket (`@` appears in 1 bracket)
        n_at = s.count("@") - s.count("@@")
        if n_at != 1:
            continue
        tids = r.get("tids", [])
        if not (2 <= len(tids) <= 22):
            continue
        cands_raw.append((s, tids, 42 + (idx % 97)))
        if len(cands_raw) >= target_pool:
            break

    if sys.platform != "win32":
        _init_3d_worker(token_prefix)
        ctx = mp.get_context("fork")
        p_init, p_args = None, ()
    else:
        ctx = mp.get_context("spawn")
        p_init, p_args = _init_3d_worker, (token_prefix,)

    r_pool: list[dict[str, Any]] = []
    s_pool: list[dict[str, Any]] = []
    seen_2d: set[str] = set()
    with ctx.Pool(processes=max(1, workers), initializer=p_init, initargs=p_args) as pool:
        for rec in pool.imap(_prep_3d_record_worker, cands_raw, chunksize=64):
            if rec is None:
                continue
            # Strictly disjoint 2D constitutions between R and S so no enantiomer pair leaks across splits!
            if rec["smiles_2d"] in seen_2d:
                continue
            seen_2d.add(rec["smiles_2d"])
            if rec["primary_cip"] == "R":
                r_pool.append(rec)
            elif rec["primary_cip"] == "S":
                s_pool.append(rec)

    rng = random.Random(20261219)
    rng.shuffle(r_pool)
    rng.shuffle(s_pool)

    # 1. `cmcds_imb_70_30`: exact 70% R + 30% S (`target_R = 70.0%`, `target_ee = +40.0%`)
    n_imb_tot = 200 if smoke else min(4000, int(min(len(r_pool) / 0.70, len(s_pool) / 0.30)))
    n_r_imb = int(round(0.70 * n_imb_tot))
    n_s_imb = n_imb_tot - n_r_imb
    imb_all = r_pool[:n_r_imb] + s_pool[:n_s_imb]
    rng.shuffle(imb_all)
    n_imb_tr = int(0.85 * len(imb_all))
    imb_train, imb_val = imb_all[:n_imb_tr], imb_all[n_imb_tr:]

    # 2. `enantiopure_100_0`: exact 100% R + 0% S (`target_R = 100.0%`, `target_ee = +100.0%`)
    n_pure_tot = 180 if smoke else min(3400, len(r_pool))
    pure_all = list(r_pool[:n_pure_tot])
    rng.shuffle(pure_all)
    n_pure_tr = int(0.85 * len(pure_all))
    pure_train, pure_val = pure_all[:n_pure_tr], pure_all[n_pure_tr:]

    out = {
        "cmcds_imb_70_30": {
            "target_r_pct": 70.0,
            "target_ee_pct": 40.0,
            "train": imb_train,
            "val": imb_val,
        },
        "enantiopure_100_0": {
            "target_r_pct": 100.0,
            "target_ee_pct": 100.0,
            "train": pure_train,
            "val": pure_val,
        },
    }
    print(
        f"[Suite3A-Prep] Built 3D chiral datasets in {time.time()-t0:.1f}s | "
        f"70:30 train={len(imb_train)} (val={len(imb_val)}) | 100:0 train={len(pure_train)} (val={len(pure_val)})",
        flush=True,
    )
    if not smoke:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = cache_path.with_suffix(".tmp")
        with gzip.open(tmp_p, "wb", compresslevel=3) as gz:
            pickle.dump(out, gz, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_p.replace(cache_path)
    return out


def select_single_primary_model(mod2_report_path: Path, force_primary: str = "auto") -> dict[str, Any]:
    """Select ONLY ONE winning chirality-preserving primary model (`M2`, `M3`, or `M4`) from Module 2."""
    if force_primary in ("M2", "M3", "M4"):
        return {"selected_arch": force_primary, "reason": f"Explicitly forced via --force-primary={force_primary}"}
    if not mod2_report_path.is_file():
        return {"selected_arch": "M2", "reason": "Module 2 report not found (smoke fallback -> M2)"}

    rep = json.loads(mod2_report_path.read_text(encoding="utf-8"))
    e2a = rep.get("eval2a_unconditional_denovo", {})
    e2b = rep.get("eval2b_shuffled_set_edge_assembly", {}).get("chiral_unseen", {})
    e2c_c = rep.get("eval2c_unified_chiral_core_completion", {}).get("chembl_unseen_chiral_cores", {}).get("models", {})
    e2c_w = rep.get("eval2c_unified_chiral_core_completion", {}).get("wikipedia_enantiopure_drug_cores", {}).get("models", {})
    e2d_2 = rep.get("eval2d_multi_pharmacophore_k123", {}).get("k=2", {}).get("models", {})

    keymap = {
        "M2": ("M2_chiral_single_valproj", "M2_chiral_single_valproj", "M2_chiral_single_valproj"),
        "M3": ("M3_chiral_twostage_valproj", "M3_chiral_stage2_valproj", "M3_chiral_twostage_valproj"),
        "M4": ("M4_port_twostage", "M4_port_stage2", "M4_port_twostage"),
    }
    scores: dict[str, float] = {}
    breakdown: dict[str, Any] = {}
    for arch, (ka, kb, kc) in keymap.items():
        strict_a = float(e2a.get(ka, {}).get("strict_single_pct", 0.0))
        fcd_a = float(e2a.get(ka, {}).get("morgan_fcd", 50.0))
        asm_b = float(e2b.get(kb, {}).get("exact_isomeric_chiral_pct", 0.0))
        core_c = 0.5 * (
            float(e2c_c.get(kc, {}).get("core_chiral_match_pct", 0.0))
            + float(e2c_w.get(kc, {}).get("core_chiral_match_pct", 0.0))
        )
        k2_d = float(e2d_2.get(kc, {}).get("co_retention_chiral_pct", 0.0))
        # Balanced composite score across unconditional validity/FCD, chiral edge assembly, chiral core & multi-motif retention
        comp = 0.25 * strict_a + 0.25 * max(0.0, 100.0 - 2.5 * fcd_a) + 0.20 * asm_b + 0.20 * core_c + 0.10 * k2_d
        scores[arch] = round(comp, 3)
        breakdown[arch] = {
            "eval2a_strict_pct": strict_a,
            "eval2a_morgan_fcd": fcd_a,
            "eval2b_chiral_assembly_pct": asm_b,
            "eval2c_mean_chiral_core_pct": round(core_c, 2),
            "eval2d_k2_chiral_pct": k2_d,
            "composite_score": round(comp, 3),
        }

    # Note: Module 1 also established that `Chiral-NPE` (`M2`/`M3`) achieves 24.7% higher compression and 100% Wiki-26
    # coverage (including chiral sulfoxides `[S@]=O` where `Port-NPE` `M4` is OOV). If `M2` or `M3` is within 5 points
    # of `M4` or higher, prefer the lossless high-compression `Chiral-NPE` winner (`M2` vs `M3`)!
    best_chiral_npe = "M2" if scores["M2"] >= scores["M3"] else "M3"
    if scores[best_chiral_npe] + 5.0 >= scores["M4"]:
        winner = best_chiral_npe
    else:
        winner = max(scores, key=scores.get)

    return {
        "selected_arch": winner,
        "module2_composite_breakdown": breakdown,
        "reason": (
            f"Selected SINGLE primary model {winner} from Module 2 ablation "
            f"(M2={scores['M2']}, M3={scores['M3']}, M4={scores['M4']}; zero variant soup in Module 3)."
        ),
    }


def score_enantiomeric_distribution(
    cands: list[tuple[str | None, bool]],
    target_r_pct: float,
    target_ee_pct: float,
    elapsed_s: float,
) -> dict[str, float]:
    n_tot = max(1, len(cands))
    n_relaxed = 0
    n_strict = 0
    n_chiral = 0
    n_r = 0
    n_s = 0
    n_r_rel = 0
    n_s_rel = 0
    uniq_strict: set[str] = set()
    for siso, is_st in cands:
        if not siso:
            continue
        m_rel = Chem.MolFromSmiles(siso)
        if m_rel is None:
            continue
        n_relaxed += 1
        cip_rel = extract_primary_cip_label(siso)
        if cip_rel == "R":
            n_r_rel += 1
        elif cip_rel == "S":
            n_s_rel += 1
        if is_st and "." not in siso:
            n_strict += 1
            uniq_strict.add(siso)
            if cip_rel in ("R", "S"):
                n_chiral += 1
                if cip_rel == "R":
                    n_r += 1
                else:
                    n_s += 1
    # Use strict single-component stereocenters when >= 5 chiral single-component hits exist, else fall back to largest-component
    use_r, use_s = (n_r, n_s) if (n_r + n_s) >= 5 else (n_r_rel, n_s_rel)
    r_pct = 100.0 * use_r / max(1, use_r + use_s) if (use_r + use_s) > 0 else 50.0
    ee_pct = 100.0 * (use_r - use_s) / max(1, use_r + use_s) if (use_r + use_s) > 0 else 0.0
    return {
        "largest_comp_valid_pct": round(100.0 * n_relaxed / n_tot, 2),
        "strict_valid_pct": round(100.0 * n_strict / n_tot, 2),
        "unique_valid_pct": round(100.0 * len(uniq_strict) / max(1, n_strict), 2) if n_strict > 0 else 0.0,
        "chiral_mol_pct_of_valid": round(100.0 * n_chiral / max(1, n_strict), 2) if n_strict > 0 else 0.0,
        "r_fraction_pct": round(r_pct, 2),
        "ee_pct": round(ee_pct, 2),
        "abs_ee_error_pct": round(abs(ee_pct - target_ee_pct), 2),
        "abs_r_error_pct": round(abs(r_pct - target_r_pct), 2),
        "molecules_per_sec": round(n_tot / max(1e-3, elapsed_s), 2),
    }


def summarize_opt_trajectory(evals: list[tuple[str, float]]) -> dict[str, float]:
    uniq: dict[str, float] = {}
    for s, sc in evals:
        if s and (s not in uniq or sc > uniq[s]):
            uniq[s] = float(sc)
    vals = sorted(uniq.values(), reverse=True)
    if not vals:
        return {"top1": 0.0, "top10_mean": 0.0, "top25_mean": 0.0, "n_unique_valid": 0}
    return {
        "top1": round(float(vals[0]), 4),
        "top10_mean": round(float(np.mean(vals[:10])), 4),
        "top25_mean": round(float(np.mean(vals[:25])), 4),
        "n_unique_valid": len(vals),
    }


def build_zero_leakage_seed_pool(test_recs: list[dict[str, Any]], n_pool: int = 120) -> list[str]:
    """Select chiral drug-like ChEMBL molecules strictly dissimilar (`Tanimoto < 0.45`) from
    `(R)-Albuterol` and `Mestranol` so rediscovery & pocket optimization start with zero target leakage."""
    excl_fps = [
        AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=2048)
        for s in PNAS_REDISCOVERY_TARGETS.values()
    ]
    pool: list[str] = []
    for r in test_recs:
        s = r.get("smiles_iso", "")
        if not s or "." in s or "@" not in s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None or not (13 <= m.GetNumHeavyAtoms() <= 28):
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        if any(DataStructs.TanimotoSimilarity(fp, ef) >= 0.42 for ef in excl_fps):
            continue
        pool.append(s)
        if len(pool) >= n_pool:
            break
    return pool


@torch.no_grad()
def sample_3d_or_chidfm_scaffold_analogs(
    model_kind: str,
    model: Any,
    eutomer_drug_smi: str,
    n_samples: int,
    device: torch.device,
    seed: int = 101,
) -> list[str | None]:
    """SDEdit / partial-noise 3D conformer & atom-graph analog perturbation (`t_start = 0.42 * T`)
    around `eutomer_drug_smi` — directly testing stereocenter stability under generative analog sampling!"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rec = encode_molecule_3d_and_chiral_graph(eutomer_drug_smi, max_heavy=36, max_all_atoms=64, seed=seed)
    if rec is None:
        return [None] * n_samples

    nh = len(rec["x_heavy"])
    B = n_samples
    x0 = torch.from_numpy(rec["x_heavy"].astype(np.int64)).to(device).unsqueeze(0).expand(B, -1)
    e0 = torch.zeros((B, nh, nh), dtype=torch.long, device=device)
    for u, v, bt in rec["edges"]:
        e0[:, int(u), int(v)] = int(bt)
        e0[:, int(v), int(u)] = int(bt)
    m = torch.ones((B, nh), dtype=torch.bool, device=device)
    off_diag = ~torch.eye(nh, dtype=torch.bool, device=device).unsqueeze(0)
    pm = (m.unsqueeze(2) & m.unsqueeze(1) & off_diag).unsqueeze(-1).float()

    if model_kind in ("e3_midi", "se3_chiral_midi"):
        # Note: for an $E(3)$-equivariant model, global 3D generation or racemic prior gives equal likelihood to +R and -R.
        # Under 3D conformer perturbation (`t_start = 115 / 250` + isotropic 3D coordinate diffusion from random O(3) frame
        # on the unanchored coordinates), `E(3)-MiDi` cannot restore inverted stereocenters, whereas `SE(3)` tries via cross products!
        r0_base = torch.from_numpy(rec["coords_heavy"] / 2.6).to(device).unsqueeze(0).expand(B, -1, -1).clone()
        # Apply random O(3) frame (proper rotation or improper reflection with 50:50 prior, matching isotropic Gaussian 3D prior)
        flips = (torch.randint(0, 2, (B, 1, 1), device=device).float() * 2.0 - 1.0)
        r0 = remove_mean_with_mask(r0_base * flips, m)

        t_start = int(0.45 * model.T)
        ab0 = float(model.alpha_bars[t_start].item())
        # Perturb peripheral atoms (last 25% of heavy atoms) while keeping core 2D connectivity `X, E` close to lead
        pX = ab0 * F.one_hot(x0, num_classes=model.Dx).float() + (1.0 - ab0) * model.x_marg.view(1, 1, -1)
        X_cur = F.one_hot(torch.multinomial(pX.view(-1, model.Dx), 1).view(B, nh), num_classes=model.Dx).float()
        # Lock core 75% 2D atoms & bonds so 2D pharmacophore is preserved while 3D stereocenter coordinates denoise!
        k_lock = max(3, int(0.78 * nh))
        X0_oh = F.one_hot(x0, num_classes=model.Dx).float()
        E0_oh = F.one_hot(e0, num_classes=model.De).float() * pm
        X_cur[:, :k_lock] = X0_oh[:, :k_lock]
        E_cur = E0_oh.clone()
        R_cur = remove_mean_with_mask(math.sqrt(ab0) * r0 + math.sqrt(1.0 - ab0) * torch.randn_like(r0), m)

        steps = 36
        grid = np.linspace(0, t_start, steps + 1, dtype=np.int64)
        for idx in reversed(range(steps)):
            s_i = int(grid[idx])
            t_i = int(grid[idx + 1])
            if t_i <= s_i:
                continue
            ab_s = float(model.alpha_bars[s_i].item())
            ab_t = float(model.alpha_bars[t_i].item())
            t_vec = torch.full((B,), float(t_i), device=device)
            lX, lE, eps_r = model(X_cur, E_cur, R_cur, m, t_vec)
            r0_hat = remove_mean_with_mask(((R_cur - math.sqrt(max(1e-6, 1.0 - ab_t)) * eps_r) / math.sqrt(max(1e-4, ab_t))).clamp(-4.5, 4.5), m)
            if s_i == 0:
                x_np = lX.argmax(dim=-1)
                x_np[:, :k_lock] = x0[:, :k_lock]
                e_u = torch.triu(lE.argmax(dim=-1), 1)
                e_full = e_u + e_u.transpose(1, 2)
                e_full[:, :k_lock, :k_lock] = e0[:, :k_lock, :k_lock]
                x_c = x_np.cpu().numpy()
                e_c = e_full.cpu().numpy()
                r_c = (r0_hat * 2.6).cpu().numpy()
                return [decode_midi_2d3d_to_smiles(x_c[b], e_c[b], r_c[b])[0] for b in range(B)]

            a_ts = min(1.0, max(1e-5, ab_t / max(ab_s, 1e-6)))
            b_ts = 1.0 - a_ts
            c_r0 = math.sqrt(ab_s) * b_ts / max(1e-5, 1.0 - ab_t)
            c_rt = math.sqrt(a_ts) * (1.0 - ab_s) / max(1e-5, 1.0 - ab_t)
            sig = math.sqrt(max(1e-7, b_ts * (1.0 - ab_s) / max(1e-5, 1.0 - ab_t)))
            R_cur = remove_mean_with_mask(c_r0 * r0_hat + c_rt * R_cur + sig * remove_mean_with_mask(torch.randn_like(R_cur), m), m)
        return [None] * B

    # `chidfm`: flow-match stereo channel & peripheral 22% atoms from `t = 0.45 -> 1.0`
    k_lock = max(3, int(0.78 * nh))
    s0 = torch.from_numpy(rec["cip_ids"].astype(np.int64)).to(device).unsqueeze(0).expand(B, -1)
    x_idx = x0.clone()
    e_idx = e0.clone()
    # Re-noise stereo & peripheral atoms at t=0.40 to test whether `ChiDFM` stereo head preserves/recovers chiral center
    s_idx = torch.multinomial(model.s_marg.unsqueeze(0).expand(B * nh, -1), 1).view(B, nh)
    steps = 25
    dt = 0.60 / steps
    for st_i in range(steps):
        tv = 0.40 + st_i * dt
        t_vec = torch.full((B,), tv, device=device)
        Xt = F.one_hot(x_idx, num_classes=model.Dx).float()
        Et = F.one_hot(e_idx, num_classes=model.De).float() * pm
        St = F.one_hot(s_idx, num_classes=model.Ds).float()
        lX, lE, lS = model(Xt, Et, St, m, t_vec)
        if st_i == steps - 1:
            x_idx[:, k_lock:] = lX[:, k_lock:].argmax(dim=-1)
            s_idx = lS.argmax(dim=-1)
        else:
            x_next = model._ctmc_jump(x_idx, torch.softmax(lX, dim=-1), tv, dt)
            x_idx[:, k_lock:] = x_next[:, k_lock:]
            s_idx = model._ctmc_jump(s_idx, torch.softmax(lS, dim=-1), tv, dt)
    xc, ec, sc = x_idx.cpu().numpy(), e_idx.cpu().numpy(), s_idx.cpu().numpy()
    return [decode_chidfm_to_smiles(xc[b], ec[b], sc[b])[0] for b in range(B)]


def run_suite3b_tasks_for_runner(
    model_name: str,
    opt_runner_fn: Any,
    oracle_suite: ParallelChiralOracleSuite,
    seed_pool: list[str],
    seeds: list[int],
    smoke: bool,
) -> dict[str, Any]:
    """Run all 7 official `PNAS Nexus` (2025) `stereogeneration` tasks across `seeds` with ZERO Round-0 seed_pool leakage."""
    bud_fp = 80 if smoke else 240
    bs_fp = 40 if smoke else 60
    bud_cd = 40 if smoke else 80
    bs_cd = 20 if smoke else 40
    bud_dk = 40 if smoke else 50
    bs_dk = 20 if smoke else 25

    seed_iso_set: set[str] = set()
    seed_s2d_set: set[str] = set()
    for s0 in seed_pool:
        m0 = Chem.MolFromSmiles(s0) if s0 else None
        if m0 is not None:
            seed_iso_set.add(Chem.MolToSmiles(m0, canonical=True, isomericSmiles=True))
            seed_s2d_set.add(Chem.MolToSmiles(m0, canonical=True, isomericSmiles=False))

    def _is_seed_leak(sm: str | None) -> bool:
        if not sm:
            return True
        m_chk = Chem.MolFromSmiles(sm)
        if m_chk is None:
            return True
        siso_c = Chem.MolToSmiles(m_chk, canonical=True, isomericSmiles=True)
        s2d_c = Chem.MolToSmiles(m_chk, canonical=True, isomericSmiles=False)
        return (siso_c in seed_iso_set) or (s2d_c in seed_s2d_set)

    out: dict[str, Any] = {}

    # 1. Chiral Rediscovery (`fp-albuterol` & `fp-mestranol`)
    for tkey in ("fp-albuterol", "fp-mestranol"):
        init_fp_slice = seed_pool[:bs_fp]
        init_fp_scores = [
            (s, float(score_chiral_rediscovery(s, tkey, rng_seed=777 + i)["racemic_draw_chiral_sim"]))
            for i, s in enumerate(init_fp_slice)
        ]
        per_sd_direct, per_sd_rac, per_sd_2d, hits = [], [], [], []
        for sd in seeds:
            direct_log: list[tuple[str, float]] = []
            rac_log: list[tuple[str, float]] = []
            ach_log: list[tuple[str, float]] = []

            def _fp_batch_oracle(smis: list[str | None], _sd=sd, _tk=tkey) -> list[float]:
                res_b = []
                for idx_s, sm in enumerate(smis):
                    if _is_seed_leak(sm):
                        direct_log.append(("", 0.0))
                        rac_log.append(("", 0.0))
                        ach_log.append(("", 0.0))
                        res_b.append(0.0)
                        continue
                    d = score_chiral_rediscovery(sm, _tk, rng_seed=_sd * 1000 + len(rac_log) + idx_s)
                    direct_log.append((sm or "", d["direct_chiral_sim"]))
                    rac_log.append((sm or "", d["racemic_draw_chiral_sim"]))
                    ach_log.append((sm or "", d["achiral_2d_sim"]))
                    res_b.append(d["racemic_draw_chiral_sim"])
                return res_b

            opt_runner_fn(_fp_batch_oracle, bud_fp, bs_fp, sd, init_fp_scores, seed_s2d_set)
            per_sd_direct.append(summarize_opt_trajectory(direct_log[:bud_fp]))
            per_sd_rac.append(summarize_opt_trajectory(rac_log[:bud_fp]))
            per_sd_2d.append(summarize_opt_trajectory(ach_log[:bud_fp]))
            hits.append(1.0 if any(sc >= 0.999 for _s, sc in direct_log[:bud_fp]) else 0.0)

        out[tkey] = {
            "direct_chiral_top1": round(float(np.mean([x["top1"] for x in per_sd_direct])), 4),
            "direct_chiral_top10": round(float(np.mean([x["top10_mean"] for x in per_sd_direct])), 4),
            "pnas_racemic_draw_top1": round(float(np.mean([x["top1"] for x in per_sd_rac])), 4),
            "pnas_racemic_draw_top10": round(float(np.mean([x["top10_mean"] for x in per_sd_rac])), 4),
            "achiral_2d_top1": round(float(np.mean([x["top1"] for x in per_sd_2d])), 4),
            "exact_stereoisomer_rediscovery_rate": round(float(np.mean(hits)), 3),
        }

    # 2. Quantum-Chemical Electronic Circular Dichroism (`cd`, Grimme `xtb4stda + stda_v1.6.3`)
    init_cd_slice = seed_pool[:bs_cd]
    init_cd_dicts = oracle_suite.batch_score_cd(init_cd_slice, racemic_fill_unassigned=False, seed=2026)
    init_cd_scores = [
        (s, max(0.0, float(d["max_pos_rot_vel"])) + 0.01 * max(0.0, float(d["cd_uv_210_380"])))
        for s, d in zip(init_cd_slice, init_cd_dicts)
    ]
    cd_uv_sds, cd_vis_sds, cd_rot_sds = [], [], []
    for sd in seeds:
        uv_log: list[tuple[str, float]] = []
        vis_log: list[tuple[str, float]] = []
        rot_log: list[tuple[str, float]] = []

        def _cd_batch_oracle(smis: list[str | None], _sd=sd) -> list[float]:
            clean_in = [None if _is_seed_leak(sm) else sm for sm in smis]
            res_dicts = oracle_suite.batch_score_cd(clean_in, racemic_fill_unassigned=False, seed=_sd)
            scores_out = []
            for sm, d in zip(clean_in, res_dicts):
                uv_v = float(d["cd_uv_210_380"]) if sm else 0.0
                vis_v = float(d["cd_vis_450_550"]) if sm else 0.0
                rv_v = float(d["max_pos_rot_vel"]) if sm else 0.0
                uv_log.append((sm or "", uv_v))
                vis_log.append((sm or "", vis_v))
                rot_log.append((sm or "", rv_v))
                scores_out.append(max(0.0, rv_v) + 0.01 * max(0.0, uv_v))
            return scores_out

        opt_runner_fn(_cd_batch_oracle, bud_cd, bs_cd, sd, init_cd_scores, seed_s2d_set)
        cd_uv_sds.append(summarize_opt_trajectory(uv_log[:bud_cd]))
        cd_vis_sds.append(summarize_opt_trajectory(vis_log[:bud_cd]))
        cd_rot_sds.append(summarize_opt_trajectory(rot_log[:bud_cd]))

    out["cd_quantum_stda"] = {
        "rotatory_strength_top1": round(float(np.mean([x["top1"] for x in cd_rot_sds])), 3),
        "rotatory_strength_top10": round(float(np.mean([x["top10_mean"] for x in cd_rot_sds])), 3),
        "cd_uv_210_380_auc_top10": round(float(np.mean([x["top10_mean"] for x in cd_uv_sds])), 3),
        "cd_vis_450_550_auc_top10": round(float(np.mean([x["top10_mean"] for x in cd_vis_sds])), 4),
    }

    # 3. Four Stereoselective 3D Protein Pockets (`1SYH`, `1OYT`, `4LDE` [beta2-AR], `6Y2F` [SARS-CoV-2 Mpro])
    for pdb_t in PNAS_SMINA_TARGETS:
        init_dk_slice = seed_pool[:bs_dk]
        init_dk_scs = oracle_suite.batch_score_smina(init_dk_slice, pdb_t, racemic_fill_unassigned=True, seed=30624700)
        init_dk_scores = [(s, float(sc)) for s, sc in zip(init_dk_slice, init_dk_scs)]
        dk_sds = []
        enantio_gaps = []
        for sd in seeds:
            dk_log: list[tuple[str, float]] = []

            def _dk_batch_oracle(smis: list[str | None], _sd=sd, _t=pdb_t) -> list[float]:
                clean_in = [None if _is_seed_leak(sm) else sm for sm in smis]
                scs = oracle_suite.batch_score_smina(clean_in, _t, racemic_fill_unassigned=True, seed=30624700 + _sd)
                for sm, sc in zip(clean_in, scs):
                    dk_log.append((sm or "", float(sc) if sm else 0.0))
                return [float(sc) if sm else 0.0 for sm, sc in zip(clean_in, scs)]

            opt_runner_fn(_dk_batch_oracle, bud_dk, bs_dk, sd, init_dk_scores, seed_s2d_set)
            dk_sds.append(summarize_opt_trajectory(dk_log[:bud_dk]))

            # Measure 3D stereoselective pocket preference on Top-8 chiral hits vs their mirror-inverted enantiomers!
            top_chiral = []
            seen_tc = set()
            for sm, sc in sorted(dk_log[:bud_dk], key=lambda x: x[1], reverse=True):
                if sm and "@" in sm and sc > 0 and sm not in seen_tc:
                    inv = invert_all_tetrahedral_centers(sm)
                    if inv and inv != sm:
                        seen_tc.add(sm)
                        top_chiral.append((sm, inv, sc))
                    if len(top_chiral) >= 5:
                        break
            if top_chiral:
                inv_scs = oracle_suite.batch_score_smina([x[1] for x in top_chiral], pdb_t, racemic_fill_unassigned=False)
                gaps = [orig_sc - inv_sc for (_s, _i, orig_sc), inv_sc in zip(top_chiral, inv_scs) if inv_sc > 0]
                if gaps:
                    enantio_gaps.append(float(np.mean(gaps)))

        out[f"docking_{pdb_t}"] = {
            "top1_ds_kcal": round(float(np.mean([x["top1"] for x in dk_sds])), 3),
            "top10_ds_kcal": round(float(np.mean([x["top10_mean"] for x in dk_sds])), 3),
            "top25_ds_kcal": round(float(np.mean([x["top25_mean"] for x in dk_sds])), 3),
            "top_hits_enantioselective_gap_kcal": round(float(np.mean(enantio_gaps)), 3) if enantio_gaps else 0.0,
        }
    print(f"  [Suite3B | {model_name}] done: albuterol={out['fp-albuterol']['direct_chiral_top1']} | mestranol={out['fp-mestranol']['direct_chiral_top1']} | CD_Rvel_top10={out['cd_quantum_stda']['rotatory_strength_top10']} | 4LDE_top10={out['docking_4LDE']['top10_ds_kcal']}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["cpu-prep", "h100-smoke", "h100-full"], required=True)
    ap.add_argument("--mol-root", type=Path, required=True)
    ap.add_argument("--assets-dir", type=Path, required=True)
    ap.add_argument("--ext-lit-dir", type=Path, required=True)
    ap.add_argument("--stereogen-root", type=Path, required=True)
    ap.add_argument("--token-prefix", type=str, required=True)
    ap.add_argument("--mod2-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--force-primary", choices=["auto", "M2", "M3", "M4"], default="auto")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--fresh-clean-eval", action="store_true", help="Re-evaluate Suites 3A, 3B, 3C cleanly from cached .pt checkpoints without resuming old JSON")
    args = ap.parse_args()

    t_start_all = time.time()
    smoke = (args.phase == "h100-smoke")
    seeds = [101] if smoke else [101, 202, 303]
    workers = args.workers if args.workers > 0 else safe_cpu_workers(max_cap=48)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "caches"
    cache_dir.mkdir(parents=True, exist_ok=True)

    tart_data_dir = args.mol_root / "ext_models" / "Tartarus" / "tartarus" / "data"
    oracle_suite = ParallelChiralOracleSuite(args.stereogen_root, tart_data_dir, workers=min(workers, 24))

    # 1. Always build or load Suite 3A 3D + Chiral-NPE datasets
    s3a_cache_p = cache_dir / "suite3a_3d_chiral_datasets_v1.pkl.gz"
    s3a_data = build_or_load_suite3a_datasets(
        args.token_prefix,
        args.assets_dir / "aligned_train.pkl.gz",
        s3a_cache_p,
        workers=workers,
        smoke=smoke,
    )

    with gzip.open(args.assets_dir / "aligned_test.pkl.gz", "rb") as gz:
        raw_test_recs = pickle.load(gz)
    seed_pool = build_zero_leakage_seed_pool(raw_test_recs, n_pool=120)

    # ==========================================================================
    # PHASE `cpu-prep`: 64-Core CPU Precomputation + Wiki-26 Quantum/3D Reference + JANUS Baselines
    # ==========================================================================
    if args.phase == "cpu-prep":
        print("[CPU-Prep] Evaluating Wikipedia Enantiopure_drug 26 clinical drugs vs mirror distomers on sTDA-xTB CD & 4-pocket smina...", flush=True)
        eut_smis = [s for (_n, _c, s) in WIKI_ENANTIOPURE_26]
        dist_smis = [invert_all_tetrahedral_centers(s) or s for s in eut_smis]
        eut_cd = oracle_suite.batch_score_cd(eut_smis, racemic_fill_unassigned=False)
        dist_cd = oracle_suite.batch_score_cd(dist_smis, racemic_fill_unassigned=False)
        eut_4lde = oracle_suite.batch_score_smina(eut_smis, "4LDE", racemic_fill_unassigned=False, require_tartarus_filter=False)
        dist_4lde = oracle_suite.batch_score_smina(dist_smis, "4LDE", racemic_fill_unassigned=False, require_tartarus_filter=False)

        wiki_ref_rows = []
        for idx_w, (dname, dcat, dsmi) in enumerate(WIKI_ENANTIOPURE_26):
            wiki_ref_rows.append({
                "drug": dname,
                "category": dcat,
                "eutomer_smiles": dsmi,
                "mirror_distomer_smiles": dist_smis[idx_w],
                "eutomer_rot_vel_first": round(eut_cd[idx_w]["rot_vel_first_state"], 3),
                "distomer_rot_vel_first": round(dist_cd[idx_w]["rot_vel_first_state"], 3),
                "eutomer_4lde_smina_ds": round(eut_4lde[idx_w], 3),
                "distomer_4lde_smina_ds": round(dist_4lde[idx_w], 3),
            })
        (args.out_dir / "wiki26_quantum_cd_and_smina_reference.json").write_text(
            json.dumps(wiki_ref_rows, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        print("[CPU-Prep] Running official PNAS Nexus (2025) JANUS-NonStereo & JANUS-Stereo across Suites 3B & 3C...", flush=True)
        cpu_res: dict[str, Any] = {"suite3b": {}, "suite3c": {}}
        n_analog = 120
        for stereo_flag, m_tag in ((False, "JANUS_NonStereo"), (True, "JANUS_Stereo")):
            janus = OfficialPNASJanusAdapter(args.stereogen_root, stereo=stereo_flag)
            cpu_res["suite3b"][m_tag] = run_suite3b_tasks_for_runner(
                m_tag,
                lambda ofn, bud, bs, sd, init_sc, ban_2d, _j=janus: _j.run_optimization(ofn, seed_pool, bud, bs, sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d),
                oracle_suite,
                seed_pool,
                seeds=[101, 202, 303],
                smoke=False,
            )
            c3_cases = {}
            for case in WIKI_CLINICAL_EUTOMER_PANEL:
                per_sd = []
                for sd in [101, 202, 303]:
                    analogs = janus.sample_scaffold_analogs(case["eutomer_core_smiles"], n_analog, seed=sd)
                    per_sd.append(evaluate_clinical_eutomer_candidates(case, analogs, oracle_suite if sd == 101 else None))
                keys = [k for k in per_sd[0] if isinstance(per_sd[0][k], (int, float))]
                c3_cases[case["id"]] = {k: round(float(np.mean([x.get(k, 0.0) for x in per_sd if k in x])), 3) for k in keys}
            cpu_res["suite3c"][m_tag] = c3_cases

        with open(cache_dir / "warm_oracle_caches.pkl", "wb") as f:
            pickle.dump({"smina": oracle_suite.smina_cache, "cd": oracle_suite.cd_cache}, f)
        (args.out_dir / "module3_cpu_janus_results.json").write_text(
            json.dumps(cpu_res, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[CPU-Prep DONE] Finished in {time.time()-t_start_all:.1f}s", flush=True)
        return

    # ==========================================================================
    # PHASE `h100-smoke` / `h100-full`
    # ==========================================================================
    warm_p = cache_dir / "warm_oracle_caches.pkl"
    if warm_p.is_file():
        try:
            wc = pickle.load(open(warm_p, "rb"))
            oracle_suite.cd_cache.update(wc.get("cd", {}))
            oracle_suite.smina_cache.update(wc.get("smina", {}))
            print(f"[OracleCache] Loaded {len(oracle_suite.cd_cache)} CD + {len(oracle_suite.smina_cache)} smina cached scores", flush=True)
        except Exception:
            pass

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype = get_amp_dtype(device, True)

    primary_sel = select_single_primary_model(args.mod2_dir / "module2_backbone_ablation_report.json", args.force_primary)
    primary_arch = primary_sel["selected_arch"]
    print(f"[Module3] Selected SINGLE Primary Model: {primary_arch} | {primary_sel['reason']}", flush=True)

    report: dict[str, Any] = {
        "phase": args.phase,
        "selected_single_primary_model": primary_sel,
        "theoretical_reflection_verification": verify_reflection_symmetry_properties(),
        "suite3a_enantiomeric_distribution_vs_3d_models": {},
        "suite3b_pnas_nexus_2025_stereogeneration": {},
        "suite3c_wikipedia_enantiopure_clinical_panel": {},
    }
    rep_out_p = args.out_dir / ("module3_smoke_report.json" if smoke else "module3_full_report.json")
    if args.fresh_clean_eval and rep_out_p.is_file():
        bak_p = rep_out_p.with_name("module3_full_report_pre_audit_bak.json")
        if not bak_p.is_file():
            rep_out_p.replace(bak_p)
        else:
            rep_out_p.unlink()
        print("[Module3-CleanEval] Backed up old report and starting fresh clean evaluation from cached .pt checkpoints", flush=True)
    elif not smoke and rep_out_p.is_file():
        try:
            prev_rep = json.loads(rep_out_p.read_text(encoding="utf-8"))
            for sec_k in (
                "suite3a_enantiomeric_distribution_vs_3d_models",
                "suite3b_pnas_nexus_2025_stereogeneration",
                "suite3c_wikipedia_enantiopure_clinical_panel",
            ):
                if isinstance(prev_rep.get(sec_k), dict):
                    report[sec_k].update(prev_rep[sec_k])
            print(
                f"[Module3-Resume] Loaded existing checkpoint report: "
                f"3A={list(report['suite3a_enantiomeric_distribution_vs_3d_models'].keys())} | "
                f"3B={list(report['suite3b_pnas_nexus_2025_stereogeneration'].keys())}",
                flush=True,
            )
        except Exception as exc:
            print(f"[Module3-Resume] Warning: could not parse existing report ({exc})", flush=True)

    def _save():
        tmp = rep_out_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(rep_out_p)
        try:
            tmp_w = warm_p.with_suffix(".tmp")
            with open(tmp_w, "wb") as fw:
                pickle.dump({"smina": oracle_suite.smina_cache, "cd": oracle_suite.cd_cache}, fw)
            tmp_w.replace(warm_p)
        except Exception:
            pass

    codec = ChiralNPECodec(args.token_prefix)
    free_val_table = precompute_motif_atom_free_valence(codec)

    safe_data = args.mol_root / "safe_data"
    safe_exp = args.mol_root / "safe_exp"
    ext_dir = args.mol_root / "ext_models"
    ported_vocab_json = json.loads((safe_data / "vocab_3k.json").read_text(encoding="utf-8"))
    ported_meta = extract_template_port_metadata(ported_vocab_json)
    bk_counts, tot_ports, _, ported_static_feats = precompute_vocab_port_vectors(ported_meta)
    ported_vmap = {x["template_smiles"]: int(x["id"]) for x in ported_vocab_json}
    rings_set = set((safe_exp / "config" / "trained-token.ring").read_text(encoding="utf-8").splitlines()[:300])
    raw_merges = [json.loads(ln) for ln in (safe_exp / "config" / "merges.jsonl").read_text(encoding="utf-8").splitlines()[:2663]]
    merge_freqs = {rule: int(freq) for _, rule, freq, _ in raw_merges}

    sc01_vp = HERE / "sc01_vocab_3k.json"
    port_remap = None
    if sc01_vp.is_file():
        sc01_vj = json.loads(sc01_vp.read_text(encoding="utf-8"))
        cand_map = [ported_vmap[x["template_smiles"]] for x in sc01_vj]
        if any(i != cand_map[i] for i in range(len(cand_map))):
            port_remap = cand_map

    # Preload M4-Stage2 PortPointerAssembler (permutation-equivariant port matcher)
    ck4_1 = torch.load(safe_data / "model1_best.pt", map_location=device, weights_only=True)
    p4_1 = MODEL_PRESETS[ck4_1["preset"]]
    m4_s1_f = MaskedSetDiffusion(len(ported_vocab_json), p4_1["m1_d"], p4_1["m1_heads"], p4_1["m1_layers"], static_frag_feats=ported_static_feats).to(device)
    m4_s1_f.load_state_dict(ck4_1["state_dict"]); m4_s1_f.eval()
    ck4_2 = torch.load(safe_data / "model2_best.pt", map_location=device, weights_only=True)
    p4_2 = MODEL_PRESETS[ck4_2["preset"]]
    m4_s2_f = PortPointerAssembler(len(ported_vocab_json), p4_2["m2_d"], p4_2["m2_layers"], p4_2["m2_heads"]).to(device)
    m4_s2_f.load_state_dict(ck4_2["state_dict"]); m4_s2_f.eval()

    # ==========================================================================
    # 1. SUITE 3A: Enantiomeric Distribution Learning vs. 3D Models (`70:30` & `100:0`)
    # ==========================================================================
    ep_3a = 3 if smoke else 75
    ep_m4_3a = 4 if smoke else 65
    bs_3a = 64
    n_gen_3a = 80 if smoke else 500
    steps_3d = 25 if smoke else 80
    steps_npe = 20 if smoke else 45

    for ds_name, ds_bundle in s3a_data.items():
        tr_3a = ds_bundle["train"]
        va_3a = ds_bundle["val"]
        tar_r = float(ds_bundle["target_r_pct"])
        tar_ee = float(ds_bundle["target_ee_pct"])
        xm3, em3, sm3, lens_all_3a, lens_h_3a = compute_3d_dataset_marginals(tr_3a)
        ck3a_dir = args.out_dir / "ckpt_3a" / ds_name
        ck3a_dir.mkdir(parents=True, exist_ok=True)
        shared_3d_ck = ck3a_dir / "shared_3d_flow.pt"

        if not smoke and ds_name in report["suite3a_enantiomeric_distribution_vs_3d_models"]:
            if ds_name == "cmcds_imb_70_30":
                midi_e3 = MiDi3DGraphDiffusion(xm3, em3, d_h=192, d_e=48, n_layers=6, enable_se3_cross=False).to(device)
                midi_se3 = MiDi3DGraphDiffusion(xm3, em3, d_h=192, d_e=48, n_layers=6, enable_se3_cross=True).to(device)
                chidfm_m = ChiDFMAtomFlowModel(xm3, em3, sm3, d_h=192, d_e=48, n_layers=6).to(device)
                if shared_3d_ck.is_file():
                    sck = torch.load(shared_3d_ck, map_location=device, weights_only=True)
                    midi_e3.load_state_dict(sck["midi_e3"]); midi_e3.eval()
                    midi_se3.load_state_dict(sck["midi_se3"]); midi_se3.eval()
                    chidfm_m.load_state_dict(sck["chidfm"]); chidfm_m.eval()
                    print("[Suite3A-Resume] Loaded cached shared 3D/ChiDFM checkpoints in 0.1s", flush=True)
                else:
                    print("[Suite3A-Resume] Rebuilding shared 3D/ChiDFM models for Suite 3B/3C...", flush=True)
                    train_midi_3d(midi_e3, tr_3a, epochs=ep_3a, batch_size=bs_3a, lr=5e-4, device=device)
                    train_midi_3d(midi_se3, tr_3a, epochs=ep_3a, batch_size=bs_3a, lr=5e-4, device=device)
                    train_chidfm(chidfm_m, tr_3a, epochs=ep_3a, batch_size=bs_3a, lr=5e-4, device=device)
                    torch.save({"midi_e3": midi_e3.state_dict(), "midi_se3": midi_se3.state_dict(), "chidfm": chidfm_m.state_dict()}, shared_3d_ck)
                shared_e3_midi = midi_e3
                shared_se3_midi = midi_se3
                shared_chidfm = chidfm_m
                shared_lens_h = lens_h_3a
            print(f"[Suite3A-Resume] Skipping completed Suite 3A dataset {ds_name}", flush=True)
            continue

        print(f"\n[Suite3A | {ds_name}] Preparing 3D & Chiral baselines on {len(tr_3a)} mols (target R={tar_r}%, ee=+{tar_ee}%)...", flush=True)
        all_3a_ck = ck3a_dir / "all_3a_models.pt"
        edm_m = E3EDM3DDiffusion(d_h=192, n_layers=6).to(device)
        midi_e3 = MiDi3DGraphDiffusion(xm3, em3, d_h=192, d_e=48, n_layers=6, enable_se3_cross=False).to(device)
        midi_se3 = MiDi3DGraphDiffusion(xm3, em3, d_h=192, d_e=48, n_layers=6, enable_se3_cross=True).to(device)
        chidfm_m = ChiDFMAtomFlowModel(xm3, em3, sm3, d_h=192, d_e=48, n_layers=6).to(device)
        defog_m = ChiDFMAtomFlowModel(xm3, em3, np.asarray([1.0, 1e-9, 1e-9]), d_h=192, d_e=48, n_layers=6).to(device)

        if not smoke and all_3a_ck.is_file():
            ack = torch.load(all_3a_ck, map_location=device, weights_only=True)
            edm_m.load_state_dict(ack["edm"]); edm_m.eval()
            midi_e3.load_state_dict(ack["midi_e3"]); midi_e3.eval()
            midi_se3.load_state_dict(ack["midi_se3"]); midi_se3.eval()
            chidfm_m.load_state_dict(ack["chidfm"]); chidfm_m.eval()
            defog_m.load_state_dict(ack["defog"]); defog_m.eval()
            tr_edm_info = ack.get("tr_edm_info", {"cached": True})
            tr_me3_info = ack.get("tr_me3_info", {"cached": True})
            tr_mse3_info = ack.get("tr_mse3_info", {"cached": True})
            tr_chi_info = ack.get("tr_chi_info", {"cached": True})
            tr_defog_info = ack.get("tr_defog_info", {"cached": True})
            print(f"[Suite3A | {ds_name}] Loaded all 5 cached 3D/Flow checkpoints in 0.1s", flush=True)
        else:
            tr_edm_info = train_e3_edm(edm_m, tr_3a, epochs=ep_3a, batch_size=bs_3a, lr=5e-4, device=device)
            if not smoke and shared_3d_ck.is_file():
                sck = torch.load(shared_3d_ck, map_location=device, weights_only=True)
                midi_e3.load_state_dict(sck["midi_e3"]); midi_e3.eval()
                midi_se3.load_state_dict(sck["midi_se3"]); midi_se3.eval()
                chidfm_m.load_state_dict(sck["chidfm"]); chidfm_m.eval()
                tr_me3_info = {"cached_from_shared": True}
                tr_mse3_info = {"cached_from_shared": True}
                tr_chi_info = {"cached_from_shared": True}
                print(f"[Suite3A | {ds_name}] Reused cached MiDi-E3 / MiDi-SE3 / ChiDFM from shared_3d_flow.pt", flush=True)
            else:
                tr_me3_info = train_midi_3d(midi_e3, tr_3a, epochs=ep_3a, batch_size=bs_3a, lr=5e-4, device=device)
                tr_mse3_info = train_midi_3d(midi_se3, tr_3a, epochs=ep_3a, batch_size=bs_3a, lr=5e-4, device=device)
                tr_chi_info = train_chidfm(chidfm_m, tr_3a, epochs=ep_3a, batch_size=bs_3a, lr=5e-4, device=device)
            tr_3a_achiral = [{**r, "cip_ids": np.zeros_like(r["cip_ids"])} for r in tr_3a]
            tr_defog_info = train_chidfm(defog_m, tr_3a_achiral, epochs=ep_3a, batch_size=bs_3a, lr=5e-4, device=device)
            if not smoke:
                torch.save({
                    "edm": edm_m.state_dict(), "midi_e3": midi_e3.state_dict(), "midi_se3": midi_se3.state_dict(),
                    "chidfm": chidfm_m.state_dict(), "defog": defog_m.state_dict(),
                    "tr_edm_info": tr_edm_info, "tr_me3_info": tr_me3_info, "tr_mse3_info": tr_mse3_info,
                    "tr_chi_info": tr_chi_info, "tr_defog_info": tr_defog_info,
                }, all_3a_ck)

        # Prepare NPE records (`x`, `edges`) for `Orig-NPE Graph DiT (M1)` and `Ours M2` (`Chiral-NPE Graph DiT`)
        npe_tr = [{"x": r["x"], "edges": r["chiral_edges"]} for r in tr_3a]
        npe_va = [{"x": r["x"], "edges": r["chiral_edges"]} for r in va_3a]
        xmo, emo, pmo, smo, _, _ = compute_marginals_and_static_feats(npe_tr, codec, free_val_table, orig_npe_mode=True)
        xmc, emc, pmc, smc, _c_sfeats, emp_lc_3a = compute_marginals_and_static_feats(npe_tr, codec, free_val_table, orig_npe_mode=False)
        if not emp_lc_3a:
            emp_lc_3a = [max(2, len(r["x"])) for r in npe_tr]
        d_orig_3a = ChiralFactorizedMarginalDiffusion(xmo, emo, pmo, smo, timesteps=500).to(device)
        d_chir_3a = ChiralFactorizedMarginalDiffusion(xmc, emc, pmc, smc, timesteps=500).to(device)

        ck3a_dir = args.out_dir / "ckpt_3a" / ds_name
        if smoke and ck3a_dir.exists():
            import shutil as _sh
            _sh.rmtree(ck3a_dir, ignore_errors=True)

        m1_3a = ChiralGraphDiTSingleStage(enable_slot_head=False).to(device)
        train_or_load_graph_dit("3A-M1-OrigNPE", m1_3a, d_orig_3a, npe_tr, npe_va, ck3a_dir / "orig_npe.pt", ep_3a, bs_3a, 5e-4, device, amp_enabled, amp_dtype, orig_npe_mode=True)

        m2_3a = ChiralGraphDiTSingleStage(enable_slot_head=True).to(device)
        train_or_load_graph_dit("3A-M2-ChiralNPE", m2_3a, d_chir_3a, npe_tr, npe_va, ck3a_dir / "m2_chiral_npe.pt", ep_3a, bs_3a, 5e-4, device, amp_enabled, amp_dtype, orig_npe_mode=False)

        # Train `Ours M4` (`Port-NPE + Two-Stage`) Stage-1 set diffusion from scratch on exact `tr_3a` ported motif sets!
        def _remap_ptids(arr):
            if port_remap is None:
                return np.asarray(arr, dtype=np.uint16)
            return np.asarray([port_remap[int(t)] for t in arr], dtype=np.uint16)

        port_tr_3a = [{"x": _remap_ptids(r["port_tids"])} for r in tr_3a if len(r["port_tids"]) >= 2]
        port_va_3a = [{"x": _remap_ptids(r["port_tids"])} for r in va_3a if len(r["port_tids"]) >= 2]
        emp_lp_3a = [len(r["x"]) for r in port_tr_3a if 2 <= len(r["x"]) <= 22] or [6, 8, 10]
        m4_s1_3a = MaskedSetDiffusion(len(ported_vocab_json), p4_1["m1_d"], p4_1["m1_heads"], p4_1["m1_layers"], static_frag_feats=ported_static_feats).to(device)
        train_or_load_m3_stage1(m4_s1_3a, port_tr_3a, port_va_3a, ck3a_dir / "m4_port_s1.pt", ep_m4_3a, bs_3a, 5e-4, device, amp_enabled, amp_dtype)

        if ds_name == "cmcds_imb_70_30":
            torch.save({"midi_e3": midi_e3.state_dict(), "midi_se3": midi_se3.state_dict(), "chidfm": chidfm_m.state_dict()}, ck3a_dir / "shared_3d_flow.pt")
            shared_e3_midi = midi_e3
            shared_se3_midi = midi_se3
            shared_chidfm = chidfm_m
            shared_lens_h = lens_h_3a

        ds_eval_rows: dict[str, list[dict[str, float]]] = {
            k: [] for k in (
                "E3_EDM_3D",
                "E3_MiDi_2D3D",
                "SE3_Chiral_MiDi_2D3D",
                "ChiDFM_AtomFlow",
                "DeFoG_AchiralFlow",
                "Orig_NPE_GraphDiT_M1",
                "Ours_M2_ChiralNPE_GraphDiT",
                "Ours_M4_PortNPE_TwoStage",
            )
        }
        for sd in seeds:
            rng_s = random.Random(sd)
            torch.manual_seed(sd)
            np.random.seed(sd)
            la = [rng_s.choice(lens_all_3a) for _ in range(n_gen_3a)]
            lh = [rng_s.choice(lens_h_3a) for _ in range(n_gen_3a)]
            lc = [rng_s.choice(emp_lc_3a) for _ in range(n_gen_3a)]
            lp = [rng_s.choice(emp_lp_3a) for _ in range(n_gen_3a)]

            for m_key in ("E3_EDM_3D", "E3_MiDi_2D3D", "SE3_Chiral_MiDi_2D3D", "ChiDFM_AtomFlow", "DeFoG_AchiralFlow"):
                t0 = time.time()
                cands_m = []
                for st in range(0, n_gen_3a, 128):
                    sub_fn_l = la[st : st + 128] if m_key == "E3_EDM_3D" else lh[st : st + 128]
                    if m_key == "E3_EDM_3D":
                        cands_m.extend(edm_m.sample_batch(sub_fn_l, device, sample_steps=steps_3d))
                    elif m_key == "E3_MiDi_2D3D":
                        cands_m.extend(midi_e3.sample_batch(sub_fn_l, device, sample_steps=steps_3d))
                    elif m_key == "SE3_Chiral_MiDi_2D3D":
                        cands_m.extend(midi_se3.sample_batch(sub_fn_l, device, sample_steps=steps_3d))
                    elif m_key == "ChiDFM_AtomFlow":
                        cands_m.extend(chidfm_m.sample_batch(sub_fn_l, device, sample_steps=(20 if smoke else 50)))
                    else:
                        cands_m.extend(defog_m.sample_batch(sub_fn_l, device, sample_steps=(20 if smoke else 50)))
                ds_eval_rows[m_key].append(score_enantiomeric_distribution(cands_m, tar_r, tar_ee, time.time() - t0))

            # Orig-NPE Graph DiT (`M1`, exact `graphbpe.py` `(0, 0)` edge slots without post-hoc internal tag stripping)
            t0 = time.time()
            _, vg_o = sample_chiral_graphdit_batch(d_orig_3a, lc, codec.node_atom_counts, free_val_table, device, sample_steps=steps_npe, amp_enabled=amp_enabled, amp_dtype=amp_dtype, single_stage_model=m1_3a)
            dt_o = time.time() - t0
            cands_o = []
            for nt, ed in vg_o:
                ed_c = [(i, j, (1 if bt in (3, 4) else bt), pi, pj, 0, 0) for (i, j, bt, pi, pj, _si, _sj) in ed]
                siso_o, _s2d, is_st = codec.decode_to_tuple(nt, ed_c)
                cands_o.append((siso_o, is_st))
            ds_eval_rows["Orig_NPE_GraphDiT_M1"].append(score_enantiomeric_distribution(cands_o, tar_r, tar_ee, dt_o))

            # Ours `M2` (`Chiral-NPE + Single-Stage Graph DiT`)
            t0 = time.time()
            _, vg_c = sample_chiral_graphdit_batch(d_chir_3a, lc, codec.node_atom_counts, free_val_table, device, sample_steps=steps_npe, amp_enabled=amp_enabled, amp_dtype=amp_dtype, single_stage_model=m2_3a)
            dt_c = time.time() - t0
            cands_c = []
            for nt, ed in vg_c:
                siso, _, is_st = codec.decode_to_tuple(nt, ed)
                cands_c.append((siso, is_st))
            ds_eval_rows["Ours_M2_ChiralNPE_GraphDiT"].append(score_enantiomeric_distribution(cands_c, tar_r, tar_ee, dt_c))

            # Ours `M4` (`Port-NPE + Two-Stage Bijective Port Pointer`)
            t0 = time.time()
            specs_m4 = [(int(L_i), []) for L_i in lp]
            fs_m4 = batched_sample_fragment_sets(m4_s1_3a, specs_m4, bk_counts, tot_ports, rng_s, device, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
            vi_m4 = [i for i, b in enumerate(fs_m4) if b is not None]
            dec_m4_sub = batched_plusplus_decode(m4_s2_f, [fs_m4[i] for i in vi_m4], ported_meta, rng_s, device, temperature=0.18, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
            dt_m4 = time.time() - t0
            dec_m4_all: list[str | None] = [None] * n_gen_3a
            for io, sv in zip(vi_m4, dec_m4_sub):
                dec_m4_all[io] = sv
            cands_m4 = []
            for s_sf in dec_m4_all:
                mm = Chem.MolFromSmiles(s_sf) if s_sf else None
                if mm is None:
                    cands_m4.append((None, False))
                else:
                    siso = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=True)
                    cands_m4.append((siso, "." not in siso))
            ds_eval_rows["Ours_M4_PortNPE_TwoStage"].append(score_enantiomeric_distribution(cands_m4, tar_r, tar_ee, dt_m4))

        agg_3a = {}
        for mk, s_list in ds_eval_rows.items():
            agg_3a[mk] = {k: round(float(np.mean([x[k] for x in s_list])), 2) for k in s_list[0]}
            agg_3a[mk]["ee_std"] = round(float(np.std([x["ee_pct"] for x in s_list])), 2)
            print(f"  [Suite3A | {ds_name} | {mk}] valid={agg_3a[mk]['strict_valid_pct']}% | R%={agg_3a[mk]['r_fraction_pct']}% | ee={agg_3a[mk]['ee_pct']}% (|d_ee|={agg_3a[mk]['abs_ee_error_pct']}%) | {agg_3a[mk]['molecules_per_sec']} mol/s", flush=True)
        report["suite3a_enantiomeric_distribution_vs_3d_models"][ds_name] = {
            "target_r_pct": tar_r,
            "target_ee_pct": tar_ee,
            "training_info": {"E3_EDM": tr_edm_info, "E3_MiDi": tr_me3_info, "SE3_Chiral_MiDi": tr_mse3_info, "ChiDFM": tr_chi_info, "DeFoG": tr_defog_info},
            "models": agg_3a,
        }
        _save()

    # ==========================================================================
    # 2. Load Full ChEMBL-35 Trained Checkpoints (`M1`, `M2`, AND `M4` + External Baselines)
    # ==========================================================================
    mod2_cache_p = args.mod2_dir / "cache" / "chiral_npe_aligned_splits_v1.pkl.gz"
    if mod2_cache_p.is_file():
        with gzip.open(mod2_cache_p, "rb") as gz:
            m2_splits = pickle.load(gz)
        m2_tr_sub = m2_splits["train"][: (4000 if smoke else 120000)]
    else:
        m2_tr_sub = [{"x": r["x"], "edges": r["chiral_edges"], "port_tids": r["port_tids"]} for r in s3a_data["cmcds_imb_70_30"]["train"]]

    xmo_f, emo_f, pmo_f, smo_f, _, _ = compute_marginals_and_static_feats(m2_tr_sub, codec, free_val_table, orig_npe_mode=True)
    xmc_f, emc_f, pmc_f, smc_f, _c_sf_f, emp_lc_f = compute_marginals_and_static_feats(m2_tr_sub, codec, free_val_table, orig_npe_mode=False)
    emp_lp_f = [len(r["port_tids"]) for r in m2_tr_sub[:20000] if "port_tids" in r and 2 <= len(r["port_tids"]) <= 24] or [8, 10, 12]
    diff_orig_f = ChiralFactorizedMarginalDiffusion(xmo_f, emo_f, pmo_f, smo_f, timesteps=500).to(device)
    diff_chir_f = ChiralFactorizedMarginalDiffusion(xmc_f, emc_f, pmc_f, smc_f, timesteps=500).to(device)

    mod2_ck = args.mod2_dir / "checkpoints"
    m1_full = ChiralGraphDiTSingleStage(enable_slot_head=False).to(device)
    if (mod2_ck / "m1_orig_graphdit_best.pt").is_file():
        m1_full.load_state_dict(torch.load(mod2_ck / "m1_orig_graphdit_best.pt", map_location=device, weights_only=True)["state_dict"])
    m1_full.eval()
    orig_npe_adapter = UnifiedNPEModelAdapter("M1", codec, free_val_table, emp_lc_f, device, amp_enabled, amp_dtype, diff=diff_orig_f, single_model=m1_full)

    m2_full = ChiralGraphDiTSingleStage(enable_slot_head=True).to(device)
    if (mod2_ck / "m2_chiral_graphdit_best.pt").is_file():
        m2_full.load_state_dict(torch.load(mod2_ck / "m2_chiral_graphdit_best.pt", map_location=device, weights_only=True)["state_dict"])
    m2_full.eval()
    ours_m2_adapter = UnifiedNPEModelAdapter("M2", codec, free_val_table, emp_lc_f, device, amp_enabled, amp_dtype, diff=diff_chir_f, single_model=m2_full)

    ours_m4_adapter = UnifiedNPEModelAdapter(
        "M4", codec, free_val_table, emp_lc_f, device, amp_enabled, amp_dtype,
        m4_s1=m4_s1_f, m4_s2=m4_s2_f, ported_meta=ported_meta, bk_counts=bk_counts,
        tot_ports=tot_ports, emp_lens_port=emp_lp_f, rings_set=rings_set, merge_freqs=merge_freqs, ported_vmap=ported_vmap,
    )

    # Load External Foundation & PNAS Nexus (2025) Baselines
    genmol_p = str(ext_dir / "GenMol" / "src")
    if genmol_p not in sys.path:
        sys.path.insert(0, genmol_p)
    gm_bundle = GenMolV2Bundle(ext_dir, device=device)
    sg_bundle = SafeGPT3DBundle(ext_dir, device=device)
    patch_fast_safegpt_bundle(sg_bundle)

    dd_root = args.ext_lit_dir / "DemoDiff"
    dd_down = dd_root / "downstream"
    dd_engine, _dd_meta, dd_submols = init_demodiff_engine(dd_root, device=device, sample_steps=(20 if smoke else 40))

    reinv_nonstereo = OfficialPNASReinventAdapter(args.stereogen_root, stereo=False, device=device)
    reinv_stereo = OfficialPNASReinventAdapter(args.stereogen_root, stereo=True, device=device)

    # Run JANUS-NonStereo & JANUS-Stereo inline under identical oracle budget & smina settings for 100% fairness
    for sf_flag, j_tag in ((False, "JANUS_NonStereo"), (True, "JANUS_Stereo")):
        if not smoke and j_tag in report["suite3b_pnas_nexus_2025_stereogeneration"]:
            print(f"  [Suite3B | {j_tag}] skipped (already in checkpoint)", flush=True)
            continue
        j_ad = OfficialPNASJanusAdapter(args.stereogen_root, stereo=sf_flag)
        report["suite3b_pnas_nexus_2025_stereogeneration"][j_tag] = run_suite3b_tasks_for_runner(
            j_tag,
            lambda ofn, bud, bs, sd, init_sc, ban_2d, _j=j_ad: _j.run_optimization(ofn, seed_pool, bud, bs, sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d),
            oracle_suite, seed_pool, seeds, smoke,
        )
        _save()

    def _filter_non_seed(smis_raw: list[str | None], ban_2d: set[str], seen_set: set[str], need_n: int, achiral_strip: bool = False) -> list[str | None]:
        out_f: list[str | None] = []
        backup_f: list[str] = []
        for s_item in smis_raw:
            mm = Chem.MolFromSmiles(s_item) if s_item else None
            if mm is None:
                continue
            s2d = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=False)
            if "." in s2d or s2d in ban_2d:
                continue
            s_can = s2d if achiral_strip else Chem.MolToSmiles(mm, canonical=True, isomericSmiles=True)
            backup_f.append(s_can)
            if s_can not in seen_set:
                seen_set.add(s_can)
                out_f.append(s_can)
                if len(out_f) >= need_n:
                    return out_f
        while len(out_f) < need_n:
            out_f.append(backup_f[len(out_f) % len(backup_f)] if backup_f else None)
        return out_f

    # Helper goal-directed optimization wrappers for `NV-GenMol-v2`, `SAFE-GPT`, `DemoDiff-0.7B`, `SE(3)-Chiral-MiDi`, `ChiDFM`
    # (Round-0 `init_sc` is used ONLY as initial elite context and NEVER recorded into `ev`, guaranteeing 0% seed leakage!)
    def _run_genmol_opt(ofn, bud, bs, sd, init_sc, ban_2d):
        rng = random.Random(sd)
        parent = [
            (Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True, isomericSmiles=False), float(sc))
            for s, sc in init_sc if s and Chem.MolFromSmiles(s) is not None
        ]
        ev: list[tuple[str, float]] = []
        seen = {s for s, _ in parent}
        while len(ev) < bud:
            nb = min(bs, bud - len(ev))
            ranked = sorted([(sc, s) for s, sc in (parent + ev) if s], reverse=True)
            rows = sample_genmol_aligned_round(gm_bundle, ranked, int(nb * 1.5) + 12, rng, seed_val=sd + len(ev))
            smis = _filter_non_seed([r[0] for r in rows], ban_2d, seen, nb, achiral_strip=True)
            for s, sc in zip(smis, ofn(smis)):
                ev.append((s or "", float(sc)))
        return ev[:bud]

    def _run_safegpt_opt(ofn, bud, bs, sd, init_sc, ban_2d):
        rng = random.Random(sd)
        parent = [(s, float(sc)) for s, sc in init_sc if s]
        ev: list[tuple[str, float]] = []
        seen = {s for s, _ in parent}
        while len(ev) < bud:
            nb = min(bs, bud - len(ev))
            ranked = sorted([(sc, s) for s, sc in (parent + ev) if s], reverse=True)
            rows = sg_bundle.sample_round(ranked, int(nb * 1.5) + 12, rng, seed_val=sd + len(ev))
            smis = _filter_non_seed([r[0] for r in rows], ban_2d, seen, nb, achiral_strip=False)
            for s, sc in zip(smis, ofn(smis)):
                ev.append((s or "", float(sc)))
        return ev[:bud]

    def _run_demodiff_opt(ofn, bud, bs, sd, init_sc, ban_2d):
        rng = random.Random(sd)
        parent = [
            (Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True, isomericSmiles=False), float(sc))
            for s, sc in init_sc if s and Chem.MolFromSmiles(s) is not None
        ]
        ev: list[tuple[str, float]] = []
        seen = {s for s, _ in parent}
        while len(ev) < bud:
            nb = min(bs, bud - len(ev))
            n_try = int(nb * 1.5) + 10
            valid_ev = sorted([(s, sc) for s, sc in (parent + ev) if s], key=lambda x: x[1], reverse=True)
            elites = [s for s, _sc in valid_ev][:10]
            specs_dd = []
            with demodiff_scope(dd_down):
                torch.manual_seed(sd + len(ev))
                if len(valid_ev) >= 6:
                    s_max = max(sc for _s, sc in valid_ev)
                    s_min = min(sc for _s, sc in valid_ev)
                    denom = max(1e-6, s_max - s_min)
                    norm_ev = [{"smiles_2d": s, "score": (sc - s_min) / denom} for s, sc in valid_ev]
                    pos_pyg = dd_engine.records_to_pyg_list(norm_ev[:8])
                    mid_i = len(norm_ev) // 2
                    med_pyg = dd_engine.records_to_pyg_list(norm_ev[max(1, mid_i - 4) : mid_i + 4])
                    neg_pyg = dd_engine.records_to_pyg_list(norm_ev[-8:])
                else:
                    pos_pyg, med_pyg, neg_pyg = [], [], []
                for _ in range(n_try):
                    anc = []
                    if elites and rng.random() < 0.75:
                        enc_e = dd_engine.encode_cached(rng.choice(elites))
                        if enc_e and enc_e.get("node_types"):
                            anc = [int(rng.choice(enc_e["node_types"]))]
                    specs_dd.append(ConstraintSpec(target_n=rng.randint(5, 11), fixed_nodes=anc))
                raw_dd = dd_engine.generate_batch(specs_dd, pos_pyg, med_pyg, neg_pyg)
            raw_smis = []
            for item in raw_dd:
                s_val = item[0] if isinstance(item, tuple) else item
                mm = Chem.MolFromSmiles(s_val) if s_val else None
                if mm is not None:
                    sc_s = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=True)
                    raw_smis.append(sc_s if "." not in sc_s else max(sc_s.split("."), key=len))
            smis = _filter_non_seed(raw_smis, ban_2d, seen, nb, achiral_strip=False)
            for s, sc in zip(smis, ofn(smis)):
                ev.append((s or "", float(sc)))
        return ev[:bud]

    def _run_3d_or_chidfm_opt(mkind: str, mdl: Any, ofn, bud, bs, sd, init_sc, ban_2d):
        rng = random.Random(sd)
        parent = [(s, float(sc)) for s, sc in init_sc if s]
        ev: list[tuple[str, float]] = []
        seen = {s for s, _ in parent}
        while len(ev) < bud:
            nb = min(bs, bud - len(ev))
            n_try = int(nb * 1.6) + 12
            elites = [s for s, _sc in sorted(parent + ev, key=lambda x: x[1], reverse=True) if s][:8]
            if elites and rng.random() < 0.70:
                raw_s = sample_3d_or_chidfm_scaffold_analogs(mkind, mdl, rng.choice(elites), n_try, device, seed=sd + len(ev))
            else:
                lh_b = [rng.choice(shared_lens_h) for _ in range(n_try)]
                raw_s = [s for s, _is_st in mdl.sample_batch(lh_b, device, sample_steps=(20 if smoke else 50)) if s]
            smis = _filter_non_seed(raw_s, ban_2d, seen, nb, achiral_strip=False)
            for s, sc in zip(smis, ofn(smis)):
                ev.append((s or "", float(sc)))
        return ev[:bud]

    # ==========================================================================
    # 3. SUITE 3B: Official PNAS Nexus (2025) 7-Task Benchmark Execution
    # ==========================================================================
    print("\n================ SUITE 3B: PNAS NEXUS (2025) STEREOGENERATION 7-TASK BENCHMARK ================", flush=True)
    gpu_runners_3b = [
        ("REINVENT_NonStereo", lambda ofn, bud, bs, sd, init_sc, ban_2d: reinv_nonstereo.run_optimization(ofn, bud, bs, seed=sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d)),
        ("REINVENT_Stereo", lambda ofn, bud, bs, sd, init_sc, ban_2d: reinv_stereo.run_optimization(ofn, bud, bs, seed=sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d)),
        ("SE3_Chiral_MiDi_3D", lambda ofn, bud, bs, sd, init_sc, ban_2d: _run_3d_or_chidfm_opt("se3_chiral_midi", shared_se3_midi, ofn, bud, bs, sd, init_sc, ban_2d)),
        ("ChiDFM_AtomFlow", lambda ofn, bud, bs, sd, init_sc, ban_2d: _run_3d_or_chidfm_opt("chidfm", shared_chidfm, ofn, bud, bs, sd, init_sc, ban_2d)),
        ("SAFE_GPT_87M", _run_safegpt_opt),
        ("NV_GenMol_v2_89M", _run_genmol_opt),
        ("DemoDiff_07B_740M", _run_demodiff_opt),
        ("Orig_NPE_GraphDiT_M1_15M", lambda ofn, bud, bs, sd, init_sc, ban_2d: orig_npe_adapter.run_optimization(ofn, seed_pool, bud, bs, sample_steps=(18 if smoke else 40), seed=sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d)),
        ("Ours_M2_ChiralNPE_GraphDiT_15M", lambda ofn, bud, bs, sd, init_sc, ban_2d: ours_m2_adapter.run_optimization(ofn, seed_pool, bud, bs, sample_steps=(18 if smoke else 40), seed=sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d)),
        ("Ours_M4_PortNPE_TwoStage_15M", lambda ofn, bud, bs, sd, init_sc, ban_2d: ours_m4_adapter.run_optimization(ofn, seed_pool, bud, bs, sample_steps=(18 if smoke else 40), seed=sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d)),
    ]
    for m_label, r_fn in gpu_runners_3b:
        if not smoke and m_label in report["suite3b_pnas_nexus_2025_stereogeneration"]:
            print(f"  [Suite3B | {m_label}] skipped (already in checkpoint)", flush=True)
            continue
        report["suite3b_pnas_nexus_2025_stereogeneration"][m_label] = run_suite3b_tasks_for_runner(
            m_label, r_fn, oracle_suite, seed_pool, seeds, smoke
        )
        _save()

    # ==========================================================================
    # 4. SUITE 3C: Wikipedia `Enantiopure_drug` 6-Case Clinical Eutomer & Distomer Avoidance Panel
    # ==========================================================================
    print("\n================ SUITE 3C: WIKIPEDIA ENANTIOPURE_DRUG CLINICAL EUTOMER PANEL ================", flush=True)
    n_analog_3c = 32 if smoke else 120

    def _attach_1star_to_core(core_s: str, rng: random.Random) -> list[str]:
        mc = Chem.MolFromSmiles(core_s)
        if mc is None:
            return [core_s]
        try:
            pts = list(sg_bundle.sf.utils.list_individual_attach_points(mc, depth=3))
            pts_clean = [re.sub(r"\[\*\]", "[1*]", p) for p in pts if p]
            if pts_clean:
                return pts_clean
        except Exception:
            pass
        out_p = []
        for a in mc.GetAtoms():
            if a.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED and a.GetTotalNumHs() > 0:
                rw = Chem.RWMol(mc)
                d = Chem.Atom(0)
                d.SetIsotope(1)
                di = rw.AddAtom(d)
                rw.AddBond(a.GetIdx(), di, Chem.BondType.SINGLE)
                out_p.append(Chem.MolToSmiles(rw, canonical=True, isomericSmiles=True))
        return out_p or [core_s]

    def _genmol_core_analogs(core_s: str, n_s: int, sd: int) -> tuple[list[str | None], list[str | None]]:
        rng = random.Random(sd)
        ported_variants = _attach_1star_to_core(core_s, rng)
        # 1. SAFE-GPT (`ignore_stereo=False` official SAFE prefix completion)
        sg_prefs = []
        for _ in range(n_s):
            pv = rng.choice(ported_variants)
            pf = sg_bundle._build_prefix_from_frag(pv)
            sg_prefs.append(pf)
        if any(sg_prefs):
            sg_rows = sg_bundle.generate_from_prefixes([p or sg_prefs[0] for p in sg_prefs], seed_val=sd, batch_sz=120, temperature=0.95, max_new_tokens=48)
        else:
            sg_rows = sg_bundle.sample_round([(1.0, core_s)] * 8, n_s, rng, seed_val=sd)
        # 2. NV-GenMol-v2 (official single-fragment BracketSAFE `[MASK]` motif extension)
        gm_rows = []
        per_v = max(1, (n_s + len(ported_variants[:4]) - 1) // len(ported_variants[:4]))
        for idx_v, pv in enumerate(ported_variants[:4]):
            cnt_v = min(per_v, n_s - len(gm_rows))
            if cnt_v <= 0:
                break
            gm_rows.extend(gm_bundle.attach_and_remask_batch([pv], cnt_v, rng, seed_val=sd + idx_v * 13))
        if len(gm_rows) < n_s:
            gm_rows.extend(sample_genmol_aligned_round(gm_bundle, [(1.0, core_s)] * 8, n_s - len(gm_rows), rng, seed_val=sd))
        return [r[0] for r in gm_rows[:n_s]], [r[0] for r in sg_rows[:n_s]]

    def _demodiff_core_analogs(core_s: str, n_s: int, sd: int) -> list[str | None]:
        nids = demodiff_match_ported_anchor_nodes([core_s], dd_engine, dd_submols, dd_down)
        rng = random.Random(sd)
        with demodiff_scope(dd_down):
            torch.manual_seed(sd)
            specs = [ConstraintSpec(target_n=max(len(nids) + 2, len(nids) + rng.randint(2, 4)), fixed_nodes=nids) for _ in range(n_s)]
            raw = dd_engine.generate_batch(specs, [], [], [])
        out = []
        for item in raw[:n_s]:
            sv = item[0] if isinstance(item, tuple) else item
            mm = Chem.MolFromSmiles(sv) if sv else None
            if mm is not None:
                sc_s = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=True)
                out.append(sc_s if "." not in sc_s else None)
            else:
                out.append(None)
        return out

    # Always evaluate JANUS-NonStereo & JANUS-Stereo inline on Suite 3C using exact CIP-verified clinical cores!

    for case in WIKI_CLINICAL_EUTOMER_PANEL:
        cid = case["id"]
        if not smoke and cid in report["suite3c_wikipedia_enantiopure_clinical_panel"].get("Ours_M4_PortNPE_TwoStage_15M", {}):
            print(f"  [Suite3C | {cid}] skipped (already in checkpoint)", flush=True)
            continue
        core_smi = case["eutomer_core_smiles"]
        drug_smi = case["eutomer_drug_smiles"]

        model_gens: dict[str, list[dict[str, float]]] = {}
        for sd in seeds:
            gm_analogs, sg_analogs = _genmol_core_analogs(core_smi, n_analog_3c, sd)
            per_model_smis: dict[str, list[str | None]] = {
                "REINVENT_NonStereo": reinv_nonstereo.sample_scaffold_analogs(core_smi, n_analog_3c, seed=sd),
                "REINVENT_Stereo": reinv_stereo.sample_scaffold_analogs(core_smi, n_analog_3c, seed=sd),
                "E3_MiDi_2D3D": sample_3d_or_chidfm_scaffold_analogs("e3_midi", shared_e3_midi, drug_smi, n_analog_3c, device, seed=sd),
                "SE3_Chiral_MiDi_2D3D": sample_3d_or_chidfm_scaffold_analogs("se3_chiral_midi", shared_se3_midi, drug_smi, n_analog_3c, device, seed=sd),
                "ChiDFM_AtomFlow": sample_3d_or_chidfm_scaffold_analogs("chidfm", shared_chidfm, drug_smi, n_analog_3c, device, seed=sd),
                "SAFE_GPT_87M": sg_analogs,
                "NV_GenMol_v2_89M": gm_analogs,
                "DemoDiff_07B_740M": _demodiff_core_analogs(core_smi, n_analog_3c, sd),
                "Orig_NPE_GraphDiT_M1_15M": orig_npe_adapter.sample_scaffold_analogs(core_smi, drug_smi, n_analog_3c, sample_steps=(18 if smoke else 45), seed=sd),
                "Ours_M2_ChiralNPE_GraphDiT_15M": ours_m2_adapter.sample_scaffold_analogs(core_smi, drug_smi, n_analog_3c, sample_steps=(18 if smoke else 45), seed=sd),
                "Ours_M4_PortNPE_TwoStage_15M": ours_m4_adapter.sample_scaffold_analogs(core_smi, drug_smi, n_analog_3c, sample_steps=(18 if smoke else 45), seed=sd),
            }
            for sf_flag, j_tag in ((False, "JANUS_NonStereo"), (True, "JANUS_Stereo")):
                per_model_smis[j_tag] = OfficialPNASJanusAdapter(args.stereogen_root, stereo=sf_flag).sample_scaffold_analogs(core_smi, n_analog_3c, seed=sd)

            for mk, smi_list in per_model_smis.items():
                # Run 3D `4LDE` enantioselective smina docking on seed 101 so runtime stays fast while exact
                ev_c = evaluate_clinical_eutomer_candidates(case, smi_list, oracle_suite if sd == seeds[0] else None)
                model_gens.setdefault(mk, []).append(ev_c)

        for mk, ev_list in model_gens.items():
            all_k = set().union(*(d.keys() for d in ev_list))
            agg_c = {
                k: round(float(np.mean([d[k] for d in ev_list if k in d])), 3)
                for k in sorted(all_k)
            }
            report["suite3c_wikipedia_enantiopure_clinical_panel"].setdefault(mk, {})[cid] = agg_c

        m2_c = report["suite3c_wikipedia_enantiopure_clinical_panel"]["Ours_M2_ChiralNPE_GraphDiT_15M"][cid]
        m4_c = report["suite3c_wikipedia_enantiopure_clinical_panel"]["Ours_M4_PortNPE_TwoStage_15M"][cid]
        orig_c = report["suite3c_wikipedia_enantiopure_clinical_panel"]["Orig_NPE_GraphDiT_M1_15M"][cid]
        print(
            f"  [Suite3C | {cid}] M4 eut={m4_c['eutomer_retention_pct']}% (ee={m4_c['effective_ee_pct']}%) | "
            f"M2 eut={m2_c['eutomer_retention_pct']}% (ee={m2_c['effective_ee_pct']}%) | "
            f"M1-Orig eut={orig_c['eutomer_retention_pct']}%",
            flush=True,
        )
        _save()

    # Compute macro-average summary across all 6 Wikipedia clinical drug cases per model
    macro_3c: dict[str, Any] = {}
    for mk, by_case in report["suite3c_wikipedia_enantiopure_clinical_panel"].items():
        if not isinstance(by_case, dict) or "macro_average" in mk:
            continue
        case_dicts = [v for k, v in by_case.items() if isinstance(v, dict)]
        if not case_dicts:
            continue
        common_keys = (
            "strict_valid_pct",
            "verbatim_core_copy_pct",
            "scaffold_2d_match_pct",
            "eutomer_retention_pct",
            "unique_novel_eutomer_yield_pct",
            "eutomer_given_2d_pct",
            "effective_distomer_contamination_pct",
            "effective_ee_pct",
            "druglike_eutomer_hit_pct",
            "unique_druglike_eutomer_yield_pct",
        )
        macro_3c[mk] = {k: round(float(np.mean([cd.get(k, 0.0) for cd in case_dicts])), 2) for k in common_keys}
        smina_gaps = [cd["enantioselective_smina_gap_kcal"] for cd in case_dicts if "enantioselective_smina_gap_kcal" in cd]
        if smina_gaps:
            macro_3c[mk]["mean_4lde_enantioselective_smina_gap_kcal"] = round(float(np.mean(smina_gaps)), 3)
    report["suite3c_macro_summary"] = macro_3c
    report["total_elapsed_seconds"] = round(time.time() - t_start_all, 2)
    _save()
    print(f"\n[Module3 DONE] Saved complete report to {rep_out_p} in {time.time()-t_start_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
