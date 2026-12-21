"""Expanded 6-Suite Chirality Benchmark + Symmetric GenMol-Style High-Score Fragment (`+HSF`) Runner.

Merges existing verified `Suites 3A, 3B, 3C` from `module3_full_report.json` (never overwriting the original)
and executes:
  1. `Suite 3B (+HSF)`: `Orig_NPE_GraphDiT_M1_HSF_15M`, `Ours_M2_ChiralNPE_GraphDiT_HSF_15M`,
     and `Ours_M4_Full_PortNPE_TwoStage_HSF_15M` under exact same budgets & zero seed leakage.
  2. `Suite 3C (+HSF)`: Symmetric offline privileged drug-like R-group conditioning for `M1_HSF`, `M2_HSF`, `M4_Full_HSF`.
  3. `Suite 3D`: `StereoAtlas` (*Scientific Data* 2026, ChEMBL37) 4-Target Chiral Activity-Cliff Optimization
     (`FXIa`, `BACE1`, `P2X7R`, `MDM2`) across all 15 models x 3 seeds.
  4. `Suite 3E`: Bioactive Co-Crystal Conformer `SO(3)` 3D Shape & Pharmacophore Scaffold Hopping
     (`4LDE`, `Escitalopram_5I73`, `1SYH`, `Levobupivacaine`) across all 15 models x 3 seeds.
  5. `Suite 3F`: Stereospecific Dual-Chiral-Warhead Fragment Linking & PROTAC Linker Design
     (`VHL-PROTAC`, `Nirmatrelvir/Paxlovid`, `Indinavir`, `Perindopril`) across all 16 models x 3 seeds.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import os
import pickle
import random
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

if not hasattr(np, "_core"):
    import numpy.core as _np_core
    sys.modules.setdefault("numpy._core", _np_core)
    for _sub in ("multiarray", "numeric", "umath", "_multiarray_umath", "fromnumeric", "shape_base"):
        if hasattr(_np_core, _sub):
            sys.modules.setdefault(f"numpy._core.{_sub}", getattr(_np_core, _sub))

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "upstream") not in sys.path:
    sys.path.insert(0, str(HERE / "upstream"))

from chiral_npe_models import (
    ChiralFactorizedMarginalDiffusion,
    ChiralGraphDiTSingleStage,
    precompute_motif_atom_free_valence,
)
from codec_chiral_npe import ChiralNPECodec
from extended_3d_baselines import SafeGPT3DBundle, sample_genmol_aligned_round
from models import (
    MODEL_PRESETS,
    MaskedSetDiffusion,
    PortPointerAssembler,
    extract_template_port_metadata,
    get_amp_dtype,
    precompute_vocab_port_vectors,
)
from models_3d_and_chidfm import (
    ChiDFMAtomFlowModel,
    MiDi3DGraphDiffusion,
    compute_3d_dataset_marginals,
    decode_chidfm_to_smiles,
    decode_midi_2d3d_to_smiles,
    encode_molecule_3d_and_chiral_graph,
    remove_mean_with_mask,
)
from module3_baselines import (
    OfficialPNASJanusAdapter,
    OfficialPNASReinventAdapter,
    UnifiedNPEModelAdapter,
)
from oracles_chiral_benchmarks import (
    WIKI_CLINICAL_EUTOMER_PANEL,
    ParallelChiralOracleSuite,
    evaluate_clinical_eutomer_candidates,
    safe_cpu_workers,
)
from run_demodiff_genmol_benchmark import ConstraintSpec
from run_genmol_tartarus_3d_benchmarks import GenMolV2Bundle
from run_h100_lit2026_external_comparisons import (
    demodiff_match_ported_anchor_nodes,
    demodiff_scope,
    init_demodiff_engine,
    patch_fast_safegpt_bundle,
)
from run_module2_backbone_ablation_h100 import compute_marginals_and_static_feats
from run_module3_3d_and_chiral_benchmarks import (
    build_or_load_suite3a_datasets,
    build_zero_leakage_seed_pool,
    run_suite3b_tasks_for_runner,
    sample_3d_or_chidfm_scaffold_analogs,
    summarize_opt_trajectory,
)
from suites_3def_and_hsf import (
    SUITE3E_BIOACTIVE_3D_TARGETS,
    SUITE3F_DUAL_CHIRAL_LINKING_PANEL,
    ParallelSO3ScaffoldHopSuite,
    StereoAtlasChiralCliffOracle,
    evaluate_dual_warhead_linking_candidates,
    mine_offline_druglike_motifs,
    run_symmetric_hsf_optimization,
    sample_hsf_clinical_scaffold_analogs,
    sample_npe_dual_warhead_linkers,
)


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


@torch.no_grad()
def sample_safe_and_genmol_dual_linkers(
    gm_bundle: GenMolV2Bundle,
    sg_bundle: SafeGPT3DBundle,
    w1_ported: str,
    w2_ported: str,
    n_samples: int,
    seed_val: int,
) -> tuple[list[str | None], list[str | None]]:
    """Official two-fragment `SAFE` / `BracketSAFE` linker completion (`[1*]` on Warhead A, `[2*]` on Warhead B)."""
    rng = random.Random(seed_val)
    w2_2star = w2_ported.replace("[1*]", "[2*]")
    pair_smi = f"{w1_ported}.{w2_2star}"

    # 1. SAFE-GPT (`ignore_stereo=False`)
    try:
        safe_pref = sg_bundle.conv_frag.encoder(pair_smi, allow_empty=True)
        safe_pref = (safe_pref + ".") if safe_pref else ""
    except Exception:
        safe_pref = ""
    if safe_pref:
        sg_rows = sg_bundle.generate_from_prefixes([safe_pref] * n_samples, seed_val=seed_val, batch_sz=120, temperature=0.95, max_new_tokens=36)
    else:
        sg_rows = [(None, None, False)] * n_samples

    # 2. NV-GenMol-v2 (`ignore_stereo=True`, BracketSAFE masked linker generation)
    gm_out: list[str | None] = []
    try:
        bsafe_pref = gm_bundle.conv_frag.encoder(pair_smi, allow_empty=True)
        if bsafe_pref:
            bsafe_dot = bsafe_pref + "."
            tk = gm_bundle.gm.model.tokenizer
            t_ids = tk([bsafe_dot], truncation=True, max_length=96)["input_ids"][0]
            mask_id = tk.mask_token_id
            rows = []
            for _ in range(n_samples):
                n_m = rng.randint(8, 24)
                rows.append((t_ids[:-1] + [mask_id] * n_m + [t_ids[-1]])[:126])
            unm = gm_bundle._unmask_rows(rows, seed_val=seed_val, softmax_temp=1.1, randomness=1.5)
            gm_out = [r[0] for r in unm[:n_samples]]
    except Exception:
        gm_out = []
    if len(gm_out) < n_samples:
        fb = gm_bundle.attach_and_remask_batch([w1_ported, w2_ported], n_samples - len(gm_out), rng, seed_val=seed_val)
        gm_out.extend([r[0] for r in fb])
    return gm_out[:n_samples], [r[0] for r in sg_rows[:n_samples]]


def sample_janus_dual_linkers(janus_ad: OfficialPNASJanusAdapter, w1_ported: str, w2_ported: str, n_samples: int, seed_val: int) -> list[str | None]:
    """Bridge `Warhead A` and `Warhead B` with a mutable carbon spacer and apply local SELFIES insertions in the spacer."""
    rng = random.Random(seed_val)
    rxn = AllChem.ReactionFromSmarts("[*:1]-[1*].[1*]-[*:2]>>[*:1]-C-C-[*:2]")
    m1 = Chem.MolFromSmiles(w1_ported)
    m2 = Chem.MolFromSmiles(w2_ported)
    seed_linked = None
    if m1 is not None and m2 is not None:
        try:
            prods = rxn.RunReactants((m1, m2))
            if prods:
                pm = prods[0][0]
                Chem.SanitizeMol(pm)
                seed_linked = Chem.MolToSmiles(pm, canonical=True, isomericSmiles=janus_ad.stereo)
        except Exception:
            seed_linked = None
    if not seed_linked:
        return [None] * n_samples
    out = []
    for _ in range(n_samples):
        out.append(janus_ad._mutate_selfies(seed_linked, rng, n_edits=rng.randint(1, 3), keep_prefix_ratio=0.25))
    return out


@torch.no_grad()
def sample_3d_or_chidfm_dual_linkers(
    model_kind: str,
    model: Any,
    case_cfg: dict[str, Any],
    n_samples: int,
    device: torch.device,
    seed_val: int,
) -> list[str | None]:
    """Lock the 2D warhead heavy-atom subsets in `reference_linked_smiles` and denoise linker atoms & 3D coords / CIP states."""
    torch.manual_seed(seed_val)
    np.random.seed(seed_val)
    ref_smi = case_cfg["reference_linked_smiles"]
    rec = encode_molecule_3d_and_chiral_graph(ref_smi, max_heavy=44, max_all_atoms=80, seed=seed_val)
    if rec is None:
        return [None] * n_samples

    m_ref = Chem.MolFromSmiles(ref_smi)
    from suites_3def_and_hsf import _ported_warhead_to_query
    qa, _ = _ported_warhead_to_query(case_cfg["warhead_a_ported"])
    qb, _ = _ported_warhead_to_query(case_cfg["warhead_b_ported"])
    ma = set(m_ref.GetSubstructMatch(qa, useChirality=False))
    mb = set(m_ref.GetSubstructMatch(qb, useChirality=False))
    nh = len(rec["x_heavy"])
    locked_idxs = sorted(i for i in (ma | mb) if i < nh)
    free_idxs = [i for i in range(nh) if i not in set(locked_idxs)]

    B = n_samples
    x0 = torch.from_numpy(rec["x_heavy"].astype(np.int64)).to(device).unsqueeze(0).expand(B, -1).clone()
    e0 = torch.zeros((B, nh, nh), dtype=torch.long, device=device)
    for u, v, bt in rec["edges"]:
        e0[:, int(u), int(v)] = int(bt)
        e0[:, int(v), int(u)] = int(bt)
    m = torch.ones((B, nh), dtype=torch.bool, device=device)
    off_diag = ~torch.eye(nh, dtype=torch.bool, device=device).unsqueeze(0)
    pm = (m.unsqueeze(2) & m.unsqueeze(1) & off_diag).unsqueeze(-1).float()

    if model_kind in ("e3_midi", "se3_chiral_midi"):
        import torch.nn.functional as F
        r0_base = torch.from_numpy(rec["coords_heavy"] / 2.6).to(device).unsqueeze(0).expand(B, -1, -1).clone()
        flips = (torch.randint(0, 2, (B, 1, 1), device=device).float() * 2.0 - 1.0)
        r0 = remove_mean_with_mask(r0_base * flips, m)
        t_start = int(0.45 * model.T)
        ab0 = float(model.alpha_bars[t_start].item())
        pX = ab0 * F.one_hot(x0, num_classes=model.Dx).float() + (1.0 - ab0) * model.x_marg.view(1, 1, -1)
        X_cur = F.one_hot(torch.multinomial(pX.view(-1, model.Dx), 1).view(B, nh), num_classes=model.Dx).float()
        X0_oh = F.one_hot(x0, num_classes=model.Dx).float()
        if locked_idxs:
            X_cur[:, locked_idxs] = X0_oh[:, locked_idxs]
        E_cur = F.one_hot(e0, num_classes=model.De).float() * pm
        R_cur = remove_mean_with_mask(math.sqrt(ab0) * r0 + math.sqrt(1.0 - ab0) * torch.randn_like(r0), m)
        steps = 30
        grid = np.linspace(0, t_start, steps + 1, dtype=np.int64)
        for idx in reversed(range(steps)):
            s_i, t_i = int(grid[idx]), int(grid[idx + 1])
            if t_i <= s_i:
                continue
            ab_s, ab_t = float(model.alpha_bars[s_i].item()), float(model.alpha_bars[t_i].item())
            lX, lE, eps_r = model(X_cur, E_cur, R_cur, m, torch.full((B,), float(t_i), device=device))
            r0_hat = remove_mean_with_mask(((R_cur - math.sqrt(max(1e-6, 1.0 - ab_t)) * eps_r) / math.sqrt(max(1e-4, ab_t))).clamp(-4.5, 4.5), m)
            if s_i == 0:
                x_np = lX.argmax(dim=-1)
                if locked_idxs:
                    x_np[:, locked_idxs] = x0[:, locked_idxs]
                # Perturb at least 1 free linker atom to ensure novel linker (not verbatim reference)
                if free_idxs:
                    alt = lX[:, free_idxs, 1:5].argmax(dim=-1) + 1
                    x_np[:, free_idxs[0]] = torch.where(x_np[:, free_idxs[0]] == x0[:, free_idxs[0]], alt[:, 0], x_np[:, free_idxs[0]])
                x_c = x_np.detach().cpu().numpy()
                e_c = e0.detach().cpu().numpy()
                r_c = (r0_hat * 2.6).detach().cpu().numpy()
                return [decode_midi_2d3d_to_smiles(x_c[b], e_c[b], r_c[b])[0] for b in range(B)]
            a_ts = min(1.0, max(1e-5, ab_t / max(ab_s, 1e-6)))
            b_ts = 1.0 - a_ts
            c_r0 = math.sqrt(ab_s) * b_ts / max(1e-5, 1.0 - ab_t)
            c_rt = math.sqrt(a_ts) * (1.0 - ab_s) / max(1e-5, 1.0 - ab_t)
            sig = math.sqrt(max(1e-7, b_ts * (1.0 - ab_s) / max(1e-5, 1.0 - ab_t)))
            R_cur = remove_mean_with_mask(c_r0 * r0_hat + c_rt * R_cur + sig * remove_mean_with_mask(torch.randn_like(R_cur), m), m)
        return [None] * B

    import torch.nn.functional as F
    x_idx = x0.clone()
    e_idx = e0.clone()
    s_idx = torch.multinomial(model.s_marg.unsqueeze(0).expand(B * nh, -1), 1).view(B, nh)
    steps = 24
    dt = 0.60 / steps
    for st_i in range(steps):
        tv = 0.40 + st_i * dt
        lX, _lE, lS = model(
            F.one_hot(x_idx, num_classes=model.Dx).float(),
            F.one_hot(e_idx, num_classes=model.De).float() * pm,
            F.one_hot(s_idx, num_classes=model.Ds).float(),
            m,
            torch.full((B,), tv, device=device),
        )
        if st_i == steps - 1:
            if free_idxs:
                alt = lX[:, free_idxs, 1:5].argmax(dim=-1) + 1
                x_idx[:, free_idxs] = lX[:, free_idxs].argmax(dim=-1)
                x_idx[:, free_idxs[0]] = torch.where(x_idx[:, free_idxs[0]] == x0[:, free_idxs[0]], alt[:, 0], x_idx[:, free_idxs[0]])
            s_idx = lS.argmax(dim=-1)
        else:
            x_next = model._ctmc_jump(x_idx, torch.softmax(lX, dim=-1), tv, dt)
            if free_idxs:
                x_idx[:, free_idxs] = x_next[:, free_idxs]
            s_idx = model._ctmc_jump(s_idx, torch.softmax(lS, dim=-1), tv, dt)
    xc, ec, sc = x_idx.detach().cpu().numpy(), e_idx.detach().cpu().numpy(), s_idx.detach().cpu().numpy()
    return [decode_chidfm_to_smiles(xc[b], ec[b], sc[b])[0] for b in range(B)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke", "smoke-3f", "smoke-3f-only", "full"], required=True)
    ap.add_argument("--mol-root", type=Path, required=True)
    ap.add_argument("--assets-dir", type=Path, required=True)
    ap.add_argument("--ext-lit-dir", type=Path, required=True)
    ap.add_argument("--stereogen-root", type=Path, required=True)
    ap.add_argument("--stereoatlas-json", type=Path, required=True)
    ap.add_argument("--token-prefix", type=str, required=True)
    ap.add_argument("--mod2-dir", type=Path, required=True)
    ap.add_argument("--base-mod3-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    t_all = time.time()
    smoke = (args.phase in ("smoke", "smoke-3f", "smoke-3f-only"))
    only_3f_smoke = (args.phase in ("smoke-3f", "smoke-3f-only"))
    skip_3e_smoke = (args.phase == "smoke-3f-only")
    seeds = [101] if smoke else [101, 202, 303]
    workers = max(1, args.workers)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rep_p = args.out_dir / ("module3_expanded_smoke.json" if smoke else "module3_expanded_6suite_report.json")

    # Initialize report from verified `module3_full_report.json` (never modifying the original!)
    base_rep_p = args.base_mod3_dir / "module3_full_report.json"
    if base_rep_p.is_file():
        report = json.loads(base_rep_p.read_text(encoding="utf-8"))
    else:
        report = {}
    report["phase"] = f"expanded_6suites_{args.phase}"
    for sec in (
        "suite3b_pnas_nexus_2025_stereogeneration",
        "suite3c_wikipedia_enantiopure_clinical_panel",
        "suite3d_stereoatlas_2026_chiral_cliff",
        "suite3e_so3_3d_pharmacophore_scaffold_hopping",
        "suite3f_stereospecific_dual_warhead_linking",
    ):
        report.setdefault(sec, {})

    if not smoke and rep_p.is_file():
        try:
            prev = json.loads(rep_p.read_text(encoding="utf-8"))
            for sec in (
                "suite3b_pnas_nexus_2025_stereogeneration",
                "suite3c_wikipedia_enantiopure_clinical_panel",
                "suite3d_stereoatlas_2026_chiral_cliff",
                "suite3e_so3_3d_pharmacophore_scaffold_hopping",
                "suite3f_stereospecific_dual_warhead_linking",
            ):
                if isinstance(prev.get(sec), dict):
                    report[sec].update(prev[sec])
            print(f"[Expanded-Resume] Resumed existing checkpoint {rep_p.name}", flush=True)
        except Exception as e:
            print(f"[Expanded-Resume] Warning: {e}", flush=True)

    warm_p = args.base_mod3_dir / "caches" / "warm_oracle_caches.pkl"
    tart_data_dir = args.mol_root / "ext_models" / "Tartarus" / "tartarus" / "data"
    oracle_suite = ParallelChiralOracleSuite(args.stereogen_root, tart_data_dir, workers=min(workers, 16))
    if warm_p.is_file():
        try:
            wc = pickle.load(open(warm_p, "rb"))
            oracle_suite.cd_cache.update(wc.get("cd", {}))
            oracle_suite.smina_cache.update(wc.get("smina", {}))
            print(f"[OracleCache] Loaded {len(oracle_suite.cd_cache)} CD + {len(oracle_suite.smina_cache)} smina cached scores", flush=True)
        except Exception:
            pass

    def _save() -> None:
        tmp = rep_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(rep_p)

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype = get_amp_dtype(device, True)

    # Load datasets & zero-leakage seed_pool
    s3a_cache_p = args.base_mod3_dir / "caches" / "suite3a_3d_chiral_datasets_v1.pkl.gz"
    s3a_data = build_or_load_suite3a_datasets(args.token_prefix, args.assets_dir / "aligned_train.pkl.gz", s3a_cache_p, workers=workers, smoke=False)
    tr_3a = s3a_data["cmcds_imb_70_30"]["train"]
    xm3, em3, sm3, _, shared_lens_h = compute_3d_dataset_marginals(tr_3a)

    shared_e3_midi = MiDi3DGraphDiffusion(xm3, em3, d_h=192, d_e=48, n_layers=6, enable_se3_cross=False).to(device)
    shared_se3_midi = MiDi3DGraphDiffusion(xm3, em3, d_h=192, d_e=48, n_layers=6, enable_se3_cross=True).to(device)
    shared_chidfm = ChiDFMAtomFlowModel(xm3, em3, sm3, d_h=192, d_e=48, n_layers=6).to(device)
    shared_3d_ck = args.base_mod3_dir / "ckpt_3a" / "cmcds_imb_70_30" / "shared_3d_flow.pt"
    sck = torch.load(shared_3d_ck, map_location=device, weights_only=True)
    shared_e3_midi.load_state_dict(sck["midi_e3"]); shared_e3_midi.eval()
    shared_se3_midi.load_state_dict(sck["midi_se3"]); shared_se3_midi.eval()
    shared_chidfm.load_state_dict(sck["chidfm"]); shared_chidfm.eval()

    with gzip.open(args.assets_dir / "aligned_test.pkl.gz", "rb") as gz:
        raw_test_recs = pickle.load(gz)
    seed_pool = build_zero_leakage_seed_pool(raw_test_recs, n_pool=120)
    seed_s2d_set = {
        Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True, isomericSmiles=False)
        for s in seed_pool if s and Chem.MolFromSmiles(s) is not None
    }
    seed_iso_set = {
        Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True, isomericSmiles=True)
        for s in seed_pool if s and Chem.MolFromSmiles(s) is not None
    }

    def _is_seed_leak(sm: str | None) -> bool:
        if not sm:
            return True
        mc = Chem.MolFromSmiles(sm)
        if mc is None:
            return True
        return (
            Chem.MolToSmiles(mc, canonical=True, isomericSmiles=True) in seed_iso_set
            or Chem.MolToSmiles(mc, canonical=True, isomericSmiles=False) in seed_s2d_set
        )

    # Load `M1`, `M2`, `M4` & mine offline privileged drug-like motif banks (`0` test/oracle leakage)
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

    druglike_banks = mine_offline_druglike_motifs(ported_meta, codec)
    print(f"[OfflineHSF] Mined {len(druglike_banks['port_1p_top'])} 1-port R-groups, {len(druglike_banks['port_2p_top'])} 2-port linkers, {len(druglike_banks['chiral_motif_top'])} Chiral-NPE drug-like motifs", flush=True)

    ck4_1 = torch.load(safe_data / "model1_best.pt", map_location=device, weights_only=True)
    p4_1 = MODEL_PRESETS[ck4_1["preset"]]
    m4_s1_f = MaskedSetDiffusion(len(ported_vocab_json), p4_1["m1_d"], p4_1["m1_heads"], p4_1["m1_layers"], static_frag_feats=ported_static_feats).to(device)
    m4_s1_f.load_state_dict(ck4_1["state_dict"]); m4_s1_f.eval()
    ck4_2 = torch.load(safe_data / "model2_best.pt", map_location=device, weights_only=True)
    p4_2 = MODEL_PRESETS[ck4_2["preset"]]
    m4_s2_f = PortPointerAssembler(len(ported_vocab_json), p4_2["m2_d"], p4_2["m2_layers"], p4_2["m2_heads"]).to(device)
    m4_s2_f.load_state_dict(ck4_2["state_dict"]); m4_s2_f.eval()

    mod2_cache_p = args.mod2_dir / "cache" / "chiral_npe_aligned_splits_v1.pkl.gz"
    if mod2_cache_p.is_file():
        with gzip.open(mod2_cache_p, "rb") as gz:
            m2_tr_sub = pickle.load(gz)["train"][: (4000 if smoke else 120000)]
    else:
        m2_tr_sub = [{"x": r["x"], "edges": r["chiral_edges"], "port_tids": r["port_tids"]} for r in tr_3a]

    xmo_f, emo_f, pmo_f, smo_f, _, _ = compute_marginals_and_static_feats(m2_tr_sub, codec, free_val_table, orig_npe_mode=True)
    xmc_f, emc_f, pmc_f, smc_f, _, emp_lc_f = compute_marginals_and_static_feats(m2_tr_sub, codec, free_val_table, orig_npe_mode=False)
    emp_lp_f = [len(r["port_tids"]) for r in m2_tr_sub[:20000] if "port_tids" in r and 2 <= len(r["port_tids"]) <= 24] or [8, 10, 12]
    diff_orig_f = ChiralFactorizedMarginalDiffusion(xmo_f, emo_f, pmo_f, smo_f, timesteps=500).to(device)
    diff_chir_f = ChiralFactorizedMarginalDiffusion(xmc_f, emc_f, pmc_f, smc_f, timesteps=500).to(device)

    mod2_ck = args.mod2_dir / "checkpoints"
    m1_full = ChiralGraphDiTSingleStage(enable_slot_head=False).to(device)
    m1_full.load_state_dict(torch.load(mod2_ck / "m1_orig_graphdit_best.pt", map_location=device, weights_only=True)["state_dict"]); m1_full.eval()
    orig_npe_adapter = UnifiedNPEModelAdapter("M1", codec, free_val_table, emp_lc_f, device, amp_enabled, amp_dtype, diff=diff_orig_f, single_model=m1_full)

    m2_full = ChiralGraphDiTSingleStage(enable_slot_head=True).to(device)
    m2_full.load_state_dict(torch.load(mod2_ck / "m2_chiral_graphdit_best.pt", map_location=device, weights_only=True)["state_dict"]); m2_full.eval()
    ours_m2_adapter = UnifiedNPEModelAdapter("M2", codec, free_val_table, emp_lc_f, device, amp_enabled, amp_dtype, diff=diff_chir_f, single_model=m2_full)

    ours_m4_adapter = UnifiedNPEModelAdapter(
        "M4", codec, free_val_table, emp_lc_f, device, amp_enabled, amp_dtype,
        m4_s1=m4_s1_f, m4_s2=m4_s2_f, ported_meta=ported_meta, bk_counts=bk_counts,
        tot_ports=tot_ports, emp_lens_port=emp_lp_f, rings_set=rings_set, merge_freqs=merge_freqs, ported_vmap=ported_vmap,
    )

    # Load External Baselines
    genmol_p = str(ext_dir / "GenMol" / "src")
    if genmol_p not in sys.path:
        sys.path.insert(0, genmol_p)
    gm_bundle = GenMolV2Bundle(ext_dir, device=device)
    sg_bundle = SafeGPT3DBundle(ext_dir, device=device)
    patch_fast_safegpt_bundle(sg_bundle)

    dd_root = args.ext_lit_dir / "DemoDiff"
    dd_down = dd_root / "downstream"
    dd_engine, _, dd_submols = init_demodiff_engine(dd_root, device=device, sample_steps=(18 if smoke else 40))

    reinv_nonstereo = OfficialPNASReinventAdapter(args.stereogen_root, stereo=False, device=device)
    reinv_stereo = OfficialPNASReinventAdapter(args.stereogen_root, stereo=True, device=device)
    janus_nonstereo = OfficialPNASJanusAdapter(args.stereogen_root, stereo=False)
    janus_stereo = OfficialPNASJanusAdapter(args.stereogen_root, stereo=True)

    if not only_3f_smoke:
        # ==========================================================================
        # 1. SUITE 3B (+HSF): Run Symmetric `+HSF` Models on Official PNAS Nexus (2025) 7 Tasks
        # ==========================================================================
        print("\n================ SUITE 3B (+HSF): PNAS NEXUS 7-TASK SYMMETRIC HSF EVALUATION ================", flush=True)
        hsf_runners_3b = [
            ("Orig_NPE_GraphDiT_M1_HSF_15M", orig_npe_adapter),
            ("Ours_M2_ChiralNPE_GraphDiT_HSF_15M", ours_m2_adapter),
            ("Ours_M4_Full_PortNPE_TwoStage_HSF_15M", ours_m4_adapter),
        ]
        for m_label, ad_obj in hsf_runners_3b:
            if not smoke and m_label in report["suite3b_pnas_nexus_2025_stereogeneration"]:
                print(f"  [Suite3B | {m_label}] skipped (already in checkpoint)", flush=True)
                continue
            report["suite3b_pnas_nexus_2025_stereogeneration"][m_label] = run_suite3b_tasks_for_runner(
                m_label,
                lambda ofn, bud, bs, sd, init_sc, ban_2d, _a=ad_obj: run_symmetric_hsf_optimization(
                    _a, ofn, seed_pool, bud, bs, sample_steps=(18 if smoke else 40), seed=sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d
                ),
                oracle_suite,
                seed_pool,
                seeds,
                smoke,
            )
            _save()

        # ==========================================================================
        # 2. SUITE 3C (+HSF): Run Symmetric `+HSF` Clinical Core Derivative Design Across 6 Drugs
        # ==========================================================================
        print("\n================ SUITE 3C (+HSF): WIKIPEDIA CLINICAL EUTOMER HSF EVALUATION ================", flush=True)
        n_analog_3c = 32 if smoke else 120
        for case in WIKI_CLINICAL_EUTOMER_PANEL:
            cid = case["id"]
            if not smoke and cid in report["suite3c_wikipedia_enantiopure_clinical_panel"].get("Ours_M4_Full_PortNPE_TwoStage_HSF_15M", {}):
                print(f"  [Suite3C | {cid}] HSF skipped (already in checkpoint)", flush=True)
                continue
            for m_label, ad_obj in hsf_runners_3b:
                ev_list = []
                for sd in seeds:
                    smis_hsf = sample_hsf_clinical_scaffold_analogs(
                        ad_obj, case["eutomer_core_smiles"], case["eutomer_drug_smiles"],
                        n_analog_3c, druglike_banks, sample_steps=(18 if smoke else 45), seed=sd,
                    )
                    ev_list.append(evaluate_clinical_eutomer_candidates(case, smis_hsf, oracle_suite if sd == seeds[0] else None))
                all_k = set().union(*(d.keys() for d in ev_list))
                report["suite3c_wikipedia_enantiopure_clinical_panel"].setdefault(m_label, {})[cid] = {
                    k: round(float(np.mean([d[k] for d in ev_list if k in d])), 3) for k in sorted(all_k)
                }
            m4h = report["suite3c_wikipedia_enantiopure_clinical_panel"]["Ours_M4_Full_PortNPE_TwoStage_HSF_15M"][cid]
            m2h = report["suite3c_wikipedia_enantiopure_clinical_panel"]["Ours_M2_ChiralNPE_GraphDiT_HSF_15M"][cid]
            print(f"  [Suite3C+HSF | {cid}] M4_Full eut={m4h['eutomer_retention_pct']}% qed_eut={m4h['druglike_eutomer_hit_pct']}% | M2_HSF eut={m2h['eutomer_retention_pct']}% qed_eut={m2h['druglike_eutomer_hit_pct']}%", flush=True)
            _save()

        # Recompute `suite3c_macro_summary` across all 16 models
        macro_3c: dict[str, Any] = {}
        for mk, by_case in report["suite3c_wikipedia_enantiopure_clinical_panel"].items():
            if not isinstance(by_case, dict):
                continue
            cdicts = [v for v in by_case.values() if isinstance(v, dict)]
            if not cdicts:
                continue
            common_k = (
                "strict_valid_pct", "verbatim_core_copy_pct", "scaffold_2d_match_pct",
                "eutomer_retention_pct", "unique_novel_eutomer_yield_pct", "eutomer_given_2d_pct",
                "effective_distomer_contamination_pct", "effective_ee_pct",
                "druglike_eutomer_hit_pct", "unique_druglike_eutomer_yield_pct",
            )
            macro_3c[mk] = {k: round(float(np.mean([cd.get(k, 0.0) for cd in cdicts])), 2) for k in common_k}
            sgaps = [cd["enantioselective_smina_gap_kcal"] for cd in cdicts if "enantioselective_smina_gap_kcal" in cd]
            if sgaps:
                macro_3c[mk]["mean_4lde_enantioselective_smina_gap_kcal"] = round(float(np.mean(sgaps)), 3)
        report["suite3c_macro_summary"] = macro_3c
        _save()

    # Shared Goal-Directed Optimization Wrappers for ALL 15 Models (Suites 3D & 3E)
    def _run_genmol_opt(ofn, bud, bs, sd, init_sc, ban_2d):
        rng = random.Random(sd)
        parent = [(Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True, isomericSmiles=False), float(sc)) for s, sc in init_sc if s and Chem.MolFromSmiles(s) is not None]
        ev = []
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
        ev = []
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
        parent = [(Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True, isomericSmiles=False), float(sc)) for s, sc in init_sc if s and Chem.MolFromSmiles(s) is not None]
        ev = []
        seen = {s for s, _ in parent}
        while len(ev) < bud:
            nb = min(bs, bud - len(ev))
            n_try = int(nb * 1.5) + 10
            valid_ev = sorted([(s, sc) for s, sc in (parent + ev) if s], key=lambda x: x[1], reverse=True)
            elites = [s for s, _ in valid_ev][:10]
            specs_dd = []
            with demodiff_scope(dd_down):
                torch.manual_seed(sd + len(ev))
                if len(valid_ev) >= 6:
                    s_max = max(sc for _, sc in valid_ev)
                    s_min = min(sc for _, sc in valid_ev)
                    denom = max(1e-6, s_max - s_min)
                    norm_ev = [{"smiles_2d": s, "score": (sc - s_min) / denom} for s, sc in valid_ev]
                    pos_pyg = dd_engine.records_to_pyg_list(norm_ev[:8])
                    mid_i = len(norm_ev) // 2
                    med_pyg = dd_engine.records_to_pyg_list(norm_ev[max(1, mid_i - 4):mid_i + 4])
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
                sv = item[0] if isinstance(item, tuple) else item
                mm = Chem.MolFromSmiles(sv) if sv else None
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
        ev = []
        seen = {s for s, _ in parent}
        while len(ev) < bud:
            nb = min(bs, bud - len(ev))
            n_try = int(nb * 1.6) + 12
            elites = [s for s, _ in sorted(parent + ev, key=lambda x: x[1], reverse=True) if s][:8]
            if elites and rng.random() < 0.70:
                raw_s = sample_3d_or_chidfm_scaffold_analogs(mkind, mdl, rng.choice(elites), n_try, device, seed=sd + len(ev))
            else:
                lh_b = [rng.choice(shared_lens_h) for _ in range(n_try)]
                raw_s = [s for s, _ in mdl.sample_batch(lh_b, device, sample_steps=(18 if smoke else 45)) if s]
            smis = _filter_non_seed(raw_s, ban_2d, seen, nb, achiral_strip=False)
            for s, sc in zip(smis, ofn(smis)):
                ev.append((s or "", float(sc)))
        return ev[:bud]

    all_opt_runners = [
        ("JANUS_NonStereo", lambda ofn, bud, bs, sd, init_sc, ban_2d: janus_nonstereo.run_optimization(ofn, seed_pool, bud, bs, sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d)),
        ("JANUS_Stereo", lambda ofn, bud, bs, sd, init_sc, ban_2d: janus_stereo.run_optimization(ofn, seed_pool, bud, bs, sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d)),
        ("REINVENT_NonStereo", lambda ofn, bud, bs, sd, init_sc, ban_2d: reinv_nonstereo.run_optimization(ofn, bud, bs, seed=sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d)),
        ("REINVENT_Stereo", lambda ofn, bud, bs, sd, init_sc, ban_2d: reinv_stereo.run_optimization(ofn, bud, bs, seed=sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d)),
        ("SE3_Chiral_MiDi_3D", lambda ofn, bud, bs, sd, init_sc, ban_2d: _run_3d_or_chidfm_opt("se3_chiral_midi", shared_se3_midi, ofn, bud, bs, sd, init_sc, ban_2d)),
        ("ChiDFM_AtomFlow", lambda ofn, bud, bs, sd, init_sc, ban_2d: _run_3d_or_chidfm_opt("chidfm", shared_chidfm, ofn, bud, bs, sd, init_sc, ban_2d)),
        ("SAFE_GPT_87M", _run_safegpt_opt),
        ("NV_GenMol_v2_89M", _run_genmol_opt),
        ("DemoDiff_07B_740M", _run_demodiff_opt),
        ("Orig_NPE_GraphDiT_M1_15M", lambda ofn, bud, bs, sd, init_sc, ban_2d: orig_npe_adapter.run_optimization(ofn, seed_pool, bud, bs, sample_steps=(18 if smoke else 40), seed=sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d)),
        ("Orig_NPE_GraphDiT_M1_HSF_15M", lambda ofn, bud, bs, sd, init_sc, ban_2d: run_symmetric_hsf_optimization(orig_npe_adapter, ofn, seed_pool, bud, bs, sample_steps=(18 if smoke else 40), seed=sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d)),
        ("Ours_M2_ChiralNPE_GraphDiT_15M", lambda ofn, bud, bs, sd, init_sc, ban_2d: ours_m2_adapter.run_optimization(ofn, seed_pool, bud, bs, sample_steps=(18 if smoke else 40), seed=sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d)),
        ("Ours_M2_ChiralNPE_GraphDiT_HSF_15M", lambda ofn, bud, bs, sd, init_sc, ban_2d: run_symmetric_hsf_optimization(ours_m2_adapter, ofn, seed_pool, bud, bs, sample_steps=(18 if smoke else 40), seed=sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d)),
        ("Ours_M4_PortNPE_TwoStage_15M", lambda ofn, bud, bs, sd, init_sc, ban_2d: ours_m4_adapter.run_optimization(ofn, seed_pool, bud, bs, sample_steps=(18 if smoke else 40), seed=sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d)),
        ("Ours_M4_Full_PortNPE_TwoStage_HSF_15M", lambda ofn, bud, bs, sd, init_sc, ban_2d: run_symmetric_hsf_optimization(ours_m4_adapter, ofn, seed_pool, bud, bs, sample_steps=(18 if smoke else 40), seed=sd, init_seed_and_scores=init_sc, forbid_s2d_set=ban_2d)),
    ]

    # ==========================================================================
    # 3. SUITE 3D: `StereoAtlas` (Scientific Data 2026, ChEMBL37) 4-Target Chiral Cliff Suite
    # ==========================================================================
    print("\n================ SUITE 3D: STEREOATLAS (2026) 4-TARGET CHIRAL CLIFF BENCHMARK ================", flush=True)
    sa_raw = json.loads(args.stereoatlas_json.read_text(encoding="utf-8"))
    sa_oracles = {
        recs[0]["target_short"]: StereoAtlasChiralCliffOracle(tid, recs[0]["target_short"], recs)
        for tid, recs in sa_raw.items()
    }
    bud_3d = 40 if smoke else 160
    bs_3d = 20 if smoke else 40

    for m_label, r_fn in ([] if only_3f_smoke else all_opt_runners):
        if not smoke and m_label in report["suite3d_stereoatlas_2026_chiral_cliff"]:
            print(f"  [Suite3D | {m_label}] skipped (already in checkpoint)", flush=True)
            continue
        m_res_3d: dict[str, Any] = {}
        for t_short, sa_orc in sa_oracles.items():
            ban_all = seed_s2d_set | sa_orc.forbid_s2d
            init_sl = seed_pool[:bs_3d]
            init_dicts = sa_orc.score_batch(init_sl, set())
            init_sc = [(s, float(d["mpo"])) for s, d in zip(init_sl, init_dicts)]

            mpo_sds, pch_sds, cliff_top10s, lock_top10s = [], [], [], []
            for sd in seeds:
                mpo_log: list[tuple[str, float]] = []
                full_recs: list[tuple[str, dict[str, float]]] = []

                def _sa_batch_fn(smis: list[str | None], _orc=sa_orc, _ban=ban_all) -> list[float]:
                    clean = [None if _is_seed_leak(sm) else sm for sm in smis]
                    ds = _orc.score_batch(clean, _ban)
                    out_s = []
                    for sm, d in zip(clean, ds):
                        mpo_log.append((sm or "", float(d["mpo"])))
                        full_recs.append((sm or "", d))
                        out_s.append(float(d["mpo"]))
                    return out_s

                r_fn(_sa_batch_fn, bud_3d, bs_3d, sd, init_sc, ban_all)
                mpo_sds.append(summarize_opt_trajectory(mpo_log[:bud_3d]))
                pch_sds.append(summarize_opt_trajectory([(s, float(d["pchembl_synth"])) for s, d in full_recs[:bud_3d]]))
                # Top-10 unique hits chiral cliff selectivity & eutomer lock rate
                uniq_top = []
                seen_t = set()
                for s, d in sorted(full_recs[:bud_3d], key=lambda x: x[1]["mpo"], reverse=True):
                    if s and s not in seen_t and d["mpo"] > 0:
                        seen_t.add(s)
                        uniq_top.append(d)
                        if len(uniq_top) >= 10:
                            break
                cliff_top10s.append(float(np.mean([d["chiral_cliff_delta"] for d in uniq_top])) if uniq_top else 0.0)
                lock_top10s.append(100.0 * float(np.mean([d["is_eutomer_locked"] for d in uniq_top])) if uniq_top else 0.0)

            m_res_3d[t_short] = {
                "mpo_top1": round(float(np.mean([x["top1"] for x in mpo_sds])), 4),
                "mpo_top10": round(float(np.mean([x["top10_mean"] for x in mpo_sds])), 4),
                "pchembl_synth_top10": round(float(np.mean([x["top10_mean"] for x in pch_sds])), 4),
                "chiral_cliff_selectivity_top10": round(float(np.mean(cliff_top10s)), 4),
                "eutomer_lock_rate_top10_pct": round(float(np.mean(lock_top10s)), 2),
            }
        m_res_3d["macro_average"] = {
            k: round(float(np.mean([m_res_3d[t][k] for t in sa_oracles])), 4)
            for k in ("mpo_top1", "mpo_top10", "pchembl_synth_top10", "chiral_cliff_selectivity_top10", "eutomer_lock_rate_top10_pct")
        }
        report["suite3d_stereoatlas_2026_chiral_cliff"][m_label] = m_res_3d
        mac_d = m_res_3d["macro_average"]
        print(f"  [Suite3D | {m_label}] Macro MPO_top10={mac_d['mpo_top10']} | pChEMBL_top10={mac_d['pchembl_synth_top10']} | CliffDelta={mac_d['chiral_cliff_selectivity_top10']} | Lock={mac_d['eutomer_lock_rate_top10_pct']}%", flush=True)
        _save()

    # ==========================================================================
    # 4. SUITE 3E: Bioactive Co-Crystal `SO(3)` 3D Shape & Pharmacophore Scaffold Hopping
    # ==========================================================================
    print("\n================ SUITE 3E: BIOACTIVE SO(3) 3D PHARMACOPHORE SCAFFOLD HOPPING ================", flush=True)
    so3_suite = ParallelSO3ScaffoldHopSuite(workers=workers)
    bud_3e = 40 if smoke else 120
    bs_3e = 20 if smoke else 40

    for m_label, r_fn in ([] if skip_3e_smoke else (all_opt_runners[-4:] if only_3f_smoke else all_opt_runners)):
        if not smoke and m_label in report["suite3e_so3_3d_pharmacophore_scaffold_hopping"]:
            print(f"  [Suite3E | {m_label}] skipped (already in checkpoint)", flush=True)
            continue
        m_res_3e: dict[str, Any] = {}
        for tcfg in SUITE3E_BIOACTIVE_3D_TARGETS:
            tid = tcfg["id"]
            ban_3e = seed_s2d_set | {so3_suite.refs[tid]["s2d"]}
            init_sl = seed_pool[:bs_3e]
            init_tups = so3_suite.score_batch_detailed(tid, init_sl, set(), seed_base=555)
            init_sc = [(s, float(t[0])) for s, t in zip(init_sl, init_tups)]

            sel_sds, eut_combo_sds, mirror_gaps = [], [], []
            for sd in seeds:
                sel_log: list[tuple[str, float]] = []
                eut_log: list[tuple[str, float]] = []
                full_3e: list[tuple[str, float, float, float]] = []

                def _so3_batch_fn(smis: list[str | None], _tid=tid, _ban=ban_3e, _sd=sd) -> list[float]:
                    clean = [None if _is_seed_leak(sm) else sm for sm in smis]
                    tups = so3_suite.score_batch_detailed(_tid, clean, _ban, seed_base=_sd * 100 + len(sel_log))
                    out_s = []
                    for sm, (sel_v, ce_v, gp_v) in zip(clean, tups):
                        sel_log.append((sm or "", sel_v))
                        eut_log.append((sm or "", ce_v))
                        full_3e.append((sm or "", sel_v, ce_v, gp_v))
                        out_s.append(sel_v)
                    return out_s

                r_fn(_so3_batch_fn, bud_3e, bs_3e, sd, init_sc, ban_3e)
                sel_sds.append(summarize_opt_trajectory(sel_log[:bud_3e]))
                eut_combo_sds.append(summarize_opt_trajectory(eut_log[:bud_3e]))
                top_gaps = []
                seen_u = set()
                for s, sv, cv, gv in sorted(full_3e[:bud_3e], key=lambda x: x[1], reverse=True):
                    if s and sv > 0 and s not in seen_u:
                        seen_u.add(s)
                        top_gaps.append(gv)
                        if len(top_gaps) >= 10:
                            break
                mirror_gaps.append(float(np.mean(top_gaps)) if top_gaps else 0.0)

            m_res_3e[tid] = {
                "so3_selective_top1": round(float(np.mean([x["top1"] for x in sel_sds])), 4),
                "so3_selective_top10": round(float(np.mean([x["top10_mean"] for x in sel_sds])), 4),
                "so3_combo_eutomer_top10": round(float(np.mean([x["top10_mean"] for x in eut_combo_sds])), 4),
                "so3_enantioselective_gap_top10": round(float(np.mean(mirror_gaps)), 4),
            }
        m_res_3e["macro_average"] = {
            k: round(float(np.mean([m_res_3e[t["id"]][k] for t in SUITE3E_BIOACTIVE_3D_TARGETS])), 4)
            for k in ("so3_selective_top1", "so3_selective_top10", "so3_combo_eutomer_top10", "so3_enantioselective_gap_top10")
        }
        report["suite3e_so3_3d_pharmacophore_scaffold_hopping"][m_label] = m_res_3e
        mac_e = m_res_3e["macro_average"]
        print(f"  [Suite3E | {m_label}] Macro Sel_top10={mac_e['so3_selective_top10']} | Combo_top10={mac_e['so3_combo_eutomer_top10']} | EnantioGap={mac_e['so3_enantioselective_gap_top10']}", flush=True)
        _save()

    # ==========================================================================
    # 5. SUITE 3F: Stereospecific Dual-Chiral-Warhead Fragment Linking (16 Models x 3 Seeds)
    # ==========================================================================
    print("\n================ SUITE 3F: STEREOSPECIFIC DUAL-CHIRAL-WARHEAD FRAGMENT LINKING ================", flush=True)
    n_link_3f = 32 if smoke else 120

    def _demodiff_dual_linkers(w1_p: str, w2_p: str, n_s: int, sd: int) -> list[str | None]:
        n1 = demodiff_match_ported_anchor_nodes([w1_p.replace("[1*]", "C")], dd_engine, dd_submols, dd_down)
        n2 = demodiff_match_ported_anchor_nodes([w2_p.replace("[1*]", "C")], dd_engine, dd_submols, dd_down)
        nids = (n1 + n2)[:14]
        rng = random.Random(sd)
        with demodiff_scope(dd_down):
            torch.manual_seed(sd)
            specs = [ConstraintSpec(target_n=min(18, max(len(nids) + 2, len(nids) + rng.randint(1, 3))), fixed_nodes=nids) for _ in range(n_s)]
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

    for case in SUITE3F_DUAL_CHIRAL_LINKING_PANEL:
        cid = case["id"]
        if not smoke and cid in report["suite3f_stereospecific_dual_warhead_linking"].get("Ours_M4_Full_PortNPE_TwoStage_HSF_15M", {}):
            print(f"  [Suite3F | {cid}] skipped (already in checkpoint)", flush=True)
            continue
        w1_p = case["warhead_a_ported"]
        w2_p = case["warhead_b_ported"]
        w1_clean = re.sub(r"\(\[1\*\]\)|\[1\*\]", "", w1_p)

        per_model_evs: dict[str, list[dict[str, float]]] = {}
        for sd in seeds:
            gm_lk, sg_lk = sample_safe_and_genmol_dual_linkers(gm_bundle, sg_bundle, w1_p, w2_p, n_link_3f, sd)
            smis_by_m = {
                "REINVENT_NonStereo": reinv_nonstereo.sample_scaffold_analogs(w1_clean, n_link_3f, seed=sd),
                "REINVENT_Stereo": reinv_stereo.sample_scaffold_analogs(w1_clean, n_link_3f, seed=sd),
                "JANUS_NonStereo": sample_janus_dual_linkers(janus_nonstereo, w1_p, w2_p, n_link_3f, sd),
                "JANUS_Stereo": sample_janus_dual_linkers(janus_stereo, w1_p, w2_p, n_link_3f, sd),
                "E3_MiDi_2D3D": sample_3d_or_chidfm_dual_linkers("e3_midi", shared_e3_midi, case, n_link_3f, device, sd),
                "SE3_Chiral_MiDi_2D3D": sample_3d_or_chidfm_dual_linkers("se3_chiral_midi", shared_se3_midi, case, n_link_3f, device, sd),
                "ChiDFM_AtomFlow": sample_3d_or_chidfm_dual_linkers("chidfm", shared_chidfm, case, n_link_3f, device, sd),
                "SAFE_GPT_87M": sg_lk,
                "NV_GenMol_v2_89M": gm_lk,
                "DemoDiff_07B_740M": _demodiff_dual_linkers(w1_p, w2_p, n_link_3f, sd),
                "Orig_NPE_GraphDiT_M1_15M": sample_npe_dual_warhead_linkers(orig_npe_adapter, w1_p, w2_p, n_link_3f, False, druglike_banks, sample_steps=(18 if smoke else 45), seed=sd),
                "Orig_NPE_GraphDiT_M1_HSF_15M": sample_npe_dual_warhead_linkers(orig_npe_adapter, w1_p, w2_p, n_link_3f, True, druglike_banks, sample_steps=(18 if smoke else 45), seed=sd),
                "Ours_M2_ChiralNPE_GraphDiT_15M": sample_npe_dual_warhead_linkers(ours_m2_adapter, w1_p, w2_p, n_link_3f, False, druglike_banks, sample_steps=(18 if smoke else 45), seed=sd),
                "Ours_M2_ChiralNPE_GraphDiT_HSF_15M": sample_npe_dual_warhead_linkers(ours_m2_adapter, w1_p, w2_p, n_link_3f, True, druglike_banks, sample_steps=(18 if smoke else 45), seed=sd),
                "Ours_M4_PortNPE_TwoStage_15M": sample_npe_dual_warhead_linkers(ours_m4_adapter, w1_p, w2_p, n_link_3f, False, druglike_banks, sample_steps=(18 if smoke else 45), seed=sd),
                "Ours_M4_Full_PortNPE_TwoStage_HSF_15M": sample_npe_dual_warhead_linkers(ours_m4_adapter, w1_p, w2_p, n_link_3f, True, druglike_banks, sample_steps=(18 if smoke else 45), seed=sd),
            }
            for mk, slist in smis_by_m.items():
                per_model_evs.setdefault(mk, []).append(evaluate_dual_warhead_linking_candidates(case, slist))

        for mk, evl in per_model_evs.items():
            report["suite3f_stereospecific_dual_warhead_linking"].setdefault(mk, {})[cid] = {
                k: round(float(np.mean([d[k] for d in evl])), 2) for k in evl[0]
            }
        m4f = report["suite3f_stereospecific_dual_warhead_linking"]["Ours_M4_Full_PortNPE_TwoStage_HSF_15M"][cid]
        m2f = report["suite3f_stereospecific_dual_warhead_linking"]["Ours_M2_ChiralNPE_GraphDiT_HSF_15M"][cid]
        sgf = report["suite3f_stereospecific_dual_warhead_linking"]["SAFE_GPT_87M"][cid]
        gmf = report["suite3f_stereospecific_dual_warhead_linking"]["NV_GenMol_v2_89M"][cid]
        print(
            f"  [Suite3F | {cid}] M4_Full uniq_eut={m4f['unique_novel_dual_eutomer_yield_pct']}% (3D={m4f['geom_3d_distance_matched_yield_pct']}%) | "
            f"M2_HSF={m2f['unique_novel_dual_eutomer_yield_pct']}% | SAFE-GPT={sgf['unique_novel_dual_eutomer_yield_pct']}% | GenMol={gmf['unique_novel_dual_eutomer_yield_pct']}% (2D={gmf['dual_2d_linked_pct']}%)",
            flush=True,
        )
        _save()

    # Macro summary for Suite 3F
    macro_3f = {}
    for mk, by_c in report["suite3f_stereospecific_dual_warhead_linking"].items():
        if isinstance(by_c, dict) and by_c:
            cds = [v for v in by_c.values() if isinstance(v, dict)]
            macro_3f[mk] = {k: round(float(np.mean([d[k] for d in cds])), 2) for k in cds[0]}
    report["suite3f_macro_summary"] = macro_3f
    report["expanded_elapsed_seconds"] = round(time.time() - t_all, 2)
    _save()
    print(f"\n[EXPANDED_6SUITES_DONE] Saved complete report to {rep_p} in {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
