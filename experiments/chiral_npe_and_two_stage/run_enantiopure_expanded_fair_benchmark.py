"""Master Fair Comparison Runner: 6 New Wikipedia `Enantiopure_drug` Tasks + Backfill Across 13 Models.

Strictly separates and evaluates all three matched-budget strategies:
  - Strategy 1 (`考法一：标准条件生成`): 9 conditional generative models trained on the exact same N labeled
    molecules; 0 scoring-function calls during test generation.
  - Strategy 2A (`考法二：同数据集训预测器做结构优化`): 11 structure-optimization models querying ONLY an
    offline chiral Random-Forest predictor trained on the exact same N labeled molecules (0 online true calls).
  - Strategy 2B (`考法三：同次数直接调用打分函数做结构优化`): 11 structure-optimization models querying the
    true scoring function directly under an enforced hard call cap `<= N` (initial seed calls included in `N`).
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import os
import pickle
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
if not hasattr(np, "_core"):
    import numpy.core as _np_core
    sys.modules.setdefault("numpy._core", _np_core)
    for _sub in ("multiarray", "numeric", "umath", "_multiarray_umath", "fromnumeric", "shape_base"):
        if hasattr(_np_core, _sub):
            sys.modules.setdefault(f"numpy._core.{_sub}", getattr(_np_core, _sub))

import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestRegressor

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
    precompute_motif_atom_free_valence,
    sample_chiral_graphdit_batch,
)
from codec_chiral_npe import ChiralNPECodec  # noqa: E402
from enantiopure_expanded_baselines import (  # noqa: E402
    build_or_load_3d_chiral_pretrain_cache,
    encode_task_3d_chiral_items,
    finetune_and_sample_chidfm_cond,
    finetune_and_sample_defog_cond,
    finetune_and_sample_safegpt_87m_cond,
    finetune_and_sample_se3midi_cond,
    pretrain_or_load_chidfm_and_se3midi,
    run_frag_neurips24_optimization,
    run_geam_icml24_optimization,
    run_graphga_stereo_optimization,
    run_safegpt_87m_optimization,
    run_saturn_stereo_optimization,
)
from enantiopure_expanded_tasks_and_oracles import (  # noqa: E402
    ENANTIOPURE_EXPANDED_SPECS,
    ExpandedEnantiopureOracleSuite,
    build_or_load_expanded_enantiopure_datasets,
)
from extended_3d_baselines import (  # noqa: E402
    SafeGPT3DBundle,
    build_zero_leakage_geam_vocab,
    sample_genmol_aligned_round,
)
from lit2026_external_models import build_or_load_atom_graph_corpus, train_or_load_atom_graph_model  # noqa: E402
from models import (  # noqa: E402
    MODEL_PRESETS,
    MaskedSetDiffusion,
    PortPointerAssembler,
    extract_template_port_metadata,
    get_amp_dtype,
    precompute_vocab_port_vectors,
)
from models_3d_and_chidfm import invert_all_tetrahedral_centers  # noqa: E402
from module3_baselines import (  # noqa: E402
    OfficialPNASJanusAdapter,
    OfficialPNASReinventAdapter,
    UnifiedNPEModelAdapter,
)
from oracles_and_mining import sascorer  # noqa: E402
from oracles_chiral_benchmarks import PNAS_REDISCOVERY_TARGETS, score_chiral_rediscovery  # noqa: E402
from run_fair_conditional_vs_optimization_h100 import (  # noqa: E402
    average_seed_metrics,
    compute_intdiv1,
    finetune_and_sample_genmol_89m_cond,
    finetune_and_sample_safe_mdlm_15m,
    get_cgroup_workers,
    pretrain_safe_masked_diffusion_15m,
    summarize_generated_batch,
    train_conditional_chiral_dit_stage1,
    train_conditional_graph_dit,
)
from run_genmol_tartarus_3d_benchmarks import GenMolV2Bundle  # noqa: E402
from run_module2_backbone_ablation_h100 import compute_marginals_and_static_feats  # noqa: E402
from suites_3def_and_hsf import fast_chiral_surrogate_vec, run_symmetric_hsf_optimization  # noqa: E402


def summarize_batch_with_enantio_detail(
    raw_draws: list[str | None],
    banned_train_2d: set[str],
    detail_fn: Callable[[list[str]], list[dict[str, float]]],
) -> dict[str, float]:
    """Extend `summarize_generated_batch` with Top-10 enantioselectivity gap (`enantio_gap_top10`)
    and optional 3D `smina_kcal_top10` / `so3_sel_top10` sub-metrics."""
    cached_details: dict[str, dict[str, float]] = {}

    def _true_fn(novel_smis: list[str]) -> list[float]:
        dets = detail_fn(novel_smis)
        for s_n, d_n in zip(novel_smis, dets):
            cached_details[s_n] = d_n
        return [float(d["target_score"]) for d in dets]

    base = summarize_generated_batch(raw_draws, banned_train_2d, _true_fn)
    if cached_details:
        ranked_d = sorted(cached_details.values(), key=lambda d: float(d["target_score"]), reverse=True)[:10]
        base["enantio_gap_top10"] = round(float(np.mean([float(d.get("enantio_gap", 0.0)) for d in ranked_d])), 4)
        if "smina_kcal_pos" in ranked_d[0]:
            base["smina_kcal_top10"] = round(float(np.mean([float(d.get("smina_kcal_pos", 0.0)) for d in ranked_d])), 4)
            base["so3_selective_top10"] = round(float(np.mean([float(d.get("so3_selective", 0.0)) for d in ranked_d])), 4)
    else:
        base["enantio_gap_top10"] = 0.0
    return base


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mol-root", type=Path, required=True)
    ap.add_argument("--ext-lit-dir", type=Path, required=True)
    ap.add_argument("--stereogen-root", type=Path, required=True)
    ap.add_argument("--token-prefix", type=Path, required=True)
    ap.add_argument("--mod2-dir", type=Path, required=True)
    ap.add_argument("--prev-labeled-bundle", type=Path, required=True)
    ap.add_argument("--defog-ckpt", type=Path, required=True)
    ap.add_argument("--safe15m-ckpt", type=Path, required=True)
    ap.add_argument("--raw-pdb-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shard-tag", type=str, default="all")
    ap.add_argument("--only-tasks", type=str, default="")
    ap.add_argument("--prepare-shared-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    smoke = bool(args.smoke)
    seeds = [101] if smoke else [101, 202, 303]
    workers = get_cgroup_workers(max_cap=18)

    # 1. Load ChEMBL-35 splits & initialize CPU worker pools BEFORE touching CUDA
    with gzip.open(args.mod2_dir / "cache" / "chiral_npe_aligned_splits_v1.pkl.gz", "rb") as gz:
        aligned_splits = pickle.load(gz)
    chembl_train = aligned_splits["train"]

    c3d_cache_name = "pretrain_3d_chiral_smoke.pkl" if smoke else "pretrain_3d_chiral_cache.pkl"
    pretrain_3d_cache = build_or_load_3d_chiral_pretrain_cache(
        chembl_train, args.out_dir / c3d_cache_name,
        max_mols=(1200 if smoke else 18000),
        workers=workers,
    )

    ext_dir = args.mol_root / "ext_models"
    tart_data_dir = ext_dir / "Tartarus" / "tartarus" / "data"
    exp_oracles = ExpandedEnantiopureOracleSuite(
        args.stereogen_root, tart_data_dir, raw_pdb_cache_dir=args.raw_pdb_dir, workers=workers,
    )

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype = get_amp_dtype(device, True)
    print(
        f"[ExpandedFair-4090D | shard={args.shard_tag}] Device={device} (amp={amp_dtype}) | "
        f"smoke={smoke} | workers={workers}",
        flush=True,
    )

    rep_name = (
        f"expanded_fair_smoke_{args.shard_tag}.json"
        if smoke
        else f"expanded_fair_report_{args.shard_tag}.json"
    )
    rep_path = args.out_dir / rep_name
    report: dict[str, Any] = {
        "protocol_summary": {
            "seeds": seeds,
            "strategy1_models_9": [
                "Chiral_DiT_Ours_15M",
                "Graph_DiT_Chiral_NPE_Edge_15M",
                "Graph_DiT_Original_NPE_15M",
                "SAFE_Masked_Diffusion_15M",
                "GenMol_SAFE_Masked_Diffusion_89M",
                "SAFE_GPT_87M",
                "DeFoG_ICML25",
                "ChiDFM_ChiralFlow",
                "SE3_Chiral_MiDi",
            ],
            "strategy2_models_11": [
                "Chiral_DiT_Ours_15M",
                "Graph_DiT_Chiral_NPE_Edge_15M",
                "Graph_DiT_Original_NPE_15M",
                "GenMol_SAFE_Masked_Diffusion_89M",
                "SAFE_GPT_87M",
                "f_RAG_NeurIPS24",
                "Saturn_Stereo",
                "REINVENT_Stereo",
                "JANUS_Stereo",
                "GraphGA_Stereo",
                "GEAM_ICML24",
            ],
        },
        "tasks": {},
    }
    if rep_path.is_file():
        try:
            prev = json.loads(rep_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("tasks"), dict):
                report["tasks"].update(prev["tasks"])
                print(f"[Resume] Loaded existing shard report tasks: {list(report['tasks'].keys())}", flush=True)
        except Exception:
            pass

    def _save_report() -> None:
        tmp = rep_path.parent / f"{rep_path.name}.tmp.{os.getpid()}"
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(rep_path)

    # 2. Load or build task labeled datasets
    only_keys = [x.strip() for x in args.only_tasks.split(",") if x.strip()]
    if only_keys:
        exp_keys_needed = [k for k in only_keys if k in ENANTIOPURE_EXPANDED_SPECS]
    else:
        exp_keys_needed = list(ENANTIOPURE_EXPANDED_SPECS.keys())

    shared_ds_path = args.out_dir / (
        f"enantiopure_expanded_datasets_smoke_{args.shard_tag}.pkl.gz"
        if smoke
        else "enantiopure_expanded_datasets_shared.pkl.gz"
    )
    shared_stats_path = args.out_dir / (
        f"enantiopure_expanded_stats_smoke_{args.shard_tag}.json"
        if smoke
        else "enantiopure_expanded_stats_shared.json"
    )
    exp_ds_bundle = build_or_load_expanded_enantiopure_datasets(
        chembl_train,
        exp_oracles,
        shared_ds_path,
        shared_stats_path,
        task_keys=(list(ENANTIOPURE_EXPANDED_SPECS.keys()) if args.prepare_shared_only else exp_keys_needed),
        smoke=smoke,
    )

    prev_bundle = {}
    if any(k in ("fp_albuterol", "fp_mestranol") for k in only_keys) or not only_keys:
        with gzip.open(args.prev_labeled_bundle, "rb") as gz:
            prev_bundle = pickle.load(gz)

    # 3. Load all pretrained backbones once
    codec = ChiralNPECodec(str(args.token_prefix))
    free_val_table = precompute_motif_atom_free_valence(codec)
    xmo, emo, pmo, smo, _, emp_lo = compute_marginals_and_static_feats(chembl_train[:80000], codec, free_val_table, orig_npe_mode=True)
    xmc, emc, pmc, smc, _, emp_lc = compute_marginals_and_static_feats(chembl_train[:80000], codec, free_val_table, orig_npe_mode=False)
    diff_orig = ChiralFactorizedMarginalDiffusion(xmo, emo, pmo, smo, timesteps=500).to(device)
    diff_chir = ChiralFactorizedMarginalDiffusion(xmc, emc, pmc, smc, timesteps=500).to(device)

    ck_m1 = torch.load(args.mod2_dir / "checkpoints" / "m1_orig_graphdit_best.pt", map_location=device, weights_only=True)
    m1_sd = ck_m1["state_dict"] if "state_dict" in ck_m1 else ck_m1
    ck_m2 = torch.load(args.mod2_dir / "checkpoints" / "m2_chiral_graphdit_best.pt", map_location=device, weights_only=True)
    m2_sd = ck_m2["state_dict"] if "state_dict" in ck_m2 else ck_m2

    safe_data = args.mol_root / "safe_data"
    safe_exp = args.mol_root / "safe_exp"
    ported_vocab_json = json.loads((safe_data / "vocab_3k.json").read_text(encoding="utf-8"))
    ported_meta = extract_template_port_metadata(ported_vocab_json)
    bk_counts, tot_ports, _, ported_static_feats = precompute_vocab_port_vectors(ported_meta)
    ported_vmap = {x["template_smiles"]: int(x["id"]) for x in ported_vocab_json}
    rings_set = set((safe_exp / "config" / "trained-token.ring").read_text(encoding="utf-8").splitlines()[:300])
    raw_merges = [json.loads(ln) for ln in (safe_exp / "config" / "merges.jsonl").read_text(encoding="utf-8").splitlines()[:2663]]
    merge_freqs = {rule: int(freq) for _, rule, freq, _ in raw_merges}

    ck4_1 = torch.load(safe_data / "model1_best.pt", map_location=device, weights_only=True)
    p4_1 = MODEL_PRESETS[ck4_1["preset"]]
    chiral_dit_s1_base = MaskedSetDiffusion(len(ported_vocab_json), p4_1["m1_d"], p4_1["m1_heads"], p4_1["m1_layers"], static_frag_feats=ported_static_feats).to(device)
    chiral_dit_s1_base.load_state_dict(ck4_1["state_dict"])
    chiral_dit_s1_base.eval()

    ck4_2 = torch.load(safe_data / "model2_best.pt", map_location=device, weights_only=True)
    p4_2 = MODEL_PRESETS[ck4_2["preset"]]
    chiral_dit_s2 = PortPointerAssembler(len(ported_vocab_json), p4_2["m2_d"], p4_2["m2_layers"], p4_2["m2_heads"]).to(device)
    chiral_dit_s2.load_state_dict(ck4_2["state_dict"])
    chiral_dit_s2.eval()

    gm_bundle = GenMolV2Bundle(ext_dir, device)
    sg_bundle = SafeGPT3DBundle(ext_dir, device)
    reinv_stereo = OfficialPNASReinventAdapter(args.stereogen_root, stereo=True, device=device)
    janus_stereo = OfficialPNASJanusAdapter(args.stereogen_root, stereo=True)

    safe15m_path = (args.out_dir / "safe_mdlm_15m_smoke.pt") if smoke else args.safe15m_ckpt
    safe_mdlm_15m = pretrain_safe_masked_diffusion_15m(
        gm_bundle, chembl_train, safe15m_path, device, amp_enabled, amp_dtype,
        pretrain_n=(3000 if smoke else 80000), epochs=(2 if smoke else 18),
    )

    # DeFoG pretrained checkpoint + atom-graph marginals (strictly isolated between smoke and full runs)
    atom_cache_name = "atom_graph_marginals_smoke.pkl" if smoke else "atom_graph_marginals_cache.pkl"
    atom_corpus = build_or_load_atom_graph_corpus(
        chembl_train, args.out_dir / atom_cache_name,
        max_mols=(2500 if smoke else 40000), max_atoms=44,
    )
    defog_path = (args.out_dir / "defog_smoke.pt") if smoke else args.defog_ckpt
    defog_net, _ = train_or_load_atom_graph_model(
        "defog", atom_corpus, defog_path, device, epochs=(2 if smoke else 10),
    )
    defog_sd = copy.deepcopy(defog_net.state_dict())
    del defog_net

    # ChiDFM & SE(3)-Chiral-MiDi shared pretrained backbones (strictly isolated between smoke and full runs)
    chidfm_sd, se3midi_sd = pretrain_or_load_chidfm_and_se3midi(
        pretrain_3d_cache,
        args.out_dir / ("chidfm_smoke.pt" if smoke else "chidfm_chembl35_pretrain.pt"),
        args.out_dir / ("se3midi_smoke.pt" if smoke else "se3midi_chembl35_pretrain.pt"),
        device,
        epochs=(2 if smoke else 22),
    )

    if args.prepare_shared_only:
        exp_oracles.close()
        print(f"[SHARED_PREFLIGHT_DONE] Prepared all shared datasets, PDB pockets, and pretrained backbones in {time.time()-t_start:.1f}s", flush=True)
        return

    # GEAM zero-leakage target-agnostic BRICS motif pool
    geam_init_vocab = build_zero_leakage_geam_vocab(
        [r["smiles_iso"] for r in chembl_train[:1500]], max_init=240,
    )

    # Optimization adapters for NPE models
    m1_opt = ChiralGraphDiTSingleStage(enable_slot_head=False).to(device)
    m1_opt.load_state_dict(m1_sd)
    m1_opt.eval()
    m2_opt = ChiralGraphDiTSingleStage(enable_slot_head=True).to(device)
    m2_opt.load_state_dict(m2_sd)
    m2_opt.eval()
    emp_lp = [len(r["port_tids"]) for r in chembl_train[:20000] if 2 <= len(r["port_tids"]) <= 22]

    graph_dit_orig_adapter = UnifiedNPEModelAdapter("M1", codec, free_val_table, emp_lo, device, amp_enabled, amp_dtype, diff=diff_orig, single_model=m1_opt)
    graph_dit_chiral_adapter = UnifiedNPEModelAdapter("M2", codec, free_val_table, emp_lc, device, amp_enabled, amp_dtype, diff=diff_chir, single_model=m2_opt)
    chiral_dit_adapter = UnifiedNPEModelAdapter(
        "M4", codec, free_val_table, emp_lc, device, amp_enabled, amp_dtype,
        m4_s1=chiral_dit_s1_base, m4_s2=chiral_dit_s2, ported_meta=ported_meta,
        bk_counts=bk_counts, tot_ports=tot_ports, rings_set=rings_set,
        merge_freqs=merge_freqs, ported_vmap=ported_vmap, emp_lens_port=emp_lp,
    )

    # 4. Assemble Task Queue (6 new Enantiopure_drug tasks + optional backfill on Albuterol/Mestranol)
    all_task_entries: list[tuple[str, str, list[dict[str, Any]], Callable[[list[str]], list[dict[str, float]]], int, int, int, bool]] = []
    for tkey in exp_keys_needed:
        sp = ENANTIOPURE_EXPANDED_SPECS[tkey]
        n_cgen = 48 if sp["kind"] == "pdb_3d_stereoselective" else 80
        n_efin = 24 if sp["kind"] == "pdb_3d_stereoselective" else 32
        all_task_entries.append((
            tkey,
            sp["title"],
            exp_ds_bundle[tkey],
            lambda smis, tk=tkey: exp_oracles.score_batch_detail(tk, smis),
            int(sp["budget_n"]),
            n_cgen,
            n_efin,
            False,  # backfill_only = False (run all 9 S1 + 11 S2A/S2B models!)
        ))

    for prev_k, prev_title, p_tar in (
        ("fp_albuterol", "Albuterol Chiral Rediscovery (1 stereocenter, Matched N=5,000)", "fp-albuterol"),
        ("fp_mestranol", "Mestranol Chiral Rediscovery (5 stereocenters, Matched N=5,000)", "fp-mestranol"),
    ):
        if (only_keys and prev_k in only_keys) or (not only_keys and prev_k in prev_bundle):
            eut_p_smi = PNAS_REDISCOVERY_TARGETS[p_tar]
            dis_p_smi = invert_all_tetrahedral_centers(eut_p_smi) or eut_p_smi
            fp_eut_p = AllChem.GetMorganFingerprint(Chem.MolFromSmiles(eut_p_smi), radius=3, useChirality=True)
            fp_dis_p = AllChem.GetMorganFingerprint(Chem.MolFromSmiles(dis_p_smi), radius=3, useChirality=True)

            def _prev_det(smis: list[str], tk_p: str = p_tar, f_eut=fp_eut_p, f_dis=fp_dis_p) -> list[dict[str, float]]:
                out_d = []
                for idx_i, s_i in enumerate(smis):
                    d_i = score_chiral_rediscovery(s_i, tk_p, rng_seed=101 + idx_i)
                    egap = 0.0
                    m_i = Chem.MolFromSmiles(s_i) if (s_i and "." not in s_i) else None
                    if m_i is not None:
                        fp_m = AllChem.GetMorganFingerprint(m_i, radius=3, useChirality=True)
                        egap = float(DataStructs.TanimotoSimilarity(f_eut, fp_m) - DataStructs.TanimotoSimilarity(f_dis, fp_m))
                    out_d.append({
                        "target_score": float(d_i["direct_chiral_sim"]),
                        "enantio_gap": egap,
                        "chiral_minus_2d": float(d_i["direct_chiral_sim"] - d_i["achiral_2d_sim"]),
                    })
                return out_d

            all_task_entries.append((
                prev_k, prev_title, prev_bundle[prev_k], _prev_det, 5000, 80, 32, True,
            ))

    cond_epochs = 2 if smoke else 28
    pred_opt_budget = 36 if smoke else 600
    pred_opt_bs = 18 if smoke else 60

    # 5. Execute Tasks Across Strategy 1, Strategy 2A, and Strategy 2B
    for task_key, task_title, full_ds, detail_fn, budget_n, full_n_cond, full_n_eval, backfill_only in all_task_entries:
        if task_key in report["tasks"] and report["tasks"][task_key].get("completed"):
            print(f"\n[Skip] {task_key} already marked completed.", flush=True)
            continue

        ds_use = full_ds[: min(len(full_ds), 120 if smoke else budget_n)]
        N_actual = len(ds_use)
        n_cond_gen = 16 if smoke else full_n_cond
        n_eval_final = 16 if smoke else full_n_eval
        true_fn = lambda smis, df=detail_fn: [float(d["target_score"]) for d in df(smis)]

        print(f"\n==================== TASK: {task_key} | Matched N={N_actual} | backfill_only={backfill_only} ====================", flush=True)
        t_task = time.time()

        rng_sp = random.Random(202600 + len(task_key))
        scaf_groups: dict[str, list[dict[str, Any]]] = {}
        for item in ds_use:
            scaf_groups.setdefault(item["smiles_2d"], []).append(item)
        g_keys = sorted(scaf_groups.keys())
        rng_sp.shuffle(g_keys)
        n_tr_target = int(0.90 * N_actual)
        tr_items, va_items = [], []
        for gk in g_keys:
            if len(tr_items) < n_tr_target:
                tr_items.extend(scaf_groups[gk])
            else:
                va_items.extend(scaf_groups[gk])
        if not va_items:
            va_items = tr_items[-max(10, N_actual // 10) :]
            tr_items = tr_items[: -len(va_items)]

        banned_train_2d = {r["smiles_2d"] for r in ds_use}
        # Also ban exact target eutomer 2D scaffold on 3D PDB tasks (`E5`, `E6`)
        if task_key in ENANTIOPURE_EXPANDED_SPECS and ENANTIOPURE_EXPANDED_SPECS[task_key]["kind"] == "pdb_3d_stereoselective":
            em = Chem.MolFromSmiles(ENANTIOPURE_EXPANDED_SPECS[task_key]["eutomer_smiles"])
            banned_train_2d.add(Chem.MolToSmiles(em, canonical=True, isomericSmiles=False))

        seed_pool_task = [r["smiles_iso"] for r in sorted(ds_use, key=lambda x: x["target_score"], reverse=True)[:64]]

        y_tr = np.asarray([float(r["target_score"]) for r in tr_items], dtype=np.float32)
        sa_tr = np.asarray([float(r["sa"]) for r in tr_items], dtype=np.float32)
        y_mean, y_std = float(np.mean(y_tr)), max(1e-4, float(np.std(y_tr)))
        sa_mean, sa_std = float(np.mean(sa_tr)), max(1e-4, float(np.std(sa_tr)))

        def _make_cond(items_l: list[dict[str, Any]]) -> np.ndarray:
            ys = np.asarray([(float(r["target_score"]) - y_mean) / y_std for r in items_l], dtype=np.float32)
            ss = np.asarray([-(float(r["sa"]) - sa_mean) / sa_std for r in items_l], dtype=np.float32)
            return np.stack([np.clip(ys, -3.0, 4.0), np.clip(ss, -3.0, 3.0)], axis=1)

        tr_cond = _make_cond(tr_items)
        va_cond = _make_cond(va_items)
        z_tar_y = min(3.0, max(2.2, (float(np.percentile(y_tr, 99)) - y_mean) / y_std + 0.5))
        z_tar_sa = float(-(2.6 - sa_mean) / sa_std)
        target_cond = np.asarray([z_tar_y, z_tar_sa], dtype=np.float32)

        emp_lens_edge_task = [len(r["x"]) for r in tr_items if 2 <= len(r["x"]) <= 22] or [8]
        emp_lens_port_task = [len(r["port_tids"]) for r in tr_items if 2 <= len(r["port_tids"]) <= 24] or [10]

        task_out = report["tasks"].get(task_key, {
            "title": task_title,
            "matched_label_or_oracle_budget_N": N_actual,
            "backfill_only": backfill_only,
            "target_condition_z": [round(float(z_tar_y), 3), round(float(z_tar_sa), 3)],
            "strategy1_standard_conditional_generation": {},
            "strategy2a_same_dataset_predictor_optimization": {},
            "strategy2b_matched_budget_direct_oracle_optimization": {},
        })
        report["tasks"][task_key] = task_out

        # ======================================================================
        # STRATEGY 1: STANDARD CONDITIONAL GENERATION (`0` TEST-TIME CALLS)
        # ======================================================================
        s1_dict = task_out["strategy1_standard_conditional_generation"]

        if not backfill_only:
            if "Graph_DiT_Original_NPE_15M" not in s1_dict:
                torch.manual_seed(202611)
                np.random.seed(202611)
                c_gdit_orig = train_conditional_graph_dit(m1_sd, False, diff_orig, tr_items, va_items, tr_cond, va_cond, cond_epochs, 128, 3e-4, device, amp_enabled, amp_dtype)
                c_gdit_orig.set_inference_condition(target_cond, cfg_scale=2.0, device=device)
                res_s = []
                for sd in seeds:
                    torch.manual_seed(sd)
                    r_sd = random.Random(sd)
                    ls = [r_sd.choice(emp_lens_edge_task) for _ in range(n_cond_gen)]
                    _, vg = sample_chiral_graphdit_batch(diff_orig, ls, codec.node_atom_counts, free_val_table, device, sample_steps=(18 if smoke else 45), amp_enabled=amp_enabled, amp_dtype=amp_dtype, single_stage_model=c_gdit_orig)
                    res_s.append(summarize_batch_with_enantio_detail(graph_dit_orig_adapter._decode_chiral_graphs(vg), banned_train_2d, detail_fn))
                s1_dict["Graph_DiT_Original_NPE_15M"] = average_seed_metrics(res_s)
                _save_report()

            if "Graph_DiT_Chiral_NPE_Edge_15M" not in s1_dict:
                torch.manual_seed(202612)
                np.random.seed(202612)
                c_gdit_chir = train_conditional_graph_dit(m2_sd, True, diff_chir, tr_items, va_items, tr_cond, va_cond, cond_epochs, 128, 3e-4, device, amp_enabled, amp_dtype)
                c_gdit_chir.set_inference_condition(target_cond, cfg_scale=2.0, device=device)
                res_s = []
                for sd in seeds:
                    torch.manual_seed(sd)
                    r_sd = random.Random(sd)
                    ls = [r_sd.choice(emp_lens_edge_task) for _ in range(n_cond_gen)]
                    _, vg = sample_chiral_graphdit_batch(diff_chir, ls, codec.node_atom_counts, free_val_table, device, sample_steps=(18 if smoke else 45), amp_enabled=amp_enabled, amp_dtype=amp_dtype, single_stage_model=c_gdit_chir)
                    res_s.append(summarize_batch_with_enantio_detail(graph_dit_chiral_adapter._decode_chiral_graphs(vg), banned_train_2d, detail_fn))
                s1_dict["Graph_DiT_Chiral_NPE_Edge_15M"] = average_seed_metrics(res_s)
                _save_report()

            if "SAFE_Masked_Diffusion_15M" not in s1_dict:
                torch.manual_seed(202613)
                np.random.seed(202613)
                draws = finetune_and_sample_safe_mdlm_15m(safe_mdlm_15m, gm_bundle, tr_items, va_items, tr_cond, va_cond, target_cond, 2.0, cond_epochs, n_cond_gen, seeds, device, amp_enabled, amp_dtype)
                s1_dict["SAFE_Masked_Diffusion_15M"] = average_seed_metrics([summarize_batch_with_enantio_detail(draws[sd], banned_train_2d, detail_fn) for sd in seeds])
                _save_report()

            if "GenMol_SAFE_Masked_Diffusion_89M" not in s1_dict:
                torch.manual_seed(202614)
                np.random.seed(202614)
                draws = finetune_and_sample_genmol_89m_cond(gm_bundle, tr_items, va_items, tr_cond, va_cond, target_cond, 1.8, min(cond_epochs, 15), n_cond_gen, seeds, device, amp_enabled, amp_dtype)
                s1_dict["GenMol_SAFE_Masked_Diffusion_89M"] = average_seed_metrics([summarize_batch_with_enantio_detail(draws[sd], banned_train_2d, detail_fn) for sd in seeds])
                _save_report()

            if "Chiral_DiT_Ours_15M" not in s1_dict:
                torch.manual_seed(202615)
                np.random.seed(202615)
                c_ours_s1 = train_conditional_chiral_dit_stage1(chiral_dit_s1_base, tr_items, va_items, tr_cond, va_cond, cond_epochs, 128, 3.5e-4, device, amp_enabled, amp_dtype)
                res_s = []
                for sd in seeds:
                    torch.manual_seed(sd)
                    r_sd = random.Random(sd)
                    specs = [(r_sd.choice(emp_lens_port_task), []) for _ in range(n_cond_gen)]
                    bags = batched_sample_fragment_sets(c_ours_s1, specs, bk_counts, tot_ports, r_sd, device, temperature=0.82, amp_enabled=amp_enabled, amp_dtype=amp_dtype, cond_vec=target_cond, cfg_scale=2.2)
                    vi = [i for i, b in enumerate(bags) if b is not None]
                    sfs = batched_plusplus_decode(chiral_dit_s2, [bags[i] for i in vi], ported_meta, r_sd, device, temperature=0.16, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
                    mp_s = dict(zip(vi, sfs))
                    raw_s = []
                    for i in range(n_cond_gen):
                        sv = mp_s.get(i)
                        mm = Chem.MolFromSmiles(sv) if sv else None
                        if mm is not None:
                            siso = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=True)
                            raw_s.append(siso if "." not in siso else None)
                        else:
                            raw_s.append(None)
                    res_s.append(summarize_batch_with_enantio_detail(raw_s, banned_train_2d, detail_fn))
                s1_dict["Chiral_DiT_Ours_15M"] = average_seed_metrics(res_s)
                _save_report()

        # Newly added Strategy 1 Conditional Generative Baselines (run on ALL tasks including backfill!)
        if "SAFE_GPT_87M" not in s1_dict:
            draws = finetune_and_sample_safegpt_87m_cond(sg_bundle, tr_items, tr_cond, target_cond, 1.8, cond_epochs, n_cond_gen, seeds, device, amp_enabled, amp_dtype)
            s1_dict["SAFE_GPT_87M"] = average_seed_metrics([summarize_batch_with_enantio_detail(draws[sd], banned_train_2d, detail_fn) for sd in seeds])
            _save_report()

        if "DeFoG_ICML25" not in s1_dict:
            draws = finetune_and_sample_defog_cond(defog_sd, atom_corpus["x_marg"], atom_corpus["e_marg"], tr_items, tr_cond, target_cond, 1.8, cond_epochs, n_cond_gen, seeds, device, amp_enabled, amp_dtype, sample_steps=(18 if smoke else 45))
            s1_dict["DeFoG_ICML25"] = average_seed_metrics([summarize_batch_with_enantio_detail(draws[sd], banned_train_2d, detail_fn) for sd in seeds])
            _save_report()

        if "ChiDFM_ChiralFlow" not in s1_dict or "SE3_Chiral_MiDi" not in s1_dict:
            items_3d, cs_3d, n_pool_3d = encode_task_3d_chiral_items(tr_items, tr_cond, max_encode=(100 if smoke else 1500))
            if "ChiDFM_ChiralFlow" not in s1_dict:
                draws = finetune_and_sample_chidfm_cond(chidfm_sd, pretrain_3d_cache, items_3d, cs_3d, n_pool_3d, target_cond, 1.8, cond_epochs, n_cond_gen, seeds, device, sample_steps=(18 if smoke else 45))
                s1_dict["ChiDFM_ChiralFlow"] = average_seed_metrics([summarize_batch_with_enantio_detail(draws[sd], banned_train_2d, detail_fn) for sd in seeds])
                _save_report()
            if "SE3_Chiral_MiDi" not in s1_dict:
                draws = finetune_and_sample_se3midi_cond(se3midi_sd, pretrain_3d_cache, items_3d, cs_3d, n_pool_3d, target_cond, 1.8, cond_epochs, n_cond_gen, seeds, device, sample_steps=(20 if smoke else 50))
                s1_dict["SE3_Chiral_MiDi"] = average_seed_metrics([summarize_batch_with_enantio_detail(draws[sd], banned_train_2d, detail_fn) for sd in seeds])
                _save_report()

        for mk, mv in s1_dict.items():
            print(f"  [S1-CondGen | {task_key} | {mk}] Valid={mv['strict_single_valid_pct']}% | Chiral={mv['chiral_mol_pct']}% | Top10={mv['true_score_top10']} | Gap={mv.get('enantio_gap_top10', 0.0)}", flush=True)

        # ======================================================================
        # STRATEGY 2A: OFFLINE PREDICTOR-GUIDED OPTIMIZATION (`0` ONLINE TRUE CALLS)
        # ======================================================================
        X_pred, y_pred = [], []
        for r in ds_use:
            fv = fast_chiral_surrogate_vec(r["smiles_iso"])
            if fv is not None:
                X_pred.append(fv)
                sa_pen = 0.05 * max(0.0, float(r["sa"]) - 3.5) * y_std
                y_pred.append(float(r["target_score"]) - sa_pen)
        rf_pred = RandomForestRegressor(n_estimators=(60 if smoke else 200), random_state=2026, n_jobs=min(workers, 12))
        rf_pred.fit(np.asarray(X_pred, dtype=np.float32), np.asarray(y_pred, dtype=np.float32))

        def _make_pred_oracle(rec_dict: dict[str, float]) -> Callable[[list[str | None]], list[float]]:
            def _pred_oracle(smis: list[str | None]) -> list[float]:
                out_p = [0.0] * len(smis)
                v_idx, v_ft, v_sa, v_iso = [], [], [], []
                for idx_s, sm in enumerate(smis):
                    if not sm or "." in sm:
                        continue
                    m = Chem.MolFromSmiles(sm)
                    if m is None:
                        continue
                    s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                    if s2d in banned_train_2d:
                        continue
                    siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                    if "." in siso:
                        continue
                    fv = fast_chiral_surrogate_vec(siso)
                    if fv is not None:
                        v_idx.append(idx_s)
                        v_ft.append(fv)
                        v_iso.append(siso)
                        try:
                            v_sa.append(float(sascorer.calculateScore(m)))
                        except Exception:
                            v_sa.append(5.0)
                if v_idx:
                    ps = rf_pred.predict(np.asarray(v_ft, dtype=np.float32))
                    for ii, siso_v, pv, sv in zip(v_idx, v_iso, ps, v_sa):
                        sc_p = float(pv) - 0.03 * max(0.0, sv - 3.8) * y_std
                        out_p[ii] = sc_p
                        if siso_v not in rec_dict or sc_p > rec_dict[siso_v]:
                            rec_dict[siso_v] = sc_p
                return out_p
            return _pred_oracle

        init_elites = [(r["smiles_iso"], float(r["target_score"])) for r in sorted(ds_use, key=lambda x: x["target_score"], reverse=True)[:32]]

        def _make_genmol_runner(init_el: list[tuple[str, float]], ban_set: set[str]):
            def _runner(ofn, bud, bs_o, sd_o):
                rng = random.Random(sd_o)
                parent = []
                for s, sc in init_el:
                    mp0 = Chem.MolFromSmiles(s) if s else None
                    if mp0 is not None:
                        parent.append((Chem.MolToSmiles(mp0, canonical=True, isomericSmiles=True), sc))
                ev = []
                seen = set()
                while len(ev) < bud:
                    nb = min(bs_o, bud - len(ev))
                    ranked = sorted([(sc, s) for s, sc in (parent + ev) if s], reverse=True)
                    rows = sample_genmol_aligned_round(gm_bundle, ranked, int(nb * 1.5) + 10, rng, seed_val=sd_o + len(ev))
                    cands: list[str | None] = []
                    for r_item in rows:
                        s0 = r_item[0]
                        mm = Chem.MolFromSmiles(s0) if s0 else None
                        if mm is not None:
                            siso = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=True)
                            s2d = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=False)
                            if "." not in siso and s2d not in ban_set and siso not in seen:
                                seen.add(siso)
                                cands.append(siso)
                                if len(cands) >= nb:
                                    break
                    while len(cands) < nb:
                        cands.append(None)
                    for s_c, sc_c in zip(cands, ofn(cands)):
                        ev.append((s_c or "", float(sc_c)))
                return ev[:bud]
            return _runner

        def _build_opt_roster(init_el: list[tuple[str, float]], seed_p: list[str], ban_set: set[str]) -> list[tuple[str, Callable]]:
            core = [
                ("Graph_DiT_Original_NPE_15M", lambda ofn, bud, bs_o, sd_o: run_symmetric_hsf_optimization(graph_dit_orig_adapter, ofn, seed_p, bud, bs_o, sample_steps=(16 if smoke else 36), seed=sd_o, init_seed_and_scores=init_el, forbid_s2d_set=ban_set)),
                ("Graph_DiT_Chiral_NPE_Edge_15M", lambda ofn, bud, bs_o, sd_o: run_symmetric_hsf_optimization(graph_dit_chiral_adapter, ofn, seed_p, bud, bs_o, sample_steps=(16 if smoke else 36), seed=sd_o, init_seed_and_scores=init_el, forbid_s2d_set=ban_set)),
                ("GenMol_SAFE_Masked_Diffusion_89M", _make_genmol_runner(init_el, ban_set)),
                ("REINVENT_Stereo", lambda ofn, bud, bs_o, sd_o: reinv_stereo.run_optimization(ofn, bud, bs_o, seed=sd_o, init_seed_and_scores=init_el, forbid_s2d_set=ban_set)),
                ("Chiral_DiT_Ours_15M", lambda ofn, bud, bs_o, sd_o: run_symmetric_hsf_optimization(chiral_dit_adapter, ofn, seed_p, bud, bs_o, sample_steps=(16 if smoke else 36), seed=sd_o, init_seed_and_scores=init_el, forbid_s2d_set=ban_set)),
            ]
            new_ext = [
                ("SAFE_GPT_87M", lambda ofn, bud, bs_o, sd_o: run_safegpt_87m_optimization(sg_bundle, ofn, bud, bs_o, seed=sd_o, init_elites=init_el, forbid_s2d_set=ban_set)),
                ("f_RAG_NeurIPS24", lambda ofn, bud, bs_o, sd_o: run_frag_neurips24_optimization(sg_bundle, ofn, bud, bs_o, seed=sd_o, init_elites=init_el, forbid_s2d_set=ban_set)),
                ("Saturn_Stereo", lambda ofn, bud, bs_o, sd_o: run_saturn_stereo_optimization(reinv_stereo, ofn, bud, bs_o, seed=sd_o, init_elites=init_el, forbid_s2d_set=ban_set)),
                ("JANUS_Stereo", lambda ofn, bud, bs_o, sd_o: janus_stereo.run_optimization(ofn, seed_p, bud, bs_o, seed=sd_o, init_seed_and_scores=init_el, forbid_s2d_set=ban_set)),
                ("GraphGA_Stereo", lambda ofn, bud, bs_o, sd_o: run_graphga_stereo_optimization(ofn, seed_p, bud, bs_o, seed=sd_o, init_elites=init_el, forbid_s2d_set=ban_set)),
                ("GEAM_ICML24", lambda ofn, bud, bs_o, sd_o: run_geam_icml24_optimization(geam_init_vocab, ofn, bud, bs_o, seed=sd_o, device=device, init_elites=init_el, forbid_s2d_set=ban_set)),
            ]
            return new_ext if backfill_only else (core + new_ext)

        s2a_dict = task_out["strategy2a_same_dataset_predictor_optimization"]
        for m_name, opt_fn in _build_opt_roster(init_elites, seed_pool_task, banned_train_2d):
            if m_name in s2a_dict:
                continue
            s2a_seeds = []
            for sd in seeds:
                pred_evaluated: dict[str, float] = {}
                opt_fn(_make_pred_oracle(pred_evaluated), pred_opt_budget, pred_opt_bs, sd)
                uniq_ranked = [
                    s_cand
                    for s_cand, _p_sc in sorted(pred_evaluated.items(), key=lambda kv: kv[1], reverse=True)[:n_eval_final]
                ]
                s2a_seeds.append(summarize_batch_with_enantio_detail(uniq_ranked, banned_train_2d, detail_fn))
            s2a_dict[m_name] = average_seed_metrics(s2a_seeds)
            _save_report()
            mv = s2a_dict[m_name]
            print(f"  [S2A-PredOpt | {task_key} | {m_name}] Top1={mv['true_score_top1']} | Top10={mv['true_score_top10']} | Chiral={mv['chiral_mol_pct']}% | Gap={mv.get('enantio_gap_top10', 0.0)}", flush=True)

        # ======================================================================
        # STRATEGY 2B: ONLINE DIRECT-ORACLE OPTIMIZATION (EXACT MATCHED N CALLS)
        # ======================================================================
        online_bud = min(30, N_actual) if smoke else N_actual
        online_bs = 12 if smoke else (80 if online_bud >= 2000 else 36)
        req_init_k = 8 if smoke else (24 if online_bud <= 600 else 32)
        init_k = min(req_init_k, online_bs, online_bud)
        rem_bud = max(0, online_bud - init_k)
        init_online = [(ds_use[i]["smiles_iso"], float(ds_use[i]["target_score"])) for i in range(init_k)]
        seed_pool_online = [s for s, _ in init_online]
        ban_init_2d = {ds_use[i]["smiles_2d"] for i in range(init_k)}
        if task_key in ENANTIOPURE_EXPANDED_SPECS and ENANTIOPURE_EXPANDED_SPECS[task_key]["kind"] == "pdb_3d_stereoselective":
            em = Chem.MolFromSmiles(ENANTIOPURE_EXPANDED_SPECS[task_key]["eutomer_smiles"])
            ban_init_2d.add(Chem.MolToSmiles(em, canonical=True, isomericSmiles=False))

        s2b_dict = task_out["strategy2b_matched_budget_direct_oracle_optimization"]
        roster_2b = _build_opt_roster(init_online, seed_pool_online, ban_init_2d)

        for m_name, opt_fn_2b in roster_2b:
            if m_name in s2b_dict:
                continue
            s2b_seeds = []
            for sd in seeds:
                calls_used = [init_k]
                eval_records: list[tuple[str, float, float]] = []

                def _direct_capped_oracle(smis: list[str | None]) -> list[float]:
                    allow = max(0, online_bud - calls_used[0])
                    out_sc = [0.0] * len(smis)
                    if allow <= 0:
                        return out_sc
                    v_idx, v_smis = [], []
                    for ii, sm in enumerate(smis[:allow]):
                        calls_used[0] += 1
                        if not sm or "." in sm:
                            continue
                        mm = Chem.MolFromSmiles(sm)
                        if mm is None:
                            continue
                        s2d = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=False)
                        if s2d in ban_init_2d:
                            continue
                        siso = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=True)
                        v_idx.append(ii)
                        v_smis.append(siso)
                    if v_smis:
                        dets = detail_fn(v_smis)
                        for ii, siso, d_v in zip(v_idx, v_smis, dets):
                            sc_v = float(d_v["target_score"])
                            gp_v = float(d_v.get("enantio_gap", 0.0))
                            out_sc[ii] = sc_v
                            eval_records.append((siso, sc_v, gp_v))
                    return out_sc

                if rem_bud > 0:
                    opt_fn_2b(_direct_capped_oracle, rem_bud, min(online_bs, rem_bud), sd)
                assert calls_used[0] <= online_bud, f"Oracle budget exceeded: {calls_used[0]} > {online_bud}"

                uniq_ev: dict[str, tuple[float, float]] = {}
                for s_e, sc_e, gp_e in eval_records:
                    if s_e and (s_e not in uniq_ev or sc_e > uniq_ev[s_e][0]):
                        uniq_ev[s_e] = (sc_e, gp_e)
                ranked_u = sorted(uniq_ev.items(), key=lambda kv: kv[1][0], reverse=True)
                top_smis = [s for s, _ in ranked_u[:32]]
                top_scs = [v[0] for _, v in ranked_u]
                top_gaps = [v[1] for _, v in ranked_u[:10]]
                sas_t, ch_c = [], 0
                for s_t in top_smis[:10]:
                    mt = Chem.MolFromSmiles(s_t)
                    if mt is not None:
                        sas_t.append(float(sascorer.calculateScore(mt)))
                        if Chem.FindMolChiralCenters(mt, includeUnassigned=False, useLegacyImplementation=False):
                            ch_c += 1
                s2b_seeds.append({
                    "oracle_calls_used": float(calls_used[0]),
                    "unique_valid_generated": float(len(uniq_ev)),
                    "true_score_top1": round(top_scs[0], 4) if top_scs else 0.0,
                    "true_score_top10": round(float(np.mean(top_scs[:10])), 4) if top_scs else 0.0,
                    "enantio_gap_top10": round(float(np.mean(top_gaps)), 4) if top_gaps else 0.0,
                    "top10_chiral_pct": round(100.0 * ch_c / max(1, len(top_smis[:10])), 2) if top_smis else 0.0,
                    "top10_sa_mean": round(float(np.mean(sas_t)), 3) if sas_t else 5.0,
                    "top32_diversity": compute_intdiv1(top_smis),
                })
            s2b_dict[m_name] = average_seed_metrics(s2b_seeds)
            _save_report()
            mv = s2b_dict[m_name]
            print(f"  [S2B-DirectOpt | {task_key} | {m_name}] Calls={mv['oracle_calls_used']} | Top1={mv['true_score_top1']} | Top10={mv['true_score_top10']} | Gap={mv['enantio_gap_top10']}", flush=True)

        task_out["completed"] = True
        task_out["elapsed_seconds"] = round(time.time() - t_task, 2)
        _save_report()

    report["total_elapsed_seconds"] = round(time.time() - t_start, 2)
    _save_report()
    exp_oracles.close()
    print(f"\n[EXPANDED_FAIR_SHARD_DONE] Saved {rep_path} in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
