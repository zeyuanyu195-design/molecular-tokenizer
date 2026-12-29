"""Backfill the 32 Missing Cells in `fair_comparison_full_report.json` Under Exact Round-1 Protocol.

Fills every remaining `--` cell in the dual-track benchmark matrix without touching any existing evaluated cells:
  1. Track 1 — Standard Conditional Generation (`0` test-time scoring calls, `20` cells = `4 models x 5 tasks`):
     - Models (`4`): `SAFE_GPT_87M`, `DeFoG_ICML25`, `ChiDFM_ChiralFlow`, `SE3_Chiral_MiDi`
     - Tasks (`5`):
         * `stereoatlas_bace1` (`N = 624`, `n_cond_gen = 80`)
         * `quantum_cd_n1000`  (`N = 1,000`, `n_cond_gen = 48`)
         * `quantum_cd_n200`   (`N = 200`, `n_cond_gen = 48`)
         * `smina_4lde_n1000`  (`N = 1,000`, `n_cond_gen = 32`)
         * `smina_4lde_n100`   (`N = 100`, `n_cond_gen = 32`)
  2. Track 2 — Matched-Budget Direct Scoring-Function Optimization (`online calls <= N`, `12` cells = `6 models x 2 tasks`):
     - Models (`6`): `SAFE_GPT_87M`, `f_RAG_NeurIPS24`, `Saturn_Stereo`, `JANUS_Stereo`, `GraphGA_Stereo`, `GEAM_ICML24`
     - Tasks (`2`):
         * `quantum_cd_n200`   (`online_bud = 200`, `init_k = 20`, `online_bs = 40`, `rem_bud = 180`)
         * `smina_4lde_n100`   (`online_bud = 100`, `init_k = 20`, `online_bs = 25`, `rem_bud = 80`)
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
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "upstream") not in sys.path:
    sys.path.insert(0, str(HERE / "upstream"))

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
from extended_3d_baselines import (  # noqa: E402
    SafeGPT3DBundle,
    build_zero_leakage_geam_vocab,
)
from lit2026_external_models import (  # noqa: E402
    build_or_load_atom_graph_corpus,
    train_or_load_atom_graph_model,
)
from models import get_amp_dtype  # noqa: E402
from module3_baselines import (  # noqa: E402
    OfficialPNASJanusAdapter,
    OfficialPNASReinventAdapter,
)
from oracles_and_mining import sascorer  # noqa: E402
from oracles_chiral_benchmarks import ParallelChiralOracleSuite  # noqa: E402
from run_fair_conditional_vs_optimization_h100 import (  # noqa: E402
    average_seed_metrics,
    compute_intdiv1,
    get_cgroup_workers,
    summarize_generated_batch,
)
from suites_3def_and_hsf import StereoAtlasChiralCliffOracle  # noqa: E402


S1_BACKFILL_MODELS = [
    "SAFE_GPT_87M",
    "DeFoG_ICML25",
    "ChiDFM_ChiralFlow",
    "SE3_Chiral_MiDi",
]

S2B_BACKFILL_MODELS = [
    "SAFE_GPT_87M",
    "f_RAG_NeurIPS24",
    "Saturn_Stereo",
    "JANUS_Stereo",
    "GraphGA_Stereo",
    "GEAM_ICML24",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mol-root", type=Path, required=True)
    ap.add_argument("--stereogen-root", type=Path, required=True)
    ap.add_argument("--mod2-dir", type=Path, required=True)
    ap.add_argument("--labeled-bundle", type=Path, required=True)
    ap.add_argument("--stereoatlas-json", type=Path, required=True)
    ap.add_argument("--defog-ckpt", type=Path, required=True)
    ap.add_argument("--chidfm-ckpt", type=Path, required=True)
    ap.add_argument("--se3midi-ckpt", type=Path, required=True)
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

    # 1. Load exact Round-1 datasets & ChEMBL-35 splits BEFORE initializing CUDA
    with gzip.open(args.labeled_bundle, "rb") as gz:
        labeled_bundle = pickle.load(gz)
    with gzip.open(args.mod2_dir / "cache" / "chiral_npe_aligned_splits_v1.pkl.gz", "rb") as gz:
        aligned_splits = pickle.load(gz)
    chembl_train = aligned_splits["train"]

    bace1_ds = labeled_bundle["stereoatlas_wetlab"]["BACE1"]
    qcd_ds = labeled_bundle["quantum_cd"]
    s4lde_ds = labeled_bundle["smina_4lde"]
    qcd_mean = float(np.mean([float(r["target_score"]) for r in qcd_ds]))
    s4lde_mean = float(np.mean([float(r["target_score"]) for r in s4lde_ds]))
    print(
        f"[DatasetVerify] chembl_train={len(chembl_train)} | "
        f"BACE1={len(bace1_ds)} | quantum_cd={len(qcd_ds)} (mean={qcd_mean:.4f}) | "
        f"smina_4lde={len(s4lde_ds)} (mean={s4lde_mean:.4f})",
        flush=True,
    )
    assert len(bace1_ds) == 624, f"Expected BACE1 N=624, got {len(bace1_ds)}"
    assert len(qcd_ds) == 1000, f"Expected quantum_cd N=1000, got {len(qcd_ds)}"
    assert len(s4lde_ds) == 1000, f"Expected smina_4lde N=1000, got {len(s4lde_ds)}"
    assert abs(qcd_mean - 35.5812) < 0.02, f"quantum_cd mean mismatch: {qcd_mean}"
    assert abs(s4lde_mean - 8.6530) < 0.10, f"smina_4lde mean mismatch: {s4lde_mean}"
    assert sum(int(r.get("is_chiral", 0)) for r in qcd_ds) == 256
    assert sum(int(r.get("is_chiral", 0)) for r in s4lde_ds) == 234

    c3d_cache_name = "pretrain_3d_chiral_smoke.pkl" if smoke else "pretrain_3d_chiral_cache.pkl"
    pretrain_3d_cache = build_or_load_3d_chiral_pretrain_cache(
        chembl_train,
        args.out_dir / c3d_cache_name,
        max_mols=(1200 if smoke else 18000),
        workers=workers,
    )

    ext_dir = args.mol_root / "ext_models"
    tart_data_dir = ext_dir / "Tartarus" / "tartarus" / "data"
    oracle_suite = ParallelChiralOracleSuite(args.stereogen_root, tart_data_dir, workers=workers)

    sa_raw = json.loads(args.stereoatlas_json.read_text(encoding="utf-8"))
    bace1_recs = next(v for v in sa_raw.values() if v and v[0]["target_short"] == "BACE1")
    bace1_oracle = StereoAtlasChiralCliffOracle("CHEMBL4822", "BACE1", bace1_recs)

    def _true_cd(smis: list[str]) -> list[float]:
        ds = oracle_suite.batch_score_cd(smis, racemic_fill_unassigned=False, seed=2026)
        return [max(0.0, float(d["max_pos_rot_vel"])) + 0.01 * max(0.0, float(d["cd_uv_210_380"])) for d in ds]

    def _true_4lde(smis: list[str]) -> list[float]:
        return [float(v) for v in oracle_suite.batch_score_smina(smis, "4LDE", racemic_fill_unassigned=True, seed=30624700)]

    def _true_bace1(smis: list[str]) -> list[float]:
        ds = bace1_oracle.score_batch(smis, set())
        return [float(d["pchembl_synth"]) for d in ds]

    if args.prepare_shared_only:
        # Smoke-verify physical quantum CD (`xtb4stda + stda_v1.6.3 + g_spec`) & 3D docking (`smina.static`) on 1 chiral molecule
        test_smi = "CC(C)(C)NC[C@H](O)c1ccc(O)c(CO)c1"
        cd_v = _true_cd([test_smi])[0]
        s4_v = _true_4lde([test_smi])[0]
        b1_v = _true_bace1([test_smi])[0]
        print(f"[OracleVerify] Levalbuterol CD={cd_v:.3f} | 4LDE={s4_v:.3f} | BACE1[0]={b1_v:.3f}", flush=True)
        assert cd_v > 0.0, f"xtb4stda/stda failed: cd_v={cd_v}"
        assert s4_v > 0.0, f"smina.static failed on 4LDE: s4_v={s4_v}"
        assert b1_v > 0.0, f"BACE1 oracle failed: b1_v={b1_v}"

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype = get_amp_dtype(device, True)
    print(
        f"[Backfill32 | shard={args.shard_tag}] Device={device} (amp={amp_dtype}) | "
        f"smoke={smoke} | workers={workers}",
        flush=True,
    )

    atom_cache_name = "atom_graph_marginals_smoke.pkl" if smoke else "atom_graph_marginals_cache.pkl"
    atom_corpus = build_or_load_atom_graph_corpus(
        chembl_train,
        args.out_dir / atom_cache_name,
        max_mols=(2500 if smoke else 40000),
        max_atoms=44,
    )
    defog_path = (args.out_dir / "defog_smoke.pt") if smoke else args.defog_ckpt
    defog_net, _ = train_or_load_atom_graph_model(
        "defog", atom_corpus, defog_path, device, epochs=(2 if smoke else 10),
    )
    defog_sd = copy.deepcopy(defog_net.state_dict())
    del defog_net

    chidfm_path = (args.out_dir / "chidfm_smoke.pt") if smoke else args.chidfm_ckpt
    se3midi_path = (args.out_dir / "se3midi_smoke.pt") if smoke else args.se3midi_ckpt
    chidfm_sd, se3midi_sd = pretrain_or_load_chidfm_and_se3midi(
        pretrain_3d_cache,
        chidfm_path,
        se3midi_path,
        device,
        epochs=(2 if smoke else 22),
    )

    if args.prepare_shared_only:
        if getattr(oracle_suite, "_pool", None) is not None:
            oracle_suite._pool.close()
            oracle_suite._pool.join()
        print(f"[SHARED_PREFLIGHT_DONE] All shared caches, checkpoints, and physical oracles verified in {time.time()-t_start:.1f}s", flush=True)
        return

    sg_bundle = SafeGPT3DBundle(ext_dir, device)
    reinv_stereo = OfficialPNASReinventAdapter(args.stereogen_root, stereo=True, device=device)
    janus_stereo = OfficialPNASJanusAdapter(args.stereogen_root, stereo=True)
    geam_init_vocab = build_zero_leakage_geam_vocab(
        [r["smiles_iso"] for r in chembl_train[:1500]], max_init=240,
    )

    rep_name = f"backfill_32cells_smoke_{args.shard_tag}.json" if smoke else f"backfill_32cells_{args.shard_tag}.json"
    rep_path = args.out_dir / rep_name
    report: dict[str, Any] = {
        "protocol_summary": {
            "seeds": seeds,
            "s1_backfill_models": S1_BACKFILL_MODELS,
            "s2b_backfill_models": S2B_BACKFILL_MODELS,
        },
        "tasks": {},
    }
    if not smoke and rep_path.is_file():
        try:
            prev = json.loads(rep_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("tasks"), dict):
                report["tasks"].update(prev["tasks"])
                print(f"[Resume] Loaded existing shard tasks: {list(report['tasks'].keys())}", flush=True)
        except Exception:
            pass

    def _save_report() -> None:
        tmp = rep_path.parent / f"{rep_path.name}.tmp.{os.getpid()}"
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(rep_path)

    # Exact 5 Round-1 task specifications matching `run_fair_conditional_vs_optimization_h100.py`
    task_specs = [
        ("stereoatlas_bace1", "StereoAtlas BACE1 Wet-Lab Enantiomer Dataset (Matched N=624)", bace1_ds, _true_bace1, len(bace1_ds), False, 80),
        ("quantum_cd_n1000", "Quantum Circular Dichroism (xtb + sTDA, Matched N=1,000 Labeled Set)", qcd_ds, _true_cd, 1000, False, 48),
        ("quantum_cd_n200", "Quantum Circular Dichroism (xtb + sTDA, Matched N=200 Direct vs Labeled)", qcd_ds, _true_cd, 200, True, 48),
        ("smina_4lde_n1000", "4LDE beta2-AR 3D Pocket Docking (smina, Matched N=1,000 Labeled Set)", s4lde_ds, _true_4lde, 1000, False, 32),
        ("smina_4lde_n100", "4LDE beta2-AR 3D Pocket Docking (smina, Matched N=100 Direct vs Labeled)", s4lde_ds, _true_4lde, 100, True, 32),
    ]

    cond_epochs = 2 if smoke else 32
    only_set = {x.strip() for x in args.only_tasks.split(",") if x.strip()}

    for task_key, task_title, full_ds, true_fn, budget_n, run_direct_online, full_n_cond_gen in task_specs:
        if only_set and task_key not in only_set:
            continue
        if not smoke and task_key in report["tasks"] and report["tasks"][task_key].get("completed"):
            print(f"\n[Skip] {task_key} already completed in checkpoint.", flush=True)
            continue

        ds_use = full_ds[: min(len(full_ds), 120 if smoke else budget_n)]
        N_actual = len(ds_use)
        n_cond_gen = 16 if smoke else full_n_cond_gen
        t_task = time.time()
        print(f"\n==================== BACKFILL TASK: {task_key} | Matched N={N_actual} | run_s2b={run_direct_online} ====================", flush=True)

        # Exact deterministic 90/10 scaffold split from Round 1 (`random.Random(202600 + len(task_key))`)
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

        y_tr = np.asarray([float(r["target_score"]) for r in tr_items], dtype=np.float32)
        sa_tr = np.asarray([float(r["sa"]) for r in tr_items], dtype=np.float32)
        y_mean, y_std = float(np.mean(y_tr)), max(1e-4, float(np.std(y_tr)))
        sa_mean, sa_std = float(np.mean(sa_tr)), max(1e-4, float(np.std(sa_tr)))

        def _make_cond(items_l: list[dict[str, Any]]) -> np.ndarray:
            ys = np.asarray([(float(r["target_score"]) - y_mean) / y_std for r in items_l], dtype=np.float32)
            ss = np.asarray([-(float(r["sa"]) - sa_mean) / sa_std for r in items_l], dtype=np.float32)
            return np.stack([np.clip(ys, -3.0, 4.0), np.clip(ss, -3.0, 3.0)], axis=1)

        tr_cond = _make_cond(tr_items)
        z_tar_y = min(3.0, max(2.2, (float(np.percentile(y_tr, 99)) - y_mean) / y_std + 0.5))
        z_tar_sa = float(-(2.6 - sa_mean) / sa_std)
        target_cond = np.asarray([z_tar_y, z_tar_sa], dtype=np.float32)

        task_out = report["tasks"].get(task_key, {
            "title": task_title,
            "matched_label_or_oracle_budget_N": N_actual,
            "target_condition_z": [round(float(z_tar_y), 3), round(float(z_tar_sa), 3)],
            "strategy1_standard_conditional_generation": {},
            "strategy2b_matched_budget_direct_oracle_optimization": {},
        })
        report["tasks"][task_key] = task_out

        # ======================================================================
        # TRACK 1: 4 Conditional Baselines (`0` test-time scoring calls)
        # ======================================================================
        s1_dict = task_out["strategy1_standard_conditional_generation"]

        if "SAFE_GPT_87M" not in s1_dict:
            t0 = time.time()
            draws = finetune_and_sample_safegpt_87m_cond(
                sg_bundle, tr_items, tr_cond, target_cond, 1.8, cond_epochs,
                n_cond_gen, seeds, device, amp_enabled, amp_dtype,
            )
            s1_dict["SAFE_GPT_87M"] = average_seed_metrics(
                [summarize_generated_batch(draws[sd], banned_train_2d, true_fn) for sd in seeds]
            )
            _save_report()
            mv = s1_dict["SAFE_GPT_87M"]
            print(f"  [S1 | {task_key} | SAFE_GPT_87M | {time.time()-t0:.1f}s] Valid={mv['strict_single_valid_pct']}% | Chiral={mv['chiral_mol_pct']}% | Top10={mv['true_score_top10']}", flush=True)

        if "DeFoG_ICML25" not in s1_dict:
            t0 = time.time()
            draws = finetune_and_sample_defog_cond(
                defog_sd, atom_corpus["x_marg"], atom_corpus["e_marg"],
                tr_items, tr_cond, target_cond, 1.8, cond_epochs,
                n_cond_gen, seeds, device, amp_enabled, amp_dtype,
                sample_steps=(18 if smoke else 45),
            )
            s1_dict["DeFoG_ICML25"] = average_seed_metrics(
                [summarize_generated_batch(draws[sd], banned_train_2d, true_fn) for sd in seeds]
            )
            _save_report()
            mv = s1_dict["DeFoG_ICML25"]
            print(f"  [S1 | {task_key} | DeFoG_ICML25 | {time.time()-t0:.1f}s] Valid={mv['strict_single_valid_pct']}% | Chiral={mv['chiral_mol_pct']}% | Top10={mv['true_score_top10']}", flush=True)

        if "ChiDFM_ChiralFlow" not in s1_dict or "SE3_Chiral_MiDi" not in s1_dict:
            items_3d, cs_3d, n_pool_3d = encode_task_3d_chiral_items(
                tr_items, tr_cond, max_encode=(80 if smoke else 1500),
            )
            if "ChiDFM_ChiralFlow" not in s1_dict:
                t0 = time.time()
                draws = finetune_and_sample_chidfm_cond(
                    chidfm_sd, pretrain_3d_cache, items_3d, cs_3d, n_pool_3d,
                    target_cond, 1.8, cond_epochs, n_cond_gen, seeds, device,
                    sample_steps=(18 if smoke else 45),
                )
                s1_dict["ChiDFM_ChiralFlow"] = average_seed_metrics(
                    [summarize_generated_batch(draws[sd], banned_train_2d, true_fn) for sd in seeds]
                )
                _save_report()
                mv = s1_dict["ChiDFM_ChiralFlow"]
                print(f"  [S1 | {task_key} | ChiDFM_ChiralFlow | {time.time()-t0:.1f}s] Valid={mv['strict_single_valid_pct']}% | Chiral={mv['chiral_mol_pct']}% | Top10={mv['true_score_top10']}", flush=True)

            if "SE3_Chiral_MiDi" not in s1_dict:
                t0 = time.time()
                draws = finetune_and_sample_se3midi_cond(
                    se3midi_sd, pretrain_3d_cache, items_3d, cs_3d, n_pool_3d,
                    target_cond, 1.8, cond_epochs, n_cond_gen, seeds, device,
                    sample_steps=(20 if smoke else 50),
                )
                s1_dict["SE3_Chiral_MiDi"] = average_seed_metrics(
                    [summarize_generated_batch(draws[sd], banned_train_2d, true_fn) for sd in seeds]
                )
                _save_report()
                mv = s1_dict["SE3_Chiral_MiDi"]
                print(f"  [S1 | {task_key} | SE3_Chiral_MiDi | {time.time()-t0:.1f}s] Valid={mv['strict_single_valid_pct']}% | Chiral={mv['chiral_mol_pct']}% | Top10={mv['true_score_top10']}", flush=True)

        # ======================================================================
        # TRACK 2: 6 Optimization Baselines (`online calls <= N`, Round-1 budgets)
        # ======================================================================
        if run_direct_online:
            online_bud = min(24, N_actual) if smoke else N_actual
            online_bs = 12 if smoke else (100 if online_bud >= 2000 else (25 if online_bud <= 150 else 40))
            init_k = 8 if smoke else min(20 if online_bud <= 250 else 32, online_bs)
            rem_bud = max(0, online_bud - init_k)
            init_online = [(ds_use[i]["smiles_iso"], float(ds_use[i]["target_score"])) for i in range(init_k)]
            seed_pool_online = [s for s, _ in init_online]
            ban_init_2d = {ds_use[i]["smiles_2d"] for i in range(init_k)}

            opt_roster: list[tuple[str, Callable[[Callable[[list[str | None]], list[float]], int, int, int], Any]]] = [
                ("SAFE_GPT_87M", lambda ofn, bud, bs_o, sd_o: run_safegpt_87m_optimization(sg_bundle, ofn, bud, bs_o, seed=sd_o, init_elites=init_online, forbid_s2d_set=ban_init_2d)),
                ("f_RAG_NeurIPS24", lambda ofn, bud, bs_o, sd_o: run_frag_neurips24_optimization(sg_bundle, ofn, bud, bs_o, seed=sd_o, init_elites=init_online, forbid_s2d_set=ban_init_2d)),
                ("Saturn_Stereo", lambda ofn, bud, bs_o, sd_o: run_saturn_stereo_optimization(reinv_stereo, ofn, bud, bs_o, seed=sd_o, init_elites=init_online, forbid_s2d_set=ban_init_2d)),
                ("JANUS_Stereo", lambda ofn, bud, bs_o, sd_o: janus_stereo.run_optimization(ofn, seed_pool_online, bud, bs_o, seed=sd_o, init_seed_and_scores=init_online, forbid_s2d_set=ban_init_2d)),
                ("GraphGA_Stereo", lambda ofn, bud, bs_o, sd_o: run_graphga_stereo_optimization(ofn, seed_pool_online, bud, bs_o, seed=sd_o, init_elites=init_online, forbid_s2d_set=ban_init_2d)),
                ("GEAM_ICML24", lambda ofn, bud, bs_o, sd_o: run_geam_icml24_optimization(geam_init_vocab, ofn, bud, bs_o, seed=sd_o, device=device, init_elites=init_online, forbid_s2d_set=ban_init_2d)),
            ]

            s2b_dict = task_out["strategy2b_matched_budget_direct_oracle_optimization"]
            for m_name, opt_fn_2b in opt_roster:
                if m_name in s2b_dict:
                    continue
                t0 = time.time()
                s2b_seeds = []
                for sd in seeds:
                    calls_used = [init_k]
                    eval_records: list[tuple[str, float]] = []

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
                            scs = true_fn(v_smis)
                            for ii, siso, sc_v in zip(v_idx, v_smis, scs):
                                out_sc[ii] = float(sc_v)
                                eval_records.append((siso, float(sc_v)))
                        return out_sc

                    if rem_bud > 0:
                        opt_fn_2b(_direct_capped_oracle, rem_bud, min(online_bs, rem_bud), sd)
                    assert calls_used[0] <= online_bud, f"Oracle budget exceeded: {calls_used[0]} > {online_bud}"

                    uniq_ev: dict[str, float] = {}
                    for s_e, sc_e in eval_records:
                        if s_e and (s_e not in uniq_ev or sc_e > uniq_ev[s_e]):
                            uniq_ev[s_e] = sc_e
                    top_smis = [s for s, _ in sorted(uniq_ev.items(), key=lambda x: x[1], reverse=True)[:32]]
                    top_scs = sorted(uniq_ev.values(), reverse=True)
                    sas_t = []
                    ch_c = 0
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
                        "top10_chiral_pct": round(100.0 * ch_c / max(1, len(top_smis[:10])), 2) if top_smis else 0.0,
                        "top10_sa_mean": round(float(np.mean(sas_t)), 3) if sas_t else 5.0,
                        "top32_diversity": compute_intdiv1(top_smis),
                    })
                s2b_dict[m_name] = average_seed_metrics(s2b_seeds)
                _save_report()
                mv = s2b_dict[m_name]
                print(
                    f"  [S2B | {task_key} | {m_name} | {time.time()-t0:.1f}s] "
                    f"Calls={mv['oracle_calls_used']}/{online_bud} | Top1={mv['true_score_top1']} | "
                    f"Top10={mv['true_score_top10']} | ChiralTop10={mv['top10_chiral_pct']}%",
                    flush=True,
                )

        task_out["completed"] = True
        task_out["elapsed_seconds"] = round(time.time() - t_task, 2)
        _save_report()

    report["total_elapsed_seconds"] = round(time.time() - t_start, 2)
    _save_report()
    if getattr(oracle_suite, "_pool", None) is not None:
        oracle_suite._pool.close()
        oracle_suite._pool.join()
    print(f"\n[BACKFILL_32CELLS_DONE] Saved {rep_path} in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
