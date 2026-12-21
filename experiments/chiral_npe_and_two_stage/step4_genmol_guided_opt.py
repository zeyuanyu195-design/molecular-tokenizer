"""Step 4A: GenMol-Style Privileged Motif Mining + Fragment-Constrained Evolutionary Optimization.

Directly reuses the trained Two-Stage Permutation-Invariant models (`model1_best.pt` + `model2_best.pt`
+ `vocab_3k.json` + `encoded_train.pkl`) with ZERO retraining required:
1. Scores the training split on 3 drug-discovery tasks (`qed`, `plogp_drug`, `osimertinib_mpo`).
2. Mines Top-1% enriched multi-atom ported motifs (`B_high`) and a neutral random control pool.
3. Runs 4 strictly controlled conditions under an identical evaluation budget (`--budget 2560` default):
   - `unconstrained`    : pure de novo + fragment-remasking evolution (no fixed motif seed)
   - `random_k1`        : anchored on 1 neutral/random multi-atom motif + remasking evolution
   - `enriched_k1`      : anchored on 1 high-enrichment motif from `B_high` + remasking evolution
   - `enriched_pair_k2` : anchored on 2 complementary high-enrichment motifs simultaneously in the
                          unordered set (unique capability of zero-positional-encoding two-stage SAFE)
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import pickle
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

from batched_inference import (
    CondMaskedSetDiffusion,
    batched_plusplus_decode,
    batched_sample_fragment_sets,
)
from models import (
    MODEL_PRESETS,
    MaskedSetDiffusion,
    PortPointerAssembler,
    extract_template_port_metadata,
    get_amp_dtype,
    precompute_vocab_port_vectors,
    resolve_device,
)
from oracles_and_mining import (
    TASK_NAMES,
    PropertyOracleSuite,
    clean_template_submol,
    compute_internal_diversity,
    mine_privileged_motifs,
    score_training_corpus_cached,
)

RDLogger.DisableLog("rdApp.*")

CONDITIONS = ("unconstrained", "random_k1", "enriched_k1", "enriched_pair_k2")


def select_diverse_elites(
    pool: list[dict[str, Any]],
    max_elites: int = 32,
    max_sim: float = 0.88,
) -> list[dict[str, Any]]:
    """Select up to `max_elites` highest-scoring unique molecules with ECFP4 Tanimoto <= `max_sim`."""
    sorted_pool = sorted(pool, key=lambda r: r["score"], reverse=True)
    chosen: list[dict[str, Any]] = []
    chosen_fps = []
    for rec in sorted_pool:
        if len(chosen) >= max_elites:
            break
        fp = rec["fp"]
        if chosen_fps:
            sims = DataStructs.BulkTanimotoSimilarity(fp, chosen_fps)
            if max(sims) > max_sim:
                continue
        chosen.append(rec)
        chosen_fps.append(fp)
    if len(chosen) < min(max_elites, len(sorted_pool)):
        chosen_smis = {r["smiles_2d"] for r in chosen}
        for rec in sorted_pool:
            if len(chosen) >= max_elites:
                break
            if rec["smiles_2d"] not in chosen_smis:
                chosen.append(rec)
                chosen_smis.add(rec["smiles_2d"])
    return chosen


def sample_anchor_pair(
    bank_ids: list[int],
    weights: list[float],
    meta: list[dict[str, Any]],
    rng: random.Random,
    max_pair_heavy: int = 26,
) -> list[int]:
    """Sample 2 distinct complementary enriched motifs with drug-like combined size & port count."""
    if len(bank_ids) < 2:
        return list(bank_ids)
    for _ in range(30):
        t1 = rng.choices(bank_ids, weights=weights, k=1)[0]
        t2 = rng.choices(bank_ids, weights=weights, k=1)[0]
        if t1 == t2:
            continue
        if meta[t1]["n_heavy"] + meta[t2]["n_heavy"] <= max_pair_heavy and meta[t1]["n_ports"] + meta[t2]["n_ports"] <= 6:
            return [int(t1), int(t2)]
    # Fallback: pick two lightest distinct motifs in bank
    light = sorted(set(bank_ids), key=lambda t: meta[t]["n_heavy"])
    return [int(light[0]), int(light[min(1, len(light) - 1)])]


def run_genmol_evolutionary_search(
    task: str,
    condition: str,
    seed: int,
    budget: int,
    round_size: int,
    model1: MaskedSetDiffusion | CondMaskedSetDiffusion,
    model2: PortPointerAssembler,
    meta: list[dict[str, Any]],
    submol_cache: list[Chem.Mol | None],
    bk_counts: np.ndarray,
    tot_ports: np.ndarray,
    emp_lengths: list[int],
    mining_info: dict[str, Any],
    oracle_suite: PropertyOracleSuite,
    train_smiles_2d: set[str],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    cond_vec: np.ndarray | None = None,
    cfg_scale: float = 0.0,
) -> dict[str, Any]:
    """Execute one controlled GenMol Fragment-Remasking evolutionary run under exact `budget`."""
    rng = random.Random(seed)
    n_rounds = max(1, math.ceil(budget / float(round_size)))

    enriched_recs = mining_info["enriched_bank"]
    random_recs = mining_info["random_control_pool"]

    enr_ids = [int(r["tid"]) for r in enriched_recs[:14]]
    enr_base_w = [max(float(r["enrichment"]), 1.0) for r in enriched_recs[:14]]
    dyn_bonus = Counter()

    rnd_ids = [int(r["tid"]) for r in random_recs]
    # For random_k1, fix a small subset of 6 random control motifs for this seed so it mimics picking random scaffolds
    seed_rnd_pool = rng.sample(rnd_ids, min(6, len(rnd_ids))) if rnd_ids else enr_ids[-3:]

    seen_unique: dict[str, dict[str, Any]] = {}
    top10_heap: list[tuple[float, str]] = []
    auc_curve_every_call: list[float] = []
    round_trajectory: list[dict[str, Any]] = []

    n_attempted = 0
    n_stage1_ok = 0
    n_valid_conn = 0
    n_anchor_retained = 0
    n_anchored_valid = 0

    elites: list[dict[str, Any]] = []
    t_start = time.time()

    for r_idx in range(n_rounds):
        cur_batch_n = min(round_size, budget - n_attempted)
        if cur_batch_n <= 0:
            break

        cur_enr_w = [w + 0.5 * dyn_bonus[tid] for tid, w in zip(enr_ids, enr_base_w)]
        specs: list[tuple[int, list[int]]] = []
        spec_anchors: list[list[int]] = []

        for i in range(cur_batch_n):
            use_elite = (r_idx > 0) and (len(elites) > 0) and (rng.random() < 0.80)
            if not use_elite:
                L_init = int(rng.choice(emp_lengths))
                if condition == "unconstrained":
                    anchors = []
                elif condition == "random_k1":
                    anchors = [int(rng.choice(seed_rnd_pool))]
                    L_init = max(L_init, 4)
                elif condition == "enriched_k1":
                    anchors = [int(rng.choices(enr_ids, weights=cur_enr_w, k=1)[0])]
                    L_init = max(L_init, 4)
                elif condition == "enriched_pair_k2":
                    max_ph = 18 if task == "qed" else 26
                    anchors = sample_anchor_pair(enr_ids, cur_enr_w, meta, rng, max_pair_heavy=max_ph)
                    L_init = min(L_init, 8) if task == "qed" else max(L_init, 5)
                else:
                    raise ValueError(f"Unknown condition: {condition}")
                max_L_cap = 10 if task == "qed" else 18
                L_init = min(max(L_init, len(anchors) + 2), max_L_cap)
                specs.append((L_init, list(anchors)))
                spec_anchors.append(anchors)
            else:
                parent = rng.choice(elites)
                anchors = list(parent["anchors"])
                rem_bag = list(parent["bag"])
                for a in anchors:
                    if a in rem_bag:
                        rem_bag.remove(a)
                # GenMol Fragment Remasking: retain 35%~65% of non-anchor fragments, remask the rest
                keep_frac = rng.uniform(0.35, 0.65)
                n_keep = int(round(len(rem_bag) * keep_frac))
                kept_other = rng.sample(rem_bag, n_keep) if n_keep > 0 and rem_bag else []
                fixed_now = anchors + kept_other
                delta_L = rng.choice([-1, 0, 0, 1])
                max_L_cap = 11 if task == "qed" else 18
                L_new = min(max(len(parent["bag"]) + delta_L, len(fixed_now) + 2, 3), max_L_cap)
                if len(fixed_now) > L_new - 2:
                    fixed_now = anchors + kept_other[:max(0, L_new - 2 - len(anchors))]
                specs.append((L_new, fixed_now))
                spec_anchors.append(anchors)

        # Stage 1: Batched Set Diffusion Unmasking
        sampled_bags = batched_sample_fragment_sets(
            model1=model1,
            specs=specs,
            bk_counts=bk_counts,
            tot_ports=tot_ports,
            rng=rng,
            device=device,
            temperature=0.85 if r_idx == 0 else 0.80,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            cond_vec=cond_vec,
            cfg_scale=cfg_scale,
        )

        valid_bag_indices = [i for i, bg in enumerate(sampled_bags) if bg is not None]
        n_stage1_ok += len(valid_bag_indices)
        bags_to_decode = [sampled_bags[i] for i in valid_bag_indices]  # type: ignore

        # Stage 2: Batched `++1` Pointer SAFE Assembly
        decoded_safes = batched_plusplus_decode(
            model2=model2,
            bags=bags_to_decode,
            meta=meta,
            rng=rng,
            device=device,
            temperature=0.15 if r_idx == 0 else 0.20,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        idx_to_safe = dict(zip(valid_bag_indices, decoded_safes))

        # Evaluate Oracle on all `cur_batch_n` budget slots
        for i in range(cur_batch_n):
            n_attempted += 1
            safe_str = idx_to_safe.get(i)
            anchors = spec_anchors[i]
            bag = sampled_bags[i]

            if safe_str:
                mol = Chem.MolFromSmiles(safe_str)
                if mol is not None:
                    smi_2d = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
                    if "." not in smi_2d:
                        n_valid_conn += 1
                        retained_ok = True
                        if anchors:
                            n_anchored_valid += 1
                            for a_tid in anchors:
                                sub = submol_cache[a_tid]
                                if sub is None or not mol.HasSubstructMatch(sub):
                                    retained_ok = False
                                    break
                            if retained_ok:
                                n_anchor_retained += 1

                        # Score valid connected molecule (for constrained modes, require anchor retention to enter elite pool)
                        props = oracle_suite.evaluate_mol(mol)
                        sc = float(props[task])
                        if smi_2d not in seen_unique and (retained_ok or not anchors):
                            smi_iso = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
                            rec = {
                                "smiles_2d": smi_2d,
                                "smiles_iso": smi_iso,
                                "safe_plusplus": safe_str,
                                "bag": list(bag or []),
                                "anchors": list(anchors),
                                "score": sc,
                                "qed": round(props["qed"], 4),
                                "plogp_drug": round(props["plogp_drug"], 4),
                                "osimertinib_mpo": round(props["osimertinib_mpo"], 4),
                                "sa": round(props["sa"], 3),
                                "logp": round(props["logp"], 3),
                                "mw": round(props["mw"], 2),
                                "novel": smi_2d not in train_smiles_2d,
                                "fp": fp,
                            }
                            seen_unique[smi_2d] = rec
                            if len(top10_heap) < 10:
                                heapq.heappush(top10_heap, (sc, smi_2d))
                            elif sc > top10_heap[0][0]:
                                heapq.heapreplace(top10_heap, (sc, smi_2d))

            if top10_heap:
                auc_curve_every_call.append(float(np.mean([x[0] for x in top10_heap])))
            else:
                auc_curve_every_call.append(float(mining_info["corpus_mean_score"]))

        # Update elites & dynamic privileged motif weights (GenMol closed loop)
        elites = select_diverse_elites(list(seen_unique.values()), max_elites=32, max_sim=0.88)
        for el in elites[:10]:
            for tid in set(el["bag"]):
                if tid in enr_ids:
                    dyn_bonus[tid] += 0.25

        cur_top10 = float(np.mean([x[0] for x in top10_heap])) if top10_heap else 0.0
        cur_top1 = max((x[0] for x in top10_heap), default=0.0)
        round_trajectory.append({
            "round": r_idx + 1,
            "oracle_calls": n_attempted,
            "top1": round(cur_top1, 4),
            "top10_mean": round(cur_top10, 4),
            "unique_valid_found": len(seen_unique),
        })

    all_ranked = sorted(seen_unique.values(), key=lambda r: r["score"], reverse=True)
    top1_score = float(all_ranked[0]["score"]) if all_ranked else 0.0
    top10_score = float(np.mean([r["score"] for r in all_ranked[:10]])) if all_ranked else 0.0
    top100_score = float(np.mean([r["score"] for r in all_ranked[:100]])) if all_ranked else 0.0
    auc_top10 = float(np.mean(auc_curve_every_call)) if auc_curve_every_call else 0.0
    int_div_100 = compute_internal_diversity([r["smiles_iso"] for r in all_ranked[:100]], max_eval=100)
    mean_sa_top10 = float(np.mean([r["sa"] for r in all_ranked[:10]])) if all_ranked else 0.0
    novel_rate_top100 = float(np.mean([1.0 if r["novel"] else 0.0 for r in all_ranked[:100]])) if all_ranked else 0.0

    top_molecules_clean = []
    for r in all_ranked[:10]:
        rc = {k: v for k, v in r.items() if k not in ("fp", "bag")}
        rc["num_fragments"] = len(r["bag"])
        rc["anchor_templates"] = [meta[a]["tsmi"] for a in r["anchors"]]
        top_molecules_clean.append(rc)

    return {
        "seed": seed,
        "budget": n_attempted,
        "wall_seconds": round(time.time() - t_start, 2),
        "stage1_balanced_rate": round(n_stage1_ok / max(n_attempted, 1), 4),
        "valid_connected_rate": round(n_valid_conn / max(n_attempted, 1), 4),
        "anchor_retention_of_valid_rate": round(n_anchor_retained / max(n_anchored_valid, 1), 4) if n_anchored_valid > 0 else 1.0,
        "top1": round(top1_score, 4),
        "top10_mean": round(top10_score, 4),
        "top100_mean": round(top100_score, 4),
        "auc_top10": round(auc_top10, 4),
        "internal_diversity_top100": round(int_div_100, 4),
        "mean_sa_top10": round(mean_sa_top10, 3),
        "novelty_rate_top100": round(novel_rate_top100, 4),
        "trajectory": round_trajectory,
        "top10_molecules": top_molecules_clean,
    }


def aggregate_seed_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = (
        "top1", "top10_mean", "top100_mean", "auc_top10",
        "internal_diversity_top100", "mean_sa_top10", "novelty_rate_top100",
        "valid_connected_rate", "anchor_retention_of_valid_rate",
    )
    agg: dict[str, Any] = {"num_seeds": len(runs)}
    for k in keys:
        vals = [float(r[k]) for r in runs]
        agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        agg[f"{k}_std"] = round(float(np.std(vals)), 4)

    # Mean trajectory across seeds
    n_rounds = min(len(r["trajectory"]) for r in runs)
    mean_traj = []
    for ri in range(n_rounds):
        mean_traj.append({
            "round": runs[0]["trajectory"][ri]["round"],
            "oracle_calls": runs[0]["trajectory"][ri]["oracle_calls"],
            "top1_mean": round(float(np.mean([r["trajectory"][ri]["top1"] for r in runs])), 4),
            "top10_mean": round(float(np.mean([r["trajectory"][ri]["top10_mean"] for r in runs])), 4),
        })
    agg["mean_trajectory"] = mean_traj
    best_run = max(runs, key=lambda r: r["top10_mean"])
    agg["best_seed_top10_molecules"] = best_run["top10_molecules"]
    agg["per_seed_runs"] = runs
    return agg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=Path("outputs/run_full"), help="Directory containing vocab_3k.json, encoded_train.pkl, model1_best.pt, model2_best.pt")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output folder (defaults to <work-dir>/genmol_opt)")
    ap.add_argument("--tasks", nargs="+", default=list(TASK_NAMES), choices=list(TASK_NAMES))
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--budget", type=int, default=2560, help="Total Oracle molecule evaluations per run")
    ap.add_argument("--round-size", type=int, default=256, help="Molecules evaluated per evolutionary round")
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303], help="Random seeds per (task, condition)")
    ap.add_argument("--max-train-mine", type=int, default=0, help="Limit training molecules scored for mining (0 = full 715k)")
    ap.add_argument("--workers", type=int, default=16, help="CPU workers for initial training-corpus Oracle scoring")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir or (args.work_dir / "genmol_opt")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    amp_enabled, amp_dtype = get_amp_dtype(device, not args.no_amp)

    vocab_json = json.loads((args.work_dir / "vocab_3k.json").read_text(encoding="utf-8"))
    meta = extract_template_port_metadata(vocab_json)
    submol_cache = [clean_template_submol(m["tsmi"]) for m in meta]
    bk_counts, tot_ports, _, static_feats = precompute_vocab_port_vectors(meta)

    with open(args.work_dir / "encoded_train.pkl", "rb") as f:
        raw_train = pickle.load(f)

    train_smiles_2d = {x["smiles_2d"] for x in raw_train}
    mine_items = raw_train[:args.max_train_mine] if args.max_train_mine > 0 else raw_train
    emp_lengths = [len(x["tids"]) for x in mine_items if 4 <= len(x["tids"]) <= 16]
    if not emp_lengths:
        emp_lengths = [6, 8, 10, 12]

    cache_name = f"train_oracle_scores_{len(mine_items)}.npz"
    oracle_suite, score_arrays = score_training_corpus_cached(
        mine_items, out_dir / cache_name, workers=args.workers
    )

    # Load pretrained Model 1 & Model 2
    ckpt1 = torch.load(args.work_dir / "model1_best.pt", map_location=device, weights_only=True)
    m1_cfg = MODEL_PRESETS[ckpt1["preset"]]
    model1 = MaskedSetDiffusion(
        vocab_size=len(vocab_json),
        d_model=m1_cfg["m1_d"],
        nhead=m1_cfg["m1_heads"],
        n_layers=m1_cfg["m1_layers"],
        static_frag_feats=static_feats,
    ).to(device)
    model1.load_state_dict(ckpt1["state_dict"])
    model1.eval()

    ckpt2 = torch.load(args.work_dir / "model2_best.pt", map_location=device, weights_only=True)
    m2_cfg = MODEL_PRESETS[ckpt2["preset"]]
    model2 = PortPointerAssembler(
        vocab_size=len(vocab_json),
        d_model=m2_cfg["m2_d"],
        n_layers=m2_cfg["m2_layers"],
        nhead=m2_cfg["m2_heads"],
    ).to(device)
    model2.load_state_dict(ckpt2["state_dict"])
    model2.eval()

    print(f"[Step 4A] Loaded Model 1 ({ckpt1['preset']}) & Model 2 ({ckpt2['preset']}) on {device} (AMP={amp_enabled})", flush=True)

    full_report: dict[str, Any] = {
        "mode": "step4a_zero_shot_genmol_evolution",
        "device": str(device),
        "budget_per_run": args.budget,
        "round_size": args.round_size,
        "seeds": args.seeds,
        "train_molecules_mined": len(mine_items),
        "tasks": {},
    }

    t_all = time.time()
    for task in args.tasks:
        mining_info = mine_privileged_motifs(mine_items, score_arrays[task], meta)
        print(
            f"\n=== Task: {task} | Train mean={mining_info['corpus_mean_score']:.4f} | "
            f"Top-1% mean={mining_info['top_1pct_mean_score']:.4f} | "
            f"Top enriched motif: {mining_info['enriched_bank'][0]['template_smiles']} (enr={mining_info['enriched_bank'][0]['enrichment']}x) ===",
            flush=True,
        )
        cond_results = {}
        for cond in args.conditions:
            seed_runs = []
            for sd in args.seeds:
                res = run_genmol_evolutionary_search(
                    task=task,
                    condition=cond,
                    seed=sd,
                    budget=args.budget,
                    round_size=args.round_size,
                    model1=model1,
                    model2=model2,
                    meta=meta,
                    submol_cache=submol_cache,
                    bk_counts=bk_counts,
                    tot_ports=tot_ports,
                    emp_lengths=emp_lengths,
                    mining_info=mining_info,
                    oracle_suite=oracle_suite,
                    train_smiles_2d=train_smiles_2d,
                    device=device,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                )
                seed_runs.append(res)
                print(
                    f"  [{task} | {cond:16s} | seed={sd}] Top1={res['top1']:.4f} | Top10={res['top10_mean']:.4f} | "
                    f"AUC10={res['auc_top10']:.4f} | Div={res['internal_diversity_top100']:.3f} | "
                    f"SA={res['mean_sa_top10']:.2f} | Valid={res['valid_connected_rate']*100:.1f}% | "
                    f"Ret={res['anchor_retention_of_valid_rate']*100:.1f}% ({res['wall_seconds']:.1f}s)",
                    flush=True,
                )
            cond_results[cond] = aggregate_seed_runs(seed_runs)

        full_report["tasks"][task] = {
            "mining": mining_info,
            "conditions": cond_results,
        }

    full_report["total_wall_seconds"] = round(time.time() - t_all, 2)
    out_file = out_dir / "genmol_step4a_report.json"
    out_file.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Step 4A] Saved complete report to {out_file} ({full_report['total_wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
