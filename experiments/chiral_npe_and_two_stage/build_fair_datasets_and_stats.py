"""Step 2: Comprehensive Dataset Distribution Statistics & Matched-Budget Labeled Dataset Builder.

Produces two clean, jargon-free artifacts for fair comparison between:
  (1) Standard Conditional Generation Training (Graph DiT style, trained on N labeled molecules, 0 oracle calls at test)
  (2) Molecular Structure Optimization (Predictor-guided on the exact same N labeled molecules, or Direct-Oracle capped at N calls)

Outputs in `--out-dir`:
  - `dataset_statistics_summary.json`: Exact molecule counts, heavy-atom distributions, chiral fractions,
    stereocenter distributions, token/motif lengths (`Original NPE`, `SAFE`, `Chiral NPE`), and property distributions
    across `ChEMBL-35`, `StereoAtlas (2026)`, `Wikipedia Enantiopure Drugs (26)`, and the 4 matched-budget tasks.
  - `fair_labeled_datasets_v1.pkl.gz`: Pre-encoded, strictly train-only labeled datasets:
      * `fp_albuterol` (`N = 5,000` oracle calls)
      * `fp_mestranol` (`N = 5,000` oracle calls)
      * `quantum_cd`   (`N = 1,000` Grimme `xtb4stda + stda_v1.6.3` quantum CD calls)
      * `smina_4lde`   (`N = 1,000` `smina.static` 3D crystal-pocket docking calls on human beta2-AR `4LDE`)
      * `stereoatlas_wetlab` (Real wet-lab stereoisomer pairs for `FXIa`, `BACE1`, `P2X7R`, `MDM2` pre-encoded)
"""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
if not hasattr(np, "_core"):
    import numpy.core as _np_core
    sys.modules.setdefault("numpy._core", _np_core)
    for _sub in ("multiarray", "numeric", "umath", "_multiarray_umath", "fromnumeric", "shape_base"):
        if hasattr(_np_core, _sub):
            sys.modules.setdefault(f"numpy._core.{_sub}", getattr(_np_core, _sub))

from rdkit import Chem, RDLogger
from rdkit.Chem import QED

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "upstream") not in sys.path:
    sys.path.insert(0, str(HERE / "upstream"))

from codec_chiral_npe import ChiralNPECodec  # noqa: E402
from codec_ported_safe import encode_with_merge_tree_backoff, segment_molecule_with_merge_tree  # noqa: E402
from oracles_and_mining import sascorer  # noqa: E402
from oracles_chiral_benchmarks import (  # noqa: E402
    ParallelChiralOracleSuite,
    score_chiral_rediscovery,
)
from run_module1_chiral_npe_benchmark import WIKI_ENANTIOPURE_26  # noqa: E402
from suites_3def_and_hsf import reconstruct_isomer_from_cip  # noqa: E402


def get_cgroup_workers(max_cap: int = 32) -> int:
    """Strictly respect SenseCore container `SENSECORE_CPU_CORES` (never call host 192-core `os.cpu_count()`)."""
    raw = os.environ.get("SENSECORE_CPU_CORES", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return min(max_cap, max(1, int(raw) - 1))
    return min(max_cap, 8)


def _summarize_num_array(vals: list[float] | np.ndarray, digits: int = 4) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0}
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), digits),
        "std": round(float(np.std(arr)), digits),
        "min": round(float(np.min(arr)), digits),
        "p10": round(float(np.percentile(arr, 10)), digits),
        "median": round(float(np.percentile(arr, 50)), digits),
        "p90": round(float(np.percentile(arr, 90)), digits),
        "p99": round(float(np.percentile(arr, 99)), digits),
        "max": round(float(np.max(arr)), digits),
    }


def _mol_stereo_worker(rec: tuple[str, int, int]) -> tuple[int, int, int, int, int, float, float, int]:
    """Compute `(n_heavy, n_chiral_centers, has_ez, len_npe_edge, len_npe_site, sa, qed, do_prop)`."""
    smi, len_edge, len_site = rec
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return (0, 0, 0, len_edge, len_site, -1.0, -1.0, 0)
    nh = int(m.GetNumHeavyAtoms())
    centers = Chem.FindMolChiralCenters(m, includeUnassigned=False, useLegacyImplementation=False)
    n_c = len(centers)
    has_ez = int(any(b.GetStereo() in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOE) for b in m.GetBonds()))
    return (nh, n_c, has_ez, len_edge, len_site, 0.0, 0.0, 1)


def _prop_and_safe_worker(smi: str) -> tuple[str, float, float, str | None, int]:
    """Compute `(smi, SA, QED, safe_achiral_str, safe_char_tokens)`."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return (smi, 5.0, 0.0, None, 0)
    try:
        sv = float(sascorer.calculateScore(m))
        qv = float(QED.qed(m))
    except Exception:
        sv, qv = 5.0, 0.0
    safe_s = None
    safe_len = 0
    try:
        import safe as sf
        s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        safe_s = sf.encode(s2d, canonical=True, ignore_stereo=True)
        if safe_s:
            safe_len = len(safe_s.split("."))
    except Exception:
        safe_s = None
    return (smi, sv, qv, safe_s, safe_len)


def compute_split_statistics(records: list[dict[str, Any]], pool: mp.pool.Pool, prop_sample_n: int = 15000) -> dict[str, Any]:
    tasks = [(r["smiles_iso"], int(len(r["x"])), int(len(r["port_tids"]))) for r in records]
    rows = pool.map(_mol_stereo_worker, tasks, chunksize=1024)
    valid_rows = [r for r in rows if r[7] == 1]
    nhs = [r[0] for r in valid_rows]
    ncs = [r[1] for r in valid_rows]
    ezs = [r[2] for r in valid_rows]
    l_edge = [r[3] for r in valid_rows]
    l_site = [r[4] for r in valid_rows]

    sc_bins = Counter()
    for c in ncs:
        if c == 0:
            sc_bins["0"] += 1
        elif c <= 4:
            sc_bins[str(c)] += 1
        else:
            sc_bins["5_plus"] += 1

    n_tot = max(1, len(valid_rows))
    rng = random.Random(2026)
    sub_recs = rng.sample(records, min(prop_sample_n, len(records)))
    prop_rows = pool.map(_prop_and_safe_worker, [r["smiles_iso"] for r in sub_recs], chunksize=256)
    sas = [p[1] for p in prop_rows]
    qeds = [p[2] for p in prop_rows]
    safe_frags = [p[4] for p in prop_rows if p[4] > 0]

    return {
        "n_molecules": len(valid_rows),
        "chiral_molecules_count": int(sum(1 for c in ncs if c >= 1)),
        "chiral_molecules_pct": round(100.0 * sum(1 for c in ncs if c >= 1) / n_tot, 2),
        "ez_double_bond_count": int(sum(ezs)),
        "ez_double_bond_pct": round(100.0 * sum(ezs) / n_tot, 2),
        "stereocenter_count_distribution": {
            k: {"count": int(sc_bins.get(k, 0)), "pct": round(100.0 * sc_bins.get(k, 0) / n_tot, 2)}
            for k in ("0", "1", "2", "3", "4", "5_plus")
        },
        "heavy_atoms": _summarize_num_array(nhs, 2),
        "npe_edge_tag_motifs_per_mol": _summarize_num_array(l_edge, 2),
        "chiral_npe_attachment_motifs_per_mol": _summarize_num_array(l_site, 2),
        "safe_brics_fragments_per_mol_sample": _summarize_num_array(safe_frags, 2),
        "sa_score_sample": _summarize_num_array(sas, 3),
        "qed_sample": _summarize_num_array(qeds, 3),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--aligned-cache", type=Path, required=True)
    ap.add_argument("--module1-report", type=Path, required=True)
    ap.add_argument("--stereoatlas-json", type=Path, required=True)
    ap.add_argument("--stereogen-root", type=Path, required=True)
    ap.add_argument("--token-prefix", type=Path, required=True)
    ap.add_argument("--vocab-3k", type=Path, required=True)
    ap.add_argument("--rings-file", type=Path, required=True)
    ap.add_argument("--merges-file", type=Path, required=True)
    ap.add_argument("--tartarus-data", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-fp", type=int, default=5000, help="Exact oracle budget N for Albuterol & Mestranol")
    ap.add_argument("--n-physics", type=int, default=1000, help="Exact oracle budget N for Quantum CD & 4LDE docking")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    workers = get_cgroup_workers(max_cap=32)
    print(f"[Step2-Stats] Starting with workers={workers} (SENSECORE_CPU_CORES={os.environ.get('SENSECORE_CPU_CORES')})", flush=True)

    with gzip.open(args.aligned_cache, "rb") as gz:
        splits = pickle.load(gz)
    train_recs = splits["train"]
    valid_recs = splits["valid"]
    test_recs = splits["test"]
    print(f"[Step2-Stats] Loaded aligned ChEMBL-35 splits: train={len(train_recs)}, valid={len(valid_recs)}, test={len(test_recs)}", flush=True)

    ctx = mp.get_context("fork") if sys.platform != "win32" else mp.get_context("spawn")
    with ctx.Pool(processes=workers) as pool:
        chembl_stats = {
            "train": compute_split_statistics(train_recs, pool, prop_sample_n=20000),
            "valid": compute_split_statistics(valid_recs, pool, prop_sample_n=10000),
            "test_aligned_le32": compute_split_statistics(test_recs, pool, prop_sample_n=len(test_recs)),
        }
    if args.module1_report.is_file():
        m1_rep = json.loads(args.module1_report.read_text(encoding="utf-8"))
        chembl_stats["test_full_89792_tokenizer_benchmark"] = m1_rep.get("suite1a_full_chembl35_test", {})

    # 2. Wikipedia 26 Clinical Enantiopure Drugs Statistics
    wiki_nhs, wiki_ncs = [], []
    n_sulfoxide = 0
    for name, cat, smi in WIKI_ENANTIOPURE_26:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        wiki_nhs.append(m.GetNumHeavyAtoms())
        cs = Chem.FindMolChiralCenters(m, includeUnassigned=False, useLegacyImplementation=False)
        wiki_ncs.append(len(cs))
        if "sulfoxide" in cat:
            n_sulfoxide += 1
    wiki_stats = {
        "n_drugs": len(WIKI_ENANTIOPURE_26),
        "fda_chiral_switch_count": sum(1 for _, c, _ in WIKI_ENANTIOPURE_26 if "chiral_switch" in c),
        "clinical_toxicity_or_selectivity_count": sum(1 for _, c, _ in WIKI_ENANTIOPURE_26 if "chiral_switch" not in c),
        "carbon_chiral_drugs": len(WIKI_ENANTIOPURE_26) - n_sulfoxide,
        "sulfoxide_chiral_drugs": n_sulfoxide,
        "heavy_atoms": _summarize_num_array(wiki_nhs, 2),
        "stereocenters_per_drug": _summarize_num_array(wiki_ncs, 2),
    }

    # 3. StereoAtlas (Scientific Data 2026, ChEMBL37) Wet-Lab Enantiomer Statistics & Encoding
    sa_raw = json.loads(args.stereoatlas_json.read_text(encoding="utf-8"))
    c_codec = ChiralNPECodec(str(args.token_prefix))
    rings = {ln.strip() for ln in args.rings_file.read_text(encoding="utf-8").splitlines() if ln.strip()}
    merges = {row[1]: int(row[2]) for ln in args.merges_file.read_text(encoding="utf-8").splitlines() if ln.strip() for row in [json.loads(ln)]}
    vocab_3k = json.loads(args.vocab_3k.read_text(encoding="utf-8"))
    vset = {e["template_smiles"] for e in vocab_3k}
    vmap = {e["template_smiles"]: int(e.get("id", i)) for i, e in enumerate(vocab_3k)}

    sc01_vp = HERE / "sc01_vocab_3k.json"
    port_remap = None
    if sc01_vp.is_file():
        sc01_vj = json.loads(sc01_vp.read_text(encoding="utf-8"))
        cand_map = [vmap[x["template_smiles"]] for x in sc01_vj]
        if any(i != cand_map[i] for i in range(len(cand_map))):
            port_remap = cand_map
            print("[Step2-Stats] Active port_remap from sc01_vocab_3k -> safe_data/vocab_3k", flush=True)

    def _encode_single_isomeric(smi_iso: str) -> dict[str, Any] | None:
        m = Chem.MolFromSmiles(smi_iso)
        if m is None or "." in smi_iso:
            return None
        enc_c = c_codec.encode(smi_iso)
        if enc_c is None or not (1 <= len(enc_c["node_types"]) <= 32):
            return None
        seg = segment_molecule_with_merge_tree(smi_iso, rings, merges)
        if seg is None:
            return None
        mol_k, top_g, tree, c_iso, c_2d = seg
        frecs, pairs, _bs, cov = encode_with_merge_tree_backoff(mol_k, top_g, tree, vset)
        if not cov or not (1 <= len(frecs) <= 32):
            return None
        p_tids = [vmap[r[0]] for r in frecs if r[0] in vmap]
        if len(p_tids) != len(frecs):
            return None
        try:
            import safe as sf
            safe_str = sf.encode(c_2d, canonical=True, ignore_stereo=True)
        except Exception:
            safe_str = None
        sv = float(sascorer.calculateScore(m))
        qv = float(QED.qed(m))
        return {
            "smiles_iso": c_iso,
            "smiles_2d": c_2d,
            "x": np.asarray(enc_c["node_types"], dtype=np.uint16),
            "edges": np.asarray(enc_c["edges"], dtype=np.uint8) if enc_c["edges"] else np.zeros((0, 7), dtype=np.uint8),
            "port_tids": np.asarray(p_tids, dtype=np.uint16),
            "port_pairs": pairs,
            "safe_2d": safe_str,
            "sa": sv,
            "qed": qv,
            "n_heavy": int(m.GetNumHeavyAtoms()),
        }

    sa_stats = {}
    sa_encoded_datasets: dict[str, list[dict[str, Any]]] = {}
    for tid, recs in sa_raw.items():
        t_short = recs[0]["target_short"]
        e_vals, d_vals, diffs, nhs_t = [], [], [], []
        enc_items = []
        for r in recs:
            se = reconstruct_isomer_from_cip(r["scaffold_smiles"], r["eutomer_cip"])
            sd = reconstruct_isomer_from_cip(r["scaffold_smiles"], r["distomer_cip"])
            if not (se and sd and se != sd):
                continue
            ye, yd = float(r["pchembl_eutomer"]), float(r["pchembl_distomer"])
            e_vals.append(ye)
            d_vals.append(yd)
            diffs.append(ye - yd)
            me = Chem.MolFromSmiles(se)
            if me is not None:
                nhs_t.append(me.GetNumHeavyAtoms())
            for s_iso, y_val, role in ((se, ye, "eutomer"), (sd, yd, "distomer")):
                er = _encode_single_isomeric(s_iso)
                if er is not None:
                    er["target_score"] = y_val
                    er["role"] = role
                    er["cliff_gap"] = ye - yd
                    enc_items.append(er)
        med_diff = float(np.median(diffs)) if diffs else 0.0
        sa_stats[t_short] = {
            "chembl_target_id": tid,
            "n_enantiomer_pairs": len(diffs),
            "n_wetlab_stereoisomers": 2 * len(diffs),
            "n_encoded_le32": len(enc_items),
            "heavy_atoms": _summarize_num_array(nhs_t, 2),
            "eutomer_pchembl": _summarize_num_array(e_vals, 3),
            "distomer_pchembl": _summarize_num_array(d_vals, 3),
            "delta_pchembl_cliff": _summarize_num_array(diffs, 3),
            "median_potency_fold_ratio": round(float(10.0 ** med_diff), 1),
        }
        sa_encoded_datasets[t_short] = enc_items
        print(f"[Step2-Stats] StereoAtlas {t_short}: {len(diffs)} pairs ({len(enc_items)} encoded), median fold={10.0**med_diff:.1f}x", flush=True)

    # 4. Build Strictly Matched-Budget Labeled Datasets from ChEMBL-35 Train
    # Filter drug-like candidates in train (`10 <= nh <= 34`, `1 <= L <= 24`)
    oracle_suite = ParallelChiralOracleSuite(
        stereogen_root=args.stereogen_root,
        tartarus_data_dir=args.tartarus_data,
        workers=workers,
    )

    pool_cands = []
    rng_pool = random.Random(20261222)
    idxs_all = list(range(len(train_recs)))
    rng_pool.shuffle(idxs_all)
    # Collect 12,000 clean drug-like candidates from ChEMBL-35 train
    for idx in idxs_all:
        r = train_recs[idx]
        if not (2 <= len(r["x"]) <= 22 and 2 <= len(r["port_tids"]) <= 26):
            continue
        smi = r["smiles_iso"]
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        nh = m.GetNumHeavyAtoms()
        if not (10 <= nh <= 34):
            continue
        pool_cands.append((r, m, nh))
        if len(pool_cands) >= max(args.n_fp * 2, 12000):
            break
    print(f"[Step2-Stats] Sampled {len(pool_cands)} clean train candidates in {time.time()-t0:.1f}s", flush=True)

    with ctx.Pool(processes=workers) as pool:
        prop_meta = pool.map(_prop_and_safe_worker, [c[0]["smiles_iso"] for c in pool_cands], chunksize=256)

    enriched_pool: list[dict[str, Any]] = []
    for (r, m, nh), (_sm, sv, qv, safe_s, _slen) in zip(pool_cands, prop_meta):
        cs = Chem.FindMolChiralCenters(m, includeUnassigned=False, useLegacyImplementation=False)
        item = dict(r)
        if port_remap is not None:
            item["port_tids"] = np.asarray([port_remap[int(t)] for t in r["port_tids"]], dtype=np.uint16)
        item["sa"] = float(sv)
        item["qed"] = float(qv)
        item["n_heavy"] = int(nh)
        item["is_chiral"] = int(len(cs) > 0)
        item["n_stereocenters"] = int(len(cs))
        item["safe_2d"] = safe_s
        enriched_pool.append(item)

    def _pack_labeled_set(sub: list[dict[str, Any]], scores: list[float], extra_fields: list[dict[str, float]] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        out_items = []
        for i, (it, sc) in enumerate(zip(sub, scores)):
            rec_new = dict(it)
            rec_new["target_score"] = float(sc)
            if extra_fields is not None:
                rec_new["score_details"] = extra_fields[i]
            out_items.append(rec_new)
        chiral_scs = [x["target_score"] for x in out_items if x["is_chiral"]]
        achiral_scs = [x["target_score"] for x in out_items if not x["is_chiral"]]
        st = {
            "exact_oracle_calls_used": len(out_items),
            "chiral_molecules_count": sum(x["is_chiral"] for x in out_items),
            "chiral_molecules_pct": round(100.0 * sum(x["is_chiral"] for x in out_items) / max(1, len(out_items)), 2),
            "score_all": _summarize_num_array([x["target_score"] for x in out_items], 4),
            "score_chiral_subset": _summarize_num_array(chiral_scs, 4),
            "score_achiral_subset": _summarize_num_array(achiral_scs, 4),
            "sa_score": _summarize_num_array([x["sa"] for x in out_items], 3),
            "qed": _summarize_num_array([x["qed"] for x in out_items], 3),
        }
        return out_items, st

    # Task A: `fp-albuterol` (N = 5,000 exact oracle calls)
    sub_alb = enriched_pool[:args.n_fp]
    alb_details = [score_chiral_rediscovery(x["smiles_iso"], "fp-albuterol", rng_seed=101 + i) for i, x in enumerate(sub_alb)]
    alb_scores = [d["direct_chiral_sim"] for d in alb_details]
    ds_alb, st_alb = _pack_labeled_set(sub_alb, alb_scores, alb_details)
    print(f"[Step2-Stats] Labeled fp-albuterol N={len(ds_alb)}: max={st_alb['score_all']['max']}, p99={st_alb['score_all']['p99']}", flush=True)

    # Task B: `fp-mestranol` (N = 5,000 exact oracle calls)
    sub_mes = enriched_pool[500:500 + args.n_fp] if len(enriched_pool) >= 500 + args.n_fp else enriched_pool[:args.n_fp]
    mes_details = [score_chiral_rediscovery(x["smiles_iso"], "fp-mestranol", rng_seed=202 + i) for i, x in enumerate(sub_mes)]
    mes_scores = [d["direct_chiral_sim"] for d in mes_details]
    ds_mes, st_mes = _pack_labeled_set(sub_mes, mes_scores, mes_details)
    print(f"[Step2-Stats] Labeled fp-mestranol N={len(ds_mes)}: max={st_mes['score_all']['max']}, p99={st_mes['score_all']['p99']}", flush=True)

    # Task C: `quantum_cd` (N = 1,000 exact Grimme `xtb4stda + stda_v1.6.3` oracle calls)
    t_cd = time.time()
    sub_cd = enriched_pool[:args.n_physics]
    cd_dicts = oracle_suite.batch_score_cd([x["smiles_iso"] for x in sub_cd], racemic_fill_unassigned=False, seed=2026)
    cd_scores = [max(0.0, float(d["max_pos_rot_vel"])) + 0.01 * max(0.0, float(d["cd_uv_210_380"])) for d in cd_dicts]
    ds_cd, st_cd = _pack_labeled_set(sub_cd, cd_scores, cd_dicts)
    st_cd["rotatory_strength_max_pos_R_vel"] = _summarize_num_array([float(d["max_pos_rot_vel"]) for d in cd_dicts], 3)
    print(f"[Step2-Stats] Labeled quantum_cd N={len(ds_cd)} in {time.time()-t_cd:.1f}s: max={st_cd['score_all']['max']}, p90_chiral={st_cd['score_chiral_subset'].get('p90')}", flush=True)

    # Task D: `smina_4lde` (N = 1,000 exact `smina.static` 3D crystal-pocket docking calls on human beta2-AR `4LDE`)
    t_dk = time.time()
    medchem_pool = []
    for x in enriched_pool:
        if oracle_suite.clean_medchem_isomeric(x["smiles_iso"], require_tartarus_filter=True) is not None:
            medchem_pool.append(x)
            if len(medchem_pool) >= args.n_physics:
                break
    sub_4lde = medchem_pool[:args.n_physics]
    dk_scores = oracle_suite.batch_score_smina([x["smiles_iso"] for x in sub_4lde], "4LDE", racemic_fill_unassigned=True, seed=30624700)
    ds_4lde, st_4lde = _pack_labeled_set(sub_4lde, dk_scores)
    print(f"[Step2-Stats] Labeled smina_4lde N={len(ds_4lde)} in {time.time()-t_dk:.1f}s: max={st_4lde['score_all']['max']}, median={st_4lde['score_all']['median']}", flush=True)

    summary = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "chembl35_pretraining_and_test_corpus": chembl_stats,
        "wikipedia_enantiopure_26_clinical_panel": wiki_stats,
        "stereoatlas_2026_wetlab_enantiomer_cliffs": sa_stats,
        "matched_budget_labeled_datasets": {
            "fp_albuterol": st_alb,
            "fp_mestranol": st_mes,
            "quantum_cd_xtb_stda": st_cd,
            "smina_4lde_beta2_ar": st_4lde,
        },
    }

    stats_path = args.out_dir / "dataset_statistics_summary.json"
    stats_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    bundle = {
        "fp_albuterol": ds_alb,
        "fp_mestranol": ds_mes,
        "quantum_cd": ds_cd,
        "smina_4lde": ds_4lde,
        "stereoatlas_wetlab": sa_encoded_datasets,
        "summary": summary,
    }
    bundle_path = args.out_dir / "fair_labeled_datasets_v1.pkl.gz"
    with gzip.open(bundle_path, "wb") as gz:
        pickle.dump(bundle, gz, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[STEP2_STATS_AND_DATASETS_DONE] Saved {stats_path} and {bundle_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
