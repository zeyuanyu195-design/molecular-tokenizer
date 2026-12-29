"""Deterministically Reproduce & Audit the Exact 5 Round-1 Task Datasets (`BACE1`, `Quantum CD`, `Smina 4LDE`).

Rebuilds:
  1. `chiral_npe_aligned_splits_v1.pkl.gz` (`train` split of `673,006` ChEMBL-35 molecules from `aligned_train.pkl.gz`)
  2. `fair_labeled_datasets_v1.pkl.gz` (`stereoatlas_wetlab['BACE1']` N=624, `quantum_cd` N=1,000, `smina_4lde` N=1,000)
using the exact deterministic seeds (`rng_pool = random.Random(20261222)`, `cd seed = 2026`, `smina seed = 30624700`)
from `run_module2_backbone_ablation_h100.py` and `build_fair_datasets_and_stats.py`, and verifies exact counts
and chiral subsets against `dataset_statistics_summary.json`.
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
from oracles_chiral_benchmarks import ParallelChiralOracleSuite  # noqa: E402
from suites_3def_and_hsf import reconstruct_isomer_from_cip  # noqa: E402

_WORKER_CODEC: ChiralNPECodec | None = None


def _init_codec_worker(token_prefix: str) -> None:
    global _WORKER_CODEC
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    RDLogger.DisableLog("rdApp.*")
    _WORKER_CODEC = ChiralNPECodec(token_prefix)


def _encode_train_chunk(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    assert _WORKER_CODEC is not None
    out = []
    for r in recs:
        smi = r.get("smiles_iso", "")
        if not smi or "." in smi:
            continue
        tids_p = r.get("tids", [])
        if not (1 <= len(tids_p) <= 32):
            continue
        enc = _WORKER_CODEC.encode(smi)
        if enc is None:
            continue
        L = len(enc["node_types"])
        if not (1 <= L <= 32):
            continue
        x_arr = np.asarray(enc["node_types"], dtype=np.uint16)
        e_arr = np.asarray(enc["edges"], dtype=np.uint8) if enc["edges"] else np.zeros((0, 7), dtype=np.uint8)
        out.append({
            "cid": r.get("cid", ""),
            "smiles_iso": enc["canon_iso"],
            "smiles_2d": enc["canon_2d"],
            "x": x_arr,
            "edges": e_arr,
            "port_tids": np.asarray(tids_p, dtype=np.uint16),
            "port_pairs": r.get("pairs", []),
        })
    return out


def get_cgroup_workers(max_cap: int = 21) -> int:
    raw = os.environ.get("SENSECORE_CPU_CORES", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return min(max_cap, max(1, int(raw) - 1))
    return min(max_cap, 18)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--aligned-train-pkl", type=Path, required=True)
    ap.add_argument("--aligned-cache-out", type=Path, required=True)
    ap.add_argument("--labeled-bundle-out", type=Path, required=True)
    ap.add_argument("--token-prefix", type=Path, required=True)
    ap.add_argument("--vocab-3k", type=Path, required=True)
    ap.add_argument("--rings-file", type=Path, required=True)
    ap.add_argument("--merges-file", type=Path, required=True)
    ap.add_argument("--stereoatlas-json", type=Path, required=True)
    ap.add_argument("--stereogen-root", type=Path, required=True)
    ap.add_argument("--tartarus-data", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    workers = get_cgroup_workers(max_cap=21)
    vocab_3k = json.loads(args.vocab_3k.read_text(encoding="utf-8"))
    vset = {e["template_smiles"] for e in vocab_3k}
    vmap = {e["template_smiles"]: int(e.get("id", i)) for i, e in enumerate(vocab_3k)}

    sc01_vp = HERE / "sc01_vocab_3k.json"
    remap = None
    if sc01_vp.is_file():
        sc01_vj = json.loads(sc01_vp.read_text(encoding="utf-8"))
        cand_map = [vmap[x["template_smiles"]] for x in sc01_vj]
        if any(i != cand_map[i] for i in range(len(cand_map))):
            remap = cand_map

    # 1. Build or load `chiral_npe_aligned_splits_v1.pkl.gz` (`train` split = 673,006 molecules)
    if args.aligned_cache_out.is_file():
        with gzip.open(args.aligned_cache_out, "rb") as gz:
            splits = pickle.load(gz)
        train_recs = splits["train"]
        print(f"[ReproStep3] Loaded existing aligned train split: {len(train_recs):,} molecules", flush=True)
    else:
        print(f"[ReproStep3] Encoding aligned_train.pkl.gz across {workers} fork workers...", flush=True)
        with gzip.open(args.aligned_train_pkl, "rb") as gz:
            raw_recs = pickle.load(gz)
        if remap is not None:
            for r in raw_recs:
                if "tids" in r:
                    r["tids"] = [remap[t] for t in r["tids"]]
        _init_codec_worker(str(args.token_prefix))
        chunks = [raw_recs[i : i + 1000] for i in range(0, len(raw_recs), 1000)]
        train_recs = []
        with mp.get_context("fork").Pool(processes=workers) as pool:
            for part in pool.imap(_encode_train_chunk, chunks):
                train_recs.extend(part)
        print(f"[ReproStep3] Encoded train={len(train_recs):,}/{len(raw_recs):,} in {time.time()-t0:.1f}s", flush=True)
        assert len(train_recs) == 673006, f"Expected 673,006 train molecules, got {len(train_recs)}"
        args.aligned_cache_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_c = args.aligned_cache_out.with_suffix(".tmp")
        with gzip.open(tmp_c, "wb", compresslevel=3) as gz:
            pickle.dump({"train": train_recs, "valid": [], "test": []}, gz, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_c.replace(args.aligned_cache_out)

    assert len(train_recs) == 673006, f"Expected 673,006 train molecules, got {len(train_recs)}"

    if args.labeled_bundle_out.is_file():
        print(f"[ReproStep3] {args.labeled_bundle_out} already exists; verifying...", flush=True)
        with gzip.open(args.labeled_bundle_out, "rb") as gz:
            b_chk = pickle.load(gz)
        assert len(b_chk["stereoatlas_wetlab"]["BACE1"]) == 624
        assert len(b_chk["quantum_cd"]) == 1000
        assert len(b_chk["smina_4lde"]) == 1000
        print("[ReproStep3] Existing bundle verified OK.", flush=True)
        return

    # 2. Encode StereoAtlas BACE1 (`N = 624`)
    t_bace = time.time()
    sa_raw = json.loads(args.stereoatlas_json.read_text(encoding="utf-8"))
    c_codec = ChiralNPECodec(str(args.token_prefix))
    rings = {ln.strip() for ln in args.rings_file.read_text(encoding="utf-8").splitlines() if ln.strip()}
    merges = {row[1]: int(row[2]) for ln in args.merges_file.read_text(encoding="utf-8").splitlines() if ln.strip() for row in [json.loads(ln)]}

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
        return {
            "smiles_iso": c_iso,
            "smiles_2d": c_2d,
            "x": np.asarray(enc_c["node_types"], dtype=np.uint16),
            "edges": np.asarray(enc_c["edges"], dtype=np.uint8) if enc_c["edges"] else np.zeros((0, 7), dtype=np.uint8),
            "port_tids": np.asarray(p_tids, dtype=np.uint16),
            "port_pairs": pairs,
            "sa": float(sascorer.calculateScore(m)),
            "qed": float(QED.qed(m)),
            "n_heavy": int(m.GetNumHeavyAtoms()),
        }

    bace1_enc: list[dict[str, Any]] = []
    for _tid, recs in sa_raw.items():
        if not recs or recs[0]["target_short"] != "BACE1":
            continue
        for r in recs:
            se = reconstruct_isomer_from_cip(r["scaffold_smiles"], r["eutomer_cip"])
            sd = reconstruct_isomer_from_cip(r["scaffold_smiles"], r["distomer_cip"])
            if not (se and sd and se != sd):
                continue
            ye, yd = float(r["pchembl_eutomer"]), float(r["pchembl_distomer"])
            for s_iso, y_val, role in ((se, ye, "eutomer"), (sd, yd, "distomer")):
                er = _encode_single_isomeric(s_iso)
                if er is not None:
                    er["target_score"] = y_val
                    er["role"] = role
                    er["cliff_gap"] = ye - yd
                    bace1_enc.append(er)
    print(f"[ReproStep3] Encoded StereoAtlas BACE1: N={len(bace1_enc)} in {time.time()-t_bace:.1f}s", flush=True)
    assert len(bace1_enc) == 624, f"Expected BACE1 N=624, got {len(bace1_enc)}"

    # 3. Exact candidate sampling (`rng_pool = random.Random(20261222)`) from `train_recs`
    oracle_suite = ParallelChiralOracleSuite(
        stereogen_root=args.stereogen_root,
        tartarus_data_dir=args.tartarus_data,
        workers=workers,
    )

    pool_cands: list[tuple[dict[str, Any], Chem.Mol, int]] = []
    rng_pool = random.Random(20261222)
    idxs_all = list(range(len(train_recs)))
    rng_pool.shuffle(idxs_all)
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
        if len(pool_cands) >= 12000:
            break

    def _enrich_one(tup: tuple[dict[str, Any], Chem.Mol, int]) -> dict[str, Any]:
        r, m, nh = tup
        cs = Chem.FindMolChiralCenters(m, includeUnassigned=False, useLegacyImplementation=False)
        item = dict(r)
        if remap is not None:
            item["port_tids"] = np.asarray([remap[int(t)] for t in r["port_tids"]], dtype=np.uint16)
        item["sa"] = float(sascorer.calculateScore(m))
        item["qed"] = float(QED.qed(m))
        item["n_heavy"] = int(nh)
        item["is_chiral"] = int(len(cs) > 0)
        item["n_stereocenters"] = int(len(cs))
        return item

    sub_cd = [_enrich_one(c) for c in pool_cands[:1000]]
    sub_4lde: list[dict[str, Any]] = []
    for c in pool_cands:
        if oracle_suite.clean_medchem_isomeric(c[0]["smiles_iso"], require_tartarus_filter=True) is not None:
            sub_4lde.append(_enrich_one(c))
            if len(sub_4lde) >= 1000:
                break

    cd_chiral_n = sum(x["is_chiral"] for x in sub_cd)
    s4_chiral_n = sum(x["is_chiral"] for x in sub_4lde)
    print(f"[ReproStep3] Exact subset chiral counts: quantum_cd={cd_chiral_n}/1000 (expected 256), smina_4lde={s4_chiral_n}/1000 (expected 234)", flush=True)
    assert cd_chiral_n == 256, f"quantum_cd chiral subset mismatch: {cd_chiral_n} != 256"
    assert s4_chiral_n == 234, f"smina_4lde chiral subset mismatch: {s4_chiral_n} != 234"

    # 4. Score `quantum_cd` (N=1,000) & `smina_4lde` (N=1,000) with official binaries
    t_cd = time.time()
    cd_dicts = oracle_suite.batch_score_cd([x["smiles_iso"] for x in sub_cd], racemic_fill_unassigned=False, seed=2026)
    ds_cd = []
    for it, d in zip(sub_cd, cd_dicts):
        rec = dict(it)
        rec["target_score"] = max(0.0, float(d["max_pos_rot_vel"])) + 0.01 * max(0.0, float(d["cd_uv_210_380"]))
        rec["score_details"] = d
        ds_cd.append(rec)
    cd_mean = float(np.mean([x["target_score"] for x in ds_cd]))
    print(f"[ReproStep3] Scored quantum_cd N=1000 in {time.time()-t_cd:.1f}s | mean={cd_mean:.4f} (expected 35.5812)", flush=True)

    t_dk = time.time()
    dk_scores = oracle_suite.batch_score_smina([x["smiles_iso"] for x in sub_4lde], "4LDE", racemic_fill_unassigned=True, seed=30624700)
    ds_4lde = []
    for it, sc in zip(sub_4lde, dk_scores):
        rec = dict(it)
        rec["target_score"] = float(sc)
        ds_4lde.append(rec)
    s4_mean = float(np.mean([x["target_score"] for x in ds_4lde]))
    print(f"[ReproStep3] Scored smina_4lde N=1000 in {time.time()-t_dk:.1f}s | mean={s4_mean:.4f} (expected 8.6530)", flush=True)

    args.labeled_bundle_out.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "quantum_cd": ds_cd,
        "smina_4lde": ds_4lde,
        "stereoatlas_wetlab": {"BACE1": bace1_enc},
    }
    tmp_b = args.labeled_bundle_out.with_suffix(".tmp")
    with gzip.open(tmp_b, "wb", compresslevel=3) as gz:
        pickle.dump(bundle, gz, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_b.replace(args.labeled_bundle_out)

    if getattr(oracle_suite, "_pool", None) is not None:
        oracle_suite._pool.close()
        oracle_suite._pool.join()
    print(f"[REPRO_ROUND1_5TASKS_DONE] Saved {args.labeled_bundle_out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
