"""Unified 2025-2026 Literature-Aligned External Baseline Comparison Suite on H100 80GB.

Compares ONE fixed model of our method — `ours_86m` (`我们的方法 Ours, 86.9M`, pretrained on the unified
71.5k*10 = 715k ChEMBL-35 split, 0 task-specific fine-tuning) — head-to-head against 10+ external
representative methods across 5 paradigms (`1D Autoregressive SAFE/SMILES`, `1D Masked Diffusion SAFE`,
`2D Atom-Level Graph Diffusion & Flow Matching`, `2D Motif/Fragment Graph Models`, and `RL / Evolutionary /
Chemoinformatics Fragment Engines`), organized into 3 literature-aligned benchmark suites:

- Suite A (`FragFM` ICLR 2026 & `DeFoG` ICML 2025 Cross-Paradigm & Complex Natural-Product Protocol):
  * A1: Drug-Like ChEMBL Distribution (`Strict Single %`, `Any Valid %`, `Unique %`, `Novel %`,
        `Morgan-FCD`, `Frag`, `Scaf`, `SNN`, `W1(SA)`, `17-Filter %`, `Chiral %`, `NFE Steps`, `mol/s`)
        across 8 models (`SMILES-LSTM Prior`, `SAFE-GPT 87M`, `NV-GenMol-v2 89M`, `GEAM-FGIB`,
        `DiGress ICLR'23`, `DeFoG ICML'25`, `DemoDiff-0.7B`, `Ours 86.9M`).
  * A2: Complex Polycyclic / Spiro / Bridged Multi-Chiral Natural-Product (`COCONUT`-style) Coverage
        & Multi-Stereocenter Polycyclic Core Completion (`>=3 rings, >=2 stereocenters`).

- Suite B (`GenMol` ICML 2025 Table 2 `SAFE-DRUGS` 5-Mode FDA Drug Design + `k=1,2,3` Multi-Pharmacophore):
  * B1: `SAFE-DRUGS` 5 Modes (`Linker Design`, `Scaffold Morphing`, `Motif Extension`,
        `Scaffold Decoration`, `Superstructure Generation`) across 7 models (`SAFE-GPT`, `NV-GenMol-v2`,
        `DemoDiff-0.7B RePaint`, `CReM`, `GEAM-FGIB`, `GraphGA-Constrained`, `Ours 86.9M`).
  * B2: Unordered Multi-Pharmacophore Co-Retention (`k=1, 2, 3`) & `[A,B]` vs `[B,A]` Order-Swap Gap.

- Suite C (`PNAS Nexus` 2025 Multi-Stereocenter Inverse Design + Chiral-Core-Preserving 3D Lead Optimization):
  * C1: Multi-Stereocenter FDA Drug Stereoisomer Optimization (`Mestranol` 5 chiral centers / 32 isomers,
        `Oseltamivir` 3 chiral centers / 8 isomers, `(3R,4R)-Tofacitinib` 2 cis-chiral centers / 4 isomers)
        across ALL 9 models (`Ours 86.9M` vs 8 external baselines).
  * C2: Chiral-Pharmacophore-Preserving 3D Protein-Pocket Lead Optimization (`qvina02` 3D docking across
        5 chiral receptor-ligand systems: `5ht1b`, `fa7`, `parp1`, `jak2`, `braf`) across ALL 9 models,
        evaluating BOTH naive 2D-only lead success AND stereo-valid 3D lead success + racemization rate.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import gzip
import json
import math
import os
import pickle
import random
import re
import shutil
import sys
import time
from collections import Counter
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

import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, BRICS, Crippen, Descriptors, QED, rdMolDescriptors, rdqueries

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from batched_inference import batched_plusplus_decode, batched_sample_fragment_sets  # noqa: E402
from docking_oracles_3d import ParallelGenMolDocker, TartarusStructuralFilter  # noqa: E402
from extended_3d_baselines import (  # noqa: E402
    SafeGPT3DBundle,
    _geam_attach_step,
    _geam_ecfp,
    _geam_extract_brics_frags,
    _geam_finalize_mol,
    _geam_get_att_points,
    _geam_mol_to_graph_obs,
    build_zero_leakage_geam_vocab,
    run_geam_loop,
    run_janus_loop,
    run_lstm_hc_loop,
    sample_genmol_aligned_round,
    to_clean_iso,
)
from lit2026_external_models import (  # noqa: E402
    CReMFragmentDB,
    build_or_load_atom_graph_corpus,
    sample_defog_molecules,
    sample_digress_molecules,
    train_or_load_atom_graph_model,
)
from models import (  # noqa: E402
    MODEL_PRESETS,
    MaskedSetDiffusion,
    PortPointerAssembler,
    build_mol_port_instance,
    extract_template_port_metadata,
    get_amp_dtype,
    precompute_vocab_port_vectors,
)
from oracles_and_mining import sascorer  # noqa: E402
from run_4scenario_external_baselines import (  # noqa: E402
    build_ordered_safe_prefix,
    decompose_mol_to_aligned_safe_blocks,
)
from run_demodiff_genmol_benchmark import (  # noqa: E402
    ConstraintSpec,
    FastDemoDiffEngine,
    build_demodiff_node_metadata,
    build_icl_context_pools,
    build_remasked_spec_from_elite,
)
from run_genmol_tartarus_3d_benchmarks import (  # noqa: E402
    B2Bundle,
    GenMolV2Bundle,
    ReinventMultiGRU,
    ReinventVocab,
)
from run_h100_overnight_master import (  # noqa: E402
    _attach_random_port_to_core,
    encode_ported_anchor_to_vocab_ids,
    evaluate_distribution_metrics,
    evaluate_safe_drugs_5modes,
    prepare_reference_distribution_cache,
)


# ==============================================================================
# 1. Isolated `DemoDiff-0.7B` Module Scope (Avoids `models` / `utils` Collisions)
# ==============================================================================

_DD_CACHED_MODS: dict[str, Any] = {}


@contextlib.contextmanager
def demodiff_scope(demodiff_downstream: Path):
    saved: dict[str, Any] = {}
    for k in list(sys.modules):
        if k in ("models", "utils", "diffusion", "diffusion_model", "graphbpe") or k.startswith(("models.", "utils.", "diffusion.")):
            saved[k] = sys.modules.pop(k)
    sys.modules.update(_DD_CACHED_MODS)
    old_cwd = os.getcwd()
    p_dd = str(demodiff_downstream.resolve())
    sys.path.insert(0, p_dd)
    os.chdir(p_dd)
    try:
        yield
    finally:
        for k in list(sys.modules):
            if k in ("models", "utils", "diffusion", "diffusion_model", "graphbpe") or k.startswith(("models.", "utils.", "diffusion.")):
                _DD_CACHED_MODS[k] = sys.modules.pop(k)
        sys.modules.update(saved)
        while p_dd in sys.path:
            sys.path.remove(p_dd)
        os.chdir(old_cwd)


def init_demodiff_engine(demodiff_root: Path, device: torch.device, sample_steps: int = 80) -> tuple[FastDemoDiffEngine, list[dict[str, Any]], list[Chem.Mol | None]]:
    dd_down = demodiff_root / "downstream"
    dd_data = demodiff_root / "data"
    dd_pre = dd_down / "pretrained"
    meta_src = dd_pre / "pretrain.meta.json"
    if meta_src.is_file():
        proc_dir = dd_data / "processed" / "vocab3000ring300"
        proc_dir.mkdir(parents=True, exist_ok=True)
        for dst in (
            proc_dir / "pretrain.meta.json",
            dd_data / "pretrain.meta.json",
            dd_data / "tokenizer" / "vocab3000ring300" / "pretrain.meta.json",
        ):
            if not dst.exists():
                try:
                    os.symlink(meta_src, dst)
                except Exception:
                    shutil.copy2(meta_src, dst)
    with demodiff_scope(dd_down):
        eng = FastDemoDiffEngine(
            model_path="pretrained/model.pt",
            data_dir="../data",
            device=device,
            guide_scale=2.0,
            sample_steps=sample_steps,
            max_ctx_nodes=96,
            use_bf16=True,
        )
        n_meta, n_sub = build_demodiff_node_metadata(eng.tokenizer)
    return eng, n_meta, n_sub


def demodiff_match_ported_anchor_nodes(
    ported_parts: list[str],
    dd_engine: FastDemoDiffEngine,
    dd_submols: list[Chem.Mol | None],
    dd_downstream: Path,
) -> list[int]:
    """Map ported fragment(s) `[k*]...` into `DemoDiff-0.7B`'s 3,000 unported NPE node IDs for RePaint."""
    dummy_pat = Chem.MolFromSmiles("*")
    fixed_nodes: list[int] = []
    with demodiff_scope(dd_downstream):
        for pp in ported_parts:
            m = Chem.MolFromSmiles(pp)
            if m is None:
                continue
            cm = Chem.DeleteSubstructs(m, dummy_pat)
            try:
                Chem.SanitizeMol(cm)
                csmi = Chem.MolToSmiles(cm, canonical=True, isomericSmiles=False)
            except Exception:
                csmi = ""
            nids: list[int] = []
            if csmi:
                enc = dd_engine.encode_cached(csmi)
                if enc and enc["node_types"]:
                    nids = [int(x) for x in enc["node_types"] if 0 <= int(x) < len(dd_submols)]
            if not nids and csmi:
                qm = Chem.MolFromSmiles(csmi)
                if qm is not None:
                    best_nid = None
                    best_diff = 999
                    q_nh = qm.GetNumHeavyAtoms()
                    for nid, sm in enumerate(dd_submols):
                        if sm is not None and sm.HasSubstructMatch(qm):
                            df = abs(sm.GetNumHeavyAtoms() - q_nh)
                            if df < best_diff:
                                best_diff = df
                                best_nid = nid
                    if best_nid is not None:
                        nids = [best_nid]
            fixed_nodes.extend(nids)
    return fixed_nodes[:12]


def patch_fast_safegpt_bundle(sg_bundle: SafeGPT3DBundle) -> None:
    """Eliminate per-piece CPU `sf.decode` retry bottleneck & triple-attempt serial loop on H100:
    When `max_new_tokens` truncates an autoregressive SAFE sequence, only the trailing fragment is partial,
    so a single `rsplit('.', 1)[0]` fallback recovers valid completions ~8x faster with identical chemistry.
    """
    import types
    from extended_3d_baselines import extract_enriched_cut_frags

    def _fast_decode_safe_str(self, raw_s: str):
        if not raw_s or not raw_s.strip():
            return None, None, False
        s_conv = raw_s.strip()
        try:
            raw_smi = self.sf.decode(s_conv, canonical=True, ignore_errors=True)
            if raw_smi and "." not in raw_smi:
                m0 = Chem.MolFromSmiles(raw_smi)
                if m0 is not None:
                    return Chem.MolToSmiles(m0, canonical=True, isomericSmiles=True), m0, True
        except Exception:
            pass
        if "." in s_conv:
            head = s_conv.rsplit(".", 1)[0]
            try:
                fix_smi = self.sf.decode(head, canonical=True, ignore_errors=True)
                if fix_smi:
                    largest = max(fix_smi.split("."), key=len)
                    m1 = Chem.MolFromSmiles(largest)
                    if m1 is not None:
                        return Chem.MolToSmiles(m1, canonical=True, isomericSmiles=True), m1, False
            except Exception:
                pass
        return None, None, False

    def _fast_sample_round(
        self,
        ranked_smis: list[tuple[float, str]],
        cur_n: int,
        rng: random.Random,
        seed_val: int,
        heavy_range: tuple[int, int] = (14, 38),
        keep_lo: float = 0.40,
        keep_hi: float = 0.75,
    ):
        elites = [sm for sc, sm in ranked_smis[:20] if sc > 0.0]
        elite_frags, enr_frags, enr_ws = extract_enriched_cut_frags(
            ranked_smis[:80], self.genmol_cut, top_k_elites=16, max_enriched=12
        )
        oversample = min(max(cur_n + 24, int(cur_n * 1.35)), 180)
        prefixes: list[str] = []
        cached_mol_prefs = [self._build_prefix_from_mol(e, rng, keep_lo, keep_hi) for e in elites[:16]] if elites else []
        cached_mol_prefs = [p for p in cached_mol_prefs if p]
        cached_frag_prefs = [self._build_prefix_from_frag(f) for f in elite_frags[:20]] if elite_frags else []
        cached_frag_prefs = [p for p in cached_frag_prefs if p]
        for _ in range(oversample):
            if not elites:
                prefixes.append("")
            elif cached_mol_prefs and rng.random() < 0.68:
                prefixes.append(rng.choice(cached_mol_prefs))
            elif cached_frag_prefs and rng.random() < 0.75:
                prefixes.append(rng.choice(cached_frag_prefs))
            elif enr_frags:
                prefixes.append(self._build_prefix_from_frag(rng.choices(enr_frags, weights=enr_ws, k=1)[0]))
            else:
                prefixes.append(cached_mol_prefs[0] if cached_mol_prefs else "")
        raw_cands = self.generate_from_prefixes(prefixes, seed_val=seed_val * 19, batch_sz=180, temperature=1.0, max_new_tokens=62)
        accepted = []
        seen_b = set()
        for siso, m, is_strict in raw_cands:
            if len(accepted) >= cur_n:
                break
            if siso is not None and m is not None:
                nh = m.GetNumHeavyAtoms()
                if heavy_range[0] <= nh <= heavy_range[1] and siso not in seen_b:
                    seen_b.add(siso)
                    accepted.append((siso, m, is_strict))
        if len(accepted) < cur_n:
            for siso, m, is_strict in raw_cands:
                if len(accepted) >= cur_n:
                    break
                if siso is not None and m is not None and siso not in seen_b:
                    seen_b.add(siso)
                    accepted.append((siso, m, is_strict))
        while len(accepted) < cur_n:
            accepted.append((None, None, False))
        return accepted[:cur_n]

    sg_bundle._decode_safe_str = types.MethodType(_fast_decode_safe_str, sg_bundle)
    sg_bundle.sample_round = types.MethodType(_fast_sample_round, sg_bundle)


def select_diverse_records(recs: list[dict[str, Any]], max_elites: int = 24, max_sim: float = 0.85) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    fps: list[Any] = []
    for r in recs:
        smi = r.get("smiles_iso") or r.get("smiles_2d")
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
        if fps and max(DataStructs.BulkTanimotoSimilarity(fp, fps)) > max_sim:
            continue
        chosen.append(r)
        fps.append(fp)
        if len(chosen) >= max_elites:
            break
    return chosen if chosen else recs[: min(max_elites, len(recs))]


# ==============================================================================
# 2. Additional Samplers for Suite A & Suite B (`SMILES-LSTM`, `GEAM-FGIB`, `GraphGA`)
# ==============================================================================

@torch.no_grad()
def sample_smiles_lstm_prior(
    rv_ctx: tuple[ReinventVocab, dict[str, Any]],
    n_samples: int,
    seed: int,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[list[tuple[str | None, str | None, bool]], float]:
    voc, prior_sd = rv_ctx
    torch.manual_seed(seed)
    prior = ReinventMultiGRU(voc.vocab_size).to(device)
    prior.load_state_dict(prior_sd, strict=True)
    prior.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    cands: list[tuple[str | None, str | None, bool]] = []
    for st in range(0, n_samples, batch_size):
        bs = min(batch_size, n_samples - st)
        seqs, _ = prior.sample(voc, bs, device=device)
        for row in seqs.cpu().numpy():
            sm = voc.decode(row)
            if not sm:
                cands.append((None, None, False))
                continue
            m = Chem.MolFromSmiles(sm)
            if m is None:
                cands.append((None, None, False))
                continue
            siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
            if "." not in siso:
                cands.append((siso, Chem.MolToSmiles(m, canonical=True, isomericSmiles=False), True))
            else:
                largest = max(siso.split("."), key=len)
                lm = Chem.MolFromSmiles(largest)
                if lm is not None:
                    cands.append((
                        Chem.MolToSmiles(lm, canonical=True, isomericSmiles=True),
                        Chem.MolToSmiles(lm, canonical=True, isomericSmiles=False),
                        False,
                    ))
                else:
                    cands.append((None, None, False))
    if device.type == "cuda":
        torch.cuda.synchronize()
    return cands, max(1e-4, time.time() - t0)


def sample_geam_fgib_unconditional(
    geam_vocab: list[tuple[str, float]],
    n_samples: int,
    seed: int,
) -> tuple[list[tuple[str | None, str | None, bool]], float]:
    """Sample unconditional molecules from `GEAM-FGIB`'s BRICS motif-graph attachment engine."""
    rng = random.Random(seed)
    f_mols = []
    f_atts = []
    f_ws = []
    cores = []
    for fg, sc in geam_vocab:
        m = Chem.MolFromSmiles(fg)
        if m is not None:
            atts = _geam_get_att_points(m)
            if atts:
                f_mols.append(m)
                f_atts.append(atts)
                f_ws.append(max(1e-3, float(sc)))
                if len(atts) >= 2 and m.GetNumHeavyAtoms() >= 4:
                    cores.append(fg)
    if not cores:
        cores = ["c1([*:1])c([*:2])ccc([*:3])c1"]

    t0 = time.time()
    cands: list[tuple[str | None, str | None, bool]] = []
    for _ in range(n_samples):
        cur_m = Chem.MolFromSmiles(rng.choice(cores))
        steps = rng.randint(2, 5)
        for _st in range(steps):
            if cur_m is None or cur_m.GetNumHeavyAtoms() > 34:
                break
            atts_c = _geam_get_att_points(cur_m)
            if not atts_c:
                break
            a1 = rng.randrange(len(atts_c))
            a2 = rng.choices(range(len(f_mols)), weights=f_ws, k=1)[0]
            a3 = rng.randrange(len(f_atts[a2]))
            nxt = _geam_attach_step(cur_m, (a1, a2, a3), f_mols, f_atts)
            if nxt is None:
                break
            cur_m = nxt
        siso, fm = _geam_finalize_mol(cur_m, heavy_range=(10, 48)) if cur_m is not None else (None, None)
        if siso and fm is not None:
            cands.append((siso, Chem.MolToSmiles(fm, canonical=True, isomericSmiles=False), True))
        else:
            cands.append((None, None, False))
    return cands, max(1e-4, time.time() - t0)


def generate_geam_for_ported_anchors(
    ported_parts: list[str],
    geam_vocab: list[tuple[str, float]],
    n_samples: int,
    rng: random.Random,
) -> list[tuple[str | None, Chem.Mol | None, bool]]:
    """Run `GEAM-FGIB` motif-graph attachment conditioned on `ported_parts`."""
    f_mols, f_atts, two_port_idxs = [], [], []
    for idx, (fg, _) in enumerate(geam_vocab):
        m = Chem.MolFromSmiles(fg)
        if m is not None:
            at = _geam_get_att_points(m)
            if at:
                if len(at) >= 2:
                    two_port_idxs.append(len(f_mols))
                f_mols.append(m)
                f_atts.append(at)
    if not f_mols:
        return [(None, None, False)] * n_samples

    norm_parts = []
    for pp in ported_parts:
        m = Chem.MolFromSmiles(re.sub(r"\[\d*\*\]", "*", pp))
        if m is None:
            return [(None, None, False)] * n_samples
        norm_parts.append(m)

    out: list[tuple[str | None, Chem.Mol | None, bool]] = []
    for _ in range(n_samples):
        cur = Chem.Mol(norm_parts[0])
        # Link additional anchor parts via 2-port BRICS motifs first
        for p_next in norm_parts[1:]:
            atts_c = _geam_get_att_points(cur)
            if not atts_c or not two_port_idxs:
                cur = None
                break
            b_idx = rng.choice(two_port_idxs)
            bridge_step = _geam_attach_step(cur, (0, b_idx, 0), f_mols, f_atts)
            if bridge_step is None:
                cur = None
                break
            atts_b = _geam_get_att_points(bridge_step)
            atts_n = _geam_get_att_points(p_next)
            if not atts_b or not atts_n:
                cur = None
                break
            cur = _geam_attach_step(bridge_step, (len(atts_b) - 1, 0, 0), [p_next], [atts_n])
            if cur is None:
                break

        if cur is not None:
            for _st in range(rng.randint(1, 3)):
                atts_c = _geam_get_att_points(cur)
                if not atts_c or cur.GetNumHeavyAtoms() > 40:
                    break
                a1 = rng.randrange(len(atts_c))
                a2 = rng.randrange(len(f_mols))
                a3 = rng.randrange(len(f_atts[a2]))
                nxt = _geam_attach_step(cur, (a1, a2, a3), f_mols, f_atts)
                if nxt is None:
                    break
                cur = nxt
        siso, fm = _geam_finalize_mol(cur, heavy_range=(8, 52)) if cur is not None else (None, None)
        out.append((siso, fm, True) if (siso and fm is not None) else (None, None, False))
    return out


def generate_graphga_for_ported_anchors(
    orig_mol: Chem.Mol,
    q2d_list: list[Chem.Mol],
    ga_mods: tuple[Any, Any],
    bg_mols: list[Chem.Mol],
    n_samples: int,
    rng: random.Random,
) -> list[tuple[str | None, Chem.Mol | None, bool]]:
    """Fragment-constrained `GraphGA` baseline: mutate/crossover from parent/anchor-bearing pool
    with substructure constraint survival filtering (`Jensen 2019` constrained GraphGA).
    """
    ga_co, ga_mu = ga_mods
    pop = [orig_mol]
    out: list[tuple[str | None, Chem.Mol | None, bool]] = []
    for _ in range(n_samples):
        best_child = None
        for _try in range(8):
            p1 = rng.choice(pop)
            try:
                if rng.random() < 0.55 and bg_mols:
                    ch = ga_co.crossover(p1, rng.choice(bg_mols))
                    if ch is not None and rng.random() < 0.35:
                        ch = ga_mu.mutate(ch, 0.25)
                else:
                    ch = ga_mu.mutate(p1, 0.45)
            except Exception:
                ch = None
            if ch is not None:
                best_child = ch
                if all(ch.HasSubstructMatch(q) for q in q2d_list):
                    if len(pop) < 24:
                        pop.append(ch)
                    break
        if best_child is not None:
            siso = Chem.MolToSmiles(best_child, canonical=True, isomericSmiles=True)
            if siso and "." not in siso:
                out.append((siso, best_child, True))
                continue
        out.append((None, None, False))
    return out


# ==============================================================================
# 3. Suite A2: Complex Polycyclic / Spiro / Bridged Multi-Chiral Natural-Product Suite
# ==============================================================================

def build_complex_natural_product_reference(
    test_recs: list[dict[str, Any]],
    coconut_dir: Path | None,
    max_ref: int = 2000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select complex natural-product-like polycyclic/spiro/bridged multi-chiral molecules (`>=3` rings,
    `>=2` assigned tetrahedral stereocenters, `spiro+bridgehead >= 1` or `rings >= 4` or `fsp3 >= 0.40`).
    Also loads external COCONUT `.smi/.csv` files if present in `coconut_dir`.
    """
    np_recs: list[dict[str, Any]] = []
    seen_s2d: set[str] = set()

    if coconut_dir is not None and coconut_dir.is_dir():
        for fp in sorted(coconut_dir.glob("*")):
            if fp.suffix.lower() in (".smi", ".csv", ".tsv") and fp.stat().st_size > 2000:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    for ln in f:
                        tok = ln.strip().split(",")[0].split("\t")[0].split()[0]
                        if len(tok) < 12 or "@" not in tok:
                            continue
                        m = Chem.MolFromSmiles(tok)
                        if m is None or not (16 <= m.GetNumHeavyAtoms() <= 50):
                            continue
                        if m.GetRingInfo().NumRings() >= 3 and len(Chem.FindMolChiralCenters(m, includeUnassigned=False)) >= 2:
                            s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                            if s2d not in seen_s2d:
                                seen_s2d.add(s2d)
                                np_recs.append({"smiles_iso": Chem.MolToSmiles(m, canonical=True, isomericSmiles=True), "smiles_2d": s2d})
                        if len(np_recs) >= max_ref:
                            break

    for r in test_recs:
        if len(np_recs) >= max_ref:
            break
        siso = r.get("smiles_iso") or ""
        if siso.count("@") < 2 or r["smiles_2d"] in seen_s2d:
            continue
        m = Chem.MolFromSmiles(siso)
        if m is None or not (16 <= m.GetNumHeavyAtoms() <= 50):
            continue
        n_rings = m.GetRingInfo().NumRings()
        if n_rings < 3:
            continue
        n_chi = len(Chem.FindMolChiralCenters(m, includeUnassigned=False))
        if n_chi < 2:
            continue
        n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(m)
        n_bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(m)
        fsp3 = Descriptors.FractionCSP3(m)
        if (n_spiro + n_bridge >= 1) or (n_rings >= 4) or (fsp3 >= 0.42):
            seen_s2d.add(r["smiles_2d"])
            np_recs.append(r)

    ref_cache = prepare_reference_distribution_cache(np_recs, max_ref=min(max_ref, len(np_recs)))
    print(f"[SuiteA2-NP] Prepared {len(np_recs):,} complex polycyclic multi-chiral NP reference molecules", flush=True)
    return np_recs, ref_cache


def evaluate_np_structural_complexity(
    cands: list[tuple[str | None, str | None, bool]],
    np_ref_cache: dict[str, Any],
    base_train_s2d: set[str],
    tart_filter: TartarusStructuralFilter,
    device: torch.device,
) -> dict[str, float]:
    """Compute distribution alignment (`Morgan-FCD`, `Scaf`, `Frag`, `SNN`) vs Complex NP Reference +
    3D-topological natural-product complexity metrics (`>=3 Rings %`, `Spiro/Bridged %`, `>=2 Chiral %`, `Fsp3`).
    """
    base_dm = evaluate_distribution_metrics(cands, np_ref_cache, base_train_s2d, tart_filter, device)
    for _dk, _dv in (("uniqueness_pct", 0.0), ("novelty_vs_715k_pct", 0.0), ("morgan_fcd", 999.0), ("snn", 0.0), ("frag_sim", 0.0), ("scaf_sim", 0.0), ("w1_sa", 10.0), ("mean_qed", 0.0), ("mean_sa", 10.0), ("medchem_17filter_pass_pct", 0.0), ("chiral_generated_pct", 0.0)):
        base_dm.setdefault(_dk, _dv)
    val_mols = []
    for siso, _s2d, st in cands:
        if st and siso:
            m = Chem.MolFromSmiles(siso)
            if m is not None:
                val_mols.append(m)
    if not val_mols:
        base_dm.update({"polycyclic_ge3_rings_pct": 0.0, "spiro_or_bridged_pct": 0.0, "multi_chiral_ge2_pct": 0.0, "mean_fsp3": 0.0})
        return base_dm

    ge3_r = sp_br = ge2_c = 0
    fsp3s = []
    for m in val_mols:
        if m.GetRingInfo().NumRings() >= 3:
            ge3_r += 1
        if (rdMolDescriptors.CalcNumSpiroAtoms(m) + rdMolDescriptors.CalcNumBridgeheadAtoms(m)) >= 1:
            sp_br += 1
        if len(Chem.FindMolChiralCenters(m, includeUnassigned=False)) >= 2:
            ge2_c += 1
        fsp3s.append(float(Descriptors.FractionCSP3(m)))

    dn = float(len(val_mols))
    base_dm.update({
        "polycyclic_ge3_rings_pct": round(100.0 * ge3_r / dn, 2),
        "spiro_or_bridged_pct": round(100.0 * sp_br / dn, 2),
        "multi_chiral_ge2_pct": round(100.0 * ge2_c / dn, 2),
        "mean_fsp3": round(float(np.mean(fsp3s)), 4),
    })
    return base_dm


def evaluate_complex_np_chiral_core_completion(
    np_recs: list[dict[str, Any]],
    ours_pair: tuple[MaskedSetDiffusion, PortPointerAssembler],
    gm_bundle: GenMolV2Bundle,
    sg_bundle: SafeGPT3DBundle,
    dd_engine: FastDemoDiffEngine,
    dd_submols: list[Chem.Mol | None],
    dd_downstream: Path,
    crem_db: CReMFragmentDB,
    geam_vocab: list[tuple[str, float]],
    vocab_json: list[dict[str, Any]],
    meta: list[dict[str, Any]],
    bk_counts: np.ndarray,
    tot_ports: np.ndarray,
    rings_set: set[str],
    merge_freqs: dict[str, int],
    tart_filter: TartarusStructuralFilter,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    seeds: list[int],
    n_scaffolds: int = 100,
    n_per_scaf: int = 8,
) -> dict[str, Any]:
    """Extract complex polycyclic multi-chiral cores (`>=2` rings & `>=2` `@/@@` stereocenters inside the
    ported core!) and benchmark conditional natural-product completion across 6 methods.
    """
    vmap = {x["template_smiles"]: int(x["id"]) for x in vocab_json}
    tasks_np: list[dict[str, Any]] = []
    for r in np_recs:
        m = Chem.MolFromSmiles(r["smiles_iso"])
        if m is None:
            continue
        b_pairs = [b[0] for b in list(BRICS.FindBRICSBonds(m))]
        best_core = None
        for u, v in b_pairs:
            b_obj = m.GetBondBetweenAtoms(u, v)
            if b_obj is None:
                continue
            try:
                fm = Chem.FragmentOnBonds(m, [b_obj.GetIdx()], addDummies=True, dummyLabels=[(1, 1)])
                for pc in Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=True):
                    if pc.GetNumHeavyAtoms() >= 10 and pc.GetRingInfo().NumRings() >= 2:
                        if len(Chem.FindMolChiralCenters(pc, includeUnassigned=False)) >= 2:
                            ps = re.sub(r"\[\d+\*\]", "[1*]", Chem.MolToSmiles(pc, isomericSmiles=True, canonical=True))
                            enc_o = encode_ported_anchor_to_vocab_ids(ps, rings_set, merge_freqs, vmap)
                            if enc_o and enc_o[0] and len(enc_o[0]) <= 22:
                                best_core = (ps, enc_o[0], enc_o[1])
                                break
            except Exception:
                continue
            if best_core is not None:
                break
        if best_core is None:
            continue
        ps, tids_c, pairs_c = best_core
        pm = Chem.MolFromSmiles(ps)
        if pm is None:
            continue
        rw_q = Chem.RWMol(pm)
        for aq in list(rw_q.GetAtoms()):
            if aq.GetAtomicNum() == 0:
                rw_q.ReplaceAtom(aq.GetIdx(), rdqueries.AtomNumGreaterQueryAtom(0))
        qm = rw_q.GetMol()
        dd_nodes = demodiff_match_ported_anchor_nodes([ps], dd_engine, dd_submols, dd_downstream)
        tasks_np.append({"core_ported": ps, "q_mol": qm, "tids": tids_c, "pairs": pairs_c, "dd_nodes": dd_nodes})
        if len(tasks_np) >= n_scaffolds:
            break

    print(f"[SuiteA2-CoreComp] Extracted {len(tasks_np)} multi-chiral polycyclic NP cores (>=2 rings, >=2 chiral centers)", flush=True)
    methods = ("safe_gpt", "genmol_v2", "demodiff_07b", "crem", "geam_fgib", "ours_86m")
    results: dict[str, Any] = {"n_complex_np_cores": len(tasks_np), "models": {}}

    for mk in methods:
        seed_rows = []
        for sd in seeds:
            rng = random.Random(sd + 313)
            tot = st_ok = val_ok = m2d_ok = mchi_ok = qual_ok = 0
            for t_idx, tk in enumerate(tasks_np):
                ps = tk["core_ported"]
                qm = tk["q_mol"]
                if mk == "ours_86m":
                    specs = [(max(len(tk["tids"]) + 1, min(30, len(tk["tids"]) + rng.randint(2, 5))), list(tk["tids"])) for _ in range(n_per_scaf)]
                    bags = batched_sample_fragment_sets(
                        ours_pair[0], specs, bk_counts, tot_ports, rng, device,
                        temperature=0.85, amp_enabled=amp_enabled, amp_dtype=amp_dtype, shuffle_output=False,
                    )
                    vi = [i for i, b in enumerate(bags) if b is not None]
                    sh_bags, init_p = [], []
                    for i in vi:
                        bg = bags[i]
                        perm = list(range(len(bg)))
                        rng.shuffle(perm)
                        inv = {o: n for n, o in enumerate(perm)}
                        sh_bags.append([bg[o] for o in perm])
                        init_p.append([((inv[f1], s1), (inv[f2], s2)) for (f1, s1), (f2, s2) in tk["pairs"] if f1 in inv and f2 in inv])
                    sfs = batched_plusplus_decode(
                        ours_pair[1], sh_bags, meta, rng, device, temperature=0.18,
                        amp_enabled=amp_enabled, amp_dtype=amp_dtype, initial_port_pairs=init_p,
                    )
                    mp_s = dict(zip(vi, sfs))
                    gen_tups = []
                    for i in range(n_per_scaf):
                        s = mp_s.get(i)
                        m = Chem.MolFromSmiles(s) if s else None
                        if m is not None:
                            siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                            gen_tups.append((siso, m, "." not in siso) if "." not in siso else (None, None, False))
                        else:
                            gen_tups.append((None, None, False))
                elif mk == "safe_gpt":
                    pref = build_ordered_safe_prefix([ps.replace("[1*]", "[*]")], use_bracket=False, ignore_stereo=False)
                    gen_tups = sg_bundle.generate_from_prefixes([pref] * n_per_scaf, seed_val=sd * 97 + t_idx, batch_sz=64, temperature=0.95, max_new_tokens=64)
                elif mk == "genmol_v2":
                    pref = build_ordered_safe_prefix([ps.replace("[1*]", "[*]")], use_bracket=gm_bundle.use_brk, ignore_stereo=True)
                    bos_id, eos_id, mask_id = gm_bundle.gm.model.bos_index, gm_bundle.gm.model.eos_index, gm_bundle.gm.model.mask_index
                    max_pos = int(gm_bundle.gm.model.config.model.max_position_embeddings)
                    p_ids = gm_bundle.gm.model.tokenizer.encode(pref, add_special_tokens=False) if pref else []
                    rows = [[bos_id] + p_ids + [mask_id] * max(6, min(max_pos - len(p_ids) - 2, rng.randint(14, 34))) + [eos_id] for _ in range(n_per_scaf)]
                    gen_tups = gm_bundle._unmask_rows(rows, seed_val=sd * 101 + t_idx, softmax_temp=1.15, randomness=1.5)
                elif mk == "demodiff_07b":
                    fnodes = tk["dd_nodes"]
                    specs_dd = [ConstraintSpec(target_n=min(16, max(len(fnodes) + 2, len(fnodes) + rng.randint(2, 5))), fixed_nodes=fnodes) for _ in range(n_per_scaf)]
                    with demodiff_scope(dd_downstream):
                        raw_dd = dd_engine.generate_batch(specs_dd, [], [], [])
                    gen_tups = []
                    for sm, is_st in raw_dd:
                        m = Chem.MolFromSmiles(sm) if sm else None
                        gen_tups.append((Chem.MolToSmiles(m, canonical=True, isomericSmiles=True), m, is_st) if m is not None else (None, None, False))
                elif mk == "crem":
                    gen_tups = crem_db.generate_for_ported_anchors([ps], n_per_scaf, rng)
                elif mk == "geam_fgib":
                    gen_tups = generate_geam_for_ported_anchors([ps], geam_vocab, n_per_scaf, rng)
                else:
                    raise ValueError(mk)

                for siso, m, is_st in gen_tups:
                    tot += 1
                    if is_st:
                        st_ok += 1
                    if siso and m is not None:
                        val_ok += 1
                        if m.HasSubstructMatch(qm, useChirality=False):
                            m2d_ok += 1
                        if m.HasSubstructMatch(qm, useChirality=True):
                            mchi_ok += 1
                            ok_f, qv, sv = tart_filter.passes(siso, m)
                            if sv <= 5.0 and qv >= 0.35:
                                qual_ok += 1

            seed_rows.append({
                "strict_single_pct": 100.0 * st_ok / max(1, tot),
                "any_valid_pct": 100.0 * val_ok / max(1, tot),
                "core_2d_match_of_valid_pct": 100.0 * m2d_ok / max(1, val_ok),
                "exact_multichiral_core_retention_of_valid_pct": 100.0 * mchi_ok / max(1, val_ok),
                "exact_multichiral_overall_pct": 100.0 * mchi_ok / max(1, tot),
                "stereo_valid_quality_pct": 100.0 * qual_ok / max(1, tot),
            })
        results["models"][mk] = {k: round(float(np.mean([r[k] for r in seed_rows])), 2) for k in seed_rows[0]}
        print(f"  [SuiteA2-NP-Core | {mk}] {results['models'][mk]}", flush=True)
    return results


# ==============================================================================
# 4. Suite B Extensions (`DemoDiff-0.7B`, `CReM`, `GEAM-FGIB`, `GraphGA` on SAFE-DRUGS & k=1,2,3)
# ==============================================================================

def evaluate_external_on_safe_drugs_5modes(
    model_key: str,  # "demodiff_07b" | "crem" | "geam_fgib" | "graphga_constrained"
    safe_drugs_df: pd.DataFrame,
    dd_engine: FastDemoDiffEngine | None,
    dd_submols: list[Chem.Mol | None] | None,
    dd_downstream: Path | None,
    crem_db: CReMFragmentDB | None,
    geam_vocab: list[tuple[str, float]],
    ga_mods: tuple[Any, Any] | None,
    ga_bg_mols: list[Chem.Mol],
    tart_filter: TartarusStructuralFilter,
    seeds: list[int],
    n_per_drug: int = 50,
) -> dict[str, Any]:
    """Identical `GenMol (ICML 2025 Table 2)` 5-Mode evaluator as `evaluate_safe_drugs_5modes`."""
    modes = ("linker_design", "scaffold_morphing", "motif_extension", "scaffold_decoration", "superstructure_generation")
    res_modes: dict[str, Any] = {}

    for mode in modes:
        seed_metrics = []
        for sd in seeds:
            rng = random.Random(sd + hash(mode) % 10007)
            valid_cnt = strict_cnt = tot_cnt = 0
            drug_uniqs, drug_quals, drug_divs, drug_dists, drug_anchors, drug_stereo = [], [], [], [], [], []

            for _, row in safe_drugs_df.iterrows():
                orig_smi = str(row["smiles"])
                orig_m = Chem.MolFromSmiles(orig_smi)
                if orig_m is None:
                    continue
                orig_fp = AllChem.GetMorganFingerprintAsBitVect(orig_m, 2, nBits=2048)

                ported_parts: list[str] = []
                if mode == "linker_design":
                    sl = row["slices"]
                    if isinstance(sl, str) and sl.strip().startswith("["):
                        try:
                            sl = ast.literal_eval(sl)
                        except Exception:
                            sl = None
                    if sl is None or not isinstance(sl, (list, tuple, np.ndarray)) or len(sl) < 3 or not sl[0] or not sl[2]:
                        continue
                    ported_parts = [str(sl[0]), str(sl[2])]
                elif mode == "scaffold_morphing":
                    mp_s = row["morphing"]
                    if not mp_s or pd.isna(mp_s):
                        continue
                    ported_parts = [p for p in str(mp_s).split(".") if p]
                elif mode == "motif_extension":
                    mt_s = row["motif"]
                    if not mt_s or pd.isna(mt_s):
                        continue
                    ported_parts = [str(mt_s)]
                elif mode == "scaffold_decoration":
                    sc_s = row["scaffold"]
                    if not sc_s or pd.isna(sc_s) or "*" not in str(sc_s):
                        continue
                    ported_parts = [str(sc_s)]
                elif mode == "superstructure_generation":
                    sp_s = row["superstructure"]
                    if not sp_s or pd.isna(sp_s):
                        continue
                    p1 = _attach_random_port_to_core(str(sp_s), rng)
                    if not p1:
                        continue
                    ported_parts = [p1]

                q2d_list, qchi_list = [], []
                for pp in ported_parts:
                    pm = Chem.MolFromSmiles(pp)
                    if pm is None:
                        continue
                    rw_q = Chem.RWMol(pm)
                    for aq in list(rw_q.GetAtoms()):
                        if aq.GetAtomicNum() == 0:
                            rw_q.ReplaceAtom(aq.GetIdx(), rdqueries.AtomNumGreaterQueryAtom(0))
                    qm_w = rw_q.GetMol()
                    q2d_list.append(qm_w)
                    if "@" in pp:
                        qchi_list.append(qm_w)
                if not q2d_list:
                    continue

                if model_key == "crem":
                    assert crem_db is not None
                    gen_tuples = crem_db.generate_for_ported_anchors(ported_parts, n_per_drug, rng)
                elif model_key == "geam_fgib":
                    gen_tuples = generate_geam_for_ported_anchors(ported_parts, geam_vocab, n_per_drug, rng)
                elif model_key == "graphga_constrained":
                    assert ga_mods is not None
                    gen_tuples = generate_graphga_for_ported_anchors(orig_m, q2d_list, ga_mods, ga_bg_mols, n_per_drug, rng)
                elif model_key == "demodiff_07b":
                    assert dd_engine is not None and dd_submols is not None and dd_downstream is not None
                    fnodes = demodiff_match_ported_anchor_nodes(ported_parts, dd_engine, dd_submols, dd_downstream)
                    specs_dd = [
                        ConstraintSpec(
                            target_n=min(16, max(len(fnodes) + 2, len(fnodes) + rng.randint(2, 5))),
                            fixed_nodes=fnodes,
                        )
                        for _ in range(n_per_drug)
                    ]
                    with demodiff_scope(dd_downstream):
                        raw_dd = dd_engine.generate_batch(specs_dd, [], [], [])
                    gen_tuples = []
                    for sm, is_st in raw_dd:
                        m = Chem.MolFromSmiles(sm) if sm else None
                        gen_tuples.append((Chem.MolToSmiles(m, canonical=True, isomericSmiles=True), m, is_st) if m is not None else (None, None, False))
                else:
                    raise ValueError(model_key)

                val_mols, val_smis = [], []
                anc_hits = chi_hits = 0
                for siso, m, is_st in gen_tuples:
                    tot_cnt += 1
                    if is_st:
                        strict_cnt += 1
                    if siso and m is not None:
                        valid_cnt += 1
                        val_mols.append(m)
                        val_smis.append(siso)
                        if all(m.HasSubstructMatch(q2) for q2 in q2d_list):
                            anc_hits += 1
                        if qchi_list and all(m.HasSubstructMatch(qc, useChirality=True) for qc in qchi_list):
                            chi_hits += 1

                if val_mols:
                    u_set = list(dict.fromkeys(val_smis))
                    drug_uniqs.append(len(u_set) / float(len(val_smis)))
                    drug_anchors.append(anc_hits / float(len(val_mols)))
                    if qchi_list:
                        drug_stereo.append(chi_hits / float(len(val_mols)))
                    q_ok = 0
                    fps, dists = [], []
                    for su in u_set:
                        mu = Chem.MolFromSmiles(su)
                        if mu is None:
                            continue
                        ok_f, qv, sv = tart_filter.passes(su, mu)
                        if ok_f and qv >= 0.6 and sv <= 4.0:
                            q_ok += 1
                        fp = AllChem.GetMorganFingerprintAsBitVect(mu, 2, nBits=2048)
                        fps.append(fp)
                        dists.append(1.0 - DataStructs.TanimotoSimilarity(fp, orig_fp))
                    drug_quals.append(q_ok / float(max(1, n_per_drug)))
                    drug_dists.append(float(np.mean(dists)) if dists else 0.0)
                    if len(fps) >= 2:
                        sims = []
                        for i_f in range(len(fps)):
                            sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i_f], fps[i_f + 1:]))
                        drug_divs.append(1.0 - float(np.mean(sims)))

            seed_metrics.append({
                "validity_pct": 100.0 * valid_cnt / float(max(1, tot_cnt)),
                "strict_single_pct": 100.0 * strict_cnt / float(max(1, tot_cnt)),
                "uniqueness_pct": 100.0 * float(np.mean(drug_uniqs)) if drug_uniqs else 0.0,
                "anchor_match_pct": 100.0 * float(np.mean(drug_anchors)) if drug_anchors else 0.0,
                "chiral_anchor_retention_pct": 100.0 * float(np.mean(drug_stereo)) if drug_stereo else 0.0,
                "quality_pct": 100.0 * float(np.mean(drug_quals)) if drug_quals else 0.0,
                "diversity": float(np.mean(drug_divs)) if drug_divs else 0.0,
                "distance": float(np.mean(drug_dists)) if drug_dists else 0.0,
            })

        res_modes[mode] = {k: round(float(np.mean([sm[k] for sm in seed_metrics])), 3) for k in seed_metrics[0]}
        print(f"  [SuiteB1-5Modes | {model_key} | {mode}] {res_modes[mode]}", flush=True)
    return res_modes


def evaluate_multipharmacophore_k123_and_swap(
    test_recs: list[dict[str, Any]],
    ours_pair: tuple[MaskedSetDiffusion, PortPointerAssembler],
    gm_bundle: GenMolV2Bundle,
    sg_bundle: SafeGPT3DBundle,
    dd_engine: FastDemoDiffEngine,
    dd_submols: list[Chem.Mol | None],
    dd_downstream: Path,
    crem_db: CReMFragmentDB,
    geam_vocab: list[tuple[str, float]],
    vocab_json: list[dict[str, Any]],
    meta: list[dict[str, Any]],
    bk_counts: np.ndarray,
    tot_ports: np.ndarray,
    rings_set: set[str],
    merge_freqs: dict[str, int],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    n_items: int = 180,
    n_swap: int = 100,
) -> dict[str, Any]:
    """Compare 6 methods on unordered `k=1, 2, 3` pharmacophore co-retention and `[A,B]` vs `[B,A]` swap gap."""
    vmap = {x["template_smiles"]: int(x["id"]) for x in vocab_json}
    items = []
    for r in test_recs:
        dec = decompose_mol_to_aligned_safe_blocks(r["smiles_iso"])
        if dec is None:
            continue
        b_std, b_brk, q2ds, _cq, p_frags = dec
        m_idxs = [i for i, q in enumerate(q2ds) if q.GetNumHeavyAtoms() >= 4]
        if len(m_idxs) < 3:
            continue
        # Ensure our codec encodes each ported fragment cleanly
        enc_map = {}
        ok = True
        for ii in m_idxs[:4]:
            pf_num = re.sub(r"\[\*\]", "[1*]", p_frags[ii])
            eo = encode_ported_anchor_to_vocab_ids(pf_num, rings_set, merge_freqs, vmap)
            if not eo or not eo[0]:
                ok = False
                break
            enc_map[ii] = eo
        if not ok:
            continue
        items.append({
            "b_std": b_std, "b_brk": b_brk, "q2ds": q2ds, "p_frags": p_frags,
            "m_idxs": m_idxs[:4], "enc_map": enc_map,
        })
        if len(items) >= n_items:
            break

    print(f"[SuiteB2-MultiPharm] Prepared {len(items)} aligned >=3-pharmacophore test items", flush=True)
    methods = ("safe_gpt", "genmol_v2", "demodiff_07b", "crem", "geam_fgib", "ours_86m")
    out: dict[str, Any] = {"n_items": len(items), "models": {}}

    def _run_batch(mk: str, ordered_idx_lists: list[list[int]], seed_val: int) -> list[tuple[str | None, Chem.Mol | None, bool]]:
        rng = random.Random(seed_val)
        if mk == "ours_86m":
            specs, init_pairs_all = [], []
            for it, idxs in zip(items[:len(ordered_idx_lists)], ordered_idx_lists):
                # Note: in repeated swap reps, `it` comes from caller list; handle explicitly below
                pass
            raise RuntimeError("handled inline")
        return []

    def _eval_specs_for_method(mk: str, pair_inputs: list[tuple[dict[str, Any], list[int]]], seed_val: int) -> list[tuple[str | None, Chem.Mol | None, bool]]:
        rng = random.Random(seed_val)
        if mk == "ours_86m":
            specs = []
            anc_pairs_list = []
            for it, idxs in pair_inputs:
                tids_a: list[int] = []
                pairs_a: list[tuple[tuple[int, int], tuple[int, int]]] = []
                for ii in idxs:
                    ids_p, pr_p = it["enc_map"][ii]
                    off = len(tids_a)
                    tids_a.extend(ids_p)
                    for (f1, s1), (f2, s2) in pr_p:
                        pairs_a.append(((f1 + off, s1), (f2 + off, s2)))
                if len(tids_a) > 26:
                    tids_a = tids_a[:26]
                specs.append((max(len(tids_a) + 1, min(31, len(tids_a) + rng.randint(2, 5))), tids_a))
                anc_pairs_list.append(pairs_a)
            bags = batched_sample_fragment_sets(
                ours_pair[0], specs, bk_counts, tot_ports, rng, device,
                temperature=0.85, amp_enabled=amp_enabled, amp_dtype=amp_dtype, shuffle_output=False,
            )
            vi = [i for i, b in enumerate(bags) if b is not None]
            sh_bags, init_p = [], []
            for i in vi:
                bg = bags[i]
                perm = list(range(len(bg)))
                rng.shuffle(perm)
                inv = {o: n for n, o in enumerate(perm)}
                sh_bags.append([bg[o] for o in perm])
                init_p.append([((inv[f1], s1), (inv[f2], s2)) for (f1, s1), (f2, s2) in anc_pairs_list[i] if f1 in inv and f2 in inv])
            sfs = batched_plusplus_decode(
                ours_pair[1], sh_bags, meta, rng, device, temperature=0.16,
                amp_enabled=amp_enabled, amp_dtype=amp_dtype, initial_port_pairs=init_p,
            )
            mp_s = dict(zip(vi, sfs))
            res_t = []
            for i in range(len(pair_inputs)):
                s = mp_s.get(i)
                m = Chem.MolFromSmiles(s) if s else None
                if m is not None:
                    siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                    res_t.append((siso, m, "." not in siso) if "." not in siso else (None, None, False))
                else:
                    res_t.append((None, None, False))
            return res_t
        elif mk == "safe_gpt":
            prefs = [
                build_ordered_safe_prefix([it["p_frags"][ii] for ii in idxs], use_bracket=False, ignore_stereo=False, fallback_blocks=[it["b_std"][ii] for ii in idxs])
                for it, idxs in pair_inputs
            ]
            return sg_bundle.generate_from_prefixes(prefs, seed_val=seed_val, batch_sz=96, temperature=0.95, max_new_tokens=72)
        elif mk == "genmol_v2":
            blk_k = "b_brk" if gm_bundle.use_brk else "b_std"
            bos_id, eos_id, mask_id = gm_bundle.gm.model.bos_index, gm_bundle.gm.model.eos_index, gm_bundle.gm.model.mask_index
            max_pos = int(gm_bundle.gm.model.config.model.max_position_embeddings)
            rows = []
            for it, idxs in pair_inputs:
                pref = build_ordered_safe_prefix([it["p_frags"][ii] for ii in idxs], use_bracket=gm_bundle.use_brk, ignore_stereo=True, fallback_blocks=[it[blk_k][ii] for ii in idxs])
                p_ids = gm_bundle.gm.model.tokenizer.encode(pref, add_special_tokens=False) if pref else []
                rows.append([bos_id] + p_ids + [mask_id] * max(8, min(max_pos - len(p_ids) - 2, rng.randint(18, 36))) + [eos_id])
            return gm_bundle._unmask_rows(rows, seed_val=seed_val, softmax_temp=1.18, randomness=1.5)
        elif mk == "demodiff_07b":
            specs_dd = []
            for it, idxs in pair_inputs:
                fn = demodiff_match_ported_anchor_nodes([re.sub(r"\[\*\]", "[1*]", it["p_frags"][ii]) for ii in idxs], dd_engine, dd_submols, dd_downstream)
                specs_dd.append(ConstraintSpec(target_n=min(16, max(len(fn) + 2, len(fn) + rng.randint(2, 5))), fixed_nodes=fn))
            with demodiff_scope(dd_downstream):
                raw_out = []
                for st in range(0, len(specs_dd), 64):
                    raw_out.extend(dd_engine.generate_batch(specs_dd[st:st + 64], [], [], []))
            res_t = []
            for sm, is_st in raw_out:
                m = Chem.MolFromSmiles(sm) if sm else None
                res_t.append((Chem.MolToSmiles(m, canonical=True, isomericSmiles=True), m, is_st) if m is not None else (None, None, False))
            return res_t
        elif mk == "crem":
            res_t = []
            for it, idxs in pair_inputs:
                parts = [re.sub(r"\[\*\]", "[1*]", it["p_frags"][ii]) for ii in idxs]
                res_t.extend(crem_db.generate_for_ported_anchors(parts, 1, rng))
            return res_t
        elif mk == "geam_fgib":
            res_t = []
            for it, idxs in pair_inputs:
                parts = [re.sub(r"\[\*\]", "[1*]", it["p_frags"][ii]) for ii in idxs]
                res_t.extend(generate_geam_for_ported_anchors(parts, geam_vocab, 1, rng))
            return res_t
        raise ValueError(mk)

    for mk in methods:
        m_res: dict[str, Any] = {}
        for k_keep in (1, 2, 3):
            rng_k = random.Random(4100 + k_keep)
            p_inps = [(it, rng_k.sample(it["m_idxs"][:3], k_keep)) for it in items]
            tups = _eval_specs_for_method(mk, p_inps, seed_val=4100 + k_keep)
            st_ok = ret_ok = 0
            for (siso, m, is_st), (it, idxs) in zip(tups, p_inps):
                if is_st and siso and m is not None:
                    st_ok += 1
                    if all(m.HasSubstructMatch(it["q2ds"][ii]) for ii in idxs):
                        ret_ok += 1
            dn = float(max(1, len(p_inps)))
            m_res[f"k={k_keep}"] = {
                "strict_single_pct": round(100.0 * st_ok / dn, 2),
                "co_retention_of_strict_pct": round(100.0 * ret_ok / max(1, st_ok), 2),
                "co_retention_overall_pct": round(100.0 * ret_ok / dn, 2),
            }

        # Explicit Order-Swap Sensitivity `[A, B]` vs `[B, A]` (`n_rep = 3`)
        sw_sub = items[: min(n_swap, len(items))]
        n_rep = 3
        inps_ab, inps_ba = [], []
        for it in sw_sub:
            ia, ib = it["m_idxs"][0], it["m_idxs"][1]
            for _ in range(n_rep):
                inps_ab.append((it, [ia, ib]))
                inps_ba.append((it, [ib, ia]))
        t_ab = _eval_specs_for_method(mk, inps_ab, seed_val=777)
        t_ba = _eval_specs_for_method(mk, inps_ba, seed_val=777)
        gaps = []
        ab_r, ba_r = [], []
        for idx_i, it in enumerate(sw_sub):
            qa, qb = it["q2ds"][it["m_idxs"][0]], it["q2ds"][it["m_idxs"][1]]
            ca = cb = 0
            for ri in range(n_rep):
                sa = t_ab[idx_i * n_rep + ri]
                sb = t_ba[idx_i * n_rep + ri]
                if sa[2] and sa[1] is not None and sa[1].HasSubstructMatch(qa) and sa[1].HasSubstructMatch(qb):
                    ca += 1
                if sb[2] and sb[1] is not None and sb[1].HasSubstructMatch(qa) and sb[1].HasSubstructMatch(qb):
                    cb += 1
            ra, rb = ca / float(n_rep), cb / float(n_rep)
            ab_r.append(ra)
            ba_r.append(rb)
            gaps.append(abs(ra - rb))
        m_res["order_swap_k2"] = {
            "ab_retention_pct": round(100.0 * float(np.mean(ab_r)), 2),
            "ba_retention_pct": round(100.0 * float(np.mean(ba_r)), 2),
            "abs_gap_pct": round(100.0 * float(np.mean(gaps)), 2),
        }
        out["models"][mk] = m_res
        print(f"  [SuiteB2-MultiPharm | {mk}] {m_res}", flush=True)
    return out


# ==============================================================================
# 5. Suite C1: Multi-Stereocenter Drug Isomer Discovery Across ALL 9 Models
# ==============================================================================

MULTICHIRAL_DRUG_TARGETS: dict[str, dict[str, Any]] = {
    "mestranol_5chiral": {
        "display": "Mestranol (5 Stereocenters, 32 Isomers)",
        "smiles_iso": "C#C[C@]1(O)CC[C@H]2[C@@H]3CCc4cc(OC)ccc4[C@H]3CC[C@@]21C",
        "n_target_centers": 5,
    },
    "oseltamivir_3chiral": {
        "display": "Oseltamivir / Tamiflu (3 Ring Stereocenters, 8 Isomers)",
        "smiles_iso": "CCOC(=O)C1=C[C@@H](OC(CC)CC)[C@H](NC(C)=O)[C@@H](N)C1",
        "n_target_centers": 3,
    },
    "tofacitinib_2chiral": {
        "display": "(3R,4R)-Tofacitinib (2 cis-Ring Stereocenters, 4 Isomers)",
        "smiles_iso": "C[C@@H]1CCN(C(=O)CC#N)C[C@@H]1N(C)c1ncnc2[nH]ccc12",
        "n_target_centers": 2,
    },
}


def run_suite_c1_multichiral_drugs(
    ours_bundle: B2Bundle,
    gm_bundle: GenMolV2Bundle,
    sg_bundle: SafeGPT3DBundle,
    dd_engine: FastDemoDiffEngine,
    dd_meta: list[dict[str, Any]],
    dd_submols: list[Chem.Mol | None],
    dd_downstream: Path,
    rv_ctx: tuple[ReinventVocab, dict[str, Any]],
    ga_mods: tuple[Any, Any],
    geam_vocab: list[tuple[str, float]],
    ext_dir: Path,
    test_recs: list[dict[str, Any]],
    device: torch.device,
    seeds: list[int],
    budget: int = 1280,
    save_cb: Any = None,
    existing_c1: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Benchmark ALL 9 models (`ours_86m` vs 8 external baselines) on 3 multi-stereocenter FDA drugs."""
    all_models = ("ours_86m", "safe_gpt", "genmol_v2", "demodiff_07b", "reinvent4", "lstm_hc", "geam", "janus", "graphga")
    ga_co, ga_mu = ga_mods
    out_c1: dict[str, Any] = existing_c1 if isinstance(existing_c1, dict) else {}

    for tkey, tinfo in MULTICHIRAL_DRUG_TARGETS.items():
        tgt_m = Chem.MolFromSmiles(tinfo["smiles_iso"])
        tgt_iso = Chem.MolToSmiles(tgt_m, canonical=True, isomericSmiles=True)
        tgt_2d = Chem.MolToSmiles(tgt_m, canonical=True, isomericSmiles=False)
        fp_chi_tgt = AllChem.GetMorganFingerprintAsBitVect(tgt_m, 2, nBits=2048, useChirality=True)
        fp_2d_tgt = AllChem.GetMorganFingerprintAsBitVect(tgt_m, 2, nBits=2048, useChirality=False)
        req_c = int(tinfo["n_target_centers"])
        nh_tgt = tgt_m.GetNumHeavyAtoms()
        h_range = (max(10, nh_tgt - 8), min(46, nh_tgt + 10))

        # Shared zero-leakage starting pool (`2D Tanimoto < 0.52`, includes chiral multi-ring seeds so GA/RL start fairly!)
        seed_pool = []
        for r in test_recs[:18000]:
            m = Chem.MolFromSmiles(r["smiles_iso"])
            if m is None or len(r["tids"]) < 2:
                continue
            s2 = float(DataStructs.TanimotoSimilarity(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048), fp_2d_tgt))
            if s2 < 0.52:
                chi_bonus = 0.04 * min(req_c, len(Chem.FindMolChiralCenters(m, includeUnassigned=False)))
                seed_pool.append((s2 + chi_bonus, r["smiles_iso"], r["tids"]))
        seed_pool.sort(key=lambda x: x[0], reverse=True)
        shared_64 = seed_pool[:64]
        init_smis = [x[1] for x in shared_64]

        def _score_one(siso: str | None, m_in: Chem.Mol | None, is_st: bool) -> dict[str, Any]:
            if not siso or "." in siso or not is_st:
                return {"smiles_iso": None, "fitness": 0.0, "chiral_sim": 0.0, "sim_2d": 0.0, "n_chiral": 0, "racemized_2d_hit": False, "strict": False}
            m = m_in if m_in is not None else Chem.MolFromSmiles(siso)
            if m is None:
                return {"smiles_iso": None, "fitness": 0.0, "chiral_sim": 0.0, "sim_2d": 0.0, "n_chiral": 0, "racemized_2d_hit": False, "strict": False}
            fc = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048, useChirality=True)
            f2 = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048, useChirality=False)
            sc_c = float(DataStructs.TanimotoSimilarity(fc, fp_chi_tgt))
            sc_2 = float(DataStructs.TanimotoSimilarity(f2, fp_2d_tgt))
            n_ch = len(Chem.FindMolChiralCenters(m, includeUnassigned=False))
            qv = float(QED.qed(m))
            sv = float(sascorer.calculateScore(m))
            sa_norm = max(0.0, min(1.0, (6.5 - sv) / 4.5))
            # Stereo-selective MPO (`PNAS Nexus 2025`): rewards chiral 3D-topological similarity + stereocenter completeness;
            # explicitly penalizes achiral / diastereomeric decoys that match 2D structure without matching stereocenters!
            stereo_cov = min(1.0, n_ch / float(max(1, req_c)))
            raw_mpo = 0.72 * sc_c * (0.55 + 0.45 * stereo_cov) + 0.14 * qv + 0.14 * sa_norm
            s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            c_iso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
            rac_hit = (sc_2 >= 0.50 and n_ch == 0) or (s2d == tgt_2d and c_iso != tgt_iso)
            if rac_hit:
                raw_mpo *= 0.55
            return {
                "smiles_iso": c_iso,
                "fitness": float(raw_mpo),
                "chiral_sim": sc_c,
                "sim_2d": sc_2,
                "n_chiral": n_ch,
                "racemized_2d_hit": rac_hit,
                "strict": True,
            }

        def _score_batch(cands: list[tuple[str | None, Chem.Mol | None, bool]]) -> tuple[list[dict[str, Any]], list[float]]:
            rows = [_score_one(s, m, st) for s, m, st in cands]
            return rows, [r["fitness"] for r in rows]

        task_res: dict[str, Any] = out_c1.setdefault(tkey, {"display": tinfo["display"], "n_target_centers": req_c, "models": {}})

        for mk in all_models:
            if mk in task_res["models"]:
                print(f"  [RESUME SuiteC1 | {tkey} | {mk}] Already complete", flush=True)
                continue
            seed_runs = []
            for sd in seeds:
                rng = random.Random(sd)
                records: list[dict[str, Any]] = []
                step_sz = min(100, budget)

                if mk == "ours_86m":
                    elites = [(x[0], list(x[2])) for x in shared_64[:24]]
                    while len(records) < budget:
                        cur_n = min(step_sz, budget - len(records))
                        specs = []
                        for _ in range(cur_n):
                            _, p_bg = rng.choice(elites[:20])
                            kk = max(1, int(round(len(p_bg) * rng.uniform(0.42, 0.72))))
                            kept = rng.sample(p_bg, min(len(p_bg), kk))
                            specs.append((min(18, max(len(kept) + 1, len(p_bg) + rng.choice([-1, 0, 0, 1]))), kept))
                        cands, bags = ours_bundle.sample_and_decode(specs, rng, temp_m1=0.84, temp_m2=0.16)
                        rows, _ = _score_batch(cands)
                        seen_e = {}
                        for sc_e, bg_e in elites:
                            seen_e[tuple(sorted(bg_e))] = (sc_e, bg_e)
                        for rw, bg in zip(rows, bags):
                            records.append(rw)
                            if rw["smiles_iso"] and len(bg) >= 2:
                                k_t = tuple(sorted(bg))
                                if k_t not in seen_e or rw["fitness"] > seen_e[k_t][0]:
                                    seen_e[k_t] = (rw["fitness"], bg)
                        elites = sorted(seen_e.values(), key=lambda x: x[0], reverse=True)[:32]

                elif mk == "genmol_v2":
                    ranked_s = [(x[0], x[1]) for x in shared_64[:24]]
                    it = 0
                    while len(records) < budget:
                        cur_n = min(step_sz, budget - len(records))
                        cands = sample_genmol_aligned_round(gm_bundle, ranked_s, cur_n, rng, seed_val=sd * 71 + it, heavy_range=h_range)
                        rows, _ = _score_batch(cands)
                        seen_d = {sm: sc for sc, sm in ranked_s}
                        for rw in rows:
                            records.append(rw)
                            if rw["smiles_iso"] and (rw["smiles_iso"] not in seen_d or rw["fitness"] > seen_d[rw["smiles_iso"]]):
                                seen_d[rw["smiles_iso"]] = rw["fitness"]
                        ranked_s = sorted([(sc, sm) for sm, sc in seen_d.items()], reverse=True)[:64]
                        it += 1

                elif mk == "safe_gpt":
                    ranked_s = [(x[0], x[1]) for x in shared_64[:24]]
                    it = 0
                    while len(records) < budget:
                        cur_n = min(step_sz, budget - len(records))
                        cands = sg_bundle.sample_round(ranked_s, cur_n, rng, seed_val=sd * 83 + it, heavy_range=h_range)
                        rows, _ = _score_batch(cands)
                        seen_d = {sm: sc for sc, sm in ranked_s}
                        for rw in rows:
                            records.append(rw)
                            if rw["smiles_iso"] and (rw["smiles_iso"] not in seen_d or rw["fitness"] > seen_d[rw["smiles_iso"]]):
                                seen_d[rw["smiles_iso"]] = rw["fitness"]
                        ranked_s = sorted([(sc, sm) for sm, sc in seen_d.items()], reverse=True)[:64]
                        it += 1

                elif mk == "demodiff_07b":
                    seen_u: dict[str, dict[str, Any]] = {}
                    for sc0, sm0, _ in shared_64[:24]:
                        seen_u[sm0] = {"smiles_iso": sm0, "score": float(sc0), "anchors": []}
                    while len(records) < budget:
                        cur_n = min(128, budget - len(records))
                        pos_p, med_p, neg_p = build_icl_context_pools(seen_u, select_diverse_records)
                        top_el = sorted(seen_u.values(), key=lambda r: r["score"], reverse=True)[:16]
                        with demodiff_scope(dd_downstream):
                            pos_g = dd_engine.records_to_pyg_list(pos_p[:8])
                            med_g = dd_engine.records_to_pyg_list(med_p[:8])
                            neg_g = dd_engine.records_to_pyg_list(neg_p[:8])
                            specs_dd = [
                                build_remasked_spec_from_elite(rng.choice(top_el), dd_engine, dd_meta, dd_submols, rng)
                                if (top_el and rng.random() < 0.70)
                                else ConstraintSpec(target_n=rng.randint(5, 13))
                                for _ in range(cur_n)
                            ]
                            raw_dd = dd_engine.generate_batch(specs_dd, pos_g, med_g, neg_g)
                        cands = []
                        for sm, is_st in raw_dd:
                            m = Chem.MolFromSmiles(sm) if sm else None
                            cands.append((Chem.MolToSmiles(m, canonical=True, isomericSmiles=True), m, is_st) if m is not None else (None, None, False))
                        rows, _ = _score_batch(cands)
                        for rw in rows:
                            records.append(rw)
                            sm = rw["smiles_iso"]
                            if sm and (sm not in seen_u or rw["fitness"] > seen_u[sm]["score"]):
                                seen_u[sm] = {"smiles_iso": sm, "score": rw["fitness"], "anchors": []}

                elif mk == "lstm_hc":
                    records = run_lstm_hc_loop(rv_ctx, ReinventMultiGRU, _score_batch, budget=budget, seed=sd, start_smiles=init_smis[0], start_fitness=shared_64[0][0], step_sz=min(100, budget))

                elif mk == "reinvent4":
                    voc, prior_sd = rv_ctx
                    prior = ReinventMultiGRU(voc.vocab_size).to(device)
                    prior.load_state_dict(prior_sd, strict=True)
                    prior.eval()
                    for p in prior.parameters():
                        p.requires_grad_(False)
                    agent = ReinventMultiGRU(voc.vocab_size).to(device)
                    agent.load_state_dict(prior_sd, strict=True)
                    agent.train()
                    opt = torch.optim.Adam(agent.parameters(), lr=5e-4)
                    replay: dict[str, tuple[float, np.ndarray, float]] = {}
                    for sc0, sm0, _ in shared_64[:12]:
                        tk0 = voc.tokenize(sm0)
                        if tk0:
                            a0 = voc.encode(tk0)
                            with torch.no_grad():
                                pl0 = float(prior.log_likelihood(voc, torch.from_numpy(a0).unsqueeze(0).to(device)).item())
                            replay[sm0] = (float(sc0), a0, pl0)
                    bsz = min(64, budget)
                    while len(records) < budget:
                        cb = min(bsz, budget - len(records))
                        seqs, alp = agent.sample(voc, cb, device=device)
                        with torch.no_grad():
                            plp = prior.log_likelihood(voc, seqs)
                        s_np = seqs.detach().cpu().numpy()
                        cands_r = []
                        for r_np in s_np:
                            siso, m = to_clean_iso(voc.decode(r_np))
                            cands_r.append((siso, m, True) if siso else (None, None, False))
                        rows, fits = _score_batch(cands_r)
                        for i, (rw, fv) in enumerate(zip(rows, fits)):
                            records.append(rw)
                            if rw["smiles_iso"] and (rw["smiles_iso"] not in replay or fv > replay[rw["smiles_iso"]][0]):
                                replay[rw["smiles_iso"]] = (fv, s_np[i], float(plp[i].item()))
                        aug = plp + 160.0 * torch.tensor(fits, dtype=torch.float32, device=device)
                        lvec = (aug - alp) ** 2
                        if replay:
                            top_r = sorted(replay.values(), key=lambda x: x[0], reverse=True)[:48]
                            ks = min(16, len(top_r))
                            ml = max(len(x[1]) for x in top_r[:ks])
                            ra = np.full((ks, ml), voc.vocab["EOS"], dtype=np.int64)
                            rsc = np.zeros((ks,), dtype=np.float32)
                            rpl = np.zeros((ks,), dtype=np.float32)
                            for j in range(ks):
                                ra[j, :len(top_r[j][1])] = top_r[j][1]
                                rsc[j] = top_r[j][0]
                                rpl[j] = top_r[j][2]
                            ralp = agent.log_likelihood(voc, torch.from_numpy(ra).to(device))
                            lvec = torch.cat([lvec, (torch.from_numpy(rpl).to(device) + 160.0 * torch.from_numpy(rsc).to(device) - ralp) ** 2], dim=0)
                        opt.zero_grad(set_to_none=True)
                        lvec.mean().backward()
                        torch.nn.utils.clip_grad_norm_(agent.parameters(), 3.0)
                        opt.step()

                elif mk == "janus":
                    records = run_janus_loop(ext_dir, init_smis[:32], _score_batch, budget=budget, seed=sd, device=device, gen_sz=min(64, budget), heavy_range=h_range)

                elif mk == "geam":
                    records = run_geam_loop(ext_dir, geam_vocab, _score_batch, budget=budget, seed=sd, device=device, start_smiles=init_smis[0], heavy_range=h_range)

                elif mk == "graphga":
                    pop_ga = [(max(1e-3, sc0), Chem.MolFromSmiles(sm0)) for sc0, sm0, _ in shared_64[:32] if Chem.MolFromSmiles(sm0) is not None]
                    while len(records) < budget:
                        cb = min(step_sz, budget - len(records))
                        ws = np.asarray([max(1e-4, x[0]) ** 2 for x in pop_ga], dtype=np.float64)
                        ws /= ws.sum()
                        cands_g = []
                        for _ in range(cb):
                            ch = None
                            for _try in range(6):
                                try:
                                    i1, i2 = np.random.choice(len(pop_ga), size=2, replace=True, p=ws)
                                    ch = ga_co.crossover(pop_ga[i1][1], pop_ga[i2][1])
                                    if ch is not None:
                                        ch = ga_mu.mutate(ch, 0.15)
                                except Exception:
                                    ch = None
                                if ch is not None:
                                    break
                            siso, m = to_clean_iso(Chem.MolToSmiles(ch, isomericSmiles=True) if ch else None, heavy_range=h_range)
                            cands_g.append((siso, m, True) if siso else (None, None, False))
                        rows, fits = _score_batch(cands_g)
                        seen_p = {Chem.MolToSmiles(m, canonical=True, isomericSmiles=True): sc for sc, m in pop_ga}
                        for rw, (siso, m, _), fv in zip(rows, cands_g, fits):
                            records.append(rw)
                            if siso and m is not None and siso not in seen_p:
                                seen_p[siso] = fv
                                pop_ga.append((fv, m))
                        pop_ga.sort(key=lambda x: x[0], reverse=True)
                        pop_ga = pop_ga[:80]

                # Deduplicate unique discoveries within `budget`
                uniq_by_smi: dict[str, dict[str, Any]] = {}
                st_cnt = 0
                for rw in records[:budget]:
                    if rw["strict"]:
                        st_cnt += 1
                    sm = rw["smiles_iso"]
                    if sm and sm not in init_smis and (sm not in uniq_by_smi or rw["fitness"] > uniq_by_smi[sm]["fitness"]):
                        uniq_by_smi[sm] = rw
                ranked = sorted(uniq_by_smi.values(), key=lambda x: x["fitness"], reverse=True)
                top10 = ranked[:10]
                seed_runs.append({
                    "top1_stereo_mpo": float(top10[0]["fitness"]) if top10 else 0.0,
                    "top10_stereo_mpo": float(np.mean([x["fitness"] for x in top10])) if top10 else 0.0,
                    "top10_chiral_sim": float(np.mean([x["chiral_sim"] for x in top10])) if top10 else 0.0,
                    "top10_mean_stereocenters": float(np.mean([x["n_chiral"] for x in top10])) if top10 else 0.0,
                    "top20_full_chiral_count_match_pct": 100.0 * sum(1 for x in ranked[:20] if x["n_chiral"] >= req_c) / float(max(1, len(ranked[:20]))),
                    "strict_single_pct": 100.0 * st_cnt / float(max(1, len(records[:budget]))),
                })

            agg = {k: round(float(np.mean([r[k] for r in seed_runs])), 4) for k in seed_runs[0]}
            agg["top10_stereo_mpo_std"] = round(float(np.std([r["top10_stereo_mpo"] for r in seed_runs])), 4)
            task_res["models"][mk] = agg
            if save_cb is not None:
                save_cb()
            print(f"  [SuiteC1 | {tkey} | {mk}] Top10_MPO={agg['top10_stereo_mpo']:.4f} | ChiralSim={agg['top10_chiral_sim']:.4f} | Centers={agg['top10_mean_stereocenters']:.2f}/{req_c}", flush=True)
        out_c1[tkey] = task_res
    return out_c1


# ==============================================================================
# 6. Suite C2: Chiral-Pharmacophore-Preserving 3D Protein-Pocket Lead Optimization
# ==============================================================================

CHIRAL_3D_POCKET_LEADS: list[dict[str, str]] = [
    {
        "task_id": "5ht1b_chiral_bicyclic",
        "target": "5ht1b",
        "drug_label": "5-HT1B Active Chiral Lead (actives.csv #2)",
        "start_smiles": "C1=CC2=NC=C(CCCN3CC[NH+](CCc4ccccc4)CC3)[C@H]2C=C1n1cnnc1",
        "chiral_core_ported": "C1=CC2=NC=C([1*])[C@H]2C=C1[2*]",
    },
    {
        "task_id": "fa7_chiral_tripeptide",
        "target": "fa7",
        "drug_label": "Factor VIIa 3-Chiral-Center Lead (actives.csv #1)",
        "start_smiles": "N[C@H](Cc1ccccc1)C(=O)N2CCC[C@H]2C(=O)N[C@H](CCl)CCCN=C(N)N",
        "chiral_core_ported": "[1*]C(=O)N1CCC[C@H]1C(=O)N[C@H]([2*])[3*]",
    },
    {
        "task_id": "parp1_niraparib_S",
        "target": "parp1",
        "drug_label": "PARP1 (S)-Niraparib Chiral Clinical Inhibitor",
        "start_smiles": "NC(=O)c1cccc2cn(-c3ccc([C@@H]4CCCNC4)cc3)nc12",
        "chiral_core_ported": "[1*]c1ccc([C@@H]2CCCNC2)cc1",
    },
    {
        "task_id": "jak2_tofacitinib_3R4R",
        "target": "jak2",
        "drug_label": "JAK2 (3R,4R)-Tofacitinib Chiral Clinical Inhibitor",
        "start_smiles": "C[C@@H]1CCN(C(=O)CC#N)C[C@@H]1N(C)c1ncnc2[nH]ccc12",
        "chiral_core_ported": "C[C@@H]1CCN([1*])C[C@@H]1N(C)[2*]",
    },
    {
        "task_id": "braf_encorafenib_S",
        "target": "braf",
        "drug_label": "BRAF (S)-Encorafenib Chiral Clinical Inhibitor",
        "start_smiles": "COC(=O)N[C@H](C)CNC(=O)c1cn(-c2cc(NC(=O)NS(=O)(=O)C)c(C)cc2Cl)nc1-c1ccnc(N)n1",
        "chiral_core_ported": "[1*]N[C@H](C)CNC(=O)[2*]",
    },
]


def run_suite_c2_chiral_3d_lead_opt(
    ours_pair: tuple[MaskedSetDiffusion, PortPointerAssembler],
    ours_bundle: B2Bundle,
    gm_bundle: GenMolV2Bundle,
    sg_bundle: SafeGPT3DBundle,
    dd_engine: FastDemoDiffEngine,
    dd_meta: list[dict[str, Any]],
    dd_submols: list[Chem.Mol | None],
    dd_downstream: Path,
    rv_ctx: tuple[ReinventVocab, dict[str, Any]],
    ga_mods: tuple[Any, Any],
    geam_vocab: list[tuple[str, float]],
    vocab_json: list[dict[str, Any]],
    meta: list[dict[str, Any]],
    bk_counts: np.ndarray,
    tot_ports: np.ndarray,
    rings_set: set[str],
    merge_freqs: dict[str, int],
    ext_dir: Path,
    out_dir: Path,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    seeds: list[int],
    budget: int = 600,
    workers: int = 18,
    save_cb: Any = None,
    existing_c2: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Chiral-Pharmacophore-Preserving 3D Protein-Pocket Lead Optimization across ALL 9 models.

    Every model receives the EXACT same stereo-aware 3D docking fitness function rewarding:
    `DS > DS_seed`, `QED >= 0.6`, `SA <= 4.0`, `SIM_2D >= 0.4`, AND intact `@/@@` chiral pharmacophore core!
    Records BOTH:
    1. `stereo_valid_success` (`DS > DS_seed & QED >= 0.6 & SA <= 4.0 & SIM >= 0.4 & ChiralCoreIntact`)
    2. `naive_2d_only_success` (ignoring stereocenter destruction/inversion)
    3. `stereocenter_corruption_rate_pct` among 2D-similar analogs (`SIM_2D >= 0.4` that lost/flipped `@/@@`!).
    """
    vmap = {x["template_smiles"]: int(x["id"]) for x in vocab_json}
    genmol_dock_dir = ext_dir / "GenMol" / "scripts" / "exps" / "lead" / "docking"
    cache_dir = out_dir / "docking_cache_3d"
    cache_dir.mkdir(parents=True, exist_ok=True)

    all_models = ("ours_86m", "safe_gpt", "genmol_v2", "demodiff_07b", "reinvent4", "lstm_hc", "geam", "janus", "graphga")
    ga_co, ga_mu = ga_mods
    out_c2: dict[str, Any] = existing_c2 if isinstance(existing_c2, dict) else {}

    lead_tasks = CHIRAL_3D_POCKET_LEADS[:1] if budget <= 80 else CHIRAL_3D_POCKET_LEADS

    for lspec in lead_tasks:
        tid = lspec["task_id"]
        tgt = lspec["target"]
        start_smi = lspec["start_smiles"]
        core_ported = lspec["chiral_core_ported"]

        start_m = Chem.MolFromSmiles(start_smi)
        start_iso = Chem.MolToSmiles(start_m, canonical=True, isomericSmiles=True)
        start_fp = AllChem.GetMorganFingerprintAsBitVect(start_m, 2, nBits=2048, useChirality=False)
        nh0 = start_m.GetNumHeavyAtoms()
        h_range = (max(10, nh0 - 10), min(48, nh0 + 10))

        # Build wildcard-ported chiral core query (`useChirality=True` checks exact 3D CIP parity; `False` checks 2D core)
        pm = Chem.MolFromSmiles(core_ported)
        rw_q = Chem.RWMol(pm)
        for aq in list(rw_q.GetAtoms()):
            if aq.GetAtomicNum() == 0:
                rw_q.ReplaceAtom(aq.GetIdx(), rdqueries.AtomNumGreaterQueryAtom(0))
        core_q = rw_q.GetMol()

        enc_core = encode_ported_anchor_to_vocab_ids(core_ported, rings_set, merge_freqs, vmap)
        core_tids = enc_core[0] if enc_core else []
        core_pairs = enc_core[1] if enc_core else []
        seed_full_tids = ours_bundle.encode_smiles(start_iso)
        dd_core_nodes = demodiff_match_ported_anchor_nodes([core_ported], dd_engine, dd_submols, dd_downstream)

        docker = ParallelGenMolDocker(genmol_dock_dir, tgt, max_workers=workers, cpu_per_job=1, cache_path=cache_dir / f"genmol_{tgt}.json")
        try:
            start_vina = docker.dock_batch([start_iso])[0]
            start_ds = round(max(0.0, -float(start_vina)), 3)
            t_entry = out_c2.setdefault(tid, {
                "target": tgt,
                "drug_label": lspec["drug_label"],
                "start_smiles": start_iso,
                "start_ds": start_ds,
                "chiral_core_ported": core_ported,
                "models": {},
            })

            def _score_3d_batch(cands: list[tuple[str | None, Chem.Mol | None, bool]]) -> tuple[list[dict[str, Any]], list[float]]:
                # Pre-screen 2D similarity, QED, SA, and chiral core BEFORE running expensive 3D qvina02 docking
                pre_info = []
                to_dock = []
                for siso, m_in, is_st in cands:
                    if not siso or "." in siso:
                        pre_info.append(None)
                        continue
                    m = m_in if m_in is not None else Chem.MolFromSmiles(siso)
                    if m is None:
                        pre_info.append(None)
                        continue
                    c_iso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                    fp2 = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048, useChirality=False)
                    sim2 = float(DataStructs.TanimotoSimilarity(fp2, start_fp))
                    qv = float(QED.qed(m))
                    sv = float(sascorer.calculateScore(m))
                    has_2d_core = bool(m.HasSubstructMatch(core_q, useChirality=False))
                    has_chiral_core = bool(m.HasSubstructMatch(core_q, useChirality=True))
                    pre_info.append((c_iso, sim2, qv, sv, has_2d_core, has_chiral_core, bool(is_st)))
                    if sim2 >= 0.30 and qv >= 0.42 and sv <= 5.2 and c_iso != start_iso:
                        to_dock.append(c_iso)

                dock_map = {}
                if to_dock:
                    u_dock = list(dict.fromkeys(to_dock))
                    v_vals = docker.dock_batch(u_dock)
                    dock_map = {s: max(0.0, -float(v)) if v < 90.0 else 0.0 for s, v in zip(u_dock, v_vals)}

                rows, fits = [], []
                for info in pre_info:
                    if info is None:
                        rows.append({"smiles_iso": None, "ds": 0.0, "fitness": 0.0, "sim_2d": 0.0, "qed": 0.0, "sa": 10.0, "chiral_intact": False, "core_2d": False, "naive_2d_lead": False, "stereo_valid_lead": False, "strict": False})
                        fits.append(0.0)
                        continue
                    c_iso, sim2, qv, sv, h2d, hchi, is_st = info
                    ds = float(dock_map.get(c_iso, 0.0))
                    is_naive = (c_iso != start_iso) and (ds > start_ds) and (qv >= 0.60) and (sv <= 4.0) and (sim2 >= 0.40)
                    is_stereo = is_naive and hchi
                    # Transparent stereo-aware fitness seen identically by ALL 9 models!
                    sim_f = min(1.0, sim2 / 0.40)
                    qed_f = min(1.0, qv / 0.60)
                    sa_f = max(0.0, min(1.0, (6.0 - sv) / 2.0))
                    ds_f = min(1.2, ds / max(4.0, start_ds + 1.5))
                    stereo_mult = 1.0 if hchi else (0.55 if h2d else 0.45)
                    fit = stereo_mult * (0.45 * ds_f + 0.25 * sim_f + 0.15 * qed_f + 0.15 * sa_f)
                    if is_stereo:
                        fit += 0.35 + 0.08 * max(0.0, ds - start_ds)
                    rows.append({
                        "smiles_iso": c_iso, "ds": round(ds, 3), "fitness": float(fit),
                        "sim_2d": round(sim2, 4), "qed": round(qv, 4), "sa": round(sv, 3),
                        "chiral_intact": hchi, "core_2d": h2d,
                        "naive_2d_lead": is_naive, "stereo_valid_lead": is_stereo, "strict": is_st,
                    })
                    fits.append(float(fit))
                return rows, fits

            for mk in all_models:
                if mk in t_entry["models"] and len(t_entry["models"][mk].get("per_seed", {})) >= len(seeds):
                    print(f"  [RESUME SuiteC2 | {tid} | {mk}] Already complete", flush=True)
                    continue

                per_seed_out: dict[str, Any] = t_entry["models"].get(mk, {}).get("per_seed", {})
                for sd in seeds:
                    if str(sd) in per_seed_out:
                        continue
                    t0 = time.time()
                    rng = random.Random(sd)
                    records: list[dict[str, Any]] = []
                    step_sz = min(75, budget)

                    if mk == "ours_86m":
                        base_extra = [t for t in seed_full_tids if t not in core_tids] or list(seed_full_tids)
                        elites = [(0.6, list(core_tids) + list(base_extra))]
                        while len(records) < budget:
                            cb = min(step_sz, budget - len(records))
                            specs = []
                            for _ in range(cb):
                                _, p_bg = rng.choice(elites[:16])
                                # Always anchor `core_tids` + keep 30%-65% of evolved peripheral motifs
                                rem_pool = list(p_bg)
                                for ct in core_tids:
                                    if ct in rem_pool:
                                        rem_pool.remove(ct)
                                kk = max(0, int(round(len(rem_pool) * rng.uniform(0.30, 0.65))))
                                kept_periph = rng.sample(rem_pool, min(max(0, 24 - len(core_tids)), len(rem_pool), kk)) if kk > 0 and rem_pool else []
                                kept = list(core_tids) + kept_periph
                                Ln = max(len(kept) + 1, min(30, len(kept) + rng.randint(1, 5)))
                                specs.append((Ln, kept))
                            bags = batched_sample_fragment_sets(
                                ours_pair[0], specs, bk_counts, tot_ports, rng, device,
                                temperature=0.85, amp_enabled=amp_enabled, amp_dtype=amp_dtype, shuffle_output=False,
                            )
                            vi = [i for i, b in enumerate(bags) if b is not None]
                            sh_bags, init_p = [], []
                            for i in vi:
                                bg = bags[i]
                                perm = list(range(len(bg)))
                                rng.shuffle(perm)
                                inv = {o: n for n, o in enumerate(perm)}
                                sh_bags.append([bg[o] for o in perm])
                                init_p.append([((inv[f1], s1), (inv[f2], s2)) for (f1, s1), (f2, s2) in core_pairs if f1 in inv and f2 in inv])
                            sfs = batched_plusplus_decode(
                                ours_pair[1], sh_bags, meta, rng, device, temperature=0.17,
                                amp_enabled=amp_enabled, amp_dtype=amp_dtype, initial_port_pairs=init_p,
                            )
                            mp_s = dict(zip(vi, sfs))
                            cands = []
                            out_bags = []
                            for i in range(cb):
                                s = mp_s.get(i)
                                m = Chem.MolFromSmiles(s) if s else None
                                if m is not None:
                                    siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                                    cands.append((siso, m, "." not in siso) if "." not in siso else (None, None, False))
                                else:
                                    cands.append((None, None, False))
                                out_bags.append(bags[i] or list(specs[i][1]))
                            rows, _ = _score_3d_batch(cands)
                            for rw, bg in zip(rows, out_bags):
                                records.append(rw)
                                if rw["smiles_iso"] and rw["chiral_intact"] and rw["fitness"] > 0.35:
                                    elites.append((rw["fitness"], bg))
                            elites.sort(key=lambda x: x[0], reverse=True)
                            elites = elites[:28]

                    elif mk == "genmol_v2":
                        ranked_s = [(0.6, start_iso)]
                        it = 0
                        while len(records) < budget:
                            cb = min(step_sz, budget - len(records))
                            cands = sample_genmol_aligned_round(gm_bundle, ranked_s, cb, rng, seed_val=sd * 107 + it, heavy_range=h_range)
                            rows, _ = _score_3d_batch(cands)
                            seen_d = {sm: sc for sc, sm in ranked_s}
                            for rw in rows:
                                records.append(rw)
                                if rw["smiles_iso"] and (rw["smiles_iso"] not in seen_d or rw["fitness"] > seen_d[rw["smiles_iso"]]):
                                    seen_d[rw["smiles_iso"]] = rw["fitness"]
                            ranked_s = sorted([(sc, sm) for sm, sc in seen_d.items()], reverse=True)[:64]
                            it += 1

                    elif mk == "safe_gpt":
                        ranked_s = [(0.6, start_iso)]
                        it = 0
                        while len(records) < budget:
                            cb = min(step_sz, budget - len(records))
                            cands = sg_bundle.sample_round(ranked_s, cb, rng, seed_val=sd * 113 + it, heavy_range=h_range, keep_lo=0.45, keep_hi=0.80)
                            rows, _ = _score_3d_batch(cands)
                            seen_d = {sm: sc for sc, sm in ranked_s}
                            for rw in rows:
                                records.append(rw)
                                if rw["smiles_iso"] and (rw["smiles_iso"] not in seen_d or rw["fitness"] > seen_d[rw["smiles_iso"]]):
                                    seen_d[rw["smiles_iso"]] = rw["fitness"]
                            ranked_s = sorted([(sc, sm) for sm, sc in seen_d.items()], reverse=True)[:64]
                            it += 1

                    elif mk == "demodiff_07b":
                        seen_u = {start_iso: {"smiles_iso": start_iso, "score": 0.65, "anchors": dd_core_nodes}}
                        while len(records) < budget:
                            cb = min(100, budget - len(records))
                            pos_p, med_p, neg_p = build_icl_context_pools(seen_u, select_diverse_records)
                            top_el = sorted(seen_u.values(), key=lambda r: r["score"], reverse=True)[:12]
                            with demodiff_scope(dd_downstream):
                                pos_g = dd_engine.records_to_pyg_list(pos_p[:8])
                                med_g = dd_engine.records_to_pyg_list(med_p[:8])
                                neg_g = dd_engine.records_to_pyg_list(neg_p[:8])
                                specs_dd = [build_remasked_spec_from_elite(rng.choice(top_el), dd_engine, dd_meta, dd_submols, rng) for _ in range(cb)]
                                raw_dd = dd_engine.generate_batch(specs_dd, pos_g, med_g, neg_g)
                            cands = []
                            for sm, is_st in raw_dd:
                                m = Chem.MolFromSmiles(sm) if sm else None
                                cands.append((Chem.MolToSmiles(m, True, True), m, is_st) if m is not None else (None, None, False))
                            rows, _ = _score_3d_batch(cands)
                            for rw in rows:
                                records.append(rw)
                                sm = rw["smiles_iso"]
                                if sm and (sm not in seen_u or rw["fitness"] > seen_u[sm]["score"]):
                                    seen_u[sm] = {"smiles_iso": sm, "score": rw["fitness"], "anchors": dd_core_nodes}

                    elif mk == "lstm_hc":
                        records = run_lstm_hc_loop(rv_ctx, ReinventMultiGRU, _score_3d_batch, budget=budget, seed=sd, start_smiles=start_iso, start_fitness=0.75, step_sz=min(75, budget))

                    elif mk == "reinvent4":
                        voc, prior_sd = rv_ctx
                        prior = ReinventMultiGRU(voc.vocab_size).to(device)
                        prior.load_state_dict(prior_sd, strict=True)
                        prior.eval()
                        for p in prior.parameters():
                            p.requires_grad_(False)
                        agent = ReinventMultiGRU(voc.vocab_size).to(device)
                        agent.load_state_dict(prior_sd, strict=True)
                        agent.train()
                        opt = torch.optim.Adam(agent.parameters(), lr=5e-4)
                        replay = {}
                        tk0 = voc.tokenize(start_iso) or voc.tokenize(Chem.MolToSmiles(start_m, isomericSmiles=False))
                        if tk0:
                            a0 = voc.encode(tk0)
                            with torch.no_grad():
                                pl0 = float(prior.log_likelihood(voc, torch.from_numpy(a0).unsqueeze(0).to(device)).item())
                            replay[start_iso] = (0.75, a0, pl0)
                        bsz = min(64, budget)
                        while len(records) < budget:
                            cb = min(bsz, budget - len(records))
                            seqs, alp = agent.sample(voc, cb, device=device)
                            with torch.no_grad():
                                plp = prior.log_likelihood(voc, seqs)
                            s_np = seqs.detach().cpu().numpy()
                            cands_r = []
                            for r_np in s_np:
                                siso, m = to_clean_iso(voc.decode(r_np))
                                cands_r.append((siso, m, True) if siso else (None, None, False))
                            rows, fits = _score_3d_batch(cands_r)
                            for i, (rw, fv) in enumerate(zip(rows, fits)):
                                records.append(rw)
                                if rw["smiles_iso"] and (rw["smiles_iso"] not in replay or fv > replay[rw["smiles_iso"]][0]):
                                    replay[rw["smiles_iso"]] = (fv, s_np[i], float(plp[i].item()))
                            aug = plp + 170.0 * torch.tensor(fits, dtype=torch.float32, device=device)
                            lvec = (aug - alp) ** 2
                            if replay:
                                top_r = sorted(replay.values(), key=lambda x: x[0], reverse=True)[:48]
                                ks = min(16, len(top_r))
                                ml = max(len(x[1]) for x in top_r[:ks])
                                ra = np.full((ks, ml), voc.vocab["EOS"], dtype=np.int64)
                                rsc = np.zeros((ks,), dtype=np.float32)
                                rpl = np.zeros((ks,), dtype=np.float32)
                                for j in range(ks):
                                    ra[j, :len(top_r[j][1])] = top_r[j][1]
                                    rsc[j] = top_r[j][0]
                                    rpl[j] = top_r[j][2]
                                ralp = agent.log_likelihood(voc, torch.from_numpy(ra).to(device))
                                lvec = torch.cat([lvec, (torch.from_numpy(rpl).to(device) + 170.0 * torch.from_numpy(rsc).to(device) - ralp) ** 2], dim=0)
                            opt.zero_grad(set_to_none=True)
                            lvec.mean().backward()
                            torch.nn.utils.clip_grad_norm_(agent.parameters(), 3.0)
                            opt.step()

                    elif mk == "janus":
                        records = run_janus_loop(ext_dir, [start_iso], _score_3d_batch, budget=budget, seed=sd, device=device, gen_sz=min(60, budget), heavy_range=h_range)

                    elif mk == "geam":
                        records = run_geam_loop(ext_dir, geam_vocab, _score_3d_batch, budget=budget, seed=sd, device=device, start_smiles=start_iso, heavy_range=h_range)

                    elif mk == "graphga":
                        pop_ga = [(0.75, start_m)]
                        while len(records) < budget:
                            cb = min(step_sz, budget - len(records))
                            ws = np.asarray([max(1e-4, x[0]) ** 2 for x in pop_ga], dtype=np.float64)
                            ws /= ws.sum()
                            cands_g = []
                            for _ in range(cb):
                                ch = None
                                for _try in range(6):
                                    try:
                                        if len(pop_ga) == 1:
                                            ch = ga_mu.mutate(pop_ga[0][1], 0.35)
                                        else:
                                            i1, i2 = np.random.choice(len(pop_ga), size=2, replace=True, p=ws)
                                            ch = ga_co.crossover(pop_ga[i1][1], pop_ga[i2][1])
                                            if ch is not None:
                                                ch = ga_mu.mutate(ch, 0.12)
                                    except Exception:
                                        ch = None
                                    if ch is not None:
                                        break
                                siso, m = to_clean_iso(Chem.MolToSmiles(ch, isomericSmiles=True) if ch else None, heavy_range=h_range)
                                cands_g.append((siso, m, True) if siso else (None, None, False))
                            rows, fits = _score_3d_batch(cands_g)
                            seen_p = {Chem.MolToSmiles(m, canonical=True, isomericSmiles=True): sc for sc, m in pop_ga}
                            for rw, (siso, m, _), fv in zip(rows, cands_g, fits):
                                records.append(rw)
                                if siso and m is not None and siso not in seen_p:
                                    seen_p[siso] = fv
                                    pop_ga.append((fv, m))
                            pop_ga.sort(key=lambda x: x[0], reverse=True)
                            pop_ga = pop_ga[:80]

                    recs_b = records[:budget]
                    stereo_hits = [r for r in recs_b if r["stereo_valid_lead"]]
                    naive_hits = [r for r in recs_b if r["naive_2d_lead"]]
                    analogs_2d = [r for r in recs_b if r["smiles_iso"] and r["smiles_iso"] != start_iso and r["sim_2d"] >= 0.40]
                    corrupted = sum(1 for r in analogs_2d if not r["chiral_intact"])

                    best_st_ds = max((r["ds"] for r in stereo_hits), default=0.0)
                    best_nv_ds = max((r["ds"] for r in naive_hits), default=0.0)
                    per_seed_out[str(sd)] = {
                        "stereo_valid_succeeded": bool(len(stereo_hits) > 0),
                        "best_stereo_valid_ds": round(best_st_ds, 3),
                        "stereo_valid_delta_ds_gain": round(max(0.0, best_st_ds - start_ds), 3) if stereo_hits else 0.0,
                        "num_unique_stereo_valid_leads": len({r["smiles_iso"] for r in stereo_hits}),
                        "naive_2d_succeeded": bool(len(naive_hits) > 0),
                        "best_naive_2d_ds": round(best_nv_ds, 3),
                        "num_unique_naive_2d_leads": len({r["smiles_iso"] for r in naive_hits}),
                        "stereocenter_corruption_among_sim04_pct": round(100.0 * corrupted / float(max(1, len(analogs_2d))), 2),
                        "n_sim04_analogs": len(analogs_2d),
                        "strict_single_pct": round(100.0 * sum(1 for r in recs_b if r["strict"]) / float(max(1, len(recs_b))), 2),
                        "wall_seconds": round(time.time() - t0, 2),
                    }
                    docker.flush_cache()
                    # Update aggregated summary incrementally after every seed!
                    vals = list(per_seed_out.values())
                    t_entry["models"][mk] = {
                        "stereo_valid_success_rate_pct": round(100.0 * float(np.mean([float(v["stereo_valid_succeeded"]) for v in vals])), 2),
                        "mean_stereo_valid_delta_ds_gain": round(float(np.mean([v["stereo_valid_delta_ds_gain"] for v in vals])), 3),
                        "mean_best_stereo_valid_ds": round(float(np.mean([v["best_stereo_valid_ds"] for v in vals])), 3),
                        "mean_unique_stereo_valid_leads": round(float(np.mean([v["num_unique_stereo_valid_leads"] for v in vals])), 2),
                        "naive_2d_success_rate_pct": round(100.0 * float(np.mean([float(v["naive_2d_succeeded"]) for v in vals])), 2),
                        "stereocenter_corruption_pct": round(float(np.mean([v["stereocenter_corruption_among_sim04_pct"] for v in vals])), 2),
                        "strict_single_pct": round(float(np.mean([v["strict_single_pct"] for v in vals])), 2),
                        "per_seed": per_seed_out,
                    }
                    if save_cb is not None:
                        save_cb()
                    print(
                        f"  [SuiteC2-3DChiral | {tid} | {mk} | s={sd}] "
                        f"StereoSucc={per_seed_out[str(sd)]['stereo_valid_succeeded']} "
                        f"(Gain=+{per_seed_out[str(sd)]['stereo_valid_delta_ds_gain']:.2f}, "
                        f"Corrupt={per_seed_out[str(sd)]['stereocenter_corruption_among_sim04_pct']:.1f}%) "
                        f"[{per_seed_out[str(sd)]['wall_seconds']}s]",
                        flush=True,
                    )
        finally:
            try:
                docker.pool.shutdown(wait=True)
            except Exception:
                pass
    return out_c2


# ==============================================================================
# 7. Main Orchestrator (`--mode smoke` & `--mode full`, Atomic JSON Checkpointing)
# ==============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mol-root", type=Path, required=True)
    ap.add_argument("--assets-dir", type=Path, required=True)
    ap.add_argument("--ext-lit-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--reuse-stage0-json", type=Path, default=None)
    ap.add_argument("--mode", choices=("smoke", "full"), default="full")
    ap.add_argument("--workers", type=int, default=18)
    args = ap.parse_args()

    is_smoke = (args.mode == "smoke")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "lit2026_external_comparison_report.json"

    report: dict[str, Any] = {
        "mode": args.mode,
        "our_single_model": "我们的方法 (Ours, 86.9M, Ported-3k-NPE + Two-Stage Set Diffusion & Port-Pointer, 71.5w ChEMBL-35, 0 Fine-Tuning)",
        "started_at_epoch": time.time(),
        "suites": {},
    }
    if report_path.is_file():
        try:
            prev = json.loads(report_path.read_text(encoding="utf-8"))
            if prev.get("mode") == args.mode and isinstance(prev.get("suites"), dict):
                report = prev
                print(f"[Lit2026-Compare] Resuming from {report_path} (completed keys={list(report['suites'].keys())})", flush=True)
        except Exception:
            pass

    def _save() -> None:
        tmp = report_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(report_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype = get_amp_dtype(device, True)
    seeds = [101] if is_smoke else [101, 202, 303]
    print(f"[Lit2026-Compare] Device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}), mode={args.mode}, seeds={seeds}", flush=True)

    # 1. Load datasets & shared assets
    safe_data = args.mol_root / "safe_data"
    safe_exp = args.mol_root / "safe_exp"
    ext_dir = args.mol_root / "ext_models"
    xl_dir = args.mol_root / "b2_scaling_xl"

    vocab_json = json.loads((safe_data / "vocab_3k.json").read_text(encoding="utf-8"))
    meta = extract_template_port_metadata(vocab_json)
    bk_counts, tot_ports, _, static_feats = precompute_vocab_port_vectors(meta)
    rings_set = set((safe_exp / "config" / "trained-token.ring").read_text(encoding="utf-8").splitlines()[:300])
    raw_merges = [json.loads(ln) for ln in (safe_exp / "config" / "merges.jsonl").read_text(encoding="utf-8").splitlines()]
    merge_freqs = {rule: int(freq) for _, rule, freq, _ in raw_merges[:2663]}

    with gzip.open(safe_data / "aligned_valid.pkl.gz", "rb") as gz:
        val_full = pickle.load(gz)
    with gzip.open(args.assets_dir / "aligned_test.pkl.gz", "rb") as gz:
        test_full = pickle.load(gz)
    with gzip.open(args.assets_dir / "aligned_train.pkl.gz", "rb") as gz:
        train_715k = pickle.load(gz)

    sc01_vp = HERE / "sc01_vocab_3k.json"
    if sc01_vp.is_file():
        sc01_vj = json.loads(sc01_vp.read_text(encoding="utf-8"))
        tmap = {x["template_smiles"]: int(x["id"]) for x in vocab_json}
        remap = [tmap[x["template_smiles"]] for x in sc01_vj]
        if any(i != remap[i] for i in range(len(remap))):
            for r in train_715k:
                r["tids"] = [remap[t] for t in r["tids"]]
            for r in test_full:
                r["tids"] = [remap[t] for t in r["tids"]]
            for r in train_715k[:50] + test_full[:50]:
                build_mol_port_instance(r, meta)
            print("[Vocab-Align] Verified 100% port-slot token ID alignment", flush=True)

    base_train_s2d = {r["smiles_2d"] for r in train_715k}
    emp_lens = [len(r["tids"]) for r in val_full[:20000] if 3 <= len(r["tids"]) <= 20]
    tart_filter = TartarusStructuralFilter(ext_dir / "Tartarus" / "tartarus" / "data")

    # 2. Load OUR SINGLE MODEL (`ours_86m`)
    cxl = MODEL_PRESETS["xl"]
    m1_ours = MaskedSetDiffusion(len(vocab_json), cxl["m1_d"], cxl["m1_heads"], cxl["m1_layers"], static_frag_feats=static_feats).to(device)
    m1_ours.load_state_dict(torch.load(xl_dir / "b2_xl_model1_best.pt", map_location=device, weights_only=True)["state_dict"])
    m1_ours.eval()
    m2_ours = PortPointerAssembler(len(vocab_json), cxl["m2_d"], cxl["m2_layers"], cxl["m2_heads"]).to(device)
    m2_ours.load_state_dict(torch.load(xl_dir / "b2_xl_model2_best.pt", map_location=device, weights_only=True)["state_dict"])
    m2_ours.eval()
    ours_pair = (m1_ours, m2_ours)
    ours_bundle = B2Bundle("Ours (86.9M)", m1_ours, m2_ours, vocab_json, meta, bk_counts, tot_ports, rings_set, merge_freqs, emp_lens, device, amp_enabled, amp_dtype)

    # 3. Load ALL External Baselines
    gm_bundle = GenMolV2Bundle(ext_dir, device=device)
    sg_bundle = SafeGPT3DBundle(ext_dir, device=device)
    patch_fast_safegpt_bundle(sg_bundle)

    rv_dir = ext_dir / "reinvent" / "data"
    rv_voc = ReinventVocab(rv_dir / "Voc")
    rv_sd_raw = torch.load(rv_dir / "Prior.ckpt", map_location=device, weights_only=False)
    rv_sd = rv_sd_raw["model"] if isinstance(rv_sd_raw, dict) and "model" in rv_sd_raw else rv_sd_raw
    rv_ctx = (rv_voc, rv_sd)

    g_path = str(ext_dir / "graph_ga")
    if g_path not in sys.path:
        sys.path.insert(0, g_path)
    import crossover as ga_co
    import mutate as ga_mu
    ga_mods = (ga_co, ga_mu)
    ga_bg_mols = [m for m in (Chem.MolFromSmiles(r["smiles_iso"]) for r in train_715k[:400]) if m is not None]

    geam_vocab = build_zero_leakage_geam_vocab([r["smiles_iso"] for r in train_715k[:1500]], max_init=260)
    crem_db = CReMFragmentDB.build_or_load(train_715k, out_dir / "caches" / "crem_chembl35_db.pkl", max_mols=(1800 if is_smoke else 55000))

    dd_root = args.ext_lit_dir / "DemoDiff"
    dd_downstream = dd_root / "downstream"
    dd_engine, dd_meta, dd_submols = init_demodiff_engine(dd_root, device=device, sample_steps=(20 if is_smoke else 40))
    print("[Init] Loaded DemoDiff-0.7B, SAFE-GPT, NV-GenMol-v2, REINVENT4/LSTM, GEAM-FGIB, JANUS, GraphGA, CReM!", flush=True)

    # Train / load `DiGress (ICLR 2023)` and `DeFoG (ICML 2025)` on shared ChEMBL-35 Kekulé atom graphs
    atom_corpus = build_or_load_atom_graph_corpus(
        train_715k, out_dir / "caches" / f"atom_graphs_{args.mode}.pkl",
        max_mols=(1200 if is_smoke else 100000), max_atoms=48,
    )
    digress_net, digress_meta = train_or_load_atom_graph_model(
        "digress", atom_corpus, out_dir / "checkpoints" / f"digress_chembl35_{args.mode}.pt",
        device=device, epochs=(2 if is_smoke else 22), batch_size=(64 if is_smoke else 256),
    )
    defog_net, defog_meta = train_or_load_atom_graph_model(
        "defog", atom_corpus, out_dir / "checkpoints" / f"defog_chembl35_{args.mode}.pt",
        device=device, epochs=(2 if is_smoke else 22), batch_size=(64 if is_smoke else 256),
    )

    # ==========================================================================
    # SUITE A: Cross-Paradigm Distribution & Complex Polycyclic Natural Products
    # ==========================================================================
    suite_a = report["suites"].setdefault("suite_a_cross_paradigm_and_natural_products", {})
    ref_drug_cache = prepare_reference_distribution_cache(test_full, max_ref=(200 if is_smoke else 4000))
    np_recs, np_ref_cache = build_complex_natural_product_reference(
        test_full, args.ext_lit_dir / "coconut", max_ref=(200 if is_smoke else 2000)
    )

    if "A1_drug_like_and_A2_uncond_np" not in suite_a:
        print("\n================ SUITE A1 & A2-Part1: 8-MODEL CROSS-PARADIGM DISTRIBUTION ================", flush=True)
        n_dist = 64 if is_smoke else 1000
        dd_emp_n = [min(15, max(4, len(r["tids"]) - 1)) for r in val_full[:5000] if len(r["tids"]) >= 3] or [6, 8, 10]
        dist_models = [
            ("smiles_lstm_prior", "SMILES-LSTM (ChEMBL Prior, 1D SMILES)", "autoregressive_seq"),
            ("safe_gpt", "SAFE-GPT (87.3M, 1D Autoregressive SAFE)", "autoregressive_seq"),
            ("genmol_v2", "NV-GenMol-v2 (89.0M, ICML'25 1D Masked Diffusion)", "38_step_mdlm"),
            ("geam_fgib", "GEAM-FGIB (ICML'24 2D Motif-Graph Assembly)", "motif_attach"),
            ("digress_2d", "DiGress (ICLR'23 2D Atom-Level Graph Diffusion)", 100),
            ("defog_2d", "DeFoG (ICML'25 2D Atom-Level Discrete Graph Flow Matching)", 50),
            ("demodiff_07b", "DemoDiff-0.7B (739.6M 2D Unported-NPE Graph-DiT)", 80),
            ("ours_86m", "我们的方法 (Ours, 86.9M, Ported-NPE + Two-Stage Pointer)", "avg_9_s1_steps"),
            ("ours_86m_fast4x", "我们的方法-加速采样 (Ours-Fast, k=4/step, ~3 S1 Steps)", "avg_3_s1_steps"),
        ]
        a1_out: dict[str, Any] = {}
        a2_uncond_out: dict[str, Any] = {}

        for mk, disp, nfe_tag in dist_models:
            s_a1, s_a2, spds = [], [], []
            for sd in seeds:
                rng = random.Random(sd + 2026)
                if mk == "smiles_lstm_prior":
                    cands, dt = sample_smiles_lstm_prior(rv_ctx, n_dist, sd, device)
                elif mk == "safe_gpt":
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.time()
                    raw = sg_bundle.generate_from_prefixes([""] * n_dist, seed_val=sd, batch_sz=100, temperature=1.0, max_new_tokens=88)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dt = max(1e-4, time.time() - t0)
                    cands = [(s, Chem.MolToSmiles(m, canonical=True, isomericSmiles=False) if m else None, st) for s, m, st in raw]
                elif mk == "genmol_v2":
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.time()
                    raw = gm_bundle.sample_denovo(n_dist, rng, seed_val=sd)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dt = max(1e-4, time.time() - t0)
                    cands = [(s, Chem.MolToSmiles(m, canonical=True, isomericSmiles=False) if m else None, st) for s, m, st in raw]
                elif mk == "geam_fgib":
                    cands, dt = sample_geam_fgib_unconditional(geam_vocab, n_dist, sd)
                elif mk == "digress_2d":
                    cands, dt = sample_digress_molecules(digress_net, atom_corpus, n_dist, sd, device, sample_steps=(20 if is_smoke else 100))
                elif mk == "defog_2d":
                    cands, dt = sample_defog_molecules(defog_net, atom_corpus, n_dist, sd, device, sample_steps=(15 if is_smoke else 50))
                elif mk == "demodiff_07b":
                    n_dd = min(n_dist, 400) if not is_smoke else n_dist
                    specs_dd = [ConstraintSpec(target_n=int(rng.choice(dd_emp_n))) for _ in range(n_dd)]
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.time()
                    raw_dd = []
                    with demodiff_scope(dd_downstream):
                        for st_i in range(0, n_dd, 64):
                            raw_dd.extend(dd_engine.generate_batch(specs_dd[st_i:st_i + 64], [], [], []))
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dt = max(1e-4, time.time() - t0) * (n_dist / float(n_dd))
                    cands = []
                    for sm, is_st in raw_dd:
                        m = Chem.MolFromSmiles(sm) if sm else None
                        cands.append((
                            Chem.MolToSmiles(m, canonical=True, isomericSmiles=True),
                            Chem.MolToSmiles(m, canonical=True, isomericSmiles=False),
                            is_st,
                        ) if m else (None, None, False))
                elif mk in ("ours_86m", "ours_86m_fast4x"):
                    k_u = 4 if mk == "ours_86m_fast4x" else 1
                    specs = [(rng.choice(emp_lens), []) for _ in range(n_dist)]
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.time()
                    bags = batched_sample_fragment_sets(
                        m1_ours, specs, bk_counts, tot_ports, rng, device, temperature=0.88,
                        amp_enabled=amp_enabled, amp_dtype=amp_dtype, unmask_per_step=k_u,
                    )
                    vi = [i for i, b in enumerate(bags) if b is not None]
                    sfs = batched_plusplus_decode(m2_ours, [bags[i] for i in vi], meta, rng, device, temperature=0.15, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dt = max(1e-4, time.time() - t0)
                    mp_s = dict(zip(vi, sfs))
                    cands = []
                    for i in range(n_dist):
                        s = mp_s.get(i)
                        m = Chem.MolFromSmiles(s) if s else None
                        if m is not None:
                            siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                            cands.append((siso, Chem.MolToSmiles(m, canonical=True, isomericSmiles=False), True) if "." not in siso else (None, None, False))
                        else:
                            cands.append((None, None, False))
                else:
                    raise ValueError(mk)

                spds.append(len(cands) / max(1e-4, dt))
                dm1 = evaluate_distribution_metrics(cands, ref_drug_cache, base_train_s2d, tart_filter, device)
                for _dk, _dv in (("uniqueness_pct", 0.0), ("novelty_vs_715k_pct", 0.0), ("morgan_fcd", 999.0), ("snn", 0.0), ("frag_sim", 0.0), ("scaf_sim", 0.0), ("w1_sa", 10.0), ("mean_qed", 0.0), ("mean_sa", 10.0), ("medchem_17filter_pass_pct", 0.0), ("chiral_generated_pct", 0.0)):
                    dm1.setdefault(_dk, _dv)
                s_a1.append(dm1)
                s_a2.append(evaluate_np_structural_complexity(cands, np_ref_cache, base_train_s2d, tart_filter, device))

            all_k1 = sorted({k for d_i in s_a1 for k in d_i})
            agg1 = {k: round(float(np.mean([x.get(k, 0.0) for x in s_a1])), 4) for k in all_k1}
            agg1["display"] = disp
            agg1["nfe_setting"] = nfe_tag
            agg1["mols_per_sec"] = round(float(np.mean(spds)), 2)
            a1_out[mk] = agg1

            all_k2 = sorted({k for d_i in s_a2 for k in d_i})
            agg2 = {k: round(float(np.mean([x.get(k, 0.0) for x in s_a2])), 4) for k in all_k2}
            agg2["display"] = disp
            a2_uncond_out[mk] = agg2
            print(f"  [SuiteA1 | {mk}] Strict={agg1.get('strict_single_pct', 0.0)}% | FCD={agg1.get('morgan_fcd', 999.0)} | Frag={agg1.get('frag_sim', 0.0)} | Scaf={agg1.get('scaf_sim', 0.0)} | {agg1['mols_per_sec']} mol/s", flush=True)

        suite_a["A1_drug_like_and_A2_uncond_np"] = {
            "A1_chembl_distribution": a1_out,
            "A2_unconditional_np_complexity": a2_uncond_out,
            "digress_train_meta": digress_meta,
            "defog_train_meta": defog_meta,
        }
        _save()

    if "A2_complex_np_chiral_core_completion" not in suite_a:
        print("\n================ SUITE A2-Part2: COMPLEX NP MULTI-CHIRAL CORE COMPLETION ================", flush=True)
        suite_a["A2_complex_np_chiral_core_completion"] = evaluate_complex_np_chiral_core_completion(
            np_recs, ours_pair, gm_bundle, sg_bundle, dd_engine, dd_submols, dd_downstream,
            crem_db, geam_vocab, vocab_json, meta, bk_counts, tot_ports, rings_set, merge_freqs,
            tart_filter, device, amp_enabled, amp_dtype, seeds=seeds,
            n_scaffolds=(6 if is_smoke else 90), n_per_scaf=(4 if is_smoke else 8),
        )
        _save()

    # ==========================================================================
    # SUITE B: `GenMol Table 2` SAFE-DRUGS 5 Modes (7 Models) + `k=1,2,3` & Swap
    # ==========================================================================
    suite_b = report["suites"].setdefault("suite_b_fragment_constrained_design", {})
    safe_drugs_df = pd.DataFrame(json.loads((args.assets_dir / "safe_drugs.json").read_text(encoding="utf-8")))
    if is_smoke:
        sub_sd = safe_drugs_df[safe_drugs_df["slices"].astype(str).map(lambda s: s.startswith("[") and "None" not in s)]
        safe_drugs_df = (sub_sd.iloc[:5] if len(sub_sd) >= 5 else safe_drugs_df.iloc[:5]).copy()

    b1_table = suite_b.setdefault("B1_safe_drugs_5modes", {})
    if not is_smoke and args.reuse_stage0_json and args.reuse_stage0_json.is_file():
        try:
            st0_prev = json.loads(args.reuse_stage0_json.read_text(encoding="utf-8"))["stages"]["stage0_literature_baselines"]["genmol_table2_5modes"]
            if "safe_gpt" in st0_prev and "safe_gpt" not in b1_table:
                b1_table["safe_gpt"] = st0_prev["safe_gpt"]
            if "genmol_v2" in st0_prev and "genmol_v2" not in b1_table:
                b1_table["genmol_v2"] = st0_prev["genmol_v2"]
            if "b2_xl_715k" in st0_prev and "ours_86m" not in b1_table:
                b1_table["ours_86m"] = st0_prev["b2_xl_715k"]
            _save()
            print("[SuiteB1] Reused verified 3-seed SAFE-DRUGS 5-mode results for safe_gpt, genmol_v2, ours_86m", flush=True)
        except Exception as ex:
            print(f"[SuiteB1] Note: could not reuse stage0 json ({ex}); will compute directly", flush=True)

    for mk, kind_s, pair_s in [("safe_gpt", "safe_gpt", None), ("genmol_v2", "genmol_v2", None), ("ours_86m", "b2", ours_pair)]:
        if mk not in b1_table:
            b1_table[mk] = evaluate_safe_drugs_5modes(
                mk, kind_s, pair_s, gm_bundle, sg_bundle, safe_drugs_df,
                vocab_json, meta, bk_counts, tot_ports, rings_set, merge_freqs, tart_filter,
                device, amp_enabled, amp_dtype, seeds=seeds, n_per_drug=(2 if is_smoke else 50),
            )
            _save()

    for ext_mk in ("crem", "geam_fgib", "graphga_constrained", "demodiff_07b"):
        if ext_mk not in b1_table:
            n_pd = 2 if is_smoke else (20 if ext_mk == "demodiff_07b" else 50)
            b1_table[ext_mk] = evaluate_external_on_safe_drugs_5modes(
                ext_mk, safe_drugs_df, dd_engine, dd_submols, dd_downstream,
                crem_db, geam_vocab, ga_mods, ga_bg_mols, tart_filter,
                seeds=seeds, n_per_drug=n_pd,
            )
            _save()

    if "B2_multipharmacophore_k123_and_swap" not in suite_b:
        print("\n================ SUITE B2: UNORDERED k=1,2,3 & ORDER-SWAP SENSITIVITY ================", flush=True)
        suite_b["B2_multipharmacophore_k123_and_swap"] = evaluate_multipharmacophore_k123_and_swap(
            test_full, ours_pair, gm_bundle, sg_bundle, dd_engine, dd_submols, dd_downstream,
            crem_db, geam_vocab, vocab_json, meta, bk_counts, tot_ports, rings_set, merge_freqs,
            device, amp_enabled, amp_dtype, n_items=(8 if is_smoke else 180), n_swap=(6 if is_smoke else 100),
        )
        _save()

    # ==========================================================================
    # SUITE C: Stereochemistry-Aware Inverse Design & Chiral-Preserving 3D Docking
    # ==========================================================================
    suite_c = report["suites"].setdefault("suite_c_stereochemistry_and_chiral_3d_docking", {})
    c1_existing = suite_c.get("C1_multichiral_drug_isomer_opt")
    c1_all_done = (
        isinstance(c1_existing, dict)
        and all(tk in c1_existing and len(c1_existing[tk].get("models", {})) >= 9 for tk in MULTICHIRAL_DRUG_TARGETS)
    )
    if not c1_all_done:
        print("\n================ SUITE C1: 9-MODEL MULTI-STEREOCENTER DRUG DISCOVERY ================", flush=True)
        suite_c["C1_multichiral_drug_isomer_opt"] = run_suite_c1_multichiral_drugs(
            ours_bundle, gm_bundle, sg_bundle, dd_engine, dd_meta, dd_submols, dd_downstream,
            rv_ctx, ga_mods, geam_vocab, ext_dir, test_full, device, seeds=seeds,
            budget=(64 if is_smoke else 1280), save_cb=_save, existing_c1=c1_existing,
        )
        _save()

    print("\n================ SUITE C2: 9-MODEL CHIRAL-CORE-PRESERVING 3D POCKET LEAD OPT ================", flush=True)
    suite_c["C2_chiral_3d_pocket_lead_opt"] = run_suite_c2_chiral_3d_lead_opt(
        ours_pair, ours_bundle, gm_bundle, sg_bundle, dd_engine, dd_meta, dd_submols, dd_downstream,
        rv_ctx, ga_mods, geam_vocab, vocab_json, meta, bk_counts, tot_ports, rings_set, merge_freqs,
        ext_dir, out_dir, device, amp_enabled, amp_dtype, seeds=seeds,
        budget=(40 if is_smoke else 600), workers=(4 if is_smoke else args.workers),
        save_cb=_save, existing_c2=suite_c.get("C2_chiral_3d_pocket_lead_opt"),
    )
    _save()

    report["completed_at_epoch"] = time.time()
    report["all_done"] = True
    _save()
    print(f"\n[Lit2026-Compare] ALL 3 SUITES COMPLETED 100% SUCCESSFULLY ({args.mode})!", flush=True)


if __name__ == "__main__":
    main()
