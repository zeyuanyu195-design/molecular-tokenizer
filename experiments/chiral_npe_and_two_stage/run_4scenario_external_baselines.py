"""Unified 4-Scenario Official External Baselines Suite on `sh01` (48GB RTX 4090):

Evaluates 2 paradigm-matched official external representative baselines per scenario under
the exact same tasks, 450-demo pools (`extended_450_pools.json`), oracles, and seeds `[101, 202, 303]`
as `B2-Base (15.43M)` and `B2-XL (86.89M)` on `fj01`:

- Scenario 1 (De Novo Generation + Multi-Motif Inpainting `k=1,2,3` + Anchor Order-Swap `[A,B]` vs `[B,A]`):
    1. `SAFE-GPT` (`87.3M`, official `datamol-io/safe-gpt`)
    2. `NV-GenMol-v2` (`89.0M`, official `nvidia/NV-GenMol-89M-v2`, ICML 2025)

- Scenario 2 (Stereochemistry Preservation & Chiral Drug Enantiomer-Selective MPO:
              `2A` Chiral Motif Completion + `2B` `(R)-Albuterol` + `2C` `(S)-Escitalopram`):
    1. `DemoDiff-0.7B` (`739.6M`, official `liuganghuggingface/DemoDiff-0.7B`)
    2. `NV-GenMol-v2` (`89.0M`, official `nvidia/NV-GenMol-89M-v2`)

- Scenario 3 (Few-Shot / One-Shot 100-Oracle-Call Setting, 0 weight updates, shared 450 demos on
              `osimertinib_mpo`, `perindopril_mpo`, and `gsk3b_jnk3_mpo`):
    1. `DemoDiff-0.7B` (`739.6M`, native In-Context Learning)
    2. `NV-GenMol-v2` (`89.0M`, 450-demo enriched fragment conditioning + RF-450 Top-100)

- Scenario 4 (Closed-Loop `2,560`-Budget PMO Optimization, shared 450 warm-start pool on
              `osimertinib_mpo`, `perindopril_mpo`, and `gsk3b_jnk3_mpo` with Unique & Novel Murcko Scaffolds):
    1. `GraphGA` (Jensen 2019 / PMO Official Graph Genetic Algorithm, 0 weight updates)
    2. `REINVENT 4` (Official ChEMBL SMILES Prior + Online Policy Gradient RL Fine-Tuning)
"""
from __future__ import annotations

import argparse
import gzip
import heapq
import json
import math
import os
import pickle
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, QED
from sklearn.ensemble import RandomForestRegressor

RDLogger.DisableLog("rdApp.*")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from oracles_and_mining import compute_raw_descriptors, sascorer  # noqa: E402
from shared_4scenario_tasks import (  # noqa: E402
    CHIRAL_DRUG_TASKS,
    build_or_load_extended_450_pools,
    compute_intdiv1,
    murcko_scaffold_smiles,
    score_chiral_enantiomer_mpo,
    score_perindopril_mpo,
    wasserstein_1d,
)
from step5_baseline0_and_dual_kinase import DualKinaseEvaluator  # noqa: E402


def _build_chiral_template_submol(smi_or_tsmi: str, is_ported: bool) -> Chem.Mol | None:
    """Build aromatized RDKit substructure query preserving `@/@@` chirality on internal chiral centers."""
    if "@" not in smi_or_tsmi:
        return None
    if is_ported:
        capped = re.sub(r"\[\*:(\d+)\]", lambda m: f"[{14 + int(m.group(1))}CH3]", smi_or_tsmi)
        m = Chem.MolFromSmiles(capped)
        if m is None or len(Chem.FindMolChiralCenters(m, includeUnassigned=False)) == 0:
            return None
        wild = Chem.MolFromSmarts("[!#1]").GetAtomWithIdx(0)
        rw = Chem.RWMol(m)
        for a in list(rw.GetAtoms()):
            if a.GetIsotope() >= 14:
                rw.ReplaceAtom(a.GetIdx(), wild)
        return rw.GetMol()
    m = Chem.MolFromSmiles(smi_or_tsmi)
    if m is None or len(Chem.FindMolChiralCenters(m, includeUnassigned=False)) == 0:
        return None
    return m


# ==============================================================================
# Helper: Strict vs Post-Fixed SAFE String Decoding (for SAFE-GPT & NV-GenMol-v2)
# ==============================================================================

def decode_safe_strict_and_fixed(raw_safe_str: str, is_bracket_safe: bool = False) -> tuple[str | None, str | None, bool]:
    """Return `(canon_iso_largest, canon_2d_largest, is_strict_single_comp)`:
    - `is_strict_single_comp`: True iff the raw generated SAFE string decodes WITHOUT fragment dropping
      (`fix=False`) into a valid 1-component RDKit molecule (`"." not in raw_smi`).
    - `canon_iso_largest`, `canon_2d_largest`: Canonical SMILES of the strict molecule (if strict-valid),
      or of the post-fixed largest component (`fix=True`, matching official GenMol/SAFE-GPT postprocessing)
      so `AnyValid` is also measured fairly.
    """
    import safe as sf
    if not raw_safe_str or not raw_safe_str.strip():
        return None, None, False
    s_conv = raw_safe_str.strip()
    if is_bracket_safe:
        from genmol.utils.bracket_safe_converter import bracketsafe2safe
        try:
            s_conv = bracketsafe2safe(s_conv)
        except Exception:
            return None, None, False

    # 1. Raw strict check (no fragment deletion)
    try:
        raw_smi = sf.decode(s_conv, canonical=True, ignore_errors=True)
    except Exception:
        raw_smi = None
    if raw_smi and "." not in raw_smi:
        m = Chem.MolFromSmiles(raw_smi)
        if m is not None:
            return (
                Chem.MolToSmiles(m, canonical=True, isomericSmiles=True),
                Chem.MolToSmiles(m, canonical=True, isomericSmiles=False),
                True,
            )

    # 2. Official post-fixed largest component (`fix=True`) for `AnyValid`
    try:
        kept_frags = [fg for fg in s_conv.split(".") if fg and sf.decode(fg, ignore_errors=True) is not None]
        fix_smi = sf.decode(".".join(kept_frags), canonical=True, ignore_errors=True) if kept_frags else None
    except Exception:
        fix_smi = None
    if not fix_smi:
        return None, None, False
    largest = max(fix_smi.split("."), key=len)
    m = Chem.MolFromSmiles(largest)
    if m is None:
        return None, None, False
    return (
        Chem.MolToSmiles(m, canonical=True, isomericSmiles=True),
        Chem.MolToSmiles(m, canonical=True, isomericSmiles=False),
        False,
    )


def decompose_mol_to_aligned_safe_blocks(smi_iso: str) -> tuple[list[str], list[str], list[Chem.Mol], list[Chem.Mol | None]] | None:
    """Decompose `smi_iso` via SAFE's native BRICS cutter (`canonical=False, randomize=False`) so index `i` aligns across:
    - `std_blocks[i]`     : Standard SAFE block for `SAFE-GPT`
    - `bracket_blocks[i]` : Extended Bracket-SAFE `<k>` block for `NV-GenMol-v2`
    - `clean_2d_q[i]`     : Sanitized 2D RDKit substructure query (with `n_heavy >= 4` filterable)
    - `chiral_q[i]`       : Enantiomer-discriminating SMARTS query if fragment `i` has `@`/`@@`, else `None`
    """
    import datamol as dm
    import safe as sf
    from genmol.utils.bracket_safe_converter import BracketSAFEConverter

    try:
        mol = dm.to_mol(smi_iso, remove_hs=False)
        if mol is None:
            return None
        c_std = sf.SAFEConverter(ignore_stereo=False)
        c_brk = BracketSAFEConverter(ignore_stereo=False)
        s_std = c_std.encoder(smi_iso, canonical=False, randomize=False, allow_empty=True)
        s_brk = c_brk.encoder(smi_iso, canonical=False, randomize=False, allow_empty=True)
        b_std = s_std.split(".")
        b_brk = s_brk.split(".")
        if len(b_std) != len(b_brk) or len(b_std) < 2:
            return None

        # Replicate exact `c_std._fragment(mol, allow_empty=True)` cut to get index-aligned RDKit fragment Mols
        m_work = Chem.Mol(mol)
        bond_map_id = 1
        for atom in m_work.GetAtoms():
            if atom.GetAtomicNum() == 0:
                atom.SetAtomMapNum(0)
                atom.SetIsotope(bond_map_id)
                bond_map_id += 1
        matching_bonds = c_std._fragment(m_work, allow_empty=True)
        bonds = [m_work.GetBondBetweenAtoms(ia, ib).GetIdx() for ia, ib in matching_bonds]
        if not bonds:
            return None
        frag_mol = Chem.FragmentOnBonds(
            m_work, bonds, dummyLabels=[(i + bond_map_id, i + bond_map_id) for i in range(len(bonds))]
        )
        frags = list(Chem.GetMolFrags(frag_mol, asMols=True))
        if len(frags) != len(b_std):
            return None

        clean_2d_q: list[Chem.Mol] = []
        chiral_q: list[Chem.Mol | None] = []
        ported_frags: list[str] = []
        dummy_pat = Chem.MolFromSmiles("*")
        for fg in frags:
            fg_smi_iso = Chem.MolToSmiles(fg, isomericSmiles=True, canonical=True)
            ported_frags.append(re.sub(r"\[\d+\*\]", "[*]", fg_smi_iso))
            # Strip `[k*]` dummies to obtain clean 2D heavy-atom substructure query
            clean_m = Chem.DeleteSubstructs(fg, dummy_pat)
            try:
                Chem.SanitizeMol(clean_m)
                s2d = Chem.MolToSmiles(clean_m, canonical=True, isomericSmiles=False)
                q2d = Chem.MolFromSmiles(s2d)
            except Exception:
                q2d = None
            if q2d is None:
                return None
            clean_2d_q.append(q2d)

            # Chiral query if `@` in `fg_smi_iso` and >= 4 heavy atoms
            if "@" in fg_smi_iso and q2d.GetNumHeavyAtoms() >= 4:
                # Convert `[12*]` isotope dummies to `[*:1]` style so `_build_chiral_template_submol(..., is_ported=True)` caps them cleanly
                idx_cnt = [0]
                def _repl(m_obj):
                    idx_cnt[0] += 1
                    return f"[*:{idx_cnt[0]}]"
                ported_like = re.sub(r"\[\d+\*\]", _repl, fg_smi_iso)
                cq = _build_chiral_template_submol(ported_like, is_ported=True)
                chiral_q.append(cq)
            else:
                chiral_q.append(None)
        return b_std, b_brk, clean_2d_q, chiral_q, ported_frags
    except Exception:
        return None


def build_ordered_safe_prefix(
    ported_frags_ordered: list[str],
    use_bracket: bool = False,
    ignore_stereo: bool = False,
    fallback_blocks: list[str] | None = None,
) -> str:
    """Encode an ordered sequence of `[A, B, ...]` ported BRICS fragments with fresh sequential
    open attachment digits (`allow_empty=True, canonical=False, randomize=False`), matching official
    `SAFE` / `NV-GenMol` multi-fragment conditioning without out-of-order sliced ring numbers.
    """
    import safe as sf
    from genmol.utils.bracket_safe_converter import BracketSAFEConverter

    cnt = [0]

    def _num_dummy(_m):
        cnt[0] += 1
        return f"[{cnt[0]}*]"

    numbered = re.sub(r"\[\*\]", _num_dummy, ".".join(ported_frags_ordered))
    conv = (
        BracketSAFEConverter(slicer=None, ignore_stereo=ignore_stereo)
        if use_bracket
        else sf.SAFEConverter(slicer=None, ignore_stereo=ignore_stereo)
    )
    try:
        enc = conv.encoder(numbered, canonical=False, randomize=False, allow_empty=True)
        if enc:
            return enc + "."
    except Exception:
        pass
    if fallback_blocks:
        fb = ".".join(fallback_blocks) + "."
        return re.sub(r"@@?", "", fb) if ignore_stereo else fb
    return ""


def _score_task_mols(task: str, mols_list: list[Chem.Mol], dual_eval: DualKinaseEvaluator) -> list[dict[str, float]]:
    if not mols_list:
        return []
    if task == "gsk3b_jnk3_mpo":
        return dual_eval.score_mols_batch(mols_list)
    out = []
    if task == "osimertinib_mpo":
        for m in mols_list:
            qv, _, sv, _, _, ov = compute_raw_descriptors(m)
            out.append({task: ov, "qed": qv, "sa": sv})
    elif task == "perindopril_mpo":
        for m in mols_list:
            pv, qv, sv = score_perindopril_mpo(m)
            out.append({task: pv, "qed": qv, "sa": sv})
    else:
        raise ValueError(task)
    return out


# ==============================================================================
# SCENARIO 4 BASELINES: `GraphGA` & `REINVENT 4` (Matched 2,560-Budget Closed-Loop)
# ==============================================================================

def run_scenario4_graphga(
    ext_dir: Path,
    pools: dict[str, dict[str, list[dict[str, Any]]]],
    dual_eval: DualKinaseEvaluator,
    seeds: list[int],
    budget: int = 2560,
) -> dict[str, Any]:
    g_path = str(ext_dir / "graph_ga")
    if g_path not in sys.path:
        sys.path.insert(0, g_path)
    import crossover as ga_co
    import mutate as ga_mu

    res_ga: dict[str, Any] = {}
    pop_size = 120
    offspring_size = 64
    mutation_rate = 0.067

    for task in ("osimertinib_mpo", "perindopril_mpo", "gsk3b_jnk3_mpo"):
        is_dual = (task == "gsk3b_jnk3_mpo")
        pd = pools[task]
        demo_s2d = {r["smiles_2d"] for sk in ("pos", "med", "neg") for r in pd[sk]}
        init_pop = []
        for r in pd["pos"]:
            m = Chem.MolFromSmiles(r["smiles_iso"])
            if m is not None:
                init_pop.append((float(r["score"]), m))

        cl_runs = []
        for sd in seeds:
            random.seed(sd)
            np.random.seed(sd)
            pop = list(init_pop[:pop_size])
            seen_mols: dict[str, dict[str, float]] = {}
            quad_s2d: dict[str, Chem.Mol] = {}
            heap10: list[tuple[float, str]] = []
            auc_trace: list[float] = []
            n_att = n_str = 0
            t0 = time.time()

            while n_att < budget:
                cur_n = min(offspring_size, budget - n_att)
                ws = np.asarray([max(1e-4, x[0]) ** 2 for x in pop], dtype=np.float64)
                ws /= ws.sum()
                children: list[Chem.Mol | None] = []
                for _ in range(cur_n):
                    ch = None
                    for _try in range(5):
                        i1, i2 = np.random.choice(len(pop), size=2, replace=True, p=ws)
                        try:
                            ch = ga_co.crossover(pop[i1][1], pop[i2][1])
                            if ch is not None:
                                ch = ga_mu.mutate(ch, mutation_rate)
                        except Exception:
                            ch = None
                        if ch is not None:
                            break
                    children.append(ch)

                v_slots, v_mols = [], []
                for i, ch in enumerate(children):
                    if ch is not None:
                        try:
                            siso = Chem.MolToSmiles(ch, canonical=True, isomericSmiles=True)
                            s2d = Chem.MolToSmiles(ch, canonical=True, isomericSmiles=False)
                            m_clean = Chem.MolFromSmiles(siso)
                        except Exception:
                            siso, s2d, m_clean = None, None, None
                        if m_clean is not None and siso and "." not in siso:
                            v_slots.append((i, m_clean, siso, s2d))
                            v_mols.append(m_clean)
                sc_list = _score_task_mols(task, v_mols, dual_eval)
                slot_sc = {v_slots[k][0]: (v_slots[k][1], v_slots[k][2], v_slots[k][3], sc_list[k]) for k in range(len(v_slots))}

                new_pop_cands = []
                for i in range(cur_n):
                    n_att += 1
                    if i in slot_sc:
                        n_str += 1
                        m, _siso, s2d, sd_d = slot_sc[i]
                        sc = float(sd_d[task])
                        new_pop_cands.append((sc, m, s2d))
                        if s2d not in demo_s2d and s2d not in seen_mols:
                            seen_mols[s2d] = {"score": sc, "sa": float(sd_d["sa"]), "qed": float(sd_d["qed"])}
                            if is_dual and sd_d.get("is_quad_hit", 0.0) > 0.5:
                                quad_s2d[s2d] = m
                            if len(heap10) < 10:
                                heapq.heappush(heap10, (sc, s2d))
                            elif sc > heap10[0][0]:
                                heapq.heapreplace(heap10, (sc, s2d))
                    auc_trace.append(float(np.mean([x[0] for x in heap10])) if heap10 else 0.25)

                # Deduplicate & keep Top `pop_size`
                merged_by_s2d: dict[str, tuple[float, Chem.Mol]] = {}
                for sc, m in pop:
                    s2 = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                    if s2 not in merged_by_s2d or sc > merged_by_s2d[s2][0]:
                        merged_by_s2d[s2] = (sc, m)
                for sc, m, s2 in new_pop_cands:
                    if s2 not in merged_by_s2d or sc > merged_by_s2d[s2][0]:
                        merged_by_s2d[s2] = (sc, m)
                pop = sorted(merged_by_s2d.values(), key=lambda x: x[0], reverse=True)[:pop_size]

            ranked = sorted(seen_mols.items(), key=lambda kv: kv[1]["score"], reverse=True)
            t1 = float(ranked[0][1]["score"]) if ranked else 0.0
            t10 = float(np.mean([x[1]["score"] for x in ranked[:10]])) if ranked else 0.0
            sa10 = float(np.mean([x[1]["sa"] for x in ranked[:10]])) if ranked else 10.0
            scaf100 = {murcko_scaffold_smiles(Chem.MolFromSmiles(s), s) for s, _ in ranked[:100]}
            m_set, nm_set = set(), set()
            n_nov_q = 0
            if is_dual:
                for s2d_q, mq in quad_s2d.items():
                    scaf = murcko_scaffold_smiles(mq, s2d_q)
                    m_set.add(scaf)
                    if dual_eval.is_novel_vs_dual_ref(mq):
                        n_nov_q += 1
                        nm_set.add(scaf)
            cl_runs.append({
                "seed": sd,
                "top1": round(t1, 4),
                "top10_mean": round(t10, 4),
                "auc_top10": round(float(np.mean(auc_trace[:budget])), 4),
                "mean_sa_top10": round(sa10, 3),
                "strict_single_component_rate": round(n_str / float(max(1, n_att)), 4),
                "unique_scaffolds_in_top100": len(scaf100),
                "quad_hit_total": len(quad_s2d),
                "quad_hit_unique_murcko_scaffolds": len(m_set),
                "novel_quad_hit_total_ecfp6_lt_04": n_nov_q,
                "novel_quad_hit_unique_murcko_scaffolds": len(nm_set),
                "wall_seconds": round(time.time() - t0, 2),
            })
        agg = {f"{k}_mean": round(float(np.mean([r[k] for r in cl_runs])), 4) for k in cl_runs[0] if k != "seed"}
        agg["top10_mean_std"] = round(float(np.std([r["top10_mean"] for r in cl_runs])), 4)
        agg["per_seed"] = cl_runs
        res_ga[task] = agg
        print(
            f"[Scenario 4 GraphGA | {task}] Top10={agg['top10_mean_mean']:.4f}+/-{agg['top10_mean_std']:.4f} "
            f"| SA={agg['mean_sa_top10_mean']:.2f} | Single={agg['strict_single_component_rate_mean']*100:.1f}%"
            + (f" | QuadHits={agg['quad_hit_total_mean']:.1f} (UniqScaf={agg['quad_hit_unique_murcko_scaffolds_mean']:.1f}, NovScaf={agg['novel_quad_hit_unique_murcko_scaffolds_mean']:.1f})" if is_dual else ""),
            flush=True,
        )
    return res_ga


class ReinventVocab:
    def __init__(self, voc_file: Path, max_length: int = 140):
        self.special_tokens = ["EOS", "GO"]
        chars = sorted(set(voc_file.read_text(encoding="utf-8").split()))
        self.chars = chars + self.special_tokens
        self.vocab_size = len(self.chars)
        self.vocab = {c: i for i, c in enumerate(self.chars)}
        self.reversed_vocab = {i: c for i, c in enumerate(self.chars)}
        self.max_length = max_length

    def tokenize(self, smiles: str) -> list[str] | None:
        s = smiles.replace("Cl", "L").replace("Br", "R")
        parts = re.split(r"(\[[^\[\]]{1,6}\])", s)
        toks: list[str] = []
        for p in parts:
            if not p:
                continue
            if p.startswith("["):
                toks.append(p)
            else:
                toks.extend(list(p))
        toks.append("EOS")
        if len(toks) > self.max_length or any(t not in self.vocab for t in toks):
            return None
        return toks

    def encode(self, toks: list[str]) -> np.ndarray:
        arr = np.zeros((len(toks),), dtype=np.int64)
        for i, t in enumerate(toks):
            arr[i] = self.vocab[t]
        return arr

    def decode(self, seq: list[int] | np.ndarray) -> str:
        eos_id = self.vocab["EOS"]
        out = []
        for idx in seq:
            ii = int(idx)
            if ii == eos_id:
                break
            out.append(self.reversed_vocab.get(ii, ""))
        return "".join(out).replace("L", "Cl").replace("R", "Br")


class ReinventMultiGRU(nn.Module):
    """PyTorch 2.x clean implementation matching `Prior.ckpt` state_dict keys 1-to-1 (`strict=True`)."""
    def __init__(self, voc_size: int):
        super().__init__()
        self.embedding = nn.Embedding(voc_size, 128)
        self.gru_1 = nn.GRUCell(128, 512)
        self.gru_2 = nn.GRUCell(512, 512)
        self.gru_3 = nn.GRUCell(512, 512)
        self.linear = nn.Linear(512, voc_size)

    def step(self, x_tok: torch.Tensor, h: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.embedding(x_tok)
        h0 = self.gru_1(x, h[0])
        h1 = self.gru_2(h0, h[1])
        h2 = self.gru_3(h1, h[2])
        return self.linear(h2), [h0, h1, h2]

    def sample(self, voc: ReinventVocab, batch_size: int, device: torch.device, max_len: int = 140):
        go_id = voc.vocab["GO"]
        eos_id = voc.vocab["EOS"]
        x = torch.full((batch_size,), go_id, dtype=torch.long, device=device)
        h = [torch.zeros((batch_size, 512), device=device) for _ in range(3)]
        finished = torch.zeros((batch_size,), dtype=torch.bool, device=device)
        seqs = []
        log_probs = torch.zeros((batch_size,), device=device)

        for _ in range(max_len):
            logits, h = self.step(x, h)
            lp = F.log_softmax(logits, dim=-1)
            pr = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(pr, 1).squeeze(-1)
            nxt = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
            step_lp = lp.gather(1, nxt.unsqueeze(1)).squeeze(1)
            log_probs = log_probs + torch.where(finished, torch.zeros_like(step_lp), step_lp)
            seqs.append(nxt)
            finished = finished | (nxt == eos_id)
            x = nxt
            if bool(finished.all()):
                break
        return torch.stack(seqs, dim=1), log_probs

    def log_likelihood(self, voc: ReinventVocab, target_seqs: torch.Tensor) -> torch.Tensor:
        bs, T = target_seqs.shape
        device = target_seqs.device
        go_id = voc.vocab["GO"]
        eos_id = voc.vocab["EOS"]
        x = torch.full((bs,), go_id, dtype=torch.long, device=device)
        h = [torch.zeros((bs, 512), device=device) for _ in range(3)]
        finished = torch.zeros((bs,), dtype=torch.bool, device=device)
        log_probs = torch.zeros((bs,), device=device)
        for t in range(T):
            logits, h = self.step(x, h)
            lp = F.log_softmax(logits, dim=-1)
            tgt = target_seqs[:, t]
            step_lp = lp.gather(1, tgt.unsqueeze(1)).squeeze(1)
            log_probs = log_probs + torch.where(finished, torch.zeros_like(step_lp), step_lp)
            finished = finished | (tgt == eos_id)
            x = tgt
        return log_probs


def run_scenario4_reinvent(
    ext_dir: Path,
    pools: dict[str, dict[str, list[dict[str, Any]]]],
    dual_eval: DualKinaseEvaluator,
    device: torch.device,
    seeds: list[int],
    budget: int = 2560,
) -> dict[str, Any]:
    rv_dir = ext_dir / "reinvent" / "data"
    voc = ReinventVocab(rv_dir / "Voc")
    prior_sd = torch.load(rv_dir / "Prior.ckpt", map_location=device, weights_only=True)

    prior = ReinventMultiGRU(voc.vocab_size).to(device)
    prior.load_state_dict(prior_sd, strict=True)
    prior.eval()
    for p in prior.parameters():
        p.requires_grad_(False)

    res_rv: dict[str, Any] = {}
    batch_sz = 64
    sigma = 500.0
    lr = 5e-4
    replay_k = 24

    for task in ("osimertinib_mpo", "perindopril_mpo", "gsk3b_jnk3_mpo"):
        is_dual = (task == "gsk3b_jnk3_mpo")
        pd = pools[task]
        demo_s2d = {r["smiles_2d"] for sk in ("pos", "med", "neg") for r in pd[sk]}

        # Pre-encode warm-start `pos_150` demos that fit `Voc` into the Experience Replay buffer!
        warm_replay: list[tuple[float, np.ndarray, float, str]] = []
        with torch.no_grad():
            for r in pd["pos"]:
                toks = voc.tokenize(r["smiles_iso"])
                if toks is None:
                    toks = voc.tokenize(r["smiles_2d"])
                if toks is not None:
                    arr = voc.encode(toks)
                    plp = float(prior.log_likelihood(voc, torch.from_numpy(arr).unsqueeze(0).to(device)).item())
                    warm_replay.append((float(r["score"]), arr, plp, r["smiles_2d"]))

        cl_runs = []
        for sd in seeds:
            random.seed(sd)
            np.random.seed(sd)
            torch.manual_seed(sd)
            agent = ReinventMultiGRU(voc.vocab_size).to(device)
            agent.load_state_dict(prior_sd, strict=True)
            agent.train()
            opt = torch.optim.Adam(agent.parameters(), lr=lr)

            replay_buf: dict[str, tuple[float, np.ndarray, float]] = {
                s2: (sc, arr, plp) for sc, arr, plp, s2 in warm_replay
            }
            seen_mols: dict[str, dict[str, float]] = {}
            quad_s2d: dict[str, Chem.Mol] = {}
            heap10: list[tuple[float, str]] = []
            auc_trace: list[float] = []
            n_att = n_str = 0
            t0 = time.time()

            while n_att < budget:
                cur_b = min(batch_sz, budget - n_att)
                seqs, agent_lp = agent.sample(voc, cur_b, device=device)
                with torch.no_grad():
                    prior_lp = prior.log_likelihood(voc, seqs)
                seqs_np = seqs.detach().cpu().numpy()
                smis = [voc.decode(row) for row in seqs_np]

                v_slots, v_mols = [], []
                for i, sm in enumerate(smis):
                    m = Chem.MolFromSmiles(sm) if sm else None
                    if m is not None:
                        siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                        s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                        if "." not in siso:
                            v_slots.append((i, m, siso, s2d))
                            v_mols.append(m)
                sc_list = _score_task_mols(task, v_mols, dual_eval)
                slot_sc = {v_slots[k][0]: (v_slots[k][1], v_slots[k][2], v_slots[k][3], sc_list[k]) for k in range(len(v_slots))}

                batch_scores = np.zeros((cur_b,), dtype=np.float32)
                for i in range(cur_b):
                    n_att += 1
                    if i in slot_sc:
                        n_str += 1
                        m, _siso, s2d, sd_d = slot_sc[i]
                        sc = float(sd_d[task])
                        batch_scores[i] = sc
                        if s2d not in replay_buf or sc > replay_buf[s2d][0]:
                            replay_buf[s2d] = (sc, seqs_np[i], float(prior_lp[i].item()))
                        if s2d not in demo_s2d and s2d not in seen_mols:
                            seen_mols[s2d] = {"score": sc, "sa": float(sd_d["sa"]), "qed": float(sd_d["qed"])}
                            if is_dual and sd_d.get("is_quad_hit", 0.0) > 0.5:
                                quad_s2d[s2d] = m
                            if len(heap10) < 10:
                                heapq.heappush(heap10, (sc, s2d))
                            elif sc > heap10[0][0]:
                                heapq.heapreplace(heap10, (sc, s2d))
                    auc_trace.append(float(np.mean([x[0] for x in heap10])) if heap10 else 0.25)

                sc_t = torch.from_numpy(batch_scores).to(device)
                aug_lp = prior_lp + sigma * sc_t
                loss_vec = (aug_lp - agent_lp) ** 2

                # Experience Replay from Top-100 buffer entries
                if len(replay_buf) >= 4:
                    top_rep = sorted(replay_buf.values(), key=lambda x: x[0], reverse=True)[:100]
                    ws_r = np.asarray([max(1e-3, x[0]) for x in top_rep], dtype=np.float64)
                    ws_r /= ws_r.sum()
                    k_s = min(replay_k, len(top_rep))
                    idxs = np.random.choice(len(top_rep), size=k_s, replace=False, p=ws_r)
                    max_l = max(len(top_rep[ii][1]) for ii in idxs)
                    eos_id = voc.vocab["EOS"]
                    rep_arr = np.full((k_s, max_l), eos_id, dtype=np.int64)
                    rep_sc = np.zeros((k_s,), dtype=np.float32)
                    rep_plp = np.zeros((k_s,), dtype=np.float32)
                    for j, ii in enumerate(idxs):
                        a_seq = top_rep[ii][1]
                        rep_arr[j, :len(a_seq)] = a_seq
                        rep_sc[j] = top_rep[ii][0]
                        rep_plp[j] = top_rep[ii][2]
                    rep_alp = agent.log_likelihood(voc, torch.from_numpy(rep_arr).to(device))
                    rep_aug = torch.from_numpy(rep_plp).to(device) + sigma * torch.from_numpy(rep_sc).to(device)
                    loss_vec = torch.cat([loss_vec, (rep_aug - rep_alp) ** 2], dim=0)

                loss = loss_vec.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 3.0)
                opt.step()

            ranked = sorted(seen_mols.items(), key=lambda kv: kv[1]["score"], reverse=True)
            t1 = float(ranked[0][1]["score"]) if ranked else 0.0
            t10 = float(np.mean([x[1]["score"] for x in ranked[:10]])) if ranked else 0.0
            sa10 = float(np.mean([x[1]["sa"] for x in ranked[:10]])) if ranked else 10.0
            scaf100 = {murcko_scaffold_smiles(Chem.MolFromSmiles(s), s) for s, _ in ranked[:100]}
            m_set, nm_set = set(), set()
            n_nov_q = 0
            if is_dual:
                for s2d_q, mq in quad_s2d.items():
                    scaf = murcko_scaffold_smiles(mq, s2d_q)
                    m_set.add(scaf)
                    if dual_eval.is_novel_vs_dual_ref(mq):
                        n_nov_q += 1
                        nm_set.add(scaf)
            cl_runs.append({
                "seed": sd,
                "top1": round(t1, 4),
                "top10_mean": round(t10, 4),
                "auc_top10": round(float(np.mean(auc_trace[:budget])), 4),
                "mean_sa_top10": round(sa10, 3),
                "strict_single_component_rate": round(n_str / float(max(1, n_att)), 4),
                "unique_scaffolds_in_top100": len(scaf100),
                "quad_hit_total": len(quad_s2d),
                "quad_hit_unique_murcko_scaffolds": len(m_set),
                "novel_quad_hit_total_ecfp6_lt_04": n_nov_q,
                "novel_quad_hit_unique_murcko_scaffolds": len(nm_set),
                "wall_seconds": round(time.time() - t0, 2),
            })
        agg = {f"{k}_mean": round(float(np.mean([r[k] for r in cl_runs])), 4) for k in cl_runs[0] if k != "seed"}
        agg["top10_mean_std"] = round(float(np.std([r["top10_mean"] for r in cl_runs])), 4)
        agg["per_seed"] = cl_runs
        res_rv[task] = agg
        print(
            f"[Scenario 4 REINVENT4 | {task}] Top10={agg['top10_mean_mean']:.4f}+/-{agg['top10_mean_std']:.4f} "
            f"| SA={agg['mean_sa_top10_mean']:.2f} | Single={agg['strict_single_component_rate_mean']*100:.1f}%"
            + (f" | QuadHits={agg['quad_hit_total_mean']:.1f} (UniqScaf={agg['quad_hit_unique_murcko_scaffolds_mean']:.1f}, NovScaf={agg['novel_quad_hit_unique_murcko_scaffolds_mean']:.1f})" if is_dual else ""),
            flush=True,
        )
    return res_rv


# ==============================================================================
# OFFICIAL `SAFE-GPT` (87.3M) — SCENARIO 1
# ==============================================================================

def run_safegpt_scenario1(
    ext_dir: Path,
    aligned_inpaint_items: list[dict[str, Any]],
    ref_props: dict[str, list[float]],
    train_s2d: set[str],
    device: torch.device,
    seeds: list[int],
    n_denovo: int = 1000,
    n_swp: int = 300,
) -> dict[str, Any]:
    from safe.tokenizer import SAFETokenizer
    try:
        from safe.trainer.model import SAFEDoubleHeadsModel
        gpt = SAFEDoubleHeadsModel.from_pretrained(str(ext_dir / "safe-gpt")).to(device)
    except ImportError:
        from safe.trainer.model import SAFEModel
        gpt = SAFEModel.from_pretrained(str(ext_dir / "safe-gpt")).model.to(device)

    tok_file = str(ext_dir / "safe-gpt" / "tokenizer.json")
    if hasattr(SAFETokenizer, "load"):
        st = SAFETokenizer.load(tok_file)
    elif hasattr(SAFETokenizer, "from_pretrained"):
        st = SAFETokenizer.from_pretrained(str(ext_dir / "safe-gpt"))
    else:
        import json as _js
        st = SAFETokenizer.from_dict(_js.loads(Path(tok_file).read_text(encoding="utf-8")))
    tk = st.get_pretrained() if hasattr(st, "get_pretrained") else st
    tk.padding_side = "left"
    if tk.pad_token_id is None:
        tk.pad_token = tk.eos_token
    gpt.eval()
    n_params = int(sum(p.numel() for p in gpt.parameters()))

    @torch.no_grad()
    def _generate_from_prefixes(prefixes: list[str], seed_val: int, batch_sz: int = 100) -> list[tuple[str | None, str | None, bool]]:
        torch.manual_seed(seed_val)
        out_dec: list[tuple[str | None, str | None, bool]] = []
        bos_id = tk.bos_token_id
        eos_id = tk.eos_token_id
        pad_id = tk.pad_token_id
        for st in range(0, len(prefixes), batch_sz):
            sub = prefixes[st:st + batch_sz]
            if all(p == "" for p in sub):
                inp = torch.full((len(sub), 1), bos_id, dtype=torch.long, device=device)
                attn = torch.ones_like(inp)
            else:
                seqs_ids = [[bos_id] + tk.encode(p, add_special_tokens=False) for p in sub]
                max_l = max(len(s) for s in seqs_ids)
                inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device=device)
                attn = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
                for b, s in enumerate(seqs_ids):
                    inp[b, max_l - len(s):] = torch.tensor(s, dtype=torch.long, device=device)
                    attn[b, max_l - len(s):] = 1
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                gen = gpt.generate(
                    input_ids=inp,
                    attention_mask=attn,
                    max_new_tokens=100,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
            raw_strs = tk.batch_decode(gen, skip_special_tokens=True)
            for rs in raw_strs:
                out_dec.append(decode_safe_strict_and_fixed(rs, is_bracket_safe=False))
        return out_dec

    # 1. De Novo Generation
    dn_runs = []
    for sd in seeds:
        t0 = time.time()
        dec = _generate_from_prefixes([""] * n_denovo, seed_val=sd, batch_sz=125)
        dt = max(1e-6, time.time() - t0)
        n_any = n_str = 0
        s2d_list, mols_v, qeds, sas, mws, logps = [], [], [], [], [], []
        for siso, s2d, is_s in dec:
            if s2d is not None:
                n_any += 1
            if s2d is not None and is_s:
                m = Chem.MolFromSmiles(siso)
                if m is not None:
                    n_str += 1
                    s2d_list.append(s2d)
                    mols_v.append(m)
                    qeds.append(float(QED.qed(m)))
                    sas.append(float(sascorer.calculateScore(m)))
                    mws.append(float(Descriptors.MolWt(m)))
                    logps.append(float(Crippen.MolLogP(m)))
        uniq = set(s2d_list)
        nov = sum(1 for s in uniq if s not in train_s2d) / float(max(1, len(uniq)))
        dn_runs.append({
            "seed": sd,
            "strict_single_component_valid_rate": round(n_str / float(n_denovo), 4),
            "any_component_valid_rate": round(n_any / float(n_denovo), 4),
            "uniqueness_rate": round(len(uniq) / float(max(1, len(s2d_list))), 4),
            "novelty_vs_715k_rate": round(nov, 4),
            "intdiv1": round(compute_intdiv1(mols_v), 4),
            "mean_qed": round(float(np.mean(qeds)) if qeds else 0.0, 4),
            "mean_sa": round(float(np.mean(sas)) if sas else 10.0, 4),
            "w1_qed": round(wasserstein_1d(qeds, ref_props["qed"]), 4),
            "w1_sa": round(wasserstein_1d(sas, ref_props["sa"]), 4),
            "w1_mw": round(wasserstein_1d(mws, ref_props["mw"]), 2),
            "w1_logp": round(wasserstein_1d(logps, ref_props["logp"]), 4),
            "molecules_per_sec": round(n_denovo / dt, 2),
        })
    sc1_dn = {f"{k}_mean": round(float(np.mean([r[k] for r in dn_runs])), 4) for k in dn_runs[0] if k != "seed"}
    sc1_dn.update({f"{k}_std": round(float(np.std([r[k] for r in dn_runs])), 4) for k in ("strict_single_component_valid_rate", "any_component_valid_rate", "mean_sa")})
    sc1_dn["per_seed"] = dn_runs

    # 2. Multi-Motif Inpainting k=1,2,3 + Explicit Order-Swap k=2
    sc1_inp: dict[str, Any] = {}
    for k_keep in (1, 2, 3):
        rng_k = random.Random(4000 + k_keep)
        prefs, qs_list = [], []
        for it in aligned_inpaint_items:
            chosen = rng_k.sample(it["multi_idxs"], k_keep)
            prefs.append(
                build_ordered_safe_prefix(
                    [it["ported_frags"][ii] for ii in chosen],
                    use_bracket=False,
                    ignore_stereo=False,
                    fallback_blocks=[it["std_blocks"][ii] for ii in chosen],
                )
            )
            qs_list.append([it["clean_2d_q"][ii] for ii in chosen])
        dec_k = _generate_from_prefixes(prefs, seed_val=4000 + k_keep, batch_sz=100)
        n_v = n_ret = 0
        for (siso, s2d, is_s), qs in zip(dec_k, qs_list):
            if s2d and is_s:
                m = Chem.MolFromSmiles(siso)
                if m is not None:
                    n_v += 1
                    if all(m.HasSubstructMatch(q) for q in qs):
                        n_ret += 1
        sc1_inp[f"k={k_keep}"] = {
            "strict_single_component_valid_rate": round(n_v / float(max(1, len(aligned_inpaint_items))), 4),
            "co_retention_of_valid_rate": round(n_ret / float(max(1, n_v)), 4),
            "co_retention_overall_rate": round(n_ret / float(max(1, len(aligned_inpaint_items))), 4),
        }

    swp_items = aligned_inpaint_items[:min(n_swp, len(aligned_inpaint_items))]
    n_rep = 3
    p_ab, p_ba, q_pairs = [], [], []
    for it in swp_items:
        ia, ib = it["multi_idxs"][0], it["multi_idxs"][1]
        q_pairs.append((it["clean_2d_q"][ia], it["clean_2d_q"][ib]))
        sab = build_ordered_safe_prefix(
            [it["ported_frags"][ia], it["ported_frags"][ib]],
            use_bracket=False,
            ignore_stereo=False,
            fallback_blocks=[it["std_blocks"][ia], it["std_blocks"][ib]],
        )
        sba = build_ordered_safe_prefix(
            [it["ported_frags"][ib], it["ported_frags"][ia]],
            use_bracket=False,
            ignore_stereo=False,
            fallback_blocks=[it["std_blocks"][ib], it["std_blocks"][ia]],
        )
        for _ in range(n_rep):
            p_ab.append(sab)
            p_ba.append(sba)
    dec_ab = _generate_from_prefixes(p_ab, seed_val=777, batch_sz=100)
    dec_ba = _generate_from_prefixes(p_ba, seed_val=777, batch_sz=100)
    ab_hits, ba_hits, gaps = [], [], []
    for idx_p, (qa, qb) in enumerate(q_pairs):
        ca = cb = 0
        for r_i in range(n_rep):
            s_ab = dec_ab[idx_p * n_rep + r_i]
            s_ba = dec_ba[idx_p * n_rep + r_i]
            if s_ab[1] and s_ab[2]:
                m = Chem.MolFromSmiles(s_ab[0])
                if m is not None and m.HasSubstructMatch(qa) and m.HasSubstructMatch(qb):
                    ca += 1
            if s_ba[1] and s_ba[2]:
                m = Chem.MolFromSmiles(s_ba[0])
                if m is not None and m.HasSubstructMatch(qa) and m.HasSubstructMatch(qb):
                    cb += 1
        ra, rb = ca / float(n_rep), cb / float(n_rep)
        ab_hits.append(ra)
        ba_hits.append(rb)
        gaps.append(abs(ra - rb))
    sc1_inp["order_swap_k2"] = {
        "order_ab_retention": round(float(np.mean(ab_hits)), 4),
        "order_ba_retention": round(float(np.mean(ba_hits)), 4),
        "mean_abs_pair_retention_gap": round(float(np.mean(gaps)), 4),
    }

    del gpt
    torch.cuda.empty_cache()
    print(
        f"[Scenario 1 SAFE-GPT 87M] DeNovo StrictSingle={sc1_dn['strict_single_component_valid_rate_mean']*100:.2f}% "
        f"(AnyValid={sc1_dn['any_component_valid_rate_mean']*100:.2f}%) SA={sc1_dn['mean_sa_mean']:.2f} | "
        f"Inpaint k=1/2/3={sc1_inp['k=1']['co_retention_overall_rate']*100:.1f}%/"
        f"{sc1_inp['k=2']['co_retention_overall_rate']*100:.1f}%/{sc1_inp['k=3']['co_retention_overall_rate']*100:.1f}% | "
        f"SwapGap={sc1_inp['order_swap_k2']['mean_abs_pair_retention_gap']*100:.2f}%",
        flush=True,
    )
    return {"parameters": n_params, "denovo": sc1_dn, "inpainting": sc1_inp}


# ==============================================================================
# OFFICIAL `NV-GenMol-89M-v2` (ICML 2025) — SCENARIOS 1, 2, AND 3
# ==============================================================================

def run_genmol_scenarios_1_2_3(
    ext_dir: Path,
    aligned_inpaint_items: list[dict[str, Any]],
    aligned_chiral_2a_items: list[dict[str, Any]],
    pools: dict[str, dict[str, list[dict[str, Any]]]],
    dual_eval: DualKinaseEvaluator,
    ref_props: dict[str, list[float]],
    train_s2d: set[str],
    device: torch.device,
    seeds: list[int],
    n_denovo: int = 1000,
    n_swp: int = 300,
    b_chiral: int = 1280,
    c_os: int = 1000,
) -> dict[str, Any]:
    import safe as sf
    from genmol.sampler import Sampler
    from genmol.utils.bracket_safe_converter import BracketSAFEConverter
    from genmol.utils.utils_chem import cut as genmol_cut

    gm = Sampler(str(ext_dir / "genmol_ckpt" / "model_v2.ckpt"))
    gm.model = gm.model.to(device)
    gm.model.backbone.eval()
    gm.mdlm.to_device(device)
    use_brk = bool(gm.model.config.training.get("use_bracket_safe"))
    n_params = int(sum(p.numel() for p in gm.model.parameters()))
    len_pk_path = ext_dir / "GenMol" / "data" / "len.pk"
    with open(len_pk_path, "rb") as f:
        seq_len_list = pickle.load(f)

    @torch.no_grad()
    def _gm_generate_prefixes(
        prefixes: list[str],
        seed_val: int,
        softmax_temp: float = 1.0,
        randomness: float = 0.3,
        min_add_len: int = 60,
        batch_sz: int = 125,
    ) -> list[tuple[str | None, str | None, bool]]:
        rng_l = random.Random(seed_val)
        torch.manual_seed(seed_val)
        out_dec: list[tuple[str | None, str | None, bool]] = []
        bos_id = gm.model.bos_index
        eos_id = gm.model.eos_index
        mask_id = gm.model.mask_index
        pad_id = gm.pad_index
        max_pos = int(gm.model.config.model.max_position_embeddings)

        for st in range(0, len(prefixes), batch_sz):
            sub = prefixes[st:st + batch_sz]
            rows = []
            for p in sub:
                if not p:
                    base = [bos_id, eos_id]
                else:
                    t_ids = gm.model.tokenizer([p], return_tensors="pt", truncation=True, max_length=max_pos - min_add_len - 2)["input_ids"][0].tolist()
                    base = t_ids
                add_l = min(max_pos - len(base), max(rng_l.choice(seq_len_list) - len(base), min_add_len))
                add_l = max(8, add_l)
                row = base[:-1] + [mask_id] * add_l + [base[-1]]
                rows.append(row[:max_pos])
            max_l = max(len(r) for r in rows)
            x = torch.full((len(rows), max_l), pad_id, dtype=torch.long, device=device)
            for b, r in enumerate(rows):
                x[b, :len(r)] = torch.tensor(r, dtype=torch.long, device=device)

            num_steps = max(gm.mdlm.get_num_steps_confidence(x), 2)
            attn_mask = x != pad_id
            for step_i in range(num_steps):
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    logits = gm.model(x, attn_mask)
                x = gm.mdlm.step_confidence(logits.float(), x, step_i, num_steps, softmax_temp, randomness)
            raw_strs = gm.model.tokenizer.batch_decode(x, skip_special_tokens=True)
            for rs in raw_strs:
                out_dec.append(decode_safe_strict_and_fixed(rs, is_bracket_safe=use_brk))
        return out_dec

    # --- Scenario 1: De Novo (`hparams_v2.yaml`: temp=1.0, rand=0.3, min_add_len=60) ---
    dn_runs = []
    for sd in seeds:
        t0 = time.time()
        dec = _gm_generate_prefixes([""] * n_denovo, seed_val=sd, softmax_temp=1.0, randomness=0.3, min_add_len=60, batch_sz=125)
        dt = max(1e-6, time.time() - t0)
        n_any = n_str = 0
        s2d_list, mols_v, qeds, sas, mws, logps = [], [], [], [], [], []
        for siso, s2d, is_s in dec:
            if s2d is not None:
                n_any += 1
            if s2d is not None and is_s:
                m = Chem.MolFromSmiles(siso)
                if m is not None:
                    n_str += 1
                    s2d_list.append(s2d)
                    mols_v.append(m)
                    qeds.append(float(QED.qed(m)))
                    sas.append(float(sascorer.calculateScore(m)))
                    mws.append(float(Descriptors.MolWt(m)))
                    logps.append(float(Crippen.MolLogP(m)))
        uniq = set(s2d_list)
        nov = sum(1 for s in uniq if s not in train_s2d) / float(max(1, len(uniq)))
        dn_runs.append({
            "seed": sd,
            "strict_single_component_valid_rate": round(n_str / float(n_denovo), 4),
            "any_component_valid_rate": round(n_any / float(n_denovo), 4),
            "uniqueness_rate": round(len(uniq) / float(max(1, len(s2d_list))), 4),
            "novelty_vs_715k_rate": round(nov, 4),
            "intdiv1": round(compute_intdiv1(mols_v), 4),
            "mean_qed": round(float(np.mean(qeds)) if qeds else 0.0, 4),
            "mean_sa": round(float(np.mean(sas)) if sas else 10.0, 4),
            "w1_qed": round(wasserstein_1d(qeds, ref_props["qed"]), 4),
            "w1_sa": round(wasserstein_1d(sas, ref_props["sa"]), 4),
            "w1_mw": round(wasserstein_1d(mws, ref_props["mw"]), 2),
            "w1_logp": round(wasserstein_1d(logps, ref_props["logp"]), 4),
            "molecules_per_sec": round(n_denovo / dt, 2),
        })
    sc1_dn = {f"{k}_mean": round(float(np.mean([r[k] for r in dn_runs])), 4) for k in dn_runs[0] if k != "seed"}
    sc1_dn.update({f"{k}_std": round(float(np.std([r[k] for r in dn_runs])), 4) for k in ("strict_single_component_valid_rate", "any_component_valid_rate", "mean_sa")})
    sc1_dn["per_seed"] = dn_runs

    # --- Scenario 1: Multi-Motif Inpainting k=1,2,3 + Explicit Order-Swap k=2 ---
    blk_key = "bracket_blocks" if use_brk else "std_blocks"
    sc1_inp: dict[str, Any] = {}
    for k_keep in (1, 2, 3):
        rng_k = random.Random(4000 + k_keep)
        prefs, qs_list = [], []
        for it in aligned_inpaint_items:
            chosen = rng_k.sample(it["multi_idxs"], k_keep)
            prefs.append(
                build_ordered_safe_prefix(
                    [it["ported_frags"][ii] for ii in chosen],
                    use_bracket=use_brk,
                    ignore_stereo=True,
                    fallback_blocks=[it[blk_key][ii] for ii in chosen],
                )
            )
            qs_list.append([it["clean_2d_q"][ii] for ii in chosen])
        dec_k = _gm_generate_prefixes(prefs, seed_val=4000 + k_keep, softmax_temp=1.2, randomness=1.5, min_add_len=28, batch_sz=100)
        n_v = n_ret = 0
        for (siso, s2d, is_s), qs in zip(dec_k, qs_list):
            if s2d and is_s:
                m = Chem.MolFromSmiles(siso)
                if m is not None:
                    n_v += 1
                    if all(m.HasSubstructMatch(q) for q in qs):
                        n_ret += 1
        sc1_inp[f"k={k_keep}"] = {
            "strict_single_component_valid_rate": round(n_v / float(max(1, len(aligned_inpaint_items))), 4),
            "co_retention_of_valid_rate": round(n_ret / float(max(1, n_v)), 4),
            "co_retention_overall_rate": round(n_ret / float(max(1, len(aligned_inpaint_items))), 4),
        }

    swp_items = aligned_inpaint_items[:min(n_swp, len(aligned_inpaint_items))]
    n_rep = 3
    p_ab, p_ba, q_pairs = [], [], []
    for it in swp_items:
        ia, ib = it["multi_idxs"][0], it["multi_idxs"][1]
        q_pairs.append((it["clean_2d_q"][ia], it["clean_2d_q"][ib]))
        sab = build_ordered_safe_prefix(
            [it["ported_frags"][ia], it["ported_frags"][ib]],
            use_bracket=use_brk,
            ignore_stereo=True,
            fallback_blocks=[it[blk_key][ia], it[blk_key][ib]],
        )
        sba = build_ordered_safe_prefix(
            [it["ported_frags"][ib], it["ported_frags"][ia]],
            use_bracket=use_brk,
            ignore_stereo=True,
            fallback_blocks=[it[blk_key][ib], it[blk_key][ia]],
        )
        for _ in range(n_rep):
            p_ab.append(sab)
            p_ba.append(sba)
    dec_ab = _gm_generate_prefixes(p_ab, seed_val=777, softmax_temp=1.2, randomness=1.5, min_add_len=28, batch_sz=100)
    dec_ba = _gm_generate_prefixes(p_ba, seed_val=777, softmax_temp=1.2, randomness=1.5, min_add_len=28, batch_sz=100)
    ab_hits, ba_hits, gaps = [], [], []
    for idx_p, (qa, qb) in enumerate(q_pairs):
        ca = cb = 0
        for r_i in range(n_rep):
            s_ab = dec_ab[idx_p * n_rep + r_i]
            s_ba = dec_ba[idx_p * n_rep + r_i]
            if s_ab[1] and s_ab[2]:
                m = Chem.MolFromSmiles(s_ab[0])
                if m is not None and m.HasSubstructMatch(qa) and m.HasSubstructMatch(qb):
                    ca += 1
            if s_ba[1] and s_ba[2]:
                m = Chem.MolFromSmiles(s_ba[0])
                if m is not None and m.HasSubstructMatch(qa) and m.HasSubstructMatch(qb):
                    cb += 1
        ra, rb = ca / float(n_rep), cb / float(n_rep)
        ab_hits.append(ra)
        ba_hits.append(rb)
        gaps.append(abs(ra - rb))
    sc1_inp["order_swap_k2"] = {
        "order_ab_retention": round(float(np.mean(ab_hits)), 4),
        "order_ba_retention": round(float(np.mean(ba_hits)), 4),
        "mean_abs_pair_retention_gap": round(float(np.mean(gaps)), 4),
    }
    print(
        f"[Scenario 1 NV-GenMol-v2 89M] DeNovo StrictSingle={sc1_dn['strict_single_component_valid_rate_mean']*100:.2f}% "
        f"(AnyValid={sc1_dn['any_component_valid_rate_mean']*100:.2f}%) SA={sc1_dn['mean_sa_mean']:.2f} | "
        f"Inpaint k=1/2/3={sc1_inp['k=1']['co_retention_overall_rate']*100:.1f}%/"
        f"{sc1_inp['k=2']['co_retention_overall_rate']*100:.1f}%/{sc1_inp['k=3']['co_retention_overall_rate']*100:.1f}% | "
        f"SwapGap={sc1_inp['order_swap_k2']['mean_abs_pair_retention_gap']*100:.2f}%",
        flush=True,
    )

    # --- Scenario 2: Stereochemistry (2A Official `ignore_stereo=True` + Stereo-Preserving Input Probe + 2B + 2C) ---
    # Official GenMol `Sampler.fragment_completion` uses `SAFEConverter(ignore_stereo=True)` (line 90 of sampler.py);
    # we ALSO test passing chiral `@` directly (`ignore_stereo=False`) so both official & best-effort numbers are recorded!
    prefs_2a_official = []
    prefs_2a_with_at = []
    for it in aligned_chiral_2a_items:
        ci = it["chiral_idx"]
        b_no_at = build_ordered_safe_prefix(
            [it["ported_frags"][ci]],
            use_bracket=use_brk,
            ignore_stereo=True,
            fallback_blocks=[it[blk_key][ci]],
        )
        b_with_at = build_ordered_safe_prefix(
            [it["ported_frags"][ci]],
            use_bracket=use_brk,
            ignore_stereo=False,
            fallback_blocks=[it[blk_key][ci]],
        )
        prefs_2a_official.append(b_no_at)
        prefs_2a_with_at.append(b_with_at)

    def _eval_2a_prefs(p_list: list[str]) -> dict[str, Any]:
        dec_2a = _gm_generate_prefixes(p_list, seed_val=5150, softmax_temp=1.2, randomness=1.2, min_add_len=24, batch_sz=100)
        v_cnt = c2d_cnt = ciso_cnt = 0
        for (siso, s2d, is_s), it in zip(dec_2a, aligned_chiral_2a_items):
            qm = it["chiral_q"]
            if s2d and is_s:
                m = Chem.MolFromSmiles(siso)
                if m is not None:
                    v_cnt += 1
                    if m.HasSubstructMatch(qm, useChirality=False):
                        c2d_cnt += 1
                        if m.HasSubstructMatch(qm, useChirality=True):
                            ciso_cnt += 1
        dn = float(max(1, len(aligned_chiral_2a_items)))
        return {
            "n_evaluated": len(aligned_chiral_2a_items),
            "strict_single_component_valid_rate": round(v_cnt / dn, 4),
            "constitutional_2d_retention_rate": round(c2d_cnt / dn, 4),
            "chiral_config_exact_retention_rate": round(ciso_cnt / dn, 4),
            "stereocenter_fidelity_given_2d_match": round(ciso_cnt / float(max(1, c2d_cnt)), 4),
        }

    sc2_gm: dict[str, Any] = {
        "task_2a_chiral_motif_completion": _eval_2a_prefs(prefs_2a_official),
        "task_2a_chiral_motif_completion_preserve_input_at": _eval_2a_prefs(prefs_2a_with_at),
    }

    conv_frag = BracketSAFEConverter(slicer=None, ignore_stereo=True) if use_brk else sf.SAFEConverter(slicer=None, ignore_stereo=True)

    def _extract_450_genmol_prefixes(pool_d: dict[str, list[dict[str, Any]]]) -> list[str]:
        f_cnt: Counter[str] = Counter()
        for r in pool_d["pos"][:100]:
            try:
                for fg in genmol_cut(r["smiles_iso"]):
                    if "*" in fg and Chem.MolFromSmiles(fg) is not None and Chem.MolFromSmiles(fg).GetNumHeavyAtoms() >= 4:
                        enc = conv_frag.encoder(fg, allow_empty=True)
                        if enc:
                            f_cnt[enc + "."] += 1
            except Exception:
                pass
        top_p = [k for k, _ in f_cnt.most_common(20)]
        return top_p if top_p else [""]

    for tk in ("r_albuterol_chiral_mpo", "s_escitalopram_chiral_mpo"):
        pd = pools[tk]
        ref_act_iso = Chem.MolToSmiles(Chem.MolFromSmiles(CHIRAL_DRUG_TASKS[tk]["active_smiles"]), canonical=True, isomericSmiles=True)
        demo_iso = {r["smiles_iso"] for sk in ("pos", "med", "neg") for r in pd[sk]} | {ref_act_iso}
        seed_prefs = _extract_450_genmol_prefixes(pd)
        ch_runs = []
        r_sz = 160
        n_r = max(1, b_chiral // r_sz)
        for sd in seeds:
            rng_s = random.Random(sd)
            seen_iso: dict[str, tuple[float, float]] = {}
            elites_smi = [r["smiles_iso"] for r in pd["pos"][:20]]
            n_att = n_str = 0
            for r_idx in range(n_r):
                cur_n = min(r_sz, b_chiral - n_att)
                p_batch = []
                for _ in range(cur_n):
                    if r_idx > 0 and elites_smi and rng_s.random() < 0.70:
                        par = rng_s.choice(elites_smi[:16])
                        cuts = [fg for fg in genmol_cut(par) if "*" in fg]
                        enc = None
                        if cuts:
                            try:
                                enc = conv_frag.encoder(rng_s.choice(cuts), allow_empty=True) + "."
                            except Exception:
                                enc = None
                        p_batch.append(enc or rng_s.choice(seed_prefs))
                    else:
                        p_batch.append(rng_s.choice(seed_prefs))
                dec_c = _gm_generate_prefixes(p_batch, seed_val=sd * 31 + r_idx, softmax_temp=1.1, randomness=1.0, min_add_len=24, batch_sz=160)
                for siso, _s2d, is_s in dec_c:
                    n_att += 1
                    if siso and is_s:
                        m = Chem.MolFromSmiles(siso)
                        if m is not None:
                            n_str += 1
                            if siso not in demo_iso and siso not in seen_iso:
                                sc, pref_v, _, _ = score_chiral_enantiomer_mpo(m, tk)
                                seen_iso[siso] = (sc, pref_v)
                elites_smi = [k for k, _ in sorted(seen_iso.items(), key=lambda kv: kv[1][0], reverse=True)[:20]] or elites_smi
            ranked = sorted(seen_iso.values(), key=lambda x: x[0], reverse=True)
            top10 = ranked[:10]
            ch_runs.append({
                "seed": sd,
                "top1": round(float(ranked[0][0]) if ranked else 0.0, 4),
                "top10_mean": round(float(np.mean([x[0] for x in top10])) if top10 else 0.0, 4),
                "active_enantiomer_preference_top10": round(float(np.mean([x[1] for x in top10])) if top10 else 0.5, 4),
                "strict_single_component_rate": round(n_str / float(max(1, n_att)), 4),
            })
        sc2_gm[tk] = {
            "top1_mean": round(float(np.mean([r["top1"] for r in ch_runs])), 4),
            "top10_mean": round(float(np.mean([r["top10_mean"] for r in ch_runs])), 4),
            "top10_std": round(float(np.std([r["top10_mean"] for r in ch_runs])), 4),
            "active_enantiomer_preference_mean": round(float(np.mean([r["active_enantiomer_preference_top10"] for r in ch_runs])), 4),
            "strict_single_component_rate_mean": round(float(np.mean([r["strict_single_component_rate"] for r in ch_runs])), 4),
            "per_seed": ch_runs,
        }
        print(
            f"[Scenario 2 NV-GenMol-v2 89M | {tk}] Top10={sc2_gm[tk]['top10_mean']:.4f}+/-{sc2_gm[tk]['top10_std']:.4f} "
            f"| ActiveEnantiomerPref={sc2_gm[tk]['active_enantiomer_preference_mean']*100:.1f}%",
            flush=True,
        )

    # --- Scenario 3: Few-Shot One-Shot 100-Call (`1,000 -> RF-450 Top-100`, 0 weight updates) ---
    sc3_gm: dict[str, Any] = {}
    for task in ("osimertinib_mpo", "perindopril_mpo", "gsk3b_jnk3_mpo"):
        is_dual = (task == "gsk3b_jnk3_mpo")
        pd = pools[task]
        demo_s2d = {r["smiles_2d"] for sk in ("pos", "med", "neg") for r in pd[sk]}
        seed_prefs = _extract_450_genmol_prefixes(pd)
        X_rf, y_rf = [], []
        for sk in ("pos", "med", "neg"):
            for r in pd[sk]:
                m = Chem.MolFromSmiles(r["smiles_iso"])
                if m is not None:
                    bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
                    arr = np.zeros((2048,), dtype=np.uint8)
                    DataStructs.ConvertToNumpyArray(bv, arr)
                    X_rf.append(arr)
                    y_rf.append(float(r["score"]))
        X_rf_np = np.stack(X_rf, axis=0)
        y_rf_np = np.asarray(y_rf, dtype=np.float32)

        os_runs = []
        for sd in seeds:
            rf = RandomForestRegressor(n_estimators=200, random_state=sd, n_jobs=8)
            rf.fit(X_rf_np, y_rf_np)
            rf.n_jobs = 1
            rng_s = random.Random(sd)
            p_os = [rng_s.choice(seed_prefs) for _ in range(c_os)]
            dec_os = _gm_generate_prefixes(p_os, seed_val=sd, softmax_temp=1.1, randomness=0.8, min_add_len=28, batch_sz=125)
            uniq_c = {}
            n_str = 0
            for siso, s2d, is_s in dec_os:
                if s2d and is_s:
                    n_str += 1
                    if s2d not in demo_s2d and s2d not in uniq_c:
                        m = Chem.MolFromSmiles(siso)
                        if m is not None:
                            bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
                            arr = np.zeros((2048,), dtype=np.uint8)
                            DataStructs.ConvertToNumpyArray(bv, arr)
                            uniq_c[s2d] = (m, siso, arr)
            cvals = list(uniq_c.values())
            if cvals:
                preds = rf.predict(np.stack([x[2] for x in cvals], axis=0))
                sel = [cvals[i] for i in np.argsort(-preds)[:100]]
                sc_d = _score_task_mols(task, [x[0] for x in sel], dual_eval)
                scs = sorted([float(d[task]) for d in sc_d], reverse=True)
                qh = sum(1 for d in sc_d if is_dual and d.get("is_quad_hit", 0.0) > 0.5)
            else:
                scs, qh = [0.0], 0
            os_runs.append({
                "seed": sd,
                "top1": round(float(scs[0]), 4),
                "top10_mean": round(float(np.mean(scs[:10])), 4),
                "strict_single_component_rate": round(n_str / float(c_os), 4),
                "quad_hits_in_top100": qh,
            })
        sc3_gm[task] = {
            "top1_mean": round(float(np.mean([r["top1"] for r in os_runs])), 4),
            "top10_mean": round(float(np.mean([r["top10_mean"] for r in os_runs])), 4),
            "top10_std": round(float(np.std([r["top10_mean"] for r in os_runs])), 4),
            "strict_single_component_rate_mean": round(float(np.mean([r["strict_single_component_rate"] for r in os_runs])), 4),
            "quad_hits_in_top100_mean": round(float(np.mean([r["quad_hits_in_top100"] for r in os_runs])), 2),
            "per_seed": os_runs,
        }
        print(
            f"[Scenario 3 NV-GenMol-v2 89M OneShot | {task}] Top10={sc3_gm[task]['top10_mean']:.4f}+/-{sc3_gm[task]['top10_std']:.4f} "
            f"| Single={sc3_gm[task]['strict_single_component_rate_mean']*100:.1f}%",
            flush=True,
        )

    del gm
    torch.cuda.empty_cache()
    return {
        "parameters": n_params,
        "use_bracket_safe": use_brk,
        "scenario1": {"denovo": sc1_dn, "inpainting": sc1_inp},
        "scenario2": sc2_gm,
        "scenario3": sc3_gm,
    }


# ==============================================================================
# OFFICIAL `DemoDiff-0.7B` (739.6M) — SCENARIOS 2 AND 3
# ==============================================================================

def run_demodiff_scenarios_2_3(
    ext_dir: Path,
    test_splits: list[dict[str, Any]],
    pools: dict[str, dict[str, list[dict[str, Any]]]],
    dual_eval: DualKinaseEvaluator,
    device: torch.device,
    seeds: list[int],
    n_inp_2a: int = 400,
    b_chiral: int = 1280,
    c_os: int = 1000,
    sample_steps: int = 80,
) -> dict[str, Any]:
    dd_root = (ext_dir / "DemoDiff").resolve()
    dd_down = (dd_root / "downstream").resolve()

    from run_demodiff_genmol_benchmark import (
        ConstraintSpec,
        FastDemoDiffEngine,
        build_demodiff_node_metadata,
    )
    from run_fair_warmstart_benchmark import (
        attach_lowrank_fast_sampler,
        generate_demodiff_batch_with_ctx_indices,
        pool_to_pyg_with_fps,
    )

    prev_cwd = Path.cwd()
    # Stash safe_exp `models`/`utils`/`graphbpe` modules so DemoDiff `models.*`/`utils.*`/`graphbpe` load cleanly
    for _k in list(sys.modules.keys()):
        if _k in ("models", "utils", "graphbpe") or _k.startswith("models.") or _k.startswith("utils."):
            sys.modules[f"_safe_stash_{_k}"] = sys.modules.pop(_k)
    for _p in [p for p in list(sys.path) if str(HERE) == str(Path(p).resolve() if p else "")]:
        sys.path.remove(_p)
    if str(dd_down) in sys.path:
        sys.path.remove(str(dd_down))
    sys.path.insert(0, str(dd_down))
    sys.path.append(str(HERE))
    os.chdir(dd_down)

    engine = None
    try:
        engine = FastDemoDiffEngine(
            model_path="pretrained/model.pt",
            data_dir="../data",
            device=device,
            guide_scale=2.0,
            sample_steps=sample_steps,
            max_ctx_nodes=96,
            use_bf16=True,
        )
        attach_lowrank_fast_sampler(engine, dd_down=dd_down, dec_workers=0)
        node_meta, _ = build_demodiff_node_metadata(engine.tokenizer)
        n_params = int(sum(p.numel() for p in engine.gdt.model.parameters()))

        # --- Scenario 2A: Chiral Anchor Motif Completion (`400` unseen chiral test mols) ---
        u_chiral_q = [
            _build_chiral_template_submol(m["node_smiles"], is_ported=False)
            if ("@" in m["node_smiles"] and m["n_heavy"] >= 4) else None
            for m in node_meta
        ]
        cands_2a = []
        rng_2a = random.Random(5150)
        shuf_test = [r for r in test_splits if "@" in r["smiles_iso"]]
        rng_2a.shuffle(shuf_test)
        for r in shuf_test:
            if len(cands_2a) >= n_inp_2a:
                break
            try:
                ntypes, _ = engine.tokenizer.encode(r["smiles_iso"], update_vocab_edge=False)
            except Exception:
                continue
            if not (3 <= len(ntypes) <= 18):
                continue
            m_gt = Chem.MolFromSmiles(r["smiles_iso"])
            if m_gt is None:
                continue
            hit_nid = None
            for nid in set(int(x) for x in ntypes if 0 <= int(x) < 3000):
                cq = u_chiral_q[nid]
                if cq is not None and m_gt.HasSubstructMatch(cq, useChirality=True):
                    flipped = r["smiles_iso"].replace("@@", "__TMP__").replace("@", "@@").replace("__TMP__", "@")
                    mf = Chem.MolFromSmiles(flipped)
                    if mf is None or not mf.HasSubstructMatch(cq, useChirality=True):
                        hit_nid = nid
                        break
            if hit_nid is not None:
                cands_2a.append((len(ntypes), hit_nid, u_chiral_q[hit_nid]))

        specs_2a = [ConstraintSpec(target_n=max(4, min(14, Ln)), fixed_nodes=[nid], anchors_to_verify=[nid]) for Ln, nid, _ in cands_2a]
        v_2a = c2d_2a = ciso_2a = 0
        bs_dd = 100
        for st in range(0, len(specs_2a), bs_dd):
            torch.manual_seed(5150 + st)
            np.random.seed(5150 + st)
            sub_sp = specs_2a[st:st + bs_dd]
            sub_it = cands_2a[st:st + bs_dd]
            gen_batch = engine.generate_batch(sub_sp, pos_pyg=[], med_pyg=[], neg_pyg=[])
            for (smi, is_s), (_Ln, _nid, qm) in zip(gen_batch, sub_it):
                if smi and is_s:
                    m = Chem.MolFromSmiles(smi)
                    if m is not None:
                        v_2a += 1
                        if m.HasSubstructMatch(qm, useChirality=False):
                            c2d_2a += 1
                            if m.HasSubstructMatch(qm, useChirality=True):
                                ciso_2a += 1
        dn_2a = float(max(1, len(cands_2a)))
        sc2_dd: dict[str, Any] = {
            "task_2a_chiral_motif_completion": {
                "n_evaluated": len(cands_2a),
                "strict_single_component_valid_rate": round(v_2a / dn_2a, 4),
                "constitutional_2d_retention_rate": round(c2d_2a / dn_2a, 4),
                "chiral_config_exact_retention_rate": round(ciso_2a / dn_2a, 4),
                "stereocenter_fidelity_given_2d_match": round(ciso_2a / float(max(1, c2d_2a)), 4),
            }
        }
        print(
            f"[Scenario 2A DemoDiff-0.7B] n={len(cands_2a)} StrictValid={sc2_dd['task_2a_chiral_motif_completion']['strict_single_component_valid_rate']*100:.1f}% "
            f"ChiralRetain={sc2_dd['task_2a_chiral_motif_completion']['chiral_config_exact_retention_rate']*100:.1f}%",
            flush=True,
        )

        # --- Scenario 2B & 2C: Chiral Drug Enantiomer-Selective ICL Design (`(R)-Albuterol` & `(S)-Escitalopram`) ---
        for tk in ("r_albuterol_chiral_mpo", "s_escitalopram_chiral_mpo"):
            pd = pools[tk]
            ref_act_iso = Chem.MolToSmiles(Chem.MolFromSmiles(CHIRAL_DRUG_TASKS[tk]["active_smiles"]), canonical=True, isomericSmiles=True)
            demo_iso = {r["smiles_iso"] for sk in ("pos", "med", "neg") for r in pd[sk]} | {ref_act_iso}
            pos_pyg, _ = pool_to_pyg_with_fps(engine, pd["pos"])
            med_pyg, _ = pool_to_pyg_with_fps(engine, pd["med"])
            neg_pyg, _ = pool_to_pyg_with_fps(engine, pd["neg"])
            emp_n = [max(4, min(13, int(d.x.size(0)))) for d in pos_pyg] or [7, 8, 9, 10]

            ch_runs = []
            for sd in seeds:
                rng_s = random.Random(sd)
                seen_iso: dict[str, tuple[float, float]] = {}
                n_att = n_str = 0
                while n_att < b_chiral:
                    cur_b = min(128, b_chiral - n_att)
                    torch.manual_seed(sd * 101 + n_att)
                    np.random.seed(sd * 101 + n_att)
                    specs_b = [ConstraintSpec(target_n=rng_s.choice(emp_n)) for _ in range(cur_b)]
                    gen_b = generate_demodiff_batch_with_ctx_indices(engine, specs_b, pos_pyg=pos_pyg, med_pyg=med_pyg, neg_pyg=neg_pyg)
                    for smi, is_s, _cp, _cm, _cn in gen_b:
                        n_att += 1
                        if smi and is_s:
                            m = Chem.MolFromSmiles(smi)
                            if m is not None:
                                siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                                n_str += 1
                                if siso not in demo_iso and siso not in seen_iso:
                                    sc, pref_v, _, _ = score_chiral_enantiomer_mpo(m, tk)
                                    seen_iso[siso] = (sc, pref_v)
                ranked = sorted(seen_iso.values(), key=lambda x: x[0], reverse=True)
                top10 = ranked[:10]
                ch_runs.append({
                    "seed": sd,
                    "top1": round(float(ranked[0][0]) if ranked else 0.0, 4),
                    "top10_mean": round(float(np.mean([x[0] for x in top10])) if top10 else 0.0, 4),
                    "active_enantiomer_preference_top10": round(float(np.mean([x[1] for x in top10])) if top10 else 0.5, 4),
                    "strict_single_component_rate": round(n_str / float(max(1, n_att)), 4),
                })
            sc2_dd[tk] = {
                "top1_mean": round(float(np.mean([r["top1"] for r in ch_runs])), 4),
                "top10_mean": round(float(np.mean([r["top10_mean"] for r in ch_runs])), 4),
                "top10_std": round(float(np.std([r["top10_mean"] for r in ch_runs])), 4),
                "active_enantiomer_preference_mean": round(float(np.mean([r["active_enantiomer_preference_top10"] for r in ch_runs])), 4),
                "strict_single_component_rate_mean": round(float(np.mean([r["strict_single_component_rate"] for r in ch_runs])), 4),
                "per_seed": ch_runs,
            }
            print(
                f"[Scenario 2 DemoDiff-0.7B | {tk}] Top10={sc2_dd[tk]['top10_mean']:.4f}+/-{sc2_dd[tk]['top10_std']:.4f} "
                f"| ActiveEnantiomerPref={sc2_dd[tk]['active_enantiomer_preference_mean']*100:.1f}%",
                flush=True,
            )

        # --- Scenario 3: Native In-Context Learning One-Shot 100-Call (`c_os` raw attempts -> RF-450 Top-100) ---
        sc3_dd: dict[str, Any] = {}
        for task in ("osimertinib_mpo", "perindopril_mpo", "gsk3b_jnk3_mpo"):
            is_dual = (task == "gsk3b_jnk3_mpo")
            pd = pools[task]
            demo_s2d = {r["smiles_2d"] for sk in ("pos", "med", "neg") for r in pd[sk]}
            pos_pyg, _ = pool_to_pyg_with_fps(engine, pd["pos"])
            med_pyg, _ = pool_to_pyg_with_fps(engine, pd["med"])
            neg_pyg, _ = pool_to_pyg_with_fps(engine, pd["neg"])
            emp_n = [max(4, min(14, int(d.x.size(0)))) for d in pos_pyg] or [8, 9, 10, 11]

            X_rf, y_rf = [], []
            for sk in ("pos", "med", "neg"):
                for r in pd[sk]:
                    m = Chem.MolFromSmiles(r["smiles_iso"])
                    if m is not None:
                        bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
                        arr = np.zeros((2048,), dtype=np.uint8)
                        DataStructs.ConvertToNumpyArray(bv, arr)
                        X_rf.append(arr)
                        y_rf.append(float(r["score"]))
            X_rf_np = np.stack(X_rf, axis=0)
            y_rf_np = np.asarray(y_rf, dtype=np.float32)

            os_runs = []
            for sd in seeds:
                rf = RandomForestRegressor(n_estimators=200, random_state=sd, n_jobs=8)
                rf.fit(X_rf_np, y_rf_np)
                rf.n_jobs = 1
                rng_s = random.Random(sd)
                uniq_strict = {}
                uniq_any = {}
                n_str = n_any = 0
                n_gen = 0
                while n_gen < c_os:
                    cur_b = min(125, c_os - n_gen)
                    torch.manual_seed(sd * 199 + n_gen)
                    np.random.seed(sd * 199 + n_gen)
                    specs_b = [ConstraintSpec(target_n=rng_s.choice(emp_n)) for _ in range(cur_b)]
                    gen_b = generate_demodiff_batch_with_ctx_indices(engine, specs_b, pos_pyg=pos_pyg, med_pyg=med_pyg, neg_pyg=neg_pyg)
                    for smi, is_s, _cp, _cm, _cn in gen_b:
                        n_gen += 1
                        if smi:
                            m = Chem.MolFromSmiles(smi)
                            if m is not None:
                                n_any += 1
                                s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                                siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                                bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
                                arr = np.zeros((2048,), dtype=np.uint8)
                                DataStructs.ConvertToNumpyArray(bv, arr)
                                if s2d not in demo_s2d and s2d not in uniq_any:
                                    uniq_any[s2d] = (m, siso, arr)
                                if is_s:
                                    n_str += 1
                                    if s2d not in demo_s2d and s2d not in uniq_strict:
                                        uniq_strict[s2d] = (m, siso, arr)

                # Evaluate BOTH strict single-component candidates AND official largest-component (`AnyValid`) candidates!
                def _eval_top100(cdict):
                    cvals = list(cdict.values())
                    if not cvals:
                        return 0.0, 0.0, 0
                    preds = rf.predict(np.stack([x[2] for x in cvals], axis=0))
                    sel = [cvals[i] for i in np.argsort(-preds)[:100]]
                    sc_d = _score_task_mols(task, [x[0] for x in sel], dual_eval)
                    scs = sorted([float(d[task]) for d in sc_d], reverse=True)
                    qh = sum(1 for d in sc_d if is_dual and d.get("is_quad_hit", 0.0) > 0.5)
                    return round(float(scs[0]), 4), round(float(np.mean(scs[:10])), 4), qh

                t1_s, t10_s, qh_s = _eval_top100(uniq_strict)
                t1_a, t10_a, qh_a = _eval_top100(uniq_any)
                os_runs.append({
                    "seed": sd,
                    "top1": t1_a,
                    "top10_mean": t10_a,
                    "top1_strict_single": t1_s,
                    "top10_mean_strict_single": t10_s,
                    "any_component_valid_rate": round(n_any / float(c_os), 4),
                    "strict_single_component_rate": round(n_str / float(c_os), 4),
                    "quad_hits_in_top100": qh_a,
                    "quad_hits_in_top100_strict": qh_s,
                })
            sc3_dd[task] = {
                "top1_mean": round(float(np.mean([r["top1"] for r in os_runs])), 4),
                "top10_mean": round(float(np.mean([r["top10_mean"] for r in os_runs])), 4),
                "top10_std": round(float(np.std([r["top10_mean"] for r in os_runs])), 4),
                "top10_strict_single_mean": round(float(np.mean([r["top10_mean_strict_single"] for r in os_runs])), 4),
                "any_component_valid_rate_mean": round(float(np.mean([r["any_component_valid_rate"] for r in os_runs])), 4),
                "strict_single_component_rate_mean": round(float(np.mean([r["strict_single_component_rate"] for r in os_runs])), 4),
                "quad_hits_in_top100_mean": round(float(np.mean([r["quad_hits_in_top100"] for r in os_runs])), 2),
                "per_seed": os_runs,
            }
            print(
                f"[Scenario 3 DemoDiff-0.7B OneShot | {task}] Top10(OfficialLargest)={sc3_dd[task]['top10_mean']:.4f}+/-{sc3_dd[task]['top10_std']:.4f} "
                f"| Top10(StrictSingle)={sc3_dd[task]['top10_strict_single_mean']:.4f} | Single={sc3_dd[task]['strict_single_component_rate_mean']*100:.1f}%",
                flush=True,
            )
    finally:
        os.chdir(prev_cwd)
        if engine is not None and getattr(engine, "_dec_pool", None) is not None:
            engine._dec_pool.close()
            engine._dec_pool.join()

    return {"parameters": n_params, "scenario2": sc2_dd, "scenario3": sc3_dd}


# ==============================================================================
# Main Entrypoint
# ==============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("/root/rivermind-data/mol_exp"))
    ap.add_argument("--mode", choices=["smoke", "full"], default="full")
    ap.add_argument("--phase", choices=["fast4", "demodiff", "all"], default="all")
    args = ap.parse_args()

    root = args.root.resolve()
    ext_dir = root / "ext_models"
    safe_data = root / "safe_data"
    bio_dir = root / "bio_oracles"
    out_dir = root / ("ext_baselines_smoke" if args.mode == "smoke" else "ext_baselines_full")
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Ext-Baselines] Mode={args.mode} | Phase={args.phase} | Device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'})", flush=True)

    t0 = time.time()
    splits: dict[str, list[dict[str, Any]]] = {}
    for sp in ("test", "train"):
        with gzip.open(safe_data / f"aligned_{sp}.pkl.gz", "rb") as gz:
            full_sp = pickle.load(gz)
        if args.mode == "smoke":
            splits[sp] = full_sp[:(3000 if sp == "train" else 600)]
        else:
            splits[sp] = full_sp
    print(f"[Ext-Baselines] Loaded splits ({len(splits['train']):,} train / {len(splits['test']):,} test) in {time.time()-t0:.1f}s", flush=True)

    pools = build_or_load_extended_450_pools(
        root / "results" / "shared_450_pools.json",
        splits["train"],
        out_dir / "extended_450_pools.json",
    )
    dual_eval = DualKinaseEvaluator(bio_dir / "gsk3_rf.pkl", bio_dir / "jnk3_rf.pkl", bio_dir / "dual_actives.txt")

    seeds_use = [101] if args.mode == "smoke" else [101, 202, 303]
    n_dn = 40 if args.mode == "smoke" else 1000
    n_inp = 36 if args.mode == "smoke" else 400
    n_swp = 30 if args.mode == "smoke" else 300
    b_chi = 128 if args.mode == "smoke" else 1280
    c_os = 100 if args.mode == "smoke" else 1000
    b_cl = 128 if args.mode == "smoke" else 2560

    ref_sub = random.Random(123).sample(splits["test"], min(3000, len(splits["test"])))
    ref_props: dict[str, list[float]] = {"qed": [], "sa": [], "mw": [], "logp": []}
    for r in ref_sub:
        m = Chem.MolFromSmiles(r["smiles_iso"])
        if m is not None:
            ref_props["qed"].append(float(QED.qed(m)))
            ref_props["sa"].append(float(sascorer.calculateScore(m)))
            ref_props["mw"].append(float(Descriptors.MolWt(m)))
            ref_props["logp"].append(float(Crippen.MolLogP(m)))
    train_s2d = {r["smiles_2d"] for r in splits["train"]}

    report_path = out_dir / "external_4scenario_report.json"
    report: dict[str, Any] = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.is_file()
        else {"mode": args.mode, "models": {}}
    )

    def _save() -> None:
        tmp = report_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(report_path)

    if args.phase in ("fast4", "all"):
        # Build aligned BRICS SAFE multi-motif items (`>= 3` multi-atom fragments) + chiral 2A items ONCE for SAFE-GPT & NV-GenMol-v2
        rng_i = random.Random(3030)
        shuf_te = list(splits["test"])
        rng_i.shuffle(shuf_te)
        aligned_inp: list[dict[str, Any]] = []
        aligned_chi: list[dict[str, Any]] = []
        for r in shuf_te:
            if len(aligned_inp) >= n_inp and len(aligned_chi) >= n_inp:
                break
            dec_b = decompose_mol_to_aligned_safe_blocks(r["smiles_iso"])
            if dec_b is None:
                continue
            b_std, b_brk, q2ds, cq_list, p_frags = dec_b
            m_idxs = [idx for idx, qm in enumerate(q2ds) if qm.GetNumHeavyAtoms() >= 4]
            if len(m_idxs) >= 3 and len(aligned_inp) < n_inp:
                aligned_inp.append({
                    "cid": r["cid"],
                    "smiles_iso": r["smiles_iso"],
                    "std_blocks": b_std,
                    "bracket_blocks": b_brk,
                    "ported_frags": p_frags,
                    "clean_2d_q": q2ds,
                    "multi_idxs": m_idxs,
                })
            if "@" in r["smiles_iso"] and len(aligned_chi) < n_inp:
                m_gt = Chem.MolFromSmiles(r["smiles_iso"])
                if m_gt is not None:
                    for idx, cq in enumerate(cq_list):
                        if cq is not None and m_gt.HasSubstructMatch(cq, useChirality=True):
                            flipped = r["smiles_iso"].replace("@@", "__TMP__").replace("@", "@@").replace("__TMP__", "@")
                            mf = Chem.MolFromSmiles(flipped)
                            if mf is None or not mf.HasSubstructMatch(cq, useChirality=True):
                                aligned_chi.append({
                                    "cid": r["cid"],
                                    "smiles_iso": r["smiles_iso"],
                                    "std_blocks": b_std,
                                    "bracket_blocks": b_brk,
                                    "ported_frags": p_frags,
                                    "chiral_idx": idx,
                                    "chiral_q": cq,
                                })
                                break
        print(f"[Ext-Baselines] Prepared {len(aligned_inp)} aligned SAFE multi-motif items and {len(aligned_chi)} chiral 2A items", flush=True)

        if "GraphGA" not in report["models"]:
            report["models"]["GraphGA"] = {"scenario4": run_scenario4_graphga(ext_dir, pools, dual_eval, seeds=seeds_use, budget=b_cl)}
            _save()

        if "REINVENT4" not in report["models"]:
            report["models"]["REINVENT4"] = {"scenario4": run_scenario4_reinvent(ext_dir, pools, dual_eval, device=device, seeds=seeds_use, budget=b_cl)}
            _save()

        if "SAFE_GPT_87M" not in report["models"]:
            report["models"]["SAFE_GPT_87M"] = {
                "scenario1": run_safegpt_scenario1(ext_dir, aligned_inp, ref_props, train_s2d, device=device, seeds=seeds_use, n_denovo=n_dn, n_swp=n_swp)
            }
            _save()

        if "NV_GenMol_v2_89M" not in report["models"]:
            report["models"]["NV_GenMol_v2_89M"] = run_genmol_scenarios_1_2_3(
                ext_dir, aligned_inp, aligned_chi, pools, dual_eval, ref_props, train_s2d,
                device=device, seeds=seeds_use, n_denovo=n_dn, n_swp=n_swp, b_chiral=b_chi, c_os=c_os,
            )
            _save()

    if args.phase in ("demodiff", "all"):
        if "DemoDiff_0_7B" not in report["models"]:
            report["models"]["DemoDiff_0_7B"] = run_demodiff_scenarios_2_3(
                ext_dir, splits["test"], pools, dual_eval, device=device, seeds=seeds_use,
                n_inp_2a=n_inp, b_chiral=b_chi, c_os=c_os,
                sample_steps=(20 if args.mode == "smoke" else 80),
            )
            _save()

    print(f"\n[Ext-Baselines] Phase={args.phase} ALL COMPLETE! Report saved to {report_path}", flush=True)


if __name__ == "__main__":
    main()
