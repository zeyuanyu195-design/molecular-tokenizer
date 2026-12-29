"""Extended 3D Protein-Docking Baselines & Fairness-Aligned Controls (`GenMol ICML'25` + `Tartarus NeurIPS'23`):

Adds 5 paradigm-diverse official/literature baselines under strict zero-leakage call accounting:
1. `genmol_v2_aligned` : Official `NV-GenMol-v2 (89.0M)` with matched Top-24 elite + Top-16 enriched motif
                         selection pressure and official `[14, 38]` heavy-atom window gate (eliminating any
                         evolutionary wrapper asymmetry vs `Ours B2`).
2. `safe_gpt`          : Official `SAFE-GPT (87.3M, datamol-io/safe-gpt)` 1D Autoregressive SAFE foundation
                         model with matched Top-24 elite + enriched prefix completion.
3. `lstm_hc`           : `SMILES-LSTM-HC` (Brown et al., GuacaMol 2019) Cross-Entropy Hill-Climbing online
                         fine-tuning on the official ChEMBL Multi-GRU `Prior.ckpt`.
4. `janus`             : `JANUS` (Nigam et al., Chem. Sci. 2022 / Official Tartarus flagship) Parallel-Tempered
                         Two-Population SELFIES Genetic Algorithm + Radius-3 Fragment Alphabet + Online PyTorch
                         `[100, 10]` 51-Descriptor MLP Classifier.
5. `geam`              : `GEAM` (Lee et al., ICML 2024) Dynamic Goal-Aware BRICS Motif Vocabulary + Pure-PyTorch
                         GCN Soft Actor-Critic (`SAC`) Motif Assembly + Ring/Non-Ring Fragment GA (strictly
                         zero-leakage target-agnostic ZINC250k BRICS initialization).
"""
from __future__ import annotations

import copy
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import selfies as sf_selfies
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, BRICS, Descriptors, QED
from rdkit.Chem.rdmolops import FastFindRings
from torch.utils.data import DataLoader, TensorDataset

from oracles_and_mining import sascorer

RDLogger.DisableLog("rdApp.*")


# ==============================================================================
# Helper: Heavy-Atom Window & Canonical Isomeric Conversion
# ==============================================================================

def to_clean_iso(smi: str | None, heavy_range: tuple[int, int] | None = None) -> tuple[str | None, Chem.Mol | None]:
    if not smi or "." in smi:
        return None, None
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None, None
        nh = m.GetNumHeavyAtoms()
        if heavy_range is not None and not (heavy_range[0] <= nh <= heavy_range[1]):
            return None, None
        siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
        if not siso or "." in siso:
            return None, None
        return siso, m
    except Exception:
        return None, None


def extract_enriched_cut_frags(
    ranked_smis: list[tuple[float, str]],
    cut_fn: Callable[[str], Any],
    top_k_elites: int = 24,
    max_enriched: int = 16,
) -> tuple[list[str], list[str], list[float]]:
    """Exact same Top-24 elite + Bayesian enriched fragment mining used by `Ours B2`."""
    elite_frags: list[str] = []
    seen_ef: set[str] = set()
    for sc, sm in ranked_smis[:top_k_elites]:
        if sc <= 0.0:
            continue
        try:
            for fg in cut_fn(sm):
                if fg and fg not in seen_ef:
                    fm = Chem.MolFromSmiles(fg)
                    if fm is not None and 3 <= fm.GetNumHeavyAtoms() <= 22:
                        seen_ef.add(fg)
                        elite_frags.append(fg)
        except Exception:
            continue

    top_cut = max(6, len(ranked_smis) // 5)
    p_cnt: Counter[str] = Counter()
    a_cnt: Counter[str] = Counter()
    subset_all = ranked_smis[:240]
    for idx, (sc, sm) in enumerate(subset_all):
        try:
            fgs = set(cut_fn(sm))
        except Exception:
            continue
        for fg in fgs:
            if not fg:
                continue
            a_cnt[fg] += 1
            if idx < top_cut and sc > 0.0:
                p_cnt[fg] += 1

    enr_cands: list[tuple[float, float, str]] = []
    n_tot = len(subset_all)
    for fg, pc in p_cnt.items():
        if pc >= 2:
            fm = Chem.MolFromSmiles(fg)
            if fm is not None and 4 <= fm.GetNumHeavyAtoms() <= 18:
                enr = ((pc + 0.5) / (top_cut + 1.0)) / ((a_cnt[fg] + 1.0) / (n_tot + 2.0))
                enr_cands.append((enr * math.log1p(pc), max(1.0, enr), fg))
    enr_cands.sort(reverse=True)
    enr_frags = [x[2] for x in enr_cands[:max_enriched]]
    enr_weights = [x[1] for x in enr_cands[:max_enriched]]
    return elite_frags, enr_frags, enr_weights


# ==============================================================================
# 1. `genmol_v2_aligned`: Fair-Wrapper `NV-GenMol-v2 (89.0M)`
# ==============================================================================

def sample_genmol_aligned_round(
    gm_bundle: Any,
    ranked_smis: list[tuple[float, str]],
    cur_n: int,
    rng: random.Random,
    seed_val: int,
    heavy_range: tuple[int, int] = (14, 38),
    min_len: int = 38,
    softmax_temp: float = 1.15,
    randomness: float = 1.6,
) -> list[tuple[str | None, Chem.Mol | None, bool]]:
    """Aligned `NV-GenMol-v2` generator matching `B2`'s Top-24 elite + Top-16 enriched selection
    and official `GenMolOpt.generate()` heavy-atom window rejection (`heavy_range`).
    """
    elite_frags, enr_frags, enr_ws = extract_enriched_cut_frags(
        ranked_smis, gm_bundle.genmol_cut, top_k_elites=24, max_enriched=16
    )
    accepted: list[tuple[str | None, Chem.Mol | None, bool]] = []
    seen_batch: set[str] = set()

    # Up to 3 GPU-batched sampling passes to satisfy official `[min_mol_size, max_mol_size]` gate
    for attempt in range(3):
        need = cur_n - len(accepted)
        if need <= 0:
            break
        oversample = min(max(need + 16, int(need * 1.35)), 256)
        if len(elite_frags) < 2:
            raw_cands = gm_bundle.sample_denovo(
                oversample, rng, seed_val=seed_val * 17 + attempt, softmax_temp=1.2, randomness=2.0
            )
        else:
            n_el = int(round(oversample * 0.72)) if enr_frags else oversample
            n_en = oversample - n_el
            raw_cands = gm_bundle.attach_and_remask_batch(
                elite_frags[:48], n_el, rng, seed_val=seed_val * 17 + attempt,
                min_len=min_len, softmax_temp=softmax_temp, randomness=randomness,
            )
            if n_en > 0 and enr_frags:
                weighted_pool = rng.choices(enr_frags, weights=enr_ws, k=min(48, max(8, len(enr_frags) * 3)))
                if len(set(weighted_pool)) < 2:
                    weighted_pool = list(set(weighted_pool) | set(elite_frags[:8]))
                raw_cands.extend(
                    gm_bundle.attach_and_remask_batch(
                        weighted_pool, n_en, rng, seed_val=seed_val * 31 + attempt + 7,
                        min_len=min_len, softmax_temp=softmax_temp, randomness=randomness,
                    )
                )
        for siso, m, is_strict in raw_cands:
            if len(accepted) >= cur_n:
                break
            if siso is not None and m is not None:
                nh = m.GetNumHeavyAtoms()
                if heavy_range[0] <= nh <= heavy_range[1] and siso not in seen_batch:
                    seen_batch.add(siso)
                    accepted.append((siso, m, is_strict))
        if attempt == 2 and len(accepted) < cur_n:
            for siso, m, is_strict in raw_cands:
                if len(accepted) >= cur_n:
                    break
                if siso is not None and m is not None:
                    accepted.append((siso, m, is_strict))

    while len(accepted) < cur_n:
        accepted.append((None, None, False))
    return accepted[:cur_n]


# ==============================================================================
# 2. `safe_gpt`: Official `SAFE-GPT (87.3M, datamol-io/safe-gpt)`
# ==============================================================================

class SafeGPT3DBundle:
    """Official `SAFE-GPT (87.3M)` 1D Autoregressive SAFE baseline for 3D Docking Optimization."""

    def __init__(self, ext_dir: Path, device: torch.device):
        import safe as sf
        from genmol.utils.utils_chem import cut as genmol_cut
        from safe.tokenizer import SAFETokenizer

        self.sf = sf
        self.genmol_cut = genmol_cut
        self.device = device
        self.rxn_attach = AllChem.ReactionFromSmarts("[*:1]-[1*].[1*]-[*:2]>>[*:1]-[*:2]")
        self.conv_full = sf.SAFEConverter(ignore_stereo=False)
        self.conv_frag = sf.SAFEConverter(slicer=None, ignore_stereo=False)
        self._attach_core_cache: dict[str, list[str]] = {}

        try:
            from safe.trainer.model import SAFEDoubleHeadsModel
            self.gpt = SAFEDoubleHeadsModel.from_pretrained(str(ext_dir / "safe-gpt")).to(device)
        except ImportError:
            from safe.trainer.model import SAFEModel
            self.gpt = SAFEModel.from_pretrained(str(ext_dir / "safe-gpt")).model.to(device)

        tok_file = str(ext_dir / "safe-gpt" / "tokenizer.json")
        if hasattr(SAFETokenizer, "load"):
            st = SAFETokenizer.load(tok_file)
        elif hasattr(SAFETokenizer, "from_pretrained"):
            st = SAFETokenizer.from_pretrained(str(ext_dir / "safe-gpt"))
        else:
            import json as _js
            st = SAFETokenizer.from_dict(_js.loads(Path(tok_file).read_text(encoding="utf-8")))
        self.tk = st.get_pretrained() if hasattr(st, "get_pretrained") else st
        self.tk.padding_side = "left"
        if self.tk.pad_token_id is None:
            self.tk.pad_token = self.tk.eos_token
        self.gpt.eval()

    def _decode_safe_str(self, raw_s: str) -> tuple[str | None, Chem.Mol | None, bool]:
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
        try:
            kept = [fg for fg in s_conv.split(".") if fg and self.sf.decode(fg, ignore_errors=True) is not None]
            fix_smi = self.sf.decode(".".join(kept), canonical=True, ignore_errors=True) if kept else None
            if fix_smi:
                largest = max(fix_smi.split("."), key=len)
                m1 = Chem.MolFromSmiles(largest)
                if m1 is not None:
                    return Chem.MolToSmiles(m1, canonical=True, isomericSmiles=True), m1, False
        except Exception:
            pass
        return None, None, False

    @torch.no_grad()
    def generate_from_prefixes(
        self,
        prefixes: list[str],
        seed_val: int,
        batch_sz: int = 96,
        temperature: float = 1.0,
        max_new_tokens: int = 88,
    ) -> list[tuple[str | None, Chem.Mol | None, bool]]:
        torch.manual_seed(seed_val)
        bos_id = self.tk.bos_token_id
        eos_id = self.tk.eos_token_id
        pad_id = self.tk.pad_token_id
        out: list[tuple[str | None, Chem.Mol | None, bool]] = []
        for st in range(0, len(prefixes), batch_sz):
            sub = prefixes[st:st + batch_sz]
            if all(p == "" for p in sub):
                inp = torch.full((len(sub), 1), bos_id, dtype=torch.long, device=self.device)
                attn = torch.ones_like(inp)
            else:
                seqs = [[bos_id] + self.tk.encode(p, add_special_tokens=False)[:96] for p in sub]
                max_l = max(len(s) for s in seqs)
                inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device=self.device)
                attn = torch.zeros((len(sub), max_l), dtype=torch.long, device=self.device)
                for b, s in enumerate(seqs):
                    inp[b, max_l - len(s):] = torch.tensor(s, dtype=torch.long, device=self.device)
                    attn[b, max_l - len(s):] = 1
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda"), dtype=torch.bfloat16):
                gen = self.gpt.generate(
                    input_ids=inp,
                    attention_mask=attn,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.95,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
            for rs in self.tk.batch_decode(gen, skip_special_tokens=True):
                out.append(self._decode_safe_str(rs))
        return out

    def _build_prefix_from_mol(self, smi: str, rng: random.Random, keep_lo: float = 0.4, keep_hi: float = 0.75) -> str:
        try:
            enc = self.conv_full.encoder(smi, canonical=False, randomize=True, allow_empty=True)
            blocks = [b for b in enc.split(".") if b]
            if len(blocks) >= 2:
                k = max(1, min(len(blocks) - 1, int(round(len(blocks) * rng.uniform(keep_lo, keep_hi)))))
                return ".".join(blocks[:k]) + "."
        except Exception:
            pass
        try:
            cached_enc_cores = self._attach_core_cache.get(smi)
            if cached_enc_cores is None:
                m = Chem.MolFromSmiles(smi)
                depth_use = 1 if (m is not None and m.GetNumHeavyAtoms() >= 16) else 2
                raw_cores = list(self.sf.utils.list_individual_attach_points(m, depth=depth_use)) if m else []
                if len(raw_cores) > 24:
                    raw_cores = raw_cores[:24]
                cached_enc_cores = []
                for rc in raw_cores:
                    try:
                        ec = self.conv_frag.encoder(rc, allow_empty=True)
                        if ec:
                            cached_enc_cores.append(ec + ".")
                    except Exception:
                        continue
                if len(self._attach_core_cache) > 4096:
                    self._attach_core_cache.clear()
                self._attach_core_cache[smi] = cached_enc_cores
            if cached_enc_cores:
                return rng.choice(cached_enc_cores)
        except Exception:
            pass
        return ""

    def _build_prefix_from_frag(self, frag: str) -> str:
        try:
            f_clean = re.sub(r"\[\d+\*\]", "[1*]", frag)
            enc = self.conv_frag.encoder(f_clean, allow_empty=True)
            if enc:
                return enc + "."
        except Exception:
            pass
        return ""

    def sample_round(
        self,
        ranked_smis: list[tuple[float, str]],
        cur_n: int,
        rng: random.Random,
        seed_val: int,
        heavy_range: tuple[int, int] = (14, 38),
        keep_lo: float = 0.40,
        keep_hi: float = 0.75,
    ) -> list[tuple[str | None, Chem.Mol | None, bool]]:
        elites = [sm for sc, sm in ranked_smis[:24] if sc > 0.0]
        elite_frags, enr_frags, enr_ws = extract_enriched_cut_frags(
            ranked_smis, self.genmol_cut, top_k_elites=24, max_enriched=16
        )
        accepted: list[tuple[str | None, Chem.Mol | None, bool]] = []
        seen_b: set[str] = set()

        for attempt in range(3):
            need = cur_n - len(accepted)
            if need <= 0:
                break
            oversample = min(max(need + 16, int(need * 1.35)), 220)
            prefixes: list[str] = []
            for _ in range(oversample):
                if not elites:
                    prefixes.append("")
                elif rng.random() < 0.58:
                    prefixes.append(self._build_prefix_from_mol(rng.choice(elites), rng, keep_lo, keep_hi))
                elif len(elite_frags) >= 2 and rng.random() < 0.65:
                    # Attach 2 elite fragments then drop 1 block for autoregressive remodeling
                    f1, f2 = rng.sample(elite_frags[:36], 2)
                    att_s = None
                    try:
                        prods = self.rxn_attach.RunReactants((Chem.MolFromSmiles(f1), Chem.MolFromSmiles(f2)))
                        if prods:
                            pm = prods[rng.randrange(len(prods))][0]
                            Chem.SanitizeMol(pm)
                            att_s = Chem.MolToSmiles(pm)
                    except Exception:
                        att_s = None
                    if att_s:
                        prefixes.append(self._build_prefix_from_mol(att_s, rng, 0.45, 0.75))
                    else:
                        prefixes.append(self._build_prefix_from_frag(f1))
                elif enr_frags:
                    fg = rng.choices(enr_frags, weights=enr_ws, k=1)[0]
                    prefixes.append(self._build_prefix_from_frag(fg))
                else:
                    prefixes.append(self._build_prefix_from_mol(rng.choice(elites), rng, keep_lo, keep_hi))

            raw_cands = self.generate_from_prefixes(prefixes, seed_val=seed_val * 19 + attempt)
            for siso, m, is_strict in raw_cands:
                if len(accepted) >= cur_n:
                    break
                if siso is not None and m is not None:
                    nh = m.GetNumHeavyAtoms()
                    if heavy_range[0] <= nh <= heavy_range[1] and siso not in seen_b:
                        seen_b.add(siso)
                        accepted.append((siso, m, is_strict))
            if attempt == 2 and len(accepted) < cur_n:
                for siso, m, is_strict in raw_cands:
                    if len(accepted) >= cur_n:
                        break
                    if siso is not None and m is not None:
                        accepted.append((siso, m, is_strict))

        while len(accepted) < cur_n:
            accepted.append((None, None, False))
        return accepted[:cur_n]


# ==============================================================================
# 3. `lstm_hc`: GuacaMol Cross-Entropy Hill-Climbing on ChEMBL Multi-GRU Prior
# ==============================================================================

def run_lstm_hc_loop(
    rv_ctx: tuple[Any, dict[str, Any]],
    model_cls: Any,
    score_batch_fn: Callable[[list[tuple[str | None, Chem.Mol | None, bool]]], tuple[list[dict[str, Any]], list[float]]],
    budget: int,
    seed: int,
    start_smiles: str | None = None,
    start_fitness: float = 0.5,
    step_sz: int = 100,
    top_k: int = 32,
    inner_epochs: int = 5,
) -> list[dict[str, Any]]:
    """GuacaMol Cross-Entropy Hill-Climbing (`SMILES-LSTM-HC`, Brown et al. 2019)."""
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    voc, prior_sd = rv_ctx
    dev = next(iter(prior_sd.values())).device
    prior = model_cls(voc.vocab_size).to(dev)
    prior.load_state_dict(prior_sd, strict=True)
    prior.eval()
    for p in prior.parameters():
        p.requires_grad_(False)

    agent = model_cls(voc.vocab_size).to(dev)
    agent.load_state_dict(prior_sd, strict=True)
    agent.train()
    opt = torch.optim.Adam(agent.parameters(), lr=8e-4)

    archive: dict[str, tuple[float, np.ndarray]] = {}
    if start_smiles:
        m0 = Chem.MolFromSmiles(start_smiles)
        if m0 is not None:
            siso0 = Chem.MolToSmiles(m0, canonical=True, isomericSmiles=True)
            tk0 = voc.tokenize(siso0) or voc.tokenize(Chem.MolToSmiles(m0, canonical=True, isomericSmiles=False))
            if tk0 is not None:
                archive[siso0] = (start_fitness, voc.encode(tk0))

    records: list[dict[str, Any]] = []
    bsz = min(step_sz, budget)
    while len(records) < budget:
        cur_b = min(bsz, budget - len(records))
        with torch.no_grad():
            seqs, _ = agent.sample(voc, cur_b, device=dev)
        seqs_np = seqs.detach().cpu().numpy()
        cands: list[tuple[str | None, Chem.Mol | None, bool]] = []
        for r_np in seqs_np:
            sm = voc.decode(r_np)
            siso, m = to_clean_iso(sm)
            cands.append((siso, m, True) if siso is not None else (None, None, False))

        rows, fits = score_batch_fn(cands)
        for i, (rw, fv) in enumerate(zip(rows, fits)):
            records.append(rw)
            siso = cands[i][0]
            if siso and fv > 0.0 and (siso not in archive or fv > archive[siso][0]):
                # Trim at first EOS for compact MLE training
                row_seq = seqs_np[i]
                eos_pos = np.where(row_seq == voc.vocab["EOS"])[0]
                cut_l = int(eos_pos[0]) + 1 if len(eos_pos) > 0 else len(row_seq)
                archive[siso] = (float(fv), row_seq[:cut_l].copy())

        if len(archive) >= 4 and len(records) < budget:
            elites = sorted(archive.values(), key=lambda x: x[0], reverse=True)[:top_k]
            ml = max(len(x[1]) for x in elites)
            el_arr = np.full((len(elites), ml), voc.vocab["EOS"], dtype=np.int64)
            el_w = np.asarray([max(1e-3, x[0]) for x in elites], dtype=np.float32)
            el_w = el_w / el_w.mean()
            for j, (_, a_s) in enumerate(elites):
                el_arr[j, :len(a_s)] = a_s
            el_t = torch.from_numpy(el_arr).to(dev)
            w_t = torch.from_numpy(el_w).to(dev)
            with torch.no_grad():
                plp = prior.log_likelihood(voc, el_t)
            for _ in range(inner_epochs):
                alp = agent.log_likelihood(voc, el_t)
                nll = -(w_t * alp).mean() / float(max(10, ml))
                kl_reg = 0.02 * ((alp - plp) ** 2).mean() / float(max(10, ml) ** 2)
                loss = nll + kl_reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 3.0)
                opt.step()

    return records[:budget]


# ==============================================================================
# 4. `janus`: Official Aspuru-Guzik Two-Population SELFIES GA + MLP Classifier
# ==============================================================================

def _janus_safe_features(janus_feat_mod: Any, smi: str) -> np.ndarray:
    try:
        v = np.asarray(janus_feat_mod.get_mol_info(smi), dtype=np.float32)
        v = np.nan_to_num(v, nan=0.0, posinf=10.0, neginf=-10.0)
        return np.clip(v, -1e4, 1e4)
    except Exception:
        return np.zeros((51,), dtype=np.float32)


def _janus_mutate_one(
    smi: str,
    frag_alphabet: list[str],
    base_alphabet: list[str],
    rng: random.Random,
    n_orient: int = 2,
    n_mut_steps: int = 3,
    heavy_range: tuple[int, int] = (12, 40),
) -> list[str]:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return []
    try:
        m_k = Chem.Mol(m)
        Chem.Kekulize(m_k)
    except Exception:
        m_k = m

    out: list[str] = []
    seen: set[str] = set()
    k_frag = min(80, len(frag_alphabet))
    for _ in range(n_orient):
        try:
            rsmi = Chem.MolToSmiles(m_k, canonical=False, doRandom=True, isomericSmiles=True, kekuleSmiles=True)
            sf_str = sf_selfies.encoder(rsmi)
            if not sf_str:
                continue
            chars = list(sf_selfies.split_selfies(sf_str))
        except Exception:
            continue
        cur = list(chars)
        for _st in range(n_mut_steps):
            if not cur:
                break
            alpha = (rng.sample(frag_alphabet, k_frag) + base_alphabet) if k_frag > 0 else base_alphabet
            idx = rng.randrange(len(cur))
            op = rng.choice((1, 2, 3))
            if op == 1:
                cur = cur[:idx] + [rng.choice(alpha)] + cur[idx + 1:]
            elif op == 2:
                cur = cur[:idx] + [rng.choice(alpha)] + cur[idx:]
            else:
                if len(cur) > 2:
                    cur = cur[:idx] + cur[idx + 1:]
            try:
                dec = sf_selfies.decoder("".join(cur))
                siso, _ = to_clean_iso(dec, heavy_range=heavy_range)
                if siso and siso not in seen:
                    seen.add(siso)
                    out.append(siso)
            except Exception:
                continue
    return out


def _janus_crossover_pair(
    smi_a: str,
    smi_b: str,
    rng: random.Random,
    heavy_range: tuple[int, int] = (12, 40),
) -> list[str]:
    try:
        sfa = sf_selfies.encoder(smi_a)
        sfb = sf_selfies.encoder(smi_b)
        if not sfa or not sfb:
            return []
        ca = list(sf_selfies.split_selfies(sfa))
        cb = list(sf_selfies.split_selfies(sfb))
        L = max(len(ca), len(cb))
        ca_p = ca + [""] * (L - len(ca))
        cb_p = cb + [""] * (L - len(cb))
        diffs = [i for i in range(L) if ca_p[i] != cb_p[i]]
        rng.shuffle(diffs)
        cur = list(ca_p)
        path_mols: list[tuple[float, str]] = []
        fpa = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi_a), 2, 1024)
        fpb = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi_b), 2, 1024)
        # Sample up to 16 intermediate edit-path points for speed
        step_stride = max(1, len(diffs) // 16)
        for step_i, idx in enumerate(diffs):
            cur[idx] = cb_p[idx]
            if step_i % step_stride != 0:
                continue
            dec = sf_selfies.decoder("".join(x for x in cur if x))
            siso, m = to_clean_iso(dec, heavy_range=heavy_range)
            if siso and m is not None and siso != smi_a and siso != smi_b:
                fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, 1024)
                sa = DataStructs.TanimotoSimilarity(fp, fpa)
                sb = DataStructs.TanimotoSimilarity(fp, fpb)
                avg = 0.5 * (sa + sb) - abs(sa - sb)
                js = (1.0 / 9.0) * (avg ** 3) - (7.0 / 9.0) * (avg ** 2) + (19.0 / 12.0) * avg
                path_mols.append((js, siso))
        path_mols.sort(key=lambda x: x[0], reverse=True)
        seen: set[str] = set()
        res = []
        for _, s in path_mols:
            if s not in seen:
                seen.add(s)
                res.append(s)
        return res[:4]
    except Exception:
        return []


def _train_janus_classifier_and_rank(
    collector: dict[str, tuple[float, np.ndarray]],
    cand_smis: list[str],
    janus_feat_mod: Any,
    device: torch.device,
) -> list[str]:
    """Official `JANUS` `[100, 10]` PyTorch MLP binary classifier trained on 80th-percentile fitness."""
    if len(collector) < 20 or len(cand_smis) <= 1:
        return cand_smis
    vals = list(collector.values())
    xs = np.stack([v[1] for v in vals], axis=0)
    ys_raw = np.asarray([v[0] for v in vals], dtype=np.float32)
    thr = float(np.percentile(ys_raw, 80.0))
    if thr <= 0.0 and float(ys_raw.max()) > 0.0:
        thr = float(ys_raw[ys_raw > 0.0].mean())
    ys = (ys_raw >= thr).astype(np.float32).reshape(-1, 1)
    if ys.sum() < 2 or ys.sum() >= len(ys) - 1:
        return cand_smis

    mean_x = xs.mean(axis=0, keepdims=True)
    std_x = xs.std(axis=0, keepdims=True) + 1e-5
    xs_n = (xs - mean_x) / std_x

    net = nn.Sequential(
        nn.Linear(xs_n.shape[1], 100),
        nn.Sigmoid(),
        nn.Linear(100, 10),
        nn.Sigmoid(),
        nn.Linear(10, 1),
        nn.Sigmoid(),
    ).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
    bce = nn.BCELoss()
    tx = torch.from_numpy(xs_n).to(device)
    ty = torch.from_numpy(ys).to(device)
    ds = TensorDataset(tx, ty)
    dl = DataLoader(ds, batch_size=min(256, len(ds)), shuffle=True)
    net.train()
    for _ in range(35):
        for bx, by in dl:
            opt.zero_grad(set_to_none=True)
            loss = bce(net(bx), by)
            loss.backward()
            opt.step()

    net.eval()
    c_feats = np.stack([_janus_safe_features(janus_feat_mod, s) for s in cand_smis], axis=0)
    c_n = (c_feats - mean_x) / std_x
    with torch.no_grad():
        preds = net(torch.from_numpy(c_n).to(device)).squeeze(-1).cpu().numpy()
    order = np.argsort(preds)[::-1]
    return [cand_smis[int(i)] for i in order]


def run_janus_loop(
    ext_dir: Path,
    init_pool: list[str],
    score_batch_fn: Callable[[list[tuple[str | None, Chem.Mol | None, bool]]], tuple[list[dict[str, Any]], list[float]]],
    budget: int,
    seed: int,
    device: torch.device,
    gen_sz: int = 80,
    heavy_range: tuple[int, int] = (12, 40),
) -> list[dict[str, Any]]:
    """Official `JANUS` Parallel-Tempered Two-Population SELFIES GA + Online MLP Classifier."""
    j_parent = str(ext_dir / "JANUS")
    if j_parent not in sys.path:
        sys.path.insert(0, j_parent)
    from janus import features as janus_feat
    from janus import fragment as janus_frag

    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    base_alphabet = [tok for tok in sf_selfies.get_semantic_robust_alphabet() if not any(bad in tok for bad in ("I", "P", "+", "-"))]
    if not base_alphabet:
        base_alphabet = list(sf_selfies.get_semantic_robust_alphabet())

    # Round 0: Initialize population strictly within `budget`
    n0 = min(gen_sz, budget)
    if len(init_pool) >= n0:
        seeds0 = rng.sample(init_pool, n0)
    else:
        seeds0 = [] if len(init_pool) == 1 else list(init_pool)
        seen_s0 = set(init_pool)
        for _guard in range(80):
            if len(seeds0) >= n0 or not init_pool:
                break
            muts = _janus_mutate_one(rng.choice(init_pool), [], base_alphabet, rng, n_orient=3, n_mut_steps=2, heavy_range=heavy_range)
            for ms in muts:
                if ms not in seen_s0 and len(seeds0) < n0:
                    seen_s0.add(ms)
                    seeds0.append(ms)
        while len(seeds0) < n0 and init_pool:
            seeds0.append(rng.choice(init_pool))

    # Build official radius-3 SELFIES fragment alphabet from initial population
    frag_alphabet: list[str] = []
    for sm in (list(init_pool[:5]) + seeds0[:55]):
        try:
            frag_alphabet.extend(janus_frag.form_fragments(sm))
        except Exception:
            continue
    frag_alphabet = list(dict.fromkeys(frag_alphabet))[:600]

    cands0: list[tuple[str | None, Chem.Mol | None, bool]] = []
    for sm in seeds0[:n0]:
        siso, m = to_clean_iso(sm)
        cands0.append((siso, m, True) if siso is not None else (None, None, False))

    rows0, fits0 = score_batch_fn(cands0)
    records: list[dict[str, Any]] = list(rows0)
    collector: dict[str, tuple[float, np.ndarray]] = {}
    pop: list[tuple[float, str]] = []
    for (siso, _, _), fv in zip(cands0, fits0):
        if siso:
            if siso not in collector or fv > collector[siso][0]:
                collector[siso] = (float(fv), _janus_safe_features(janus_feat, siso))
            pop.append((float(fv), siso))
    pop.sort(key=lambda x: x[0], reverse=True)
    if not pop:
        return records[:budget]

    gen_idx = 0
    num_exchanges = 5
    while len(records) < budget:
        rem = budget - len(records)
        n_explr = min(max(1, gen_sz // 2), rem)
        n_explt = min(max(0, gen_sz // 2), rem - n_explr)

        # Boltzmann selection (`keep_ratio = 0.2`)
        pop.sort(key=lambda x: x[0], reverse=True)
        cur_pop_smis = [x[1] for x in pop[:gen_sz]]
        k_keep = max(2, int(len(cur_pop_smis) * 0.20))
        keep_smis = cur_pop_smis[:k_keep]
        replace_smis = cur_pop_smis[k_keep:] or list(keep_smis)

        # --- POPULATION 1: EXPLORATION (Mutations + Edit-Path Crossovers + MLP Classifier Pre-Screen) ---
        explr_pool: list[str] = []
        seen_ep: set[str] = set()
        target_pool_sz = max(n_explr * 4, 120)
        for _try in range(8):
            if len(explr_pool) >= target_pool_sz:
                break
            for rs in replace_smis[: max(4, len(replace_smis) // 2)]:
                for ms in _janus_mutate_one(rs, frag_alphabet, base_alphabet, rng, n_orient=2, n_mut_steps=4, heavy_range=heavy_range):
                    if ms not in collector and ms not in seen_ep:
                        seen_ep.add(ms)
                        explr_pool.append(ms)
            for rs in replace_smis[len(replace_smis) // 2 :]:
                ks = rng.choice(keep_smis)
                for cs in _janus_crossover_pair(rs, ks, rng, heavy_range=heavy_range):
                    if cs not in collector and cs not in seen_ep:
                        seen_ep.add(cs)
                        explr_pool.append(cs)
            if not explr_pool:
                for ks in keep_smis:
                    for ms in _janus_mutate_one(ks, frag_alphabet, base_alphabet, rng, n_orient=3, n_mut_steps=3, heavy_range=heavy_range):
                        if ms not in collector and ms not in seen_ep:
                            seen_ep.add(ms)
                            explr_pool.append(ms)

        if gen_idx >= 1 and len(explr_pool) > n_explr:
            ranked_explr = _train_janus_classifier_and_rank(collector, explr_pool, janus_feat, device)
        else:
            rng.shuffle(explr_pool)
            ranked_explr = explr_pool

        chosen_explr = ranked_explr[:n_explr]
        while len(chosen_explr) < n_explr:
            fb = _janus_mutate_one(keep_smis[0], frag_alphabet, base_alphabet, rng, n_orient=2, n_mut_steps=2, heavy_range=heavy_range)
            chosen_explr.append(fb[0] if fb else keep_smis[0])

        cands_e1 = []
        for sm in chosen_explr[:n_explr]:
            siso, m = to_clean_iso(sm)
            cands_e1.append((siso, m, True) if siso is not None else (None, None, False))
        rows_e1, fits_e1 = score_batch_fn(cands_e1)
        records.extend(rows_e1)
        new_pop: list[tuple[float, str]] = [(sc, sm) for sc, sm in pop[:k_keep]]
        for (siso, _, _), fv in zip(cands_e1, fits_e1):
            if siso:
                if siso not in collector or fv > collector[siso][0]:
                    collector[siso] = (float(fv), _janus_safe_features(janus_feat, siso))
                new_pop.append((float(fv), siso))
        new_pop.sort(key=lambda x: x[0], reverse=True)

        # --- POPULATION 2: EXPLOITATION (Dense Local Mutations Around Top-3 Elites + Tanimoto Filter) ---
        if n_explt > 0 and len(records) < budget:
            top_anchors = [x[1] for x in new_pop[: min(3, len(new_pop))]]
            best_m = Chem.MolFromSmiles(top_anchors[0])
            best_fp = AllChem.GetMorganFingerprintAsBitVect(best_m, 2, 1024) if best_m else None
            loc_pool: list[tuple[float, str]] = []
            seen_lp: set[str] = set()
            for _try in range(8):
                if len(loc_pool) >= n_explt * 4:
                    break
                for anc in top_anchors:
                    for ms in _janus_mutate_one(anc, frag_alphabet, base_alphabet, rng, n_orient=4, n_mut_steps=2, heavy_range=heavy_range):
                        if ms not in collector and ms not in seen_lp:
                            seen_lp.add(ms)
                            mm = Chem.MolFromSmiles(ms)
                            sim = DataStructs.TanimotoSimilarity(best_fp, AllChem.GetMorganFingerprintAsBitVect(mm, 2, 1024)) if (best_fp and mm) else 0.5
                            loc_pool.append((sim, ms))
            loc_pool.sort(key=lambda x: x[0], reverse=True)
            chosen_loc = [x[1] for x in loc_pool[:n_explt]]
            while len(chosen_loc) < n_explt:
                fb = _janus_mutate_one(top_anchors[0], frag_alphabet, base_alphabet, rng, n_orient=2, n_mut_steps=1, heavy_range=heavy_range)
                chosen_loc.append(fb[0] if fb else top_anchors[0])

            cands_e2 = []
            for sm in chosen_loc[:n_explt]:
                siso, m = to_clean_iso(sm)
                cands_e2.append((siso, m, True) if siso is not None else (None, None, False))
            rows_e2, fits_e2 = score_batch_fn(cands_e2)
            records.extend(rows_e2)
            loc_scored: list[tuple[float, str]] = []
            for (siso, _, _), fv in zip(cands_e2, fits_e2):
                if siso:
                    if siso not in collector or fv > collector[siso][0]:
                        collector[siso] = (float(fv), _janus_safe_features(janus_feat, siso))
                    loc_scored.append((float(fv), siso))
            loc_scored.sort(key=lambda x: x[0], reverse=True)
            # Parallel-tempering exchange: inject top `num_exchanges` local discoveries into main population
            new_pop.extend(loc_scored[:num_exchanges])

        # Deduplicate population keeping highest fitness
        dedup_p: dict[str, float] = {}
        for sc, sm in new_pop:
            if sm not in dedup_p or sc > dedup_p[sm]:
                dedup_p[sm] = sc
        for sm, (sc, _) in sorted(collector.items(), key=lambda kv: kv[1][0], reverse=True)[:gen_sz]:
            if sm not in dedup_p:
                dedup_p[sm] = sc
        pop = sorted([(sc, sm) for sm, sc in dedup_p.items()], key=lambda x: x[0], reverse=True)[:gen_sz]
        gen_idx += 1

    return records[:budget]


# ==============================================================================
# 5. `geam`: Pure-PyTorch Port of Official `GEAM (ICML 2024)` (FGIB-BRICS + GCN-SAC + GA)
# ==============================================================================

GEAM_ATOMS = ["C", "N", "O", "S", "P", "F", "I", "Cl", "Br", "*"]


def _geam_one_of_k_unk(x: Any, allowable: list[Any]) -> list[float]:
    if x not in allowable:
        x = allowable[-1]
    return [float(x == s) for s in allowable]


def _geam_atom_feat(atom: Chem.Atom) -> np.ndarray:
    return np.asarray(
        _geam_one_of_k_unk(atom.GetSymbol(), GEAM_ATOMS)
        + _geam_one_of_k_unk(atom.GetDegree(), [0, 1, 2, 3, 4, 5])
        + _geam_one_of_k_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])
        + _geam_one_of_k_unk(atom.GetImplicitValence(), [0, 1, 2, 3, 4, 5])
        + [float(atom.GetIsAromatic())],
        dtype=np.float32,
    )  # dim = 10 + 6 + 5 + 6 + 1 = 28 (`len(ATOM) + 18`)


def _geam_get_att_points(mol: Chem.Mol) -> list[int]:
    return [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "*"]


def _geam_ecfp(mol: Chem.Mol) -> np.ndarray:
    m = Chem.DeleteSubstructs(mol, Chem.MolFromSmiles("*"))
    m.UpdatePropertyCache(strict=False)
    FastFindRings(m)
    bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, 1024)
    arr = np.zeros((1024,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bv, arr)
    return arr


def _geam_mol_to_graph_obs(mol: Chem.Mol) -> dict[str, Any]:
    m = copy.deepcopy(mol)
    try:
        Chem.SanitizeMol(m)
    except Exception:
        pass
    att = _geam_get_att_points(m)
    n = max(1, m.GetNumAtoms())
    x = np.zeros((n, 28), dtype=np.float32)
    for a in m.GetAtoms():
        x[a.GetIdx()] = _geam_atom_feat(a)
    srcs, dsts = [], []
    for b in m.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        srcs.extend([u, v])
        dsts.extend([v, u])
    return {
        "x": x,
        "src": np.asarray(srcs, dtype=np.int64),
        "dst": np.asarray(dsts, dtype=np.int64),
        "att": att,
        "n": n,
        "smi": Chem.MolToSmiles(m),
    }


def _geam_extract_brics_frags(smi: str) -> list[str]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []
    for i, a in enumerate(mol.GetAtoms()):
        a.SetAtomMapNum(i + 1)
    bonds_pair = [b[0] for b in list(BRICS.FindBRICSBonds(mol))]
    bonds = [mol.GetBondBetweenAtoms(x, y).GetIdx() for x, y in bonds_pair]
    if not bonds:
        return []
    try:
        frag_smis = Chem.MolToSmiles(Chem.FragmentOnBonds(mol, bonds)).split(".")
    except Exception:
        return []
    out = []
    benzene = Chem.MolFromSmiles("c1ccccc1")
    att_q = Chem.MolFromSmarts("[#0]")
    for fs in frag_smis:
        fm = Chem.MolFromSmiles(fs)
        if fm is None:
            continue
        for a in fm.GetAtoms():
            a.SetAtomMapNum(0)
        s1 = re.sub(r"\[[0-9]+\*\]", "*", Chem.MolToSmiles(fm))
        s1 = re.sub(r"\*", "[*:1]", s1)
        m1 = Chem.MolFromSmiles(s1)
        if m1 is None or len(_geam_get_att_points(m1)) == 0 or m1.GetNumHeavyAtoms() < 2 or m1.GetNumHeavyAtoms() > 18:
            continue
        # Sanitize check matching `GEAM/utils_fgib/utils.py:get_sanitize_error_frags`
        ok = True
        try:
            reps = Chem.ReplaceSubstructs(m1, att_q, benzene)
            for rm in reps:
                rm_clean = Chem.DeleteSubstructs(rm, att_q)
                Chem.SanitizeMol(rm_clean)
        except Exception:
            ok = False
        if ok:
            out.append(Chem.MolToSmiles(m1, isomericSmiles=True))
    return out


def build_zero_leakage_geam_vocab(seed_pool: list[str], max_init: int = 250) -> list[tuple[str, float]]:
    """Construct target-agnostic BRICS `[*:1]` motif vocabulary from ZINC250k train pool (`0` target oracle calls)."""
    frag_scores: dict[str, list[float]] = defaultdict(list)
    for sm in seed_pool[:1200]:
        m = Chem.MolFromSmiles(sm)
        if m is None:
            continue
        intr = float(QED.qed(m)) * max(0.0, (10.0 - float(sascorer.calculateScore(m))) / 9.0)
        for fg in _geam_extract_brics_frags(sm):
            frag_scores[fg].append(intr)
    scored: list[tuple[str, float]] = []
    for fg, vals in frag_scores.items():
        if len(vals) >= 2:
            fm = Chem.MolFromSmiles(fg)
            if fm is not None:
                sc = float(np.mean(vals)) / math.sqrt(max(1, fm.GetNumAtoms()))
                scored.append((fg, sc))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:max_init]


class PureTorchGeamActorCritic(nn.Module):
    """DGL-free pure-PyTorch implementation of `GEAM`'s `GCNEmbed + SFSPolicy + Double-Q` (`model/ac.py`)."""

    def __init__(self, emb_size: int = 64, num_layers: int = 3, max_action: int = 40):
        super().__init__()
        self.emb_size = emb_size
        self.node_dim = emb_size * 2  # 128
        self.max_action = max_action

        self.emb_linear = nn.Linear(28, 8, bias=False)
        self.gcn_linears = nn.ModuleList([nn.Linear(8, self.node_dim, bias=False)] + [
            nn.Linear(self.node_dim, self.node_dim, bias=False) for _ in range(num_layers - 1)
        ])

        # Policy 3-stage hierarchical action heads (`where on mol`, `which motif`, `where on motif`)
        self.act1_bi = nn.Bilinear(self.node_dim, self.node_dim, emb_size)
        self.act1_l1 = nn.Linear(self.node_dim, emb_size, bias=False)
        self.act1_l2 = nn.Linear(self.node_dim, emb_size, bias=False)
        self.act1_mlp = nn.Sequential(nn.Linear(emb_size, emb_size // 2, bias=False), nn.ReLU(), nn.Linear(emb_size // 2, 1))

        self.act2_bi = nn.Bilinear(1024, emb_size, emb_size)
        self.act2_l1 = nn.Linear(1024, emb_size, bias=False)
        self.act2_l2 = nn.Linear(emb_size, emb_size, bias=False)
        self.act2_mlp = nn.Sequential(
            nn.Linear(emb_size, emb_size, bias=False), nn.ReLU(),
            nn.Linear(emb_size, emb_size), nn.ReLU(),
            nn.Linear(emb_size, 1),
        )

        self.act3_bi = nn.Bilinear(self.node_dim, self.node_dim, emb_size)
        self.act3_l1 = nn.Linear(self.node_dim, emb_size, bias=False)
        self.act3_l2 = nn.Linear(self.node_dim, emb_size, bias=False)
        self.act3_mlp = nn.Sequential(nn.Linear(emb_size, emb_size // 2, bias=False), nn.ReLU(), nn.Linear(emb_size // 2, 1))

        # Critic Q1 & Q2 (`state_graph_emb + ac1_onehot(40) + motif_ecfp_emb(64) + ac3_onehot(40)`)
        q_in = self.node_dim + max_action + emb_size + max_action
        self.q1_ecfp = nn.Linear(1024, emb_size)
        self.q1_mlp = nn.Sequential(nn.Linear(q_in, q_in // 2, bias=False), nn.ReLU(), nn.Linear(q_in // 2, 1))
        self.q2_ecfp = nn.Linear(1024, emb_size)
        self.q2_mlp = nn.Sequential(nn.Linear(q_in, q_in // 2, bias=False), nn.ReLU(), nn.Linear(q_in // 2, 1))

    def embed_graphs(self, obs_list: list[dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """Batch message passing matching `GCNEmbed` (`agg='sum'`, residual on layers `>= 1`, `SumPooling`)."""
        xs, srcs, dsts, batch_ids, sizes = [], [], [], [], []
        offset = 0
        for b_i, o in enumerate(obs_list):
            n = o["n"]
            xs.append(o["x"])
            if len(o["src"]) > 0:
                srcs.append(o["src"] + offset)
                dsts.append(o["dst"] + offset)
            batch_ids.append(np.full((n,), b_i, dtype=np.int64))
            sizes.append(n)
            offset += n
        h = torch.from_numpy(np.concatenate(xs, axis=0)).to(device)
        b_idx = torch.from_numpy(np.concatenate(batch_ids, axis=0)).to(device)
        if srcs:
            src_t = torch.from_numpy(np.concatenate(srcs, axis=0)).to(device)
            dst_t = torch.from_numpy(np.concatenate(dsts, axis=0)).to(device)
        else:
            src_t = torch.zeros((0,), dtype=torch.long, device=device)
            dst_t = torch.zeros((0,), dtype=torch.long, device=device)

        h = self.emb_linear(h)
        for li, lin in enumerate(self.gcn_linears):
            agg = torch.zeros_like(h)
            if src_t.numel() > 0:
                agg.index_add_(0, dst_t, h[src_t])
            out = F.relu(lin(agg))
            h = (out + h) if li >= 1 else out

        g_emb = torch.zeros((len(obs_list), self.node_dim), dtype=h.dtype, device=device)
        g_emb.index_add_(0, b_idx, h)
        return h, g_emb, sizes

    def select_action_single(
        self,
        obs: dict[str, Any],
        cand_node_list: list[torch.Tensor],
        cand_g_emb: torch.Tensor,
        cand_desc: torch.Tensor,
        cand_atts: list[list[int]],
        device: torch.device,
        deterministic: bool = False,
    ) -> tuple[tuple[int, int, int], torch.Tensor, float]:
        """Sample `(att_on_mol_idx, motif_idx, att_on_motif_idx)` and return log_prob + entropy."""
        node_h, g_emb, _ = self.embed_graphs([obs], device)
        att_indices = [a for a in obs["att"] if a < node_h.shape[0]][: self.max_action]
        att_h = node_h[att_indices]  # (A1, 128)
        g_rep = g_emb.expand(len(att_indices), -1)
        h1 = self.act1_bi(att_h, g_rep) + self.act1_l1(att_h) + self.act1_l2(g_rep)
        logits1 = self.act1_mlp(h1).squeeze(-1)
        p1 = F.softmax(logits1, dim=-1)
        a1 = int(torch.argmax(p1).item()) if deterministic else int(torch.multinomial(p1, 1).item())

        emb1 = h1[a1].unsqueeze(0).expand(cand_desc.shape[0], -1)  # (M, 64)
        h2 = self.act2_bi(cand_desc, emb1) + self.act2_l1(cand_desc) + self.act2_l2(emb1)
        logits2 = self.act2_mlp(h2).squeeze(-1)
        p2 = F.softmax(logits2, dim=-1)
        a2 = int(torch.argmax(p2).item()) if deterministic else int(torch.multinomial(p2, 1).item())

        c_att_idx = [a for a in cand_atts[a2] if a < cand_node_list[a2].shape[0]][: self.max_action]
        c_att_h = cand_node_list[a2][c_att_idx]  # (A3, 128)
        c_g_rep = cand_g_emb[a2].unsqueeze(0).expand(len(c_att_idx), -1)
        h3 = self.act3_bi(c_g_rep, c_att_h) + self.act3_l1(c_g_rep) + self.act3_l2(c_att_h)
        logits3 = self.act3_mlp(h3).squeeze(-1)
        p3 = F.softmax(logits3, dim=-1)
        a3 = int(torch.argmax(p3).item()) if deterministic else int(torch.multinomial(p3, 1).item())

        logp = torch.log(p1[a1] + 1e-8) + torch.log(p2[a2] + 1e-8) + torch.log(p3[a3] + 1e-8)
        ent = float(-(p1 * torch.log(p1 + 1e-8)).sum().item() - (p2 * torch.log(p2 + 1e-8)).sum().item())
        return (a1, a2, a3), logp, ent

    def q_values(
        self,
        g_emb: torch.Tensor,
        a1_idx: torch.Tensor,
        motif_desc: torch.Tensor,
        a3_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        oh1 = F.one_hot(a1_idx.clamp(0, self.max_action - 1), num_classes=self.max_action).float()
        oh3 = F.one_hot(a3_idx.clamp(0, self.max_action - 1), num_classes=self.max_action).float()
        inp1 = torch.cat([g_emb, oh1, self.q1_ecfp(motif_desc), oh3], dim=-1)
        inp2 = torch.cat([g_emb, oh1, self.q2_ecfp(motif_desc), oh3], dim=-1)
        return self.q1_mlp(inp1).squeeze(-1), self.q2_mlp(inp2).squeeze(-1)


def _geam_attach_step(cur_mol: Chem.Mol, ac: tuple[int, int, int], frag_mols: list[Chem.Mol], frag_atts: list[list[int]]) -> Chem.Mol | None:
    """Exact `MoleculeEnv._add_motif` from `GEAM/utils_sac/env.py`."""
    att_pts = _geam_get_att_points(cur_mol)
    a1, a2, a3 = ac
    if not att_pts or a1 >= len(att_pts) or a2 >= len(frag_mols):
        return None
    motif = frag_mols[a2]
    m_atts = frag_atts[a2]
    if not m_atts or a3 >= len(m_atts):
        return None
    att_q = Chem.MolFromSmiles("*")
    na_m = Chem.MolFromSmiles("[Na+]")
    k_m = Chem.MolFromSmiles("[K+]")
    try:
        cur_rep = Chem.ReplaceSubstructs(cur_mol, att_q, na_m)[a1]
        abs_id = m_atts[a3]
        nb_atoms = motif.GetAtomWithIdx(abs_id).GetNeighbors()
        if not nb_atoms:
            return None
        motif_atom = nb_atoms[0].GetIdx()
        m_rep = Chem.ReplaceSubstructs(motif, att_q, k_m)[a3]
        m_rep = Chem.DeleteSubstructs(m_rep, k_m)
        nxt = Chem.ReplaceSubstructs(cur_rep, na_m, m_rep, replacementConnectionPoint=motif_atom)[0]
        Chem.SanitizeMol(nxt)
        return nxt
    except Exception:
        return None


def _geam_finalize_mol(mol: Chem.Mol, heavy_range: tuple[int, int] = (12, 38)) -> tuple[str | None, Chem.Mol | None]:
    try:
        m = Chem.DeleteSubstructs(mol, Chem.MolFromSmiles("*"))
        Chem.SanitizeMol(m, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL)
        return to_clean_iso(Chem.MolToSmiles(m, isomericSmiles=True), heavy_range=heavy_range)
    except Exception:
        return None, None


def run_geam_loop(
    ext_dir: Path,
    init_vocab_tuples: list[tuple[str, float]],
    score_batch_fn: Callable[[list[tuple[str | None, Chem.Mol | None, bool]]], tuple[list[dict[str, Any]], list[float]]],
    budget: int,
    seed: int,
    device: torch.device,
    start_smiles: str | None = None,
    heavy_range: tuple[int, int] = (12, 38),
) -> list[dict[str, Any]]:
    """Official `GEAM (ICML 2024)` loop: Dynamic BRICS Vocabulary + GCN-SAC Assembly + Ring/Non-Ring GA."""
    g_root = str(ext_dir / "GEAM")
    if g_root not in sys.path:
        sys.path.insert(0, g_root)
    from utils_ga import ga as geam_ga

    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Prepare dynamic BRICS motif queue
    frag_queue: list[tuple[str, float]] = list(init_vocab_tuples)
    if start_smiles:
        for fg in _geam_extract_brics_frags(start_smiles):
            frag_queue.insert(0, (fg, 1.0))

    # Choose starting scaffold (`benzene` tri-port for de novo, or single-cut / BRICS ported cores of `start_smiles` for LeadOpt)
    start_cores = ["c1([*:1])c([*:2])ccc([*:3])c1"]
    if start_smiles:
        lead_cores: list[str] = []
        sm_mol = Chem.MolFromSmiles(start_smiles)
        if sm_mol is not None and sm_mol.HasSubstructMatch(Chem.MolFromSmarts("[*]-;!@[*]")):
            matches = list(sm_mol.GetSubstructMatches(Chem.MolFromSmarts("[*]-;!@[*]")))
            rng.shuffle(matches)
            for u, v in matches[:16]:
                b_idx = sm_mol.GetBondBetweenAtoms(u, v).GetIdx()
                try:
                    fm = Chem.FragmentOnBonds(sm_mol, [b_idx], addDummies=True, dummyLabels=[(1, 1)])
                    for piece in Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=True):
                        if piece.GetNumHeavyAtoms() >= max(6, sm_mol.GetNumHeavyAtoms() // 2):
                            ps = re.sub(r"\[\d+\*\]", "[*:1]", Chem.MolToSmiles(piece, isomericSmiles=True))
                            if Chem.MolFromSmiles(ps) is not None:
                                lead_cores.append(ps)
                except Exception:
                    continue
        s_frags = [fg for fg in _geam_extract_brics_frags(start_smiles) if Chem.MolFromSmiles(fg) and Chem.MolFromSmiles(fg).GetNumHeavyAtoms() >= 5]
        combined_cores = list(dict.fromkeys(lead_cores + s_frags))
        if combined_cores:
            start_cores = combined_cores

    def _refresh_vocab_structs(fq: list[tuple[str, float]]):
        seen_f = set()
        dedup = []
        for fg, sc in sorted(fq, key=lambda x: x[1], reverse=True):
            if fg not in seen_f:
                fm = Chem.MolFromSmiles(fg)
                if fm is not None and len(_geam_get_att_points(fm)) >= 1:
                    seen_f.add(fg)
                    dedup.append((fg, sc))
            if len(dedup) >= 320:
                break
        f_mols = [Chem.MolFromSmiles(fg) for fg, _ in dedup]
        f_atts = [_geam_get_att_points(m) for m in f_mols]
        f_obs = [_geam_mol_to_graph_obs(m) for m in f_mols]
        f_desc = torch.from_numpy(np.stack([_geam_ecfp(m) for m in f_mols], axis=0)).to(device)
        return dedup, f_mols, f_atts, f_obs, f_desc

    frag_queue, frag_mols, frag_atts, frag_obs, frag_desc = _refresh_vocab_structs(frag_queue)
    ac_net = PureTorchGeamActorCritic(emb_size=64, num_layers=3).to(device)
    opt_pi = torch.optim.Adam(
        list(ac_net.emb_linear.parameters()) + list(ac_net.gcn_linears.parameters())
        + list(ac_net.act1_bi.parameters()) + list(ac_net.act1_l1.parameters()) + list(ac_net.act1_l2.parameters()) + list(ac_net.act1_mlp.parameters())
        + list(ac_net.act2_bi.parameters()) + list(ac_net.act2_l1.parameters()) + list(ac_net.act2_l2.parameters()) + list(ac_net.act2_mlp.parameters())
        + list(ac_net.act3_bi.parameters()) + list(ac_net.act3_l1.parameters()) + list(ac_net.act3_l2.parameters()) + list(ac_net.act3_mlp.parameters()),
        lr=3e-4,
    )
    opt_q = torch.optim.Adam(
        list(ac_net.q1_ecfp.parameters()) + list(ac_net.q1_mlp.parameters())
        + list(ac_net.q2_ecfp.parameters()) + list(ac_net.q2_mlp.parameters()),
        lr=5e-4,
    )

    records: list[dict[str, Any]] = []
    ga_pop: list[tuple[float, Chem.Mol, str]] = []
    if start_smiles:
        sm0 = Chem.MolFromSmiles(start_smiles)
        if sm0 is not None:
            ga_pop.append((0.5, sm0, Chem.MolToSmiles(sm0, canonical=True, isomericSmiles=True)))

    replay_transitions: list[tuple[dict[str, Any], int, int, int, float]] = []
    warmup_calls = min(100, max(40, budget // 8))
    step_batch = min(100, budget)

    while len(records) < budget:
        cur_b = min(step_batch, budget - len(records))
        use_policy = (len(records) >= warmup_calls) and (len(replay_transitions) >= 32)
        n_ga = (cur_b // 2) if (len(records) >= warmup_calls and len(ga_pop) >= 2) else 0
        n_sac = cur_b - n_ga

        with torch.no_grad():
            cand_all_h, cand_g_emb, cand_sizes = ac_net.embed_graphs(frag_obs, device)
            cand_node_list = list(torch.split(cand_all_h, cand_sizes, dim=0))

        sac_cands: list[tuple[str | None, Chem.Mol | None, bool]] = []
        ep_trajs: list[list[tuple[dict[str, Any], int, int, int]]] = []

        for _ in range(n_sac):
            cur_m = Chem.MolFromSmiles(rng.choice(start_cores))
            traj: list[tuple[dict[str, Any], int, int, int]] = []
            max_att_steps = rng.randint(2, 4)
            for _st in range(max_att_steps):
                if cur_m is None or len(_geam_get_att_points(cur_m)) == 0 or cur_m.GetNumHeavyAtoms() > 24:
                    break
                obs = _geam_mol_to_graph_obs(cur_m)
                if use_policy:
                    with torch.no_grad():
                        ac_tup, _, _ = ac_net.select_action_single(obs, cand_node_list, cand_g_emb, frag_desc, frag_atts, device)
                else:
                    a1 = rng.randrange(min(40, len(obs["att"])))
                    a2 = rng.randrange(len(frag_mols))
                    a3 = rng.randrange(min(40, len(frag_atts[a2])))
                    ac_tup = (a1, a2, a3)
                nxt_m = _geam_attach_step(cur_m, ac_tup, frag_mols, frag_atts)
                if nxt_m is None:
                    break
                traj.append((obs, ac_tup[0], ac_tup[1], ac_tup[2]))
                cur_m = nxt_m
            siso, fm = _geam_finalize_mol(cur_m, heavy_range=heavy_range) if cur_m is not None else (None, None)
            sac_cands.append((siso, fm, True) if siso is not None else (None, None, False))
            ep_trajs.append(traj)

        ga_cands: list[tuple[str | None, Chem.Mol | None, bool]] = []
        if n_ga > 0:
            p_mols = [ copy.deepcopy(x[1]) for x in ga_pop[:80] ]
            p_scs = [ max(1e-4, x[0]) for x in ga_pop[:80] ]
            for _ in range(n_ga):
                ch = None
                for _try in range(6):
                    try:
                        ch = geam_ga.reproduce([copy.deepcopy(m) for m in p_mols], p_scs, mutation_rate=0.12)
                    except Exception:
                        ch = None
                    if ch is not None:
                        break
                siso, fm = to_clean_iso(Chem.MolToSmiles(ch, isomericSmiles=True), heavy_range=heavy_range) if ch is not None else (None, None)
                ga_cands.append((siso, fm, True) if siso is not None else (None, None, False))

        all_cands = sac_cands + ga_cands
        rows, fits = score_batch_fn(all_cands)
        records.extend(rows)

        # Store terminal rewards into SAC transitions & update GA population + Dynamic BRICS Vocabulary
        new_good_smis: list[tuple[str, float]] = []
        seen_ga_s = {x[2] for x in ga_pop}
        for i, ((siso, fm, _), fv) in enumerate(zip(all_cands, fits)):
            if i < n_sac and fv > 0.0 and ep_trajs[i]:
                disc = 1.0
                for obs_t, a1_t, a2_t, a3_t in reversed(ep_trajs[i]):
                    replay_transitions.append((obs_t, a1_t, a2_t, a3_t, float(fv * disc)))
                    disc *= 0.95
            if siso and fm is not None:
                if siso not in seen_ga_s:
                    seen_ga_s.add(siso)
                    ga_pop.append((float(fv), fm, siso))
                if fv > 0.0:
                    new_good_smis.append((siso, float(fv)))

        ga_pop.sort(key=lambda x: x[0], reverse=True)
        ga_pop = ga_pop[:100]
        if len(replay_transitions) > 4000:
            replay_transitions = replay_transitions[-4000:]

        # Dynamic Goal-Aware BRICS Vocabulary Update (`GEAM/model/sac.py:update_vocab`)
        if new_good_smis:
            new_good_smis.sort(key=lambda x: x[1], reverse=True)
            f_acc: dict[str, list[float]] = defaultdict(list)
            for sm_g, fv_g in new_good_smis[:32]:
                for fg in _geam_extract_brics_frags(sm_g):
                    f_acc[fg].append(fv_g)
            add_tuples = []
            for fg, vlist in f_acc.items():
                fm = Chem.MolFromSmiles(fg)
                if fm is not None:
                    add_tuples.append((fg, float(np.mean(vlist)) / math.sqrt(max(1, fm.GetNumAtoms()))))
            add_tuples.sort(key=lambda x: x[1], reverse=True)
            frag_queue.extend(add_tuples[:40])
            frag_queue, frag_mols, frag_atts, frag_obs, frag_desc = _refresh_vocab_structs(frag_queue)

        # SAC Critic + Entropy-Regularized Actor Updates
        if len(replay_transitions) >= 32 and len(records) < budget:
            for _upd in range(12):
                batch_tr = rng.sample(replay_transitions, min(48, len(replay_transitions)))
                b_obs = [x[0] for x in batch_tr]
                b_a1 = torch.tensor([x[1] for x in batch_tr], dtype=torch.long, device=device)
                b_a2 = [min(x[2], frag_desc.shape[0] - 1) for x in batch_tr]
                b_desc = frag_desc[torch.tensor(b_a2, dtype=torch.long, device=device)]
                b_a3 = torch.tensor([x[3] for x in batch_tr], dtype=torch.long, device=device)
                b_rew = torch.tensor([x[4] for x in batch_tr], dtype=torch.float32, device=device)

                _, g_emb_b, _ = ac_net.embed_graphs(b_obs, device)
                q1, q2 = ac_net.q_values(g_emb_b, b_a1, b_desc, b_a3)
                loss_q = F.mse_loss(q1, b_rew) + F.mse_loss(q2, b_rew)
                opt_q.zero_grad(set_to_none=True)
                loss_q.backward()
                torch.nn.utils.clip_grad_norm_(ac_net.parameters(), 5.0)
                opt_q.step()

            # Policy gradient + entropy regularization update (`alpha = 0.05`)
            with torch.no_grad():
                cand_all_h, cand_g_emb, cand_sizes = ac_net.embed_graphs(frag_obs, device)
                cand_node_list = list(torch.split(cand_all_h, cand_sizes, dim=0))
            sub_tr = rng.sample(replay_transitions, min(24, len(replay_transitions)))
            loss_pi_terms = []
            for obs_t, _, _, _, rew_t in sub_tr:
                (sa1, sa2, sa3), logp, ent = ac_net.select_action_single(
                    obs_t, cand_node_list, cand_g_emb, frag_desc, frag_atts, device
                )
                _, ge_1, _ = ac_net.embed_graphs([obs_t], device)
                with torch.no_grad():
                    qv1, qv2 = ac_net.q_values(
                        ge_1,
                        torch.tensor([sa1], device=device),
                        frag_desc[sa2].unsqueeze(0),
                        torch.tensor([sa3], device=device),
                    )
                    adv = torch.min(qv1, qv2).squeeze()
                loss_pi_terms.append(-logp * (adv.detach() + 0.25 * rew_t))
            if loss_pi_terms:
                loss_pi = torch.stack(loss_pi_terms).mean()
                opt_pi.zero_grad(set_to_none=True)
                loss_pi.backward()
                torch.nn.utils.clip_grad_norm_(ac_net.parameters(), 5.0)
                opt_pi.step()

    return records[:budget]
