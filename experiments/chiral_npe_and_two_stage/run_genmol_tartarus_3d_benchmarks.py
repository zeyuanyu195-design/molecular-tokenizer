"""Unified, Code-Verified 3D Protein-Ligand Docking Benchmark Suite (`GenMol ICML 2025` + `Tartarus NeurIPS 2023`):

Runs all 5 models (`B2-Base 15.4M`, `B2-XL 86.9M`, `NV-GenMol-v2 89.0M`, `GraphGA`, `REINVENT 4`)
under strict oracle call budgets across 3 random seeds `[101, 202, 303]`:

1. `genmol_lead` — Official `GenMol (ICML 2025, Section 5.4, Table 4)` Goal-Directed Lead Optimization:
   - 5 targets (`parp1, fa7, 5ht1b, braf, jak2`) x 3 active seed ligands (`actives.csv` idx `0, 1, 2`)
     x 2 Tanimoto similarity thresholds (`delta in {0.4, 0.6}`) = 30 official tasks.
   - Budget: strictly `1,000` calls per `(task, seed)` (`10 iterations x 100 generations`).
   - Official success criteria (`GenMol/scripts/exps/lead/eval.py`):
     `DS > DS_seed`, `QED >= 0.6`, `SA <= 4.0` (`(10 - SA)/9 >= 6/9`), `SIM(ECFP4-2048) >= delta`.

2. `genmol_hit` — Official `GenMol / MOOD (ICML 2023) / GEAM (ICLR 2024)` 5-Target De Novo Hit Generation:
   - 5 targets (`parp1, fa7, 5ht1b, braf, jak2`) with official bundled `qvina02` (`exhaustiveness=1, num_modes=10`).
   - Budget: strictly `3,000` calls per `(target, seed)` (`0` uncounted warm-start oracle calls).
   - Official reward: `TOTAL = (clip(DS, 0, 20) / 20) * QED * ((10 - SA) / 9)`.
   - Official metrics (`GEAM/eval.py`): `ZINC250k` Novelty (`SIM_ECFP4_1024 < 0.4`), `Novel Hit Ratio (%)`
     (`DS > {10.0, 8.5, 8.7845, 10.3, 9.1}`, `QED > 0.5`, `SA < 5.0`), `Novel Top-5% DS`, `#Circles`,
     plus strict `QED >= 0.5 & SA <= 4.0` `Strict Novel Hit Ratio (%)` and `Unique Murcko Scaffolds`.

3. `tartarus` — Official `Tartarus (NeurIPS 2023 Datasets & Benchmarks)` 3-Target Protein-Ligand Design:
   - 3 targets (`1syh`, `4lde`, `6y2f`) with official `Tartarus/tartarus/data/qvina` (`exhaustiveness=10`).
   - Enforces ALL 17 official `tartarus/filter_.py` medicinal chemistry & reactive-substructure filters
     plus OpenBabel UFF 3D forcefield energy checks (`< 10,000 kcal/mol`) before and after docking.
   - Budget: strictly `1,000` calls per `(target, seed)` (`0` uncounted warm-start oracle calls).

Execution Order:
- Outer loop iterates over `seeds` (`[101, 202, 303]`) and atomically checkpoints JSON after EVERY single run,
  guaranteeing full 1-seed coverage across all assigned suites/targets/models within ~2 hours and full 3-seed
  completion overnight.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import pickle
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, QED

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from batched_inference import batched_plusplus_decode, batched_sample_fragment_sets  # noqa: E402
from codec_ported_safe import encode_with_merge_tree_backoff, segment_molecule_with_merge_tree  # noqa: E402
from docking_oracles_3d import (  # noqa: E402
    GENMOL_HIT_THRESHOLDS,
    GENMOL_TARGETS,
    TARTARUS_TARGETS,
    ParallelGenMolDocker,
    ParallelTartarusDocker,
    Zinc250kNoveltyAndCirclesEvaluator,
    murcko_scaf,
    summarize_genmol_hit_run,
)
from extended_3d_baselines import (  # noqa: E402
    SafeGPT3DBundle,
    build_zero_leakage_geam_vocab,
    run_geam_loop,
    run_janus_loop,
    run_lstm_hc_loop,
    sample_genmol_aligned_round,
)
from models import (  # noqa: E402
    MODEL_PRESETS,
    MaskedSetDiffusion,
    PortPointerAssembler,
    extract_template_port_metadata,
    get_amp_dtype,
    precompute_vocab_port_vectors,
)
from oracles_and_mining import sascorer  # noqa: E402


# ==============================================================================
# 1. Minimal Clean `REINVENT 4` Multi-GRU (`Prior.ckpt` 1-to-1 State Dict)
# ==============================================================================

class ReinventVocab:
    def __init__(self, voc_path: Path, max_length: int = 140):
        self.special_tokens = ["EOS", "GO"]
        chars = sorted(set(voc_path.read_text(encoding="utf-8").split()))
        self.chars = chars + self.special_tokens
        self.vocab_size = len(self.chars)
        self.vocab = {c: i for i, c in enumerate(self.chars)}
        self.reversed_vocab = {i: c for i, c in enumerate(self.chars)}
        self.max_length = max_length

    def tokenize(self, smi: str) -> list[str] | None:
        import re as _re
        s = smi.replace("Cl", "L").replace("Br", "R")
        parts = _re.split(r"(\[[^\[\]]{1,6}\])", s)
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
        return np.asarray([self.vocab[t] for t in toks], dtype=np.int64)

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


# ==============================================================================
# 2. Model Context Holders (`B2`, `NV-GenMol-v2`, `REINVENT 4`, `GraphGA`)
# ==============================================================================

class B2Bundle:
    def __init__(
        self,
        label: str,
        m1: MaskedSetDiffusion,
        m2: PortPointerAssembler,
        vocab_json: list[dict[str, Any]],
        meta: list[dict[str, Any]],
        bk_counts: np.ndarray,
        tot_ports: np.ndarray,
        rings_set: set[str],
        merge_freqs: dict[str, int],
        emp_lens: list[int],
        device: torch.device,
        amp_enabled: bool,
        amp_dtype: torch.dtype,
    ):
        self.label = label
        self.m1 = m1
        self.m2 = m2
        self.meta = meta
        self.bk_counts = bk_counts
        self.tot_ports = tot_ports
        self.rings_set = rings_set
        self.merge_freqs = merge_freqs
        self.emp_lens = emp_lens
        self.device = device
        self.amp_enabled = amp_enabled
        self.amp_dtype = amp_dtype
        self.tsmi_nh_to_tid = {(x["template_smiles"], int(x["n_heavy_atoms"])): idx for idx, x in enumerate(vocab_json)}
        self.tsmi_only_to_tid = {x["template_smiles"]: idx for idx, x in enumerate(vocab_json)}
        self.allowed_vocab = set(self.tsmi_only_to_tid.keys())

    def encode_smiles(self, smi: str) -> list[int]:
        from rdkit.Chem.MolStandardize import rdMolStandardize

        cand_smis = [smi]
        m0 = Chem.MolFromSmiles(smi)
        if m0 is not None and Chem.GetFormalCharge(m0) != 0:
            try:
                mu = rdMolStandardize.Uncharger().uncharge(m0)
                su = Chem.MolToSmiles(mu, isomericSmiles=True, canonical=True)
                cand_smis = [su, smi]
            except Exception:
                pass

        best_partial: list[int] = []
        for s_try in cand_smis:
            seg = segment_molecule_with_merge_tree(s_try, self.rings_set, self.merge_freqs)
            if seg is None:
                continue
            mol, top_groups, tree, _c_iso, _c_2d = seg
            frecs, _pairs, _bsteps, covered = encode_with_merge_tree_backoff(mol, top_groups, tree, self.allowed_vocab)
            tids = []
            for tsmi, _bo, nh in frecs:
                tid = self.tsmi_nh_to_tid.get((tsmi, int(nh)), self.tsmi_only_to_tid.get(tsmi))
                if tid is not None:
                    tids.append(int(tid))
            if covered and tids:
                return tids
            if len(tids) > len(best_partial):
                best_partial = tids
        return best_partial

    def sample_and_decode(
        self,
        specs: list[tuple[int, list[int]]],
        rng: random.Random,
        temp_m1: float = 0.85,
        temp_m2: float = 0.16,
    ) -> tuple[list[tuple[str | None, Chem.Mol | None, bool]], list[list[int]]]:
        bags = batched_sample_fragment_sets(
            model1=self.m1, specs=specs, bk_counts=self.bk_counts, tot_ports=self.tot_ports,
            rng=rng, device=self.device, temperature=temp_m1,
            amp_enabled=self.amp_enabled, amp_dtype=self.amp_dtype,
        )
        vi = [i for i, bg in enumerate(bags) if bg is not None]
        sfs = batched_plusplus_decode(
            model2=self.m2, bags=[bags[i] for i in vi], meta=self.meta,
            rng=rng, device=self.device, temperature=temp_m2,
            amp_enabled=self.amp_enabled, amp_dtype=self.amp_dtype,
        )
        mp_sf = dict(zip(vi, sfs))
        out_mols: list[tuple[str | None, Chem.Mol | None, bool]] = []
        out_bags: list[list[int]] = []
        for i in range(len(specs)):
            sf_str = mp_sf.get(i)
            m = Chem.MolFromSmiles(sf_str) if sf_str else None
            if m is not None:
                siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                if "." not in siso:
                    out_mols.append((siso, m, True))
                else:
                    out_mols.append((None, None, False))
            else:
                out_mols.append((None, None, False))
            out_bags.append(bags[i] or list(specs[i][1]))
        return out_mols, out_bags


class GenMolV2Bundle:
    """Official `NV-GenMol-v2` with GPU-batched `de_novo` and official `attach + mask_modification`."""

    def __init__(self, ext_dir: Path, device: torch.device):
        import safe as sf
        from genmol.sampler import Sampler
        from genmol.utils.bracket_safe_converter import BracketSAFEConverter, bracketsafe2safe
        from genmol.utils.utils_chem import cut as genmol_cut, safe_to_smiles

        self.sf = sf
        self.BracketSAFEConverter = BracketSAFEConverter
        self.bracketsafe2safe = bracketsafe2safe
        self.genmol_cut = genmol_cut
        self.safe_to_smiles = safe_to_smiles
        self.device = device

        self.gm = Sampler(str(ext_dir / "genmol_ckpt" / "model_v2.ckpt"))
        self.gm.model = self.gm.model.to(device)
        self.gm.model.backbone.eval()
        self.gm.mdlm.to_device(device)
        self.use_brk = bool(self.gm.model.config.training.get("use_bracket_safe"))
        with open(ext_dir / "GenMol" / "data" / "len.pk", "rb") as f:
            self.seq_len_list = pickle.load(f)
        self.rxn_attach = AllChem.ReactionFromSmarts("[*:1]-[1*].[1*]-[*:2]>>[*:1]-[*:2]")
        self.conv_slicer = (
            BracketSAFEConverter(slicer=self.gm.slicer, ignore_stereo=True)
            if self.use_brk
            else sf.SAFEConverter(slicer=self.gm.slicer, ignore_stereo=True)
        )
        self.conv_frag = (
            BracketSAFEConverter(ignore_stereo=True)
            if self.use_brk
            else sf.SAFEConverter(ignore_stereo=True)
        )

    def _decode_raw_safe(self, raw_s: str) -> tuple[str | None, Chem.Mol | None, bool]:
        if not raw_s or not raw_s.strip():
            return None, None, False
        s_conv = raw_s.strip()
        if self.use_brk:
            try:
                s_conv = self.bracketsafe2safe(s_conv)
            except Exception:
                return None, None, False
        # 1. Check strict single component without `fix`
        strict_ok = False
        try:
            raw_smi = self.sf.decode(s_conv, canonical=True, ignore_errors=True)
            if raw_smi and "." not in raw_smi:
                m0 = Chem.MolFromSmiles(raw_smi)
                if m0 is not None:
                    return Chem.MolToSmiles(m0, canonical=True, isomericSmiles=True), m0, True
        except Exception:
            pass
        # 2. Official GenMol `fix=True` + largest component (`lead/run.py` line 411)
        try:
            fixed = self.safe_to_smiles(s_conv, fix=True)
            if fixed:
                largest = sorted(fixed.split("."), key=len)[-1]
                m1 = Chem.MolFromSmiles(largest)
                if m1 is not None:
                    return Chem.MolToSmiles(m1, canonical=True, isomericSmiles=True), m1, strict_ok
        except Exception:
            pass
        return None, None, False

    @torch.no_grad()
    def _unmask_rows(
        self,
        token_rows: list[list[int]],
        seed_val: int,
        softmax_temp: float = 1.2,
        randomness: float = 2.0,
        batch_sz: int = 128,
    ) -> list[tuple[str | None, Chem.Mol | None, bool]]:
        torch.manual_seed(seed_val)
        pad_id = self.gm.pad_index
        max_pos = int(self.gm.model.config.model.max_position_embeddings)
        out: list[tuple[str | None, Chem.Mol | None, bool]] = []
        for st in range(0, len(token_rows), batch_sz):
            sub = [r[:max_pos] for r in token_rows[st:st + batch_sz]]
            max_l = max(len(r) for r in sub)
            x = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device=self.device)
            for b, r in enumerate(sub):
                x[b, :len(r)] = torch.tensor(r, dtype=torch.long, device=self.device)
            num_steps = max(self.gm.mdlm.get_num_steps_confidence(x), 2)
            attn_mask = x != pad_id
            for step_i in range(num_steps):
                with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda"), dtype=torch.bfloat16):
                    logits = self.gm.model(x, attn_mask)
                x = self.gm.mdlm.step_confidence(logits.float(), x, step_i, num_steps, softmax_temp, randomness)
            raw_strs = self.gm.model.tokenizer.batch_decode(x, skip_special_tokens=True)
            for rs in raw_strs:
                out.append(self._decode_raw_safe(rs))
        return out

    def sample_denovo(self, n: int, rng: random.Random, seed_val: int, softmax_temp: float = 1.2, randomness: float = 2.0) -> list[tuple[str | None, Chem.Mol | None, bool]]:
        bos_id = self.gm.model.bos_index
        eos_id = self.gm.model.eos_index
        mask_id = self.gm.model.mask_index
        max_pos = int(self.gm.model.config.model.max_position_embeddings)
        rows = []
        for _ in range(n):
            add_l = min(max_pos - 2, max(rng.choice(self.seq_len_list) - 2, 45))
            rows.append([bos_id] + [mask_id] * max(8, add_l) + [eos_id])
        return self._unmask_rows(rows, seed_val=seed_val, softmax_temp=softmax_temp, randomness=randomness)

    def attach_and_remask_batch(
        self,
        frag_pool: list[str],
        n: int,
        rng: random.Random,
        seed_val: int,
        min_len: int = 50,
        softmax_temp: float = 1.2,
        randomness: float = 2.0,
    ) -> list[tuple[str | None, Chem.Mol | None, bool]]:
        """GPU-batched exact implementation of official `GenMolOpt.generate()` (`attach` + `mask_modification`)."""
        bos_id = self.gm.model.bos_index
        eos_id = self.gm.model.eos_index
        mask_id = self.gm.model.mask_index
        dot_id = self.gm.dot_index
        max_pos = int(self.gm.model.config.model.max_position_embeddings)

        rows: list[list[int]] = []
        for _ in range(n):
            attached_smi = None
            if len(frag_pool) >= 2:
                for _try in range(25):
                    f1, f2 = rng.sample(frag_pool, 2)
                    try:
                        m1, m2 = Chem.MolFromSmiles(f1), Chem.MolFromSmiles(f2)
                        if m1 is None or m2 is None:
                            continue
                        prods = self.rxn_attach.RunReactants((m1, m2))
                        if prods:
                            pm = prods[rng.randrange(len(prods))][0]
                            Chem.SanitizeMol(pm)
                            attached_smi = Chem.MolToSmiles(pm)
                            if attached_smi:
                                break
                    except Exception:
                        continue
            elif len(frag_pool) == 1:
                try:
                    enc_f = self.conv_frag.encoder(frag_pool[0], allow_empty=True) + "."
                    t_ids = self.gm.model.tokenizer([enc_f], truncation=True, max_length=max_pos - 24)["input_ids"][0]
                    add_l = min(max_pos - len(t_ids), max(rng.choice(self.seq_len_list) - len(t_ids), 18))
                    rows.append(t_ids[:-1] + [mask_id] * max(6, add_l) + [t_ids[-1]])
                    continue
                except Exception:
                    pass

            if not attached_smi:
                add_l = min(max_pos - 2, max(rng.choice(self.seq_len_list) - 2, 45))
                rows.append([bos_id] + [mask_id] * max(8, add_l) + [eos_id])
                continue

            # Official `mask_modification(attached_smi, min_len=min_len)`
            row_built = None
            try:
                enc_s = self.conv_slicer.encoder(attached_smi, allow_empty=True)
                x_ids = self.gm.model.tokenizer([enc_s], truncation=True, max_length=max_pos)["input_ids"][0]
                if len(x_ids) >= min_len:
                    dots = [0] + [idx for idx, tid in enumerate(x_ids) if tid == dot_id] + [len(x_ids) - 1]
                    if len(dots) >= 2:
                        f_i = rng.randint(0, len(dots) - 2)
                        ms, me = dots[f_i] + 1, dots[f_i + 1]
                        n_ins = min(rng.randint(5, 15), max_pos - len(x_ids) + (me - ms))
                        n_ins = max(4, n_ins)
                        row_built = x_ids[:ms] + [mask_id] * n_ins + x_ids[me:]
            except Exception:
                row_built = None

            if row_built is None:
                # Official `addmask` -> `fragment_completion` superstructure attachment
                try:
                    pmol = Chem.MolFromSmiles(attached_smi)
                    cores = list(self.sf.utils.list_individual_attach_points(pmol, depth=3)) if pmol else []
                    if cores:
                        core_f = rng.choice(cores)
                        enc_c = self.conv_frag.encoder(core_f, allow_empty=True) + "."
                        t_ids = self.gm.model.tokenizer([enc_c], truncation=True, max_length=max_pos - 24)["input_ids"][0]
                        add_l = min(max_pos - len(t_ids), max(rng.choice(self.seq_len_list) - len(t_ids), 18))
                        row_built = t_ids[:-1] + [mask_id] * max(6, add_l) + [t_ids[-1]]
                except Exception:
                    row_built = None

            if row_built is None:
                add_l = min(max_pos - 2, max(rng.choice(self.seq_len_list) - 2, 45))
                row_built = [bos_id] + [mask_id] * max(8, add_l) + [eos_id]
            rows.append(row_built[:max_pos])

        return self._unmask_rows(rows, seed_val=seed_val, softmax_temp=softmax_temp, randomness=randomness)


# ==============================================================================
# 3. Suite 1B: Official `GenMol (ICML 2025, Section 5.4, Table 4)` Lead Optimization
# ==============================================================================

def _score_lead_batch(
    cands: list[tuple[str | None, Chem.Mol | None, bool]],
    docker: ParallelGenMolDocker,
    start_fp: Any,
    start_prop: float,
    sim_thr: float,
) -> list[dict[str, Any]]:
    """Evaluate `DS, QED, SA, SIM` for a batch of generated candidates.
    Calls `qvina02` on all candidates within `SIM >= sim_thr - 0.08 & QED >= 0.50 & SA <= 4.5`
    (a strict superset of `SIM >= sim_thr & QED >= 0.6 & SA <= 4.0`, so 100% of eligible lead molecules
    get exact 3D docking scores while avoiding wasted 3D calls on far-off random mutations).
    """
    pre_info: list[tuple[str | None, Chem.Mol | None, bool, float, float, float, bool]] = []
    to_dock_smis: list[str] = []
    for siso, m, is_strict in cands:
        if siso is None or m is None:
            pre_info.append((None, None, False, 0.0, 10.0, 0.0, False))
            continue
        qv = float(QED.qed(m))
        sv = float(sascorer.calculateScore(m))
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)
        sim = float(DataStructs.TanimotoSimilarity(start_fp, fp))
        need_dock = (sim >= max(0.15, sim_thr - 0.08)) and (qv >= 0.50) and (sv <= 4.5)
        if need_dock:
            to_dock_smis.append(siso)
        pre_info.append((siso, m, is_strict, qv, sv, sim, need_dock))

    dock_vals = docker.dock_batch(to_dock_smis) if to_dock_smis else []
    dock_iter = iter(dock_vals)

    out_rows: list[dict[str, Any]] = []
    for siso, m, is_strict, qv, sv, sim, need_dock in pre_info:
        if siso is None:
            out_rows.append({"valid": False, "strict_single": False, "smiles_iso": None, "ds": 0.0, "qed": 0.0, "sa": 10.0, "sim": 0.0, "is_lead": False, "fitness": 0.0})
            continue
        if need_dock:
            raw_v = float(next(dock_iter))
            ds = max(0.0, -raw_v) if raw_v < 90.0 else 0.0
        else:
            ds = 0.0
        sa_norm = (10.0 - sv) / 9.0
        is_lead = (ds > start_prop) and (qv >= 0.6) and (sa_norm >= 6.0 / 9.0 - 1e-9) and (sim >= sim_thr)
        pen = min(1.0, sim / max(1e-6, sim_thr)) * min(1.0, qv / 0.6) * min(1.0, max(0.0, sa_norm) / (6.0 / 9.0))
        if (qv >= 0.6) and (sa_norm >= 6.0 / 9.0 - 1e-9) and (sim >= sim_thr):
            fit = 0.50 + 0.50 * min(ds, 16.0) / 16.0
        else:
            fit = 0.45 * pen * (0.4 + 0.6 * min(ds, 16.0) / 16.0)
        out_rows.append({
            "valid": True,
            "strict_single": bool(is_strict),
            "smiles_iso": siso,
            "ds": round(ds, 4),
            "qed": round(qv, 4),
            "sa": round(sv, 4),
            "sim": round(sim, 4),
            "is_lead": bool(is_lead),
            "fitness": float(fit),
        })
    return out_rows


def _summarize_lead_records(records: list[dict[str, Any]], start_smiles_iso: str, start_prop: float, sim_thr: float, budget: int) -> dict[str, Any]:
    recs = records[:budget]
    n_strict = sum(1 for r in recs if r["strict_single"])
    n_valid = sum(1 for r in recs if r["valid"])
    uniq: dict[str, dict[str, Any]] = {}
    for r in recs:
        s = r["smiles_iso"]
        if s and s != start_smiles_iso and s not in uniq:
            uniq[s] = r
    leads = [
        r for r in uniq.values()
        if r["sim"] >= sim_thr and r["qed"] >= 0.6 and ((10.0 - r["sa"]) / 9.0) >= (6.0 / 9.0 - 1e-9) and r["ds"] > start_prop
    ]
    leads.sort(key=lambda z: z["ds"], reverse=True)
    if leads:
        best = leads[0]
        return {
            "succeeded": True,
            "best_ds": round(float(best["ds"]), 4),
            "best_vina_kcal": round(-float(best["ds"]), 4),
            "delta_ds_gain": round(float(best["ds"]) - start_prop, 4),
            "best_smiles": best["smiles_iso"],
            "best_qed": best["qed"],
            "best_sa": best["sa"],
            "best_sim": best["sim"],
            "num_valid_optimized_leads": len(leads),
            "uniqueness_rate": round(len(uniq) / float(max(1, budget)), 4),
            "valid_rate": round(n_valid / float(max(1, budget)), 4),
            "strict_single_rate": round(n_strict / float(max(1, budget)), 4),
        }
    return {
        "succeeded": False,
        "best_ds": None,
        "best_vina_kcal": None,
        "delta_ds_gain": 0.0,
        "best_smiles": None,
        "num_valid_optimized_leads": 0,
        "uniqueness_rate": round(len(uniq) / float(max(1, budget)), 4),
        "valid_rate": round(n_valid / float(max(1, budget)), 4),
        "strict_single_rate": round(n_strict / float(max(1, budget)), 4),
    }


def run_lead_opt_single(
    model_key: str,
    b2_map: dict[str, B2Bundle],
    gm_bundle: GenMolV2Bundle | None,
    sg_bundle: SafeGPT3DBundle | None,
    rv_ctx: tuple[ReinventVocab, dict[str, Any]] | None,
    ga_mods: tuple[Any, Any] | None,
    ext_dir: Path,
    geam_init_vocab: list[tuple[str, float]],
    device: torch.device,
    docker: ParallelGenMolDocker,
    start_smiles: str,
    start_prop: float,
    sim_thr: float,
    seed: int,
    budget: int = 1000,
) -> dict[str, Any]:
    t0 = time.time()
    start_mol = Chem.MolFromSmiles(start_smiles)
    start_iso = Chem.MolToSmiles(start_mol, canonical=True, isomericSmiles=True)
    start_fp = AllChem.GetMorganFingerprintAsBitVect(start_mol, 2, 2048)
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    records: list[dict[str, Any]] = []
    step_sz = min(100, budget)
    n_iters = math.ceil(budget / float(step_sz))

    if model_key in b2_map:
        b2 = b2_map[model_key]
        seed_bag = b2.encode_smiles(start_iso)
        if not seed_bag:
            seed_bag = [0, 1, 2]
        elites: list[tuple[float, list[int]]] = [(start_prop, seed_bag)]
        keep_lo = 0.55 if sim_thr >= 0.55 else 0.40
        keep_hi = 0.82 if sim_thr >= 0.55 else 0.72
        for it in range(n_iters):
            cur_n = min(step_sz, budget - len(records))
            if cur_n <= 0:
                break
            specs = []
            for _ in range(cur_n):
                _, p_bg = rng.choice(elites[:16])
                if len(p_bg) <= 1:
                    kept = list(p_bg)
                    Ln = rng.randint(3, 6)
                else:
                    k_keep = max(1, min(len(p_bg) - 1, int(round(len(p_bg) * rng.uniform(keep_lo, keep_hi)))))
                    kept = rng.sample(p_bg, k_keep)
                    Ln = min(22, max(len(kept) + 1, len(p_bg) + rng.choice([-1, 0, 0, 1, 2])))
                specs.append((Ln, kept))
            cands, bags = b2.sample_and_decode(specs, rng, temp_m1=0.85, temp_m2=0.16)
            rows = _score_lead_batch(cands, docker, start_fp, start_prop, sim_thr)
            for rw, bg in zip(rows, bags):
                records.append(rw)
                if rw["is_lead"] and len(bg) >= 2:
                    elites.append((rw["ds"], bg))
            elites.sort(key=lambda x: x[0], reverse=True)
            elites = elites[:32]

    elif model_key == "genmol_v2":
        assert gm_bundle is not None
        init_frags = list(gm_bundle.genmol_cut(start_smiles))
        if not init_frags:
            init_frags = list(gm_bundle.sf.utils.list_individual_attach_points(start_mol, depth=3))[:4]
        pop: list[tuple[float, str]] = [(start_prop, fg) for fg in init_frags if fg]
        for it in range(n_iters):
            cur_n = min(step_sz, budget - len(records))
            if cur_n <= 0:
                break
            f_pool = [fg for _, fg in pop[:64]]
            cands = gm_bundle.attach_and_remask_batch(
                f_pool, cur_n, rng, seed_val=seed * 97 + it, min_len=50, softmax_temp=1.2, randomness=2.0
            )
            rows = _score_lead_batch(cands, docker, start_fp, start_prop, sim_thr)
            for rw in rows:
                records.append(rw)
                if rw["is_lead"] and rw["smiles_iso"]:
                    try:
                        for fg in set(gm_bundle.genmol_cut(rw["smiles_iso"])):
                            if fg:
                                pop.append((rw["ds"], fg))
                    except Exception:
                        pass
            pop.sort(key=lambda x: x[0], reverse=True)
            pop = pop[:120]

    elif model_key == "graphga":
        assert ga_mods is not None
        ga_co, ga_mu = ga_mods
        pop_ga: list[tuple[float, Chem.Mol]] = [(0.50 + 0.50 * min(start_prop, 16.0) / 16.0, start_mol)]
        for it in range(n_iters):
            cur_n = min(step_sz, budget - len(records))
            if cur_n <= 0:
                break
            ws = np.asarray([max(1e-4, x[0]) ** 2 for x in pop_ga], dtype=np.float64)
            ws /= ws.sum()
            cands_ga: list[tuple[str | None, Chem.Mol | None, bool]] = []
            for _ in range(cur_n):
                ch = None
                for _try in range(6):
                    try:
                        if len(pop_ga) == 1:
                            ch = ga_mu.mutate(pop_ga[0][1], 0.35)
                        else:
                            i1, i2 = np.random.choice(len(pop_ga), size=2, replace=True, p=ws)
                            ch = ga_co.crossover(pop_ga[i1][1], pop_ga[i2][1])
                            if ch is not None:
                                ch = ga_mu.mutate(ch, 0.10)
                    except Exception:
                        ch = None
                    if ch is not None:
                        break
                if ch is not None:
                    siso = Chem.MolToSmiles(ch, canonical=True, isomericSmiles=True)
                    if "." not in siso:
                        cands_ga.append((siso, ch, True))
                    else:
                        cands_ga.append((None, None, False))
                else:
                    cands_ga.append((None, None, False))
            rows = _score_lead_batch(cands_ga, docker, start_fp, start_prop, sim_thr)
            seen_p = {Chem.MolToSmiles(m, canonical=True, isomericSmiles=True): sc for sc, m in pop_ga}
            for rw, (siso, m, _) in zip(rows, cands_ga):
                records.append(rw)
                if siso and m is not None and siso not in seen_p:
                    seen_p[siso] = rw["fitness"]
                    pop_ga.append((rw["fitness"], m))
            pop_ga.sort(key=lambda x: x[0], reverse=True)
            pop_ga = pop_ga[:100]

    elif model_key == "reinvent4":
        assert rv_ctx is not None
        voc, prior_sd = rv_ctx
        dev = next(iter(prior_sd.values())).device
        prior = ReinventMultiGRU(voc.vocab_size).to(dev)
        prior.load_state_dict(prior_sd, strict=True)
        prior.eval()
        for p in prior.parameters():
            p.requires_grad_(False)
        agent = ReinventMultiGRU(voc.vocab_size).to(dev)
        agent.load_state_dict(prior_sd, strict=True)
        agent.train()
        opt = torch.optim.Adam(agent.parameters(), lr=5e-4)

        replay: dict[str, tuple[float, np.ndarray, float]] = {}
        tok0 = voc.tokenize(start_iso) or voc.tokenize(Chem.MolToSmiles(start_mol, isomericSmiles=False))
        if tok0 is not None:
            arr0 = voc.encode(tok0)
            with torch.no_grad():
                plp0 = float(prior.log_likelihood(voc, torch.from_numpy(arr0).unsqueeze(0).to(dev)).item())
            replay[start_iso] = (0.50 + 0.50 * min(start_prop, 16.0) / 16.0, arr0, plp0)

        bsz = min(64, budget)
        while len(records) < budget:
            cur_b = min(bsz, budget - len(records))
            seqs, agent_lp = agent.sample(voc, cur_b, device=dev)
            with torch.no_grad():
                prior_lp = prior.log_likelihood(voc, seqs)
            seqs_np = seqs.detach().cpu().numpy()
            cands_rv: list[tuple[str | None, Chem.Mol | None, bool]] = []
            for row_np in seqs_np:
                sm = voc.decode(row_np)
                m = Chem.MolFromSmiles(sm) if sm else None
                if m is not None:
                    siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                    if "." not in siso:
                        cands_rv.append((siso, m, True))
                    else:
                        cands_rv.append((None, None, False))
                else:
                    cands_rv.append((None, None, False))
            rows = _score_lead_batch(cands_rv, docker, start_fp, start_prop, sim_thr)
            b_sc = np.zeros((cur_b,), dtype=np.float32)
            for i, rw in enumerate(rows):
                records.append(rw)
                b_sc[i] = rw["fitness"]
                siso = rw["smiles_iso"]
                if siso and (siso not in replay or rw["fitness"] > replay[siso][0]):
                    replay[siso] = (rw["fitness"], seqs_np[i], float(prior_lp[i].item()))
            aug_lp = prior_lp + 180.0 * torch.from_numpy(b_sc).to(dev)
            loss_vec = (aug_lp - agent_lp) ** 2
            if len(replay) >= 1:
                top_r = sorted(replay.values(), key=lambda x: x[0], reverse=True)[:64]
                ws_r = np.asarray([max(1e-3, x[0]) for x in top_r], dtype=np.float64)
                ws_r /= ws_r.sum()
                k_s = min(16, len(top_r))
                idxs = np.random.choice(len(top_r), size=k_s, replace=False, p=ws_r)
                max_l = max(len(top_r[ii][1]) for ii in idxs)
                rep_arr = np.full((k_s, max_l), voc.vocab["EOS"], dtype=np.int64)
                rep_sc = np.zeros((k_s,), dtype=np.float32)
                rep_plp = np.zeros((k_s,), dtype=np.float32)
                for j, ii in enumerate(idxs):
                    a_s = top_r[ii][1]
                    rep_arr[j, :len(a_s)] = a_s
                    rep_sc[j] = top_r[ii][0]
                    rep_plp[j] = top_r[ii][2]
                rep_alp = agent.log_likelihood(voc, torch.from_numpy(rep_arr).to(dev))
                rep_aug = torch.from_numpy(rep_plp).to(dev) + 180.0 * torch.from_numpy(rep_sc).to(dev)
                loss_vec = torch.cat([loss_vec, (rep_aug - rep_alp) ** 2], dim=0)
            opt.zero_grad(set_to_none=True)
            loss_vec.mean().backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 3.0)
            opt.step()

    elif model_key == "genmol_v2_aligned":
        assert gm_bundle is not None
        nh0 = start_mol.GetNumHeavyAtoms()
        h_range = (max(10, nh0 - 8), min(46, nh0 + 10))
        ranked_s: list[tuple[float, str]] = [(0.50 + 0.50 * min(start_prop, 16.0) / 16.0, start_iso)]
        for it in range(n_iters):
            cur_n = min(step_sz, budget - len(records))
            if cur_n <= 0:
                break
            cands = sample_genmol_aligned_round(
                gm_bundle, ranked_s, cur_n, rng, seed_val=seed * 107 + it,
                heavy_range=h_range, min_len=(54 if sim_thr >= 0.55 else 46),
                softmax_temp=(1.05 if sim_thr >= 0.55 else 1.18), randomness=(1.3 if sim_thr >= 0.55 else 1.8),
            )
            rows = _score_lead_batch(cands, docker, start_fp, start_prop, sim_thr)
            seen_d = {sm: sc for sc, sm in ranked_s}
            for rw in rows:
                records.append(rw)
                sm = rw["smiles_iso"]
                if sm and (rw["is_lead"] or rw["fitness"] > 0.25):
                    val = (0.60 + 0.40 * min(rw["ds"], 16.0) / 16.0) if rw["is_lead"] else rw["fitness"]
                    if sm not in seen_d or val > seen_d[sm]:
                        seen_d[sm] = val
            ranked_s = sorted([(sc, sm) for sm, sc in seen_d.items()], key=lambda x: x[0], reverse=True)[:80]

    elif model_key == "safe_gpt":
        assert sg_bundle is not None
        nh0 = start_mol.GetNumHeavyAtoms()
        h_range = (max(10, nh0 - 8), min(46, nh0 + 10))
        ranked_s = [(0.50 + 0.50 * min(start_prop, 16.0) / 16.0, start_iso)]
        k_lo = 0.55 if sim_thr >= 0.55 else 0.38
        k_hi = 0.85 if sim_thr >= 0.55 else 0.72
        for it in range(n_iters):
            cur_n = min(step_sz, budget - len(records))
            if cur_n <= 0:
                break
            cands = sg_bundle.sample_round(
                ranked_s, cur_n, rng, seed_val=seed * 113 + it,
                heavy_range=h_range, keep_lo=k_lo, keep_hi=k_hi,
            )
            rows = _score_lead_batch(cands, docker, start_fp, start_prop, sim_thr)
            seen_d = {sm: sc for sc, sm in ranked_s}
            for rw in rows:
                records.append(rw)
                sm = rw["smiles_iso"]
                if sm and (rw["is_lead"] or rw["fitness"] > 0.25):
                    val = (0.60 + 0.40 * min(rw["ds"], 16.0) / 16.0) if rw["is_lead"] else rw["fitness"]
                    if sm not in seen_d or val > seen_d[sm]:
                        seen_d[sm] = val
            ranked_s = sorted([(sc, sm) for sm, sc in seen_d.items()], key=lambda x: x[0], reverse=True)[:80]

    elif model_key == "lstm_hc":
        assert rv_ctx is not None
        def _sc_fn(cs):
            rws = _score_lead_batch(cs, docker, start_fp, start_prop, sim_thr)
            return rws, [float(r["fitness"]) for r in rws]
        records = run_lstm_hc_loop(
            rv_ctx, ReinventMultiGRU, _sc_fn, budget=budget, seed=seed,
            start_smiles=start_iso, start_fitness=(0.50 + 0.50 * min(start_prop, 16.0) / 16.0),
            step_sz=min(100, budget), top_k=28, inner_epochs=5,
        )

    elif model_key == "janus":
        nh0 = start_mol.GetNumHeavyAtoms()
        def _sc_fn(cs):
            rws = _score_lead_batch(cs, docker, start_fp, start_prop, sim_thr)
            return rws, [float(r["fitness"]) for r in rws]
        records = run_janus_loop(
            ext_dir, [start_iso], _sc_fn, budget=budget, seed=seed, device=device,
            gen_sz=min(60, budget), heavy_range=(max(10, nh0 - 8), min(46, nh0 + 10)),
        )

    elif model_key == "geam":
        nh0 = start_mol.GetNumHeavyAtoms()
        def _sc_fn(cs):
            rws = _score_lead_batch(cs, docker, start_fp, start_prop, sim_thr)
            return rws, [float(r["fitness"]) for r in rws]
        records = run_geam_loop(
            ext_dir, geam_init_vocab, _sc_fn, budget=budget, seed=seed, device=device,
            start_smiles=start_iso, heavy_range=(max(10, nh0 - 8), min(46, nh0 + 10)),
        )
    else:
        raise ValueError(model_key)

    res = _summarize_lead_records(records, start_iso, start_prop, sim_thr, budget)
    res["wall_seconds"] = round(time.time() - t0, 2)
    return res


# ==============================================================================
# 4. Suite 1A: `GenMol / MOOD / GEAM` 5-Target De Novo Hit Generation (`3,000` Calls)
# ==============================================================================

def _score_genmol_hit_batch(
    cands: list[tuple[str | None, Chem.Mol | None, bool]],
    docker: ParallelGenMolDocker,
) -> list[dict[str, Any]]:
    """Official MOOD/GEAM objective: `TOTAL = (clip(DS, 0, 20)/20) * QED * ((10 - SA)/9)`.
    Pre-skips `qvina02` only when `QED <= 0.42 or SA >= 5.6` (strictly outside the `QED > 0.5 & SA < 5.0`
    evaluation region, guaranteeing 100% exact docking on all hit-eligible and near-eligible candidates).
    """
    pre = []
    to_dock = []
    for siso, m, is_strict in cands:
        if siso is None or m is None:
            pre.append((None, False, 0.0, 10.0, False))
            continue
        qv = float(QED.qed(m))
        sv = float(sascorer.calculateScore(m))
        need = (qv > 0.42) and (sv < 5.6)
        if need:
            to_dock.append(siso)
        pre.append((siso, is_strict, qv, sv, need))

    d_vals = docker.dock_batch(to_dock) if to_dock else []
    d_it = iter(d_vals)
    out = []
    for siso, is_strict, qv, sv, need in pre:
        if siso is None:
            out.append({"valid_single": False, "smiles_iso": None, "ds": 0.0, "qed": 0.0, "sa": 10.0, "total": 0.0})
            continue
        if need:
            rv = float(next(d_it))
            ds = max(0.0, -rv) if rv < 90.0 else 0.0
        else:
            ds = 0.0
        sa_norm = max(0.0, (10.0 - sv) / 9.0)
        tot = (min(ds, 20.0) / 20.0) * qv * sa_norm
        out.append({
            "valid_single": True,
            "smiles_iso": siso,
            "strict_raw": bool(is_strict),
            "ds": round(ds, 4),
            "qed": round(qv, 4),
            "sa": round(sv, 4),
            "total": round(float(tot), 6),
        })
    return out


def run_genmol_hit_single(
    model_key: str,
    target: str,
    b2_map: dict[str, B2Bundle],
    gm_bundle: GenMolV2Bundle | None,
    sg_bundle: SafeGPT3DBundle | None,
    rv_ctx: tuple[ReinventVocab, dict[str, Any]] | None,
    ga_mods: tuple[Any, Any] | None,
    ext_dir: Path,
    geam_init_vocab: list[tuple[str, float]],
    device: torch.device,
    docker: ParallelGenMolDocker,
    zinc_eval: Zinc250kNoveltyAndCirclesEvaluator,
    seed: int,
    budget: int = 3000,
) -> dict[str, Any]:
    t0 = time.time()
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    records: list[dict[str, Any]] = []
    batch_sz = min(250, budget)

    if model_key in b2_map:
        b2 = b2_map[model_key]
        seen_bags: dict[str, tuple[float, list[int]]] = {}
        r_idx = 0
        while len(records) < budget:
            cur_n = min(batch_sz, budget - len(records))
            specs: list[tuple[int, list[int]]] = []
            if r_idx == 0 or not seen_bags:
                for _ in range(cur_n):
                    L = int(rng.choice(b2.emp_lens))
                    specs.append((max(4, min(15, L)), []))
            else:
                ranked_b = sorted(seen_bags.values(), key=lambda x: x[0], reverse=True)
                elites = [x for x in ranked_b[:32] if len(x[1]) >= 2]
                # Online enriched motifs from top-25% vs all discovered molecules so far
                top_cut = max(8, len(ranked_b) // 5)
                p_cnt, a_cnt = Counter(), Counter()
                for _, bg in ranked_b:
                    for tid in set(bg):
                        a_cnt[tid] += 1
                for _, bg in ranked_b[:top_cut]:
                    for tid in set(bg):
                        p_cnt[tid] += 1
                enr_cands = []
                for tid, pc in p_cnt.items():
                    if pc >= 2 and 4 <= b2.meta[tid]["n_heavy"] <= 18 and 1 <= b2.meta[tid]["n_ports"] <= 4:
                        enr = ((pc + 0.5) / (top_cut + 1.0)) / ((a_cnt[tid] + 1.0) / (len(ranked_b) + 2.0))
                        enr_cands.append((enr * math.log1p(pc), max(1.0, enr), int(tid)))
                enr_cands.sort(reverse=True)
                b_ids = [x[2] for x in enr_cands[:16]]
                b_ws = [x[1] for x in enr_cands[:16]]

                for _ in range(cur_n):
                    if elites and rng.random() < 0.72:
                        _, p_bg = rng.choice(elites[:24])
                        k_k = max(1, int(round(len(p_bg) * rng.uniform(0.35, 0.65))))
                        kept = rng.sample(p_bg, min(len(p_bg), k_k))
                        Ln = min(16, max(4, len(kept) + 2, len(p_bg) + rng.choice([-1, 0, 0, 1])))
                        specs.append((Ln, kept))
                    elif b_ids:
                        ks = 2 if (len(b_ids) >= 2 and rng.random() < 0.5) else 1
                        kept = [int(x) for x in rng.choices(b_ids, weights=b_ws, k=ks)]
                        specs.append((rng.randint(max(5, ks + 2), 14), kept))
                    else:
                        specs.append((rng.randint(5, 14), []))
            cands, bags = b2.sample_and_decode(specs, rng, temp_m1=(0.88 if r_idx == 0 else 0.82), temp_m2=0.16)
            rows = _score_genmol_hit_batch(cands, docker)
            for rw, bg in zip(rows, bags):
                records.append(rw)
                s = rw["smiles_iso"]
                if s and (s not in seen_bags or rw["total"] > seen_bags[s][0]):
                    seen_bags[s] = (rw["total"], bg)
            r_idx += 1

    elif model_key == "genmol_v2":
        assert gm_bundle is not None
        pop: list[tuple[float, str]] = []
        pop_set: set[str] = set()
        r_idx = 0
        while len(records) < budget:
            cur_n = min(batch_sz, budget - len(records))
            if r_idx == 0 or len(pop) < 4:
                cands = gm_bundle.sample_denovo(cur_n, rng, seed_val=seed * 131 + r_idx)
            else:
                f_pool = [fg for _, fg in pop[:100]]
                cands = gm_bundle.attach_and_remask_batch(
                    f_pool, cur_n, rng, seed_val=seed * 131 + r_idx, min_len=36, softmax_temp=1.15, randomness=1.6
                )
            rows = _score_genmol_hit_batch(cands, docker)
            for rw in rows:
                records.append(rw)
                s = rw["smiles_iso"]
                if s and rw["total"] > 0.0:
                    if len(pop) < 100 or rw["total"] > pop[-1][0]:
                        try:
                            for fg in gm_bundle.genmol_cut(s):
                                if fg and fg not in pop_set:
                                    pop_set.add(fg)
                                    pop.append((rw["total"], fg))
                        except Exception:
                            pass
            pop.sort(key=lambda x: x[0], reverse=True)
            if len(pop) > 100:
                pop = pop[:100]
                pop_set = {fg for _, fg in pop}
            r_idx += 1

    elif model_key == "graphga":
        assert ga_mods is not None
        ga_co, ga_mu = ga_mods
        # Round 0: sample 120 random ZINC250k train molecules (counted strictly inside `budget`!)
        init_n = min(120, budget)
        init_smis = rng.sample(zinc_eval.random_seed_pool, init_n)
        cands0 = []
        for sm in init_smis:
            m = Chem.MolFromSmiles(sm)
            siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True) if m else None
            cands0.append((siso, m, True) if (m is not None and siso and "." not in siso) else (None, None, False))
        rows0 = _score_genmol_hit_batch(cands0, docker)
        pop_ga: list[tuple[float, Chem.Mol]] = []
        seen_ga: set[str] = set()
        for rw, (siso, m, _) in zip(rows0, cands0):
            records.append(rw)
            if siso and m is not None and siso not in seen_ga:
                seen_ga.add(siso)
                pop_ga.append((rw["total"], m))
        pop_ga.sort(key=lambda x: x[0], reverse=True)
        pop_ga = pop_ga[:120]

        step_ga = min(120, budget)
        while len(records) < budget:
            cur_n = min(step_ga, budget - len(records))
            ws = np.asarray([max(1e-4, x[0]) ** 2 for x in pop_ga], dtype=np.float64)
            ws /= ws.sum()
            cands_g = []
            for _ in range(cur_n):
                ch = None
                for _try in range(5):
                    i1, i2 = np.random.choice(len(pop_ga), size=2, replace=True, p=ws)
                    try:
                        ch = ga_co.crossover(pop_ga[i1][1], pop_ga[i2][1])
                        if ch is not None:
                            ch = ga_mu.mutate(ch, 0.067)
                    except Exception:
                        ch = None
                    if ch is not None:
                        break
                if ch is not None:
                    siso = Chem.MolToSmiles(ch, canonical=True, isomericSmiles=True)
                    cands_g.append((siso, ch, True) if "." not in siso else (None, None, False))
                else:
                    cands_g.append((None, None, False))
            rows = _score_genmol_hit_batch(cands_g, docker)
            for rw, (siso, m, _) in zip(rows, cands_g):
                records.append(rw)
                if siso and m is not None and siso not in seen_ga:
                    seen_ga.add(siso)
                    pop_ga.append((rw["total"], m))
            pop_ga.sort(key=lambda x: x[0], reverse=True)
            pop_ga = pop_ga[:120]

    elif model_key == "reinvent4":
        assert rv_ctx is not None
        voc, prior_sd = rv_ctx
        dev = next(iter(prior_sd.values())).device
        prior = ReinventMultiGRU(voc.vocab_size).to(dev)
        prior.load_state_dict(prior_sd, strict=True)
        prior.eval()
        for p in prior.parameters():
            p.requires_grad_(False)
        agent = ReinventMultiGRU(voc.vocab_size).to(dev)
        agent.load_state_dict(prior_sd, strict=True)
        agent.train()
        opt = torch.optim.Adam(agent.parameters(), lr=5e-4)
        replay: dict[str, tuple[float, np.ndarray, float]] = {}

        bsz = min(100, budget)
        while len(records) < budget:
            cur_b = min(bsz, budget - len(records))
            seqs, agent_lp = agent.sample(voc, cur_b, device=dev)
            with torch.no_grad():
                prior_lp = prior.log_likelihood(voc, seqs)
            seqs_np = seqs.detach().cpu().numpy()
            cands_rv = []
            for r_np in seqs_np:
                sm = voc.decode(r_np)
                m = Chem.MolFromSmiles(sm) if sm else None
                if m is not None:
                    siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                    cands_rv.append((siso, m, True) if "." not in siso else (None, None, False))
                else:
                    cands_rv.append((None, None, False))
            rows = _score_genmol_hit_batch(cands_rv, docker)
            b_sc = np.zeros((cur_b,), dtype=np.float32)
            for i, rw in enumerate(rows):
                records.append(rw)
                # Scale TOTAL (~0.25-0.55) into [0, 1] for stable REINVENT sigma=180 update
                r_norm = min(1.0, rw["total"] / 0.55)
                b_sc[i] = r_norm
                s = rw["smiles_iso"]
                if s and (s not in replay or r_norm > replay[s][0]):
                    replay[s] = (r_norm, seqs_np[i], float(prior_lp[i].item()))
            aug_lp = prior_lp + 180.0 * torch.from_numpy(b_sc).to(dev)
            loss_vec = (aug_lp - agent_lp) ** 2
            if len(replay) >= 4:
                top_r = sorted(replay.values(), key=lambda x: x[0], reverse=True)[:100]
                ws_r = np.asarray([max(1e-3, x[0]) for x in top_r], dtype=np.float64)
                ws_r /= ws_r.sum()
                k_s = min(24, len(top_r))
                idxs = np.random.choice(len(top_r), size=k_s, replace=False, p=ws_r)
                max_l = max(len(top_r[ii][1]) for ii in idxs)
                rep_arr = np.full((k_s, max_l), voc.vocab["EOS"], dtype=np.int64)
                rep_sc = np.zeros((k_s,), dtype=np.float32)
                rep_plp = np.zeros((k_s,), dtype=np.float32)
                for j, ii in enumerate(idxs):
                    a_s = top_r[ii][1]
                    rep_arr[j, :len(a_s)] = a_s
                    rep_sc[j] = top_r[ii][0]
                    rep_plp[j] = top_r[ii][2]
                rep_alp = agent.log_likelihood(voc, torch.from_numpy(rep_arr).to(dev))
                rep_aug = torch.from_numpy(rep_plp).to(dev) + 180.0 * torch.from_numpy(rep_sc).to(dev)
                loss_vec = torch.cat([loss_vec, (rep_aug - rep_alp) ** 2], dim=0)
            opt.zero_grad(set_to_none=True)
            loss_vec.mean().backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 3.0)
            opt.step()

    elif model_key == "genmol_v2_aligned":
        assert gm_bundle is not None
        seen_d: dict[str, float] = {}
        r_idx = 0
        while len(records) < budget:
            cur_n = min(batch_sz, budget - len(records))
            ranked_s = sorted([(sc, sm) for sm, sc in seen_d.items()], key=lambda x: x[0], reverse=True)
            cands = sample_genmol_aligned_round(
                gm_bundle, ranked_s, cur_n, rng, seed_val=seed * 137 + r_idx,
                heavy_range=(14, 38), min_len=38, softmax_temp=1.15, randomness=1.6,
            )
            rows = _score_genmol_hit_batch(cands, docker)
            for rw in rows:
                records.append(rw)
                sm = rw["smiles_iso"]
                if sm and rw["total"] > 0.0 and (sm not in seen_d or rw["total"] > seen_d[sm]):
                    seen_d[sm] = float(rw["total"])
            r_idx += 1

    elif model_key == "safe_gpt":
        assert sg_bundle is not None
        seen_d = {}
        r_idx = 0
        while len(records) < budget:
            cur_n = min(batch_sz, budget - len(records))
            ranked_s = sorted([(sc, sm) for sm, sc in seen_d.items()], key=lambda x: x[0], reverse=True)
            cands = sg_bundle.sample_round(
                ranked_s, cur_n, rng, seed_val=seed * 149 + r_idx, heavy_range=(14, 38)
            )
            rows = _score_genmol_hit_batch(cands, docker)
            for rw in rows:
                records.append(rw)
                sm = rw["smiles_iso"]
                if sm and rw["total"] > 0.0 and (sm not in seen_d or rw["total"] > seen_d[sm]):
                    seen_d[sm] = float(rw["total"])
            r_idx += 1

    elif model_key == "lstm_hc":
        assert rv_ctx is not None
        def _sc_fn(cs):
            rws = _score_genmol_hit_batch(cs, docker)
            return rws, [min(1.0, float(r["total"]) / 0.55) for r in rws]
        records = run_lstm_hc_loop(
            rv_ctx, ReinventMultiGRU, _sc_fn, budget=budget, seed=seed,
            step_sz=min(125, budget), top_k=32, inner_epochs=5,
        )

    elif model_key == "janus":
        def _sc_fn(cs):
            rws = _score_genmol_hit_batch(cs, docker)
            return rws, [float(r["total"]) for r in rws]
        records = run_janus_loop(
            ext_dir, zinc_eval.random_seed_pool, _sc_fn, budget=budget, seed=seed, device=device,
            gen_sz=min(100, budget), heavy_range=(14, 38),
        )

    elif model_key == "geam":
        def _sc_fn(cs):
            rws = _score_genmol_hit_batch(cs, docker)
            return rws, [float(r["total"]) for r in rws]
        records = run_geam_loop(
            ext_dir, geam_init_vocab, _sc_fn, budget=budget, seed=seed, device=device,
            heavy_range=(14, 38),
        )
    else:
        raise ValueError(model_key)

    summ = summarize_genmol_hit_run(records, target=target, zinc_eval=zinc_eval, budget=budget)
    summ["wall_seconds"] = round(time.time() - t0, 2)
    return summ


# ==============================================================================
# 5. Suite 2: Official `Tartarus (NeurIPS 2023)` 3-Target Protein-Ligand Design (`1,000` Calls)
# ==============================================================================

def _score_tartarus_batch(
    cands: list[tuple[str | None, Chem.Mol | None, bool]],
    docker: ParallelTartarusDocker,
) -> list[dict[str, Any]]:
    valid_smis = [s if (s is not None and m is not None) else "" for s, m, _ in cands]
    res_list = docker.score_batch(valid_smis)
    out = []
    for (siso, m, is_strict), (v_kcal, ok_17, qv, sv) in zip(cands, res_list):
        if siso is None or m is None:
            out.append({"valid_single": False, "strict_raw": False, "smiles_iso": None, "passed_tartarus_17": False, "vina_kcal": 10000.0, "ds": 0.0, "qed": 0.0, "sa": 10.0, "reward": 0.0})
            continue
        ds = max(0.0, -v_kcal) if (ok_17 and v_kcal < 0.0) else 0.0
        rew = min(ds, 15.0) / 15.0 if ok_17 else 0.0
        out.append({
            "valid_single": True,
            "strict_raw": bool(is_strict),
            "smiles_iso": siso,
            "passed_tartarus_17": bool(ok_17),
            "vina_kcal": round(float(v_kcal), 4),
            "ds": round(float(ds), 4),
            "qed": round(float(qv), 4),
            "sa": round(float(sv), 4),
            "reward": round(float(rew), 6),
        })
    return out


def _summarize_tartarus_slice(
    records: list[dict[str, Any]],
    ref_top1pct_kcal: float,
    zinc_eval: Zinc250kNoveltyAndCirclesEvaluator,
    sub_budget: int,
) -> dict[str, Any]:
    recs = records[:sub_budget]
    n_tot = max(1, sub_budget)
    n_valid = sum(1 for r in recs if r["valid_single"])
    n_pass17 = sum(1 for r in recs if r["passed_tartarus_17"])

    uniq_pass: dict[str, dict[str, Any]] = {}
    for r in recs:
        s = r["smiles_iso"]
        if s and r["passed_tartarus_17"] and r["vina_kcal"] < 0.0:
            if s not in uniq_pass or r["vina_kcal"] < uniq_pass[s]["vina_kcal"]:
                uniq_pass[s] = r

    ranked = sorted(uniq_pass.values(), key=lambda z: z["vina_kcal"])  # most negative kcal/mol first
    top1_kcal = float(ranked[0]["vina_kcal"]) if ranked else 0.0
    top10 = ranked[:10]
    top10_kcal = float(np.mean([x["vina_kcal"] for x in top10])) if top10 else 0.0
    top10_sa = float(np.mean([x["sa"] for x in top10])) if top10 else 10.0
    top10_qed = float(np.mean([x["qed"] for x in top10])) if top10 else 0.0
    top50 = ranked[:50]
    top50_kcal = float(np.mean([x["vina_kcal"] for x in top50])) if top50 else 0.0

    mols_ranked = [Chem.MolFromSmiles(x["smiles_iso"]) for x in ranked]
    scaf_top100 = {murcko_scaf(m, x["smiles_iso"]) for x, m in zip(ranked[:100], mols_ranked[:100]) if m is not None}

    strict_hits = [(x, m) for x, m in zip(ranked, mols_ranked) if m is not None and x["vina_kcal"] < ref_top1pct_kcal]
    hit_mols = [m for _, m in strict_hits]
    sims_z = zinc_eval.max_tanimoto_vs_zinc(hit_mols) if hit_mols else np.zeros((0,), dtype=np.float32)
    novel_hits = [(x, m) for (x, m), sz in zip(strict_hits, sims_z) if sz < 0.4]
    novel_hit_scafs = {murcko_scaf(m, x["smiles_iso"]) for x, m in novel_hits}

    return {
        "budget": sub_budget,
        "dataset_top1pct_threshold_kcal": round(ref_top1pct_kcal, 4),
        "valid_single_component_rate": round(n_valid / float(n_tot), 4),
        "tartarus_17filter_pass_rate": round(n_pass17 / float(n_tot), 4),
        "tartarus_pass_rate_given_valid": round(n_pass17 / float(max(1, n_valid)), 4),
        "unique_filter_passing_molecules": len(ranked),
        "top1_vina_kcal": round(top1_kcal, 4),
        "top10_mean_vina_kcal": round(top10_kcal, 4),
        "top50_mean_vina_kcal": round(top50_kcal, 4),
        "top10_mean_qed": round(top10_qed, 4),
        "top10_mean_sa": round(top10_sa, 3),
        "top100_unique_scaffolds": len(scaf_top100),
        "top1pct_hit_count": len(strict_hits),
        "novel_top1pct_hit_count": len(novel_hits),
        "novel_top1pct_hit_unique_scaffolds": len(novel_hit_scafs),
        "best_smiles": ranked[0]["smiles_iso"] if ranked else None,
    }


def _summarize_tartarus_run(
    records: list[dict[str, Any]],
    target: str,
    ref_top1pct_kcal: float,
    zinc_eval: Zinc250kNoveltyAndCirclesEvaluator,
    budget: int = 1000,
) -> dict[str, Any]:
    milestones = sorted({b for b in (500, 1000, 1500, 2000, budget) if b <= budget})
    by_budget = {
        str(b): _summarize_tartarus_slice(records, ref_top1pct_kcal=ref_top1pct_kcal, zinc_eval=zinc_eval, sub_budget=b)
        for b in milestones
    }
    primary_b = "500" if "500" in by_budget else str(budget)
    base = dict(by_budget[primary_b])
    base["max_budget_evaluated"] = budget
    base["by_budget"] = by_budget
    return base


def run_tartarus_single(
    model_key: str,
    target: str,
    b2_map: dict[str, B2Bundle],
    gm_bundle: GenMolV2Bundle | None,
    sg_bundle: SafeGPT3DBundle | None,
    rv_ctx: tuple[ReinventVocab, dict[str, Any]] | None,
    ga_mods: tuple[Any, Any] | None,
    ext_dir: Path,
    geam_init_vocab: list[tuple[str, float]],
    device: torch.device,
    docker: ParallelTartarusDocker,
    tart_ga_seed_pool: list[str],
    ref_top1pct_kcal: float,
    zinc_eval: Zinc250kNoveltyAndCirclesEvaluator,
    seed: int,
    budget: int = 1000,
) -> dict[str, Any]:
    t0 = time.time()
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    records: list[dict[str, Any]] = []
    batch_sz = min(125, budget)

    if model_key in b2_map:
        b2 = b2_map[model_key]
        seen_bags: dict[str, tuple[float, list[int]]] = {}
        r_idx = 0
        while len(records) < budget:
            cur_n = min(batch_sz, budget - len(records))
            specs = []
            if r_idx == 0 or not seen_bags:
                for _ in range(cur_n):
                    # Lipinski MW <= 500 favors L in [4, 12]
                    L = int(rng.choice(b2.emp_lens))
                    specs.append((max(4, min(12, L)), []))
            else:
                ranked_b = sorted(seen_bags.values(), key=lambda x: x[0], reverse=True)
                elites = [x for x in ranked_b[:24] if len(x[1]) >= 2 and x[0] > 0.0]
                top_cut = max(6, len(ranked_b) // 4)
                p_cnt, a_cnt = Counter(), Counter()
                for _, bg in ranked_b:
                    for tid in set(bg):
                        a_cnt[tid] += 1
                for sc, bg in ranked_b[:top_cut]:
                    if sc > 0:
                        for tid in set(bg):
                            p_cnt[tid] += 1
                enr_cands = []
                for tid, pc in p_cnt.items():
                    if pc >= 2 and 4 <= b2.meta[tid]["n_heavy"] <= 16 and 1 <= b2.meta[tid]["n_ports"] <= 4:
                        enr = ((pc + 0.5) / (top_cut + 1.0)) / ((a_cnt[tid] + 1.0) / (len(ranked_b) + 2.0))
                        enr_cands.append((enr * math.log1p(pc), max(1.0, enr), int(tid)))
                enr_cands.sort(reverse=True)
                b_ids = [x[2] for x in enr_cands[:14]]
                b_ws = [x[1] for x in enr_cands[:14]]

                for _ in range(cur_n):
                    if elites and rng.random() < 0.72:
                        _, p_bg = rng.choice(elites[:18])
                        k_k = max(1, int(round(len(p_bg) * rng.uniform(0.35, 0.65))))
                        kept = rng.sample(p_bg, min(len(p_bg), k_k))
                        Ln = min(13, max(4, len(kept) + 1, len(p_bg) + rng.choice([-1, 0, 0, 1])))
                        specs.append((Ln, kept))
                    elif b_ids:
                        ks = 2 if (len(b_ids) >= 2 and rng.random() < 0.5) else 1
                        kept = [int(x) for x in rng.choices(b_ids, weights=b_ws, k=ks)]
                        specs.append((rng.randint(max(4, ks + 2), 11), kept))
                    else:
                        specs.append((rng.randint(4, 11), []))
            cands, bags = b2.sample_and_decode(specs, rng, temp_m1=(0.88 if r_idx == 0 else 0.82), temp_m2=0.16)
            rows = _score_tartarus_batch(cands, docker)
            for rw, bg in zip(rows, bags):
                records.append(rw)
                s = rw["smiles_iso"]
                if s and (s not in seen_bags or rw["reward"] > seen_bags[s][0]):
                    seen_bags[s] = (rw["reward"], bg)
            r_idx += 1

    elif model_key == "genmol_v2":
        assert gm_bundle is not None
        pop: list[tuple[float, str]] = []
        pop_set: set[str] = set()
        r_idx = 0
        while len(records) < budget:
            cur_n = min(batch_sz, budget - len(records))
            if r_idx == 0 or len(pop) < 4:
                cands = gm_bundle.sample_denovo(cur_n, rng, seed_val=seed * 173 + r_idx)
            else:
                f_pool = [fg for _, fg in pop[:80]]
                cands = gm_bundle.attach_and_remask_batch(
                    f_pool, cur_n, rng, seed_val=seed * 173 + r_idx, min_len=34, softmax_temp=1.15, randomness=1.5
                )
            rows = _score_tartarus_batch(cands, docker)
            for rw in rows:
                records.append(rw)
                s = rw["smiles_iso"]
                if s and rw["reward"] > 0.0:
                    if len(pop) < 80 or rw["reward"] > pop[-1][0]:
                        try:
                            for fg in gm_bundle.genmol_cut(s):
                                if fg and fg not in pop_set:
                                    pop_set.add(fg)
                                    pop.append((rw["reward"], fg))
                        except Exception:
                            pass
            pop.sort(key=lambda x: x[0], reverse=True)
            if len(pop) > 80:
                pop = pop[:80]
                pop_set = {fg for _, fg in pop}
            r_idx += 1

    elif model_key == "graphga":
        assert ga_mods is not None
        ga_co, ga_mu = ga_mods
        init_n = min(100, budget)
        init_smis = rng.sample(tart_ga_seed_pool, init_n)
        cands0 = []
        for sm in init_smis:
            m = Chem.MolFromSmiles(sm)
            siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True) if m else None
            cands0.append((siso, m, True) if (m is not None and siso and "." not in siso) else (None, None, False))
        rows0 = _score_tartarus_batch(cands0, docker)
        pop_ga: list[tuple[float, Chem.Mol]] = []
        seen_ga: set[str] = set()
        for rw, (siso, m, _) in zip(rows0, cands0):
            records.append(rw)
            if siso and m is not None and siso not in seen_ga:
                seen_ga.add(siso)
                pop_ga.append((rw["reward"], m))
        pop_ga.sort(key=lambda x: x[0], reverse=True)
        pop_ga = pop_ga[:100]

        step_ga = min(100, budget)
        while len(records) < budget:
            cur_n = min(step_ga, budget - len(records))
            ws = np.asarray([max(1e-3, x[0]) ** 2 for x in pop_ga], dtype=np.float64)
            ws /= ws.sum()
            cands_g = []
            for _ in range(cur_n):
                ch = None
                for _try in range(5):
                    i1, i2 = np.random.choice(len(pop_ga), size=2, replace=True, p=ws)
                    try:
                        ch = ga_co.crossover(pop_ga[i1][1], pop_ga[i2][1])
                        if ch is not None:
                            ch = ga_mu.mutate(ch, 0.067)
                    except Exception:
                        ch = None
                    if ch is not None:
                        break
                if ch is not None:
                    siso = Chem.MolToSmiles(ch, canonical=True, isomericSmiles=True)
                    cands_g.append((siso, ch, True) if "." not in siso else (None, None, False))
                else:
                    cands_g.append((None, None, False))
            rows = _score_tartarus_batch(cands_g, docker)
            for rw, (siso, m, _) in zip(rows, cands_g):
                records.append(rw)
                if siso and m is not None and siso not in seen_ga:
                    seen_ga.add(siso)
                    pop_ga.append((rw["reward"], m))
            pop_ga.sort(key=lambda x: x[0], reverse=True)
            pop_ga = pop_ga[:100]

    elif model_key == "reinvent4":
        assert rv_ctx is not None
        voc, prior_sd = rv_ctx
        dev = next(iter(prior_sd.values())).device
        prior = ReinventMultiGRU(voc.vocab_size).to(dev)
        prior.load_state_dict(prior_sd, strict=True)
        prior.eval()
        for p in prior.parameters():
            p.requires_grad_(False)
        agent = ReinventMultiGRU(voc.vocab_size).to(dev)
        agent.load_state_dict(prior_sd, strict=True)
        agent.train()
        opt = torch.optim.Adam(agent.parameters(), lr=5e-4)
        replay: dict[str, tuple[float, np.ndarray, float]] = {}

        bsz = min(64, budget)
        while len(records) < budget:
            cur_b = min(bsz, budget - len(records))
            seqs, agent_lp = agent.sample(voc, cur_b, device=dev)
            with torch.no_grad():
                prior_lp = prior.log_likelihood(voc, seqs)
            seqs_np = seqs.detach().cpu().numpy()
            cands_rv = []
            for r_np in seqs_np:
                sm = voc.decode(r_np)
                m = Chem.MolFromSmiles(sm) if sm else None
                if m is not None:
                    siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                    cands_rv.append((siso, m, True) if "." not in siso else (None, None, False))
                else:
                    cands_rv.append((None, None, False))
            rows = _score_tartarus_batch(cands_rv, docker)
            b_sc = np.zeros((cur_b,), dtype=np.float32)
            for i, rw in enumerate(rows):
                records.append(rw)
                b_sc[i] = rw["reward"]
                s = rw["smiles_iso"]
                if s and rw["reward"] > 0.0 and (s not in replay or rw["reward"] > replay[s][0]):
                    replay[s] = (rw["reward"], seqs_np[i], float(prior_lp[i].item()))
            aug_lp = prior_lp + 180.0 * torch.from_numpy(b_sc).to(dev)
            loss_vec = (aug_lp - agent_lp) ** 2
            if len(replay) >= 4:
                top_r = sorted(replay.values(), key=lambda x: x[0], reverse=True)[:80]
                ws_r = np.asarray([max(1e-3, x[0]) for x in top_r], dtype=np.float64)
                ws_r /= ws_r.sum()
                k_s = min(20, len(top_r))
                idxs = np.random.choice(len(top_r), size=k_s, replace=False, p=ws_r)
                max_l = max(len(top_r[ii][1]) for ii in idxs)
                rep_arr = np.full((k_s, max_l), voc.vocab["EOS"], dtype=np.int64)
                rep_sc = np.zeros((k_s,), dtype=np.float32)
                rep_plp = np.zeros((k_s,), dtype=np.float32)
                for j, ii in enumerate(idxs):
                    a_s = top_r[ii][1]
                    rep_arr[j, :len(a_s)] = a_s
                    rep_sc[j] = top_r[ii][0]
                    rep_plp[j] = top_r[ii][2]
                rep_alp = agent.log_likelihood(voc, torch.from_numpy(rep_arr).to(dev))
                rep_aug = torch.from_numpy(rep_plp).to(dev) + 180.0 * torch.from_numpy(rep_sc).to(dev)
                loss_vec = torch.cat([loss_vec, (rep_aug - rep_alp) ** 2], dim=0)
            opt.zero_grad(set_to_none=True)
            loss_vec.mean().backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 3.0)
            opt.step()

    elif model_key == "genmol_v2_aligned":
        assert gm_bundle is not None
        seen_d: dict[str, float] = {}
        r_idx = 0
        while len(records) < budget:
            cur_n = min(batch_sz, budget - len(records))
            ranked_s = sorted([(sc, sm) for sm, sc in seen_d.items()], key=lambda x: x[0], reverse=True)
            cands = sample_genmol_aligned_round(
                gm_bundle, ranked_s, cur_n, rng, seed_val=seed * 179 + r_idx,
                heavy_range=(13, 36), min_len=36, softmax_temp=1.15, randomness=1.5,
            )
            rows = _score_tartarus_batch(cands, docker)
            for rw in rows:
                records.append(rw)
                sm = rw["smiles_iso"]
                if sm and rw["reward"] > 0.0 and (sm not in seen_d or rw["reward"] > seen_d[sm]):
                    seen_d[sm] = float(rw["reward"])
            r_idx += 1

    elif model_key == "safe_gpt":
        assert sg_bundle is not None
        seen_d = {}
        r_idx = 0
        while len(records) < budget:
            cur_n = min(batch_sz, budget - len(records))
            ranked_s = sorted([(sc, sm) for sm, sc in seen_d.items()], key=lambda x: x[0], reverse=True)
            cands = sg_bundle.sample_round(
                ranked_s, cur_n, rng, seed_val=seed * 181 + r_idx, heavy_range=(13, 36)
            )
            rows = _score_tartarus_batch(cands, docker)
            for rw in rows:
                records.append(rw)
                sm = rw["smiles_iso"]
                if sm and rw["reward"] > 0.0 and (sm not in seen_d or rw["reward"] > seen_d[sm]):
                    seen_d[sm] = float(rw["reward"])
            r_idx += 1

    elif model_key == "lstm_hc":
        assert rv_ctx is not None
        def _sc_fn(cs):
            rws = _score_tartarus_batch(cs, docker)
            return rws, [float(r["reward"]) for r in rws]
        records = run_lstm_hc_loop(
            rv_ctx, ReinventMultiGRU, _sc_fn, budget=budget, seed=seed,
            step_sz=min(100, budget), top_k=28, inner_epochs=5,
        )

    elif model_key == "janus":
        def _sc_fn(cs):
            rws = _score_tartarus_batch(cs, docker)
            return rws, [float(r["reward"]) for r in rws]
        records = run_janus_loop(
            ext_dir, tart_ga_seed_pool, _sc_fn, budget=budget, seed=seed, device=device,
            gen_sz=min(80, budget), heavy_range=(12, 36),
        )

    elif model_key == "geam":
        def _sc_fn(cs):
            rws = _score_tartarus_batch(cs, docker)
            return rws, [float(r["reward"]) for r in rws]
        records = run_geam_loop(
            ext_dir, geam_init_vocab, _sc_fn, budget=budget, seed=seed, device=device,
            heavy_range=(12, 36),
        )
    else:
        raise ValueError(model_key)

    summ = _summarize_tartarus_run(records, target=target, ref_top1pct_kcal=ref_top1pct_kcal, zinc_eval=zinc_eval, budget=budget)
    summ["wall_seconds"] = round(time.time() - t0, 2)
    return summ


# ==============================================================================
# 6. Main Orchestrator (Seed-Outer Checkpointing for Full Early Coverage)
# ==============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("/root/rivermind-data/mol_exp"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--mode", choices=["smoke", "full"], default="full")
    ap.add_argument("--suites", type=str, default="genmol_lead,genmol_hit,tartarus",
                    help="Comma-separated subset of {genmol_lead, genmol_hit, tartarus}")
    ap.add_argument("--genmol-targets", type=str, default="parp1,fa7,5ht1b,braf,jak2")
    ap.add_argument("--tartarus-targets", type=str, default="1syh,4lde,6y2f")
    ap.add_argument("--models", type=str, default="b2_base,b2_xl,genmol_v2,graphga,reinvent4")
    ap.add_argument("--seeds", type=str, default="101,202,303")
    ap.add_argument("--hit-budget", type=int, default=3000)
    ap.add_argument("--lead-budget", type=int, default=1000)
    ap.add_argument("--tartarus-budget", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    root = args.root.resolve()
    out_dir = (args.out_dir or (root / ("docking_3d_smoke" if args.mode == "smoke" else "docking_3d_full"))).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "docking_3d_report.json"

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    gm_targets = [t.strip() for t in args.genmol_targets.split(",") if t.strip() in GENMOL_TARGETS]
    tart_targets = [t.strip() for t in args.tartarus_targets.split(",") if t.strip() in TARTARUS_TARGETS]
    models_run = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [101] if args.mode == "smoke" else [int(x) for x in args.seeds.split(",") if x.strip()]

    b_hit = 60 if args.mode == "smoke" else args.hit_budget
    b_lead = 50 if args.mode == "smoke" else args.lead_budget
    b_tart = 40 if args.mode == "smoke" else args.tartarus_budget

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype = get_amp_dtype(device, True)

    print(
        f"[3D-Docking] mode={args.mode} | suites={suites} | gm_targets={gm_targets} | "
        f"tart_targets={tart_targets} | models={models_run} | seeds={seeds} | device={device}",
        flush=True,
    )

    safe_data = root / "safe_data"
    safe_exp = root / "safe_exp"
    ext_dir = root / "ext_models"
    xl_dir = root / "b2_scaling_xl"

    # Load ZINC250k GPU novelty & circles evaluator
    t0 = time.time()
    zinc_eval = Zinc250kNoveltyAndCirclesEvaluator(ext_dir / "geam_eval_data", device=device)
    print(f"[3D-Docking] ZINC250k novelty matrix ready ({zinc_eval.stock_f.shape[0]:,} mols) in {time.time()-t0:.1f}s", flush=True)

    # Load B2-Base (15.43M) & B2-XL (86.89M)
    vocab_json = json.loads((safe_data / "vocab_3k.json").read_text(encoding="utf-8"))
    meta = extract_template_port_metadata(vocab_json)
    bk_counts, tot_ports, _, static_feats = precompute_vocab_port_vectors(meta)
    rings_set = set((safe_exp / "config" / "trained-token.ring").read_text(encoding="utf-8").splitlines()[:300])
    raw_merges = [json.loads(ln) for ln in (safe_exp / "config" / "merges.jsonl").read_text(encoding="utf-8").splitlines()]
    merge_freqs = {rule: int(freq) for _, rule, freq, _ in raw_merges[:2663]}

    with gzip.open(safe_data / "aligned_valid.pkl.gz", "rb") as gz:
        val_sp = pickle.load(gz)
    emp_lens = [len(r["tids"]) for r in val_sp[:20000] if 3 <= len(r["tids"]) <= 20]

    b2_map: dict[str, B2Bundle] = {}
    if "b2_base" in models_run:
        ck1 = torch.load(safe_data / "model1_best.pt", map_location=device, weights_only=True)
        c1 = MODEL_PRESETS[ck1["preset"]]
        m1_b = MaskedSetDiffusion(len(vocab_json), c1["m1_d"], c1["m1_heads"], c1["m1_layers"], static_frag_feats=static_feats).to(device)
        m1_b.load_state_dict(ck1["state_dict"])
        m1_b.eval()
        ck2 = torch.load(safe_data / "model2_best.pt", map_location=device, weights_only=True)
        c2 = MODEL_PRESETS[ck2["preset"]]
        m2_b = PortPointerAssembler(len(vocab_json), c2["m2_d"], c2["m2_layers"], c2["m2_heads"]).to(device)
        m2_b.load_state_dict(ck2["state_dict"])
        m2_b.eval()
        b2_map["b2_base"] = B2Bundle("B2-Base (15.4M)", m1_b, m2_b, vocab_json, meta, bk_counts, tot_ports, rings_set, merge_freqs, emp_lens, device, amp_enabled, amp_dtype)

    if "b2_xl" in models_run:
        cxl = MODEL_PRESETS["xl"]
        m1_x = MaskedSetDiffusion(len(vocab_json), cxl["m1_d"], cxl["m1_heads"], cxl["m1_layers"], static_frag_feats=static_feats).to(device)
        m1_x.load_state_dict(torch.load(xl_dir / "b2_xl_model1_best.pt", map_location=device, weights_only=True)["state_dict"])
        m1_x.eval()
        m2_x = PortPointerAssembler(len(vocab_json), cxl["m2_d"], cxl["m2_layers"], cxl["m2_heads"]).to(device)
        m2_x.load_state_dict(torch.load(xl_dir / "b2_xl_model2_best.pt", map_location=device, weights_only=True)["state_dict"])
        m2_x.eval()
        b2_map["b2_xl"] = B2Bundle("B2-XL (86.9M)", m1_x, m2_x, vocab_json, meta, bk_counts, tot_ports, rings_set, merge_freqs, emp_lens, device, amp_enabled, amp_dtype)

    gm_bundle = (
        GenMolV2Bundle(ext_dir, device=device)
        if ("genmol_v2" in models_run or "genmol_v2_aligned" in models_run)
        else None
    )
    sg_bundle = SafeGPT3DBundle(ext_dir, device=device) if "safe_gpt" in models_run else None

    rv_ctx = None
    if "reinvent4" in models_run or "lstm_hc" in models_run:
        rv_dir = ext_dir / "reinvent" / "data"
        rv_voc = ReinventVocab(rv_dir / "Voc")
        rv_sd = torch.load(rv_dir / "Prior.ckpt", map_location=device, weights_only=True)
        rv_ctx = (rv_voc, rv_sd)

    geam_init_vocab: list[tuple[str, float]] = []
    if "geam" in models_run:
        geam_init_vocab = build_zero_leakage_geam_vocab(zinc_eval.random_seed_pool, max_init=250)
        print(f"[3D-Docking] GEAM zero-leakage BRICS motif vocab ready ({len(geam_init_vocab)} motifs)", flush=True)

    ga_mods = None
    if "graphga" in models_run:
        g_path = str(ext_dir / "graph_ga")
        if g_path not in sys.path:
            sys.path.insert(0, g_path)
        import crossover as ga_co
        import mutate as ga_mu
        ga_mods = (ga_co, ga_mu)

    # Load actives.csv for GenMol Lead Optimization & docking.csv percentiles for Tartarus
    genmol_dock_dir = ext_dir / "GenMol" / "scripts" / "exps" / "lead" / "docking"
    actives_df = pd.read_csv(genmol_dock_dir / "actives.csv")

    tart_dir = ext_dir / "Tartarus"
    tart_ref_top1pct: dict[str, float] = {}
    tart_ga_pools: dict[str, list[str]] = {}
    if "tartarus" in suites and tart_targets:
        df_t = pd.read_csv(tart_dir / "datasets" / "docking.csv")
        col_map = {c.strip().lower(): c for c in df_t.columns}
        smi_c = col_map.get("smiles", df_t.columns[0])
        for tt in tart_targets:
            tc = col_map.get(tt) or col_map.get(f"{tt} score") or next(v for k, v in col_map.items() if tt in k)
            valid_sub = df_t[df_t[tc] < 0.0].sort_values(by=tc, ascending=True)  # most negative = strongest
            tart_ref_top1pct[tt] = float(np.percentile(valid_sub[tc].values, 1.0))
            # GraphGA starting candidates sampled from bottom/median 80% (excluding top-20% binders, matching Tartarus GB-GA protocol)
            lower80 = valid_sub.iloc[int(0.20 * len(valid_sub)):][smi_c].astype(str).tolist()
            tart_ga_pools[tt] = random.Random(2025).sample(lower80, min(1500, len(lower80)))
        print(f"[3D-Docking] Tartarus Top-1% thresholds (kcal/mol): {tart_ref_top1pct}", flush=True)

    # Load or initialize incremental report JSON
    if report_path.is_file():
        report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        report = {
            "config": {
                "mode": args.mode,
                "hit_budget": b_hit,
                "lead_budget": b_lead,
                "tartarus_budget": b_tart,
                "seeds": seeds,
            },
            "genmol_lead_opt": {},
            "genmol_hit_gen": {},
            "tartarus_docking": {},
        }

    def _save() -> None:
        tmp = report_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(report_path)

    # Keep persistent docking worker pools per target during the run
    cache_dir = root / "docking_cache_3d"
    cache_dir.mkdir(parents=True, exist_ok=True)
    gm_dockers: dict[str, ParallelGenMolDocker] = {}
    tart_dockers: dict[str, ParallelTartarusDocker] = {}

    def _get_gm_docker(tgt: str) -> ParallelGenMolDocker:
        if tgt not in gm_dockers:
            gm_dockers[tgt] = ParallelGenMolDocker(
                genmol_dock_dir, tgt, max_workers=args.workers, cpu_per_job=1,
                cache_path=(cache_dir / f"genmol_{tgt}.json"),
            )
        return gm_dockers[tgt]

    def _get_tart_docker(tgt: str) -> ParallelTartarusDocker:
        if tgt not in tart_dockers:
            nw = max(1, args.workers // 2)
            tart_dockers[tgt] = ParallelTartarusDocker(
                tart_dir, tgt, max_workers=nw, cpu_per_job=2,
                cache_path=(cache_dir / f"tartarus_{tgt}.json"),
            )
        return tart_dockers[tgt]

    try:
        # SEED-OUTER LOOP -> Full 1-seed table across all assigned targets/models finishes first!
        for sd in seeds:
            sd_key = str(sd)
            print(f"\n==================== STARTING SEED {sd} ====================", flush=True)

            # ------------------------------------------------------------------
            # A. Official GenMol (ICML 2025 Table 4) Goal-Directed Lead Optimization
            # ------------------------------------------------------------------
            if "genmol_lead" in suites and gm_targets:
                lead_idxs = [0] if args.mode == "smoke" else [0, 1, 2]
                lead_deltas = [0.4] if args.mode == "smoke" else [0.4, 0.6]
                for tgt in gm_targets:
                    sub_act = actives_df[actives_df["target"] == tgt]
                    dk = _get_gm_docker(tgt)
                    for s_idx in lead_idxs:
                        st_smi = str(sub_act["smiles"].iloc[s_idx])
                        st_ds = float(sub_act["DS"].iloc[s_idx])
                        for delta in lead_deltas:
                            t_key = f"{tgt}_idx{s_idx}_sim{delta:.1f}"
                            report["genmol_lead_opt"].setdefault(
                                t_key,
                                {"target": tgt, "start_mol_idx": s_idx, "start_smiles": st_smi, "start_ds": st_ds, "sim_thr": delta, "models": {}},
                            )
                            for mk in models_run:
                                m_dict = report["genmol_lead_opt"][t_key]["models"].setdefault(mk, {"per_seed": {}})
                                if sd_key in m_dict["per_seed"]:
                                    continue
                                r_out = run_lead_opt_single(
                                    mk, b2_map, gm_bundle, sg_bundle, rv_ctx, ga_mods,
                                    ext_dir, geam_init_vocab, device, dk,
                                    start_smiles=st_smi, start_prop=st_ds, sim_thr=delta, seed=sd, budget=b_lead,
                                )
                                m_dict["per_seed"][sd_key] = r_out
                                _save()
                                dk.flush_cache()
                                tag_ds = f"{r_out['best_vina_kcal']:.2f} kcal/mol" if r_out["succeeded"] else "FAIL"
                                print(
                                    f"[LeadOpt | seed={sd} | {t_key} (seed_kcal=-{st_ds:.1f}) | {mk}] "
                                    f"{tag_ds} (leads={r_out['num_valid_optimized_leads']}, {r_out['wall_seconds']:.1f}s)",
                                    flush=True,
                                )

            # ------------------------------------------------------------------
            # B. Official GenMol / MOOD / GEAM 5-Target De Novo Hit Generation
            # ------------------------------------------------------------------
            if "genmol_hit" in suites and gm_targets:
                for tgt in gm_targets:
                    dk = _get_gm_docker(tgt)
                    report["genmol_hit_gen"].setdefault(tgt, {"hit_threshold_ds": GENMOL_HIT_THRESHOLDS[tgt], "models": {}})
                    for mk in models_run:
                        m_dict = report["genmol_hit_gen"][tgt]["models"].setdefault(mk, {"per_seed": {}})
                        if sd_key in m_dict["per_seed"]:
                            continue
                        r_out = run_genmol_hit_single(
                            mk, tgt, b2_map, gm_bundle, sg_bundle, rv_ctx, ga_mods,
                            ext_dir, geam_init_vocab, device, dk, zinc_eval, seed=sd, budget=b_hit,
                        )
                        m_dict["per_seed"][sd_key] = r_out
                        _save()
                        dk.flush_cache()
                        print(
                            f"[GenMol-Hit | seed={sd} | {tgt} | {mk}] "
                            f"NovelHit={r_out['novel_hit_ratio_pct']:.2f}% (StrictSA4={r_out['strict_sa4_novel_hit_ratio_pct']:.2f}%, "
                            f"UniqHitScaf={r_out['novel_hit_unique_scaffolds']}) | Top5%DS={r_out['novel_top5pct_ds']:.2f} "
                            f"| #Circles={r_out['ncircles_hits']} | ({r_out['wall_seconds']:.1f}s)",
                            flush=True,
                        )

            # ------------------------------------------------------------------
            # C. Official Tartarus (NeurIPS 2023) 3-Target Protein-Ligand Design
            # ------------------------------------------------------------------
            if "tartarus" in suites and tart_targets:
                for tgt in tart_targets:
                    tdk = _get_tart_docker(tgt)
                    report["tartarus_docking"].setdefault(
                        tgt, {"dataset_top1pct_threshold_kcal": tart_ref_top1pct[tgt], "models": {}}
                    )
                    for mk in models_run:
                        m_dict = report["tartarus_docking"][tgt]["models"].setdefault(mk, {"per_seed": {}})
                        prev_b = int(m_dict["per_seed"].get(sd_key, {}).get("max_budget_evaluated", m_dict["per_seed"].get(sd_key, {}).get("budget", 0))) if sd_key in m_dict["per_seed"] else 0
                        if prev_b >= b_tart:
                            continue
                        r_out = run_tartarus_single(
                            mk, tgt, b2_map, gm_bundle, sg_bundle, rv_ctx, ga_mods,
                            ext_dir, geam_init_vocab, device, tdk,
                            tart_ga_seed_pool=tart_ga_pools[tgt],
                            ref_top1pct_kcal=tart_ref_top1pct[tgt],
                            zinc_eval=zinc_eval,
                            seed=sd,
                            budget=b_tart,
                        )
                        m_dict["per_seed"][sd_key] = r_out
                        _save()
                        tdk.flush_cache()
                        b_hi = r_out.get("by_budget", {}).get(str(b_tart), r_out)
                        print(
                            f"[Tartarus | seed={sd} | {tgt} | {mk}] "
                            f"500-Top10={r_out['top10_mean_vina_kcal']:.2f} | {b_tart}-Top10={b_hi['top10_mean_vina_kcal']:.2f} "
                            f"({b_tart}-Top1={b_hi['top1_vina_kcal']:.2f} kcal/mol) "
                            f"| 17-FilterPass={b_hi['tartarus_17filter_pass_rate']*100:.1f}% "
                            f"| NovTop1%Hits@{b_tart}={b_hi['novel_top1pct_hit_count']} "
                            f"| ({r_out['wall_seconds']:.1f}s)",
                            flush=True,
                        )
                    # Close finished Tartarus target pool to keep RAM clean across seeds if needed
    finally:
        for d in gm_dockers.values():
            d.close()
        for d in tart_dockers.values():
            d.close()

    print("\n[3D-Docking] ALL ASSIGNED SUITES & SEEDS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
