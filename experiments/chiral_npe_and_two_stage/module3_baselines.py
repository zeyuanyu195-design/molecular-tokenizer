"""Unified External & Internal Baseline Adapters for Module 3 Chirality Benchmarks.

Provides a clean, zero-variant-soup interface across:
  - `PrimaryNPEAdapter`: wraps either `M1` (`Orig-NPE Graph DiT` control), `M2` (`Chiral-NPE Graph DiT`),
    `M3` (`Chiral-NPE Two-Stage`), or `M4` (`Port-NPE Two-Stage`) — used for ONLY ONE winning `Ours`
    model plus `Orig-NPE (M1)` control.
  - `OfficialPNASReinventAdapter`: loads `aspuru-guzik-group/stereogeneration/data/Prior_{stereo,nonstereo}.ckpt`
    and `Voc_{stereo,nonstereo}` (*PNAS Nexus*, Nov 2025) for RL optimization & scaffold analog generation.
  - `OfficialPNASJanusAdapter`: SELFIES evolutionary mutation/crossover with `stereo=True` vs `stereo=False`
    (*PNAS Nexus*, Nov 2025 `stereogeneration/janus`).
  - `ExternalFoundationAdapters`: wraps `DemoDiff-0.7B` (`740M` Official `Orig-NPE`), `NV-GenMol-v2` (`89M`),
    and `SAFE-GPT` (`87M`) under strictly matched oracle call budgets and scaffold constraints.
"""
from __future__ import annotations

import copy
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger

from batched_inference import batched_plusplus_decode, batched_sample_fragment_sets
from chiral_npe_models import (
    ChiralFactorizedMarginalDiffusion,
    ChiralGraphDiTSingleStage,
    PermEquivariantChiralEdgeGraphDiT,
    sample_chiral_graphdit_batch,
)
from codec_chiral_npe import ChiralNPECodec
from models import MaskedSetDiffusion, PortPointerAssembler
from run_h100_overnight_master import encode_ported_anchor_to_vocab_ids

RDLogger.DisableLog("rdApp.*")


# ==============================================================================
# 1. Official PNAS Nexus (2025) `REINVENT (Stereo vs Non-Stereo)` (`Prior_*.ckpt`)
# ==============================================================================

class PNASReinventVocab:
    def __init__(self, voc_path: Path, max_length: int = 140):
        self.special_tokens = ["EOS", "GO"]
        chars = sorted(set(voc_path.read_text(encoding="utf-8").split()))
        self.chars = chars + self.special_tokens
        self.vocab_size = len(self.chars)
        self.vocab = {c: i for i, c in enumerate(self.chars)}
        self.reversed_vocab = {i: c for i, c in enumerate(self.chars)}
        self.max_length = max_length

    def tokenize(self, smi: str, include_eos: bool = True) -> list[str] | None:
        s = smi.replace("Cl", "L").replace("Br", "R")
        parts = re.split(r"(\[[^\[\]]{1,6}\])", s)
        toks: list[str] = []
        for p in parts:
            if not p:
                continue
            if p.startswith("["):
                toks.append(p)
            else:
                toks.extend(list(p))
        if include_eos:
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


class PNASReinventMultiGRU(nn.Module):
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

    def sample(
        self,
        voc: PNASReinventVocab,
        batch_size: int,
        device: torch.device,
        max_len: int = 120,
        prefix_ids: list[int] | None = None,
        temp: float = 1.0,
        forbid_first_new_eos: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        go_id = voc.vocab["GO"]
        eos_id = voc.vocab["EOS"]
        x = torch.full((batch_size,), go_id, dtype=torch.long, device=device)
        h = [torch.zeros((batch_size, 512), device=device) for _ in range(3)]
        finished = torch.zeros((batch_size,), dtype=torch.bool, device=device)
        seqs = []
        log_probs = torch.zeros((batch_size,), device=device)

        pref = prefix_ids or []
        for t in range(max_len):
            logits, h = self.step(x, h)
            logits = logits / max(0.2, temp)
            if forbid_first_new_eos and t == len(pref):
                logits = logits.clone()
                logits[:, eos_id] = -1e9
            lp = F.log_softmax(logits, dim=-1)
            pr = F.softmax(logits, dim=-1)
            if t < len(pref):
                nxt = torch.full((batch_size,), int(pref[t]), dtype=torch.long, device=device)
            else:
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

    def log_likelihood(self, voc: PNASReinventVocab, target_seqs: torch.Tensor) -> torch.Tensor:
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


class OfficialPNASReinventAdapter:
    """Official `aspuru-guzik-group/stereogeneration` REINVENT baseline (`stereo=True` vs `False`)."""

    def __init__(self, stereogen_root: Path, stereo: bool, device: torch.device):
        self.stereo = bool(stereo)
        self.device = device
        tag = "stereo" if stereo else "nonstereo"
        self.voc = PNASReinventVocab(stereogen_root / "data" / f"Voc_{tag}")
        self.prior = PNASReinventMultiGRU(self.voc.vocab_size).to(device)
        ck = torch.load(stereogen_root / "data" / f"Prior_{tag}.ckpt", map_location=device, weights_only=True)
        self.prior.load_state_dict(ck)
        self.prior.eval()
        for p in self.prior.parameters():
            p.requires_grad_(False)

    def run_optimization(
        self,
        batch_oracle_fn: Callable[[list[str | None]], list[float]],
        total_budget: int,
        batch_size: int = 60,
        sigma: float = 50.0,
        lr: float = 5e-4,
        seed: int = 101,
        init_seed_and_scores: list[tuple[str, float]] | None = None,
        forbid_s2d_set: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        agent = copy.deepcopy(self.prior).to(self.device)
        agent.train()
        for p in agent.parameters():
            p.requires_grad_(True)
        opt = torch.optim.Adam(agent.parameters(), lr=lr)

        # Official `stereogeneration/reinvent/train_agent.py` lines 83-109 starting_df warm-start
        # (updates Agent on `starting_df` BEFORE `results` logging begins, so 0 seed molecules enter `results`!)
        if init_seed_and_scores:
            eos_id = self.voc.vocab["EOS"]
            warm_seqs: list[np.ndarray] = []
            warm_ys: list[float] = []
            for s_raw, sc_val in init_seed_and_scores:
                mw = Chem.MolFromSmiles(s_raw) if s_raw else None
                if mw is None:
                    continue
                sw = Chem.MolToSmiles(mw, canonical=True, isomericSmiles=self.stereo)
                tk = self.voc.tokenize(sw, include_eos=True)
                if tk is not None:
                    warm_seqs.append(self.voc.encode(tk))
                    warm_ys.append(float(sc_val))
            if len(warm_seqs) >= 4:
                max_l = max(len(a) for a in warm_seqs)
                pad_mat = np.full((len(warm_seqs), max_l), eos_id, dtype=np.int64)
                for row_i, arr in enumerate(warm_seqs):
                    pad_mat[row_i, : len(arr)] = arr
                seq_t = torch.from_numpy(pad_mat).to(self.device)
                agent_lp0 = agent.log_likelihood(self.voc, seq_t)
                with torch.no_grad():
                    prior_lp0 = self.prior.log_likelihood(self.voc, seq_t)
                y_t = torch.tensor(warm_ys, dtype=torch.float32, device=self.device)
                if y_t.max() > y_t.min():
                    norm_y0 = (y_t - y_t.min()) / (y_t.max() - y_t.min() + 1e-6)
                else:
                    norm_y0 = torch.zeros_like(y_t)
                aug_lp0 = prior_lp0 + sigma * norm_y0
                loss0 = torch.pow(aug_lp0 - agent_lp0, 2).mean() - 5e3 * (1.0 / agent_lp0.clamp(max=-1.0)).mean()
                opt.zero_grad(set_to_none=True)
                loss0.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 3.0)
                opt.step()

        banned_2d = set(forbid_s2d_set or ())
        evaluated: list[tuple[str, float]] = []
        while len(evaluated) < total_budget:
            cur_b = min(batch_size, total_budget - len(evaluated))
            seqs, agent_lp = agent.sample(self.voc, cur_b, self.device)
            with torch.no_grad():
                prior_lp = self.prior.log_likelihood(self.voc, seqs)

            raw_smis: list[str | None] = []
            for i in range(cur_b):
                s = self.voc.decode(seqs[i].detach().cpu().numpy())
                m = Chem.MolFromSmiles(s) if s else None
                if m is None:
                    raw_smis.append(None)
                else:
                    s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                    siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=self.stereo)
                    raw_smis.append(siso if ("." not in siso and s2d not in banned_2d) else None)

            scores = batch_oracle_fn(raw_smis)
            for s, sc in zip(raw_smis, scores):
                evaluated.append((s or "", float(sc)))

            sc_t = torch.tensor(scores, dtype=torch.float32, device=self.device)
            if sc_t.max() > sc_t.min():
                norm_s = (sc_t - sc_t.min()) / (sc_t.max() - sc_t.min() + 1e-6)
            else:
                norm_s = torch.zeros_like(sc_t)
            augmented_lp = prior_lp + sigma * norm_s
            loss = torch.pow(augmented_lp - agent_lp, 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            opt.step()
        return evaluated[:total_budget]

    @torch.no_grad()
    def sample_scaffold_analogs(self, eutomer_core_smi: str, n_samples: int, seed: int = 101) -> list[str | None]:
        torch.manual_seed(seed)
        rng = random.Random(seed)
        m = Chem.MolFromSmiles(eutomer_core_smi)
        if m is None:
            return [None] * n_samples
        # Collect open-valence rooted SMILES where appending an R-group at the end forms a valid supergraph
        # preserving `m` AND we forbid `<EOS>` at the first token after the prefix (`0%` verbatim `<EOS>` copies!).
        valid_prefixes: list[list[int]] = []
        seen_s: set[str] = set()
        for stereo_try in ([self.stereo, False] if self.stereo else [False]):
            for r_idx in range(m.GetNumAtoms()):
                s_cand = Chem.MolToSmiles(m, rootedAtAtom=r_idx, canonical=True, isomericSmiles=stereo_try)
                if s_cand in seen_s:
                    continue
                seen_s.add(s_cand)
                m_test = Chem.MolFromSmiles(s_cand + "C")
                if m_test is None or not m_test.HasSubstructMatch(m, useChirality=stereo_try):
                    continue
                toks = self.voc.tokenize(s_cand, include_eos=False)
                if toks is not None:
                    valid_prefixes.append(list(self.voc.encode(toks)))
            if valid_prefixes:
                break
        if not valid_prefixes:
            s_fb = Chem.MolToSmiles(m, canonical=True, isomericSmiles=self.stereo)
            toks = self.voc.tokenize(s_fb, include_eos=False)
            if toks is None:
                toks = self.voc.tokenize(Chem.MolToSmiles(m, canonical=True, isomericSmiles=False), include_eos=False)
            valid_prefixes = [list(self.voc.encode(toks))] if toks is not None else [[]]

        out: list[str | None] = []
        per_p = max(1, (n_samples + len(valid_prefixes[:4]) - 1) // len(valid_prefixes[:4]))
        for p_idx, pref_ids in enumerate(valid_prefixes[:4]):
            need_p = min(per_p, n_samples - len(out))
            if need_p <= 0:
                break
            seqs, _ = self.prior.sample(
                self.voc,
                need_p,
                self.device,
                max_len=min(130, len(pref_ids) + 28),
                prefix_ids=pref_ids,
                temp=1.05,
                forbid_first_new_eos=True,
            )
            for i in range(need_p):
                s = self.voc.decode(seqs[i].cpu().numpy())
                mm = Chem.MolFromSmiles(s) if s else None
                out.append(Chem.MolToSmiles(mm, canonical=True, isomericSmiles=True) if (mm and "." not in s) else None)
        while len(out) < n_samples:
            pref_ids = rng.choice(valid_prefixes[:4])
            seqs, _ = self.prior.sample(
                self.voc, 1, self.device, max_len=min(130, len(pref_ids) + 28),
                prefix_ids=pref_ids, temp=1.05, forbid_first_new_eos=True,
            )
            s = self.voc.decode(seqs[0].cpu().numpy())
            mm = Chem.MolFromSmiles(s) if s else None
            out.append(Chem.MolToSmiles(mm, canonical=True, isomericSmiles=True) if (mm and "." not in s) else None)
        return out[:n_samples]


# ==============================================================================
# 2. Official PNAS Nexus (2025) `JANUS (Stereo vs Non-Stereo)` (SELFIES GA)
# ==============================================================================

class OfficialPNASJanusAdapter:
    """SELFIES evolutionary baseline matching `stereogeneration/janus` (`stereo=True` vs `False`)."""

    def __init__(self, stereogen_root: Path, stereo: bool):
        import selfies as sf
        self.sf = sf
        self.stereo = bool(stereo)
        npz_name = "isoalphabet.npz" if stereo else "alphabet.npz"
        npz_p = stereogen_root / "data" / npz_name
        if npz_p.is_file():
            arr = np.load(npz_p, allow_pickle=True)
            key = list(arr.keys())[0]
            raw_alpha = [str(x) for x in arr[key].tolist()]
            self.alphabet = [t for t in raw_alpha if t.startswith("[") and "nop" not in t.lower()]
        else:
            self.alphabet = list(sf.get_semantic_robust_alphabet())
        if not self.stereo:
            self.alphabet = [t for t in self.alphabet if "@" not in t and "/" not in t and "\\" not in t]
        if not self.alphabet:
            self.alphabet = ["[C]", "[=C]", "[N]", "[O]", "[F]", "[S]", "[Ring1]", "[Branch1]"]

    def _to_smi(self, smi: str) -> str | None:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        return Chem.MolToSmiles(m, canonical=True, isomericSmiles=self.stereo)

    def _mutate_selfies(self, smi: str, rng: random.Random, n_edits: int = 2, keep_prefix_ratio: float = 0.0) -> str | None:
        s_in = self._to_smi(smi)
        if not s_in:
            return None
        try:
            sf_str = self.sf.encoder(s_in)
            toks = list(self.sf.split_selfies(sf_str))
        except Exception:
            return None
        if not toks:
            return None
        min_idx = int(len(toks) * keep_prefix_ratio)
        for _ in range(n_edits):
            op = rng.choice(["insert", "replace", "append"])
            tok = rng.choice(self.alphabet)
            if op == "append" or min_idx >= len(toks):
                toks.append(tok)
            elif op == "insert":
                pos = rng.randint(min_idx, len(toks))
                toks.insert(pos, tok)
            else:
                pos = rng.randint(min_idx, len(toks) - 1)
                toks[pos] = tok
        try:
            dec = self.sf.decoder("".join(toks))
            m = Chem.MolFromSmiles(dec) if dec else None
            if m is None:
                return None
            out_s = Chem.MolToSmiles(m, canonical=True, isomericSmiles=self.stereo)
            return out_s if "." not in out_s else None
        except Exception:
            return None

    def _crossover_selfies(self, s1: str, s2: str, rng: random.Random) -> str | None:
        c1, c2 = self._to_smi(s1), self._to_smi(s2)
        if not c1 or not c2:
            return None
        try:
            t1 = list(self.sf.split_selfies(self.sf.encoder(c1)))
            t2 = list(self.sf.split_selfies(self.sf.encoder(c2)))
            if len(t1) < 2 or len(t2) < 2:
                return None
            p1 = rng.randint(1, len(t1) - 1)
            p2 = rng.randint(1, len(t2) - 1)
            dec = self.sf.decoder("".join(t1[:p1] + t2[p2:]))
            m = Chem.MolFromSmiles(dec) if dec else None
            if m is None:
                return None
            out_s = Chem.MolToSmiles(m, canonical=True, isomericSmiles=self.stereo)
            return out_s if "." not in out_s else None
        except Exception:
            return None

    def run_optimization(
        self,
        batch_oracle_fn: Callable[[list[str | None]], list[float]],
        seed_pool: list[str],
        total_budget: int,
        batch_size: int = 60,
        seed: int = 101,
        init_seed_and_scores: list[tuple[str, float]] | None = None,
        forbid_s2d_set: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        rng = random.Random(seed)
        banned_2d = set(forbid_s2d_set or ())
        for s0 in seed_pool:
            m0 = Chem.MolFromSmiles(s0) if s0 else None
            if m0 is not None:
                banned_2d.add(Chem.MolToSmiles(m0, canonical=True, isomericSmiles=False))

        if init_seed_and_scores is not None:
            parent_pool: list[tuple[str, float]] = [
                (self._to_smi(s) or "", float(sc)) for s, sc in init_seed_and_scores if s and self._to_smi(s)
            ]
        else:
            init_cands = [self._to_smi(s) for s in seed_pool[:batch_size]]
            parent_pool = [(s, 0.0) for s in init_cands if s]

        evaluated: list[tuple[str, float]] = []
        seen = {s for s, _ in parent_pool if s}

        while len(evaluated) < total_budget:
            need = min(batch_size, total_budget - len(evaluated))
            combined = parent_pool + evaluated
            elites = [s for s, _sc in sorted(combined, key=lambda x: x[1], reverse=True) if s][:24]
            if not elites:
                elites = [self._to_smi(s) for s in seed_pool[:16] if self._to_smi(s)]
            cands: list[str | None] = []
            attempts = 0
            while len(cands) < need and attempts < need * 10:
                attempts += 1
                if len(elites) >= 2 and rng.random() < 0.35:
                    p1, p2 = rng.sample(elites, 2)
                    ch = self._crossover_selfies(p1, p2, rng)
                else:
                    ch = self._mutate_selfies(rng.choice(elites), rng, n_edits=rng.randint(1, 3))
                if ch and ch not in seen:
                    mc = Chem.MolFromSmiles(ch)
                    s2d = Chem.MolToSmiles(mc, canonical=True, isomericSmiles=False) if mc is not None else ""
                    if s2d and s2d not in banned_2d:
                        seen.add(ch)
                        cands.append(ch)
            while len(cands) < need:
                ch = self._mutate_selfies(rng.choice(elites), rng, n_edits=3)
                mc = Chem.MolFromSmiles(ch) if ch else None
                s2d = Chem.MolToSmiles(mc, canonical=True, isomericSmiles=False) if mc is not None else ""
                cands.append(ch if (s2d and s2d not in banned_2d) else None)
            scs = batch_oracle_fn(cands[:need])
            for s, sc in zip(cands[:need], scs):
                evaluated.append((s or "", float(sc)))
        return evaluated[:total_budget]

    def sample_scaffold_analogs(self, eutomer_core_smi: str, n_samples: int, seed: int = 101) -> list[str | None]:
        rng = random.Random(seed)
        m = Chem.MolFromSmiles(eutomer_core_smi)
        if m is None:
            return [None] * n_samples
        core_nh = m.GetNumHeavyAtoms()
        rooted_variants: list[str] = []
        for r_idx in range(m.GetNumAtoms()):
            sc = Chem.MolToSmiles(m, rootedAtAtom=r_idx, canonical=True, isomericSmiles=self.stereo)
            mt = Chem.MolFromSmiles(sc + "C")
            if mt is not None and mt.HasSubstructMatch(m, useChirality=self.stereo) and sc not in rooted_variants:
                rooted_variants.append(sc)
        if not rooted_variants:
            s_fb = self._to_smi(eutomer_core_smi)
            if s_fb:
                rooted_variants.append(s_fb)
        if not rooted_variants:
            return [None] * n_samples

        heavy_toks = [t for t in self.alphabet if any(ch in t for ch in ("C", "N", "O", "F", "S", "Cl", "Br"))] or self.alphabet
        out: list[str | None] = []
        for _ in range(n_samples):
            base_s = rng.choice(rooted_variants)
            grown = None
            for _try in range(4):
                try:
                    toks = list(self.sf.split_selfies(self.sf.encoder(base_s)))
                    for _k in range(rng.randint(2, 5)):
                        toks.append(rng.choice(heavy_toks if _k == 0 else self.alphabet))
                    dec = self.sf.decoder("".join(toks))
                    mm = Chem.MolFromSmiles(dec) if dec else None
                    if mm is not None and mm.GetNumHeavyAtoms() > core_nh:
                        cand_iso = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=self.stereo)
                        if "." not in cand_iso:
                            grown = cand_iso
                            break
                except Exception:
                    continue
            if grown is None:
                grown = self._mutate_selfies(base_s, rng, n_edits=rng.randint(2, 5), keep_prefix_ratio=0.92)
            out.append(grown)
        return out


# ==============================================================================
# 3. Unified NPE Adapter (`M1` Achiral Control or Single Winning `Ours` Model)
# ==============================================================================

class UnifiedNPEModelAdapter:
    """Runs goal-directed motif-anchored generation & clinical scaffold analog completion for:
       - `M1`: `Orig-NPE + Single-Stage Graph DiT` (achiral NPE control)
       - `M2`: `Chiral-NPE + Single-Stage Graph DiT`
       - `M3`: `Chiral-NPE + Two-Stage Motif-Set DiT + Chiral Edge DiT`
       - `M4`: `Port-NPE + Two-Stage Motif-Set DiT + Bijective Port Pointer`
    """

    def __init__(
        self,
        arch_key: str,
        codec: ChiralNPECodec,
        free_val_table: np.ndarray,
        emp_lens_chiral: list[int],
        device: torch.device,
        amp_enabled: bool,
        amp_dtype: torch.dtype,
        diff: ChiralFactorizedMarginalDiffusion | None = None,
        single_model: ChiralGraphDiTSingleStage | None = None,
        m3_s1: MaskedSetDiffusion | None = None,
        m3_s2: PermEquivariantChiralEdgeGraphDiT | None = None,
        sample_unported_fn: Callable | None = None,
        # Optional M4 fields
        m4_s1: MaskedSetDiffusion | None = None,
        m4_s2: PortPointerAssembler | None = None,
        ported_meta: list[dict[str, Any]] | None = None,
        bk_counts: np.ndarray | None = None,
        tot_ports: np.ndarray | None = None,
        emp_lens_port: list[int] | None = None,
        rings_set: set[str] | None = None,
        merge_freqs: dict[str, int] | None = None,
        ported_vmap: dict[str, int] | None = None,
    ):
        self.arch_key = arch_key  # 'M1', 'M2', 'M3', or 'M4'
        self.codec = codec
        self.free_val_table = free_val_table
        self.motif_free_val_sums = free_val_table.sum(axis=1)
        self.emp_lens_chiral = emp_lens_chiral
        self.device = device
        self.amp_enabled = amp_enabled
        self.amp_dtype = amp_dtype
        self.diff = diff
        self.single_model = single_model
        self.m3_s1 = m3_s1
        self.m3_s2 = m3_s2
        self.sample_unported_fn = sample_unported_fn
        self.m4_s1 = m4_s1
        self.m4_s2 = m4_s2
        self.ported_meta = ported_meta
        self.bk_counts = bk_counts
        self.tot_ports = tot_ports
        self.emp_lens_port = emp_lens_port or emp_lens_chiral
        self.rings_set = rings_set or set()
        self.merge_freqs = merge_freqs or {}
        self.ported_vmap = ported_vmap or {}

    def _decode_chiral_graphs(self, graphs: list[tuple[list[int], list[Any]]]) -> list[str | None]:
        strip = (self.arch_key == "M1")
        out: list[str | None] = []
        for nt, ed in graphs:
            if strip:
                # Exact `Orig-NPE` (`graphbpe.py` line 657): `(0, 0)` edge slots, internal motif tags untouched
                ed_c = [(i, j, (1 if bt in (3, 4) else bt), pi, pj, 0, 0) for (i, j, bt, pi, pj, _si, _sj) in ed]
                siso, _s2d, is_st = self.codec.decode_to_tuple(nt, ed_c)
                out.append(siso if (is_st and siso) else None)
            else:
                siso, _s2d, is_st = self.codec.decode_to_tuple(nt, ed)
                out.append(siso if (is_st and siso) else None)
        return out

    def _extract_elite_chiral_subgraphs(self, elites: list[str], rng: random.Random) -> list[dict[str, Any]]:
        subs: list[dict[str, Any]] = []
        for sm in elites[:18]:
            enc = self.codec.encode(sm)
            if enc is None or len(enc["node_types"]) < 2:
                continue
            nt = enc["node_types"]
            ed = enc["edges"]
            # Prefer motifs >= 3 atoms or connected motif pairs preserving boundary chiral slots!
            if len(ed) >= 1 and rng.random() < 0.55:
                i0, j0, bt0, pi0, pj0, si0, sj0 = rng.choice(ed)
                if self.arch_key == "M1":
                    bt0 = 1 if bt0 in (3, 4) else bt0
                    si0 = sj0 = 0
                subs.append({
                    "node_types": [nt[i0], nt[j0]],
                    "edges": [(0, 1, bt0, pi0, pj0, si0, sj0)],
                    "lock_internal_edges": True,
                    "base_L": len(nt),
                })
            else:
                big = [v for v in nt if self.codec.cached_mols[v].GetNumAtoms() >= 3]
                vid = rng.choice(big) if big else rng.choice(nt)
                subs.append({
                    "node_types": [vid],
                    "edges": [],
                    "lock_internal_edges": False,
                    "base_L": len(nt),
                })
        return subs

    def run_optimization(
        self,
        batch_oracle_fn: Callable[[list[str | None]], list[float]],
        seed_pool: list[str],
        total_budget: int,
        batch_size: int = 60,
        sample_steps: int = 40,
        seed: int = 101,
        init_seed_and_scores: list[tuple[str, float]] | None = None,
        forbid_s2d_set: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        rng = random.Random(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)

        banned_2d = set(forbid_s2d_set or ())
        for s0 in seed_pool:
            m0 = Chem.MolFromSmiles(s0) if s0 else None
            if m0 is not None:
                banned_2d.add(Chem.MolToSmiles(m0, canonical=True, isomericSmiles=False))

        # Round-0 warm-start context ONLY (never recorded into `evaluated` so 100% of `evaluated` is newly generated!)
        parent_pool: list[tuple[str, float]] = []
        if init_seed_and_scores is not None:
            for s_raw, sc_val in init_seed_and_scores:
                m = Chem.MolFromSmiles(s_raw) if s_raw else None
                if m is not None:
                    s_fmt = Chem.MolToSmiles(m, canonical=True, isomericSmiles=(self.arch_key != "M1"))
                    parent_pool.append((s_fmt, float(sc_val)))
        else:
            for s_raw in seed_pool[:batch_size]:
                m = Chem.MolFromSmiles(s_raw) if s_raw else None
                if m is not None:
                    parent_pool.append((Chem.MolToSmiles(m, canonical=True, isomericSmiles=(self.arch_key != "M1")), 0.0))

        evaluated: list[tuple[str, float]] = []
        seen = {s for s, _ in parent_pool if s}

        while len(evaluated) < total_budget:
            need = min(batch_size, total_budget - len(evaluated))
            oversample = min(192, max(need + 32, int(need * 1.75)))
            combined = parent_pool + evaluated
            ranked = [s for s, _sc in sorted(combined, key=lambda x: x[1], reverse=True) if s]

            if self.arch_key in ("M1", "M2", "M3"):
                subs = self._extract_elite_chiral_subgraphs(ranked, rng)
                fsubs = []
                lens = []
                ancs = []
                for _ in range(oversample):
                    if subs and rng.random() < 0.82:
                        sb = rng.choice(subs)
                        L_t = max(len(sb["node_types"]) + 2, min(20, sb["base_L"] + rng.randint(-1, 3)))
                        fsubs.append({"node_types": sb["node_types"], "edges": sb["edges"], "lock_internal_edges": sb["lock_internal_edges"]})
                        ancs.append(sb["node_types"])
                        lens.append(L_t)
                    else:
                        L_t = rng.choice(self.emp_lens_chiral)
                        fsubs.append({"node_types": [], "edges": [], "lock_internal_edges": False})
                        ancs.append([])
                        lens.append(L_t)

                if self.arch_key in ("M1", "M2"):
                    _, val_g = sample_chiral_graphdit_batch(
                        self.diff, lens, self.codec.node_atom_counts, self.free_val_table,
                        self.device, sample_steps=sample_steps,
                        amp_enabled=self.amp_enabled, amp_dtype=self.amp_dtype,
                        single_stage_model=self.single_model, fixed_subgraphs=fsubs,
                    )
                else:
                    x0_s = self.sample_unported_fn(
                        self.m3_s1, lens, self.motif_free_val_sums, self.device,
                        self.amp_enabled, self.amp_dtype, fixed_anchors=ancs,
                    )
                    _, val_g = sample_chiral_graphdit_batch(
                        self.diff, lens, self.codec.node_atom_counts, self.free_val_table,
                        self.device, sample_steps=sample_steps,
                        amp_enabled=self.amp_enabled, amp_dtype=self.amp_dtype,
                        two_stage_x0_per_item=x0_s, two_stage_edge_model=self.m3_s2,
                        fixed_subgraphs=fsubs,
                    )
                raw_cands = self._decode_chiral_graphs(val_g)
            else:
                # M4 (`Port-NPE + Two-Stage`)
                elite_tids: list[list[int]] = []
                for sm in ranked[:16]:
                    pe = encode_ported_anchor_to_vocab_ids(sm, self.rings_set, self.merge_freqs, self.ported_vmap)
                    if pe and pe[0]:
                        multi = [t for t in pe[0] if self.ported_meta[t]["n_heavy"] >= 3]
                        if multi:
                            elite_tids.append([rng.choice(multi)])
                specs = []
                for _ in range(oversample):
                    anc = rng.choice(elite_tids) if (elite_tids and rng.random() < 0.80) else []
                    L_p = max(len(anc) + 2, rng.choice(self.emp_lens_port))
                    specs.append((L_p, anc))
                fs_raw = batched_sample_fragment_sets(
                    self.m4_s1, specs, self.bk_counts, self.tot_ports, rng, self.device,
                    amp_enabled=self.amp_enabled, amp_dtype=self.amp_dtype,
                )
                v_i = [i for i, b in enumerate(fs_raw) if b is not None]
                dec_sub = batched_plusplus_decode(
                    self.m4_s2, [fs_raw[i] for i in v_i], self.ported_meta, rng, self.device,
                    temperature=0.18, amp_enabled=self.amp_enabled, amp_dtype=self.amp_dtype,
                )
                raw_cands = []
                for s_safe in dec_sub:
                    mm = Chem.MolFromSmiles(s_safe) if s_safe else None
                    if mm is not None:
                        siso = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=True)
                        if "." not in siso:
                            raw_cands.append(siso)

            chosen: list[str | None] = []
            for c in raw_cands:
                if c and c not in seen:
                    mc = Chem.MolFromSmiles(c)
                    s2d = Chem.MolToSmiles(mc, canonical=True, isomericSmiles=False) if mc is not None else ""
                    if s2d and s2d not in banned_2d:
                        seen.add(c)
                        chosen.append(c)
                        if len(chosen) >= need:
                            break
            non_seed_pool = [
                c for c in raw_cands
                if c and Chem.MolFromSmiles(c) is not None
                and Chem.MolToSmiles(Chem.MolFromSmiles(c), canonical=True, isomericSmiles=False) not in banned_2d
            ]
            while len(chosen) < need:
                chosen.append(non_seed_pool[len(chosen) % len(non_seed_pool)] if non_seed_pool else None)
            scs = batch_oracle_fn(chosen[:need])
            for s, sc in zip(chosen[:need], scs):
                evaluated.append((s or "", float(sc)))
        return evaluated[:total_budget]

    @torch.no_grad()
    def sample_scaffold_analogs(
        self,
        eutomer_core_smi: str,
        eutomer_drug_smi: str,
        n_samples: int,
        sample_steps: int = 45,
        seed: int = 101,
    ) -> list[str | None]:
        rng = random.Random(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)

        if self.arch_key in ("M1", "M2", "M3"):
            enc_core = self.codec.encode(eutomer_core_smi)
            if enc_core is None:
                return [None] * n_samples
            sub_nodes = enc_core["node_types"]
            sub_edges = enc_core["edges"]
            if self.arch_key == "M1":
                sub_edges = [(i, j, (1 if bt in (3, 4) else bt), pi, pj, 0, 0) for (i, j, bt, pi, pj, _si, _sj) in sub_edges]

            fsubs = [{"node_types": sub_nodes, "edges": sub_edges, "lock_internal_edges": True} for _ in range(n_samples)]
            ancs = [sub_nodes for _ in range(n_samples)]
            lens = [min(24, len(sub_nodes) + rng.randint(1, 4)) for _ in range(n_samples)]

            val_all = []
            for st in range(0, n_samples, 128):
                sl = lens[st : st + 128]
                sf = fsubs[st : st + 128]
                if self.arch_key in ("M1", "M2"):
                    _, vg = sample_chiral_graphdit_batch(
                        self.diff, sl, self.codec.node_atom_counts, self.free_val_table,
                        self.device, sample_steps=sample_steps,
                        amp_enabled=self.amp_enabled, amp_dtype=self.amp_dtype,
                        single_stage_model=self.single_model, fixed_subgraphs=sf,
                    )
                else:
                    x0_s = self.sample_unported_fn(
                        self.m3_s1, sl, self.motif_free_val_sums, self.device,
                        self.amp_enabled, self.amp_dtype, fixed_anchors=ancs[st : st + 128],
                    )
                    _, vg = sample_chiral_graphdit_batch(
                        self.diff, sl, self.codec.node_atom_counts, self.free_val_table,
                        self.device, sample_steps=sample_steps,
                        amp_enabled=self.amp_enabled, amp_dtype=self.amp_dtype,
                        two_stage_x0_per_item=x0_s, two_stage_edge_model=self.m3_s2,
                        fixed_subgraphs=sf,
                    )
                val_all.extend(vg)
            return self._decode_chiral_graphs(val_all)

        # M4 (`Port-NPE + Two-Stage`): cut core out of `eutomer_drug_smi` (or attach 1 dummy port onto non-chiral core H)
        m_core = Chem.MolFromSmiles(eutomer_core_smi)
        m_drug = Chem.MolFromSmiles(eutomer_drug_smi)
        ported_core_smi = None
        if m_core is not None and m_drug is not None and m_drug.HasSubstructMatch(m_core, useChirality=True):
            match_set = set(m_drug.GetSubstructMatch(m_core, useChirality=True))
            cut_bs = [b.GetIdx() for b in m_drug.GetBonds() if (b.GetBeginAtomIdx() in match_set) != (b.GetEndAtomIdx() in match_set)]
            if cut_bs:
                fm = Chem.FragmentOnBonds(m_drug, cut_bs, dummyLabels=[(1, 1)] * len(cut_bs))
                for fg in Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=False):
                    try:
                        Chem.SanitizeMol(fg)
                        if fg.HasSubstructMatch(m_core, useChirality=True):
                            ported_core_smi = Chem.MolToSmiles(fg, canonical=True, isomericSmiles=True)
                            break
                    except Exception:
                        continue
        if ported_core_smi is None and m_core is not None:
            # Attach `[*:1]` to first non-stereocenter atom with implicit H > 0
            rw = Chem.RWMol(m_core)
            att = -1
            for a in rw.GetAtoms():
                if a.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED and a.GetTotalNumHs() > 0:
                    att = a.GetIdx()
                    break
            if att >= 0:
                d = Chem.Atom(0)
                d.SetIsotope(1)
                di = rw.AddAtom(d)
                rw.AddBond(att, di, Chem.BondType.SINGLE)
                ported_core_smi = Chem.MolToSmiles(rw, canonical=True, isomericSmiles=True)

        if not ported_core_smi:
            return [None] * n_samples
        try:
            pe = encode_ported_anchor_to_vocab_ids(ported_core_smi, self.rings_set, self.merge_freqs, self.ported_vmap)
        except Exception:
            pe = None
        if pe is None:
            # Strip tetrahedral/heteroatom @ tags while preserving [1*] dummy isotope tags!
            achiral_ported = re.sub(r"\[([A-Za-z0-9]+)@+H?\]", r"\1", ported_core_smi).replace("@", "")
            try:
                pe = encode_ported_anchor_to_vocab_ids(achiral_ported, self.rings_set, self.merge_freqs, self.ported_vmap)
            except Exception:
                pe = None
        if pe is None:
            return [None] * n_samples
        p_tids, p_ipairs = pe
        specs = [(min(26, len(p_tids) + rng.randint(2, 5)), p_tids) for _ in range(n_samples)]
        fs_raw = batched_sample_fragment_sets(
            self.m4_s1, specs, self.bk_counts, self.tot_ports, rng, self.device,
            amp_enabled=self.amp_enabled, amp_dtype=self.amp_dtype, shuffle_output=False,
        )
        v_i = [i for i, b in enumerate(fs_raw) if b is not None]
        dec_sub = batched_plusplus_decode(
            self.m4_s2, [fs_raw[i] for i in v_i], self.ported_meta, rng, self.device,
            temperature=0.18, amp_enabled=self.amp_enabled, amp_dtype=self.amp_dtype,
            initial_port_pairs=[p_ipairs for _ in v_i],
        )
        out: list[str | None] = [None] * n_samples
        for io, sv in zip(v_i, dec_sub):
            mm = Chem.MolFromSmiles(sv) if sv else None
            if mm is not None:
                siso = Chem.MolToSmiles(mm, canonical=True, isomericSmiles=True)
                out[io] = siso if "." not in siso else None
        return out
