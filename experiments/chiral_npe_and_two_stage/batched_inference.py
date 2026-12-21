"""High-Throughput GPU-Batched Samplers & Property-Conditioned CFG Diffusion Wrapper.

Eliminates batch-size-1 CUDA kernel launch overhead:
- `batched_sample_fragment_sets`: unmasks `B` fragment sets concurrently on GPU while enforcing
  exact port-parity and Havel-Hakimi tree-degree constraints on the final slot.
- `batched_plusplus_decode`: pairs open ports across `B` fragment bags concurrently on GPU,
  exporting standard `%(101)..%(100+M)` SAFE strings.
- `CondMaskedSetDiffusion`: warm-startable Classifier-Free Guidance extension of `MaskedSetDiffusion`.
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from codec_ported_safe import assemble_safe_plusplus
from models import (
    MaskedSetDiffusion,
    PortPointerAssembler,
    compute_state_and_valid_mask,
)


class CondMaskedSetDiffusion(nn.Module):
    """Property-conditioned Masked Set Diffusion supporting Classifier-Free Guidance (CFG).

    Can warm-start 100% of weights from an unconditional `MaskedSetDiffusion` checkpoint;
    `cond_proj` is zero-initialized at Last Layer so initial loss matches the pretrained base model.
    """

    def __init__(
        self,
        base_model: MaskedSetDiffusion,
        cond_dim: int = 4,
    ):
        super().__init__()
        self.base = base_model
        self.vocab_size = base_model.vocab_size
        self.mask_id = base_model.mask_id
        self.d_model = base_model.d_model
        self.cond_dim = cond_dim

        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        # Zero-init final projection so warm-start begins at exact pretrained NLL
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)
        self.null_cond = nn.Parameter(torch.zeros(1, self.d_model))

    def forward(
        self,
        x_ids: torch.Tensor,
        pad_mask: torch.Tensor,
        mask_ratio: torch.Tensor,
        slot_noise: torch.Tensor,
        cond_vec: torch.Tensor | None = None,
        cond_keep_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        lengths = pad_mask.sum(dim=-1).clamp(max=63)
        t_emb = self.base.tok_emb(x_ids)
        sf = self.base.static_frag_feats[x_ids].to(t_emb.dtype)

        if cond_vec is None:
            c_emb = self.null_cond.expand(x_ids.shape[0], -1).to(t_emb.dtype)
        else:
            c_raw = self.cond_mlp(cond_vec.to(t_emb.dtype))
            if cond_keep_mask is not None:
                keep = cond_keep_mask.view(-1, 1).to(t_emb.dtype)
                c_emb = keep * c_raw + (1.0 - keep) * self.null_cond.to(t_emb.dtype)
            else:
                c_emb = c_raw

        h = (
            t_emb
            + self.base.static_proj(sf)
            + self.base.len_emb(lengths).unsqueeze(1)
            + self.base.step_emb(mask_ratio.to(t_emb.dtype)).unsqueeze(1)
            + self.base.noise_proj(slot_noise.to(t_emb.dtype))
            + c_emb.unsqueeze(1)
        )
        h = h * pad_mask.unsqueeze(-1).to(h.dtype)
        for layer in self.base.layers:
            h = layer(h, pad_mask)
        return self.base.head(self.base.norm(h)).float()


@torch.no_grad()
def batched_sample_fragment_sets(
    model1: MaskedSetDiffusion | CondMaskedSetDiffusion,
    specs: list[tuple[int, list[int]]],
    bk_counts: np.ndarray,
    tot_ports: np.ndarray,
    rng: random.Random,
    device: torch.device,
    temperature: float = 0.85,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
    cond_vec: np.ndarray | None = None,
    cfg_scale: float = 0.0,
    unmask_per_step: int = 2,
    shuffle_output: bool = True,
) -> list[list[int] | None]:
    """GPU-batched unmasking of `B = len(specs)` unordered fragment sets.

    Each element of `specs` is `(L_b, fixed_tids_b)` where `fixed_tids_b` contains
    both anchor motifs and any unmasked elite fragments retained during Fragment Remasking.
    """
    B = len(specs)
    if B == 0:
        return []

    V = len(tot_ports)
    mask_id = model1.mask_id
    base_allowed = (tot_ports >= 1) & (tot_ports <= 6)
    closed_allowed = (tot_ports == 0)

    xs: list[list[int]] = []
    masked_queues: list[list[int]] = []
    ptrs = [0] * B
    Ls = [0] * B

    for b, (L_b, fixed_b) in enumerate(specs):
        L_b = max(1, min(int(L_b), 32))
        Ls[b] = L_b
        fb = list(fixed_b)[:L_b]
        row = [mask_id] * L_b
        for i, tid in enumerate(fb):
            row[i] = int(tid)
        xs.append(row)
        m_pos = [i for i in range(L_b) if row[i] == mask_id]
        rng.shuffle(m_pos)
        masked_queues.append(m_pos)

    failed = [False] * B
    is_cond_model = isinstance(model1, CondMaskedSetDiffusion)
    use_cfg = is_cond_model and (cond_vec is not None) and (cfg_scale > 1e-5)

    cond_tensor_1 = None
    if is_cond_model and cond_vec is not None:
        cond_tensor_1 = torch.from_numpy(np.asarray(cond_vec, dtype=np.float32)).unsqueeze(0).to(device)

    while True:
        active = [b for b in range(B) if not failed[b] and ptrs[b] < len(masked_queues[b])]
        if not active:
            break

        B_act = len(active)
        max_L = max(Ls[b] for b in active)
        x_t = torch.full((B_act, max_L), mask_id, dtype=torch.long, device=device)
        pad_t = torch.zeros((B_act, max_L), dtype=torch.bool, device=device)
        mr_t = torch.zeros((B_act, 1), dtype=torch.float32, device=device)
        nz_np = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, 0.08, size=(B_act, max_L, 8)).astype(np.float32)

        for i_act, b in enumerate(active):
            Lb = Ls[b]
            rem = len(masked_queues[b]) - ptrs[b]
            x_t[i_act, :Lb] = torch.tensor(xs[b], dtype=torch.long, device=device)
            pad_t[i_act, :Lb] = True
            mr_t[i_act, 0] = rem / float(Lb)

        nz_t = torch.from_numpy(nz_np).to(device)

        with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
            if use_cfg:
                c_batch = cond_tensor_1.expand(B_act, -1)
                keep_1 = torch.ones((B_act,), dtype=torch.float32, device=device)
                keep_0 = torch.zeros((B_act,), dtype=torch.float32, device=device)
                logits_c = model1(x_t, pad_t, mr_t, nz_t, cond_vec=c_batch, cond_keep_mask=keep_1)
                logits_u = model1(x_t, pad_t, mr_t, nz_t, cond_vec=c_batch, cond_keep_mask=keep_0)
                logits_batch = (logits_u + cfg_scale * (logits_c - logits_u)).cpu().numpy()
            elif is_cond_model and cond_tensor_1 is not None:
                c_batch = cond_tensor_1.expand(B_act, -1)
                logits_batch = model1(x_t, pad_t, mr_t, nz_t, cond_vec=c_batch).cpu().numpy()
            else:
                logits_batch = model1(x_t, pad_t, mr_t, nz_t).cpu().numpy()

        for i_act, b in enumerate(active):
            Lb = Ls[b]
            q_pos = masked_queues[b]
            rem = len(q_pos) - ptrs[b]
            if unmask_per_step == 2:
                step_k = 2 if rem > 4 else 1
            elif unmask_per_step <= 1:
                step_k = 1
            else:
                step_k = min(unmask_per_step, rem - 2) if rem > 2 else 1

            for _ in range(step_k):
                if ptrs[b] >= len(q_pos):
                    break
                pos = q_pos[ptrs[b]]
                rem_now = len(q_pos) - ptrs[b]
                logits = logits_batch[i_act, pos].copy()

                if Lb == 1:
                    allowed = closed_allowed
                elif rem_now > 1:
                    allowed = base_allowed.copy()
                    if rem_now == 2:
                        cur_bk = sum((bk_counts[t] for t in xs[b] if t != mask_id), np.zeros(3, dtype=np.int32))
                        if cur_bk[2] == 0:
                            allowed &= (bk_counts[:, 2] == 0)
                else:
                    unmasked_tids = [t for t in xs[b] if t != mask_id]
                    cur_bk = sum((bk_counts[t] for t in unmasked_tids), np.zeros(3, dtype=np.int32))
                    cur_sum = int(cur_bk.sum())
                    cur_max = max(int(tot_ports[t]) for t in unmasked_tids)

                    new_bk = cur_bk[None, :] + bk_counts
                    parity_ok = np.all((new_bk % 2) == 0, axis=1)
                    new_sum = cur_sum + tot_ports
                    tree_ok = new_sum >= 2 * (Lb - 1)
                    new_max = np.maximum(cur_max, tot_ports)
                    no_self_loop_ok = new_max <= (new_sum // 2)
                    bk_half_ok = np.ones(V, dtype=bool)
                    for b_idx in range(3):
                        cur_b_max = max(int(bk_counts[t, b_idx]) for t in unmasked_tids)
                        new_b_max = np.maximum(cur_b_max, bk_counts[:, b_idx])
                        bk_half_ok &= (new_b_max <= (new_bk[:, b_idx] // 2))
                    allowed = (tot_ports >= 1) & parity_ok & tree_ok & no_self_loop_ok & bk_half_ok

                cand = np.where(allowed)[0]
                if len(cand) == 0:
                    failed[b] = True
                    break
                c_logits = logits[cand] / max(temperature, 1e-3)
                c_logits -= c_logits.max()
                probs = np.exp(c_logits.astype(np.float64))
                probs /= probs.sum()
                chosen = int(rng.choices(cand.tolist(), weights=probs.tolist(), k=1)[0])
                xs[b][pos] = chosen
                ptrs[b] += 1

    results: list[list[int] | None] = []
    for b in range(B):
        if failed[b]:
            results.append(None)
        else:
            out_row = list(xs[b])
            if shuffle_output:
                rng.shuffle(out_row)
            results.append(out_row)
    return results


@torch.no_grad()
def batched_plusplus_decode(
    model2: PortPointerAssembler,
    bags: list[list[int]],
    meta: list[dict[str, Any]],
    rng: random.Random,
    device: torch.device,
    temperature: float = 0.15,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
    initial_port_pairs: list[list[tuple[tuple[int, int], tuple[int, int]]]] | None = None,
) -> list[str | None]:
    """GPU-batched `++1` SAFE pointer assembly across `len(bags)` unordered fragment bags."""
    B = len(bags)
    if B == 0:
        return []

    outputs: list[str | None] = [None] * B
    states: list[dict[str, Any]] = []

    for b, tids in enumerate(bags):
        L = len(tids)
        tsmis = [meta[tid]["tsmi"] for tid in tids]
        if L == 1 and meta[tids[0]]["n_ports"] == 0:
            outputs[b] = tsmis[0]
            continue

        frag_ids, port_frag, port_slot, port_bk, port_feats, port_atom_id = [], [], [], [], [], []
        for fi, tid in enumerate(tids):
            for s0, pf in enumerate(meta[tid]["ports"]):
                frag_ids.append(tid)
                port_frag.append(fi)
                port_slot.append(s0)
                port_bk.append(pf[6])
                port_feats.append(pf[:9])
                port_atom_id.append((fi, pf[9]))

        P = len(frag_ids)
        if P == 0 or P % 2 != 0:
            continue

        tid_counts = Counter(tids)
        frag_noise = np.array([
            [rng.gauss(0, 0.08) for _ in range(8)] if tid_counts[tids[fi]] > 1 else [0.0] * 8
            for fi in range(L)
        ], dtype=np.float32)

        chosen_init: list[tuple[int, int]] = []
        if initial_port_pairs is not None and b < len(initial_port_pairs) and initial_port_pairs[b]:
            fs_to_flat = {(pf_i, ps_i): idx_p for idx_p, (pf_i, ps_i) in enumerate(zip(port_frag, port_slot))}
            used_p: set[int] = set()
            ok_init = True
            for (f1, s1), (f2, s2) in initial_port_pairs[b]:
                u0 = fs_to_flat.get((f1, s1))
                v0 = fs_to_flat.get((f2, s2))
                if u0 is None or v0 is None or u0 == v0 or u0 in used_p or v0 in used_p:
                    ok_init = False
                    break
                used_p.add(u0)
                used_p.add(v0)
                chosen_init.append((min(u0, v0), max(u0, v0)))
            if not ok_init:
                chosen_init = []

        if P // 2 == len(chosen_init):
            port_pairs_done = [
                ((port_frag[u], port_slot[u]), (port_frag[v], port_slot[v]))
                for u, v in chosen_init
            ]
            outputs[b] = assemble_safe_plusplus(tsmis, port_pairs_done, start_id=101)
            continue

        states.append({
            "b": b,
            "L": L,
            "P": P,
            "M": P // 2,
            "tsmis": tsmis,
            "frag_ids": frag_ids,
            "port_frag": port_frag,
            "port_slot": port_slot,
            "port_bk": port_bk,
            "port_feats": port_feats,
            "port_atom_id": port_atom_id,
            "inst_noise": frag_noise[port_frag],
            "chosen_flat": chosen_init,
            "alive": True,
        })

    if not states:
        return outputs

    max_rem_M = max(st["M"] - len(st["chosen_flat"]) for st in states)
    for _step in range(max_rem_M):
        active_sts = [st for st in states if st["alive"] and len(st["chosen_flat"]) < st["M"]]
        if not active_sts:
            break

        step_masks = []
        still_active = []
        for st in active_sts:
            matched, rel, valid = compute_state_and_valid_mask(
                st["L"], st["port_frag"], st["port_bk"], st["chosen_flat"], port_atom_id=st["port_atom_id"]
            )
            if not valid.any():
                st["alive"] = False
                continue
            still_active.append(st)
            step_masks.append((matched, rel, valid))

        if not still_active:
            break

        B_act = len(still_active)
        max_P = max(st["P"] for st in still_active)

        frag_t = torch.zeros((B_act, max_P), dtype=torch.long, device=device)
        pfeat_t = torch.zeros((B_act, max_P, 9), dtype=torch.long, device=device)
        match_t = torch.zeros((B_act, max_P), dtype=torch.long, device=device)
        noise_t = torch.zeros((B_act, max_P, 8), dtype=torch.float32, device=device)
        rel_t = torch.zeros((B_act, max_P, max_P), dtype=torch.long, device=device)
        pad_t = torch.zeros((B_act, max_P), dtype=torch.bool, device=device)

        for i_act, (st, (matched, rel, _)) in enumerate(zip(still_active, step_masks)):
            P = st["P"]
            frag_t[i_act, :P] = torch.tensor(st["frag_ids"], dtype=torch.long, device=device)
            pfeat_t[i_act, :P] = torch.tensor(st["port_feats"], dtype=torch.long, device=device)
            match_t[i_act, :P] = torch.tensor(matched, dtype=torch.long, device=device)
            noise_t[i_act, :P] = torch.from_numpy(st["inst_noise"]).to(device)
            rel_t[i_act, :P, :P] = torch.from_numpy(rel).to(device)
            pad_t[i_act, :P] = True

        with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
            scores_batch = model2(frag_t, pfeat_t, match_t, noise_t, rel_t, pad_t).cpu().numpy()

        for i_act, (st, (_, _, valid)) in enumerate(zip(still_active, step_masks)):
            P = st["P"]
            scores = scores_batch[i_act, :P, :P]
            us, vs = np.where(np.triu(valid, k=1))
            cand_logits = scores[us, vs]
            if temperature <= 1e-6:
                best_i = int(np.argmax(cand_logits))
            else:
                arr = cand_logits.astype(np.float64) / temperature
                arr -= arr.max()
                probs = np.exp(arr)
                probs /= probs.sum()
                best_i = int(rng.choices(range(len(us)), weights=probs.tolist(), k=1)[0])
            st["chosen_flat"].append((int(us[best_i]), int(vs[best_i])))

    for st in states:
        if st["alive"] and len(st["chosen_flat"]) == st["M"]:
            port_pairs = [
                ((st["port_frag"][u], st["port_slot"][u]), (st["port_frag"][v], st["port_slot"][v]))
                for u, v in st["chosen_flat"]
            ]
            outputs[st["b"]] = assemble_safe_plusplus(st["tsmis"], port_pairs, start_id=101)

    return outputs
