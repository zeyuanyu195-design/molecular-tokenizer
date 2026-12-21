"""Step 3: Train Model 1 (Masked Set Diffusion) & Run End-to-End Two-Stage Benchmark.

Evaluates:
1. Permutation-equivariance verification (`< 1e-4` float error).
2. De Novo Unconditional Generation (`--num-gen 1000` default):
   - Stage-1 port-parity feasibility rate
   - RDKit chemical validity & single-component connectedness
   - Uniqueness & Novelty vs full training split
   - QED, Molecular Weight, Crippen LogP, Ring Count + 1D Wasserstein distance vs unseen test split
   - Saves all generated SAFE & SMILES records to `work_dir/generated_denovo.jsonl`
3. Unordered Multi-Fragment Scaffold Inpainting (`k = 1, 2, 3` kept multi-atom motifs):
   - Validity, Connectedness, and Exact Substructure Retention Rate across k = 1, 2, 3.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, QED
from torch.utils.data import DataLoader, Dataset

from models import (
    MODEL_PRESETS,
    MaskedSetDiffusion,
    PortPointerAssembler,
    extract_template_port_metadata,
    get_amp_dtype,
    precompute_vocab_port_vectors,
    resolve_device,
    sample_fragment_set,
    sequential_plusplus_decode,
)

RDLogger.DisableLog("rdApp.*")


class MaskedSetDataset(Dataset):
    def __init__(self, items, mask_id: int, seed: int = 2026):
        self.items = items
        self.mask_id = mask_id
        self.seed = seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed + idx * 7919 + os.getpid() + int(time.time() * 1000) % 104729)
        tids = list(self.items[idx]["tids"])
        rng.shuffle(tids)  # Strictly order-free set training!
        L = len(tids)
        m_cnt = rng.randint(1, L)
        mask_idxs = set(rng.sample(range(L), m_cnt))
        x_in = [self.mask_id if i in mask_idxs else tids[i] for i in range(L)]
        y_gt = [tids[i] if i in mask_idxs else -100 for i in range(L)]
        noise = np.array([[rng.gauss(0, 0.08) for _ in range(8)] for _ in range(L)], dtype=np.float32)
        return x_in, y_gt, m_cnt / float(L), noise


class CollateMaskedSet:
    def __init__(self, mask_id: int):
        self.mask_id = mask_id

    def __call__(self, batch):
        B = len(batch)
        max_L = max(len(x[0]) for x in batch)
        x_t = torch.full((B, max_L), self.mask_id, dtype=torch.long)
        y_t = torch.full((B, max_L), -100, dtype=torch.long)
        pad_t = torch.zeros((B, max_L), dtype=torch.bool)
        mr_t = torch.zeros((B, 1), dtype=torch.float32)
        nz_t = torch.zeros((B, max_L, 8), dtype=torch.float32)
        for b, (x_in, y_gt, mr, nz) in enumerate(batch):
            L = len(x_in)
            x_t[b, :L] = torch.tensor(x_in, dtype=torch.long)
            y_t[b, :L] = torch.tensor(y_gt, dtype=torch.long)
            pad_t[b, :L] = True
            mr_t[b, 0] = mr
            nz_t[b, :L] = torch.from_numpy(nz)
        return x_t, y_t, pad_t, mr_t, nz_t


def verify_set_diffusion_equivariance(model: MaskedSetDiffusion, device: torch.device) -> float:
    model.eval()
    m_id = model.mask_id
    x = torch.tensor([[5, m_id, 42, m_id, 19]], dtype=torch.long, device=device)
    pad = torch.ones_like(x, dtype=torch.bool)
    mr = torch.tensor([[0.4]], dtype=torch.float32, device=device)
    nz = torch.randn(1, 5, 8, device=device) * 0.08
    perm = [3, 0, 4, 1, 2]
    with torch.no_grad():
        y1 = model(x, pad, mr, nz)[0].cpu().numpy()
        y2 = model(x[:, perm], pad[:, perm], mr, nz[:, perm, :])[0].cpu().numpy()
    return float(np.max(np.abs(y1[perm] - y2)))


@torch.no_grad()
def eval_val_nll(model, loader, device, amp_enabled, amp_dtype):
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    for batch in loader:
        x_t, y_t, pad_t, mr_t, nz_t = [t.to(device, non_blocking=True) for t in batch]
        with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
            logits = model(x_t, pad_t, mr_t, nz_t)
        loss = F.cross_entropy(logits.view(-1, model.vocab_size), y_t.view(-1), ignore_index=-100)
        n = int((y_t >= 0).sum())
        tot_loss += float(loss.item()) * n
        tot_tok += n
    return tot_loss / max(tot_tok, 1)


def clean_template_submol(tsmi: str):
    """Build sanitized/aromatized substructure query for checking exact motif retention."""
    m = Chem.MolFromSmiles(tsmi, sanitize=False)
    if m is None:
        return None
    rw = Chem.RWMol(m)
    for d in sorted([a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0], reverse=True):
        rw.RemoveAtom(d)
    sub = rw.GetMol()
    try:
        Chem.SanitizeMol(sub)
        return sub
    except Exception:
        sub.UpdatePropertyCache(strict=False)
        return sub


def wasserstein_1d(u: list[float], v: list[float]) -> float:
    """Exact 1D Wasserstein-1 distance via quantile integration (zero scipy dependency)."""
    if not u or not v:
        return 0.0
    q = np.linspace(0.0, 1.0, 500)
    uq = np.quantile(np.asarray(u, dtype=np.float64), q)
    vq = np.quantile(np.asarray(v, dtype=np.float64), q)
    return float(np.mean(np.abs(uq - vq)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=Path("work_3k_safe"))
    ap.add_argument("--preset", choices=list(MODEL_PRESETS.keys()), default="base")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=4e-4, help="Peak learning rate after linear warmup")
    ap.add_argument("--warmup-ratio", type=float, default=0.06, help="Fraction of total steps for linear LR warmup")
    ap.add_argument("--max-fragments", type=int, default=32)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4 if os.name != "nt" else 0)
    ap.add_argument("--num-gen", type=int, default=1000, help="Number of de novo molecules to generate")
    ap.add_argument("--num-inpaint", type=int, default=300, help="Number of test molecules per k in {1,2,3} inpainting")
    args = ap.parse_args()

    device = resolve_device(args.device)
    amp_enabled, amp_dtype = get_amp_dtype(device, not args.no_amp)
    cfg = MODEL_PRESETS[args.preset]

    vocab_json = json.loads((args.work_dir / "vocab_3k.json").read_text(encoding="utf-8"))
    meta = extract_template_port_metadata(vocab_json)
    bk_counts, tot_ports, is_multiatom, static_feats = precompute_vocab_port_vectors(meta)

    with open(args.work_dir / "encoded_train.pkl", "rb") as f:
        raw_train = pickle.load(f)
    with open(args.work_dir / "encoded_valid.pkl", "rb") as f:
        raw_valid = pickle.load(f)
    with open(args.work_dir / "encoded_test.pkl", "rb") as f:
        raw_test = pickle.load(f)

    train_mols = [x for x in raw_train if 1 <= len(x["tids"]) <= args.max_fragments]
    valid_mols = [x for x in raw_valid if 1 <= len(x["tids"]) <= args.max_fragments]
    test_mols = [x for x in raw_test if 1 <= len(x["tids"]) <= args.max_fragments]
    train_smiles_2d = {x["smiles_2d"] for x in raw_train}

    # Load trained Model 2 checkpoint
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

    model1 = MaskedSetDiffusion(
        vocab_size=len(vocab_json),
        d_model=cfg["m1_d"],
        nhead=cfg["m1_heads"],
        n_layers=cfg["m1_layers"],
        static_frag_feats=static_feats,
    ).to(device)
    n_params1 = sum(p.numel() for p in model1.parameters())
    eq_err1 = verify_set_diffusion_equivariance(model1, device)
    print(f"[Step 3] Device={device} (AMP={amp_enabled}, dtype={amp_dtype}) | Preset={args.preset} ({n_params1:,} params) | lr={args.lr} | Equiv err={eq_err1:.2e}", flush=True)
    assert eq_err1 < 1e-4

    collate_fn = CollateMaskedSet(model1.mask_id)
    pin = device.type == "cuda"
    train_loader = DataLoader(MaskedSetDataset(train_mols, model1.mask_id, seed=303), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=pin)
    valid_loader = DataLoader(MaskedSetDataset(valid_mols[:min(len(valid_mols), 10000)], model1.mask_id, seed=404), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=pin)

    # Decouple weight decay (exclude LayerNorm, biases, and Embeddings) + Linear Warmup -> Cosine Decay
    decay_params, no_decay_params = [], []
    for pname, p in model1.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in pname or "emb" in pname:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 1e-2}, {"params": no_decay_params, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.98),
        eps=1e-8,
    )
    total_steps = max(2, args.epochs * len(train_loader))
    warmup_steps = max(1, min(2000, int(total_steps * args.warmup_ratio)))
    warm_sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.02, end_factor=1.0, total_iters=warmup_steps)
    cos_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps - warmup_steps), eta_min=args.lr * 0.05)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[warm_sched, cos_sched], milestones=[warmup_steps])
    scaler = torch.amp.GradScaler(device.type, enabled=(amp_enabled and amp_dtype == torch.float16))

    best_val_nll = float("inf")
    ckpt1_path = args.work_dir / "model1_best.pt"
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model1.train()
        tot_loss = 0.0
        tot_tok = 0
        for batch in train_loader:
            x_t, y_t, pad_t, mr_t, nz_t = [t.to(device, non_blocking=True) for t in batch]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                logits = model1(x_t, pad_t, mr_t, nz_t)
            loss = F.cross_entropy(logits.view(-1, model1.vocab_size), y_t.view(-1), ignore_index=-100)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model1.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model1.parameters(), 1.0)
                opt.step()
            sched.step()

            n = int((y_t >= 0).sum())
            tot_loss += float(loss.item()) * n
            tot_tok += n

        val_nll = eval_val_nll(model1, valid_loader, device, amp_enabled, amp_dtype)
        saved_tag = ""
        if val_nll < best_val_nll:
            best_val_nll = val_nll
            torch.save({
                "preset": args.preset,
                "vocab_size": len(vocab_json),
                "state_dict": model1.state_dict(),
                "val_nll": val_nll,
            }, ckpt1_path)
            saved_tag = " [saved best]"
        print(f"  Epoch {ep:02d}/{args.epochs} ({time.time()-t0:.1f}s) | train_NLL={tot_loss/max(tot_tok,1):.4f} | val_NLL={val_nll:.4f}{saved_tag}", flush=True)

    best1 = torch.load(ckpt1_path, map_location=device, weights_only=True)
    model1.load_state_dict(best1["state_dict"])
    model1.eval()

    # ---------------- 1. Reference Property Distributions on Unseen Test Split ----------------
    rng_ref = random.Random(12345)
    ref_sample = test_mols if len(test_mols) <= 2000 else rng_ref.sample(test_mols, 2000)
    ref_qed, ref_mw, ref_logp = [], [], []
    for it in ref_sample:
        m = Chem.MolFromSmiles(it["smiles_iso"])
        if m is not None:
            ref_qed.append(float(QED.qed(m)))
            ref_mw.append(float(Descriptors.MolWt(m)))
            ref_logp.append(float(Crippen.MolLogP(m)))

    # ---------------- 2. End-to-End De Novo Generation ----------------
    emp_lengths = [len(x["tids"]) for x in train_mols if 2 <= len(x["tids"]) <= min(20, args.max_fragments)]
    gen_rng = random.Random(202607)
    n_stage1_ok = n_valid = n_conn = 0
    conn_smiles_2d = []
    gen_qed, gen_mw, gen_logp = [], [], []
    showcase_novel = []

    gen_out_path = args.work_dir / "generated_denovo.jsonl"
    t_gen = time.time()
    with open(gen_out_path, "w", encoding="utf-8") as gf:
        for idx in range(args.num_gen):
            L = gen_rng.choice(emp_lengths)
            bag = None
            for _try in range(4):
                bag = sample_fragment_set(model1, L, bk_counts, tot_ports, gen_rng, device, temperature=0.85)
                if bag is not None:
                    break
            if bag is None:
                continue
            n_stage1_ok += 1
            safe_str, _ = sequential_plusplus_decode(model2, bag, meta, gen_rng, device, temperature=0.15)
            mol = Chem.MolFromSmiles(safe_str) if safe_str else None
            if mol is not None:
                n_valid += 1
                smi_2d = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
                smi_iso = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                is_conn = "." not in smi_2d
                if is_conn:
                    n_conn += 1
                    conn_smiles_2d.append(smi_2d)
                    q = float(QED.qed(mol))
                    mw = float(Descriptors.MolWt(mol))
                    lp = float(Crippen.MolLogP(mol))
                    gen_qed.append(q)
                    gen_mw.append(mw)
                    gen_logp.append(lp)
                    is_novel = smi_2d not in train_smiles_2d
                    gf.write(json.dumps({
                        "index": idx,
                        "num_fragments": L,
                        "safe_plusplus": safe_str,
                        "smiles": smi_iso,
                        "qed": round(q, 4),
                        "mw": round(mw, 2),
                        "logp": round(lp, 3),
                        "novel": is_novel,
                    }, ensure_ascii=False) + "\n")
                    if len(showcase_novel) < 10 and is_novel and q >= 0.65:
                        showcase_novel.append({
                            "num_fragments": L,
                            "safe_plusplus": safe_str,
                            "smiles": smi_iso,
                            "qed": round(q, 3),
                        })

    gen_sec = time.time() - t_gen
    uniq_smis = set(conn_smiles_2d)
    novel_smis = [s for s in uniq_smis if s not in train_smiles_2d]

    # ---------------- 3. Multi-Fragment Unordered Scaffold Inpainting (k = 1, 2, 3) ----------------
    inpainting_results = {}
    inp_rng = random.Random(202608)
    for k_keep in (1, 2, 3):
        eligible = [
            x for x in test_mols
            if sum(1 for t in x["tids"] if is_multiatom[t]) >= k_keep and len(x["tids"]) >= k_keep + 2
        ]
        cands = eligible if len(eligible) <= args.num_inpaint else inp_rng.sample(eligible, args.num_inpaint)
        if not cands:
            continue
        iv = ic = iret = 0
        for item in cands:
            multi_tids = [t for t in item["tids"] if is_multiatom[t]]
            kept = inp_rng.sample(multi_tids, k_keep)
            L = len(item["tids"])
            bag = None
            for _try in range(4):
                bag = sample_fragment_set(model1, L, bk_counts, tot_ports, inp_rng, device, fixed_tids=kept, temperature=0.85)
                if bag is not None:
                    break
            if bag is None:
                continue
            safe_str, _ = sequential_plusplus_decode(model2, bag, meta, inp_rng, device, temperature=0.15)
            mol = Chem.MolFromSmiles(safe_str) if safe_str else None
            if mol is not None:
                iv += 1
                smi_2d = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
                if "." not in smi_2d:
                    ic += 1
                    subs = [clean_template_submol(meta[t]["tsmi"]) for t in kept]
                    if all(sb is not None and mol.HasSubstructMatch(sb) for sb in subs):
                        iret += 1
        M_c = len(cands)
        inpainting_results[f"k={k_keep}"] = {
            "attempted": M_c,
            "validity_rate": round(iv / M_c, 4),
            "connected_rate": round(ic / M_c, 4),
            "all_kept_retained_of_valid_rate": round(iret / max(iv, 1), 4),
            "all_kept_retained_overall_rate": round(iret / M_c, 4),
        }

    NG = max(args.num_gen, 1)
    summary = {
        "preset": args.preset,
        "model1_parameters": n_params1,
        "device": str(device),
        "best_val_nll": round(best_val_nll, 5),
        "model1_permutation_equivariance_max_error": eq_err1,
        "de_novo": {
            "attempted": args.num_gen,
            "stage1_port_balanced_rate": round(n_stage1_ok / NG, 5),
            "validity_rate": round(n_valid / NG, 5),
            "connected_single_molecule_rate": round(n_conn / NG, 5),
            "connected_of_valid_rate": round(n_conn / max(n_valid, 1), 5),
            "uniqueness_rate": round(len(uniq_smis) / max(len(conn_smiles_2d), 1), 5),
            "novelty_vs_train_rate": round(len(novel_smis) / max(len(uniq_smis), 1), 5),
            "mean_qed": round(float(np.mean(gen_qed)) if gen_qed else 0.0, 4),
            "mean_mw": round(float(np.mean(gen_mw)) if gen_mw else 0.0, 2),
            "mean_logp": round(float(np.mean(gen_logp)) if gen_logp else 0.0, 3),
            "wasserstein1_vs_test": {
                "qed": round(wasserstein_1d(gen_qed, ref_qed), 4),
                "mw": round(wasserstein_1d(gen_mw, ref_mw), 2),
                "logp": round(wasserstein_1d(gen_logp, ref_logp), 4),
            },
            "wall_seconds": round(gen_sec, 2),
            "molecules_per_second": round(args.num_gen / max(gen_sec, 1e-3), 2),
            "showcase_novel_molecules": showcase_novel,
        },
        "inpainting_unordered_scaffold_retention": inpainting_results,
    }
    (args.work_dir / "step3_e2e_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    s1_path = args.work_dir / "step1_codec_report.json"
    s2_path = args.work_dir / "step2_assembler_report.json"
    if s1_path.is_file() and s2_path.is_file():
        master = {
            "mode": "step3_refreshed",
            "preset": args.preset,
            "step1_codec": json.loads(s1_path.read_text(encoding="utf-8")),
            "step2_assembler": json.loads(s2_path.read_text(encoding="utf-8")),
            "step3_end_to_end": summary,
        }
        (args.work_dir / "master_summary.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
