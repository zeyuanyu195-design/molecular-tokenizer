"""Step 1: Multi-Core 3,000-Vocab Kekulized Ported-NPE + Merge-Tree Backoff Dataset Builder.

Strictly inductive:
- Splits input molecules deterministically via `zlib.crc32(mol_id.encode()) % 10`
  (`< 8` train, `== 8` valid, `== 9` unseen test).
- Builds the <= 3,000 intrinsic ported-fragment dictionary ONLY on the training split
  using a two-pass NPE merge-tree refinement (promoting frequent intermediate merge-tree sub-motifs).
- Encodes train / valid / test splits and audits ordered + randomly-shuffled `++1` SAFE round-trip accuracy.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import multiprocessing as mp
import os
import pickle
import random
import time
import zlib
from collections import Counter
from itertools import islice
from pathlib import Path

from rdkit import Chem, RDLogger

from codec_ported_safe import (
    HERE,
    assemble_safe_plusplus,
    encode_with_merge_tree_backoff,
    extract_ported_partition,
    segment_molecule_with_merge_tree,
)

RDLogger.DisableLog("rdApp.*")

_W_RINGS = None
_W_MERGES = None
_W_VOCAB_SET = None
_W_TOK2ID = None


def _init_worker(rings_list, merge_freqs, vocab_list=None):
    global _W_RINGS, _W_MERGES, _W_VOCAB_SET, _W_TOK2ID
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    _W_RINGS = set(rings_list)
    _W_MERGES = merge_freqs
    if vocab_list is not None:
        _W_TOK2ID = {tsmi: idx for idx, (tsmi, _, _) in enumerate(vocab_list)}
        _W_VOCAB_SET = set(_W_TOK2ID.keys())


def stream_input_molecules(data_path: Path, max_molecules: int = 0, max_heavy_atoms: int = 100):
    """Stream `(mol_id, smiles)` from `.jsonl[.gz]`, `.csv[.gz]`, or `.smi`/`.txt`."""
    opener = gzip.open if data_path.suffix == ".gz" else open
    name_lower = data_path.name.lower()
    yielded = 0

    with opener(data_path, "rt", encoding="utf-8-sig") as f:
        if ".jsonl" in name_lower:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                r = json.loads(line)
                cid = str(r.get("chembl_id") or r.get("id") or f"MOL_{idx}")
                smi = r.get("canonical_smiles") or r.get("smiles") or r.get("source_smiles")
                if not smi:
                    continue
                yield cid, smi, max_heavy_atoms
                yielded += 1
                if max_molecules > 0 and yielded >= max_molecules:
                    break
        elif ".csv" in name_lower:
            reader = csv.DictReader(f)
            for idx, r in enumerate(reader):
                cid = str(r.get("chembl_id") or r.get("id") or f"MOL_{idx}")
                smi = r.get("canonical_smiles") or r.get("smiles")
                if not smi:
                    continue
                yield cid, smi, max_heavy_atoms
                yielded += 1
                if max_molecules > 0 and yielded >= max_molecules:
                    break
        else:
            for idx, line in enumerate(f):
                parts = line.strip().split()
                if not parts:
                    continue
                smi = parts[0]
                cid = parts[1] if len(parts) > 1 else f"MOL_{idx}"
                yield cid, smi, max_heavy_atoms
                yielded += 1
                if max_molecules > 0 and yielded >= max_molecules:
                    break


def _batched(iterable, n):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= n:
            yield batch
            batch = []
    if batch:
        yield batch


def _pass1a_worker(batch):
    """Count top-level NPE Kekule templates + 1-atom safety templates on training molecules."""
    multi_c = Counter()
    atom1_c = Counter()
    n_seen = 0
    for cid, smi, max_ha, harvest_1atom in batch:
        seg = segment_molecule_with_merge_tree(smi, _W_RINGS, _W_MERGES)
        if seg is None:
            continue
        mol, top_groups, _tree, _c_iso, _c_2d = seg
        if mol.GetNumAtoms() > max_ha:
            continue
        n_seen += 1
        frec, _ = extract_ported_partition(mol, top_groups)
        for tsmi, bo, nh, _og in frec:
            if nh == 1:
                atom1_c[(tsmi, bo, 1)] += 1
            else:
                multi_c[(tsmi, bo, nh)] += 1
        if harvest_1atom:
            frec1, _ = extract_ported_partition(mol, [(u,) for u in range(mol.GetNumAtoms())])
            for tsmi, bo, _nh, _og in frec1:
                atom1_c[(tsmi, bo, 1)] += 1
    return n_seen, atom1_c, multi_c


def _pass1b_worker(batch):
    """Run merge-tree backoff on training subset against Pass-1a vocab to discover frequent intermediate sub-motifs."""
    multi_c = Counter()
    atom1_c = Counter()
    for _cid, smi, max_ha in batch:
        seg = segment_molecule_with_merge_tree(smi, _W_RINGS, _W_MERGES)
        if seg is None:
            continue
        mol, top_groups, tree, _c_iso, _c_2d = seg
        if mol.GetNumAtoms() > max_ha:
            continue
        frags, _pairs, _steps, _cov = encode_with_merge_tree_backoff(mol, top_groups, tree, _W_VOCAB_SET)
        for tsmi, bo, nh in frags:
            if nh == 1:
                atom1_c[(tsmi, bo, 1)] += 1
            else:
                multi_c[(tsmi, bo, nh)] += 1
    return atom1_c, multi_c


def _encode_worker(batch):
    """Encode molecules into frozen <= 3,000 IDs + port pairs."""
    out = []
    for cid, smi, max_ha in batch:
        h = zlib.crc32(cid.encode()) % 10
        sp = "train" if h < 8 else ("valid" if h == 8 else "test")
        seg = segment_molecule_with_merge_tree(smi, _W_RINGS, _W_MERGES)
        if seg is None:
            continue
        mol, top_groups, tree, c_iso, c_2d = seg
        if mol.GetNumAtoms() > max_ha:
            continue
        frags, pairs, bsteps, covered = encode_with_merge_tree_backoff(mol, top_groups, tree, _W_VOCAB_SET)
        if not covered:
            out.append((sp, False, cid, c_iso, c_2d, None, None, bsteps))
            continue
        tids = [_W_TOK2ID[tsmi] for tsmi, _bo, _nh in frags]
        out.append((sp, True, cid, c_iso, c_2d, tids, pairs, bsteps))
    return out


def build_capped_vocab(atom1_cnt: Counter, multi_cnt: Counter, budget: int):
    items = [k for k, _ in atom1_cnt.most_common()]
    if len(items) >= budget:
        return items[:budget], min(len(items), budget), 0
    rem = budget - len(items)
    for k, _ in multi_cnt.most_common(rem):
        items.append(k)
    return items, len(atom1_cnt), len(items) - len(atom1_cnt)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-path", type=Path, required=True, help="Path to sources.jsonl.gz / .csv / .smi")
    ap.add_argument("--work-dir", type=Path, default=Path("work_3k_safe"), help="Output directory for vocab & encoded splits")
    ap.add_argument("--rings-path", type=Path, default=HERE / "config" / "trained-token.ring")
    ap.add_argument("--merges-path", type=Path, default=HERE / "config" / "merges.jsonl")
    ap.add_argument("--vocab-budget", type=int, default=3000)
    ap.add_argument("--max-molecules", type=int, default=0, help="0 = full dataset; >0 = cap for pilot/medium runs")
    ap.add_argument("--max-heavy-atoms", type=int, default=72, help="Max heavy atoms per molecule")
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 4))))
    ap.add_argument("--verify-samples", type=int, default=5000, help="Max unseen test molecules for RDKit shuffle roundtrip check")
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    rings_list = args.rings_path.read_text(encoding="utf-8").splitlines()[:300]
    raw_merges = [json.loads(line) for line in args.merges_path.read_text(encoding="utf-8").splitlines()]
    merge_freqs = {rule: int(freq) for _, rule, freq, _ in raw_merges[:2663]}

    def stream_train_1a():
        t_idx = 0
        for cid, smi, max_ha in stream_input_molecules(args.data_path, args.max_molecules, args.max_heavy_atoms):
            if zlib.crc32(cid.encode()) % 10 < 8:
                yield (cid, smi, max_ha, t_idx < 60000)
                t_idx += 1

    print(f"[Step 1] Pass 1a: Counting top-level Kekule ported templates on train split (workers={args.workers})...", flush=True)
    atom1_p1 = Counter()
    multi_p1 = Counter()
    n_train_seen = 0
    with mp.Pool(args.workers, initializer=_init_worker, initargs=(rings_list, merge_freqs)) as pool:
        for b_idx, (ns, a1, mc) in enumerate(pool.imap_unordered(_pass1a_worker, _batched(stream_train_1a(), 256)), 1):
            n_train_seen += ns
            atom1_p1.update(a1)
            multi_p1.update(mc)
            if b_idx % 200 == 0:
                print(f"  Pass 1a processed {n_train_seen:,} train mols ({time.time()-t0:.1f}s)", flush=True)

    vocab_p1, n1_a, nm_a = build_capped_vocab(atom1_p1, multi_p1, args.vocab_budget)
    print(f"[Step 1] Pass 1a initial vocab: {len(vocab_p1)} ({n1_a} 1-atom + {nm_a} multi-atom) from {n_train_seen:,} train mols ({time.time()-t0:.1f}s)", flush=True)

    # Pass 1b: Refine on up to 150,000 train molecules with merge-tree backoff so frequent intermediate sub-motifs enter Top-3,000
    def stream_train_1b():
        t_idx = 0
        for cid, smi, max_ha in stream_input_molecules(args.data_path, args.max_molecules, args.max_heavy_atoms):
            if zlib.crc32(cid.encode()) % 10 < 8:
                yield (cid, smi, max_ha)
                t_idx += 1
                if t_idx >= 150000:
                    break

    print(f"[Step 1] Pass 1b: Refining intermediate NPE merge-tree sub-motifs on train...", flush=True)
    atom1_p2 = Counter(atom1_p1)  # keep full 1-atom safety coverage
    multi_p2 = Counter()
    with mp.Pool(args.workers, initializer=_init_worker, initargs=(rings_list, merge_freqs, vocab_p1)) as pool:
        for a1, mc in pool.imap_unordered(_pass1b_worker, _batched(stream_train_1b(), 256)):
            atom1_p2.update(a1)
            multi_p2.update(mc)

    final_vocab, n1_f, nm_f = build_capped_vocab(atom1_p2, multi_p2, args.vocab_budget)
    print(f"[Step 1] Final frozen <= {args.vocab_budget} vocab: {len(final_vocab)} ({n1_f} 1-atom + {nm_f} multi-atom) ({time.time()-t0:.1f}s)", flush=True)

    # Save human-readable JSON vocabulary
    vocab_json = [
        {"id": idx, "template_smiles": tsmi, "port_bond_orders": list(bo), "n_heavy_atoms": nh}
        for idx, (tsmi, bo, nh) in enumerate(final_vocab)
    ]
    (args.work_dir / "vocab_3k.json").write_text(json.dumps(vocab_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # Pass 2: Encode all splits (train / valid / test) with frozen dictionary
    print(f"[Step 1] Pass 2: Encoding train / valid / test splits with frozen {len(final_vocab)}-ID dictionary...", flush=True)
    splits_records = {"train": [], "valid": [], "test": []}
    tot_counts = Counter()
    cov_counts = Counter()
    backoff_counts = Counter()
    tok_len_sums = Counter()
    cut_bond_sums = Counter()
    multi_tok_sums = Counter()
    all_tok_sums = Counter()
    is_multi_id = [nh > 1 for (_tsmi, _bo, nh) in final_vocab]

    with mp.Pool(args.workers, initializer=_init_worker, initargs=(rings_list, merge_freqs, final_vocab)) as pool:
        stream_all = stream_input_molecules(args.data_path, args.max_molecules, args.max_heavy_atoms)
        for b_idx, batch_out in enumerate(pool.imap(_encode_worker, _batched(stream_all, 256)), 1):
            for sp, covered, cid, c_iso, c_2d, tids, pairs, bsteps in batch_out:
                tot_counts[sp] += 1
                if not covered:
                    continue
                cov_counts[sp] += 1
                if bsteps > 0:
                    backoff_counts[sp] += 1
                tok_len_sums[sp] += len(tids)
                cut_bond_sums[sp] += len(pairs)
                all_tok_sums[sp] += len(tids)
                multi_tok_sums[sp] += sum(1 for t in tids if is_multi_id[t])
                splits_records[sp].append({
                    "cid": cid,
                    "smiles_iso": c_iso,
                    "smiles_2d": c_2d,
                    "tids": tids,
                    "pairs": pairs,
                })
            if b_idx % 250 == 0:
                done = sum(tot_counts.values())
                print(f"  Encoded {done:,} molecules ({time.time()-t0:.1f}s)", flush=True)

    # Independent Ordered + Shuffled `++1` SAFE Round-Trip Audit on Unseen Test Molecules
    rng = random.Random(20261204)
    test_recs = splits_records["test"]
    sample_test = test_recs if len(test_recs) <= args.verify_samples else rng.sample(test_recs, args.verify_samples)
    id2tsmi = [tsmi for tsmi, _bo, _nh in final_vocab]

    ok_2d_ord = ok_iso_ord = ok_2d_shuf = ok_iso_shuf = 0
    for rec in sample_test:
        tsmis = [id2tsmi[t] for t in rec["tids"]]
        pairs = rec["pairs"]
        safe_ord = assemble_safe_plusplus(tsmis, pairs)
        m1 = Chem.MolFromSmiles(safe_ord)
        if m1 is not None:
            if Chem.MolToSmiles(m1, canonical=True, isomericSmiles=False) == rec["smiles_2d"]:
                ok_2d_ord += 1
            if Chem.MolToSmiles(m1, canonical=True, isomericSmiles=True) == rec["smiles_iso"]:
                ok_iso_ord += 1

        # Shuffle BOTH fragment order AND `++1` edge-pairing order
        L = len(tsmis)
        perm = list(range(L))
        rng.shuffle(perm)
        inv = {old_i: new_i for new_i, old_i in enumerate(perm)}
        shuf_tsmis = [tsmis[old_i] for old_i in perm]
        shuf_pairs = [((inv[f1], s1), (inv[f2], s2)) for (f1, s1), (f2, s2) in pairs]
        rng.shuffle(shuf_pairs)
        safe_shuf = assemble_safe_plusplus(shuf_tsmis, shuf_pairs)
        m2 = Chem.MolFromSmiles(safe_shuf)
        if m2 is not None:
            if Chem.MolToSmiles(m2, canonical=True, isomericSmiles=False) == rec["smiles_2d"]:
                ok_2d_shuf += 1
            if Chem.MolToSmiles(m2, canonical=True, isomericSmiles=True) == rec["smiles_iso"]:
                ok_iso_shuf += 1

    for sp in ("train", "valid", "test"):
        with open(args.work_dir / f"encoded_{sp}.pkl", "wb") as pf:
            pickle.dump(splits_records[sp], pf, protocol=pickle.HIGHEST_PROTOCOL)

    n_ver = max(len(sample_test), 1)
    report = {
        "vocab_size": len(final_vocab),
        "vocab_1atom_templates": n1_f,
        "vocab_multiatom_templates": nm_f,
        "max_heavy_atoms": args.max_heavy_atoms,
        "wall_seconds": round(time.time() - t0, 2),
        "splits": {
            sp: {
                "total_molecules": tot_counts[sp],
                "covered_molecules": cov_counts[sp],
                "coverage_rate": round(cov_counts[sp] / max(tot_counts[sp], 1), 5),
                "mean_tokens": round(tok_len_sums[sp] / max(cov_counts[sp], 1), 3),
                "mean_cut_bonds": round(cut_bond_sums[sp] / max(cov_counts[sp], 1), 3),
                "multi_atom_token_share": round(multi_tok_sums[sp] / max(all_tok_sums[sp], 1), 4),
                "backoff_triggered_rate": round(backoff_counts[sp] / max(cov_counts[sp], 1), 4),
            }
            for sp in ("train", "valid", "test")
        },
        "test_roundtrip_audit": {
            "verified_test_molecules": len(sample_test),
            "ordered_2d_exact_rate": round(ok_2d_ord / n_ver, 5),
            "ordered_isomeric_exact_rate": round(ok_iso_ord / n_ver, 5),
            "shuffled_2d_exact_rate": round(ok_2d_shuf / n_ver, 5),
            "shuffled_isomeric_exact_rate": round(ok_iso_shuf / n_ver, 5),
        },
    }
    (args.work_dir / "step1_codec_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
