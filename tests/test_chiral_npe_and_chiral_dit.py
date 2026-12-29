"""Automated verification suite for Chiral NPE tokenization and Chiral DiT dual-track results."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "experiments" / "chiral_npe_and_two_stage"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from codec_ported_safe import (  # noqa: E402
    assemble_safe_plusplus,
    encode_with_merge_tree_backoff,
    segment_molecule_with_merge_tree,
)
from export_slide9_split_matrices import build_track1_data, build_track2_data  # noqa: E402

CARBON_CHIRAL_WIKI_24 = [
    ("Levamlodipine", "CCOC(=O)C1=C(COCCN)NC(C)=C(C(=O)OC)[C@H]1c1ccccc1Cl"),
    ("Dextroamphetamine", "C[C@H](N)Cc1ccccc1"),
    ("Levobupivacaine", "CCCCN1CCCC[C@H]1C(=O)Nc1c(C)cccc1C"),
    ("Levocetirizine", "O=C(O)COCCN1CCN([C@H](c2ccccc2)c2ccc(Cl)cc2)CC1"),
    ("Dexchlorpheniramine", "CN(C)CC[C@H](c1ccc(Cl)cc1)c1ccccn1"),
    ("Escitalopram", "CN(C)CCC[C@@]1(c2ccc(F)cc2)OCc2cc(C#N)ccc21"),
    ("Dexfenfluramine", "CCN[C@@H](C)Cc1cccc(C(F)(F)F)c1"),
    ("Arformoterol", "COc1ccc(C[C@@H](C)NC[C@H](O)c2ccc(O)c(NC=O)c2)cc1"),
    ("Dexibuprofen", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"),
    ("Esketamine", "CN[C@]1(c2ccccc2Cl)CCCCC1=O"),
    ("Dexketoprofen", "C[C@@H](C(=O)O)c1cccc(C(=O)c2ccccc2)c1"),
    ("Dexmethylphenidate", "COC(=O)[C@H](c1ccccc1)[C@H]1CCCCN1"),
    ("Levomilnacipran", "CCN(CC)C(=O)[C@@]1(c2ccccc2)C[C@H]1CN"),
    ("Levofloxacin", "C[C@H]1COc2c(N3CCN(C)CC3)c(F)cc3c(=O)c(C(=O)O)cn1c23"),
    ("Levalbuterol", "CC(C)(C)NC[C@H](O)c1ccc(O)c(CO)c1"),
    ("Eszopiclone", "CN1CCN(C(=O)O[C@H]2c3nccnc3C(=O)N2c2ccc(Cl)cn2)CC1"),
    ("Ethambutol_(S,S)", "CC[C@@H](CO)NCCN[C@@H](CC)CO"),
    ("Ethambutol_(R,R)", "CC[C@H](CO)NCCN[C@H](CC)CO"),
    ("L-Dopa", "N[C@@H](Cc1ccc(O)c(O)c1)C(=O)O"),
    ("Penicillin_G", "CC1(C)[C@H](C(=O)O)N2C(=O)[C@@H](NC(=O)Cc3ccccc3)[C@H]2S1"),
    (
        "Dexamethasone",
        "C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@@]3(F)[C@@H](O)C[C@]2(C)[C@@]1(O)C(=O)CO",
    ),
    ("L-Propranolol", "CC(C)NC[C@H](O)COc1cccc2ccccc12"),
    ("Dextromethorphan", "COc1ccc2c(c1)[C@]13CCCC[C@@H]1[C@H](C2)N(C)CC3"),
    ("(S)-Carvedilol", "COc1ccccc1OCCNC[C@H](O)COc1cccc2[nH]c3ccccc3c12"),
]


def _load_vocab():
    vocab = json.loads((EXP_DIR / "vocab_3k.json").read_text(encoding="utf-8"))
    rings = set(
        (EXP_DIR / "config" / "trained-token.ring").read_text(encoding="utf-8").splitlines()[:300]
    )
    raw_merges = [
        json.loads(line)
        for line in (EXP_DIR / "config" / "merges.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    merges = {rule: int(freq) for _, rule, freq, _ in raw_merges[:2663]}
    return vocab, rings, merges


def test_chiral_npe_vocab_3k_invariants():
    vocab, _, _ = _load_vocab()
    assert len(vocab) == 3000
    n_1atom = sum(1 for row in vocab if row["n_heavy_atoms"] == 1)
    n_multi = sum(1 for row in vocab if row["n_heavy_atoms"] > 1)
    n_chiral = sum(1 for row in vocab if "@" in row["template_smiles"])
    assert n_1atom == 197
    assert n_multi == 2803
    assert n_chiral == 319
    for idx, row in enumerate(vocab):
        assert row["id"] == idx
        assert all(bo in (1, 2, 3) for bo in row["port_bond_orders"])


def test_propranolol_chirality_and_aromaticity_restoration():
    vocab, rings, merges = _load_vocab()
    id2smi = {row["id"]: row["template_smiles"] for row in vocab}
    smi2id = {row["template_smiles"]: row["id"] for row in vocab}
    allowed = set(smi2id)

    s_prop = "CC(C)NC[C@H](O)COc1cccc2ccccc12"
    r_prop = "CC(C)NC[C@@H](O)COc1cccc2ccccc12"

    seg_s = segment_molecule_with_merge_tree(s_prop, rings, merges)
    assert seg_s is not None
    mol_s, top_s, tree_s, canon_s, _ = seg_s
    frags_s, pairs_s, _, cov_s = encode_with_merge_tree_backoff(mol_s, top_s, tree_s, allowed)
    assert cov_s
    tids_s = [smi2id[tsmi] for tsmi, _, _ in frags_s]
    assert set(tids_s) == {492, 298, 208, 282}

    rng = random.Random(20261229)
    for _ in range(20):
        perm = list(range(len(tids_s)))
        rng.shuffle(perm)
        inv = {old: new for new, old in enumerate(perm)}
        shuf_smis = [id2smi[tids_s[old]] for old in perm]
        shuf_pairs = [
            ((inv[f2], s2), (inv[f1], s1)) if rng.random() < 0.5 else ((inv[f1], s1), (inv[f2], s2))
            for (f1, s1), (f2, s2) in pairs_s
        ]
        rng.shuffle(shuf_pairs)
        safe_str = assemble_safe_plusplus(shuf_smis, shuf_pairs)
        mol_rec = Chem.MolFromSmiles(safe_str)
        assert mol_rec is not None
        assert Chem.MolToSmiles(mol_rec, canonical=True, isomericSmiles=True) == canon_s
        assert sum(1 for b in mol_rec.GetBonds() if b.GetIsAromatic()) == 11

    # Swapping motif #298 -> #333 flips (S)-Propranolol to exact (R)-Propranolol
    r_smis = [id2smi[333 if t == 298 else t] for t in tids_s]
    mol_r = Chem.MolFromSmiles(assemble_safe_plusplus(r_smis, pairs_s))
    assert mol_r is not None
    assert Chem.MolToSmiles(mol_r, canonical=True, isomericSmiles=True) == r_prop

    # Split 6-piece Kekule benzene ring re-aromatizes automatically via RDKit sanitization
    t_ch = "C([*:1])=[*:2]"
    ring_pairs = [
        ((0, 1), (1, 1)),
        ((1, 0), (2, 0)),
        ((2, 1), (3, 1)),
        ((3, 0), (4, 0)),
        ((4, 1), (5, 1)),
        ((5, 0), (0, 0)),
    ]
    mol_bz = Chem.MolFromSmiles(assemble_safe_plusplus([t_ch] * 6, ring_pairs))
    assert mol_bz is not None
    assert Chem.MolToSmiles(mol_bz, canonical=True) == "c1ccccc1"
    assert all(b.GetIsAromatic() for b in mol_bz.GetBonds())


def test_wiki24_carbon_chiral_clinical_drugs_roundtrip():
    vocab, rings, merges = _load_vocab()
    allowed = {row["template_smiles"] for row in vocab}
    rng = random.Random(42)

    for drug_name, smi in CARBON_CHIRAL_WIKI_24:
        seg = segment_molecule_with_merge_tree(smi, rings, merges)
        assert seg is not None, drug_name
        mol, top_groups, tree, canon_iso, _ = seg
        frags, pairs, _, covered = encode_with_merge_tree_backoff(mol, top_groups, tree, allowed)
        assert covered, f"{drug_name} not covered by 3k vocabulary"
        tsmis = [tsmi for tsmi, _, _ in frags]
        perm = list(range(len(tsmis)))
        rng.shuffle(perm)
        inv = {old: new for new, old in enumerate(perm)}
        shuf_smis = [tsmis[old] for old in perm]
        shuf_pairs = [((inv[f1], s1), (inv[f2], s2)) for (f1, s1), (f2, s2) in pairs]
        rng.shuffle(shuf_pairs)
        rec_mol = Chem.MolFromSmiles(assemble_safe_plusplus(shuf_smis, shuf_pairs))
        assert rec_mol is not None, drug_name
        assert Chem.MolToSmiles(rec_mol, canonical=True, isomericSmiles=True) == canon_iso


def test_dual_track_benchmark_results_integrity():
    dual_dir = EXP_DIR / "results" / "dual_track_benchmark"
    t_exp = json.loads((dual_dir / "enantiopure_expanded_full_report.json").read_text("utf-8"))[
        "tasks"
    ]
    t_prev = json.loads((dual_dir / "fair_comparison_full_report.json").read_text("utf-8"))["tasks"]

    rows1, cols1, norm1, txt1, _ = build_track1_data(t_exp, t_prev)
    assert len(rows1) == 8
    assert len(cols1) == 16  # 13 tasks + 3 summary columns
    assert not np.isnan(norm1[:, :13]).any()
    assert txt1[0][13] == "97.7%"
    assert txt1[0][14] == "93.7%"
    assert txt1[0][15] == "31.1%"

    rows2, cols2, norm2, txt2, _ = build_track2_data(t_exp, t_prev)
    assert len(rows2) == 12  # 11 models + theoretical achiral 2D ceiling row
    assert len(cols2) == 12  # 10 tasks + 2 summary columns
    assert not np.isnan(norm2[:11, :10]).any()
    assert txt2[0][10] == "94.4%"
    assert txt2[0][11] == "#2.10"
    assert sum(1 for cell in txt2[0][:10] if cell.endswith("*")) == 4


def test_chiral_dit_pytorch_parameter_count_and_masks():
    try:
        import torch  # noqa: F401
    except ImportError:
        return

    from models import (
        MODEL_PRESETS,
        MaskedSetDiffusion,
        PortPointerAssembler,
        compute_state_and_valid_mask,
        extract_template_port_metadata,
        precompute_vocab_port_vectors,
    )

    vocab, _, _ = _load_vocab()
    meta = [extract_template_port_metadata(row["template_smiles"]) for row in vocab]
    _, _, _, static_feats = precompute_vocab_port_vectors(meta)
    p1_cfg = MODEL_PRESETS["base"]["model1"]
    p2_cfg = MODEL_PRESETS["base"]["model2"]
    m1 = MaskedSetDiffusion(vocab_size=len(vocab), static_port_feats=static_feats, **p1_cfg)
    m2 = PortPointerAssembler(vocab_size=len(vocab), **p2_cfg)

    n1 = sum(p.numel() for p in m1.parameters())
    n2 = sum(p.numel() for p in m2.parameters())
    assert n1 == 11_215_416
    assert n2 == 4_218_335
    assert n1 + n2 == 15_433_751

    matched, _, valid = compute_state_and_valid_mask(
        n_frags=3,
        port_frag=[0, 0, 1, 1, 2],
        port_bk=[0, 0, 0, 0, 0],
        known_pairs=[(0, 2)],
    )
    assert matched == [1, 0, 1, 0, 0]
    assert not valid[1, 3]
    assert valid[1, 4] and valid[3, 4]


if __name__ == "__main__":
    test_chiral_npe_vocab_3k_invariants()
    test_propranolol_chirality_and_aromaticity_restoration()
    test_wiki24_carbon_chiral_clinical_drugs_roundtrip()
    test_dual_track_benchmark_results_integrity()
    test_chiral_dit_pytorch_parameter_count_and_masks()
    print("All Chiral NPE and Chiral DiT verification tests passed.")
