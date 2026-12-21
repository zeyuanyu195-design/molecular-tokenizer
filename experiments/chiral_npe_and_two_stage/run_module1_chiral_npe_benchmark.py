"""Module 1: First-Principles NPE Tokenizer Benchmark (`Orig-NPE` vs `Port-NPE` vs `Chiral-NPE`).

Evaluates on identical unseen ChEMBL-35 test molecules and the full 26-drug Wikipedia `Enantiopure_drug` panel:
  1. `Orig-NPE` (`DemoDiff` 3,000 unported motif vocab `vocab3000ring300`)
  2. `Port-NPE` (`vocab_3k.json`, 3,000 port-embedded `[*:1..d]` fragments + `++1` SAFE assembly)
  3. `Chiral-NPE` (`ChiralNPECodec`, exact `Orig-NPE` 3,000 unported motif vocab + half-edge stereo/charge slots,
     direct `RWMol` permutation-parity graph decoding with zero 1D SAFE serialization)

Benchmarks:
  - Suite 1A: Full `89,792`-molecule unseen ChEMBL-35 held-out test set (`aligned_test.pkl.gz`)
              (compression ratio, node count, coverage, ordered & shuffled 2D topology exactness,
               tetrahedral `@/@@` exactness on all 26,476 chiral molecules, `E/Z` double-bond exactness
               on all 1,473 `E/Z` molecules, and full isomeric exactness).
  - Suite 1B: Stratified Multi-Stereocenter & Bridged/Spiro Complexity Suite (`1, 2, 3, 4, >=5` chiral centers
              + bridged/spiro chiral rings, up to 300 unseen test molecules per stratum).
  - Suite 1C: All 26 clinical drugs from Wikipedia `Enantiopure_drug` (18 FDA Chiral-Switch drugs including
              sulfoxide `[S@]=O` Esomeprazole & Armodafinil + 8 clinical stereoselectivity/toxicology drugs).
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
from rdkit.Chem import RWMol, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "upstream") not in sys.path:
    sys.path.insert(0, str(HERE / "upstream"))

import graphbpe as unported_npe  # noqa: E402
from utils.token import bond_type_map, canonicalize, correct_charge, smiles_to_molecule  # noqa: E402
from codec_chiral_npe import ChiralNPECodec, shuffle_chiral_npe_graph  # noqa: E402
from codec_ported_safe import (  # noqa: E402
    assemble_safe_plusplus,
    encode_with_merge_tree_backoff,
    segment_molecule_with_merge_tree,
)

WIKI_ENANTIOPURE_26: list[tuple[str, str, str]] = [
    # (Drug Name, Category, Canonical Isomeric SMILES)
    ("Levamlodipine", "chiral_switch", "CCOC(=O)C1=C(COCCN)NC(C)=C(C(=O)OC)[C@H]1c1ccccc1Cl"),
    ("Dextroamphetamine", "chiral_switch", "C[C@H](N)Cc1ccccc1"),
    ("Levobupivacaine", "chiral_switch", "CCCCN1CCCC[C@H]1C(=O)Nc1c(C)cccc1C"),
    ("Levocetirizine", "chiral_switch", "O=C(O)COCCN1CCN([C@H](c2ccccc2)c2ccc(Cl)cc2)CC1"),
    ("Dexchlorpheniramine", "chiral_switch", "CN(C)CC[C@H](c1ccc(Cl)cc1)c1ccccn1"),
    ("Escitalopram", "chiral_switch", "CN(C)CCC[C@@]1(c2ccc(F)cc2)OCc2cc(C#N)ccc21"),
    ("Dexfenfluramine", "chiral_switch", "CCN[C@@H](C)Cc1cccc(C(F)(F)F)c1"),
    ("Arformoterol", "chiral_switch", "COc1ccc(C[C@@H](C)NC[C@H](O)c2ccc(O)c(NC=O)c2)cc1"),
    ("Dexibuprofen", "chiral_switch_invivo_inversion", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"),
    ("Esketamine", "chiral_switch", "CN[C@]1(c2ccccc2Cl)CCCCC1=O"),
    ("Dexketoprofen", "chiral_switch", "C[C@@H](C(=O)O)c1cccc(C(=O)c2ccccc2)c1"),
    ("Dexmethylphenidate", "chiral_switch", "COC(=O)[C@H](c1ccccc1)[C@H]1CCCCN1"),
    ("Levomilnacipran", "chiral_switch", "CCN(CC)C(=O)[C@@]1(c2ccccc2)C[C@H]1CN"),
    ("Armodafinil", "chiral_switch_sulfoxide", "NC(=O)C[S@](=O)C(c1ccccc1)c1ccccc1"),
    ("Levofloxacin", "chiral_switch", "C[C@H]1COc2c(N3CCN(C)CC3)c(F)cc3c(=O)c(C(=O)O)cn1c23"),
    ("Esomeprazole", "chiral_switch_sulfoxide", "COc1ccc2[nH]c([S@](=O)Cc3ncc(C)c(OC)c3C)nc2c1"),
    ("Levalbuterol", "chiral_switch", "CC(C)(C)NC[C@H](O)c1ccc(O)c(CO)c1"),
    ("Eszopiclone", "chiral_switch", "CN1CCN(C(=O)O[C@H]2c3nccnc3C(=O)N2c2ccc(Cl)cn2)CC1"),
    ("Ethambutol_(S,S)_eutomer", "clinical_toxicity_cliff", "CC[C@@H](CO)NCCN[C@@H](CC)CO"),
    ("Ethambutol_(R,R)_blindness_distomer", "clinical_toxicity_cliff", "CC[C@H](CO)NCCN[C@H](CC)CO"),
    ("L-Dopa", "clinical_toxicity_cliff", "N[C@@H](Cc1ccc(O)c(O)c1)C(=O)O"),
    ("Penicillin_G", "clinical_biomimicry_3center", "CC1(C)[C@H](C(=O)O)N2C(=O)[C@@H](NC(=O)Cc3ccccc3)[C@H]2S1"),
    ("Dexamethasone", "clinical_steroid_8center", "C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@@]3(F)[C@@H](O)C[C@]2(C)[C@@]1(O)C(=O)CO"),
    ("L-Propranolol", "clinical_target_selectivity", "CC(C)NC[C@H](O)COc1cccc2ccccc12"),
    ("Dextromethorphan", "clinical_indication_split", "COc1ccc2c(c1)[C@]13CCCC[C@@H]1[C@H](C2)N(C)CC3"),
    ("(S)-Carvedilol", "clinical_dual_receptor_100x_beta", "COc1ccccc1OCCNC[C@H](O)COc1cccc2[nH]c3ccccc3c12"),
]

# Worker globals
_CHIRAL_CODEC: ChiralNPECodec | None = None
_PORTED_RINGS: set[str] | None = None
_PORTED_MERGES: dict[str, int] | None = None
_PORTED_VOCAB_SET: set[str] | None = None
_PORTED_ID2SMI: list[str] | None = None


def _strip_ez(mol: Chem.Mol) -> str:
    m = Chem.Mol(mol)
    for b in m.GetBonds():
        b.SetStereo(Chem.BondStereo.STEREONONE)
        b.SetBondDir(Chem.BondDir.NONE)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


def _strip_tetra(mol: Chem.Mol) -> str:
    m = Chem.Mol(mol)
    for a in m.GetAtoms():
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


def _has_stereogenic_ez(mol: Chem.Mol) -> bool:
    for b in mol.GetBonds():
        if b.GetStereo() in (
            Chem.BondStereo.STEREOZ,
            Chem.BondStereo.STEREOE,
            Chem.BondStereo.STEREOCIS,
            Chem.BondStereo.STEREOTRANS,
        ):
            return True
    return False


def _has_tetra(mol: Chem.Mol) -> bool:
    for a in mol.GetAtoms():
        if a.GetChiralTag() in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
            return True
    return False


def _orig_npe_encode_decode(codec: ChiralNPECodec, smi: str, rng: random.Random):
    """Exact Orig-NPE (`DemoDiff` unported 3k NPE without stereo slots or multi-edge backoff)."""
    try:
        smi_cano = canonicalize(smi, kekulize=True)
        orig_mol = smiles_to_molecule(smi_cano, kekulize=True)
        if orig_mol is None or orig_mol.GetNumAtoms() == 0:
            return None
        proc = unported_npe.MolecularSubgraphProcessor(
            smi_cano, orig_mol, kekulize=True, simple_mode=False, allowable_rings=codec.rings
        )
        while True:
            best_f = -1
            best_s = ""
            for ns in proc.get_nei_smis():
                fq = codec.node_freqs.get(ns, -1)
                if fq > best_f:
                    best_f = fq
                    best_s = ns
            if best_f < 0:
                break
            proc.merge(best_s)

        sub_res = proc.get_smis_subgraphs()
        L = len(sub_res)
        if L == 0:
            return None
        node_types = []
        atom_to_sub_pos = {}
        for s_idx, (sub_smi, _aidxs, new_to_old) in enumerate(sub_res):
            nid = codec.node_to_idx.get(sub_smi, -1)
            if nid < 0 or nid >= 3000:
                return None
            node_types.append(nid)
            amaps = codec.idx_to_amaps[nid]
            for local_idx, amap in enumerate(amaps):
                if local_idx in new_to_old:
                    atom_to_sub_pos[new_to_old[local_idx]] = (s_idx, amap)

        seen_pair = set()
        edges = []
        for bnd in orig_mol.GetBonds():
            u, v = bnd.GetBeginAtomIdx(), bnd.GetEndAtomIdx()
            if u not in atom_to_sub_pos or v not in atom_to_sub_pos:
                continue
            si, pi = atom_to_sub_pos[u]
            sj, pj = atom_to_sub_pos[v]
            if si != sj and (si, sj) not in seen_pair:
                seen_pair.add((si, sj))
                seen_pair.add((sj, si))
                bt_idx = int(bond_type_map.get(bnd.GetBondType(), 0))
                edges.append((si, sj, bt_idx, pi, pj))

        def _dec(nt_list, ed_list):
            rw = RWMol()
            p2a = {}
            for s_i, vid in enumerate(nt_list):
                smol = codec.cached_mols[vid]
                amaps = codec.idx_to_amaps[vid]
                l2g = {}
                for li, atom in enumerate(smol.GetAtoms()):
                    na = Chem.Atom(atom.GetSymbol())
                    na.SetFormalCharge(atom.GetFormalCharge())
                    na.SetChiralTag(atom.GetChiralTag())
                    if atom.GetIsotope():
                        na.SetIsotope(atom.GetIsotope())
                    gi = rw.AddAtom(na)
                    l2g[li] = gi
                    p2a[(s_i, amaps[li])] = gi
                for bnd in smol.GetBonds():
                    u0, v0 = l2g[bnd.GetBeginAtomIdx()], l2g[bnd.GetEndAtomIdx()]
                    rw.AddBond(u0, v0, bnd.GetBondType())
                    nb = rw.GetBondBetweenAtoms(u0, v0)
                    nb.SetStereo(bnd.GetStereo())
                    nb.SetBondDir(bnd.GetBondDir())
            inv_bt = {idx: bt for bt, idx in bond_type_map.items()}
            for (i, j, bti, pi, pj) in ed_list:
                ai, aj = p2a.get((i, pi)), p2a.get((j, pj))
                if ai is not None and aj is not None and ai != aj and rw.GetBondBetweenAtoms(ai, aj) is None:
                    rw.AddBond(ai, aj, inv_bt.get(bti, Chem.BondType.SINGLE))
            rw = correct_charge(rw)
            fm = rw.GetMol()
            Chem.SanitizeMol(fm)
            s_full = Chem.MolToSmiles(fm, canonical=True, isomericSmiles=True)
            if not s_full or "." in s_full:
                return None
            lm = Chem.MolFromSmiles(s_full)
            return Chem.MolToSmiles(lm, canonical=True, isomericSmiles=True) if lm else None

        dec_ord = _dec(node_types, edges)
        perm = list(range(L))
        rng.shuffle(perm)
        inv = [0] * L
        for ni, oi in enumerate(perm):
            inv[oi] = ni
        sh_nt = [node_types[oi] for oi in perm]
        sh_ed = []
        for (i, j, bti, pi, pj) in edges:
            ni, nj = inv[i], inv[j]
            if rng.random() < 0.5:
                sh_ed.append((nj, ni, bti, pj, pi))
            else:
                sh_ed.append((ni, nj, bti, pi, pj))
        rng.shuffle(sh_ed)
        dec_shuf = _dec(sh_nt, sh_ed)
        return L, dec_ord, dec_shuf
    except Exception:
        return None


def _ported_npe_decode_from_record(tids: list[int], pairs: list, id2smi: list[str], rng: random.Random):
    L = len(tids)
    tsmis = [id2smi[int(t)] for t in tids]
    p_norm = [((int(a[0]), int(a[1])), (int(b[0]), int(b[1]))) for a, b in pairs]
    s_ord = assemble_safe_plusplus(tsmis, p_norm)
    m_ord = Chem.MolFromSmiles(s_ord)
    dec_ord = Chem.MolToSmiles(m_ord, canonical=True, isomericSmiles=True) if (m_ord and "." not in Chem.MolToSmiles(m_ord)) else None

    perm = list(range(L))
    rng.shuffle(perm)
    inv = [0] * L
    for ni, oi in enumerate(perm):
        inv[oi] = ni
    sh_tsmis = [tsmis[oi] for oi in perm]
    sh_pairs = []
    for (f1, s1), (f2, s2) in p_norm:
        a1, a2 = (inv[f1], s1), (inv[f2], s2)
        sh_pairs.append((a2, a1) if rng.random() < 0.5 else (a1, a2))
    rng.shuffle(sh_pairs)
    s_sh = assemble_safe_plusplus(sh_tsmis, sh_pairs)
    m_sh = Chem.MolFromSmiles(s_sh)
    dec_sh = Chem.MolToSmiles(m_sh, canonical=True, isomericSmiles=True) if (m_sh and "." not in Chem.MolToSmiles(m_sh)) else None
    return L, dec_ord, dec_sh


def _init_m1_worker(token_prefix: str, rings_list: list[str], merge_freqs: dict[str, int], ported_templates: list[str]):
    global _CHIRAL_CODEC, _PORTED_RINGS, _PORTED_MERGES, _PORTED_VOCAB_SET, _PORTED_ID2SMI
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    RDLogger.DisableLog("rdApp.*")
    _CHIRAL_CODEC = ChiralNPECodec(token_prefix)
    _PORTED_RINGS = set(rings_list)
    _PORTED_MERGES = merge_freqs
    _PORTED_ID2SMI = list(ported_templates)
    _PORTED_VOCAB_SET = set(ported_templates)


def _eval_chunk_worker(args_tup: tuple[int, list[dict[str, Any]]]):
    chunk_idx, recs = args_tup
    rng = random.Random(20261219 + chunk_idx * 997)
    stats = {
        k: {
            "total": 0,
            "covered": 0,
            "sum_atoms": 0,
            "sum_nodes": 0,
            "ord_2d_ok": 0,
            "shuf_2d_ok": 0,
            "n_tetra": 0,
            "ord_tetra_ok": 0,
            "shuf_tetra_ok": 0,
            "n_ez": 0,
            "ord_ez_ok": 0,
            "shuf_ez_ok": 0,
            "ord_full_iso_ok": 0,
            "shuf_full_iso_ok": 0,
        }
        for k in ("orig_npe_3k", "port_npe_3k", "chiral_npe_3k")
    }
    # Stratified multi-chiral counters: `1, 2, 3, 4, 5_plus, bridged_spiro`
    strata = {
        st: {k: {"n": 0, "sum_nodes": 0, "shuf_tetra_ok": 0, "shuf_full_iso_ok": 0} for k in stats}
        for st in ("1", "2", "3", "4", "5_plus", "bridged_spiro")
    }

    for r in recs:
        smi_raw = r["smiles_iso"]
        src_m = Chem.MolFromSmiles(smi_raw)
        if src_m is None:
            continue
        Chem.AssignStereochemistry(src_m, cleanIt=True, force=True)
        gt_iso = Chem.MolToSmiles(src_m, canonical=True, isomericSmiles=True)
        gt_mol = Chem.MolFromSmiles(gt_iso)
        if gt_mol is None:
            continue
        gt_2d = Chem.MolToSmiles(gt_mol, canonical=True, isomericSmiles=False)
        n_atoms = gt_mol.GetNumAtoms()
        has_tet = _has_tetra(gt_mol)
        has_ez = _has_stereogenic_ez(gt_mol)
        gt_no_ez = _strip_ez(gt_mol) if has_tet else ""
        gt_no_tet = _strip_tetra(gt_mol) if has_ez else ""

        chiral_centers = Chem.FindMolChiralCenters(gt_mol, includeUnassigned=False)
        n_cc = len(chiral_centers)
        n_bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(gt_mol)
        n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(gt_mol)

        mol_strata = []
        if n_cc == 1:
            mol_strata.append("1")
        elif n_cc == 2:
            mol_strata.append("2")
        elif n_cc == 3:
            mol_strata.append("3")
        elif n_cc == 4:
            mol_strata.append("4")
        elif n_cc >= 5:
            mol_strata.append("5_plus")
        if n_cc >= 1 and (n_bridge > 0 or n_spiro > 0):
            mol_strata.append("bridged_spiro")

        # 1. Orig-NPE
        res_orig = _orig_npe_encode_decode(_CHIRAL_CODEC, gt_iso, rng)
        # 2. Port-NPE (from pre-encoded `tids, pairs` if present, else on-the-fly)
        if "tids" in r and "pairs" in r:
            res_port = _ported_npe_decode_from_record(r["tids"], r["pairs"], _PORTED_ID2SMI, rng)
        else:
            seg = segment_molecule_with_merge_tree(gt_iso, _PORTED_RINGS, _PORTED_MERGES)
            res_port = None
            if seg is not None:
                pmol, top_g, tree, _, _ = seg
                frags, pairs, _, cov_p = encode_with_merge_tree_backoff(pmol, top_g, tree, _PORTED_VOCAB_SET)
                if cov_p:
                    tsmis = [f[0] for f in frags]
                    t2i = {s: idx for idx, s in enumerate(tsmis)}
                    res_port = _ported_npe_decode_from_record(list(range(len(tsmis))), pairs, tsmis, rng)

        # 3. Chiral-NPE
        enc_ch = _CHIRAL_CODEC.encode(gt_iso)
        res_chiral = None
        if enc_ch is not None:
            d_ord = _CHIRAL_CODEC.decode(enc_ch["node_types"], enc_ch["edges"])
            sn, se = shuffle_chiral_npe_graph(enc_ch["node_types"], enc_ch["edges"], rng)
            d_sh = _CHIRAL_CODEC.decode(sn, se)
            res_chiral = (len(enc_ch["node_types"]), d_ord, d_sh)

        for key, res in (("orig_npe_3k", res_orig), ("port_npe_3k", res_port), ("chiral_npe_3k", res_chiral)):
            st = stats[key]
            st["total"] += 1
            if res is None:
                continue
            L_n, d_ord, d_sh = res
            st["covered"] += 1
            st["sum_atoms"] += n_atoms
            st["sum_nodes"] += L_n
            if has_tet:
                st["n_tetra"] += 1
            if has_ez:
                st["n_ez"] += 1

            for prefix, dec_smi in (("ord", d_ord), ("shuf", d_sh)):
                if dec_smi is None:
                    continue
                if dec_smi == gt_iso:
                    st[f"{prefix}_full_iso_ok"] += 1
                    st[f"{prefix}_2d_ok"] += 1
                    if has_tet:
                        st[f"{prefix}_tetra_ok"] += 1
                    if has_ez:
                        st[f"{prefix}_ez_ok"] += 1
                else:
                    dm = Chem.MolFromSmiles(dec_smi)
                    if dm is not None:
                        if Chem.MolToSmiles(dm, canonical=True, isomericSmiles=False) == gt_2d:
                            st[f"{prefix}_2d_ok"] += 1
                        if has_tet and _strip_ez(dm) == gt_no_ez:
                            st[f"{prefix}_tetra_ok"] += 1
                        if has_ez and _strip_tetra(dm) == gt_no_tet:
                            st[f"{prefix}_ez_ok"] += 1

            # Update multi-chiral strata if covered
            sh_tet_match = False
            sh_iso_match = (d_sh == gt_iso)
            if sh_iso_match:
                sh_tet_match = True
            elif d_sh is not None and has_tet:
                dm = Chem.MolFromSmiles(d_sh)
                if dm is not None and _strip_ez(dm) == gt_no_ez:
                    sh_tet_match = True
            for m_st in mol_strata:
                sc = strata[m_st][key]
                sc["n"] += 1
                sc["sum_nodes"] += L_n
                if sh_tet_match:
                    sc["shuf_tetra_ok"] += 1
                if sh_iso_match:
                    sc["shuf_full_iso_ok"] += 1

    return stats, strata


def _finalize_stats(raw: dict[str, int]) -> dict[str, Any]:
    cov = max(1, raw["covered"])
    ntet = max(1, raw["n_tetra"])
    nez = max(1, raw["n_ez"])
    return {
        **raw,
        "coverage_pct": round(100.0 * raw["covered"] / max(1, raw["total"]), 4),
        "mean_nodes_per_mol": round(raw["sum_nodes"] / cov, 4),
        "atoms_per_node_compression": round(raw["sum_atoms"] / max(1, raw["sum_nodes"]), 4),
        "ord_2d_exact_pct": round(100.0 * raw["ord_2d_ok"] / cov, 4),
        "shuf_2d_exact_pct": round(100.0 * raw["shuf_2d_ok"] / cov, 4),
        "ord_tetra_exact_pct": round(100.0 * raw["ord_tetra_ok"] / ntet, 4),
        "shuf_tetra_exact_pct": round(100.0 * raw["shuf_tetra_ok"] / ntet, 4),
        "ord_ez_exact_pct": round(100.0 * raw["ord_ez_ok"] / nez, 4),
        "shuf_ez_exact_pct": round(100.0 * raw["shuf_ez_ok"] / nez, 4),
        "ord_full_isomeric_exact_pct": round(100.0 * raw["ord_full_iso_ok"] / cov, 4),
        "shuf_full_isomeric_exact_pct": round(100.0 * raw["shuf_full_iso_ok"] / cov, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--token-prefix", type=str, required=True)
    ap.add_argument("--aligned-test-pkl", type=str, required=True)
    ap.add_argument("--ported-vocab-json", type=str, required=True)
    ap.add_argument("--ported-config-dir", type=str, required=True)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    n_workers = args.workers if args.workers > 0 else max(2, int(os.environ.get("SENSECORE_CPU_CORES", "8")) - 2)

    ported_vj = json.loads(Path(args.ported_vocab_json).read_text(encoding="utf-8"))
    ported_templates = [x["template_smiles"] for x in ported_vj]
    cfg_dir = Path(args.ported_config_dir)
    rings_list = (cfg_dir / "trained-token.ring").read_text(encoding="utf-8").splitlines()[:300]
    rules = [json.loads(s) for s in (cfg_dir / "merges.jsonl").read_text(encoding="utf-8").splitlines()[:2663]]
    merge_freqs = {r: int(f) for _, r, f, _ in rules}

    print(f"[Module-1] Loading held-out test set from {args.aligned_test_pkl}...", flush=True)
    with gzip.open(args.aligned_test_pkl, "rb") as gz:
        test_recs = pickle.load(gz)

    # Align sc01 token IDs if needed
    sc01_vp = HERE / "sc01_vocab_3k.json"
    if sc01_vp.is_file():
        sc01_vj = json.loads(sc01_vp.read_text(encoding="utf-8"))
        tmap = {x["template_smiles"]: int(x["id"]) for x in ported_vj}
        remap = [tmap[x["template_smiles"]] for x in sc01_vj]
        if any(i != remap[i] for i in range(len(remap))):
            for r in test_recs:
                if "tids" in r:
                    r["tids"] = [remap[t] for t in r["tids"]]

    print(f"[Module-1] Evaluating {len(test_recs):,} unseen ChEMBL-35 test molecules across {n_workers} workers...", flush=True)

    # 1. Suite 1C: Wikipedia Enantiopure 26 clinical drugs in main process
    _init_m1_worker(args.token_prefix, rings_list, merge_freqs, ported_templates)
    rng_w = random.Random(20261219)
    wiki_rows = []
    wiki_summary = {k: {"exact_ord": 0, "exact_shuf": 0, "2d_shuf": 0, "sum_nodes": 0, "covered": 0} for k in ("orig_npe_3k", "port_npe_3k", "chiral_npe_3k")}

    for name, cat, smi in WIKI_ENANTIOPURE_26:
        m = Chem.MolFromSmiles(smi)
        Chem.AssignStereochemistry(m, cleanIt=True, force=True)
        gt_iso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
        gt_2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)

        r_orig = _orig_npe_encode_decode(_CHIRAL_CODEC, gt_iso, rng_w)
        seg = segment_molecule_with_merge_tree(gt_iso, _PORTED_RINGS, _PORTED_MERGES)
        r_port = None
        if seg is not None:
            pmol, top_g, tree, _, _ = seg
            frags, pairs, _, cov_p = encode_with_merge_tree_backoff(pmol, top_g, tree, _PORTED_VOCAB_SET)
            if cov_p:
                tsmis = [f[0] for f in frags]
                r_port = _ported_npe_decode_from_record(list(range(len(tsmis))), pairs, tsmis, rng_w)

        enc_c = _CHIRAL_CODEC.encode(gt_iso)
        r_ch = None
        if enc_c is not None:
            do = _CHIRAL_CODEC.decode(enc_c["node_types"], enc_c["edges"])
            sn, se = shuffle_chiral_npe_graph(enc_c["node_types"], enc_c["edges"], rng_w)
            ds = _CHIRAL_CODEC.decode(sn, se)
            r_ch = (len(enc_c["node_types"]), do, ds)

        row_detail = {"drug": name, "category": cat, "gt_isomeric_smiles": gt_iso, "heavy_atoms": m.GetNumAtoms()}
        for k, res in (("orig_npe_3k", r_orig), ("port_npe_3k", r_port), ("chiral_npe_3k", r_ch)):
            if res is None:
                row_detail[k] = {"covered": False}
            else:
                Ln, do, ds = res
                wiki_summary[k]["covered"] += 1
                wiki_summary[k]["sum_nodes"] += Ln
                eo = (do == gt_iso)
                es = (ds == gt_iso)
                e2d = (ds is not None and Chem.MolFromSmiles(ds) is not None and Chem.MolToSmiles(Chem.MolFromSmiles(ds), canonical=True, isomericSmiles=False) == gt_2d)
                if eo:
                    wiki_summary[k]["exact_ord"] += 1
                if es:
                    wiki_summary[k]["exact_shuf"] += 1
                if e2d:
                    wiki_summary[k]["2d_shuf"] += 1
                row_detail[k] = {"covered": True, "n_nodes": Ln, "exact_ord": eo, "exact_shuf": es, "2d_shuf": e2d, "decoded_shuf": ds}
        wiki_rows.append(row_detail)

    for k, ws in wiki_summary.items():
        c = max(1, ws["covered"])
        ws["total"] = len(WIKI_ENANTIOPURE_26)
        ws["exact_shuf_pct"] = round(100.0 * ws["exact_shuf"] / len(WIKI_ENANTIOPURE_26), 2)
        ws["mean_nodes"] = round(ws["sum_nodes"] / c, 3)

    print(f"[Module-1 Wiki-Enantiopure-26] Summary: {json.dumps(wiki_summary)}", flush=True)

    # 2. Suite 1A & 1B across multiprocessing pool
    chunk_size = 500
    chunks = [(i, test_recs[i * chunk_size : (i + 1) * chunk_size]) for i in range((len(test_recs) + chunk_size - 1) // chunk_size)]
    agg_stats = {
        k: {
            "total": 0, "covered": 0, "sum_atoms": 0, "sum_nodes": 0,
            "ord_2d_ok": 0, "shuf_2d_ok": 0, "n_tetra": 0, "ord_tetra_ok": 0, "shuf_tetra_ok": 0,
            "n_ez": 0, "ord_ez_ok": 0, "shuf_ez_ok": 0, "ord_full_iso_ok": 0, "shuf_full_iso_ok": 0,
        }
        for k in ("orig_npe_3k", "port_npe_3k", "chiral_npe_3k")
    }
    agg_strata = {
        st: {k: {"n": 0, "sum_nodes": 0, "shuf_tetra_ok": 0, "shuf_full_iso_ok": 0} for k in agg_stats}
        for st in ("1", "2", "3", "4", "5_plus", "bridged_spiro")
    }

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers, initializer=_init_m1_worker, initargs=(args.token_prefix, rings_list, merge_freqs, ported_templates)) as pool:
        for idx_done, (st_part, str_part) in enumerate(pool.imap_unordered(_eval_chunk_worker, chunks), 1):
            for k in agg_stats:
                for metric_k, val in st_part[k].items():
                    agg_stats[k][metric_k] += val
            for st_name in agg_strata:
                for k in agg_stats:
                    for mk, val in str_part[st_name][k].items():
                        agg_strata[st_name][k][mk] += val
            if idx_done % 40 == 0 or idx_done == len(chunks):
                print(f"[Module-1] Processed {idx_done}/{len(chunks)} chunks ({time.time()-t0:.1f}s)", flush=True)

    suite1a = {k: _finalize_stats(agg_stats[k]) for k in agg_stats}
    suite1b = {}
    for st_name, by_tok in agg_strata.items():
        suite1b[st_name] = {}
        for k, d in by_tok.items():
            n_m = max(1, d["n"])
            suite1b[st_name][k] = {
                "n_covered": d["n"],
                "mean_nodes": round(d["sum_nodes"] / n_m, 3),
                "shuf_tetra_exact_pct": round(100.0 * d["shuf_tetra_ok"] / n_m, 3),
                "shuf_full_isomeric_exact_pct": round(100.0 * d["shuf_full_iso_ok"] / n_m, 3),
            }

    out_report = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "n_test_molecules": len(test_recs),
        "suite1a_full_chembl35_test": suite1a,
        "suite1b_multichiral_and_bridged_spiro": suite1b,
        "suite1c_wikipedia_enantiopure_26_summary": wiki_summary,
        "suite1c_wikipedia_enantiopure_26_per_drug": wiki_rows,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Module-1 DONE] Saved report to {out_p} in {time.time()-t0:.1f}s", flush=True)
    print(json.dumps({"suite1a": suite1a, "wiki26": wiki_summary}, indent=2))


if __name__ == "__main__":
    main()
