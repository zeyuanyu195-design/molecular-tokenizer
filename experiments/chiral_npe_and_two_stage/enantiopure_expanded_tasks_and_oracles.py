"""Expanded Wikipedia `Enantiopure_drug` Chirality-Sensitive Tasks, 3D Co-Crystal Pocket Prep, and Oracles.

Implements 6 new non-overlapping chirality-sensitive tasks grounded directly in
`https://en.wikipedia.org/wiki/Enantiopure_drug` (and its main `Chiral_switch` table):

1. `E1_dextromethorphan` (`N = 3,000`):
   3 bridged morphinan carbon stereocenters (`D-Dextromethorphan` OTC antitussive eutomer vs
   mirror `L-Levomethorphan` Schedule-II opioid analgesic distomer; achiral 2D ceiling = 0.579).
2. `E2_benzylpenicillin` (`N = 3,000`):
   3 contiguous fused beta-lactam/thiazolidine stereocenters `(2S,5R,6R)` mimicking bacterial
   `D-Ala-D-Ala` cell-wall peptide (`Penicillin G`; achiral 2D ceiling = 0.571).
3. `E3_dexmethylphenidate` (`N = 3,000`):
   2 `threo-(2R,2'R)` stereocenters (`Focalin` DAT/NET blocker vs `(2S,2'S)` inactive enantiomer
   and two `erythro` diastereomers causing peripheral side effects; achiral 2D ceiling = 0.595).
4. `E4_levomilnacipran` (`N = 3,000`):
   2 rigid cyclopropane `cis-(1S,2R)` stereocenters (`Fetzima` potent SNRI eutomer vs weak
   `(1R,2S)` enantiomer and `trans` diastereomers; achiral 2D ceiling = 0.611).
5. `E5_pdb7eu7_esketamine` (`N = 500`):
   Quaternary stereocenter `[C@]` `(S)-Esketamine` inside Human GluN1-GluN2A NMDA Receptor
   Cryo-EM co-crystal binding pore (`PDB: 7EU7`, ligand `JC9` chain `D` res `905`).
   Evaluated by 17-rule `TartarusStructuralFilter` + `smina.static` 3D pocket docking +
   proper-rotation `SO(3)` 3D bioactive-pose chiral pharmacophore/shape alignment.
6. `E6_pdb4z2d_levofloxacin` (`N = 500`):
   Tricyclic benzoxazine `(S)-Levofloxacin` inside *S. pneumoniae* DNA Gyrase cleavage complex
   X-ray co-crystal pocket (`PDB: 4Z2D`, ligand `LFX` chain `F` res `102`).
   Evaluated by 17-rule `TartarusStructuralFilter` + `smina.static` 3D pocket docking +
   proper-rotation `SO(3)` 3D bioactive-pose chiral pharmacophore/shape alignment.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, QED, rdMolAlign, rdMolDescriptors, rdShapeHelpers
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

from docking_oracles_3d import TartarusStructuralFilter
from oracles_and_mining import sascorer
from oracles_chiral_benchmarks import _embed_lowest_mmff_mol
from suites_3def_and_hsf import (
    _embed_mmff_confs,
    _pharm_gauss_tanimoto,
    _pharm_points_dict,
    _reflect_mol_3d,
)

RDLogger.DisableLog("rdApp.*")


# ==============================================================================
# 1. Authoritative Wikipedia `Enantiopure_drug` Specifications
# ==============================================================================

ENANTIOPURE_EXPANDED_SPECS: dict[str, dict[str, Any]] = {
    "E1_dextromethorphan": {
        "title": "Dextromethorphan vs Levomethorphan (3 Bridged Morphinan Centers, Matched N=3,000)",
        "drug_name": "Dextromethorphan (D-isomer eutomer vs L-Levomethorphan opioid distomer)",
        "wiki_section": "Wikipedia Enantiopure_drug — Examples (Methorphan)",
        "kind": "chiral_rediscovery",
        "budget_n": 3000,
        "n_stereocenters": 3,
        "eutomer_smiles": "COc1ccc2c(c1)[C@]13CCCC[C@@H]1[C@H](C2)N(C)CC3",
        "distomer_smiles": [
            "COc1ccc2c(c1)[C@@]13CCCC[C@H]1[C@@H](C2)N(C)CC3",
        ],
    },
    "E2_benzylpenicillin": {
        "title": "Benzylpenicillin / Penicillin G (3 Fused Beta-Lactam Centers, Matched N=3,000)",
        "drug_name": "Benzylpenicillin ((2S,5R,6R) D-Ala-D-Ala mimic eutomer)",
        "wiki_section": "Wikipedia Enantiopure_drug — Examples (Penicillin)",
        "kind": "chiral_rediscovery",
        "budget_n": 3000,
        "n_stereocenters": 3,
        "eutomer_smiles": "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O",
        "distomer_smiles": [
            "CC1(C)S[C@H]2[C@@H](NC(=O)Cc3ccccc3)C(=O)N2[C@@H]1C(=O)O",
            "CC1(C)S[C@@H]2[C@@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O",
            "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@@H]1C(=O)O",
        ],
    },
    "E3_dexmethylphenidate": {
        "title": "Dexmethylphenidate / Focalin (2 threo-(2R,2'R) Centers, Matched N=3,000)",
        "drug_name": "Dexmethylphenidate ((2R,2'R) DAT eutomer vs (2S,2'S) & erythro distomers)",
        "wiki_section": "Wikipedia Enantiopure_drug — Chiral Switch Table (Methylphenidate -> Dexmethylphenidate)",
        "kind": "chiral_rediscovery",
        "budget_n": 3000,
        "n_stereocenters": 2,
        "eutomer_smiles": "COC(=O)[C@@H]([C@H]1CCCCN1)c1ccccc1",
        "distomer_smiles": [
            "COC(=O)[C@H]([C@@H]1CCCCN1)c1ccccc1",
            "COC(=O)[C@H]([C@H]1CCCCN1)c1ccccc1",
            "COC(=O)[C@@H]([C@@H]1CCCCN1)c1ccccc1",
        ],
    },
    "E4_levomilnacipran": {
        "title": "Levomilnacipran / Fetzima (2 Cyclopropane cis-(1S,2R) Centers, Matched N=3,000)",
        "drug_name": "Levomilnacipran ((1S,2R) cyclopropane SNRI eutomer vs (1R,2S) & trans distomers)",
        "wiki_section": "Wikipedia Enantiopure_drug — Chiral Switch Table (Milnacipran -> Levomilnacipran)",
        "kind": "chiral_rediscovery",
        "budget_n": 3000,
        "n_stereocenters": 2,
        "eutomer_smiles": "CCN(CC)C(=O)[C@@]1(c2ccccc2)C[C@H]1CN",
        "distomer_smiles": [
            "CCN(CC)C(=O)[C@]1(c2ccccc2)C[C@@H]1CN",
            "CCN(CC)C(=O)[C@@]1(c2ccccc2)C[C@@H]1CN",
            "CCN(CC)C(=O)[C@]1(c2ccccc2)C[C@H]1CN",
        ],
    },
    "E5_pdb7eu7_esketamine": {
        "title": "Esketamine 3D NMDA Receptor Pocket (PDB: 7EU7 Quaternary Center, Matched N=500)",
        "drug_name": "Esketamine ((S)-Ketamine quaternary [C@] NMDA eutomer vs (R)-Arketamine)",
        "wiki_section": "Wikipedia Enantiopure_drug — Featured Esketamine vs Arketamine + PDB 7EU7",
        "kind": "pdb_3d_stereoselective",
        "pdb_id": "7EU7",
        "lig_resname": "JC9",
        "lig_chain": "D",
        "lig_resnum": "905",
        "budget_n": 500,
        "n_stereocenters": 1,
        "eutomer_smiles": "CN[C@]1(c2ccccc2Cl)CCCCC1=O",
        "distomer_smiles": [
            "CN[C@@]1(c2ccccc2Cl)CCCCC1=O",
        ],
    },
    "E6_pdb4z2d_levofloxacin": {
        "title": "Levofloxacin 3D DNA Gyrase Pocket (PDB: 4Z2D Tricyclic Center, Matched N=500)",
        "drug_name": "Levofloxacin ((S)-Ofloxacin DNA gyrase eutomer vs (R)-Ofloxacin distomer)",
        "wiki_section": "Wikipedia Enantiopure_drug & Chiral_switch — Levofloxacin + PDB 4Z2D",
        "kind": "pdb_3d_stereoselective",
        "pdb_id": "4Z2D",
        "lig_resname": "LFX",
        "lig_chain": "F",
        "lig_resnum": "102",
        "budget_n": 500,
        "n_stereocenters": 1,
        "eutomer_smiles": "C[C@H]1COc2c(N3CCN(C)CC3)c(F)cc3c(=O)c(C(=O)O)cn1c23",
        "distomer_smiles": [
            "C[C@@H]1COc2c(N3CCN(C)CC3)c(F)cc3c(=O)c(C(=O)O)cn1c23",
        ],
    },
}


# ==============================================================================
# 2. Pre-compiled Chiral Rediscovery & Enantioselectivity Evaluator
# ==============================================================================

_PRECOMPILED_FP_REFS: dict[str, dict[str, Any]] = {}


def _get_fp_ref(task_key: str) -> dict[str, Any]:
    if task_key not in _PRECOMPILED_FP_REFS:
        spec = ENANTIOPURE_EXPANDED_SPECS[task_key]
        me = Chem.MolFromSmiles(spec["eutomer_smiles"])
        mds = [Chem.MolFromSmiles(s) for s in spec["distomer_smiles"]]
        _PRECOMPILED_FP_REFS[task_key] = {
            "eut_iso": Chem.MolToSmiles(me, canonical=True, isomericSmiles=True),
            "eut_2d": Chem.MolToSmiles(me, canonical=True, isomericSmiles=False),
            "fp_eut_chi": AllChem.GetMorganFingerprint(me, radius=3, useChirality=True),
            "fp_eut_2d": AllChem.GetMorganFingerprint(me, radius=3, useChirality=False),
            "fp_dis_chi": [AllChem.GetMorganFingerprint(md, radius=3, useChirality=True) for md in mds if md is not None],
        }
    return _PRECOMPILED_FP_REFS[task_key]


def score_enantiopure_rediscovery_detail(smi: str | None, task_key: str) -> dict[str, float]:
    """Deterministic chiral Morgan-r3 Tanimoto matching `fp_albuterol` & `fp_mestranol`,
    plus explicit `enantio_gap = Sim_chiral(M, eutomer) - max_{D} Sim_chiral(M, distomer_D)`."""
    zero = {"direct_chiral_sim": 0.0, "distomer_max_sim": 0.0, "enantio_gap": 0.0, "achiral_2d_sim": 0.0, "exact_hit": 0.0}
    if not smi or "." in smi:
        return zero
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return zero
    siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
    if "." in siso:
        return zero

    ref = _get_fp_ref(task_key)
    fp_m_chi = AllChem.GetMorganFingerprint(m, radius=3, useChirality=True)
    fp_m_2d = AllChem.GetMorganFingerprint(m, radius=3, useChirality=False)

    sim_eut = float(DataStructs.TanimotoSimilarity(ref["fp_eut_chi"], fp_m_chi))
    sim_dis = max((float(DataStructs.TanimotoSimilarity(fd, fp_m_chi)) for fd in ref["fp_dis_chi"]), default=0.0)
    sim_2d = float(DataStructs.TanimotoSimilarity(ref["fp_eut_2d"], fp_m_2d))
    return {
        "direct_chiral_sim": sim_eut,
        "distomer_max_sim": sim_dis,
        "enantio_gap": sim_eut - sim_dis,
        "achiral_2d_sim": sim_2d,
        "exact_hit": 1.0 if siso == ref["eut_iso"] else 0.0,
    }


# ==============================================================================
# 3. 3D Co-Crystal Pocket Preparation (`7EU7` NMDA & `4Z2D` DNA Gyrase) + Smina/SO(3)
# ==============================================================================

def prepare_rcsb_binding_pocket(
    pdb_id: str,
    lig_resname: str,
    lig_chain: str,
    lig_resnum: str,
    docking_root: Path,
    raw_pdb_cache_dir: Path | None = None,
    shell_radius_angstrom: float = 20.0,
) -> tuple[Path, Path]:
    """Prepare `{docking_root}/{pdb_id}/{receptor.pdb, ligand.pdb}` from RCSB PDB structure.

    Extracts the specified co-crystal ligand `(lig_resname, lig_chain, lig_resnum)` into `ligand.pdb`
    and retains all biopolymer (protein/DNA) residues having at least one heavy atom within
    `shell_radius_angstrom` of any ligand atom into `receptor.pdb` (stripping water and co-solvents).
    """
    out_dir = docking_root / pdb_id
    rec_out = out_dir / "receptor.pdb"
    lig_out = out_dir / "ligand.pdb"
    meta_out = out_dir / "pocket_meta.json"
    expected_meta = {
        "pdb_id": pdb_id,
        "lig_resname": lig_resname,
        "lig_chain": lig_chain,
        "lig_resnum": str(lig_resnum),
        "shell_radius_angstrom": round(float(shell_radius_angstrom), 3),
    }
    if rec_out.is_file() and lig_out.is_file() and meta_out.is_file() and rec_out.stat().st_size > 5000 and lig_out.stat().st_size > 200:
        try:
            if json.loads(meta_out.read_text(encoding="utf-8")) == expected_meta:
                return rec_out, lig_out
        except Exception:
            pass

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_pdb = None
    if raw_pdb_cache_dir is not None and (raw_pdb_cache_dir / f"{pdb_id}.pdb").is_file():
        raw_pdb = raw_pdb_cache_dir / f"{pdb_id}.pdb"
    else:
        raw_pdb = out_dir / f"{pdb_id}_raw.pdb"
        if not raw_pdb.is_file() or raw_pdb.stat().st_size < 10000:
            url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ChiralBenchmark/1.0)"})
            tmp_raw = out_dir / f"{pdb_id}_raw.tmp.{os.getpid()}.pdb"
            with urllib.request.urlopen(req, timeout=45) as resp:
                tmp_raw.write_bytes(resp.read())
            tmp_raw.replace(raw_pdb)

    lines = raw_pdb.read_text(encoding="utf-8", errors="ignore").splitlines()
    lig_lines: list[str] = []
    lig_coords: list[tuple[float, float, float]] = []
    atom_lines: list[tuple[str, tuple[str, str, str], tuple[float, float, float]]] = []

    for ln in lines:
        if ln.startswith("HETATM"):
            alt = ln[16].strip() if len(ln) > 16 else ""
            if alt not in ("", "A"):
                continue
            res = ln[17:20].strip()
            ch = ln[21].strip()
            rnum = ln[22:26].strip()
            if res == lig_resname and ch == lig_chain and rnum == lig_resnum:
                x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
                lig_lines.append(ln)
                lig_coords.append((x, y, z))
            elif res in ("MG", "MN"):
                # Retain catalytic divalent Mg2+/Mn2+ cofactor if right inside gyrase cleavage site
                x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
                atom_lines.append((ln, (ch, res, rnum), (x, y, z)))
        elif ln.startswith("ATOM  "):
            alt = ln[16].strip() if len(ln) > 16 else ""
            if alt not in ("", "A"):
                continue
            res = ln[17:20].strip()
            ch = ln[21].strip()
            rnum = ln[22:26].strip()
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            atom_lines.append((ln, (ch, res, rnum), (x, y, z)))

    if not lig_coords:
        raise RuntimeError(f"Failed to locate ligand ({lig_resname}, {lig_chain}, {lig_resnum}) in {pdb_id}")

    lig_arr = np.asarray(lig_coords, dtype=np.float64)
    r2_cut = float(shell_radius_angstrom) ** 2
    keep_residues: set[tuple[str, str, str]] = set()
    for _ln, rkey, xyz in atom_lines:
        pt = np.asarray(xyz, dtype=np.float64)
        min_d2 = float(np.min(np.sum((lig_arr - pt) ** 2, axis=1)))
        if min_d2 <= r2_cut:
            keep_residues.add(rkey)

    rec_lines = [ln for ln, rkey, _xyz in atom_lines if rkey in keep_residues]
    rec_lines.append("END")
    lig_lines.append("END")

    pid = os.getpid()
    tmp_rec = out_dir / f"receptor.tmp.{pid}.pdb"
    tmp_lig = out_dir / f"ligand.tmp.{pid}.pdb"
    tmp_meta = out_dir / f"pocket_meta.tmp.{pid}.json"
    tmp_rec.write_text("\n".join(rec_lines) + "\n", encoding="utf-8")
    tmp_lig.write_text("\n".join(lig_lines) + "\n", encoding="utf-8")
    tmp_meta.write_text(json.dumps(expected_meta, indent=2), encoding="utf-8")
    tmp_rec.replace(rec_out)
    tmp_lig.replace(lig_out)
    tmp_meta.replace(meta_out)
    return rec_out, lig_out


def _load_experimental_bioactive_pose(lig_pdb: Path, eutomer_smiles: str, tkey: str) -> Chem.Mol:
    """Restore bond orders onto the experimental co-crystal ligand coordinates in `lig_pdb`
    and verify that its 3D coordinate geometry matches the intended eutomer stereochemistry."""
    tmpl = Chem.RemoveHs(Chem.MolFromSmiles(eutomer_smiles))
    if tmpl is None:
        raise RuntimeError(f"Invalid eutomer SMILES template for {tkey}")
    eut_iso = Chem.MolToSmiles(tmpl, canonical=True, isomericSmiles=True)

    raw_lig = Chem.MolFromPDBFile(str(lig_pdb), removeHs=True, sanitize=True)
    if raw_lig is None:
        raw_lig = Chem.MolFromPDBFile(str(lig_pdb), removeHs=True, sanitize=False)
    if raw_lig is None:
        raise RuntimeError(f"RDKit failed to parse experimental ligand PDB {lig_pdb} for {tkey}")
    # Strip any remaining explicit hydrogens from crystal/Cryo-EM PDB entry
    raw_heavy = Chem.RemoveHs(raw_lig, sanitize=False)
    if raw_heavy.GetNumAtoms() != tmpl.GetNumAtoms():
        raise RuntimeError(
            f"{tkey}: crystal ligand heavy atom count ({raw_heavy.GetNumAtoms()}) != template ({tmpl.GetNumAtoms()})"
        )
    assigned = AllChem.AssignBondOrdersFromTemplate(tmpl, raw_heavy)
    Chem.SanitizeMol(assigned)
    Chem.AssignStereochemistryFrom3D(assigned)
    pose_iso = Chem.MolToSmiles(assigned, canonical=True, isomericSmiles=True)
    if pose_iso != eut_iso:
        raise RuntimeError(
            f"{tkey}: experimental crystal ligand 3D stereochemistry {pose_iso} != expected eutomer {eut_iso}"
        )
    return assigned


def task_oracle_seed(task_key: str) -> int:
    """Fixed task-specific 3D evaluation seed shared identically across dataset construction and evaluation."""
    ordered = list(ENANTIOPURE_EXPANDED_SPECS.keys())
    idx = ordered.index(task_key) if task_key in ordered else 0
    return 30300 + idx * 17


def _alarm_timeout_handler(signum, frame):
    raise TimeoutError("3D pocket evaluation timed out")


def _single_3d_pocket_worker(
    args: tuple[str, str, str, bytes, bytes, int],
) -> tuple[str, dict[str, float]]:
    """Evaluate 1 medchem-valid isomeric SMILES inside a 3D co-crystal pocket (`7EU7` or `4Z2D`):
    1) `smina.static` 3D pocket docking affinity (`smina_score = max(0, -kcal)`),
    2) Proper-rotation `SO(3)` 3D bioactive-ligand shape + pharmacophore alignment (`so3_sel`, `so3_gap`),
    3) Combined stereoselective 3D pocket score:
       `combined_score = smina_score + 4.0 * so3_sel` (0.0 if `smina` fails to dock with negative affinity).
    """
    smi, pdb_id, docking_dir, ref_eut_pkl, ref_dis_pkl, seed = args
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    zero = {"target_score": 0.0, "smina_kcal_pos": 0.0, "so3_selective": 0.0, "enantio_gap": 0.0}

    has_sig = hasattr(signal, "SIGALRM") and (threading.current_thread() is threading.main_thread())
    old_handler = None
    tmp_d = None
    if has_sig:
        old_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _alarm_timeout_handler)
        signal.alarm(28)
    try:
        tmp_d = tempfile.mkdtemp(prefix=f"p3d_{pdb_id}_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return smi, zero
        Chem.AssignStereochemistry(m, cleanIt=True, force=True, flagPossibleStereoCenters=True)
        centers = Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)
        has_unass = any(lb == "?" for _, lb in centers)
        has_assigned_chiral = any(lb in ("R", "S", "r", "s") for _, lb in centers)

        eval_smi = smi
        if has_unass:
            smi_digest = int.from_bytes(hashlib.blake2b(smi.encode("utf-8"), digest_size=4).digest(), "little")
            iso_seed = (abs(int(seed)) ^ smi_digest) & 0x7FFFFFFF
            opts = StereoEnumerationOptions(
                tryEmbedding=False, onlyUnassigned=True, maxIsomers=8, unique=True, rand=iso_seed,
            )
            isos = list(EnumerateStereoisomers(m, options=opts))
            if isos:
                rng = random.Random(iso_seed)
                eval_smi = Chem.MolToSmiles(rng.choice(isos), canonical=True, isomericSmiles=True)

        mh = _embed_lowest_mmff_mol(eval_smi, seed=seed)
        if mh is None:
            return smi, zero

        # 1. Run `smina.static` in the trimmed crystal pocket
        smina_bin = os.path.join(docking_dir, "smina.static")
        rec_pdb = os.path.join(docking_dir, pdb_id, "receptor.pdb")
        lig_ref = os.path.join(docking_dir, pdb_id, "ligand.pdb")
        sdf_p = os.path.join(tmp_d, "mol.sdf")
        w = Chem.SDWriter(sdf_p)
        w.write(Chem.RemoveHs(mh))
        w.close()

        proc = subprocess.run(
            [
                smina_bin,
                "-r", rec_pdb,
                "-l", sdf_p,
                "--autobox_ligand", lig_ref,
                "--autobox_add", "3",
                "--exhaustiveness", "2",
                "--cpu", "1",
                "--num_modes", "1",
                "--seed", str(seed),
            ],
            capture_output=True,
            text=True,
            timeout=22,
        )
        smina_pos = 0.0
        if proc.returncode == 0:
            for ln in proc.stdout.splitlines():
                parts = ln.strip().split()
                if len(parts) >= 2 and parts[0] == "1":
                    try:
                        val_k = float(parts[1])
                        if math.isfinite(val_k):
                            smina_pos = max(0.0, -val_k)
                            break
                    except ValueError:
                        continue
        if smina_pos <= 0.0:
            return smi, zero

        # 2. Proper-rotation `SO(3)` 3D chiral shape + pharmacophore alignment to bioactive crystal eutomer vs mirror distomer
        confs = _embed_mmff_confs(eval_smi, n_confs=3, seed=abs(seed) % 100000 + 23)
        if not confs:
            confs = [Chem.RemoveHs(mh)]
        ref_eut = Chem.Mol(ref_eut_pkl)
        ref_dis = Chem.Mol(ref_dis_pkl)
        pts_eut = _pharm_points_dict(ref_eut)
        pts_dis = _pharm_points_dict(ref_dis)

        def _align_score(ref_m: Chem.Mol, ref_pts: dict[str, np.ndarray]) -> tuple[float, bool]:
            best = 0.0
            any_ok = False
            for cm in confs:
                try:
                    cw = Chem.Mol(cm)
                    o3a = rdMolAlign.GetO3A(cw, ref_m)
                    o3a.Align()
                    sh = max(0.0, 1.0 - float(rdShapeHelpers.ShapeTanimotoDist(cw, ref_m)))
                    ph = _pharm_gauss_tanimoto(_pharm_points_dict(cw), ref_pts)
                    sc_now = 0.45 * sh + 0.55 * ph
                    if math.isfinite(sc_now):
                        best = max(best, sc_now)
                        any_ok = True
                except TimeoutError:
                    raise
                except Exception:
                    continue
            return best, any_ok

        c_eut, ok_eut = _align_score(ref_eut, pts_eut)
        c_dis, ok_dis = _align_score(ref_dis, pts_dis)
        if not ok_eut or not ok_dis:
            return smi, zero
        if not has_assigned_chiral or has_unass:
            c_rac = 0.5 * (c_eut + c_dis)
            gap = 0.0
            so3_sel = c_rac
        else:
            gap = c_eut - c_dis
            so3_sel = max(0.0, c_eut + 1.25 * gap)

        comb = float(smina_pos + 4.0 * so3_sel)
        return smi, {
            "target_score": round(comb, 4),
            "smina_kcal_pos": round(smina_pos, 4),
            "so3_selective": round(so3_sel, 4),
            "enantio_gap": round(gap, 4),
        }
    except Exception:
        return smi, zero
    finally:
        if has_sig:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)
        if tmp_d is not None:
            shutil.rmtree(tmp_d, ignore_errors=True)


class ExpandedEnantiopureOracleSuite:
    """Parallel evaluator for all 6 new Wikipedia `Enantiopure_drug` tasks (`E1`..`E6`)."""

    def __init__(
        self,
        stereogen_root: Path,
        tartarus_data_dir: Path,
        raw_pdb_cache_dir: Path | None = None,
        workers: int = 18,
    ):
        self.docking_root = stereogen_root / "stereogeneration" / "docking"
        self.tart_filter = TartarusStructuralFilter(tartarus_data_dir)
        self.workers = max(1, int(workers))
        self.cache_3d: dict[tuple[str, str, int], dict[str, float]] = {}
        self.refs_3d: dict[str, tuple[bytes, bytes]] = {}

        smina_exe = self.docking_root / "smina.static"
        if sys.platform != "win32" and (not smina_exe.is_file() or not os.access(smina_exe, os.X_OK)):
            raise RuntimeError(f"Missing or non-executable smina binary at {smina_exe}")

        # Prepare PDB receptors & experimental 3D bioactive crystal poses BEFORE forking worker pool
        for tkey, spec in ENANTIOPURE_EXPANDED_SPECS.items():
            if spec["kind"] == "pdb_3d_stereoselective":
                _rec_p, lig_p = prepare_rcsb_binding_pocket(
                    spec["pdb_id"],
                    spec["lig_resname"],
                    spec["lig_chain"],
                    spec["lig_resnum"],
                    self.docking_root,
                    raw_pdb_cache_dir=raw_pdb_cache_dir,
                )
                ref_eut = _load_experimental_bioactive_pose(lig_p, spec["eutomer_smiles"], tkey)
                ref_dis = _reflect_mol_3d(ref_eut)
                self.refs_3d[tkey] = (ref_eut.ToBinary(), ref_dis.ToBinary())
                if sys.platform != "win32":
                    _, sanity = _single_3d_pocket_worker((
                        spec["eutomer_smiles"],
                        spec["pdb_id"],
                        str(self.docking_root),
                        self.refs_3d[tkey][0],
                        self.refs_3d[tkey][1],
                        task_oracle_seed(tkey),
                    ))
                    if sanity["smina_kcal_pos"] <= 3.0 or sanity["so3_selective"] <= 0.4:
                        raise RuntimeError(f"3D pocket startup sanity check failed for {tkey}: {sanity}")

        self._pool = (
            mp.get_context("fork").Pool(processes=self.workers)
            if (sys.platform != "win32" and self.workers > 1)
            else None
        )

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def _clean_3d_medchem(self, smi: str | None, forbid_eut_2d: str) -> str | None:
        if not smi or "." in smi:
            return None
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        nh = m.GetNumHeavyAtoms()
        if not (9 <= nh <= 38) or rdMolDescriptors.CalcNumRotatableBonds(m) > 10:
            return None
        s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        if s2d == forbid_eut_2d:
            return None
        siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
        ok, _qv, _sv = self.tart_filter.passes(siso, m)
        return siso if ok else None

    def score_batch_detail(self, task_key: str, smis: list[str | None], seed: int | None = None) -> list[dict[str, float]]:
        spec = ENANTIOPURE_EXPANDED_SPECS[task_key]
        if spec["kind"] == "chiral_rediscovery":
            out = []
            for s in smis:
                d = score_enantiopure_rediscovery_detail(s, task_key)
                out.append({
                    "target_score": d["direct_chiral_sim"],
                    "enantio_gap": d["enantio_gap"],
                    "achiral_2d_sim": d["achiral_2d_sim"],
                    "exact_hit": d["exact_hit"],
                })
            return out

        use_seed = task_oracle_seed(task_key) if seed is None else int(seed)
        pdb_id = spec["pdb_id"]
        eut_m = Chem.MolFromSmiles(spec["eutomer_smiles"])
        eut_2d = Chem.MolToSmiles(eut_m, canonical=True, isomericSmiles=False)
        ref_eut_b, ref_dis_b = self.refs_3d[task_key]
        zero = {"target_score": 0.0, "smina_kcal_pos": 0.0, "so3_selective": 0.0, "enantio_gap": 0.0}

        prepped: list[str | None] = []
        todo: set[str] = set()
        for s in smis:
            cs = self._clean_3d_medchem(s, forbid_eut_2d=eut_2d)
            prepped.append(cs)
            if cs is not None and (task_key, cs, use_seed) not in self.cache_3d:
                todo.add(cs)

        if todo:
            work = [(cs, pdb_id, str(self.docking_root), ref_eut_b, ref_dis_b, use_seed) for cs in sorted(todo)]
            if len(work) <= 2 or self.workers <= 1:
                for w in work:
                    k_s, val_d = _single_3d_pocket_worker(w)
                    self.cache_3d[(task_key, k_s, use_seed)] = val_d
            elif self._pool is not None:
                for k_s, val_d in self._pool.map(_single_3d_pocket_worker, work):
                    self.cache_3d[(task_key, k_s, use_seed)] = val_d
            else:
                with ProcessPoolExecutor(max_workers=min(self.workers, len(work))) as ex:
                    for k_s, val_d in ex.map(_single_3d_pocket_worker, work):
                        self.cache_3d[(task_key, k_s, use_seed)] = val_d

        return [self.cache_3d.get((task_key, cs, use_seed), zero) if cs is not None else zero for cs in prepped]

    def score_batch(self, task_key: str, smis: list[str | None], seed: int | None = None) -> list[float]:
        return [float(d["target_score"]) for d in self.score_batch_detail(task_key, smis, seed=seed)]


# ==============================================================================
# 4. Matched-Budget Train-Only Labeled Dataset Builder (Zero Test/Target Leakage)
# ==============================================================================

def build_or_load_expanded_enantiopure_datasets(
    chembl_train_recs: list[dict[str, Any]],
    oracle_suite: ExpandedEnantiopureOracleSuite,
    cache_pkl_gz: Path,
    stats_json: Path,
    task_keys: list[str] | None = None,
    smoke: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Build or load pre-encoded train-only labeled datasets of exact size `N` for `E1`..`E6`.

    Each record preserves `smiles_iso`, `smiles_2d`, `x`, `edges`, `port_tids`, `sa`, `qed`,
    `target_score`, and `enantio_gap`, matching `fair_labeled_datasets_v1.pkl.gz` schema.
    """
    keys_needed = list(ENANTIOPURE_EXPANDED_SPECS.keys()) if task_keys is None else list(task_keys)
    if not keys_needed:
        return {}
    bundle: dict[str, list[dict[str, Any]]] = {}
    if cache_pkl_gz.is_file():
        try:
            with gzip.open(cache_pkl_gz, "rb") as gz:
                loaded = pickle.load(gz)
            if isinstance(loaded, dict):
                bundle.update(loaded)
        except Exception:
            bundle = {}

    missing_keys = [
        k for k in keys_needed
        if k not in bundle or len(bundle[k]) != (120 if smoke else int(ENANTIOPURE_EXPANDED_SPECS[k]["budget_n"]))
    ]
    if not missing_keys:
        return bundle

    # Pre-filter ChEMBL-35 train records with valid encodings and drug-like size (60% chiral-enriched + 40% general)
    chiral_pool: list[dict[str, Any]] = []
    general_pool: list[dict[str, Any]] = []
    for r in chembl_train_recs:
        siso = r.get("smiles_iso", "")
        if not siso or "." in siso or not (2 <= len(r.get("port_tids", ())) <= 24):
            continue
        if "@" in siso:
            chiral_pool.append(r)
        else:
            general_pool.append(r)

    ordered_specs = list(ENANTIOPURE_EXPANDED_SPECS.keys())
    for tkey in missing_keys:
        spec = ENANTIOPURE_EXPANDED_SPECS[tkey]
        task_idx = ordered_specs.index(tkey)
        n_target = 120 if smoke else int(spec["budget_n"])
        t0 = time.time()
        eut_m = Chem.MolFromSmiles(spec["eutomer_smiles"])
        eut_2d = Chem.MolToSmiles(eut_m, canonical=True, isomericSmiles=False)

        rng = random.Random(20261223 + task_idx * 97 + len(tkey))
        c_order = list(range(len(chiral_pool)))
        g_order = list(range(len(general_pool)))
        rng.shuffle(c_order)
        rng.shuffle(g_order)

        picked: list[dict[str, Any]] = []
        seen_2d: set[str] = {eut_2d}
        # Stratified 65% chiral / 35% achiral from ChEMBL-35 train, with full-pool spillover so cardinality == n_target
        n_chir_want = int(round(0.65 * n_target))

        def _try_accept(rec: dict[str, Any]) -> bool:
            s2d = rec.get("smiles_2d", "")
            siso = rec.get("smiles_iso", "")
            if not s2d or s2d in seen_2d:
                return False
            m = Chem.MolFromSmiles(siso)
            if m is None or not (10 <= m.GetNumHeavyAtoms() <= 36):
                return False
            if spec["kind"] == "pdb_3d_stereoselective":
                ok_f, _qv, _sv = oracle_suite.tart_filter.passes(siso, m)
                if not ok_f:
                    return False
            seen_2d.add(s2d)
            picked.append(rec)
            return True

        c_cursor = 0
        while c_cursor < len(c_order) and len(picked) < n_chir_want:
            _try_accept(chiral_pool[c_order[c_cursor]])
            c_cursor += 1
        g_cursor = 0
        while g_cursor < len(g_order) and len(picked) < n_target:
            _try_accept(general_pool[g_order[g_cursor]])
            g_cursor += 1
        while c_cursor < len(c_order) and len(picked) < n_target:
            _try_accept(chiral_pool[c_order[c_cursor]])
            c_cursor += 1

        if len(picked) != n_target:
            raise RuntimeError(f"{tkey}: only {len(picked)}/{n_target} eligible ChEMBL-35 train molecules found")

        # Score the `N` picked train molecules once with fixed task-specific seed
        smis_pick = [r["smiles_iso"] for r in picked]
        details = oracle_suite.score_batch_detail(tkey, smis_pick, seed=task_oracle_seed(tkey))

        ds_recs: list[dict[str, Any]] = []
        for r, det in zip(picked[:n_target], details):
            m = Chem.MolFromSmiles(r["smiles_iso"])
            try:
                sv = float(sascorer.calculateScore(m)) if m is not None else 4.5
                qv = float(QED.qed(m)) if m is not None else 0.4
            except Exception:
                sv, qv = 4.5, 0.4
            rec_copy = {
                "smiles_iso": r["smiles_iso"],
                "smiles_2d": r["smiles_2d"],
                "x": r["x"],
                "edges": r["edges"],
                "port_tids": r["port_tids"],
                "sa": round(sv, 4),
                "qed": round(qv, 4),
                "target_score": float(det["target_score"]),
                "enantio_gap": float(det.get("enantio_gap", 0.0)),
            }
            if "smina_kcal_pos" in det:
                rec_copy["smina_kcal_pos"] = float(det["smina_kcal_pos"])
                rec_copy["so3_selective"] = float(det["so3_selective"])
            ds_recs.append(rec_copy)

        bundle[tkey] = ds_recs
        scs = [d["target_score"] for d in ds_recs]
        print(
            f"[DatasetBuild | {tkey}] Built N={len(ds_recs)} in {time.time()-t0:.1f}s | "
            f"mean={np.mean(scs):.4f}, max={np.max(scs):.4f}",
            flush=True,
        )

    cache_pkl_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp_gz = cache_pkl_gz.parent / f"{cache_pkl_gz.name}.tmp.{os.getpid()}.gz"
    with gzip.open(tmp_gz, "wb") as gz:
        pickle.dump(bundle, gz, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_gz.replace(cache_pkl_gz)

    stats_summary = {}
    for k, recs in bundle.items():
        ys = np.asarray([r["target_score"] for r in recs], dtype=np.float64)
        ch_frac = sum("@" in r["smiles_iso"] for r in recs) / max(1, len(recs))
        stats_summary[k] = {
            "count": len(recs),
            "chiral_fraction": round(float(ch_frac), 4),
            "score_mean": round(float(np.mean(ys)), 4),
            "score_std": round(float(np.std(ys)), 4),
            "score_p90": round(float(np.percentile(ys, 90)), 4),
            "score_max": round(float(np.max(ys)), 4),
        }
    tmp_st = stats_json.parent / f"{stats_json.name}.tmp.{os.getpid()}.json"
    tmp_st.write_text(json.dumps(stats_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_st.replace(stats_json)

    return bundle
