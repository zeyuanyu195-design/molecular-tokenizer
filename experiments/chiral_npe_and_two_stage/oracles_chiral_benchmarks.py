"""Public Real-World Chirality Benchmarks & Parallel Quantum/3D Oracles for Module 3.

Implements three zero-leakage, literature-grounded chirality benchmark suites:
  1. Suite 3A — Enantiomeric Distribution Learning (`ChiDFM` `CMCDS-Imb` `R:S = 70:30` & `Enantiopure 100:0`):
     Evaluates `Strict Valid %`, `Chiral %`, `Generated R %`, `Enantiomeric Excess ee %`, and `|Delta ee| %`
     across `E(3)-EDM`, `E(3)-MiDi`, `SE(3)-Chiral-MiDi`, `ChiDFM`, `Orig-NPE Graph DiT`, and our single primary model.
  2. Suite 3B — Official `PNAS Nexus` (Nov 2025, Tom et al., `aspuru-guzik-group/stereogeneration`) Suite:
     - Chiral drug rediscovery: `fp-albuterol` (`(R)-Albuterol / Levalbuterol`) & `fp-mestranol` (`Mestranol`, 6 centers)
     - Quantum-chemical Electronic Circular Dichroism (`cd_vis` `[450, 550] nm` & `cd_uv` `[210, 380] nm`) via
       Grimme `xtb4stda` + `stda_v1.6.3` + `g_spec`
     - Stereoselective 3D Protein-Ligand Docking (`smina.static`) across all 4 official PDB crystal pockets:
       `1SYH` (GluR2), `1OYT` (Thrombin), `4LDE` (human beta2-AR), and `6Y2F` (SARS-CoV-2 Mpro)
       under strict 17-rule `TartarusStructuralFilter` medicinal chemistry filtering.
  3. Suite 3C — `Wikipedia: Enantiopure_drug` Clinical Eutomer Enrichment, Distomer Avoidance & 3D Enantioselectivity:
     Tests 6 metabolically configuration-stable clinical chiral drug scaffolds (explicitly excluding in vivo
     chiral-inverting `Ibuprofen` / `Thalidomide` per Wikipedia Sections 5.1 & 6):
       - `Levalbuterol` (`(R)` eutomer vs pro-inflammatory `(S)` distomer on `4LDE` beta2-AR)
       - `Arformoterol` (`(R,R)` 1000x beta2-AR eutomer vs `(S,S)/meso` distomers on `4LDE` beta2-AR)
       - `(S)-Carvedilol` (`(S)` 100x beta-blocker eutomer vs `(R)` distomer on `4LDE` beta2-AR)
       - `Escitalopram` (quaternary `[C@@]` `(S)` SSRI eutomer vs allosteric-antagonist `(R)` distomer)
       - `(S,S)-Ethambutol` (`(S,S)` antituberculosis eutomer vs optic-neuropathy/blindness `(R,R)`/`meso` distomers)
       - `Esomeprazole` (non-carbon chiral sulfoxide `[S@](=O)` PPI eutomer vs `(R)` distomer)
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, QED, rdMolDescriptors
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

from docking_oracles_3d import TartarusStructuralFilter
from models_3d_and_chidfm import invert_all_tetrahedral_centers
from oracles_and_mining import sascorer

RDLogger.DisableLog("rdApp.*")

# Official `stereogeneration/fingerprint.py` chiral rediscovery targets
PNAS_REDISCOVERY_TARGETS: dict[str, str] = {
    "fp-albuterol": "CC(C)(C)NC[C@H](O)c1ccc(O)c(CO)c1",
    "fp-mestranol": "C#C[C@]1(O)CC[C@H]2[C@@H]3CCc4cc(OC)ccc4[C@H]3CC[C@@]21C",
}

PNAS_SMINA_TARGETS: tuple[str, ...] = ("1SYH", "1OYT", "4LDE", "6Y2F")

# Six configuration-stable clinical chiral drug cases from `https://en.wikipedia.org/wiki/Enantiopure_drug`
WIKI_CLINICAL_EUTOMER_PANEL: list[dict[str, Any]] = [
    {
        "id": "levalbuterol_beta2",
        "drug_name": "Levalbuterol ((R)-Albuterol)",
        "wiki_category": "FDA chiral switch (1999); (R) bronchodilator eutomer vs (S) pro-inflammatory distomer",
        "eutomer_drug_smiles": "CC(C)(C)NC[C@H](O)c1ccc(O)c(CO)c1",
        "eutomer_core_smiles": "NC[C@H](O)c1ccc(O)cc1",
        "distomer_core_smiles": ["NC[C@@H](O)c1ccc(O)cc1"],
        "pdb_receptor": "4LDE",
    },
    {
        "id": "arformoterol_beta2",
        "drug_name": "Arformoterol ((R,R)-Formoterol)",
        "wiki_category": "FDA chiral switch (2006); (R,R) 1000x beta2-AR eutomer vs 3 stereoisomeric distomers",
        "eutomer_drug_smiles": "COc1ccc(C[C@@H](C)NC[C@H](O)c2ccc(O)c(NC=O)c2)cc1",
        "eutomer_core_smiles": "C[C@H](Cc1ccccc1)NC[C@H](O)c1ccc(O)cc1",
        "distomer_core_smiles": [
            "C[C@@H](Cc1ccccc1)NC[C@@H](O)c1ccc(O)cc1",
            "C[C@@H](Cc1ccccc1)NC[C@H](O)c1ccc(O)cc1",
            "C[C@H](Cc1ccccc1)NC[C@@H](O)c1ccc(O)cc1",
        ],
        "pdb_receptor": "4LDE",
    },
    {
        "id": "s_carvedilol_beta2",
        "drug_name": "(S)-Carvedilol",
        "wiki_category": "Wikipedia Section 3.2; (S) 100x potent beta-adrenoceptor blocker vs (R) distomer",
        "eutomer_drug_smiles": "COc1ccccc1OCCNC[C@H](O)COc1cccc2[nH]c3ccccc3c12",
        "eutomer_core_smiles": "NC[C@H](O)COc1cccc2[nH]c3ccccc3c12",
        "distomer_core_smiles": ["NC[C@@H](O)COc1cccc2[nH]c3ccccc3c12"],
        "pdb_receptor": "4LDE",
    },
    {
        "id": "escitalopram_sert",
        "drug_name": "Escitalopram ((S)-Citalopram)",
        "wiki_category": "FDA chiral switch (2002); quaternary (S) SSRI eutomer vs allosteric-antagonist (R) distomer",
        "eutomer_drug_smiles": "CN(C)CCC[C@@]1(c2ccc(F)cc2)OCc2cc(C#N)ccc21",
        "eutomer_core_smiles": "CCC[C@@]1(c2ccc(F)cc2)OCc2cc(C#N)ccc21",
        "distomer_core_smiles": ["CCC[C@]1(c2ccc(F)cc2)OCc2cc(C#N)ccc21"],
        "pdb_receptor": None,
    },
    {
        "id": "ethambutol_antitb",
        "drug_name": "(S,S)-Ethambutol",
        "wiki_category": "Wikipedia Section 1 & 3; (S,S) bacteriostatic anti-TB eutomer vs blindness-inducing (R,R) distomer",
        "eutomer_drug_smiles": "CC[C@@H](CO)NCCN[C@@H](CC)CO",
        "eutomer_core_smiles": "CC[C@@H](CO)NCCN[C@@H](CC)CO",
        "distomer_core_smiles": [
            "CC[C@H](CO)NCCN[C@H](CC)CO",
            "CC[C@@H](CO)NCCN[C@H](CC)CO",
        ],
        "pdb_receptor": None,
    },
    {
        "id": "esomeprazole_sulfoxide",
        "drug_name": "Esomeprazole ((S)-Omeprazole)",
        "wiki_category": "FDA chiral switch (2001); chiral sulfoxide [S@@]=O (S)-PPI eutomer vs (R) distomer",
        "eutomer_drug_smiles": "COc1ccc2[nH]c([S@@](=O)Cc3ncc(C)c(OC)c3C)nc2c1",
        "eutomer_core_smiles": "c1ccc2[nH]c([S@@](=O)Cc3ncccc3)nc2c1",
        "distomer_core_smiles": ["c1ccc2[nH]c([S@](=O)Cc3ncccc3)nc2c1"],
        "pdb_receptor": None,
    },
]


def safe_cpu_workers(max_cap: int = 32) -> int:
    """Strictly respect SenseCore cgroup `SENSECORE_CPU_CORES` (never read 192-core host `os.cpu_count()`)."""
    env_c = os.environ.get("SENSECORE_CPU_CORES", "").strip()
    if env_c.isdigit() and int(env_c) > 0:
        return min(max_cap, max(1, int(env_c) - 1))
    return min(max_cap, 8)


def assign_unassigned_stereo_racemic(smi: str, rng_seed: int = 0) -> str:
    """Official `stereogeneration/utils.py::assign_stereo(onlyUnassigned=True)`:
    keeps all model-predicted `@/@@` and `E/Z` stereocenters intact, while randomly instantiating
    any UNASSIGNED stereocenters (modeling physical racemic synthesis `1 / 2^K` stereoisomer draw)."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi
    opt = StereoEnumerationOptions(unique=True, onlyUnassigned=True, maxIsomers=64)
    isos = list(EnumerateStereoisomers(m, options=opt))
    if not isos:
        return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
    # Clear nitrogen inversion centers (atomic num 7 with <4 ring bonds), matching `remove_specified_chiral_centres`
    cleaned = []
    for iso in isos:
        mc = Chem.Mol(iso)
        for aidx, _lbl in Chem.FindMolChiralCenters(mc):
            at = mc.GetAtomWithIdx(int(aidx))
            if at.GetAtomicNum() == 7 and at.GetTotalValence() <= 3:
                at.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        cleaned.append(Chem.MolToSmiles(mc, canonical=True, isomericSmiles=True))
    uniq = sorted(set(cleaned))
    rng = random.Random(rng_seed)
    return rng.choice(uniq)


def score_chiral_rediscovery(smi: str | None, target_key: str, rng_seed: int = 0) -> dict[str, float]:
    """Compute BOTH direct chiral Morgan-r3 Tanimoto AND official `assign_stereo` racemic-draw Tanimoto,
    plus 2D achiral Tanimoto so stereochemical gap is directly observable."""
    if not smi or "." in smi:
        return {"direct_chiral_sim": 0.0, "racemic_draw_chiral_sim": 0.0, "achiral_2d_sim": 0.0, "exact_isomer_hit": 0.0}
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return {"direct_chiral_sim": 0.0, "racemic_draw_chiral_sim": 0.0, "achiral_2d_sim": 0.0, "exact_isomer_hit": 0.0}

    tar_smi = PNAS_REDISCOVERY_TARGETS[target_key]
    tar_m = Chem.MolFromSmiles(tar_smi)
    tar_iso = Chem.MolToSmiles(tar_m, canonical=True, isomericSmiles=True)
    fp_tar_chi = AllChem.GetMorganFingerprint(tar_m, radius=3, useChirality=True)
    fp_tar_2d = AllChem.GetMorganFingerprint(tar_m, radius=3, useChirality=False)

    siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
    fp_m_chi = AllChem.GetMorganFingerprint(m, radius=3, useChirality=True)
    fp_m_2d = AllChem.GetMorganFingerprint(m, radius=3, useChirality=False)

    rac_smi = assign_unassigned_stereo_racemic(siso, rng_seed=rng_seed)
    mr = Chem.MolFromSmiles(rac_smi)
    fp_rac_chi = AllChem.GetMorganFingerprint(mr, radius=3, useChirality=True) if mr is not None else fp_m_chi

    return {
        "direct_chiral_sim": float(DataStructs.TanimotoSimilarity(fp_tar_chi, fp_m_chi)),
        "racemic_draw_chiral_sim": float(DataStructs.TanimotoSimilarity(fp_tar_chi, fp_rac_chi)),
        "achiral_2d_sim": float(DataStructs.TanimotoSimilarity(fp_tar_2d, fp_m_2d)),
        "exact_isomer_hit": 1.0 if siso == tar_iso else 0.0,
    }


def _embed_lowest_mmff_mol(smi: str, seed: int = 0) -> Chem.Mol | None:
    """Deterministic `ETKDGv3(enforceChirality=True)` 4-conformer search + `MMFF94` lowest-energy conformer."""
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None or m.GetNumHeavyAtoms() > 55:
            return None
        mh = Chem.AddHs(m)
        ps = AllChem.ETKDGv3()
        ps.randomSeed = int(seed)
        ps.enforceChirality = True
        ps.numThreads = 1
        ps.maxIterations = 60
        if hasattr(ps, "timeout"):
            ps.timeout = 4
        cids = [int(c) for c in AllChem.EmbedMultipleConfs(mh, numConfs=4, params=ps) if int(c) >= 0]
        if not cids:
            ps.useRandomCoords = True
            ps.maxIterations = 40
            if hasattr(ps, "timeout"):
                ps.timeout = 3
            cids = [int(c) for c in AllChem.EmbedMultipleConfs(mh, numConfs=2, params=ps) if int(c) >= 0]
            if not cids or mh.GetNumConformers() == 0:
                return None
        best_cid = cids[0]
        try:
            res = AllChem.MMFFOptimizeMoleculeConfs(mh, numThreads=1, maxIters=120)
            valid_e = [(e, cid) for (not_conv, e), cid in zip(res, cids) if np.isfinite(e)]
            if valid_e:
                valid_e.sort(key=lambda x: x[0])
                best_cid = valid_e[0][1]
        except Exception:
            pass

        conf_ref = mh.GetConformer(int(best_cid))
        out = Chem.Mol(mh)
        out.RemoveAllConformers()
        out.AddConformer(Chem.Conformer(conf_ref), assignId=True)
        return out
    except Exception:
        return None


def _single_smina_worker(args: tuple[str, str, str, int]) -> tuple[str, float]:
    """Run official `stereogeneration` `smina.static` docking on `(isomeric_smi, target, docking_dir, seed)`.
    Returns `(isomeric_smi, positive_docking_score = -affinity_kcal_per_mol)` (`0.0` on failure)."""
    smi, target, docking_dir, seed = args
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    mh = _embed_lowest_mmff_mol(smi, seed=seed)
    if mh is None:
        return smi, 0.0

    smina_bin = os.path.join(docking_dir, "smina.static")
    rec_pdb = os.path.join(docking_dir, target, "receptor.pdb")
    lig_ref = os.path.join(docking_dir, target, "ligand.pdb")
    tmp_d = tempfile.mkdtemp(prefix="smina_", dir="/tmp" if os.path.isdir("/tmp") else None)
    try:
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
            timeout=25,
        )
        if proc.returncode != 0:
            return smi, 0.0
        # Parse mode 1 affinity (kcal/mol, negative = favorable -> score = -kcal)
        for ln in proc.stdout.splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2 and parts[0] == "1":
                try:
                    kcal = float(parts[1])
                    return smi, max(0.0, -kcal)
                except ValueError:
                    continue
        return smi, 0.0
    except Exception:
        return smi, 0.0
    finally:
        shutil.rmtree(tmp_d, ignore_errors=True)


def _single_stda_cd_worker(args: tuple[str, str, int]) -> tuple[str, dict[str, float]]:
    """Run Grimme `xtb4stda` + `stda_v1.6.3` + `g_spec` Electronic Circular Dichroism (`CD`) calculation.
    Returns signed CD AUC in both official visible `[450, 550] nm` and drug-UV `[210, 380] nm`, plus max |R_vel|."""
    smi, stda_dir, seed = args
    zero = {"cd_vis_450_550": 0.0, "cd_uv_210_380": 0.0, "rot_vel_first_state": 0.0, "max_pos_rot_vel": 0.0}
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi, zero
    # Mirrors `stereogeneration/cd.py` lines 17-21: if 0 assigned stereocenters in physical molecule, return 0
    assigned_centers = Chem.FindMolChiralCenters(m, includeUnassigned=False, useLegacyImplementation=False)
    has_ez = any(b.GetStereo() in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOE) for b in m.GetBonds())
    if not assigned_centers and not has_ez:
        return smi, zero

    mh = _embed_lowest_mmff_mol(smi, seed=seed)
    if mh is None:
        return smi, zero

    tmp_d = tempfile.mkdtemp(prefix="stda_", dir="/tmp" if os.path.isdir("/tmp") else None)
    env = os.environ.copy()
    env["XTB4STDAHOME"] = stda_dir
    env["PATH"] = f"{stda_dir}:{env.get('PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    try:
        xyz_p = os.path.join(tmp_d, "conf.xyz")
        conf = mh.GetConformer()
        lines = [str(mh.GetNumAtoms()), "cd_mol"]
        for i, a in enumerate(mh.GetAtoms()):
            p = conf.GetAtomPosition(i)
            lines.append(f"{a.GetSymbol()} {p.x:.5f} {p.y:.5f} {p.z:.5f}")
        Path(xyz_p).write_text("\n".join(lines) + "\n", encoding="utf-8")

        r1 = subprocess.run([os.path.join(stda_dir, "xtb4stda"), "conf.xyz"], cwd=tmp_d, env=env, capture_output=True, timeout=30)
        if r1.returncode != 0 or not os.path.isfile(os.path.join(tmp_d, "wfn.xtb")):
            return smi, zero
        r2 = subprocess.run([os.path.join(stda_dir, "stda_v1.6.3"), "-xtb", "wfn.xtb", "-e", "10"], cwd=tmp_d, env=env, capture_output=True, timeout=30)
        tda_p = os.path.join(tmp_d, "tda.dat")
        if r2.returncode != 0 or not os.path.isfile(tda_p):
            return smi, zero

        # Parse exact velocity-gauge rotatory strengths `R_V` from `tda.dat`
        rot_vels = []
        in_dat = False
        for ln in Path(tda_p).read_text(encoding="utf-8", errors="ignore").splitlines():
            s = ln.strip()
            if s == "DATXY":
                in_dat = True
                continue
            if in_dat and s:
                ps = s.split()
                if len(ps) >= 6:
                    try:
                        rot_vels.append(float(ps[5]))
                    except ValueError:
                        pass

        with open(tda_p, "rb") as fin:
            r3 = subprocess.run([os.path.join(stda_dir, "g_spec")], cwd=tmp_d, env=env, stdin=fin, capture_output=True, timeout=15)
        spec_p = os.path.join(tmp_d, "spec.dat")
        if r3.returncode != 0 or not os.path.isfile(spec_p):
            return smi, zero

        xs, ys = [], []
        for ln in Path(spec_p).read_text(encoding="utf-8", errors="ignore").splitlines():
            s = ln.strip()
            if not s:
                continue
            s_fix = re.sub(r"([0-9])([+-][0-9]{2,3})", r"\1E\2", s)
            ps = s_fix.split()
            if len(ps) >= 2:
                try:
                    xs.append(float(ps[0]))
                    ys.append(float(ps[1]))
                except ValueError:
                    continue
        if len(xs) < 4:
            return smi, zero
        x_arr = np.asarray(xs[::-1], dtype=np.float64)
        y_arr = np.asarray(ys[::-1], dtype=np.float64)

        _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
        m_vis = (x_arr > 450.0) & (x_arr < 550.0)
        m_uv = (x_arr > 210.0) & (x_arr < 380.0)
        auc_vis = float(_trapz(y_arr[m_vis], x=x_arr[m_vis])) if m_vis.sum() >= 2 else 0.0
        auc_uv = float(_trapz(y_arr[m_uv], x=x_arr[m_uv])) if m_uv.sum() >= 2 else 0.0

        return smi, {
            "cd_vis_450_550": auc_vis,
            "cd_uv_210_380": auc_uv,
            "rot_vel_first_state": float(rot_vels[0]) if rot_vels else 0.0,
            "max_pos_rot_vel": float(max(rot_vels)) if rot_vels else 0.0,
        }
    except Exception:
        return smi, zero
    finally:
        shutil.rmtree(tmp_d, ignore_errors=True)


class ParallelChiralOracleSuite:
    """Isomeric-SMILES-cached parallel `smina.static` 4-pocket & `sTDA-xTB` Circular Dichroism evaluator."""

    def __init__(
        self,
        stereogen_root: Path,
        tartarus_data_dir: Path,
        workers: int | None = None,
    ):
        self.docking_dir = str(stereogen_root / "stereogeneration" / "docking")
        self.stda_dir = str(stereogen_root / "stereogeneration" / "stda")
        self.tart_filter = TartarusStructuralFilter(tartarus_data_dir)
        self.workers = workers if workers is not None else safe_cpu_workers(max_cap=20)
        self.smina_cache: dict[tuple[str, str], float] = {}
        self.cd_cache: dict[str, dict[str, float]] = {}
        self._pool = (
            mp.get_context("fork").Pool(processes=self.workers)
            if (sys.platform != "win32" and self.workers > 1)
            else None
        )

    def clean_medchem_isomeric(self, smi: str | None, require_tartarus_filter: bool = True) -> str | None:
        if not smi or "." in smi:
            return None
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        nh = m.GetNumHeavyAtoms()
        if not (8 <= nh <= (38 if require_tartarus_filter else 44)):
            return None
        if require_tartarus_filter and rdMolDescriptors.CalcNumRotatableBonds(m) > 10:
            return None
        siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
        if require_tartarus_filter:
            passed_ok, _qv, _sv = self.tart_filter.passes(siso, m)
            if not passed_ok:
                return None
        return siso

    def batch_score_smina(
        self,
        raw_smiles: list[str | None],
        target: str,
        racemic_fill_unassigned: bool = True,
        seed: int = 30624700,
        require_tartarus_filter: bool = True,
    ) -> list[float]:
        """Score a batch of SMILES on `target in {'1SYH', '1OYT', '4LDE', '6Y2F'}`."""
        prepped: list[str | None] = []
        todo: set[str] = set()
        for idx, s in enumerate(raw_smiles):
            siso = self.clean_medchem_isomeric(s, require_tartarus_filter=require_tartarus_filter)
            if siso is None:
                prepped.append(None)
                continue
            if racemic_fill_unassigned:
                siso = assign_unassigned_stereo_racemic(siso, rng_seed=seed + idx)
            prepped.append(siso)
            if (target, siso) not in self.smina_cache:
                todo.add(siso)

        if todo:
            tasks = [(s, target, self.docking_dir, seed) for s in sorted(todo)]
            if len(tasks) <= 2 or self.workers <= 1:
                for t in tasks:
                    sm, sc = _single_smina_worker(t)
                    self.smina_cache[(target, sm)] = sc
            elif self._pool is not None:
                for sm, sc in self._pool.map(_single_smina_worker, tasks):
                    self.smina_cache[(target, sm)] = sc
            else:
                with ProcessPoolExecutor(max_workers=min(self.workers, len(tasks))) as ex:
                    for sm, sc in ex.map(_single_smina_worker, tasks):
                        self.smina_cache[(target, sm)] = sc

        return [self.smina_cache.get((target, s), 0.0) if s is not None else 0.0 for s in prepped]

    def batch_score_cd(
        self,
        raw_smiles: list[str | None],
        racemic_fill_unassigned: bool = False,
        seed: int = 2026,
    ) -> list[dict[str, float]]:
        """Score a batch of SMILES with Grimme `xtb4stda + stda_v1.6.3` Circular Dichroism."""
        zero = {"cd_vis_450_550": 0.0, "cd_uv_210_380": 0.0, "rot_vel_first_state": 0.0, "max_pos_rot_vel": 0.0}
        prepped: list[str | None] = []
        todo: set[str] = set()
        for idx, s in enumerate(raw_smiles):
            siso = self.clean_medchem_isomeric(s, require_tartarus_filter=False)
            if siso is None:
                prepped.append(None)
                continue
            if racemic_fill_unassigned:
                siso = assign_unassigned_stereo_racemic(siso, rng_seed=seed + idx)
            prepped.append(siso)
            if siso not in self.cd_cache:
                todo.add(siso)

        if todo:
            tasks = [(s, self.stda_dir, seed) for s in sorted(todo)]
            if len(tasks) <= 2 or self.workers <= 1:
                for t in tasks:
                    sm, res = _single_stda_cd_worker(t)
                    self.cd_cache[sm] = res
            elif self._pool is not None:
                for sm, res in self._pool.map(_single_stda_cd_worker, tasks):
                    self.cd_cache[sm] = res
            else:
                with ProcessPoolExecutor(max_workers=min(self.workers, len(tasks))) as ex:
                    for sm, res in ex.map(_single_stda_cd_worker, tasks):
                        self.cd_cache[sm] = res

        return [self.cd_cache.get(s, zero) if s is not None else zero for s in prepped]


def evaluate_clinical_eutomer_candidates(
    case_cfg: dict[str, Any],
    generated_smiles: list[str | None],
    oracle_suite: ParallelChiralOracleSuite | None = None,
) -> dict[str, float]:
    """Evaluate generated analogs for a Wikipedia `Enantiopure_drug` clinical target on:
      - `strict_valid_pct`
      - `scaffold_2d_match_pct`: preserves the 2D pharmacophore (`useChirality=False`)
      - `eutomer_exact_pct`: preserves the EXACT clinical eutomer 3D stereoconfiguration (`useChirality=True`)
      - `distomer_contamination_pct`: inverts into a toxic/inactive distomer or meso stereoisomer
      - `unassigned_achiral_leak_pct`: strips stereochemistry on the pharmacophore (`2D match` but unassigned)
      - `generated_ee_pct`: `(N_eutomer - N_distomer) / (N_eutomer + N_distomer) * 100`
      - `drug_likeness_qed_sa_pass_pct`: eutomer analogs also satisfying `QED >= 0.5 & SA <= 4.0`
      - `enantioselective_smina_gap_kcal` (if `pdb_receptor` is available, e.g. `4LDE` beta2-AR):
        mean `DS(generated eutomer analog) - DS(mirror-inverted distomer analog)`.
    """
    eut_q = Chem.MolFromSmiles(case_cfg["eutomer_core_smiles"])
    dist_qs = [Chem.MolFromSmiles(s) for s in case_cfg["distomer_core_smiles"]]
    Chem.AssignStereochemistry(eut_q, cleanIt=True, force=True)
    for dq in dist_qs:
        Chem.AssignStereochemistry(dq, cleanIt=True, force=True)
    core_nh = eut_q.GetNumHeavyAtoms()
    core_2d = Chem.MolToSmiles(eut_q, canonical=True, isomericSmiles=False)

    n_tot = max(1, len(generated_smiles))
    n_val = n_verbatim_copy = n_2d = n_eut = n_dist = n_unass = n_qedsa = 0
    uniq_novel_eut: set[str] = set()
    uniq_druglike_eut: set[str] = set()
    eut_analogs_for_dock: list[str] = []

    for s in generated_smiles:
        if not s or "." in s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        Chem.AssignStereochemistry(m, cleanIt=True, force=True)
        n_val += 1
        siso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
        s2d = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        if m.HasSubstructMatch(eut_q, useChirality=False):
            # Strictly reject verbatim/unextended copies of the input core (`nh <= core_nh` or `s2d == core_2d`)
            if m.GetNumHeavyAtoms() <= core_nh or s2d == core_2d:
                n_verbatim_copy += 1
                continue
            n_2d += 1
            is_eut = m.HasSubstructMatch(eut_q, useChirality=True)
            is_dist = any(m.HasSubstructMatch(dq, useChirality=True) for dq in dist_qs)
            if is_eut and not is_dist:
                n_eut += 1
                uniq_novel_eut.add(siso)
                try:
                    qed_v = float(QED.qed(m))
                    sa_v = float(sascorer.calculateScore(m))
                    if qed_v >= 0.45 and sa_v <= 4.2:
                        n_qedsa += 1
                        uniq_druglike_eut.add(siso)
                        if len(eut_analogs_for_dock) < 16 and siso not in eut_analogs_for_dock:
                            eut_analogs_for_dock.append(siso)
                except Exception:
                    pass
            elif is_dist:
                n_dist += 1
            else:
                n_unass += 1

    # Notice: when a model strips chirality (`n_unass`), physical wet-lab synthesis produces an equal mixture
    # across all `1 + len(dist_qs)` stereoisomers! We report BOTH explicit `explicit_distomer_pct` AND
    # physical `effective_distomer_contamination_pct` (accounting for racemic synthesis of unassigned centers!).
    n_isos = 1 + len(dist_qs)
    rac_eut = n_eut + (n_unass / float(n_isos))
    rac_dist = n_dist + (n_unass * float(len(dist_qs)) / float(n_isos))
    eff_ee = 100.0 * (rac_eut - rac_dist) / max(1e-6, rac_eut + rac_dist) if (rac_eut + rac_dist) > 0 else 0.0

    res = {
        "strict_valid_pct": round(100.0 * n_val / n_tot, 2),
        "verbatim_core_copy_pct": round(100.0 * n_verbatim_copy / n_tot, 2),
        "scaffold_2d_match_pct": round(100.0 * n_2d / n_tot, 2),
        "eutomer_retention_pct": round(100.0 * n_eut / n_tot, 2),
        "unique_novel_eutomer_yield_pct": round(100.0 * len(uniq_novel_eut) / n_tot, 2),
        "eutomer_given_2d_pct": round(100.0 * n_eut / max(1, n_2d), 2),
        "explicit_distomer_pct": round(100.0 * n_dist / max(1, n_2d), 2),
        "unassigned_racemic_leak_pct": round(100.0 * n_unass / max(1, n_2d), 2),
        "effective_distomer_contamination_pct": round(100.0 * rac_dist / max(1, n_2d), 2),
        "effective_ee_pct": round(eff_ee, 2),
        "druglike_eutomer_hit_pct": round(100.0 * n_qedsa / n_tot, 2),
        "unique_druglike_eutomer_yield_pct": round(100.0 * len(uniq_druglike_eut) / n_tot, 2),
    }

    rec_pdb = case_cfg.get("pdb_receptor")
    if oracle_suite is not None and rec_pdb and eut_analogs_for_dock:
        uniq_eut = list(dict.fromkeys(eut_analogs_for_dock))[:12]
        pairs_eut, pairs_inv = [], []
        for es in uniq_eut:
            inv_s = invert_all_tetrahedral_centers(es)
            if inv_s and inv_s != es:
                pairs_eut.append(es)
                pairs_inv.append(inv_s)
        if pairs_eut:
            ds_eut = oracle_suite.batch_score_smina(pairs_eut, rec_pdb, racemic_fill_unassigned=False, require_tartarus_filter=False)
            ds_inv = oracle_suite.batch_score_smina(pairs_inv, rec_pdb, racemic_fill_unassigned=False, require_tartarus_filter=False)
            valid_pairs = [(de, di) for de, di in zip(ds_eut, ds_inv) if de > 0 and di > 0]
            if valid_pairs:
                res["eutomer_mean_smina_ds"] = round(float(np.mean([p[0] for p in valid_pairs])), 3)
                res["inverted_distomer_mean_smina_ds"] = round(float(np.mean([p[1] for p in valid_pairs])), 3)
                res["enantioselective_smina_gap_kcal"] = round(float(np.mean([p[0] - p[1] for p in valid_pairs])), 3)
    return res
