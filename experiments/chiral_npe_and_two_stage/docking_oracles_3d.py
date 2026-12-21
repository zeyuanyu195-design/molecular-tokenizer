"""Strict, Code-Verified 3D Protein-Ligand Docking Oracles & Evaluators for:
1. `GenMol (ICML 2025) / MOOD (ICML 2023) / GEAM (ICLR 2024)` 5-Target Suite:
   - Targets: `parp1`, `fa7`, `5ht1b`, `braf`, `jak2`
   - Engine: Official bundled `qvina02` (`exhaustiveness=1, num_modes=10`), official `.pdbqt` receptors,
     official box centers & box sizes (`GenMol/scripts/exps/lead/docking/docking.py`), `obabel --gen3D` + `pybel` PDBQT.
   - Supports BOTH:
     * Suite 1A: Target-Specific Multi-Constraint De Novo Hit Generation (`ZINC250k` novelty `SIM < 0.4`,
       `Hit Ratio`, `Novel Hit Ratio`, `Top-5% DS`, `#Circles`, `Unique Murcko Scaffolds`, both `MOOD/GEAM`
       `QED > 0.5 & SA < 5` and strict `GenMol` `QED >= 0.5 & SA <= 4.0`).
     * Suite 1B: Official `GenMol` Section 5.4 Table 4 Goal-Directed Lead Optimization (`actives.csv` 15 leads
       x `delta in {0.4, 0.6}` = 30 tasks, `1,000` budget, `QED >= 0.6 & SA <= 4.0 & SIM >= delta & DS > DS_seed`).

2. `Tartarus (NeurIPS 2023 Datasets & Benchmarks)` 3-Target Drug Design Suite:
   - Targets: `1syh`, `4lde`, `6y2f`
   - Engine: Official `Tartarus/tartarus/data/qvina` (`exhaustiveness=10`), official `prot.pdbqt` receptors &
     box definitions (`tartarus/docking.py`), ALL 17 official medicinal chemistry & reactive-substructure
     filters (`tartarus/filter_.py`: `SA < 4.5 & QED > 0.3`, Lipinski, neutral charge, no radicals,
     bridgehead <= 2, max ring <= 8, phosphorus rule, 27 forbidden SMARTS, RotBonds <= 10, TPSA <= 140,
     WEHI MCF + WEHI PAINS + PAINS), plus OpenBabel UFF 3D forcefield energy check (`< 10,000 kcal/mol`)
     before and after docking.

Note on Stereochemistry:
- All per-target docking caches are keyed by **canonical ISOMERIC SMILES (`isomericSmiles=True`)**,
  so `(R)` and `(S)` enantiomers always generate distinct 3D conformers and receive distinct 3D pocket scores.
- Every oracle query (including cache hits on repeated SMILES) counts strictly as 1 oracle call toward the budget.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import more_itertools as mit
import numpy as np
import pandas as pd
import torch
from openbabel import openbabel as ob
from openbabel import pybel
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from oracles_and_mining import sascorer

RDLogger.DisableLog("rdApp.*")
ob.obErrorLog.SetOutputLevel(0)

# ==============================================================================
# 1. Official GenMol / MOOD / GEAM 5-Target Constants
# ==============================================================================

GENMOL_TARGETS = ("parp1", "fa7", "5ht1b", "braf", "jak2")

GENMOL_BOXES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "fa7": ((10.131, 41.879, 32.097), (20.673, 20.198, 21.362)),
    "parp1": ((26.413, 11.282, 27.238), (18.521, 17.479, 19.995)),
    "5ht1b": ((-26.602, 5.277, 17.898), (22.5, 22.5, 22.5)),
    "jak2": ((114.758, 65.496, 11.345), (19.033, 17.929, 20.283)),
    "braf": ((84.194, 6.949, -7.081), (22.032, 19.211, 14.106)),
}

# Official MOOD / GEAM target-specific hit thresholds (`DS = -vina_kcal > thr`)
GENMOL_HIT_THRESHOLDS: dict[str, float] = {
    "parp1": 10.0,
    "fa7": 8.5,
    "5ht1b": 8.7845,
    "braf": 10.3,
    "jak2": 9.1,
}

# ==============================================================================
# 2. Official Tartarus 3-Target Constants & 17-Rule Medicinal Chemistry Filter
# ==============================================================================

TARTARUS_TARGETS = ("1syh", "4lde", "6y2f")

TARTARUS_BOXES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "1syh": ((21.492800140380858, 13.457733376820881, 23.175899950663247), (20.0, 20.0, 20.0)),
    "4lde": ((-2.942962976793448, -12.915592617458767, -50.99233344749168), (20.0, 20.0, 20.0)),
    "6y2f": ((11.026168696851615, -0.6082891440804464, 20.840999947973046), (10.0, 10.0, 10.0)),
}

TARTARUS_FORBIDDEN_SMARTS_RAW = [
    "*1=**=*1",
    "*1*=*=*1",
    "*1~*=*1",
    "[F,Cl,Br]C=[O,S,N]",
    "[Br]-C-C=[O,S,N]",
    "[N,n,S,s,O,o]C[F,Cl,Br]",
    "[I]",
    "[S&X3]",
    "[S&X5]",
    "[S&X6]",
    "[B,N,n,O,S]~[F,Cl,Br,I]",
    "*=*=*=*",
    "*=[NH]",
    "[P,p]~[F,Cl,Br]",
    "SS",
    "C#C",
    "C=C=C",
    "C=C=N",
    "NNN",
    "[*;R1]1~[*]~[*]~[*]1",
    "OOO",
    "[#8]1-[#6]2[#8][#6][#8][#6]12",
    "N=C=O",
    "C1CN1",
    "[#6](=[#8])[F,Cl,Br,I]",
    "[#6](=[#8])=[#6](-[#8])-[#6](=[#8])~[#8]",
    "N(-[#6])=[#7]-[#8]",
]


class TartarusStructuralFilter:
    """Exact pre-compiled implementation of `tartarus/filter_.py` (`process_molecule`)."""

    def __init__(self, tartarus_data_dir: Path):
        mcf = pd.read_csv(tartarus_data_dir / "mcf.csv")
        wehi = pd.read_csv(tartarus_data_dir / "wehi_pains.csv", names=["smarts", "names"])
        comb = pd.concat([mcf[["smarts"]], wehi[["smarts"]]], ignore_index=True)
        self.wehi_mcf_pats = [p for p in (Chem.MolFromSmarts(str(x)) for x in comb["smarts"].values) if p is not None]

        pains_pats = []
        with open(tartarus_data_dir / "pains.txt", "r", encoding="utf-8") as f:
            for ln in f:
                sp = ln.strip().split()
                if sp:
                    p = Chem.MolFromSmarts(sp[0])
                    if p is not None:
                        pains_pats.append(p)
        self.pains_pats = pains_pats
        self.forbidden_pats = [p for p in (Chem.MolFromSmarts(s) for s in TARTARUS_FORBIDDEN_SMARTS_RAW) if p is not None]
        self.pat_p_any = Chem.MolFromSmarts("[P,p]")
        self.pat_p_ok = Chem.MolFromSmarts("*~[P,p](=O)~*")

    def passes(self, smi: str, mol: Chem.Mol | None = None) -> tuple[bool, float, float]:
        """Return `(passed_all_17_filters, qed, sa)`."""
        if not smi or "Si" in smi or "Sn" in smi or "." in smi:
            return False, 0.0, 10.0
        m = mol if mol is not None else Chem.MolFromSmiles(smi)
        if m is None:
            return False, 0.0, 10.0
        try:
            qv = float(QED.qed(m))
            sv = float(sascorer.calculateScore(m))
            # 1. `is_good_molecule`: SA < 4.5 and QED > 0.3
            if not (sv < 4.5 and qv > 0.3):
                return False, qv, sv
            # 2. `lipinski_filter`
            mw = float(Descriptors.ExactMolWt(m))
            if not (100.0 <= mw <= 500.0 and Crippen.MolLogP(m) <= 5.0 and Lipinski.NumHAcceptors(m) <= 10 and Lipinski.NumHDonors(m) <= 5):
                return False, qv, sv
            # 3. `apply_filters`
            if Chem.GetFormalCharge(m) != 0 or Descriptors.NumRadicalElectrons(m) != 0:
                return False, qv, sv
            if rdMolDescriptors.CalcNumBridgeheadAtoms(m) > 2:
                return False, qv, sv
            rings = m.GetRingInfo().AtomRings()
            if rings and max(len(r) for r in rings) > 8:
                return False, qv, sv
            if m.HasSubstructMatch(self.pat_p_any) and not m.HasSubstructMatch(self.pat_p_ok):
                return False, qv, sv
            if Descriptors.NumRotatableBonds(m) > 10 or Descriptors.TPSA(m) > 140.0:
                return False, qv, sv
            if any(m.HasSubstructMatch(fp) for fp in self.forbidden_pats):
                return False, qv, sv
            if any(m.HasSubstructMatch(pp) for pp in self.pains_pats):
                return False, qv, sv
            hm = Chem.AddHs(m)
            if any(hm.HasSubstructMatch(wp) for wp in self.wehi_mcf_pats):
                return False, qv, sv
            return True, qv, sv
        except Exception:
            return False, 0.0, 10.0


# ==============================================================================
# 3. Subprocess Worker Functions (RAM-disk `/dev/shm` for Zero Disk Bottleneck)
# ==============================================================================

def _uff_energy_pdbqt(pdbqt_path: str) -> float:
    """Exact OpenBabel C++ UFF forcefield energy check matching `obenergy` in `tartarus/docking.py`."""
    try:
        m = next(pybel.readfile("pdbqt", pdbqt_path))
        ff = ob.OBForceField.FindForceField("UFF")
        if ff is None or not ff.Setup(m.OBMol):
            return 10000.0
        e = float(ff.Energy())
        if "kj" in ff.GetUnit().lower():
            e /= 4.184
        if not (e == e) or abs(e) >= 1e6:
            return 10000.0
        return e
    except Exception:
        return 10000.0


def _worker_dock_genmol(task_tuple: tuple[str, str, str, str, int]) -> float:
    """Official `GenMol/scripts/exps/lead/docking/docking.py` single-ligand worker."""
    smi, target, qvina_bin, receptor_pdbqt, cpu_per_job = task_tuple
    center, size = GENMOL_BOXES[target]
    uid = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
    shm = "/dev/shm" if os.path.isdir("/dev/shm") else "/tmp"
    lig_mol = f"{shm}/gm_{uid}.mol"
    lig_pdbqt = f"{shm}/gm_{uid}.pdbqt"
    out_pdbqt = f"{shm}/gm_out_{uid}.pdbqt"
    try:
        subprocess.check_output(
            ["obabel", f"-:{smi}", "--gen3D", "-O", lig_mol],
            stderr=subprocess.STDOUT,
            timeout=25,
        )
        ms = list(pybel.readfile("mol", lig_mol))
        if not ms:
            return 99.9
        ms[0].write("pdbqt", lig_pdbqt, overwrite=True)
        cmd = [
            qvina_bin,
            "--receptor", receptor_pdbqt,
            "--ligand", lig_pdbqt,
            "--out", out_pdbqt,
            "--center_x", str(center[0]), "--center_y", str(center[1]), "--center_z", str(center[2]),
            "--size_x", str(size[0]), "--size_y", str(size[1]), "--size_z", str(size[2]),
            "--cpu", str(cpu_per_job),
            "--num_modes", "10",
            "--exhaustiveness", "1",
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=60, text=True)
        affs = []
        chk = False
        for ln in out.splitlines():
            if ln.startswith("-----+"):
                chk = True
                continue
            if chk:
                sp = ln.strip().split()
                if len(sp) == 4:
                    try:
                        affs.append(float(sp[1]))
                    except Exception:
                        break
                else:
                    break
        return float(affs[0]) if affs else 99.9
    except Exception:
        return 99.9
    finally:
        for p in (lig_mol, lig_pdbqt, out_pdbqt):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass


def _worker_dock_tartarus(task_tuple: tuple[str, str, str, str, int]) -> float:
    """Official `Tartarus/tartarus/docking.py` single-ligand worker (`qvina --exhaustiveness 10` + UFF checks)."""
    smi, target, qvina_bin, receptor_pdbqt, cpu_per_job = task_tuple
    center, size = TARTARUS_BOXES[target]
    uid = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
    shm = "/dev/shm" if os.path.isdir("/dev/shm") else "/tmp"
    lig_pdbqt = f"{shm}/tart_{uid}.pdbqt"
    out_pdbqt = f"{shm}/tart_out_{uid}.pdbqt"
    try:
        subprocess.run(
            ["obabel", "-ismi", f"-:{smi}", "-O", lig_pdbqt, "--gen3d"],
            timeout=20,
            capture_output=True,
        )
        if not os.path.exists(lig_pdbqt) or _uff_energy_pdbqt(lig_pdbqt) >= 10000.0:
            return 10000.0
        cmd = [
            qvina_bin,
            "--receptor", receptor_pdbqt,
            "--ligand", lig_pdbqt,
            "--center_x", str(center[0]), "--center_y", str(center[1]), "--center_z", str(center[2]),
            "--size_x", str(size[0]), "--size_y", str(size[1]), "--size_z", str(size[2]),
            "--exhaustiveness", "10",
            "--cpu", str(cpu_per_job),
            "--out", out_pdbqt,
        ]
        res = subprocess.run(cmd, timeout=75, capture_output=True, text=True)
        if not os.path.exists(out_pdbqt) or _uff_energy_pdbqt(out_pdbqt) >= 10000.0:
            return 10000.0
        scs = []
        for ln in res.stdout.splitlines():
            sp = ln.strip().split()
            if len(sp) == 4:
                try:
                    _ = float(sp[0])
                    v2 = float(sp[1])
                    _ = float(sp[2])
                    _ = float(sp[3])
                    scs.append(v2)
                except Exception:
                    continue
        return float(min(scs)) if scs else 10000.0
    except Exception:
        return 10000.0
    finally:
        for p in (lig_pdbqt, out_pdbqt):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass


# ==============================================================================
# 4. Persistent Parallel Docking Pool + Stereoisomer-Exact Cache
# ==============================================================================

class ParallelGenMolDocker:
    def __init__(self, genmol_dock_dir: Path, target: str, max_workers: int = 14, cpu_per_job: int = 1, cache_path: Path | None = None):
        self.target = target
        self.qvina_bin = str(genmol_dock_dir / "qvina02")
        self.receptor_pdbqt = str(genmol_dock_dir / f"{target}.pdbqt")
        self.cpu_per_job = cpu_per_job
        self.pool = ProcessPoolExecutor(max_workers=max_workers)
        self.cache_path = cache_path
        self.cache: dict[str, float] = {}
        if self.cache_path is not None and self.cache_path.is_file():
            try:
                self.cache = {k: float(v) for k, v in json.loads(self.cache_path.read_text(encoding="utf-8")).items()}
            except Exception:
                self.cache = {}

    def flush_cache(self) -> None:
        if self.cache_path is not None:
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.cache_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self.cache), encoding="utf-8")
                tmp.replace(self.cache_path)
            except Exception:
                pass

    def dock_batch(self, canon_iso_smiles: list[str]) -> list[float]:
        missing = sorted({s for s in canon_iso_smiles if s and s not in self.cache})
        if missing:
            args = [(s, self.target, self.qvina_bin, self.receptor_pdbqt, self.cpu_per_job) for s in missing]
            vals = list(self.pool.map(_worker_dock_genmol, args))
            for s, v in zip(missing, vals):
                self.cache[s] = float(v)
        return [self.cache.get(s, 99.9) if s else 99.9 for s in canon_iso_smiles]

    def close(self):
        self.flush_cache()
        self.pool.shutdown(wait=True)


class ParallelTartarusDocker:
    def __init__(self, tartarus_dir: Path, target: str, max_workers: int = 7, cpu_per_job: int = 2, cache_path: Path | None = None):
        self.target = target
        self.qvina_bin = str(tartarus_dir / "tartarus" / "data" / "qvina")
        self.receptor_pdbqt = str(tartarus_dir / "tartarus" / "docking_structures" / target / "prot.pdbqt")
        self.struct_filter = TartarusStructuralFilter(tartarus_dir / "tartarus" / "data")
        self.cpu_per_job = cpu_per_job
        self.pool = ProcessPoolExecutor(max_workers=max_workers)
        self.cache_path = cache_path
        self.cache: dict[str, tuple[float, bool, float, float]] = {}
        if self.cache_path is not None and self.cache_path.is_file():
            try:
                raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
                self.cache = {k: (float(v[0]), bool(v[1]), float(v[2]), float(v[3])) for k, v in raw.items()}
            except Exception:
                self.cache = {}

    def flush_cache(self) -> None:
        if self.cache_path is not None:
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.cache_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self.cache), encoding="utf-8")
                tmp.replace(self.cache_path)
            except Exception:
                pass

    def score_batch(self, canon_iso_smiles: list[str]) -> list[tuple[float, bool, float, float]]:
        """Return list of `(vina_kcal_or_10000, passed_all_17_plus_uff, qed, sa)`."""
        missing = sorted({s for s in canon_iso_smiles if s and s not in self.cache})
        to_dock: list[tuple[str, float, float]] = []
        for s in missing:
            ok, qv, sv = self.struct_filter.passes(s)
            if not ok:
                self.cache[s] = (10000.0, False, qv, sv)
            else:
                to_dock.append((s, qv, sv))
        if to_dock:
            args = [(s, self.target, self.qvina_bin, self.receptor_pdbqt, self.cpu_per_job) for s, _, _ in to_dock]
            vals = list(self.pool.map(_worker_dock_tartarus, args))
            for (s, qv, sv), v in zip(to_dock, vals):
                ok_full = (v < 100.0)
                self.cache[s] = (float(v), ok_full, qv, sv)
        return [self.cache.get(s, (10000.0, False, 0.0, 10.0)) if s else (10000.0, False, 0.0, 10.0) for s in canon_iso_smiles]

    def close(self):
        self.flush_cache()
        self.pool.shutdown(wait=True)


# ==============================================================================
# 5. GPU-Accelerated Exact ZINC250k Novelty & Official `GEAM/MOOD` `#Circles`
# ==============================================================================

class Zinc250kNoveltyAndCirclesEvaluator:
    """Bit-exact GPU implementation of `GEAM/eval.py` + `utils_sac/utils_eval.py`."""

    def __init__(self, geam_eval_dir: Path, device: torch.device):
        self.device = device
        cache_pt = geam_eval_dir / "zinc250k_train_1024_uint8.pt"
        if cache_pt.is_file():
            obj = torch.load(cache_pt, map_location="cpu", weights_only=False)
            self.train_s2d: set[str] = obj["train_s2d"]
            fp_u8: torch.Tensor = obj["fp_u8"]
            self.random_seed_pool: list[str] = obj["random_seed_pool"]
        else:
            df = pd.read_csv(geam_eval_dir / "zinc250k.csv")
            smi_col = "smiles" if "smiles" in df.columns else df.columns[0]
            with open(geam_eval_dir / "valid_idx_zinc250k.json", "r", encoding="utf-8") as f:
                test_idx = set(json.load(f))
            train_idx = [i for i in range(len(df)) if i not in test_idx]
            train_s2d = set()
            arrs = []
            clean_list = []
            for s in df.iloc[train_idx][smi_col]:
                s_str = str(s).strip()
                m = Chem.MolFromSmiles(s_str)
                if m is None:
                    continue
                s2d = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
                siso = Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
                train_s2d.add(s2d)
                clean_list.append(siso)
                bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
                a = np.zeros((1024,), dtype=np.uint8)
                DataStructs.ConvertToNumpyArray(bv, a)
                arrs.append(a)
            fp_u8 = torch.from_numpy(np.stack(arrs, axis=0))
            rng = random.Random(2025)
            seed_pool = rng.sample(clean_list, min(2000, len(clean_list)))
            self.train_s2d = train_s2d
            self.random_seed_pool = seed_pool
            torch.save({"train_s2d": train_s2d, "fp_u8": fp_u8, "random_seed_pool": seed_pool}, cache_pt)

        # Keep float16 matrix on GPU (~450 MB for 225k x 1024) for 0.02s exact Tanimoto!
        self.stock_f = fp_u8.to(device=device, dtype=torch.float16)
        self.stock_bits = self.stock_f.float().sum(dim=1, keepdim=True)  # (N_stock, 1)

    @torch.no_grad()
    def max_tanimoto_vs_zinc(self, mols: list[Chem.Mol]) -> np.ndarray:
        if not mols:
            return np.zeros((0,), dtype=np.float32)
        arrs = []
        for m in mols:
            bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
            a = np.zeros((1024,), dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(bv, a)
            arrs.append(a)
        q_u8 = torch.from_numpy(np.stack(arrs, axis=0)).to(self.device)
        q_f = q_u8.to(torch.float16)
        q_bits = q_u8.float().sum(dim=1).unsqueeze(0)  # (1, M)
        max_sim = torch.zeros((len(mols),), dtype=torch.float32, device=self.device)
        chunk = 32768
        for st in range(0, self.stock_f.shape[0], chunk):
            sb = self.stock_f[st:st + chunk]
            s_cnt = self.stock_bits[st:st + chunk]
            inter = torch.matmul(sb, q_f.T).float()
            denom = (s_cnt + q_bits - inter).clamp_min(1e-6)
            sim = inter / denom
            max_sim = torch.maximum(max_sim, sim.max(dim=0).values)
        return max_sim.cpu().numpy()


def compute_ncircles(mols: list[Chem.Mol], threshold: float = 0.75) -> int:
    """Official `NCircles(threshold=0.75)` from `GEAM/utils_sac/utils_eval.py`."""
    if not mols:
        return 0
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024) for m in mols]

    def _get_circles(vecs):
        circs = []
        for v in vecs:
            if circs:
                sims = DataStructs.BulkTanimotoSimilarity(v, circs)
                if min(1.0 - float(s) for s in sims) <= threshold:
                    continue
            circs.append(v)
        return circs

    vecs = list(fps)
    rng = random.Random(0)
    n_chunk = 64
    for i in range(3):
        k = max(1, n_chunk // (2 ** i))
        chunks = [list(c) for c in mit.divide(k, vecs) if c]
        vecs = [c for ch in chunks for c in _get_circles(ch)]
        rng.shuffle(vecs)
    return len(_get_circles(vecs))


def murcko_scaf(mol: Chem.Mol | None, fallback: str = "") -> str:
    if mol is None:
        return fallback
    try:
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        return s if s else fallback
    except Exception:
        return fallback


def summarize_genmol_hit_run(
    call_records: list[dict[str, Any]],
    target: str,
    zinc_eval: Zinc250kNoveltyAndCirclesEvaluator,
    budget: int = 3000,
) -> dict[str, Any]:
    """Compute full official `GEAM/MOOD` (`eval.py`) + strict `GenMol` quality metrics over `budget` calls."""
    recs = call_records[:budget]
    n_tot = max(1, budget)
    hit_thr = GENMOL_HIT_THRESHOLDS[target]

    valid_recs = [r for r in recs if r.get("valid_single", False) and r.get("smiles_iso")]
    n_strict_single = len(valid_recs)

    # Deduplicate by canonical isomeric SMILES (preserving order of first discovery, matching `df.drop_duplicates`)
    uniq_map: dict[str, dict[str, Any]] = {}
    for r in valid_recs:
        s = r["smiles_iso"]
        if s not in uniq_map:
            uniq_map[s] = r
    uniq_list = list(uniq_map.values())
    uniq_mols = [Chem.MolFromSmiles(r["smiles_iso"]) for r in uniq_list]
    clean_pairs = [(r, m) for r, m in zip(uniq_list, uniq_mols) if m is not None]
    uniq_list = [p[0] for p in clean_pairs]
    uniq_mols = [p[1] for p in clean_pairs]

    sims_zinc = zinc_eval.max_tanimoto_vs_zinc(uniq_mols) if uniq_mols else np.zeros((0,), dtype=np.float32)
    for r, sim_z in zip(uniq_list, sims_zinc):
        r["sim_zinc"] = float(sim_z)

    # All valid calls novelty (`len(df[df['SIM'] < 0.4]) / n_total_smi` in `GEAM/eval.py` line 71)
    sim_by_smi = {r["smiles_iso"]: r["sim_zinc"] for r in uniq_list}
    n_all_novel = sum(1 for r in valid_recs if sim_by_smi.get(r["smiles_iso"], 1.0) < 0.4)

    # 1. Official MOOD / GEAM filter (`QED > 0.5` and `(10 - SA)/9 > 5/9` <=> `SA < 5.0`)
    mood_qual = [(r, m) for r, m in zip(uniq_list, uniq_mols) if r["qed"] > 0.5 and r["sa"] < 5.0]
    mood_hits_all = [(r, m) for r, m in mood_qual if r["ds"] > hit_thr]
    mood_novel_qual = [(r, m) for r, m in mood_qual if r["sim_zinc"] < 0.4]
    mood_novel_hits = [(r, m) for r, m in mood_novel_qual if r["ds"] > hit_thr]

    top5_k = max(1, int(n_tot * 0.05))  # 150 for budget=3000 (`GEAM/eval.py` line 21)
    mood_novel_ds_sorted = sorted([r["ds"] for r, _ in mood_novel_qual], reverse=True)
    # Pad with 0.0 if fewer than `top5_k` novel drug-like molecules were generated (prevents gaming by generating only 2 mols!)
    mood_top5_padded = (mood_novel_ds_sorted + [0.0] * top5_k)[:top5_k]
    mood_top5_raw = mood_novel_ds_sorted[:top5_k] if mood_novel_ds_sorted else [0.0]

    # 2. Stricter GenMol Quality filter (`QED >= 0.5` and `SA <= 4.0`)
    strict_qual = [(r, m) for r, m in zip(uniq_list, uniq_mols) if r["qed"] >= 0.5 and r["sa"] <= 4.0]
    strict_novel_qual = [(r, m) for r, m in strict_qual if r["sim_zinc"] < 0.4]
    strict_novel_hits = [(r, m) for r, m in strict_novel_qual if r["ds"] > hit_thr]
    strict_ds_sorted = sorted([r["ds"] for r, _ in strict_novel_qual], reverse=True)
    strict_top10 = strict_ds_sorted[:10] if strict_ds_sorted else [0.0]

    scaf_hits_mood = {murcko_scaf(m, r["smiles_iso"]) for r, m in mood_novel_hits}
    scaf_hits_strict = {murcko_scaf(m, r["smiles_iso"]) for r, m in strict_novel_hits}
    top100_strict = sorted(strict_qual, key=lambda x: x[0]["ds"], reverse=True)[:100]
    scaf_top100 = {murcko_scaf(m, r["smiles_iso"]) for r, m in top100_strict}

    return {
        "budget": budget,
        "hit_threshold_ds": hit_thr,
        "strict_single_component_rate": round(n_strict_single / float(n_tot), 4),
        "unique_valid_molecules": len(uniq_list),
        "novelty_rate_vs_zinc250k": round(n_all_novel / float(n_tot), 4),
        # Official MOOD / GEAM metrics (`QED > 0.5, SA < 5.0, SIM_ZINC < 0.4`)
        "novel_hit_ratio_pct": round(100.0 * len(mood_novel_hits) / float(n_tot), 4),
        "novel_hit_count": len(mood_novel_hits),
        "novel_top5pct_ds": round(float(np.mean(mood_top5_raw)), 4),
        "novel_top5pct_ds_padded": round(float(np.mean(mood_top5_padded)), 4),
        "ncircles_hits": compute_ncircles([m for _, m in mood_hits_all], threshold=0.75),
        "novel_hit_unique_scaffolds": len(scaf_hits_mood),
        # Strict `QED >= 0.5 & SA <= 4.0` metrics
        "strict_sa4_novel_hit_ratio_pct": round(100.0 * len(strict_novel_hits) / float(n_tot), 4),
        "strict_sa4_novel_hit_count": len(strict_novel_hits),
        "strict_sa4_novel_hit_unique_scaffolds": len(scaf_hits_strict),
        "strict_sa4_top1_ds": round(float(strict_ds_sorted[0]) if strict_ds_sorted else 0.0, 4),
        "strict_sa4_top10_ds": round(float(np.mean(strict_top10)), 4),
        "strict_sa4_top100_unique_scaffolds": len(scaf_top100),
    }
