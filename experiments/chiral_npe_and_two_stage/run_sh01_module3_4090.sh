#!/usr/bin/env bash
set -euo pipefail

BASE="/root/rivermind-data/mol_fp"
MOL_ROOT="${BASE}/mol_exp"
CODE_DIR="${BASE}/chiral_npe_fp_code"
MOD2_DIR="${BASE}/out/module2_full"
MOD3_SMOKE="${BASE}/out/module3_smoke"
MOD3_FULL="${BASE}/out/module3_full"
STEREOGEN_DIR="${BASE}/chiral_benchmarks_ext/stereogeneration"

mkdir -p "$MOL_ROOT" "$MOD2_DIR" "$MOD3_SMOKE" "$MOD3_FULL"
exec > >(tee -a "${MOD3_FULL}/module3_4090.log") 2>&1
echo "[Module3-4090] Starting bootstrap on $(hostname) at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

export SENSECORE_CPU_CORES=12
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1

if [ ! -f "${MOL_ROOT}/.unpacked_ok" ]; then
  echo "[Module3-4090] Extracting mol_bundle.tar.gz..."
  rm -rf "$MOL_ROOT" && mkdir -p "$MOL_ROOT"
  tar -xzf "${BASE}/mol_bundle.tar.gz" -C "$MOL_ROOT"
  touch "${MOL_ROOT}/.unpacked_ok"
fi

cp -f "${BASE}/code_patch/"*.py "${BASE}/code_patch/"*.json "${MOL_ROOT}/safe_exp/" 2>/dev/null || true
cp -rf "${CODE_DIR}/"* "${MOL_ROOT}/safe_exp/" 2>/dev/null || true
mkdir -p "${MOD3_SMOKE}/caches"
cp -f "${MOD3_FULL}/caches/warm_oracle_caches.pkl" "${MOD3_SMOKE}/caches/" 2>/dev/null || true

# Fix DemoDiff symlinks & package init to point to local `${BASE}/ext_lit2026/demodiff_ckpt`
ln -sfn "${BASE}/ext_lit2026/demodiff_ckpt/model.pt" "${BASE}/ext_lit2026/DemoDiff/downstream/pretrained/model.pt"
ln -sfn "${BASE}/ext_lit2026/demodiff_ckpt/pretrain.meta.json" "${BASE}/ext_lit2026/DemoDiff/downstream/pretrained/pretrain.meta.json"
touch "${BASE}/ext_lit2026/DemoDiff/downstream/utils/__init__.py"

if [ ! -f "${BASE}/venv/.venv_ok" ]; then
  echo "[Module3-4090] Preparing Python 3.12 virtualenv..."
  rm -rf "${BASE}/wheels_py312" "${BASE}/wheels_extra" "${BASE}/syslibs" "${BASE}/venv"
  tar -xzf "${BASE}/wheels_py312.tar.gz" -C "$BASE"
  tar -xzf "${BASE}/wheels_extra.tar.gz" -C "$BASE"
  cp -f "${BASE}/wheels_extra/"*.whl "${BASE}/wheels_py312/"
  if compgen -G "${BASE}/extra_overnight_wheels/*.whl" > /dev/null; then
    cp -f "${BASE}/extra_overnight_wheels/"*.whl "${BASE}/wheels_py312/"
  fi
  tar -xzf "${BASE}/syslibs.tar.gz" -C "$BASE"

  /opt/conda/bin/python -m venv --system-site-packages "${BASE}/venv"
  /opt/conda/bin/python -c '
import glob, json, os, subprocess
base = "/root/rivermind-data/mol_fp"
raw_exact = json.load(open(f"{base}/sh01_exact_versions.json"))
exact = {k.lower().replace("-", "_").replace(".", "_"): v for k, v in raw_exact.items()}
by_pkg = {}
for w in sorted(glob.glob(f"{base}/wheels_py312/*.whl")):
    parts = os.path.basename(w).split("-")
    pkg = parts[0].lower().replace("-", "_").replace(".", "_")
    ver = parts[1] if len(parts) > 1 else ""
    if pkg in ("antlr4_python3_runtime", "pyarrow", "torch", "torchvision", "torchaudio"):
        continue
    if pkg in exact and exact[pkg] == ver:
        by_pkg[pkg] = w
for w in sorted(glob.glob(f"{base}/extra_overnight_wheels/*.whl")):
    parts = os.path.basename(w).split("-")
    pkg = parts[0].lower().replace("-", "_").replace(".", "_")
    if pkg not in ("antlr4_python3_runtime", "pyarrow", "torch", "torchvision", "torchaudio"):
        by_pkg[pkg] = f"{base}/wheels_py312/" + os.path.basename(w)
subprocess.run([f"{base}/venv/bin/pip", "install", "--no-cache-dir", "-q", "--no-index", "--no-deps", *by_pkg.values()], check=True)
'
  touch "${BASE}/venv/.venv_ok"
fi

export PATH="${BASE}/venv/bin:$PATH"
export LD_LIBRARY_PATH="${BASE}/syslibs:${LD_LIBRARY_PATH:-}"

OB_BIN=$(find "${BASE}/venv" -name obabel -type f 2>/dev/null | head -n 1 || true)
if [ -n "$OB_BIN" ]; then
  chmod +x "$OB_BIN"
  ln -sf "$OB_BIN" "${BASE}/venv/bin/obabel"
fi
OB_LIBDIR=$(find "${BASE}/venv" -type d -name "lib" | grep "site-packages/openbabel" | head -n 1 || true)
if [ -n "$OB_LIBDIR" ]; then
  export LD_LIBRARY_PATH="${OB_LIBDIR}:${BASE}/syslibs:${LD_LIBRARY_PATH:-}"
fi

chmod +x "${STEREOGEN_DIR}/stereogeneration/docking/smina.static" \
         "${STEREOGEN_DIR}/stereogeneration/stda/xtb4stda" \
         "${STEREOGEN_DIR}/stereogeneration/stda/stda_v1.6.3" \
         "${STEREOGEN_DIR}/stereogeneration/stda/g_spec"

export PYTHONPATH="${MOL_ROOT}/safe_exp:${PYTHONPATH:-}"
TOKEN_PREF="${BASE}/ext_lit2026/DemoDiff/data/tokenizer/vocab3000ring300/pretrain-token"

ln -sfn "$MOL_ROOT" /root/rivermind-data/mol_exp

echo "================ STEP 0: REFRESH SYMMETRIC EVAL 2D FROM CACHED MODULE 2 CHECKPOINTS (~40s) ================"
"${BASE}/venv/bin/python" -u "${MOL_ROOT}/safe_exp/run_module2_backbone_ablation_h100.py" \
  --mol-root "$MOL_ROOT" \
  --assets-dir "${BASE}/overnight_assets" \
  --token-prefix "$TOKEN_PREF" \
  --out-dir "$MOD2_DIR" \
  --mode full \
  --epochs 25 \
  --batch-size 512 \
  --workers 12 \
  --eval2d-only

echo "================ STEP 1: MODULE 3 CLEAN RE-EVALUATION (M1 + M2 + M4 + 3D + EXTERNAL BASELINES) ================"
"${BASE}/venv/bin/python" -u "${MOL_ROOT}/safe_exp/run_module3_3d_and_chiral_benchmarks.py" \
  --phase h100-full \
  --mol-root "$MOL_ROOT" \
  --assets-dir "${BASE}/overnight_assets" \
  --ext-lit-dir "${BASE}/ext_lit2026" \
  --stereogen-root "$STEREOGEN_DIR" \
  --token-prefix "$TOKEN_PREF" \
  --mod2-dir "$MOD2_DIR" \
  --out-dir "$MOD3_FULL" \
  --workers 12 \
  --fresh-clean-eval
