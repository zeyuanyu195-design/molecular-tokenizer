#!/usr/bin/env bash
set -euo pipefail

AFS_BASE="${AFS_ROOT:-./afs_root}/mol_exp_h100"
CODE_DIR="${AFS_BASE}/chiral_npe_fp_code"
MOD2_DIR="${AFS_BASE}/chiral_npe_fp_out/module2_full"
MOD3_DIR="${AFS_BASE}/chiral_npe_fp_out/module3_full"
STEREOGEN_DIR="${AFS_BASE}/chiral_benchmarks_ext/stereogeneration"
mkdir -p "$MOD3_DIR" /tmp/mol_exp

exec > >(tee -a "${MOD3_DIR}/module3_cpu_prep.log") 2>&1
echo "[Module3-CPU-Prep] Bootstrapping NVMe /tmp/venv at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[Module3-CPU-Prep] SENSECORE_CPU_CORES=${SENSECORE_CPU_CORES:-16}"

rm -rf /tmp/mol_exp /tmp/wheels_py312 /tmp/wheels_extra /tmp/syslibs /tmp/venv
mkdir -p /tmp/mol_exp
tar -xzf "${AFS_BASE}/mol_bundle.tar.gz" -C /tmp/mol_exp
cp -f "${AFS_BASE}/code_patch/"*.py "${AFS_BASE}/code_patch/"*.json /tmp/mol_exp/safe_exp/ 2>/dev/null || true
cp -f "${CODE_DIR}/"*.py /tmp/mol_exp/safe_exp/

tar -xzf "${AFS_BASE}/wheels_py312.tar.gz" -C /tmp
tar -xzf "${AFS_BASE}/wheels_extra.tar.gz" -C /tmp
cp -f /tmp/wheels_extra/*.whl /tmp/wheels_py312/
if compgen -G "${AFS_BASE}/extra_overnight_wheels/*.whl" > /dev/null; then
  cp -f "${AFS_BASE}"/extra_overnight_wheels/*.whl /tmp/wheels_py312/
fi
tar -xzf "${AFS_BASE}/syslibs.tar.gz" -C /tmp

python3 -m venv --system-site-packages /tmp/venv
export PATH="/tmp/venv/bin:$PATH"
export LD_LIBRARY_PATH="/tmp/syslibs:${LD_LIBRARY_PATH:-}"

python3 -c '
import glob, json, os, subprocess
raw_exact = json.load(open("${AFS_ROOT:-./afs_root}/mol_exp_h100/sh01_exact_versions.json"))
exact = {k.lower().replace("-", "_").replace(".", "_"): v for k, v in raw_exact.items()}
by_pkg = {}
for w in sorted(glob.glob("/tmp/wheels_py312/*.whl")):
    parts = os.path.basename(w).split("-")
    pkg = parts[0].lower().replace("-", "_").replace(".", "_")
    ver = parts[1] if len(parts) > 1 else ""
    if pkg in ("antlr4_python3_runtime", "pyarrow"):
        continue
    if pkg in exact and exact[pkg] == ver:
        by_pkg[pkg] = w
for w in sorted(glob.glob("${AFS_ROOT:-./afs_root}/mol_exp_h100/extra_overnight_wheels/*.whl")):
    parts = os.path.basename(w).split("-")
    pkg = parts[0].lower().replace("-", "_").replace(".", "_")
    if pkg not in ("antlr4_python3_runtime", "pyarrow"):
        by_pkg[pkg] = "/tmp/wheels_py312/" + os.path.basename(w)
subprocess.run(["/tmp/venv/bin/pip", "install", "--no-cache-dir", "-q", "--no-index", "--no-deps", *by_pkg.values()], check=True)
'

chmod +x "${STEREOGEN_DIR}/stereogeneration/docking/smina.static" \
         "${STEREOGEN_DIR}/stereogeneration/stda/xtb4stda" \
         "${STEREOGEN_DIR}/stereogeneration/stda/stda_v1.6.3" \
         "${STEREOGEN_DIR}/stereogeneration/stda/g_spec"

export PYTHONPATH="/tmp/mol_exp/safe_exp:${PYTHONPATH:-}"
TOKEN_PREF="${AFS_BASE}/ext_lit2026/DemoDiff/data/tokenizer/vocab3000ring300/pretrain-token"
WORKERS="${SENSECORE_CPU_CORES:-32}"

/tmp/venv/bin/python -u /tmp/mol_exp/safe_exp/run_module3_3d_and_chiral_benchmarks.py \
  --phase cpu-prep \
  --mol-root /tmp/mol_exp \
  --assets-dir "${AFS_BASE}/overnight_assets" \
  --ext-lit-dir "${AFS_BASE}/ext_lit2026" \
  --stereogen-root "$STEREOGEN_DIR" \
  --token-prefix "$TOKEN_PREF" \
  --mod2-dir "$MOD2_DIR" \
  --out-dir "$MOD3_DIR" \
  --workers "$WORKERS"
