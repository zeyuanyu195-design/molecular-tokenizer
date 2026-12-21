#!/usr/bin/env bash
set -euo pipefail

AFS_BASE="${AFS_ROOT:-./afs_root}/mol_exp_h100"
CODE_DIR="${AFS_BASE}/chiral_npe_fp_code"
OUT_DIR="${AFS_BASE}/chiral_npe_fp_out"
mkdir -p "$OUT_DIR" /tmp/mol_exp

echo "[Module1-CPU] Bootstrapping NVMe /tmp/venv at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
rm -rf /tmp/mol_exp /tmp/wheels_py312 /tmp/wheels_extra /tmp/venv
mkdir -p /tmp/mol_exp
tar -xzf "${AFS_BASE}/mol_bundle.tar.gz" -C /tmp/mol_exp
cp -f "${AFS_BASE}/code_patch/"*.py "${AFS_BASE}/code_patch/"*.json /tmp/mol_exp/safe_exp/ 2>/dev/null || true
cp -f "${CODE_DIR}/"*.py /tmp/mol_exp/safe_exp/

tar -xzf "${AFS_BASE}/wheels_py312.tar.gz" -C /tmp
tar -xzf "${AFS_BASE}/wheels_extra.tar.gz" -C /tmp
cp -f /tmp/wheels_extra/*.whl /tmp/wheels_py312/

python3 -m venv --system-site-packages /tmp/venv
export PATH="/tmp/venv/bin:$PATH"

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
subprocess.run(["/tmp/venv/bin/pip", "install", "--no-cache-dir", "-q", "--no-index", "--no-deps", *by_pkg.values()], check=True)
'

export PYTHONPATH="/tmp/mol_exp/safe_exp:${PYTHONPATH:-}"
WORKERS="${SENSECORE_CPU_CORES:-16}"
if [ "$WORKERS" -gt 4 ]; then
  WORKERS=$((WORKERS - 2))
fi

/tmp/venv/bin/python -u /tmp/mol_exp/safe_exp/run_module1_chiral_npe_benchmark.py \
  --token-prefix "${AFS_BASE}/ext_lit2026/DemoDiff/data/tokenizer/vocab3000ring300/pretrain-token" \
  --aligned-test-pkl "${AFS_BASE}/overnight_assets/aligned_test.pkl.gz" \
  --ported-vocab-json "/tmp/mol_exp/safe_data/vocab_3k.json" \
  --ported-config-dir "/tmp/mol_exp/safe_exp/config" \
  --out-json "${OUT_DIR}/module1_tokenizer_report.json" \
  --workers "$WORKERS" 2>&1 | tee "${OUT_DIR}/module1_tokenizer.log"
