#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# GenMol 式高分优势片段挖掘 + 两阶段无序重掩码进化 + 性质条件 CFG 训练脚本
# ==============================================================================
# 用法说明：
#   1) 1 分钟服务器环境与 GPU 冒烟测试（验证挖掘 + Step 4A 进化 + Step 4B CFG 微调全通）：
#      bash run_genmol_server.sh outputs/run_full smoke
#
#   2) 仅运行零样本挖掘 + 四组受控重掩码进化（不重训模型，直接用已有 model1_best.pt / model2_best.pt）：
#      nohup bash run_genmol_server.sh outputs/run_full step4a_only > run_genmol_4a.out 2>&1 &
#
#   3) 运行完整实验（Step 4A 全量 71.5 万挖掘与 36 组进化对照 + Step 4B 性质条件 CFG 微调与引导生成）：
#      nohup bash run_genmol_server.sh outputs/run_full full > run_genmol_full.out 2>&1 &
# ==============================================================================

WORK_DIR="${1:-outputs/run_full}"
MODE="${2:-full}"
OUT_DIR="${3:-${WORK_DIR}/genmol_opt}"

for req_file in "vocab_3k.json" "encoded_train.pkl" "encoded_valid.pkl" "model1_best.pt" "model2_best.pt"; do
  if [[ ! -f "${WORK_DIR}/${req_file}" ]]; then
    echo "[ERROR] Missing ${WORK_DIR}/${req_file}."
    echo "Please point WORK_DIR to your completed run_full directory (e.g. outputs/run_full),"
    echo "or run 'bash run_server.sh /path/to/sources.jsonl.gz full ${WORK_DIR}' first."
    exit 1
  fi
done

mkdir -p "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/run_genmol_${MODE}.log"

if [[ "${MODE}" == "smoke" ]]; then
  mkdir -p "${OUT_DIR}_smoke"
  {
    echo "=== [SMOKE] Step 4A: Motif Mining (5,000 train subset) + 4-Condition Evolution ==="
    python3 step4_genmol_guided_opt.py \
      --work-dir "${WORK_DIR}" \
      --out-dir "${OUT_DIR}_smoke" \
      --max-train-mine 5000 \
      --budget 128 \
      --round-size 64 \
      --seeds 101 \
      --workers 8

    echo "=== [SMOKE] Step 4B: Warm-Start Property CFG Fine-Tuning (1 epoch) + Guided Evolution ==="
    python3 step4b_train_cfg_models.py \
      --work-dir "${WORK_DIR}" \
      --out-dir "${OUT_DIR}_smoke" \
      --max-train-mine 5000 \
      --epochs 1 \
      --batch-size 256 \
      --budget 128 \
      --round-size 64 \
      --seeds 101 \
      --workers 8
  } 2>&1 | tee "${OUT_DIR}_smoke/run_genmol_smoke.log"
  exit 0
fi

if [[ "${MODE}" == "step4a_only" ]]; then
  python3 step4_genmol_guided_opt.py \
    --work-dir "${WORK_DIR}" \
    --out-dir "${OUT_DIR}" \
    --budget 2560 \
    --round-size 256 \
    --seeds 101 202 303 \
    --workers 16 \
    2>&1 | tee "${LOG_FILE}"
  exit 0
fi

if [[ "${MODE}" == "full" ]]; then
  {
    echo "============================================================================"
    echo "PHASE 4A: Full 715k Privileged Motif Mining + 4-Condition GenMol Evolution"
    echo "============================================================================"
    python3 step4_genmol_guided_opt.py \
      --work-dir "${WORK_DIR}" \
      --out-dir "${OUT_DIR}" \
      --budget 2560 \
      --round-size 256 \
      --seeds 101 202 303 \
      --workers 16

    echo "============================================================================"
    echo "PHASE 4B: Property-Conditioned CFG Fine-Tuning (8 epochs) + Guided Evolution"
    echo "============================================================================"
    python3 step4b_train_cfg_models.py \
      --work-dir "${WORK_DIR}" \
      --out-dir "${OUT_DIR}" \
      --epochs 8 \
      --batch-size 256 \
      --lr 2e-4 \
      --cfg-scale 1.8 \
      --budget 2560 \
      --round-size 256 \
      --seeds 101 202 303 \
      --workers 16
  } 2>&1 | tee "${LOG_FILE}"
  exit 0
fi

echo "Unknown mode '${MODE}'. Expected one of: smoke | step4a_only | full"
exit 1
