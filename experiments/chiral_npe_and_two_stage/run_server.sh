#!/usr/bin/env bash
set -euo pipefail

# 用法示例：
# 1) 直接复用已有 outputs/run_full 的阶段1数据与阶段2模型，仅重跑阶段3（约40分钟）：
#    bash run_server.sh step3_only outputs/run_full
#
# 2) 从头跑全流程：
#    bash run_server.sh /path/to/sources.jsonl.gz smoke   # 1分钟环境与GPU冒烟测试
#    bash run_server.sh /path/to/sources.jsonl.gz medium  # 10万分子快速实验
#    bash run_server.sh /path/to/sources.jsonl.gz full    # 89.4万全量实验

if [[ "${1:-}" == "step3_only" ]]; then
  WORK_DIR="${2:-outputs/run_full}"
  mkdir -p "${WORK_DIR}"
  python3 run_all.py \
    --mode full \
    --only-step3 \
    --work-dir "${WORK_DIR}" \
    2>&1 | tee "${WORK_DIR}/train_step3_only.log"
  exit 0
fi

DATA_PATH="${1:-}"
MODE="${2:-full}"
WORK_DIR="${3:-outputs/run_${MODE}}"

if [[ -z "${DATA_PATH}" ]]; then
  echo "Usage:"
  echo "  bash run_server.sh step3_only [existing_work_dir]"
  echo "  bash run_server.sh <path_to_sources.jsonl.gz_or_csv> [smoke|medium|full] [output_dir]"
  exit 1
fi

mkdir -p "${WORK_DIR}"
python3 run_all.py \
  --data-path "${DATA_PATH}" \
  --mode "${MODE}" \
  --work-dir "${WORK_DIR}" \
  2>&1 | tee "${WORK_DIR}/train_${MODE}.log"
