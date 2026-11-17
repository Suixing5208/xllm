#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TASK_OUT=${1:?Usage: bash run_acceptance.sh /absolute/result/directory/outside/release/package}
TASK_PYTHON=${TASK_PYTHON:-python3}
mkdir -p "$TASK_OUT"
TASK_OUT=$(cd -- "$TASK_OUT" && pwd)
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0}
cd "$TASK_ROOT"
"$TASK_PYTHON" -c "import torch, torch_npu, triton, openpyxl"
"$TASK_PYTHON" -u verify.py --output "$TASK_OUT/result.json" 2>&1 | tee "$TASK_OUT/functional.log"
"$TASK_PYTHON" -u benchmark.py --output "$TASK_OUT/benchmarks.json" 2>&1 | tee "$TASK_OUT/performance.log"
"$TASK_PYTHON" build_reports.py --input "$TASK_OUT" --output "$TASK_OUT/task_submission"
