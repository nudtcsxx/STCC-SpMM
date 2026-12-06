#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
RESULT_DIR="${RESULT_DIR:-$ROOT/results/profile}"
MATRIX="${MATRIX:-}"
N="${N:-128}"
TOY="${TOY:-sptc}"
REPEAT="${REPEAT:-1}"
LAUNCH_COUNT="${LAUNCH_COUNT:-3}"
NCU_BIN="${NCU_BIN:-ncu}"
ENABLE_SPTC_CANDIDATES="${ENABLE_SPTC_CANDIDATES:-1}"
THETA_SPTC="${THETA_SPTC:-0}"
RHO_FALSE="${RHO_FALSE:-0.1}"
TASK_ORDER="${TASK_ORDER:-original}"
STCC_BENCHMARK_EXTRA_ARGS="${STCC_BENCHMARK_EXTRA_ARGS:-}"

mkdir -p "$RESULT_DIR"

if [[ ! -x "$BUILD_DIR/STCC_benchmark" ]]; then
  cmake -S "$ROOT" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$BUILD_DIR" -j "$(nproc)"
fi

CMD=("$BUILD_DIR/STCC_benchmark" "--n" "$N" "--repeat" "$REPEAT"
     "--csv" "$RESULT_DIR/profile_benchmark_n${N}.csv")
if [[ -n "$MATRIX" ]]; then
  CMD+=("--matrix" "$MATRIX")
else
  CMD+=("--toy" "$TOY")
fi
if [[ "$ENABLE_SPTC_CANDIDATES" == "1" ]]; then
  CMD+=("--enable-sptc-candidates" "--theta-sptc" "$THETA_SPTC" "--rho-false" "$RHO_FALSE")
fi
if [[ "$TASK_ORDER" != "original" ]]; then
  CMD+=("--task-order" "$TASK_ORDER")
fi
if [[ -n "$STCC_BENCHMARK_EXTRA_ARGS" ]]; then
  read -r -a EXTRA_ARGS <<< "$STCC_BENCHMARK_EXTRA_ARGS"
  CMD+=("${EXTRA_ARGS[@]}")
fi

METRICS=(
  "gpu__time_duration"
  "sm__cycles_active.avg.pct_of_peak_sustained_elapsed"
  "sm__pipe_tensor_cycles_active_v2"
  "sm__ops_path_tensor_src_fp16_dst_fp32_sparsity_on"
  "sm__ops_path_tensor_src_fp16_dst_fp32_sparsity_off"
  "smsp__inst_executed_pipe_tensor_op_hmma_v2"
  "lts__t_sector_hit_rate"
  "lts__t_sectors_aperture_device_op_read.sum"
  "lts__t_sectors_aperture_device_op_write.sum"
  "dram__throughput.avg.pct_of_peak_sustained_elapsed"
  "dram__bytes_read.sum"
  "dram__bytes_write.sum"
)

METRIC_LIST="$(IFS=,; echo "${METRICS[*]}")"
RAW_CSV="$RESULT_DIR/ncu_raw_n${N}.csv"
STATUS_CSV="$RESULT_DIR/profile_status.csv"

set +e
"$NCU_BIN" \
  --csv \
  --page raw \
  --metrics "$METRIC_LIST" \
  --target-processes all \
  --launch-count "$LAUNCH_COUNT" \
  --log-file "$RAW_CSV" \
  --force-overwrite \
  "${CMD[@]}"
NCU_STATUS=$?
set -e

{
  echo "tool,status,artifact,notes"
  if [[ "$NCU_STATUS" -eq 0 ]]; then
    echo "ncu,ok,$RAW_CSV,profiled ${LAUNCH_COUNT} kernel launches with metrics: ${METRIC_LIST}"
  else
    echo "ncu,failed,$RAW_CSV,ncu exited with code ${NCU_STATUS}; inspect raw artifact for metric or permission errors"
  fi
} > "$STATUS_CSV"

if [[ "$NCU_STATUS" -eq 0 ]]; then
  python3 "$ROOT/scripts/summarize_ncu_profile.py" \
    --raw "$RAW_CSV" \
    --out "$RESULT_DIR/profile_summary.csv"
fi

exit "$NCU_STATUS"
