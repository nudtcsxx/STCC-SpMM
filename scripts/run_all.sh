#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${STCC_BUILD_DIR:-${BUILD_DIR:-$ROOT/build}}"
RESULT_DIR="${STCC_RESULT_ROOT:-${RESULT_DIR:-$ROOT/results}}"
FIGURE_DIR="${STCC_FIGURE_DIR:-$ROOT/figures}"
MATRIX="${MATRIX:-}"
source "$ROOT/scripts/cuda_profiles.sh"
spmm_apply_cuda_profile "${SPMM_GPU_PROFILE:-${GPU_PROFILE:-auto}}"
JOBS="${JOBS:-$(nproc)}"
MP_PREPROCESS_CSV="${MP_PREPROCESS_CSV:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

MP_PREPROCESS_ARGS=()
if [[ -n "$MP_PREPROCESS_CSV" && -f "$MP_PREPROCESS_CSV" ]]; then
  MP_PREPROCESS_ARGS+=(--mp-preprocess-csv "$MP_PREPROCESS_CSV")
fi

mkdir -p "$RESULT_DIR" "$FIGURE_DIR"

CMAKE_ARGS=(
  -S "$ROOT"
  -B "$BUILD_DIR"
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
)
if [[ -n "${STCC_SSPMM_ROOT:-}" ]]; then
  CMAKE_ARGS+=(-DSTCC_SSPMM_ROOT="$STCC_SSPMM_ROOT")
fi
cmake "${CMAKE_ARGS[@]}"
cmake --build "$BUILD_DIR" -j "$JOBS"
ctest --test-dir "$BUILD_DIR" --output-on-failure

if [[ -n "$MATRIX" ]]; then
  "$BUILD_DIR/format_debug_dump" --matrix "$MATRIX" --n 32 > "$RESULT_DIR/format_debug_dump.json"
  "$BUILD_DIR/STCC_preprocess_report" --matrix "$MATRIX" --n 128 --out-dir "$RESULT_DIR" \
    "${MP_PREPROCESS_ARGS[@]}"
  "$BUILD_DIR/hbtp_report" --matrix "$MATRIX" --n 128 --out-dir "$RESULT_DIR"
  "$BUILD_DIR/hybrid_selector_report" --matrix "$MATRIX" --n 128 --out-dir "$RESULT_DIR"
  "$BUILD_DIR/experiment_report" --n 128 --out-dir "$RESULT_DIR"
  "$BUILD_DIR/STCC_benchmark" --matrix "$MATRIX" --n 32 --repeat 5 \
    --csv "$RESULT_DIR/baseline_results_n32.csv"
  "$BUILD_DIR/STCC_benchmark" --matrix "$MATRIX" --n 128 --repeat 5 \
    --csv "$RESULT_DIR/baseline_results_n128.csv"
  "$BUILD_DIR/STCC_benchmark" --matrix "$MATRIX" --n 128 --repeat 5 \
    --enable-sptc-candidates --theta-sptc 0 --rho-false 0.75 \
    --csv "$RESULT_DIR/sptc_layout_emulation.csv"
  "$BUILD_DIR/STCC_benchmark" --matrix "$MATRIX" --n 32 --repeat 5 \
    --enable-sptc-candidates --theta-sptc 0 --rho-false 0.1 \
    --csv "$RESULT_DIR/sptc_mma_ptx_n32.csv"
  "$BUILD_DIR/STCC_benchmark" --matrix "$MATRIX" --n 128 --repeat 5 \
    --enable-sptc-candidates --theta-sptc 0 --rho-false 0.1 \
    --csv "$RESULT_DIR/sptc_mma_ptx_n128.csv"
else
  "$BUILD_DIR/format_debug_dump" --toy irregular --n 32 > "$RESULT_DIR/format_debug_dump.json"
  "$BUILD_DIR/STCC_preprocess_report" --toy matching --n 128 --out-dir "$RESULT_DIR" \
    "${MP_PREPROCESS_ARGS[@]}"
  "$BUILD_DIR/hbtp_report" --toy balance --n 128 --groups 4 --out-dir "$RESULT_DIR"
  "$BUILD_DIR/hybrid_selector_report" --toy matching --n 128 --out-dir "$RESULT_DIR"
  "$BUILD_DIR/experiment_report" --n 128 --out-dir "$RESULT_DIR"
  "$BUILD_DIR/STCC_benchmark" --toy irregular --n 32 --repeat 5 \
    --csv "$RESULT_DIR/baseline_results_n32.csv"
  "$BUILD_DIR/STCC_benchmark" --toy powerlaw --n 128 --repeat 5 \
    --csv "$RESULT_DIR/baseline_results_n128.csv"
  "$BUILD_DIR/STCC_benchmark" --toy matching --n 128 --repeat 5 \
    --enable-sptc-candidates --theta-sptc 0 --rho-false 0.75 \
    --csv "$RESULT_DIR/sptc_layout_emulation.csv"
  "$BUILD_DIR/STCC_benchmark" --toy sptc --n 32 --repeat 5 \
    --enable-sptc-candidates --theta-sptc 0 --rho-false 0.1 \
    --csv "$RESULT_DIR/sptc_mma_ptx_n32.csv"
  "$BUILD_DIR/STCC_benchmark" --toy sptc --n 128 --repeat 5 \
    --enable-sptc-candidates --theta-sptc 0 --rho-false 0.1 \
    --csv "$RESULT_DIR/sptc_mma_ptx_n128.csv"
fi

{
  "$BUILD_DIR/correctness_smoke"
  echo "correctness_smoke: PASS"
  "$BUILD_DIR/sptc_layout_smoke"
  echo "sptc_layout_smoke: PASS"
} > "$RESULT_DIR/correctness_test.log" 2>&1

"$PYTHON_BIN" - "$RESULT_DIR" <<'PY'
import csv
import json
import sys
from pathlib import Path

result_dir = Path(sys.argv[1])

baseline_files = [
    result_dir / "baseline_results_n32.csv",
    result_dir / "baseline_results_n128.csv",
    result_dir / "sptc_layout_emulation.csv",
    result_dir / "sptc_mma_ptx_n32.csv",
    result_dir / "sptc_mma_ptx_n128.csv",
]
rows = []
header = None
for path in baseline_files:
    if not path.exists():
        continue
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        current_header = next(reader, None)
        if current_header is None:
            continue
        if header is None:
            header = current_header
        rows.extend(reader)

if header is not None:
    with (result_dir / "baseline_results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)

debug_path = result_dir / "format_debug_dump.json"
if debug_path.exists():
    with debug_path.open() as handle:
        debug = json.load(handle)
    task_count = int(debug.get("task_count", 0))
    metadata_bytes = int(debug.get("metadata_bytes", 0))
    nnz = int(debug.get("nnz", 0))
    rows_out = [[
        debug.get("matrix", ""),
        task_count,
        metadata_bytes,
        nnz,
        (metadata_bytes / task_count) if task_count else 0,
        (metadata_bytes / nnz) if nnz else 0,
    ]]
    with (result_dir / "format_memory_footprint.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow([
            "matrix",
            "task_count",
            "metadata_bytes",
            "nnz",
            "metadata_bytes_per_task",
            "metadata_bytes_per_nnz",
        ])
        writer.writerows(rows_out)
PY

"$PYTHON_BIN" "$ROOT/scripts/summarize_results.py" --result-dir "$RESULT_DIR"

if [[ -f "$RESULT_DIR/main_results.csv" ]]; then
  "$PYTHON_BIN" "$ROOT/scripts/fig_speedup.py" --result-dir "$RESULT_DIR" --out-dir "$FIGURE_DIR"
else
  echo "skip fig_speedup.py: main_results.csv is unavailable"
fi
if [[ -f "$RESULT_DIR/false_zero_threshold_sweep.csv" ]]; then
  "$PYTHON_BIN" "$ROOT/scripts/fig_false_zero.py" --result-dir "$RESULT_DIR" --out-dir "$FIGURE_DIR"
else
  echo "skip fig_false_zero.py: false_zero_threshold_sweep.csv is unavailable"
fi
if [[ -f "$RESULT_DIR/load_balance_ablation.csv" ]]; then
  "$PYTHON_BIN" "$ROOT/scripts/fig_load_balance.py" --result-dir "$RESULT_DIR" --out-dir "$FIGURE_DIR"
else
  echo "skip fig_load_balance.py: load_balance_ablation.csv is unavailable"
fi
"$PYTHON_BIN" "$ROOT/scripts/fig_framework.py" --out-dir "$FIGURE_DIR"
if [[ -f "$RESULT_DIR/matrix_buckets.csv" && -f "$RESULT_DIR/false_zero_threshold_sweep.csv" ]]; then
  "$PYTHON_BIN" "$ROOT/scripts/fig_motivation.py" --result-dir "$RESULT_DIR" --out-dir "$FIGURE_DIR"
else
  echo "skip fig_motivation.py: matrix_buckets.csv or false_zero_threshold_sweep.csv is unavailable"
fi

echo "STCC-SpMM report bundle complete: $RESULT_DIR"
