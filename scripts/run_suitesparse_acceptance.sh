#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULT_DIR="${RESULT_DIR:-$ROOT/results}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-STCC_best_external_acceptance}"
MIN_SPEEDUP="${MIN_SPEEDUP:-1.05}"
ACCEPTANCE_N="${ACCEPTANCE_N:-32,128}"
ACCEPTANCE_BEST_OF="${ACCEPTANCE_BEST_OF:-accspmm_tf32,libra_tf32_cuda_v2,mp_spmm_iterative_2_4,sspmm}"
PREPROCESS_BASELINE="${PREPROCESS_BASELINE:-mp_spmm_iterative_2_4}"
STCC_METHODS="${STCC_METHODS:-STCC_selected}"

INPUT_ARGS=()
if [[ -n "${INPUT_CSVS:-}" ]]; then
  IFS=',' read -r -a csvs <<< "$INPUT_CSVS"
  for csv in "${csvs[@]}"; do
    [[ -n "$csv" ]] && INPUT_ARGS+=(--input-csv "$csv")
  done
fi

EXTRA_ARGS=()
if [[ -n "${EXTRA_CSVS:-}" ]]; then
  IFS=',' read -r -a csvs <<< "$EXTRA_CSVS"
  for csv in "${csvs[@]}"; do
    [[ -n "$csv" ]] && EXTRA_ARGS+=(--extra-csv "$csv")
  done
fi

"$PYTHON_BIN" "$ROOT/scripts/sota_kernel_benchmark.py" \
  --result-dir "$RESULT_DIR" \
  "${INPUT_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  --output-prefix "$OUTPUT_PREFIX" \
  --strict-correctness \
  --acceptance-best-of "$ACCEPTANCE_BEST_OF" \
  --acceptance-min-speedup "$MIN_SPEEDUP" \
  --acceptance-by-n "$ACCEPTANCE_N" \
  --preprocess-baseline "$PREPROCESS_BASELINE" \
  --STCC-methods "$STCC_METHODS"
