#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${STCC_BUILD_DIR:-${BUILD_DIR:-$ROOT/build}}"
RESULT_DIR="${STCC_RESULT_ROOT:-${RESULT_DIR:-$ROOT/results}}"
DATASET_ROOT="${STCC_DATASET_ROOT:-$ROOT/local_dataset/dataset}"
LOCAL_LIMIT="${LOCAL_LIMIT:-3}"
N_VALUES="${N_VALUES:-32 128}"
REPEAT="${REPEAT:-1}"
JOBS="${JOBS:-$(nproc)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

source "$ROOT/scripts/cuda_profiles.sh"
spmm_apply_cuda_profile "${SPMM_GPU_PROFILE:-${GPU_PROFILE:-auto}}"

mkdir -p "$RESULT_DIR"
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

MANIFEST="$RESULT_DIR/local_dataset_manifest.csv"
SMOKE="$RESULT_DIR/local_dataset_smoke.csv"
printf 'matrix,path,source,status,rows,cols,nnz,artifact,notes\n' > "$MANIFEST"

if [[ ! -d "$DATASET_ROOT" ]]; then
  echo "dataset root not found: $DATASET_ROOT" >&2
  echo "set STCC_DATASET_ROOT to a directory containing MatrixMarket files" >&2
  exit 0
fi

mapfile -t MATRICES < <(
  find -L "$DATASET_ROOT" -maxdepth 1 -type f -name '*.mtx' -print | sort | head -n "$LOCAL_LIMIT"
)
if [[ "${#MATRICES[@]}" -eq 0 ]]; then
  echo "no .mtx matrices found under $DATASET_ROOT; wrote empty manifest to $MANIFEST"
  exit 0
fi

read -r -a N_ARRAY <<< "$N_VALUES"
first_result=1
for matrix_path in "${MATRICES[@]}"; do
  matrix_name="$(basename "$matrix_path" .mtx)"
  artifact="$RESULT_DIR/local_${matrix_name}.csv"
  read -r rows cols nnz < <(
    awk 'BEGIN{rows="NA"; cols="NA"; nnz="NA"} /^%/ {next} NF >= 3 {rows=$1; cols=$2; nnz=$3; print rows, cols, nnz; exit}' "$matrix_path"
  )
  printf '%s,%s,%s,available,%s,%s,%s,%s,local MatrixMarket smoke dataset\n' \
    "$matrix_name" "$matrix_path" "local_dataset" "$rows" "$cols" "$nnz" "$artifact" >> "$MANIFEST"

  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "$tmp_dir"' EXIT
  tmp_files=()
  for n in "${N_ARRAY[@]}"; do
    tmp="$tmp_dir/${matrix_name}_n${n}.csv"
    "$BUILD_DIR/STCC_benchmark" --matrix "$matrix_path" --n "$n" --repeat "$REPEAT" --csv "$tmp"
    tmp_files+=("$tmp")
  done

  "$PYTHON_BIN" - "$artifact" "${tmp_files[@]}" <<'PY'
import csv
import sys
from pathlib import Path

out_path = Path(sys.argv[1])
inputs = [Path(path) for path in sys.argv[2:]]
rows = []
fieldnames = None
for path in inputs:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if fieldnames is None:
            fieldnames = reader.fieldnames
        rows.extend(reader)
with out_path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
PY

  if [[ "$first_result" -eq 1 ]]; then
    cp "$artifact" "$SMOKE"
    first_result=0
  else
    tail -n +2 "$artifact" >> "$SMOKE"
  fi
  rm -rf "$tmp_dir"
  trap - EXIT
done

echo "local dataset smoke complete: $SMOKE"
