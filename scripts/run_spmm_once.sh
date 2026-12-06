#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BASELINE_ROOT="${BASELINE_ROOT:-$ROOT/baseline}"

source "$ROOT/scripts/cuda_profiles.sh"
spmm_apply_cuda_profile "${SPMM_GPU_PROFILE:-${GPU_PROFILE:-auto}}"

DATASET_ROOT="${STCC_DATASET_ROOT:-$ROOT/local_dataset/dataset}"
RESULT_ROOT="${STCC_RESULT_ROOT:-$ROOT/results}"
SAMPLE_MATRIX_DEFAULT="$DATASET_ROOT/jan99jac060sc.mtx"
if [[ ! -f "$SAMPLE_MATRIX_DEFAULT" ]]; then
  SAMPLE_MATRIX_DEFAULT="$(find -L "$DATASET_ROOT" -maxdepth 1 -type f -name '*.mtx' 2>/dev/null | sort | head -n 1)"
fi

SAMPLE_MATRIX="${SAMPLE_MATRIX:-$SAMPLE_MATRIX_DEFAULT}"
if [[ -n "$SAMPLE_MATRIX" ]]; then
  SAMPLE_MATRIX="$(readlink -f "$SAMPLE_MATRIX")"
fi
SAMPLE_NAME="$(basename "$SAMPLE_MATRIX" .mtx)"
FEATURE_DIM="${FEATURE_DIM:-128}"
SSPMM_VEC_LEN="${SSPMM_VEC_LEN:-8}"
PYTHON="${PYTHON:-python3}"
JOBS="${JOBS:-$(nproc)}"
STOP_ON_FAILURE="${STOP_ON_FAILURE:-0}"
RUN_METHODS="${RUN_METHODS:-AccSpMM,SSpMM,MPSpMM,libra}"
CLEAN_INTERMEDIATE="${CLEAN_INTERMEDIATE:-0}"

ACCSPMM_CSV_FOR_NORMALIZER=""
ACCSPMM_LOG_FOR_NORMALIZER=""
DTC_LOG_FOR_NORMALIZER=""
LIBRA_LOG_FOR_NORMALIZER=""
MPSPMM_LOG_FOR_NORMALIZER=""
MPSPMM_PREPROCESS_CSV_FOR_NORMALIZER=""
RODE_LOG_FOR_NORMALIZER=""
SSPMM_LOG_FOR_NORMALIZER=""

MPSPMM_PYTHON="${MPSPMM_PYTHON:-$PYTHON}"

if [[ -z "${NVCC:-}" ]]; then
  NVCC="$(spmm_find_nvcc)"
fi

if [[ -z "${CUDA_HOME_FOR_TORCH:-}" && -n "${NVCC:-}" ]]; then
  CUDA_HOME_FOR_TORCH="$(cd "$(dirname "$NVCC")/.." && pwd)"
fi

RUN_SAFE_SAMPLE="$(printf '%s' "$SAMPLE_NAME" | tr -c 'A-Za-z0-9_.-' '_')"
RUN_ID="$(date +%Y%m%d_%H%M%S_%N)_${RUN_SAFE_SAMPLE}_n${FEATURE_DIM}_pid$$"
SUMMARY_DIR="$RESULT_ROOT/run_spmm_once/$RUN_ID"
SUMMARY_TXT="$SUMMARY_DIR/summary.txt"
SUMMARY_CSV="$SUMMARY_DIR/results.csv"
CANONICAL_CSV="${CANONICAL_CSV:-$RESULT_ROOT/external_baseline_once_${SAMPLE_NAME}_n${FEATURE_DIM}.csv}"

mkdir -p "$SUMMARY_DIR"
printf 'method,status,elapsed_seconds,log\n' > "$SUMMARY_CSV"

section() {
  printf '\n========== %s ==========\n' "$1"
}

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "Missing required file: $path" >&2
    return 1
  fi
}

require_exe() {
  local cmd="$1"
  if [[ "$cmd" == */* ]]; then
    if [[ ! -x "$cmd" ]]; then
      echo "Missing required executable: $cmd" >&2
      return 1
    fi
  elif ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Missing required command: $cmd" >&2
    return 1
  fi
}

needs_rebuild() {
  local output="$1"
  shift
  if [[ "${FORCE_REBUILD:-0}" == "1" || ! -e "$output" ]]; then
    return 0
  fi
  local dep
  for dep in "$@"; do
    if [[ -e "$dep" && "$dep" -nt "$output" ]]; then
      return 0
    fi
  done
  return 1
}

cuda_arch_gencode() {
  echo "arch=compute_${CUDA_ARCH},code=sm_${CUDA_ARCH}"
}

print_test_info() {
  section "Test Data"
  "$PYTHON" - "$ROOT" "$SAMPLE_MATRIX" "$FEATURE_DIM" "$SSPMM_VEC_LEN" "$CUDA_ARCH" <<'PY'
import os
import sys
from pathlib import Path

workspace = Path(sys.argv[1])
matrix = Path(sys.argv[2])
feature_dim = sys.argv[3]
sspmm_vec_len = sys.argv[4]
cuda_arch = sys.argv[5]

banner = ""
rows = cols = nnz = "unknown"
field = symmetry = "unknown"
with matrix.open("r", encoding="utf-8", errors="replace") as fh:
    banner_parts = fh.readline().strip().split()
    banner = " ".join(banner_parts)
    if len(banner_parts) >= 5:
        field = banner_parts[3]
        symmetry = banner_parts[4]
    for line in fh:
        stripped = line.strip()
        if stripped and not stripped.startswith("%"):
            parts = stripped.split()
            rows, cols, nnz = parts[:3]
            break

stat = matrix.stat()
print(f"workspace={workspace}")
print(f"matrix={matrix}")
print(f"matrix_realpath={matrix.resolve()}")
print(f"matrix_file_bytes={stat.st_size}")
print(f"matrix_market_banner={banner}")
print(f"matrix_rows={rows}")
print(f"matrix_cols={cols}")
print(f"matrix_declared_nnz={nnz}")
print(f"matrix_field={field}")
print(f"matrix_symmetry={symmetry}")
print(f"feature_dim={feature_dim}")
print(f"sspmm_vec_len={sspmm_vec_len}")
print(f"cuda_arch=sm_{cuda_arch}")
PY
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/gpu=/'
  fi
  {
    echo "workspace=$ROOT"
    echo "matrix=$SAMPLE_MATRIX"
    echo "feature_dim=$FEATURE_DIM"
    echo "sspmm_vec_len=$SSPMM_VEC_LEN"
    echo "cuda_arch=sm_$CUDA_ARCH"
    echo "summary_dir=$SUMMARY_DIR"
  } > "$SUMMARY_TXT"
}

run_method() {
  local name="$1"
  local log="$2"
  shift 2

  section "$name"
  mkdir -p "$(dirname "$log")"

  local start end status elapsed
  start="$(date +%s)"
  set +e
  (set -euo pipefail; "$@") 2>&1 | tee "$log"
  status="${PIPESTATUS[0]}"
  set -e
  end="$(date +%s)"
  elapsed="$((end - start))"

  if [[ "$status" -eq 0 ]]; then
    echo "[$name] PASS elapsed=${elapsed}s log=$log"
    printf '%s,pass,%s,%s\n' "$name" "$elapsed" "$log" >> "$SUMMARY_CSV"
    printf '%s: PASS elapsed=%ss log=%s\n' "$name" "$elapsed" "$log" >> "$SUMMARY_TXT"
  else
    echo "[$name] FAIL status=$status elapsed=${elapsed}s log=$log" >&2
    printf '%s,fail,%s,%s\n' "$name" "$elapsed" "$log" >> "$SUMMARY_CSV"
    printf '%s: FAIL status=%s elapsed=%ss log=%s\n' "$name" "$status" "$elapsed" "$log" >> "$SUMMARY_TXT"
    if [[ "$STOP_ON_FAILURE" == "1" ]]; then
      return "$status"
    fi
  fi
}

snapshot_for_normalizer() {
  local src="$1"
  local name="$2"
  local dest="$SUMMARY_DIR/$name"
  if [[ -f "$src" ]]; then
    cp "$src" "$dest"
    printf '%s\n' "$dest"
  fi
}

should_run_method() {
  local name="$1"
  case ",$RUN_METHODS," in
    *",$name,"*) return 0 ;;
    *) return 1 ;;
  esac
}

run_accspmm() {
  require_file "$SAMPLE_MATRIX"
  require_exe "$NVCC"

  local acc_root="$BASELINE_ROOT/AccSpMM"
  local build_dir="$acc_root/.run_spmm_once/build/sm_${CUDA_ARCH}"
  local result_dir="$acc_root/.run_spmm_once/results"
  local bin="$build_dir/mma_tf32"
  local src="$acc_root/src/mma_tf32.cu"
  local csv="$acc_root/result.csv"
  mkdir -p "$build_dir" "$result_dir"

  echo "matrix=$SAMPLE_MATRIX"
  echo "feature_dim=$FEATURE_DIM"
  echo "build_dir=$build_dir"
  echo "result_csv=$csv"

  if needs_rebuild "$bin" "$src"; then
    "$NVCC" -std=c++17 -O3 \
      -I "$acc_root/include" \
      -DACCSPMM_SOURCE_DIR="\"$acc_root\"" \
      "$src" \
      -Xcompiler -fopenmp-simd \
      -gencode "$(cuda_arch_gencode)" \
      -lcudart \
      -o "$bin"
  else
    echo "reuse_bin=$bin"
  fi

  rm -f "$csv"
  ACCSPMM_RESULT_CSV="$csv" "$bin" "$SAMPLE_MATRIX" "$FEATURE_DIM"
  test -s "$csv"
  echo "AccSpMM result:"
  cat "$csv"
}

run_sspmm() {
  require_file "$SAMPLE_MATRIX"
  require_exe "$NVCC"
  require_exe "$PYTHON"

  local sspmm_root="$BASELINE_ROOT/SSpMM"
  local base="$sspmm_root/.run_spmm_once"
  local build_dir="$base/build/sm_${CUDA_ARCH}"
  local work_dir="$base/work"
  local data_dir="$base/benchmark/dlmc-v${SSPMM_VEC_LEN}/minimal"
  local result_dir="$base/results"
  local smtx="$data_dir/${SAMPLE_NAME}.smtx"
  local paths="$work_dir/paths.txt"
  local bin="$build_dir/sspmm_test"
  local test_src="$sspmm_root/SSpMM/sspmm_test.cpp"
  local kernel_src="$sspmm_root/SSpMM/src/sspmm.cu"
  mkdir -p "$build_dir" "$work_dir" "$data_dir" "$result_dir"

  "$PYTHON" - "$SAMPLE_MATRIX" "$smtx" "$SSPMM_VEC_LEN" <<'PY'
import math
import sys
from pathlib import Path

matrix = Path(sys.argv[1])
output = Path(sys.argv[2])
vec_len = int(sys.argv[3])

with matrix.open("r", encoding="utf-8", errors="replace") as fh:
    banner = fh.readline().strip().split()
    if len(banner) < 5 or banner[0] != "%%MatrixMarket":
        raise ValueError(f"{matrix} is not a MatrixMarket file")
    if banner[1].lower() != "matrix" or banner[2].lower() != "coordinate":
        raise ValueError("only coordinate MatrixMarket files are supported")
    field = banner[3].lower()
    symmetry = banner[4].lower()
    if field == "complex":
        raise ValueError("complex MatrixMarket files are not supported")

    for line in fh:
        if not line.startswith("%"):
            rows, cols, _ = (int(x) for x in line.split()[:3])
            break
    else:
        raise ValueError("missing MatrixMarket size line")

    entries = {}
    for line in fh:
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        parts = stripped.split()
        row = int(parts[0]) - 1
        col = int(parts[1]) - 1
        value = 1.0 if field == "pattern" or len(parts) < 3 else float(parts[2])
        if row < 0 or col < 0:
            raise ValueError("MatrixMarket indices must be 1-based")
        entries[(row, col)] = entries.get((row, col), 0.0) + value
        if symmetry in {"symmetric", "hermitian"} and row != col:
            entries[(col, row)] = entries.get((col, row), 0.0) + value

vector_rows = math.ceil(rows / vec_len)
grouped = [dict() for _ in range(vector_rows)]
for (row, col), value in entries.items():
    if row >= rows or col >= cols:
        raise ValueError(f"entry out of range: row={row + 1}, col={col + 1}")
    vector_row = row // vec_len
    local_row = row % vec_len
    values = grouped[vector_row].setdefault(col, [0.0] * vec_len)
    values[local_row] += value

row_offsets = [0]
col_indices = []
value_payload = []
for cols_for_vector in grouped:
    for col in sorted(cols_for_vector):
        col_indices.append(col)
        value_payload.extend(cols_for_vector[col])
    row_offsets.append(len(col_indices))

output.parent.mkdir(parents=True, exist_ok=True)
with output.open("w", encoding="utf-8") as fh:
    fh.write(f"{vector_rows}, {cols}, {len(col_indices)}\n")
    fh.write(" ".join(str(x) for x in row_offsets))
    fh.write("\n")
    fh.write(" ".join(str(x) for x in col_indices))
    fh.write("\n")
    fh.write(" ".join(f"{x:.9g}" for x in value_payload))
    fh.write("\n")

print(
    f"wrote {output} from {matrix} ({rows}x{cols}, vec_len={vec_len}, "
    f"vector_nnz={len(col_indices)}, value_payload={len(value_payload)})"
)
PY
  printf 'minimal/%s.smtx\n' "$SAMPLE_NAME" > "$paths"

  echo "matrix=$SAMPLE_MATRIX"
  echo "smtx=$smtx"
  echo "feature_dim=$FEATURE_DIM"
  echo "vec_len=$SSPMM_VEC_LEN"
  echo "build_dir=$build_dir"

  if needs_rebuild "$build_dir/sspmm_test.o" "$test_src"; then
    "$NVCC" -std=c++11 -lineinfo -lcublas -lcusparse --ptxas-options=-v \
      -Xcompiler -pthread \
      -I "$sspmm_root/SSpMM/include" \
      -x c++ -c "$test_src" \
      -gencode "$(cuda_arch_gencode)" \
      -o "$build_dir/sspmm_test.o"
  else
    echo "reuse_obj=$build_dir/sspmm_test.o"
  fi
  if needs_rebuild "$build_dir/sspmm.o" "$kernel_src"; then
    "$NVCC" -std=c++11 -lineinfo -lcublas -lcusparse --ptxas-options=-v \
      -I "$sspmm_root/SSpMM/include" \
      -x cu -c "$kernel_src" \
      -gencode "$(cuda_arch_gencode)" \
      -o "$build_dir/sspmm.o"
  else
    echo "reuse_obj=$build_dir/sspmm.o"
  fi
  if needs_rebuild "$bin" "$build_dir/sspmm_test.o" "$build_dir/sspmm.o"; then
    "$NVCC" -std=c++11 -lineinfo -lcublas -lcusparse --ptxas-options=-v \
      -Xcompiler -pthread \
      "$build_dir/sspmm_test.o" "$build_dir/sspmm.o" \
      -gencode "$(cuda_arch_gencode)" \
      -o "$bin"
  else
    echo "reuse_bin=$bin"
  fi

  (
    cd "$work_dir"
    echo "sspmm_output_type=fp32"
    SSPMM_INTERMEDIATE_DIR="$base/benchmark" \
      "$bin" "$paths" "$FEATURE_DIM" "$SSPMM_VEC_LEN" 1 0 1 0 0 0 "sm_${CUDA_ARCH}"
  )
}

run_mpspmm() {
  require_file "$SAMPLE_MATRIX"
  require_exe "$NVCC"

  if [[ "$FEATURE_DIM" != "32" && "$FEATURE_DIM" != "128" ]]; then
    echo "MPSpMM runner supports FEATURE_DIM=32 or 128; got FEATURE_DIM=$FEATURE_DIM" >&2
    return 1
  fi

  local mpspmm_root="$BASELINE_ROOT/MP-SpMM"
  if [[ ! -d "$mpspmm_root" ]]; then
    mpspmm_root="$BASELINE_ROOT/mpspmm"
  fi
  local preprocess_src="$mpspmm_root/preprocessing"
  local spmm_src="$mpspmm_root/SpMM"
  local base="$mpspmm_root/.run_spmm_once"
  local build_dir="$base/build/sm_${CUDA_ARCH}"
  local run_preprocess_dir="$base/mpspmm/preprocessing"
  local data_root="$base/data_root"
  local result_dir="$base/result/time_and_tb_num"
  local preprocess_bin="$build_dir/preprocess_iterative_cuda"
  local spmm_bin="$build_dir/spmm"
  local check_bin="$build_dir/spmm_check"
  local preprocess_main="$preprocess_src/impl-iterative-2-4.cu"
  local spmm_main="$spmm_src/spmm_sp_new.cu"
  local spmm_reader="$spmm_src/data_reader.cpp"
  local spmm_kernel="$spmm_src/kernels.cu"
  local check_main="$spmm_src/spmm_sp_check.cu"
  local check_reader="$spmm_src/data_reader.cpp"
  local check_kernel="$spmm_src/kernels.cu"
  local preprocess_csv="$result_dir/time_iter-2-4-cuda.csv"
  local data_bin="$data_root/dataset_mp_processed/2-4-cu/1.Iterative-matching/${SAMPLE_NAME}_data.bin"

  mkdir -p "$build_dir" "$run_preprocess_dir" "$data_root/dataset" "$result_dir"
  ln -sfn "$SAMPLE_MATRIX" "$data_root/dataset/${SAMPLE_NAME}.mtx"
  echo "matrix=$SAMPLE_MATRIX"
  echo "feature_dim=$FEATURE_DIM"
  echo "data_root=$data_root"
  echo "preprocessed_bin=$data_bin"
  echo "preprocess_result_csv=$preprocess_csv"

  rm -f "$preprocess_csv"
  if needs_rebuild "$preprocess_bin" "$preprocess_main"; then
    "$NVCC" -std=c++17 -O3 \
      -diag-suppress 1650 -diag-suppress 2464 -diag-suppress 550 \
      -gencode "$(cuda_arch_gencode)" \
      "$preprocess_main" \
      -I "$preprocess_src" \
      -I "$preprocess_src/libmmio" \
      -o "$preprocess_bin"
  else
    echo "reuse_bin=$preprocess_bin"
  fi

  (
    cd "$run_preprocess_dir"
    MP_SPMM_DATASET_ROOT="$data_root" \
      MP_SPMM_INTERMEDIATE_DIR="$data_root" \
      MP_SPMM_RESULT_ROOT="$base/result" \
      "$preprocess_bin" "$SAMPLE_NAME"
  )
  test -s "$data_bin"

  if needs_rebuild "$spmm_bin" "$spmm_main" "$spmm_reader" "$spmm_kernel"; then
    "$NVCC" -std=c++17 -O3 \
      -gencode "$(cuda_arch_gencode)" \
      "$spmm_main" "$spmm_reader" \
      --use_fast_math -Xptxas "-v -dlcm=ca" \
      -o "$spmm_bin"
  else
    echo "reuse_bin=$spmm_bin"
  fi
  echo "MPSpMM result format: padded_M,K,nnz,elapsed_ms,gflops"
  "$spmm_bin" "$data_bin" "$FEATURE_DIM"
  if [[ -f "$check_main" ]]; then
    if needs_rebuild "$check_bin" "$check_main" "$check_reader" "$check_kernel"; then
      "$NVCC" -std=c++11 -O3 \
        -gencode "$(cuda_arch_gencode)" \
        "$check_main" "$check_reader" \
        --use_fast_math -Xptxas "-v -dlcm=ca" \
        -o "$check_bin"
    else
      echo "reuse_bin=$check_bin"
    fi
    "$check_bin" "$data_bin" "$SAMPLE_MATRIX" "$FEATURE_DIM"
  else
    echo "MPSpMM correctness_check=skipped reason=spmm_sp_check.cu not present after baseline migration"
  fi
}

run_dtcspmm() {
  require_file "$SAMPLE_MATRIX"
  require_exe "$MPSPMM_PYTHON"

  if [[ "$FEATURE_DIM" != "32" && "$FEATURE_DIM" != "128" ]]; then
    echo "DTC-SpMM runner supports FEATURE_DIM=32 or 128; got FEATURE_DIM=$FEATURE_DIM" >&2
    return 1
  fi

  local dtc_root="$BASELINE_ROOT/DTC-SpMM"
  local base="$dtc_root/.run_spmm_once"
  local build_dir="$base/build"
  local intermediate_dir="$base/intermediate"
  local npz_dir="$intermediate_dir/dataset_npz/$SAMPLE_NAME"
  local npz_path="$npz_dir/$SAMPLE_NAME.npz"
  mkdir -p "$build_dir" "$npz_dir" "$dtc_root/result"

  export CUDA_HOME="$CUDA_HOME_FOR_TORCH"
  export PATH="$CUDA_HOME/bin:$PATH"
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$TORCH_CUDA_ARCH_LIST_DEFAULT}"
  export MAX_JOBS="${MAX_JOBS:-$JOBS}"
  export TORCH_EXTENSIONS_DIR="$build_dir/torch_extensions"
  export PYTHONFAULTHANDLER=1

  local torch_lib
  torch_lib="$("$MPSPMM_PYTHON" - <<'PY'
import os
import torch
print(os.path.join(os.path.dirname(torch.__file__), "lib"))
PY
)"
  export LD_LIBRARY_PATH="$torch_lib:${LD_LIBRARY_PATH:-}"

  echo "matrix=$SAMPLE_MATRIX"
  echo "feature_dim=$FEATURE_DIM"
  echo "python=$MPSPMM_PYTHON"
  echo "CUDA_HOME=$CUDA_HOME"
  echo "CUDA_ARCH=sm_$CUDA_ARCH"
  echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
  echo "TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR"
  echo "dtc_npz=$npz_path"

  (
    cd "$dtc_root"
    "$MPSPMM_PYTHON" setup.py build_ext --inplace
  )
  "$MPSPMM_PYTHON" "$dtc_root/mtx_to_npz.py" "$SAMPLE_MATRIX" "$npz_path"

  (
    cd "$dtc_root"
    DTC_SPMM_INTERMEDIATE_DIR="$intermediate_dir" "$MPSPMM_PYTHON" -u - \
      --dataset-name "$SAMPLE_NAME" \
      --feature-dim "$FEATURE_DIM" <<'PY'
from __future__ import annotations

import argparse
import os
import time

import torch

import DTCSpMM
from dataset import DTC_dataset

BLK_H = 16
BLK_W = 8


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--feature-dim", required=True, type=int)
    args = parser.parse_args()

    intermediate = os.environ["DTC_SPMM_INTERMEDIATE_DIR"]
    path = os.path.join(intermediate, "dataset_npz", args.dataset_name, args.dataset_name + ".npz")
    matrix = DTC_dataset(path)
    num_rows = matrix.num_nodes
    num_cols = matrix.num_nodes_dst
    num_nnz = matrix.num_edges

    max_block = max(int(num_nnz / max(num_rows, 1)), 1)
    dynamic_shared_size = (2 * max_block + 1) * 4
    print(f"dynamic_shared_size={dynamic_shared_size}", flush=True)
    if dynamic_shared_size > 131072:
        raise RuntimeError(f"DTC-SpMM dynamic shared memory too large: {dynamic_shared_size}")

    num_row_windows = (num_rows + BLK_H - 1) // BLK_H
    edge_to_column = torch.zeros(num_nnz, dtype=torch.int32, device="cuda")
    edge_to_row = torch.zeros(num_nnz, dtype=torch.int32, device="cuda")
    block_partition = torch.zeros(num_row_windows, dtype=torch.int32, device="cuda")
    column_index = matrix.column_index.to(device="cuda", dtype=torch.int32)
    row_pointers = matrix.row_pointers.to(device="cuda", dtype=torch.int32)

    torch.cuda.synchronize()
    start = time.perf_counter()
    row_window_offset, tcblock_rowid, tcblocktile_id, tcblock_offset, sparse_atox_index, block_count = DTCSpMM.preprocess_gpu(
        column_index, row_pointers, num_rows, BLK_H, BLK_W, block_partition, edge_to_column, edge_to_row
    )
    torch.cuda.synchronize()
    preprocess_ms = (time.perf_counter() - start) * 1000.0

    x = torch.ones((num_cols, args.feature_dim), dtype=torch.float32, device="cuda")
    exeplan = "float4_split" if args.feature_dim == 128 else "float4_nonsplit"
    output, elapsed = DTCSpMM.run_DTCSpMM(
        x, row_window_offset, tcblocktile_id, tcblock_offset, sparse_atox_index, num_rows, num_nnz, exeplan
    )
    torch.cuda.synchronize()
    kernel_ms = float(elapsed.item())
    gflops = (2.0 * num_nnz * args.feature_dim) / (kernel_ms * 1.0e6) if kernel_ms > 0 else 0.0
    print(f"DTCSpMM block_count={int(block_count)} exeplan={exeplan}", flush=True)
    print(f"DTCSpMM preprocess_time_ms={preprocess_ms:.6f}", flush=True)
    print("DTCSpMM result format: M,K,nnz,kernel_ms,gflops", flush=True)
    print(f"{num_rows},{num_cols},{num_nnz},{kernel_ms:.6f},{gflops:.6f}", flush=True)
    return 0


raise SystemExit(main())
PY
  )
}

run_rode() {
  require_file "$SAMPLE_MATRIX"
  require_exe "$NVCC"

  if [[ "$FEATURE_DIM" != "32" && "$FEATURE_DIM" != "128" ]]; then
    echo "RoDe runner supports FEATURE_DIM=32 or 128; got FEATURE_DIM=$FEATURE_DIM" >&2
    return 1
  fi

  local rode_root="$BASELINE_ROOT/RoDe"
  local build_dir="$rode_root/.run_spmm_once/build/sm_${CUDA_ARCH}"
  local bin="$build_dir/rode_spmm_once"
  local driver_src="$rode_root/rode_spmm_once.cu"
  local kernel_src="$rode_root/RoDeSpmm.cu"
  mkdir -p "$build_dir" "$rode_root/.run_spmm_once/results"

  echo "matrix=$SAMPLE_MATRIX"
  echo "feature_dim=$FEATURE_DIM"
  echo "build_dir=$build_dir"

  if needs_rebuild "$bin" "$driver_src" "$kernel_src" "$rode_root/RoDeSpmm.h"; then
    "$NVCC" -std=c++17 -O3 \
      -I "$rode_root" \
      -I "$BASELINE_ROOT/utils" \
      "$driver_src" "$kernel_src" \
      -gencode "$(cuda_arch_gencode)" \
      -lcudart \
      -o "$bin"
  else
    echo "reuse_bin=$bin"
  fi

  "$bin" "$SAMPLE_MATRIX" "$FEATURE_DIM"
}

write_canonical_results() {
  local normalizer="$ROOT/scripts/normalize_external_baseline_once.py"
  if [[ ! -f "$normalizer" ]]; then
    echo "canonical_normalizer_missing=$normalizer"
    return 0
  fi

  mkdir -p "$(dirname "$CANONICAL_CSV")"
  local normalizer_args=(
    "$PYTHON" "$normalizer"
    --matrix "$SAMPLE_MATRIX" \
    --feature-dim "$FEATURE_DIM" \
    --output "$CANONICAL_CSV" \
    --source "run_spmm_once"
  )
  [[ -n "$ACCSPMM_CSV_FOR_NORMALIZER" ]] && normalizer_args+=(--accspmm-csv "$ACCSPMM_CSV_FOR_NORMALIZER")
  [[ -n "$ACCSPMM_LOG_FOR_NORMALIZER" ]] && normalizer_args+=(--accspmm-log "$ACCSPMM_LOG_FOR_NORMALIZER")
  [[ -n "$MPSPMM_LOG_FOR_NORMALIZER" ]] && normalizer_args+=(--mpspmm-log "$MPSPMM_LOG_FOR_NORMALIZER")
  [[ -n "$MPSPMM_PREPROCESS_CSV_FOR_NORMALIZER" ]] && normalizer_args+=(--mpspmm-preprocess-csv "$MPSPMM_PREPROCESS_CSV_FOR_NORMALIZER")
  [[ -n "$LIBRA_LOG_FOR_NORMALIZER" ]] && normalizer_args+=(--libra-log "$LIBRA_LOG_FOR_NORMALIZER")
  [[ -n "$SSPMM_LOG_FOR_NORMALIZER" ]] && normalizer_args+=(--sspmm-log "$SSPMM_LOG_FOR_NORMALIZER")
  [[ -n "$DTC_LOG_FOR_NORMALIZER" ]] && normalizer_args+=(--dtc-log "$DTC_LOG_FOR_NORMALIZER")
  [[ -n "$RODE_LOG_FOR_NORMALIZER" ]] && normalizer_args+=(--rode-log "$RODE_LOG_FOR_NORMALIZER")

  "${normalizer_args[@]}"

  echo "canonical_csv=$CANONICAL_CSV"
  printf 'canonical_csv=%s\n' "$CANONICAL_CSV" >> "$SUMMARY_TXT"
}

cleanup_intermediate_files() {
  if [[ "$CLEAN_INTERMEDIATE" != "1" ]]; then
    return 0
  fi
  local mpspmm_root="$BASELINE_ROOT/MP-SpMM"
  if [[ ! -d "$mpspmm_root" ]]; then
    mpspmm_root="$BASELINE_ROOT/mpspmm"
  fi
  rm -f "$BASELINE_ROOT/SSpMM/.run_spmm_once/benchmark/dlmc-v${SSPMM_VEC_LEN}/minimal/${SAMPLE_NAME}.smtx"
  rm -f "$mpspmm_root/.run_spmm_once/data_root/dataset/${SAMPLE_NAME}.mtx"
  rm -f "$mpspmm_root/.run_spmm_once/data_root/dataset_mp_processed/2-4-cu/1.Iterative-matching/${SAMPLE_NAME}_data.bin"
  rm -rf "$BASELINE_ROOT/DTC-SpMM/.run_spmm_once/intermediate/dataset_npz/$SAMPLE_NAME"
  echo "cleanup_intermediate=done sample=$SAMPLE_NAME"
}

run_libra() {
  require_file "$SAMPLE_MATRIX"
  require_exe "$MPSPMM_PYTHON"

  local base="$BASELINE_ROOT/libra/.run_spmm_once"
  local build_dir="$base/build"
  local result_dir="$base/results"
  mkdir -p "$build_dir" "$result_dir"

  export CUDA_HOME="$CUDA_HOME_FOR_TORCH"
  export PATH="$CUDA_HOME/bin:$PATH"
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$TORCH_CUDA_ARCH_LIST_DEFAULT}"
  export MAX_JOBS="${MAX_JOBS:-$JOBS}"
  export TORCH_EXTENSIONS_DIR="$build_dir/torch_extensions"
  export PYTHONFAULTHANDLER=1

  local torch_lib
  torch_lib="$("$MPSPMM_PYTHON" - <<'PY'
import os
import torch
print(os.path.join(os.path.dirname(torch.__file__), "lib"))
PY
)"
  export LD_LIBRARY_PATH="$torch_lib:${LD_LIBRARY_PATH:-}"

  echo "matrix=$SAMPLE_MATRIX"
  echo "feature_dim=$FEATURE_DIM"
  echo "python=$MPSPMM_PYTHON"
  echo "CUDA_HOME=$CUDA_HOME"
  echo "CUDA_ARCH=sm_$CUDA_ARCH"
  echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
  echo "TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR"

  "$MPSPMM_PYTHON" -u - \
    --matrix "$SAMPLE_MATRIX" \
    --feature-dim "$FEATURE_DIM" \
    --baseline-root "$BASELINE_ROOT" <<'PY'
from __future__ import annotations

import argparse
import faulthandler
import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.cpp_extension import load

faulthandler.enable()


def read_matrix_market(path: Path) -> sp.csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        banner = fh.readline().strip().split()
        if len(banner) < 5 or banner[0] != "%%MatrixMarket":
            raise ValueError(f"{path} is not a MatrixMarket file")
        if banner[1].lower() != "matrix" or banner[2].lower() != "coordinate":
            raise ValueError("only coordinate MatrixMarket files are supported")
        field = banner[3].lower()
        symmetry = banner[4].lower()
        if field == "complex":
            raise ValueError("complex MatrixMarket files are not supported")

        for line in fh:
            if not line.startswith("%"):
                n_rows, n_cols, _ = (int(x) for x in line.split()[:3])
                break
        else:
            raise ValueError("missing MatrixMarket size line")

        if n_rows != n_cols:
            raise ValueError("Libra runner expects a square matrix")

        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("%"):
                continue
            parts = stripped.split()
            row = int(parts[0]) - 1
            col = int(parts[1]) - 1
            value = 1.0 if field == "pattern" or len(parts) < 3 else float(parts[2])
            rows.append(row)
            cols.append(col)
            data.append(value)
            if symmetry in {"symmetric", "hermitian"} and row != col:
                rows.append(col)
                cols.append(row)
                data.append(value)

    matrix = sp.coo_matrix((data, (rows, cols)), shape=(n_rows, n_cols)).tocsr()
    matrix.sum_duplicates()
    return matrix


def build_extensions(baseline_root: Path):
    block_src = baseline_root / "libra/Libra-source/Block/block.cpp"
    spmm_cpp = baseline_root / "libra/Libra-source/SpMM/mGCN.cpp"
    spmm_cu = baseline_root / "libra/Libra-source/SpMM/mGCNkernel.cu"

    print("building/loading Libra5Block_run_spmm_once", flush=True)
    block = load(
        name="Libra5Block_run_spmm_once",
        sources=[str(block_src)],
        extra_cflags=["-O3", "-fopenmp", "-mcx16"],
        extra_ldflags=["-fopenmp"],
        verbose=False,
    )
    print("building/loading Libra6SpMM_run_spmm_once", flush=True)
    spmm_ext = load(
        name="Libra6SpMM_run_spmm_once",
        sources=[str(spmm_cu), str(spmm_cpp)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )
    return block, spmm_ext


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--feature-dim", required=True, type=int)
    parser.add_argument("--baseline-root", required=True, type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("torch CUDA is not available")

    print(f"torch={torch.__version__} cuda={torch.version.cuda}", flush=True)
    block, spmm_ext = build_extensions(args.baseline_root)
    print("reading matrix", flush=True)
    csr = read_matrix_market(args.matrix)

    padded_dim = csr.shape[0]
    if padded_dim % 16:
        padded_dim += 16 - padded_dim % 16
    if padded_dim != csr.shape[0]:
        csr = sp.vstack([csr, sp.csr_matrix((padded_dim - csr.shape[0], csr.shape[1]))], format="csr")
    if padded_dim != csr.shape[1]:
        csr = sp.hstack([csr, sp.csr_matrix((csr.shape[0], padded_dim - csr.shape[1]))], format="csr")

    print(f"matrix parsed rows={csr.shape[0]} cols={csr.shape[1]} nnz={csr.nnz}", flush=True)
    row = torch.tensor(csr.indptr.astype(np.int32), dtype=torch.int32)
    col = torch.tensor(csr.indices.astype(np.int32), dtype=torch.int32)
    values = torch.tensor(csr.data.astype(np.float32), dtype=torch.float32)

    print("running Libra5Block.block_csr_cuda_v2", flush=True)
    (
        c_row_offset,
        c_row,
        c_atomic,
        c_col,
        c_value,
        c_row_offset_short,
        c_row_short,
        c_atomic_short,
        c_col_short,
        c_value_short,
    ) = block.block_csr_cuda_v2(row, col, values, 4, 2)

    # The Libra CUDA-v2 kernel writes output in 128-column tiles. Running it
    # with a narrower feature dimension can corrupt neighboring rows, so keep
    # the core extension unchanged and pad only the wrapper-visible RHS width.
    internal_feature_dim = max(128, ((args.feature_dim + 127) // 128) * 128)
    if internal_feature_dim != args.feature_dim:
        print(
            f"libra internal_feature_dim={internal_feature_dim} "
            f"requested_feature_dim={args.feature_dim}",
            flush=True,
        )
    rhs = torch.ones((csr.shape[1], internal_feature_dim), dtype=torch.float32)
    print("running Libra6SpMM.forward_tf32_cuda_v2", flush=True)
    result, elapsed_ms = spmm_ext.forward_tf32_cuda_v2(
        c_row_offset,
        c_row,
        c_atomic,
        c_col,
        c_value,
        c_row_offset_short,
        c_row_short,
        c_atomic_short,
        c_col_short,
        c_value_short,
        rhs,
        4,
        rhs.size(1),
        csr.shape[0],
        csr.shape[1],
        1,
        c_atomic.shape[0],
        c_atomic_short.shape[0],
        False,
    )

    print("checking result", flush=True)
    expected = csr.astype(np.float32).dot(
        np.ones((csr.shape[1], args.feature_dim), dtype=np.float32)
    )
    got = result.numpy()[:, : args.feature_dim]
    abs_error = np.abs(got - expected)
    row_abs_sum = np.asarray(np.abs(csr.astype(np.float32)).sum(axis=1)).reshape((-1, 1))
    allowed = np.maximum(1e-3, np.maximum(1e-2 * np.abs(expected), 1e-2 * row_abs_sum))
    mismatches = int(np.count_nonzero(abs_error > allowed))
    max_abs = float(np.max(abs_error)) if abs_error.size else 0.0
    max_allowed = float(np.max(allowed)) if allowed.size else 1e-3
    print(
        f"matrix={args.matrix.name} rows={csr.shape[0]} nnz={csr.nnz} "
        f"feature_dim={args.feature_dim}"
    )
    print(
        f"elapsed_ms={float(elapsed_ms):.6f} max_abs_error={max_abs:.6f} "
        f"max_allowed_abs={max_allowed:.6f} mismatches={mismatches}"
    )
    if mismatches:
        raise AssertionError(
            f"Libra result mismatch: max_abs_error={max_abs} max_allowed_abs={max_allowed} "
            f"mismatches={mismatches}"
        )
    print("PASS")
    return 0


raise SystemExit(main())
PY
}

main() {
  require_file "$SAMPLE_MATRIX"
  rm -f \
    "$BASELINE_ROOT/RoDe/.run_spmm_once/results/run.log" \
    "$BASELINE_ROOT/DTC-SpMM/.run_spmm_once/results/run.log" \
    "$BASELINE_ROOT/AccSpMM/.run_spmm_once/results/run.log" \
    "$BASELINE_ROOT/SSpMM/.run_spmm_once/results/run.log" \
    "$BASELINE_ROOT/MP-SpMM/.run_spmm_once/results/run.log" \
    "$BASELINE_ROOT/mpspmm/.run_spmm_once/results/run.log" \
    "$BASELINE_ROOT/libra/.run_spmm_once/results/run.log"
  print_test_info

  if should_run_method "RoDe"; then
    local rode_log="$SUMMARY_DIR/RoDe.log"
    run_method "RoDe" "$rode_log" run_rode
    RODE_LOG_FOR_NORMALIZER="$rode_log"
  fi
  if should_run_method "DTC-SpMM"; then
    local dtc_log="$SUMMARY_DIR/DTC-SpMM.log"
    run_method "DTC-SpMM" "$dtc_log" run_dtcspmm
    DTC_LOG_FOR_NORMALIZER="$dtc_log"
  fi
  if should_run_method "AccSpMM"; then
    local accspmm_log="$SUMMARY_DIR/AccSpMM.log"
    run_method "AccSpMM" "$accspmm_log" run_accspmm
    ACCSPMM_LOG_FOR_NORMALIZER="$accspmm_log"
    ACCSPMM_CSV_FOR_NORMALIZER="$(snapshot_for_normalizer "$BASELINE_ROOT/AccSpMM/result.csv" "AccSpMM_result.csv")"
  fi
  if should_run_method "SSpMM"; then
    local sspmm_log="$SUMMARY_DIR/SSpMM.log"
    run_method "SSpMM" "$sspmm_log" run_sspmm
    SSPMM_LOG_FOR_NORMALIZER="$sspmm_log"
  fi
  if should_run_method "MPSpMM"; then
    local mpspmm_log_root="$BASELINE_ROOT/MP-SpMM"
    if [[ ! -d "$mpspmm_log_root" ]]; then
      mpspmm_log_root="$BASELINE_ROOT/mpspmm"
    fi
    local mpspmm_log="$SUMMARY_DIR/MPSpMM.log"
    run_method "MPSpMM" "$mpspmm_log" run_mpspmm
    MPSPMM_LOG_FOR_NORMALIZER="$mpspmm_log"
    MPSPMM_PREPROCESS_CSV_FOR_NORMALIZER="$(snapshot_for_normalizer "$mpspmm_log_root/.run_spmm_once/result/time_and_tb_num/time_iter-2-4-cuda.csv" "MPSpMM_preprocess.csv")"
  fi
  if should_run_method "libra"; then
    local libra_log="$SUMMARY_DIR/libra.log"
    run_method "libra" "$libra_log" run_libra
    LIBRA_LOG_FOR_NORMALIZER="$libra_log"
  fi
  write_canonical_results
  cleanup_intermediate_files

  section "Summary"
  cat "$SUMMARY_CSV"
  echo "summary_text=$SUMMARY_TXT"
  echo "summary_csv=$SUMMARY_CSV"
}

main "$@"
