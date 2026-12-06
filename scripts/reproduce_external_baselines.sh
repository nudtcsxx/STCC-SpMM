#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BASELINE_ROOT="${BASELINE_ROOT:-$ROOT/baseline}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
RESULT_DIR="${RESULT_DIR:-$ROOT/results}"
source "$ROOT/scripts/cuda_profiles.sh"
spmm_apply_cuda_profile "${SPMM_GPU_PROFILE:-${GPU_PROFILE:-auto}}"
DTC_TORCH_ARCH_DEFAULT="$(spmm_arch_to_torch "$CUDA_ARCH")"
JOBS="${JOBS:-$(nproc)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CSV="$RESULT_DIR/external_baseline_reproduction.csv"
LOG_DIR="$RESULT_DIR/external_baseline_logs"
EXTERNAL_BUILD_DIR="$BUILD_DIR/external_baselines"
MP_SAME_CSV="$RESULT_DIR/same_matrix_mpspmm.csv"
RODE_SAME_CSV="$RESULT_DIR/same_matrix_rode_sputnik.csv"
DTC_SAME_CSV="$RESULT_DIR/same_matrix_dtc.csv"
ACC_SAME_CSV="$RESULT_DIR/same_matrix_accspmm.csv"
LIBRA_SAME_CSV="$RESULT_DIR/same_matrix_libra.csv"
LIBRA_ATTEMPTS_CSV="$RESULT_DIR/same_matrix_libra_attempts.csv"
MP_DATASET_ROOT="$EXTERNAL_BUILD_DIR/mp_same_matrix_dataset"

mkdir -p "$RESULT_DIR" "$LOG_DIR" "$EXTERNAL_BUILD_DIR"

CMAKE_ARGS=(
  -S "$ROOT"
  -B "$BUILD_DIR"
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
)
if [[ -n "${STCC_SSPMM_ROOT:-}" ]]; then
  CMAKE_ARGS+=(-DSTCC_SSPMM_ROOT="$STCC_SSPMM_ROOT")
fi
cmake "${CMAKE_ARGS[@]}" > "$LOG_DIR/STCC_cmake.log" 2>&1
cmake --build "$BUILD_DIR" -j "$JOBS" > "$LOG_DIR/STCC_build.log" 2>&1

echo "baseline,scope,status,artifact,notes" > "$CSV"

record() {
  local baseline="$1"
  local scope="$2"
  local status="$3"
  local artifact="$4"
  local notes="$5"
  "$PYTHON_BIN" - "$CSV" "$baseline" "$scope" "$status" "$artifact" "$notes" <<'PY'
import csv
import sys
from pathlib import Path

csv_path = Path(sys.argv[1])
with csv_path.open("a", newline="") as handle:
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow(sys.argv[2:7])
PY
}

run_STCC_baseline() {
  local toy="$1"
  local n="$2"
  local out="$RESULT_DIR/same_matrix_${toy}_n${n}.csv"
  "$BUILD_DIR/STCC_benchmark" --toy "$toy" --n "$n" --repeat 5 --csv "$out" \
    > "$LOG_DIR/STCC_${toy}_n${n}.log" 2>&1
  record "STCC+cuSPARSE" "${toy}:N=${n}" "ok" "$out" "same toy matrix harness; includes cpu_reference,cusparse_spmm,dual_bittcf_cuda_fallback"
}

run_STCC_baseline irregular 32
run_STCC_baseline powerlaw 128
run_STCC_baseline sptc 32
run_STCC_baseline sptc 128

write_mp_toy_dataset() {
  "$PYTHON_BIN" - "$MP_DATASET_ROOT" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])

def write_matrix(name, rows, cols, entries):
    matrix_dir = root / "dataset" / name
    matrix_dir.mkdir(parents=True, exist_ok=True)
    with (matrix_dir / f"{name}.mtx").open("w") as handle:
        handle.write("%%MatrixMarket matrix coordinate real general\n")
        handle.write(f"{rows} {cols} {len(entries)}\n")
        for row, col, value in entries:
            handle.write(f"{row + 1} {col + 1} {value:.9g}\n")

write_matrix(
    "toy_irregular",
    5,
    10,
    [
        (0, 0, 1.0), (0, 3, -2.0), (1, 2, 0.5), (1, 9, 1.0),
        (2, 4, 3.0), (3, 1, 1.5), (3, 5, -1.0), (3, 7, 2.0),
        (4, 8, 1.0),
    ],
)

write_matrix(
    "toy_powerlaw",
    6,
    12,
    [
        (0, 0, 1.0), (0, 1, 2.0), (0, 2, 3.0), (0, 5, 1.0),
        (0, 8, 2.0), (0, 11, 1.0), (1, 3, 1.0), (2, 4, 1.0),
        (3, 0, 1.0), (3, 7, 2.0), (4, 9, 1.0), (5, 10, 1.0),
    ],
)

sptc_entries = []
for row in range(16):
    for group in range(4):
        col_base = group * 4
        sptc_entries.append((row, col_base + ((row + group) % 4), 1.0))
        sptc_entries.append((row, col_base + ((row + group + 2) % 4), -0.5))
write_matrix("toy_sptc", 16, 16, sptc_entries)
PY
}

write_dtc_npz_dataset() {
  "$PYTHON_BIN" - "$MP_DATASET_ROOT" <<'PY'
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
dataset_root = root / "dataset"
npz_root = root / "dataset_npz"

for matrix in sorted(dataset_root.glob("*/*.mtx")):
    name = matrix.stem
    with matrix.open() as handle:
        line = handle.readline()
        while line.startswith("%"):
            line = handle.readline()
        rows, cols, _ = [int(part) for part in line.split()[:3]]
        src = []
        dst = []
        for line in handle:
            if not line.strip():
                continue
            row, col, *_ = line.split()
            src.append(int(row) - 1)
            dst.append(int(col) - 1)

    out_dir = npz_root / matrix.parent.name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / f"{name}.npz",
        num_nodes_src=np.array(rows, dtype=np.int64),
        num_nodes_dst=np.array(cols, dtype=np.int64),
        num_edges=np.array(len(src), dtype=np.int64),
        src_li=np.array(src, dtype=np.int64),
        dst_li=np.array(dst, dtype=np.int64),
    )
    print(f"wrote {out_dir / f'{name}.npz'} rows={rows} cols={cols} nnz={len(src)}")
PY
}

append_mp_result_row() {
  local toy="$1"
  local n="$2"
  local run_log="$3"
  local preprocess_log="$4"
  "$PYTHON_BIN" - "$MP_SAME_CSV" "$toy" "$n" "$run_log" "$preprocess_log" <<'PY'
import csv
import re
import sys
from pathlib import Path

csv_path = Path(sys.argv[1])
toy = sys.argv[2]
n = int(sys.argv[3])
run_log = Path(sys.argv[4])
preprocess_log = Path(sys.argv[5])

metric_line = ""
for line in run_log.read_text(errors="replace").splitlines():
    if line.count(",") >= 4:
        metric_line = line.strip()
if not metric_line:
    raise SystemExit(f"no MP-SpMM metric line found in {run_log}")

parts = [part.strip() for part in metric_line.split(",")]
m = int(parts[0])
k = int(parts[1])
nnz = int(parts[2])
kernel_ms = float(parts[3].removesuffix("ms"))

preprocess_text = preprocess_log.read_text(errors="replace") if preprocess_log.exists() else ""
preprocess_ms = sum(float(match.group(1)) for match in re.finditer(r"\[([0-9.]+) ms\]", preprocess_text))

write_header = not csv_path.exists()
with csv_path.open("a", newline="") as handle:
    writer = csv.writer(handle, lineterminator="\n")
    if write_header:
        writer.writerow([
            "matrix",
            "M",
            "K",
            "N",
            "nnz",
            "method",
            "kernel_time_ms",
            "end_to_end_time_ms",
            "preprocess_time_ms",
            "correctness_max_abs",
            "correctness_max_rel",
            "sp_task_ratio",
            "cuda_task_ratio",
            "false_zero_ratio",
            "task_count",
        ])
    writer.writerow([
        toy,
        m,
        k,
        n,
        nnz,
        "mp_spmm_iterative_2_4",
        kernel_ms,
        kernel_ms + preprocess_ms,
        preprocess_ms,
        "NA",
        "NA",
        "NA",
        "NA",
        "NA",
        "NA",
    ])
PY
}

run_mpspmm_same_matrix() {
  local mp_root="$BASELINE_ROOT/mpspmm/.run_spmm_once"
  local spmm_dir="$BASELINE_ROOT/mpspmm/SpMM"
  local preprocess_dir="$BASELINE_ROOT/mpspmm/preprocessing"
  local path_file="$mp_root/path.txt"
  local path_backup="$EXTERNAL_BUILD_DIR/mpspmm_path.txt.backup"
  local spmm_bin="$EXTERNAL_BUILD_DIR/mpspmm_spmm"
  local path_existed=0

  if [[ ! -d "$spmm_dir" || ! -d "$preprocess_dir" ]]; then
    record "MP-SpMM" "same-matrix" "missing" "" "baseline/mpspmm/SpMM or preprocessing directory not found"
    return
  fi

  mkdir -p "$mp_root/result/time_and_tb_num"
  if [[ -f "$path_file" ]]; then
    cp "$path_file" "$path_backup"
    path_existed=1
  fi
  restore_mp_path() {
    if [[ "$path_existed" == "1" ]]; then
      cp "$path_backup" "$path_file"
    else
      rm -f "$path_file"
    fi
  }
  trap restore_mp_path RETURN

  write_mp_toy_dataset
  {
    printf 'dataset_path = %s\n' "$MP_DATASET_ROOT"
    printf 'project_path = %s\n' "$mp_root"
  } > "$path_file"

  if ! (cd "$spmm_dir" && OUTPUT="$spmm_bin" bash build.sh) > "$LOG_DIR/mpspmm_build.log" 2>&1; then
    record "MP-SpMM" "same-matrix" "build_failed" "$LOG_DIR/mpspmm_build.log" "build.sh failed"
    return
  fi

  local preprocess_bin="$EXTERNAL_BUILD_DIR/mpspmm_preprocess_iterative"
  if ! (cd "$preprocess_dir" &&
        g++ -std=c++17 -Ofast -Wno-unused-result -Wno-write-strings \
          -o "$preprocess_bin" impl-iterative-2-4.cpp libmmio/mmio.c -I libmmio) \
        > "$LOG_DIR/mpspmm_preprocess_build.log" 2>&1; then
    record "MP-SpMM" "same-matrix" "preprocess_build_failed" \
      "$LOG_DIR/mpspmm_preprocess_build.log" "failed to build MP iterative 2:4 preprocessor"
    return
  fi

  rm -f "$MP_SAME_CSV"
  local cases=(
    "toy_irregular 32"
    "toy_powerlaw 128"
    "toy_sptc 32"
    "toy_sptc 128"
  )
  local preprocessed_toys=""
  local ok_count=0
  for item in "${cases[@]}"; do
    local toy="${item% *}"
    local n="${item#* }"
    local bin_path="$MP_DATASET_ROOT/dataset_mp_processed/2-4/1.Iterative-matching/${toy}_data.bin"
    local preprocess_log="$LOG_DIR/mpspmm_preprocess_${toy}.log"
    if [[ " $preprocessed_toys " != *" $toy "* ]]; then
      if ! (cd "$preprocess_dir" && "$preprocess_bin" "$toy/$toy") > "$preprocess_log" 2>&1; then
        record "MP-SpMM" "${toy}:N=${n}" "preprocess_failed" "$preprocess_log" "MP iterative 2:4 preprocessing failed"
        preprocessed_toys="$preprocessed_toys $toy"
        continue
      fi
      preprocessed_toys="$preprocessed_toys $toy"
    fi
    if [[ ! -f "$bin_path" ]]; then
      record "MP-SpMM" "${toy}:N=${n}" "preprocess_missing_bin" "$preprocess_log" "expected MP binary input was not produced"
      continue
    fi
    local run_log="$LOG_DIR/mpspmm_${toy}_n${n}.log"
    if "$spmm_bin" "$bin_path" "$n" > "$run_log" 2>&1 &&
       append_mp_result_row "$toy" "$n" "$run_log" "$preprocess_log"; then
      record "MP-SpMM" "${toy}:N=${n}" "ok" "$MP_SAME_CSV" "same STCC toy matrix via MP iterative 2:4 preprocessing; log=$run_log"
      ok_count=$((ok_count + 1))
    else
      record "MP-SpMM" "${toy}:N=${n}" "run_failed" "$run_log" "MP spmm run or metric parsing failed"
    fi
  done

  if [[ "$ok_count" -gt 0 ]]; then
    record "MP-SpMM" "same-matrix" "ok" "$MP_SAME_CSV" "completed $ok_count MP-SpMM same-matrix runs"
  fi

  rm -f "$mp_root/result/time_and_tb_num/time_iter-2-4.csv"
}

run_mpspmm_same_matrix

if [[ -d "$BASELINE_ROOT/RoDe" ]]; then
  RODE_BUILD_DIR="${RODE_BUILD_DIR:-$EXTERNAL_BUILD_DIR/rode_build}"
  RODE_MODULE_DIR="$EXTERNAL_BUILD_DIR/rode_cmake_modules"
  mkdir -p "$RODE_MODULE_DIR"
  cat > "$RODE_MODULE_DIR/Findabsl.cmake" <<'CMAKE'
if(NOT TARGET absl::random_random)
  set(ABSL_PROPAGATE_CXX_STD ON CACHE BOOL "" FORCE)
  set(ABSL_BUILD_TESTING OFF CACHE BOOL "" FORCE)
  set(ABSL_BUILD_TEST_HELPERS OFF CACHE BOOL "" FORCE)
  set(ABSL_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  add_subdirectory("${PROJECT_SOURCE_DIR}/third_party/abseil-cpp"
                   "${CMAKE_BINARY_DIR}/third_party/abseil-cpp"
                   EXCLUDE_FROM_ALL)
endif()
set(absl_FOUND TRUE)
CMAKE
  if cmake -S "$BASELINE_ROOT/RoDe" -B "$RODE_BUILD_DIR" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_MODULE_PATH="$RODE_MODULE_DIR" > "$LOG_DIR/rode_cmake.log" 2>&1 &&
     cmake --build "$RODE_BUILD_DIR" -j "$JOBS" \
      > "$LOG_DIR/rode_build.log" 2>&1; then
    record "RoDe/Sputnik/cuSPARSE" "same-matrix" "built" "$RODE_BUILD_DIR" "external suite built; evaluation scripts expect dataset directory layout"
    rm -f "$RODE_SAME_CSV"
    "$PYTHON_BIN" - "$RODE_SAME_CSV" "$RODE_BUILD_DIR" "$MP_DATASET_ROOT" "$LOG_DIR" "$CSV" <<'PY'
import csv
import subprocess
import sys
from pathlib import Path

out_csv = Path(sys.argv[1])
build_dir = Path(sys.argv[2])
dataset_root = Path(sys.argv[3])
log_dir = Path(sys.argv[4])
status_csv = Path(sys.argv[5])

cases = [
    ("toy_irregular", 32, build_dir / "eval" / "eval_spmm_f32_n32"),
    ("toy_powerlaw", 128, build_dir / "eval" / "eval_spmm_f32_n128"),
    ("toy_sptc", 32, build_dir / "eval" / "eval_spmm_f32_n32"),
    ("toy_sptc", 128, build_dir / "eval" / "eval_spmm_f32_n128"),
]

def record(scope, status, artifact, notes):
    with status_csv.open("a", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["RoDe/Sputnik/cuSPARSE", scope, status, artifact, notes])

with out_csv.open("w", newline="") as handle:
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow([
        "matrix",
        "M",
        "K",
        "N",
        "nnz",
        "method",
        "kernel_time_ms",
        "end_to_end_time_ms",
        "preprocess_time_ms",
        "correctness_max_abs",
        "correctness_max_rel",
        "sp_task_ratio",
        "cuda_task_ratio",
        "false_zero_ratio",
        "task_count",
    ])

    ok_count = 0
    for toy, n, exe in cases:
        matrix = dataset_root / "dataset" / toy / f"{toy}.mtx"
        log = log_dir / f"rode_sputnik_{toy}_n{n}.log"
        try:
            completed = subprocess.run(
                [str(exe), str(matrix)],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=True,
            )
            log.write_text(completed.stdout)
            metric_line = ""
            for line in completed.stdout.splitlines():
                if line.count(",") >= 8:
                    metric_line = line.strip()
            if not metric_line:
                raise RuntimeError("no metric line emitted")
            parts = [part.strip() for part in metric_line.split(",")]
            m = int(parts[0])
            k = int(parts[1])
            nnz = int(parts[2])
            values = {
                "sputnik_spmm": float(parts[3].removesuffix("ms")),
                "cusparse_spmm_rode_suite": float(parts[5].removesuffix("ms")),
                "rode_spmm": float(parts[7].removesuffix("ms")),
            }
            for method, kernel_ms in values.items():
                writer.writerow([
                    toy,
                    m,
                    k,
                    n,
                    nnz,
                    method,
                    kernel_ms,
                    kernel_ms,
                    0,
                    "NA",
                    "NA",
                    "NA",
                    "NA",
                    "NA",
                    "NA",
                ])
            record(f"{toy}:N={n}", "ok", str(out_csv), f"same STCC toy matrix; log={log}")
            ok_count += 1
        except Exception as error:
            log.write_text(str(error))
            record(f"{toy}:N={n}", "run_failed", str(log), "RoDe/Sputnik eval failed")

if ok_count:
    record("same-matrix", "ok", str(out_csv), f"completed {ok_count} RoDe/Sputnik/cuSPARSE same-matrix runs")
PY
  else
    record "RoDe/Sputnik/cuSPARSE" "same-matrix" "build_failed" "$LOG_DIR/rode_build.log" "see rode_cmake.log and rode_build.log"
  fi
else
  record "RoDe/Sputnik/cuSPARSE" "same-matrix" "missing" "" "baseline/RoDe not found"
fi

if [[ -d "$BASELINE_ROOT/DTC-SpMM" ]]; then
  DTC_ROOT="$BASELINE_ROOT/DTC-SpMM"
  rm -f "$DTC_SAME_CSV"
  rm -f "$LOG_DIR/dtc_build.log" "$LOG_DIR/dtc_run.log"
  write_mp_toy_dataset
  if write_dtc_npz_dataset > "$LOG_DIR/dtc_dataset_prepare.log" 2>&1; then
    record "DTC-SpMM" "same-matrix-dataset" "prepared" "$MP_DATASET_ROOT/dataset_npz" "converted same STCC toy matrices to DTC npz layout"
  else
    record "DTC-SpMM" "same-matrix-dataset" "preprocess_failed" "$LOG_DIR/dtc_dataset_prepare.log" "failed to generate DTC npz dataset"
  fi

  if ! "$PYTHON_BIN" - > "$LOG_DIR/dtc_dependency_check.log" 2>&1 <<'PY'
import importlib
import sys

missing = []
for module in ("torch", "numpy", "scipy"):
    try:
        imported = importlib.import_module(module)
        version = getattr(imported, "__version__", "unknown")
        print(f"{module}: {version}")
    except Exception as exc:
        missing.append(f"{module}: {exc}")

if missing:
    print("missing dependencies:")
    for item in missing:
        print(item)
    sys.exit(1)
PY
  then
    record "DTC-SpMM" "same-matrix" "dependency_missing" "$LOG_DIR/dtc_dependency_check.log" "Python torch/numpy/scipy dependency check failed before build"
  elif (cd "$DTC_ROOT" &&
        TORCH_CUDA_ARCH_LIST="${DTC_TORCH_CUDA_ARCH_LIST:-$DTC_TORCH_ARCH_DEFAULT}" \
        "$PYTHON_BIN" setup.py build_ext --inplace) \
      > "$LOG_DIR/dtc_build.log" 2>&1; then
    record "DTC-SpMM" "same-matrix" "built" "$LOG_DIR/dtc_build.log" "PyTorch CUDA extension built in place"
    if "$PYTHON_BIN" - "$DTC_SAME_CSV" "$MP_DATASET_ROOT" "$DTC_ROOT" "$LOG_DIR" "$CSV" \
        > "$LOG_DIR/dtc_run.log" 2>&1 <<'PY'
import csv
import os
import sys
import time
from pathlib import Path

out_csv = Path(sys.argv[1])
dataset_root = Path(sys.argv[2])
dtc_root = Path(sys.argv[3])
log_dir = Path(sys.argv[4])
status_csv = Path(sys.argv[5])
os.environ["DTCSPMM_RESULT_CSV"] = str(dtc_root / "DTCSpMM_exe_time_and_throughput.csv")

sys.path.insert(0, str(dtc_root))

import torch
import DTCSpMM
from dataset import DTC_dataset

BLK_H = 16
BLK_W = 8

cases = [
    ("toy_irregular", 32),
    ("toy_powerlaw", 128),
    ("toy_sptc", 32),
    ("toy_sptc", 128),
]

def record(scope, status, artifact, notes):
    with status_csv.open("a", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["DTC-SpMM", scope, status, artifact, notes])

with out_csv.open("w", newline="") as handle:
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow([
        "matrix",
        "M",
        "K",
        "N",
        "nnz",
        "method",
        "kernel_time_ms",
        "end_to_end_time_ms",
        "preprocess_time_ms",
        "correctness_max_abs",
        "correctness_max_rel",
        "sp_task_ratio",
        "cuda_task_ratio",
        "false_zero_ratio",
        "task_count",
    ])

    ok_count = 0
    for toy, n in cases:
        log = log_dir / f"dtc_{toy}_n{n}.log"
        try:
            matrix = DTC_dataset(str(dataset_root / "dataset_npz" / toy / f"{toy}.npz"))
            num_rows = int(matrix.num_nodes)
            num_cols = int(matrix.num_nodes_dst)
            num_nnz = int(matrix.num_edges)
            num_row_windows = (num_rows + BLK_H - 1) // BLK_H

            edge_to_column = torch.zeros(num_nnz, dtype=torch.int)
            edge_to_row = torch.zeros(num_nnz, dtype=torch.int)
            block_partition = torch.zeros(num_row_windows, dtype=torch.int)

            column_index = matrix.column_index.cuda()
            row_pointers = matrix.row_pointers.cuda()
            torch.cuda.synchronize()
            preprocess_start = time.perf_counter()
            row_window_offset, tcblock_rowid, tcblock_tile_id, tcblock_offset, sparse_a_to_x, block_count = DTCSpMM.preprocess_gpu(
                column_index,
                row_pointers,
                num_rows,
                BLK_H,
                BLK_W,
                block_partition.cuda(),
                edge_to_column.cuda(),
                edge_to_row.cuda(),
            )
            torch.cuda.synchronize()
            preprocess_ms = (time.perf_counter() - preprocess_start) * 1000.0

            x = torch.ones((num_cols, n), dtype=torch.float32, device="cuda")
            output, dtc_spmm = DTCSpMM.run_DTCSpMM(
                x,
                row_window_offset,
                tcblock_tile_id,
                tcblock_offset,
                sparse_a_to_x,
                num_rows,
                num_nnz,
                "float4_nonsplit",
            )
            torch.cuda.synchronize()

            values = torch.ones_like(column_index, dtype=torch.float32)
            reference = torch.sparse_csr_tensor(
                row_pointers,
                column_index,
                values,
                size=(num_rows, num_cols),
                device="cuda",
            ).matmul(x)
            diff = (output - reference).abs()
            max_abs = float(diff.max().item()) if diff.numel() else 0.0
            max_ref = float(reference.abs().max().item()) if reference.numel() else 0.0
            max_rel = max_abs / max(max_ref, 1.0e-12)
            kernel_ms = float(dtc_spmm.item())

            writer.writerow([
                toy,
                num_rows,
                num_cols,
                n,
                num_nnz,
                "dtc_spmm",
                kernel_ms,
                kernel_ms + preprocess_ms,
                preprocess_ms,
                max_abs,
                max_rel,
                "NA",
                "NA",
                "NA",
                block_count,
            ])
            log.write_text(
                f"kernel_ms={kernel_ms}\npreprocess_ms={preprocess_ms}\n"
                f"max_abs={max_abs}\nmax_rel={max_rel}\nblock_count={block_count}\n"
            )
            record(f"{toy}:N={n}", "ok", str(out_csv), f"same STCC toy matrix; log={log}")
            ok_count += 1
        except Exception as error:
            log.write_text(repr(error))
            record(f"{toy}:N={n}", "run_failed", str(log), "DTC same-matrix run failed")

if ok_count:
    record("same-matrix", "ok", str(out_csv), f"completed {ok_count} DTC-SpMM same-matrix runs")
else:
    raise SystemExit("no DTC-SpMM same-matrix runs completed")
PY
    then
      :
    else
      record "DTC-SpMM" "same-matrix" "run_failed" "$LOG_DIR/dtc_run.log" "DTC runner failed for all cases"
    fi
  else
    record "DTC-SpMM" "same-matrix" "build_failed" "$LOG_DIR/dtc_build.log" "setup.py build_ext --inplace failed"
  fi
else
  record "DTC-SpMM" "same-matrix" "missing" "" "baseline/DTC-SpMM not found"
fi

run_accspmm_same_matrix() {
  local acc_root="$BASELINE_ROOT/AccSpMM"
  local acc_build_dir="$acc_root/build"
  local acc_bin="$acc_root/mma"
  local acc_run_dir="$EXTERNAL_BUILD_DIR/accspmm_runs"
  local acc_result_csv="$acc_root/result.csv"

  if [[ ! -d "$acc_root" ]]; then
    record "AccSpMM" "same-matrix" "missing" "" "baseline/AccSpMM directory not found"
    return
  fi

  write_mp_toy_dataset
  mkdir -p "$acc_run_dir"
  rm -f "$ACC_SAME_CSV"

  if cmake -S "$acc_root" -B "$acc_build_dir" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
      > "$LOG_DIR/accspmm_cmake.log" 2>&1 &&
     cmake --build "$acc_build_dir" -j "$JOBS" \
      > "$LOG_DIR/accspmm_build.log" 2>&1; then
    record "AccSpMM" "same-matrix" "built" "$acc_bin" "AccSpMM TF32 binary built for CUDA arch $CUDA_ARCH"
  else
    record "AccSpMM" "same-matrix" "build_failed" "$LOG_DIR/accspmm_build.log" "see accspmm_cmake.log and accspmm_build.log"
    return
  fi

  if ! "$PYTHON_BIN" - "$ACC_SAME_CSV" "$acc_bin" "$MP_DATASET_ROOT" "$LOG_DIR" "$CSV" "$acc_run_dir" "$acc_result_csv" <<'PY'
import csv
import os
import subprocess
import sys
from pathlib import Path

out_csv = Path(sys.argv[1])
acc_bin = Path(sys.argv[2])
dataset_root = Path(sys.argv[3])
log_dir = Path(sys.argv[4])
status_csv = Path(sys.argv[5])
run_dir = Path(sys.argv[6])
result_csv = Path(sys.argv[7])

cases = [
    ("toy_irregular", 32),
    ("toy_powerlaw", 128),
    ("toy_sptc", 32),
    ("toy_sptc", 128),
]

def read_mtx_shape(path):
    with path.open() as handle:
        for line in handle:
            if line.startswith("%") or not line.strip():
                continue
            rows, cols, nnz = [int(part) for part in line.split()[:3]]
            return rows, cols, nnz
    raise RuntimeError(f"no MatrixMarket size line found in {path}")

def record(scope, status, artifact, notes):
    with status_csv.open("a", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["AccSpMM", scope, status, artifact, notes])

with out_csv.open("w", newline="") as handle:
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow([
        "matrix",
        "M",
        "K",
        "N",
        "nnz",
        "method",
        "kernel_time_ms",
        "end_to_end_time_ms",
        "preprocess_time_ms",
        "correctness_max_abs",
        "correctness_max_rel",
        "sp_task_ratio",
        "cuda_task_ratio",
        "false_zero_ratio",
        "task_count",
    ])

    ok_count = 0
    for toy, n in cases:
        matrix = dataset_root / "dataset" / toy / f"{toy}.mtx"
        log = log_dir / f"accspmm_{toy}_n{n}.log"
        if result_csv.exists():
            result_csv.unlink()
        env = os.environ.copy()
        env["ACCSPMM_RESULT_CSV"] = str(result_csv)
        try:
            completed = subprocess.run(
                [str(acc_bin), str(matrix), str(n)],
                cwd=run_dir,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=True,
            )
            log.write_text(completed.stdout)
            result_rows = list(csv.reader(result_csv.open()))
            if not result_rows:
                raise RuntimeError("AccSpMM did not append result.csv")
            result = result_rows[-1]
            elapsed_ms = float(result[2])
            rows, cols, nnz = read_mtx_shape(matrix)
            writer.writerow([
                toy,
                rows,
                cols,
                n,
                nnz,
                "accspmm_tf32",
                elapsed_ms,
                elapsed_ms,
                "NA",
                "NA",
                "NA",
                "NA",
                "NA",
                "NA",
                "NA",
            ])
            record(
                f"{toy}:N={n}",
                "ok",
                str(out_csv),
                f"same STCC toy matrix; kernel-only timing from AccSpMM result.csv; correctness not exposed; log={log}",
            )
            ok_count += 1
        except Exception as error:
            log.write_text(repr(error))
            record(f"{toy}:N={n}", "run_failed", str(log), "AccSpMM same-matrix run or parsing failed")

if ok_count:
    record("same-matrix", "ok", str(out_csv), f"completed {ok_count} AccSpMM same-matrix kernel-only runs")
else:
    raise SystemExit("no AccSpMM same-matrix runs completed")
PY
  then
    record "AccSpMM" "same-matrix" "run_failed" "$LOG_DIR/accspmm_same_matrix_run.log" "AccSpMM same-matrix runner failed for all cases"
  fi
}

run_libra_same_matrix() {
  local libra_root="$BASELINE_ROOT/libra/Libra-source"
  local libra_spmm_dir="$libra_root/SpMM"

  if [[ ! -d "$libra_root" || ! -d "$libra_spmm_dir" ]]; then
    record "libra" "same-matrix" "missing" "" "baseline/libra/Libra-source or SpMM directory not found"
    return
  fi

  write_mp_toy_dataset
  rm -f "$LIBRA_SAME_CSV" "$LIBRA_ATTEMPTS_CSV"

  if ! "$PYTHON_BIN" - "$libra_root" "$libra_spmm_dir" > "$LOG_DIR/libra_import_check.log" 2>&1 <<'PY'
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1])))
sys.path.insert(0, str(Path(sys.argv[2])))

for module in ("torch", "numpy", "scipy", "Libra5Block", "Libra6SpMM"):
    imported = importlib.import_module(module)
    print(f"{module}: {getattr(imported, '__version__', 'ok')}")
PY
  then
    record "libra" "same-matrix" "dependency_missing" "$LOG_DIR/libra_import_check.log" "Python import check failed before same-matrix run"
    return
  fi

  "$PYTHON_BIN" - "$LIBRA_SAME_CSV" "$LIBRA_ATTEMPTS_CSV" "$MP_DATASET_ROOT" "$libra_root" "$libra_spmm_dir" "$LOG_DIR" "$CSV" \
      > "$LOG_DIR/libra_same_matrix_run.log" 2>&1 <<'PY'
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import mmread

out_csv = Path(sys.argv[1])
attempts_csv = Path(sys.argv[2])
dataset_root = Path(sys.argv[3])
libra_root = Path(sys.argv[4])
libra_spmm_dir = Path(sys.argv[5])
log_dir = Path(sys.argv[6])
status_csv = Path(sys.argv[7])

sys.path.insert(0, str(libra_root))
sys.path.insert(0, str(libra_spmm_dir))

import Libra5Block
import Libra6SpMM

cases = [
    ("toy_irregular", 32),
    ("toy_powerlaw", 128),
    ("toy_sptc", 32),
    ("toy_sptc", 128),
]

BASE_COLUMNS = [
    "matrix",
    "M",
    "K",
    "N",
    "nnz",
    "method",
    "kernel_time_ms",
    "end_to_end_time_ms",
    "preprocess_time_ms",
    "correctness_max_abs",
    "correctness_max_rel",
    "sp_task_ratio",
    "cuda_task_ratio",
    "false_zero_ratio",
    "task_count",
]

def record(scope, status, artifact, notes):
    with status_csv.open("a", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["libra", scope, status, artifact, notes])

def run_case(toy, n):
    matrix = dataset_root / "dataset" / toy / f"{toy}.mtx"
    sparse = mmread(str(matrix)).tocsr().astype(np.float32)
    rows, cols = sparse.shape
    row = torch.tensor(sparse.indptr.astype(np.int32), dtype=torch.int32)
    col = torch.tensor(sparse.indices.astype(np.int32), dtype=torch.int32)
    val = torch.tensor(sparse.data.astype(np.float32), dtype=torch.float32)
    rhs = torch.ones((cols, n), dtype=torch.float32)

    partsize = 4
    shortsize = 2
    preprocess_start = time.perf_counter()
    blocks = Libra5Block.block_csr_cuda_v2(row, col, val, partsize, shortsize)
    preprocess_ms = (time.perf_counter() - preprocess_start) * 1000.0

    parts_c = int(blocks[2].shape[0])
    parts_c_short = int(blocks[7].shape[0])
    torch.cuda.synchronize()
    output, kernel_ms_tensor = Libra6SpMM.forward_tf32_cuda_v2(
        *blocks,
        rhs,
        partsize,
        n,
        rows,
        cols,
        1,
        parts_c,
        parts_c_short,
        False,
    )
    torch.cuda.synchronize()

    reference = sparse.dot(np.ones((cols, n), dtype=np.float32))
    diff = np.abs(output.numpy()[:rows, :] - reference)
    max_abs = float(diff.max()) if diff.size else 0.0
    max_ref = float(np.abs(reference).max()) if reference.size else 0.0
    max_rel = max_abs / max(max_ref, 1.0e-12)
    kernel_ms = float(kernel_ms_tensor.item())
    return {
        "matrix": toy,
        "M": rows,
        "K": cols,
        "N": n,
        "nnz": int(sparse.nnz),
        "method": "libra_tf32_cuda_v2",
        "kernel_time_ms": kernel_ms,
        "end_to_end_time_ms": kernel_ms + preprocess_ms,
        "preprocess_time_ms": preprocess_ms,
        "correctness_max_abs": max_abs,
        "correctness_max_rel": max_rel,
        "sp_task_ratio": "NA",
        "cuda_task_ratio": "NA",
        "false_zero_ratio": "NA",
        "task_count": parts_c + parts_c_short,
    }

ok_rows = []
attempt_rows = []
for toy, n in cases:
    log = log_dir / f"libra_{toy}_n{n}.log"
    try:
        row = run_case(toy, n)
        status = "ok" if float(row["correctness_max_abs"]) <= 1.0e-3 else "correctness_failed"
        attempt_rows.append({"status": status, **row})
        log.write_text("\n".join(f"{key}={value}" for key, value in row.items()) + f"\nstatus={status}\n")
        if status == "ok":
            ok_rows.append(row)
            record(f"{toy}:N={n}", "ok", str(out_csv), f"same STCC toy matrix; log={log}")
        else:
            record(
                f"{toy}:N={n}",
                "correctness_failed",
                str(attempts_csv),
                f"libra TF32 CUDA-v2 emitted max_abs={row['correctness_max_abs']}; excluded from main_results; log={log}",
            )
    except Exception as error:
        attempt_rows.append({"status": "run_failed", "matrix": toy, "N": n, "error": repr(error)})
        log.write_text(repr(error))
        record(f"{toy}:N={n}", "run_failed", str(log), "libra same-matrix run failed")

with out_csv.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=BASE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(ok_rows)

attempt_columns = ["status"] + BASE_COLUMNS + ["error"]
with attempts_csv.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=attempt_columns, lineterminator="\n")
    writer.writeheader()
    for row in attempt_rows:
        writer.writerow({column: row.get(column, "NA") for column in attempt_columns})

if ok_rows:
    record("same-matrix", "ok", str(out_csv), f"completed {len(ok_rows)} correctness-checked libra same-matrix runs; failures captured in {attempts_csv}")
else:
    raise SystemExit("no correctness-valid libra same-matrix rows completed")
PY
  if [[ $? -ne 0 ]]; then
    record "libra" "same-matrix" "run_failed" "$LOG_DIR/libra_same_matrix_run.log" "libra same-matrix runner failed for all cases"
  fi
}

record_sspmm_status() {
  local sspmm_bin="$BASELINE_ROOT/SSpMM/SSpMM/out/sspmm_test"
  local artifact="$RESULT_DIR/sspmm_local_variants.csv"
  if [[ -x "$sspmm_bin" ]]; then
    if [[ -f "$artifact" ]]; then
      local summary
      summary="$("$PYTHON_BIN" - "$artifact" <<'PY'
import csv
import sys

rows = 0
matrices = 0
verified = 0
mismatch = 0
with open(sys.argv[1], newline="") as handle:
    for row in csv.DictReader(handle):
        rows += 1
        matrices += int(row.get("matrices") or 0)
        verified += int(row.get("verified") or 0)
        mismatch += int(row.get("mismatch") or 0)

status = "ok" if rows and matrices and verified == matrices and mismatch == 0 else "correctness_failed"
print(f"{status}|variant_rows={rows}; verified={verified}/{matrices}; mismatch={mismatch}")
PY
)"
      local status="${summary%%|*}"
      local notes="${summary#*|}"
      record "SSpMM" "same-matrix" "$status" "$artifact" "Ada binary is built and local .smtx variants were refreshed; $notes; excluded from MatrixMarket main_results until an SSpMM MatrixMarket adapter exists"
    else
      record "SSpMM" "same-matrix" "not_integrated" "$sspmm_bin" "Ada binary is built, but no correctness-valid same-matrix CSV is available"
    fi
  else
    record "SSpMM" "same-matrix" "missing" "" "SSpMM Ada binary not found"
  fi
}

run_accspmm_same_matrix
run_libra_same_matrix
record_sspmm_status

"$PYTHON_BIN" "$ROOT/scripts/summarize_results.py" --result-dir "$RESULT_DIR" \
  > "$LOG_DIR/summarize_results.log" 2>&1

echo "wrote external baseline reproduction status to $CSV"
