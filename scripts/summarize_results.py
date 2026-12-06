#!/usr/bin/env python3
import argparse
import csv
import os
from pathlib import Path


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
    "correctness_max_expected_abs",
    "correctness_max_allowed_abs",
    "correctness_within_tolerance",
]

MAIN_COLUMNS = BASE_COLUMNS + [
    "source",
    "speedup_over_mp_kernel",
    "speedup_over_mp_end_to_end",
    "speedup_over_cuda_kernel",
    "speedup_over_cuda_end_to_end",
]

ABLATION_COLUMNS = BASE_COLUMNS + [
    "ablation_axis",
    "variant",
    "speedup_over_only_cuda_kernel",
    "speedup_over_only_cuda_end_to_end",
]

SOURCES = [
    ("baseline_results.csv", "STCC_harness"),
    ("same_matrix_mpspmm.csv", "mp_spmm"),
    ("same_matrix_rode_sputnik.csv", "rode_sputnik_suite"),
    ("same_matrix_dtc.csv", "dtc_spmm"),
    ("same_matrix_accspmm.csv", "accspmm"),
    ("same_matrix_libra.csv", "libra"),
]

ABLATION_METHODS = {
    "dual_bittcf_cuda_fallback": ("execution_path", "only_cuda"),
    "dual_bittcf_cuda_two_stage": ("reduction", "cuda_two_stage"),
    "sptc_layout_cuda_emulation": ("metadata_validation", "sptc_layout_cuda_emulation"),
    "sptc_mma_sp_sync_ptx": ("execution_path", "only_sptc_ptx"),
    "hybrid_sptc_mma_sp_sync_ptx_cuda": ("execution_path", "STCC_hybrid_ptx_cuda"),
}


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def normalize_row(row):
    return {column: row.get(column, "NA") for column in BASE_COLUMNS}


def key(row):
    return (row.get("matrix", ""), row.get("N", ""))


def number(value):
    try:
        if value in ("", "NA", None):
            return None
        return float(value)
    except ValueError:
        return None


def speedup(base, measured):
    base_value = number(base)
    measured_value = number(measured)
    if base_value is None or measured_value is None or measured_value <= 0.0:
        return "NA"
    return f"{base_value / measured_value:.6g}"


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build_main_results(result_dir):
    rows = []
    for filename, source in SOURCES:
        for row in read_rows(result_dir / filename):
            normalized = normalize_row(row)
            normalized["source"] = source
            rows.append(normalized)

    mp_by_key = {}
    cuda_by_key = {}
    for row in rows:
        row_key = key(row)
        if row["method"] == "mp_spmm_iterative_2_4":
            mp_by_key[row_key] = row
        elif row["method"] == "dual_bittcf_cuda_fallback" and row["source"] == "STCC_harness":
            cuda_by_key[row_key] = row

    for row in rows:
        mp = mp_by_key.get(key(row), {})
        cuda = cuda_by_key.get(key(row), {})
        row["speedup_over_mp_kernel"] = speedup(mp.get("kernel_time_ms"), row["kernel_time_ms"])
        row["speedup_over_mp_end_to_end"] = speedup(
            mp.get("end_to_end_time_ms"), row["end_to_end_time_ms"]
        )
        row["speedup_over_cuda_kernel"] = speedup(
            cuda.get("kernel_time_ms"), row["kernel_time_ms"]
        )
        row["speedup_over_cuda_end_to_end"] = speedup(
            cuda.get("end_to_end_time_ms"), row["end_to_end_time_ms"]
        )

    rows.sort(key=lambda row: (row["matrix"], int(row["N"] or 0), row["source"], row["method"]))
    write_csv(result_dir / "main_results.csv", MAIN_COLUMNS, rows)


def build_ablation_results(result_dir):
    base_rows = [normalize_row(row) for row in read_rows(result_dir / "baseline_results.csv")]
    cuda_by_key = {
        key(row): row for row in base_rows if row["method"] == "dual_bittcf_cuda_fallback"
    }

    rows = []
    for row in base_rows:
        if row["method"] not in ABLATION_METHODS:
            continue
        axis, variant = ABLATION_METHODS[row["method"]]
        out = dict(row)
        out["ablation_axis"] = axis
        out["variant"] = variant
        cuda = cuda_by_key.get(key(row), {})
        out["speedup_over_only_cuda_kernel"] = speedup(
            cuda.get("kernel_time_ms"), row["kernel_time_ms"]
        )
        out["speedup_over_only_cuda_end_to_end"] = speedup(
            cuda.get("end_to_end_time_ms"), row["end_to_end_time_ms"]
        )
        rows.append(out)

    rows.sort(key=lambda row: (row["matrix"], int(row["N"] or 0), row["ablation_axis"], row["variant"]))
    write_csv(result_dir / "ablation_results.csv", ABLATION_COLUMNS, rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", default=os.environ.get("STCC_RESULT_ROOT", "results"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = root / result_dir
    build_main_results(result_dir)
    build_ablation_results(result_dir)
    print(f"wrote {result_dir / 'main_results.csv'} and {result_dir / 'ablation_results.csv'}")


if __name__ == "__main__":
    main()
