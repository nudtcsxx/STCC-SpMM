#!/usr/bin/env python3
from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: test_selector_only_smoke.py <STCC_benchmark>", file=sys.stderr)
        return 2

    benchmark = Path(sys.argv[1])
    if not benchmark.exists():
        print(f"STCC_benchmark not found: {benchmark}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "selector_only.csv"
        cmd = [
            str(benchmark),
            "--toy",
            "irregular",
            "--n",
            "128",
            "--repeat",
            "1",
            "--csv",
            str(csv_path),
            "--enable-sptc-candidates",
            "--enable-vector-row-tc",
            "--enable-STCC-selector",
            "--selector-only",
            "--skip-cusparse",
            "--reference-repeat",
            "1",
        ]
        completed = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if completed.returncode != 0:
            print(completed.stdout, file=sys.stderr)
            return completed.returncode

        rows = list(csv.DictReader(csv_path.open(newline="")))
        methods = {row.get("method", "") for row in rows}
        unexpected = methods - {"cpu_reference", "STCC_selected"}
        if unexpected:
            print(f"selector-only emitted unexpected methods: {sorted(unexpected)}", file=sys.stderr)
            return 1

        selected = [row for row in rows if row.get("method") == "STCC_selected"]
        if not selected:
            print("selector-only selected backend unavailable; skipping selected-path check")
            return 77
        failed = [
            row
            for row in selected
            if str(row.get("correctness_within_tolerance", "")).strip().lower()
            not in {"1", "true", "yes", "ok", "pass"}
        ]
        if failed:
            print(f"selector-only correctness failed: {failed[:2]}", file=sys.stderr)
            return 1
        selected_row = selected[0]
        for field in ("preprocess_time_ms", "selector_ms", "format_ms"):
            try:
                float(selected_row.get(field, ""))
            except ValueError:
                print(f"STCC_selected missing numeric {field}: {selected_row}", file=sys.stderr)
                return 1
        preprocess_ms = float(selected_row["preprocess_time_ms"])
        selector_ms = float(selected_row["selector_ms"])
        format_ms = float(selected_row["format_ms"])
        if abs(preprocess_ms - (selector_ms + format_ms)) > 1e-6:
            print(
                "STCC_selected preprocess_time_ms no longer equals selector_ms + format_ms: "
                f"{preprocess_ms} vs {selector_ms} + {format_ms}",
                file=sys.stderr,
            )
            return 1
        if format_ms <= 0.0:
            print(f"STCC_selected format_ms should be positive: {format_ms}", file=sys.stderr)
            return 1

        diag_path = Path(tmpdir) / "selector_diagnostics.csv"
        diag_cmd = [
            str(benchmark),
            "--toy",
            "irregular",
            "--n",
            "128",
            "--csv",
            str(diag_path),
            "--selector-diagnostics",
        ]
        completed = subprocess.run(diag_cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if completed.returncode != 0:
            print(completed.stdout, file=sys.stderr)
            return completed.returncode

        diag_rows = list(csv.DictReader(diag_path.open(newline="")))
        if len(diag_rows) != 1:
            print(f"selector-diagnostics emitted {len(diag_rows)} rows", file=sys.stderr)
            return 1
        diag = diag_rows[0]
        if diag.get("selected_path") not in {"cuda-warp-tiled", "padded-sptc", "vector-row-tc", "tf32-window-tc"}:
            print(f"unexpected diagnostic selected_path: {diag.get('selected_path')}", file=sys.stderr)
            return 1
        if diag.get("output_exceeds_int32") not in {"0", "1"}:
            print("selector-diagnostics missing output_exceeds_int32 flag", file=sys.stderr)
            return 1
        if diag.get("vector_row_int_index_safe") not in {"0", "1"}:
            print("selector-diagnostics missing vector_row_int_index_safe flag", file=sys.stderr)
            return 1
        if diag.get("tf32_dense_b_layout") not in {"row-major", "packed-n128-float4"}:
            print(
                f"selector-diagnostics missing tf32_dense_b_layout: {diag.get('tf32_dense_b_layout')}",
                file=sys.stderr,
            )
            return 1
        for field in ("heavy_task_count", "accumulating_task_count"):
            value = diag.get(field, "")
            if not value.isdigit():
                print(f"selector-diagnostics missing {field}", file=sys.stderr)
                return 1
        if diag.get("cuda_row_kernel") not in {
            "not-applicable",
            "generic",
            "subwarp8",
            "subwarp4",
            "warp4",
            "shared",
        }:
            print(f"unexpected cuda_row_kernel diagnostic: {diag.get('cuda_row_kernel')}", file=sys.stderr)
            return 1
        for field in (
            "cuda_row_task_avg_nnz",
            "cuda_row_task_max_nnz",
            "cuda_row_accumulating_task_ratio",
            "selector_v4_aspect_ratio",
            "selector_v4_density",
            "selector_v4_avg_row_nnz",
            "selector_v4_selected_score",
            "selector_v4_score_cuda_warp_tiled",
            "selector_v4_score_cuda_subwarp8",
            "selector_v4_score_tf32_window",
            "selector_v4_score_vector_row_tc",
            "selector_v4_score_padded_sptc",
            "metadata_bytes",
            "runtime_metadata_bytes",
            "diagnostic_metadata_bytes",
            "tf32_column_storage_bits",
            "tf32_column_bytes",
            "tf32_dense_b_repack_bytes",
            "tf32_adaptive_avg_tiles_per_group",
            "tf32_adaptive_avg_tiles_per_window",
        ):
            try:
                float(diag.get(field, ""))
            except ValueError:
                print(f"selector-diagnostics missing numeric {field}", file=sys.stderr)
                return 1
        if not diag.get("selector_v4_reason"):
            print("selector-diagnostics missing selector_v4_reason", file=sys.stderr)
            return 1
        for field in (
            "cuda_row_kernel_eligible",
            "cuda_row_warp4_candidate",
            "cuda_row_sparse_near_square_output",
            "tf32_adaptive_should_build",
            "tf32_adaptive_use_groups",
        ):
            if diag.get(field) not in {"0", "1"}:
                print(f"selector-diagnostics missing boolean {field}", file=sys.stderr)
                return 1
        for field in (
            "selector_v4_row_nnz_lt4",
            "selector_v4_row_nnz_4_16",
            "selector_v4_row_nnz_16_64",
            "selector_v4_row_nnz_64_256",
            "selector_v4_row_nnz_ge256",
            "selector_v4_values_fit_half",
            "selector_v4_can_scale_to_half",
            "selector_v4_rhs_cache_friendly",
            "tf32_adaptive_group_count",
            "tf32_adaptive_max_tiles_per_group",
        ):
            value = diag.get(field, "")
            if not value.isdigit():
                print(f"selector-diagnostics missing {field}", file=sys.stderr)
                return 1

        repo_root = Path(__file__).resolve().parents[1]

        def run_matrix_diagnostics(matrix_name: str) -> dict[str, str] | None:
            matrix_path = repo_root / "local_dataset" / "dataset" / f"{matrix_name}.mtx"
            if not matrix_path.exists():
                return None
            matrix_diag_path = Path(tmpdir) / f"{matrix_name}_selector_diagnostics.csv"
            matrix_diag_cmd = [
                str(benchmark),
                "--matrix",
                str(matrix_path),
                "--n",
                "128",
                "--csv",
                str(matrix_diag_path),
                "--selector-diagnostics",
                "--fast-matrix-market",
            ]
            completed = subprocess.run(
                matrix_diag_cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
            )
            if completed.returncode != 0:
                print(completed.stdout, file=sys.stderr)
                raise SystemExit(completed.returncode)
            matrix_rows = list(csv.DictReader(matrix_diag_path.open(newline="")))
            if len(matrix_rows) != 1:
                print(
                    f"{matrix_name} selector-diagnostics emitted {len(matrix_rows)} rows",
                    file=sys.stderr,
                )
                raise SystemExit(1)
            return matrix_rows[0]

        tube1 = repo_root / "local_dataset" / "dataset" / "tube1.mtx"
        if tube1.exists():
            tube1_diag = run_matrix_diagnostics("tube1")
            if tube1_diag.get("selected_path") != "vector-row-tc":
                print(
                    "tube1 compact-boundary selector chose "
                    f"{tube1_diag.get('selected_path')}, expected vector-row-tc",
                    file=sys.stderr,
                )
                return 1
            if "compact_boundary_vector_row_candidate;" not in tube1_diag.get("notes", ""):
                print(
                    f"tube1 selector notes missing compact boundary marker: {tube1_diag.get('notes')}",
                    file=sys.stderr,
                )
                return 1

        heart3 = repo_root / "local_dataset" / "dataset" / "heart3.mtx"
        if heart3.exists():
            heart3_diag = run_matrix_diagnostics("heart3")
            if heart3_diag.get("selected_path") == "tf32-window-tc":
                if heart3_diag.get("tf32_column_storage_bits") != "16":
                    print(
                        "heart3 TF32-window diagnostics should use u16 columns, got "
                        f"{heart3_diag.get('tf32_column_storage_bits')}",
                        file=sys.stderr,
                    )
                    return 1
                if heart3_diag.get("tf32_dense_b_layout") != "packed-n128-float4":
                    print(
                        "heart3 TF32-window diagnostics should use packed N=128 dense-B layout, got "
                        f"{heart3_diag.get('tf32_dense_b_layout')}",
                        file=sys.stderr,
                    )
                    return 1
                try:
                    metadata_bytes = int(heart3_diag.get("metadata_bytes", ""))
                    runtime_metadata_bytes = int(
                        heart3_diag.get("runtime_metadata_bytes", "")
                    )
                    diagnostic_metadata_bytes = int(
                        heart3_diag.get("diagnostic_metadata_bytes", "")
                    )
                    column_bytes = int(heart3_diag.get("tf32_column_bytes", ""))
                    repack_bytes = int(heart3_diag.get("tf32_dense_b_repack_bytes", ""))
                except ValueError:
                    print(
                        f"heart3 missing numeric TF32 metadata diagnostics: {heart3_diag}",
                        file=sys.stderr,
                    )
                    return 1
                if (
                    metadata_bytes <= 0
                    or runtime_metadata_bytes <= 0
                    or diagnostic_metadata_bytes != 0
                    or column_bytes <= 0
                    or repack_bytes <= 0
                ):
                    print(
                        f"heart3 TF32 metadata diagnostics should be positive: {heart3_diag}",
                        file=sys.stderr,
                    )
                    return 1

        for matrix_name in ("c-73", "sx-superuser"):
            low_density_diag = run_matrix_diagnostics(matrix_name)
            if low_density_diag is None:
                continue
            if low_density_diag.get("selected_path") != "cuda-warp-tiled":
                print(
                    f"{matrix_name} selector chose {low_density_diag.get('selected_path')}, "
                    "expected cuda-warp-tiled low-density escape",
                    file=sys.stderr,
                )
                return 1
            if low_density_diag.get("selector_v4_reason") != "low_density_cuda_subwarp8_escape":
                print(
                    f"{matrix_name} selector reason {low_density_diag.get('selector_v4_reason')}, "
                    "expected low_density_cuda_subwarp8_escape",
                    file=sys.stderr,
                )
                return 1
            if low_density_diag.get("cuda_row_kernel") != "subwarp8":
                print(
                    f"{matrix_name} cuda_row_kernel {low_density_diag.get('cuda_row_kernel')}, "
                    "expected subwarp8",
                    file=sys.stderr,
                )
                return 1
            if low_density_diag.get("cuda_row_kernel_eligible") != "1":
                print(
                    f"{matrix_name} should be eligible for N=128 row kernel diagnostics: "
                    f"{low_density_diag}",
                    file=sys.stderr,
                )
                return 1
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
