#!/usr/bin/env python3
"""Smoke-test N=128 forced-path probe summary diagnostics without CUDA."""

from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
from pathlib import Path


DIAGNOSTIC_FIELDS = {
    "diagnostics_status",
    "selector_ms",
    "format_ms",
    "selector_v4_reason",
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
    "tf32_dense_b_layout",
    "tf32_dense_b_repack_bytes",
    "cuda_row_kernel",
    "cuda_row_kernel_eligible",
    "cuda_row_warp4_candidate",
    "cuda_row_sparse_near_square_output",
    "cuda_row_task_avg_nnz",
    "cuda_row_task_max_nnz",
    "cuda_row_accumulating_task_ratio",
    "tf32_adaptive_should_build",
    "tf32_adaptive_use_groups",
    "tf32_adaptive_group_count",
    "tf32_adaptive_max_tiles_per_group",
    "tf32_adaptive_avg_tiles_per_group",
    "tf32_adaptive_avg_tiles_per_window",
}


def write_fake_benchmark(path: Path) -> None:
    path.write_text(
        """#!/usr/bin/env python3
import csv
import sys
from pathlib import Path

args = sys.argv[1:]

def value_after(flag):
    index = args.index(flag)
    return args[index + 1]

csv_path = Path(value_after('--csv'))
forced = 'selected'
if '--force-STCC-selected-path' in args:
    forced = value_after('--force-STCC-selected-path')
selected_path = 'tf32-window-tc' if forced == 'selected' else forced
csv_path.parent.mkdir(parents=True, exist_ok=True)
if '--selector-diagnostics' in args:
    fields = [
        'matrix','M','K','N','nnz','selected_path','forced_path','selector_ms','format_ms',
        'selector_v4_reason','selector_v4_selected_score',
        'selector_v4_score_cuda_warp_tiled','selector_v4_score_cuda_subwarp8',
        'selector_v4_score_tf32_window','selector_v4_score_vector_row_tc',
        'selector_v4_score_padded_sptc','metadata_bytes','runtime_metadata_bytes',
        'diagnostic_metadata_bytes','tf32_column_storage_bits',
        'tf32_column_bytes','tf32_dense_b_layout','tf32_dense_b_repack_bytes',
        'cuda_row_kernel','cuda_row_kernel_eligible',
        'cuda_row_warp4_candidate','cuda_row_sparse_near_square_output',
        'cuda_row_task_avg_nnz','cuda_row_task_max_nnz','cuda_row_accumulating_task_ratio',
        'tf32_adaptive_should_build','tf32_adaptive_use_groups','tf32_adaptive_group_count',
        'tf32_adaptive_max_tiles_per_group','tf32_adaptive_avg_tiles_per_group',
        'tf32_adaptive_avg_tiles_per_window'
    ]
    row = {
        'matrix':'toy','M':'4','K':'4','N':'128','nnz':'4','selected_path':selected_path,
        'forced_path':'none' if forced == 'selected' else forced,
        'selector_ms':'0.125','format_ms':'0.5','selector_v4_reason':'smoke_reason',
        'selector_v4_selected_score':'91','selector_v4_score_cuda_warp_tiled':'1',
        'selector_v4_score_cuda_subwarp8':'64','selector_v4_score_tf32_window':'91',
        'selector_v4_score_vector_row_tc':'0','selector_v4_score_padded_sptc':'0',
        'metadata_bytes':'2048','runtime_metadata_bytes':'1536',
        'diagnostic_metadata_bytes':'512','tf32_column_storage_bits':'16',
        'tf32_column_bytes':'256','tf32_dense_b_layout':'packed-n128-float4',
        'tf32_dense_b_repack_bytes':'2048',
        'cuda_row_kernel':'subwarp8','cuda_row_kernel_eligible':'1',
        'cuda_row_warp4_candidate':'1','cuda_row_sparse_near_square_output':'1',
        'cuda_row_task_avg_nnz':'7.5','cuda_row_task_max_nnz':'8',
        'cuda_row_accumulating_task_ratio':'0','tf32_adaptive_should_build':'1',
        'tf32_adaptive_use_groups':'1','tf32_adaptive_group_count':'3',
        'tf32_adaptive_max_tiles_per_group':'16','tf32_adaptive_avg_tiles_per_group':'8',
        'tf32_adaptive_avg_tiles_per_window':'24'
    }
    with csv_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)
else:
    fields = ['matrix','M','K','N','nnz','method','kernel_time_ms','correctness_within_tolerance']
    kernel_ms = '2.0' if forced == 'selected' else '1.0'
    with csv_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            'matrix':'toy','M':'4','K':'4','N':'128','nnz':'4','method':'STCC_selected',
            'kernel_time_ms':kernel_ms,'correctness_within_tolerance':'1'
        })
""",
        encoding="utf-8",
    )
    path.chmod(0o755)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: test_n128_probe_summary_smoke.py <repo-root>", file=sys.stderr)
        return 2
    repo_root = Path(sys.argv[1]).resolve()
    if not (repo_root / "scripts" / "probe_n128_selector_forced_paths.py").exists() and (
        repo_root / "STCC-SpMM" / "scripts" / "probe_n128_selector_forced_paths.py"
    ).exists():
        repo_root = repo_root / "STCC-SpMM"
    script = repo_root / "scripts" / "probe_n128_selector_forced_paths.py"
    if not script.exists():
        print(f"probe script not found: {script}", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        matrix_root = tmpdir / "matrices"
        matrix_root.mkdir()
        (matrix_root / "toy.mtx").write_text(
            "%%MatrixMarket matrix coordinate real general\n4 4 4\n1 1 1\n2 2 1\n3 3 1\n4 4 1\n",
            encoding="utf-8",
        )
        (matrix_root / "toy2.mtx").write_text(
            "%%MatrixMarket matrix coordinate real general\n4 4 4\n1 1 1\n2 2 1\n3 3 1\n4 4 1\n",
            encoding="utf-8",
        )
        ledger = tmpdir / "ledger.csv"
        with ledger.open("w", newline="") as handle:
            fields = [
                "matrix",
                "N",
                "candidate_class",
                "loss_to_parity_log",
                "current_speedup",
                "baseline_kernel_time_ms",
                "baseline_name",
            ]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerow(
                {
                    "matrix": "toy",
                    "N": "128",
                    "candidate_class": "needs-forced-path-probe",
                    "loss_to_parity_log": "1.0",
                    "current_speedup": "0.5",
                    "baseline_kernel_time_ms": "2.0",
                    "baseline_name": "unit_baseline",
                }
            )
            writer.writerow(
                {
                    "matrix": "toy2",
                    "N": "128",
                    "candidate_class": "needs-forced-path-probe",
                    "loss_to_parity_log": "0.5",
                    "current_speedup": "0.5",
                    "baseline_kernel_time_ms": "2.0",
                    "baseline_name": "unit_baseline",
                }
            )
        benchmark = tmpdir / "fake_STCC_benchmark.py"
        write_fake_benchmark(benchmark)
        out_dir = tmpdir / "probe"
        cmd = [
            sys.executable,
            str(script),
            "--ledger",
            str(ledger),
            "--benchmark",
            str(benchmark),
            "--matrix-root",
            str(matrix_root),
            "--output-dir",
            str(out_dir),
            "--limit",
            "1",
            "--repeat",
            "1",
            "--reference-repeat",
            "1",
            "--paths",
            "selected",
            "cuda-warp-tiled",
        ]
        completed = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if completed.returncode != 0:
            print(completed.stdout, file=sys.stderr)
            return completed.returncode
        summary_path = out_dir / "n128_forced_path_probe_summary.csv"
        rows = list(csv.DictReader(summary_path.open(newline="")))
        if len(rows) != 2:
            print(f"expected selected + cuda-warp-tiled rows, got {len(rows)}", file=sys.stderr)
            return 1
        missing = DIAGNOSTIC_FIELDS - set(rows[0])
        if missing:
            print(f"summary missing diagnostic fields: {sorted(missing)}", file=sys.stderr)
            return 1
        selected = next(row for row in rows if row["forced_path"] == "selected")
        forced = next(row for row in rows if row["forced_path"] == "cuda-warp-tiled")
        if selected["diagnostics_status"] != "ok" or forced["diagnostics_status"] != "ok":
            print(f"unexpected diagnostics status: {rows}", file=sys.stderr)
            return 1
        if selected["selector_ms"] != "0.125" or selected["format_ms"] != "0.5":
            print(f"selector/format diagnostics not propagated: {selected}", file=sys.stderr)
            return 1
        if selected["selector_v4_reason"] != "smoke_reason":
            print(f"selector_v4_reason not propagated: {selected}", file=sys.stderr)
            return 1
        if selected["cuda_row_kernel"] != "subwarp8":
            print(f"cuda_row_kernel not propagated: {selected}", file=sys.stderr)
            return 1
        if (
            selected["metadata_bytes"] != "2048"
            or selected["runtime_metadata_bytes"] != "1536"
            or selected["diagnostic_metadata_bytes"] != "512"
            or selected["tf32_column_storage_bits"] != "16"
            or selected["tf32_column_bytes"] != "256"
            or selected["tf32_dense_b_layout"] != "packed-n128-float4"
            or selected["tf32_dense_b_repack_bytes"] != "2048"
        ):
            print(f"TF32 metadata/layout diagnostics not propagated: {selected}", file=sys.stderr)
            return 1
        if forced["selected_path"] != "cuda-warp-tiled":
            print(f"forced diagnostic selected_path mismatch: {forced}", file=sys.stderr)
            return 1
        if float(forced["forced_speedup_over_best_external"]) <= float(selected["forced_speedup_over_best_external"]):
            print("forced speedup should exceed selected in smoke", file=sys.stderr)
            return 1

        matrix_list = tmpdir / "matrix-list.txt"
        matrix_list.write_text("toy\ntoy2\n", encoding="utf-8")
        matrix_list_out_dir = tmpdir / "probe-matrix-list"
        matrix_list_cmd = [
            sys.executable,
            str(script),
            "--ledger",
            str(ledger),
            "--benchmark",
            str(benchmark),
            "--matrix-root",
            str(matrix_root),
            "--output-dir",
            str(matrix_list_out_dir),
            "--matrix-list",
            str(matrix_list),
            "--repeat",
            "1",
            "--reference-repeat",
            "1",
            "--paths",
            "selected",
        ]
        completed = subprocess.run(
            matrix_list_cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        if completed.returncode != 0:
            print(completed.stdout, file=sys.stderr)
            return completed.returncode
        matrix_list_rows = list(
            csv.DictReader((matrix_list_out_dir / "n128_forced_path_probe_summary.csv").open(newline=""))
        )
        if len(matrix_list_rows) != 2:
            print(
                "--matrix-list without --limit should probe every listed matrix; "
                f"got {len(matrix_list_rows)} rows",
                file=sys.stderr,
            )
            return 1
        if {row["matrix"] for row in matrix_list_rows} != {"toy", "toy2"}:
            print(f"unexpected matrix-list rows: {matrix_list_rows}", file=sys.stderr)
            return 1
    print("n128 probe summary smoke: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
