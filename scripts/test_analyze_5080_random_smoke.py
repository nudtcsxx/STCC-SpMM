#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path


RESULT_FIELDS = [
    "GPU名", "matrix名", "算法名", "N", "预处理算法名", "预处理时间ms",
    "kernel时间ms", "端到端时间", "correctness_status", "matrix_path",
]
BASELINE_FIELDS = [*RESULT_FIELDS, "notes"]
MANIFEST_FIELDS = [
    "bucket", "declared_nnz", "random_order", "matrix_name", "matrix_path",
    "N32_status", "N128_status", "accepted", "failure_reason",
]


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def result_row(matrix: str, n_value: int, preprocess: float, kernel: float) -> dict[str, object]:
    return {
        "GPU名": "NVIDIA GeForce RTX 5080", "matrix名": matrix,
        "算法名": "STCC-SpMM", "N": n_value, "预处理算法名": "STCC-SpMM",
        "预处理时间ms": preprocess, "kernel时间ms": kernel,
        "端到端时间": preprocess + kernel, "correctness_status": "pass",
        "matrix_path": f"/dataset/{matrix}.mtx",
    }


def baseline_row(
    matrix: str, n_value: int, algorithm: str, variant: str,
    preprocess: float, kernel: float, status: str = "pass",
) -> dict[str, object]:
    row = result_row(matrix, n_value, preprocess, kernel)
    row.update(
        {"算法名": algorithm, "预处理算法名": variant,
         "correctness_status": status, "notes": "fixture"}
    )
    return row


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: test_analyze_5080_random_smoke.py <analyzer>", file=sys.stderr)
        return 2
    analyzer = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="stcc-smoke-analysis-test-") as tmpdir:
        root = Path(tmpdir)
        result_dir = root / "result"
        result_dir.mkdir()
        matrices = {"small": "small_ok", "medium": "medium_ok", "large": "large_ok"}
        accepted = [
            result_row(matrix, n_value, 10.0, 2.0)
            for matrix in matrices.values() for n_value in (32, 128)
        ]
        attempts = [*accepted, result_row("small_failed", 32, 11.0, 3.0)]
        write_csv(result_dir / "accepted_results.csv", RESULT_FIELDS, accepted)
        write_csv(result_dir / "all_attempts.csv", RESULT_FIELDS, attempts)
        manifest = [
            {
                "bucket": bucket, "declared_nnz": (index + 1) * 100000,
                "random_order": 1, "matrix_name": matrix,
                "matrix_path": f"/dataset/{matrix}.mtx", "N32_status": "pass",
                "N128_status": "pass", "accepted": "1", "failure_reason": "",
            }
            for index, (bucket, matrix) in enumerate(matrices.items())
        ]
        manifest.append({
            "bucket": "small", "declared_nnz": 200000, "random_order": 2,
            "matrix_name": "small_failed", "matrix_path": "/dataset/small_failed.mtx",
            "N32_status": "correctness_fail", "N128_status": "pass",
            "accepted": "0", "failure_reason": "fixture failure",
        })
        write_csv(result_dir / "sampling_manifest.csv", MANIFEST_FIELDS, manifest)
        metadata = {
            "status": "complete", "gpu_name": "NVIDIA GeForce RTX 5080",
            "started_utc": "2026-09-19T00:00:00+00:00",
            "finished_utc": "2026-09-19T00:01:00+00:00", "binary_sha256": "abc",
            "configuration": {
                "target_per_bucket": 1, "seed": 20260919, "mode": "panel-hybrid",
                "warmup": 10, "repeat": 10, "timeout_seconds": 300,
            },
        }
        (result_dir / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

        baseline: list[dict[str, object]] = []
        for matrix in matrices.values():
            for n_value in (32, 128):
                baseline.extend([
                    baseline_row(matrix, n_value, "cuSPARSE", "", 20.0, 4.0),
                    baseline_row(matrix, n_value, "MP-SpMM", "Adjacent-cuda", 30.0, 6.0),
                    baseline_row(matrix, n_value, "MP-SpMM", "Iterative-cuda", 15.0, 3.0),
                    baseline_row(matrix, n_value, "MP-SpMM", "Maximum", 25.0, 5.0),
                ])
        baseline.append(baseline_row("small_ok", 32, "RoDe", "", 1.0, 1.0, "运行失败"))
        baseline_path = root / "baseline.csv"
        write_csv(baseline_path, BASELINE_FIELDS, baseline)

        completed = subprocess.run(
            [sys.executable, str(analyzer), "--result-dir", str(result_dir),
             "--baseline-csv", str(baseline_path)],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=30, check=False,
        )
        if completed.returncode != 0:
            print(completed.stdout, file=sys.stderr)
            return completed.returncode
        with (result_dir / "baseline_comparison_summary.csv").open(
            encoding="utf-8", newline=""
        ) as source:
            summary = list(csv.DictReader(source))
        fastest_kernel = next(
            row for row in summary
            if row["scope"] == "overall" and row["baseline_label"] == "FASTEST_AVAILABLE"
            and row["metric"] == "kernel"
        )
        if fastest_kernel["pair_count"] != "6" or float(fastest_kernel["speedup_geomean"]) != 1.5:
            print(f"wrong fastest summary: {fastest_kernel}", file=sys.stderr)
            return 1
        adjacent = next(
            row for row in summary
            if row["scope"] == "overall" and row["baseline_label"] == "MP-SpMM/Adjacent-cuda"
            and row["metric"] == "preprocess"
        )
        if float(adjacent["speedup_geomean"]) != 3.0 or adjacent["stcc_win_count"] != "6":
            print(f"wrong MP variant summary: {adjacent}", file=sys.stderr)
            return 1
        report = (result_dir / "EXPERIMENT_REPORT.md").read_text(encoding="utf-8")
        if "small_failed" not in report or "不同运行批次" not in report:
            print("report omitted failure or comparison caveat", file=sys.stderr)
            return 1
        for name in (
            "baseline_comparison_by_case.csv", "baseline_comparison_summary.csv",
            "stcc_performance_summary.csv", "EXPERIMENT_REPORT.md",
        ):
            if not (result_dir / name).is_file():
                print(f"missing output: {name}", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
