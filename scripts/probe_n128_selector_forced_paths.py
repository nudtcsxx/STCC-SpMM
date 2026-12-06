#!/usr/bin/env python3
"""Run bounded forced selected-path probes for the N=128 selector ledger."""

from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence


DEFAULT_PATHS = (
    "padded-sptc",
    "vector-row-tc",
    "scaled-vector-row-tc",
    "tf32-window-tc",
    "cuda-warp-tiled",
)

TRUTHY = {"1", "true", "yes", "ok", "pass"}

DIAGNOSTIC_SUMMARY_FIELDS = (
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
)


def empty_diagnostic_summary(status: str = "") -> Dict[str, str]:
    summary = {field: "" for field in DIAGNOSTIC_SUMMARY_FIELDS}
    summary["diagnostics_status"] = status
    return summary


def diagnostic_summary_from_row(row: Dict[str, str], status: str) -> Dict[str, str]:
    summary = empty_diagnostic_summary(status)
    for field in DIAGNOSTIC_SUMMARY_FIELDS:
        if field == "diagnostics_status":
            continue
        summary[field] = row.get(field, "")
    return summary


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def as_float(value: str, field: str, matrix: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{matrix}: {field} is not numeric: {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{matrix}: {field} is not finite: {value!r}")
    return parsed


def current_speedup(row: Dict[str, str]) -> float:
    value = row.get("current_speedup") or row.get("projection_speedup") or ""
    return as_float(value, "current_speedup", row.get("matrix", "<unknown>"))


def gmean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot compute gmean of empty values")
    if any(value <= 0.0 for value in values):
        raise ValueError("gmean values must be positive")
    return math.exp(sum(math.log(value) for value in values) / len(values))


def run_command(cmd: Sequence[str], log_path: Path, timeout_sec: float | None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        completed = subprocess.run(
            list(cmd),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        log_path.write_text(
            stdout + f"\nTIMEOUT after {timeout_sec:.3g}s\n",
            encoding="utf-8",
            errors="replace",
        )
        return 124
    log_path.write_text(completed.stdout, encoding="utf-8", errors="replace")
    return completed.returncode


def selected_row(path: Path) -> Dict[str, str] | None:
    rows = read_csv(path)
    for row in rows:
        if row.get("method") == "STCC_selected":
            return row
    return None


def correctness_passed(row: Dict[str, str] | None) -> bool:
    if row is None:
        return False
    return str(row.get("correctness_within_tolerance", "")).strip().lower() in TRUTHY


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)


def read_matrix_names(path: Path) -> List[str]:
    names: List[str] = []
    with path.open(newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        if "matrix" in sample.splitlines()[0].split(","):
            for row in csv.DictReader(handle):
                name = row.get("matrix", "").strip()
                if name and not name.startswith("#"):
                    names.append(name)
        else:
            for line in handle:
                name = line.strip()
                if name and not name.startswith("#"):
                    names.append(name.split(",")[0].strip())
    return names


def select_candidates(
    ledger_rows: Sequence[Dict[str, str]],
    candidate_class: str,
    matrix_names: Sequence[str],
    sort_key: str,
    sort_order: str,
    offset: int,
    limit: int,
) -> List[Dict[str, str]]:
    rows_by_matrix = {row["matrix"]: row for row in ledger_rows if row.get("N") == "128"}
    if matrix_names:
        missing = [name for name in matrix_names if name not in rows_by_matrix]
        if missing:
            raise SystemExit("matrix names not found in N=128 ledger: " + ", ".join(missing))
        candidates = [rows_by_matrix[name] for name in matrix_names]
    else:
        candidates = list(rows_by_matrix.values())
        if candidate_class != "all":
            candidates = [row for row in candidates if row.get("candidate_class") == candidate_class]

        def key(row: Dict[str, str]) -> object:
            if sort_key == "loss-to-parity":
                return as_float(row["loss_to_parity_log"], "loss_to_parity_log", row["matrix"])
            if sort_key == "current-speedup":
                return current_speedup(row)
            if sort_key == "matrix":
                return row["matrix"]
            raise AssertionError(f"unhandled sort key: {sort_key}")

        candidates.sort(key=key, reverse=(sort_order == "desc"))
    return candidates[offset : offset + limit]


def build_benchmark_cmd(
    benchmark: Path,
    matrix_path: Path,
    output_csv: Path,
    repeat: int,
    reference_repeat: int,
    forced_path: str,
) -> List[str]:
    cmd = [
        str(benchmark),
        "--matrix",
        str(matrix_path),
        "--n",
        "128",
        "--repeat",
        str(repeat),
        "--reference-repeat",
        str(reference_repeat),
        "--csv",
        str(output_csv),
        "--enable-sptc-candidates",
        "--enable-vector-row-tc",
        "--enable-STCC-selector",
        "--selector-only",
        "--skip-cusparse",
        "--fast-matrix-market",
    ]
    if forced_path != "selected":
        cmd.extend(["--force-STCC-selected-path", forced_path])
    return cmd


def build_diagnostic_cmd(
    benchmark: Path,
    matrix_path: Path,
    output_csv: Path,
    forced_path: str,
) -> List[str]:
    cmd = [
        str(benchmark),
        "--matrix",
        str(matrix_path),
        "--n",
        "128",
        "--csv",
        str(output_csv),
        "--selector-diagnostics",
        "--fast-matrix-market",
    ]
    if forced_path != "selected":
        cmd.extend(["--force-STCC-selected-path", forced_path])
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--matrix-root", type=Path, default=Path("local_dataset/dataset"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "maximum rows to probe; defaults to all explicitly listed matrices "
            "or 3 ledger-selected rows"
        ),
    )
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--reference-repeat", type=int, default=1)
    parser.add_argument("--paths", nargs="+", default=list(DEFAULT_PATHS))
    parser.add_argument(
        "--candidate-class",
        default="needs-forced-path-probe",
        help="ledger candidate_class to probe, or 'all' to disable the class filter",
    )
    parser.add_argument(
        "--sort-key",
        choices=("loss-to-parity", "current-speedup", "matrix"),
        default="loss-to-parity",
        help="ordering used when --matrix/--matrix-list are not provided",
    )
    parser.add_argument(
        "--sort-order",
        choices=("asc", "desc"),
        default="desc",
        help="ordering direction used with --sort-key",
    )
    parser.add_argument(
        "--matrix",
        action="append",
        default=[],
        help="matrix name to probe; can be repeated and preserves the provided order",
    )
    parser.add_argument(
        "--matrix-list",
        type=Path,
        help="text or CSV file of matrix names to probe; CSV files may use a matrix column",
    )
    parser.add_argument(
        "--command-timeout-sec",
        type=float,
        default=0.0,
        help="optional timeout for each diagnostics or benchmark subprocess; 0 disables it",
    )
    args = parser.parse_args()

    if args.offset < 0:
        raise SystemExit("--offset must be nonnegative")
    if args.command_timeout_sec < 0.0:
        raise SystemExit("--command-timeout-sec must be nonnegative")
    if not args.benchmark.exists():
        raise SystemExit(f"benchmark not found: {args.benchmark}")
    timeout_sec = args.command_timeout_sec if args.command_timeout_sec > 0.0 else None

    matrix_names = list(args.matrix)
    if args.matrix_list is not None:
        matrix_names.extend(read_matrix_names(args.matrix_list))
    limit = args.limit
    if limit is None:
        limit = len(matrix_names) if matrix_names else 3
    if limit <= 0:
        raise SystemExit("--limit must be positive")

    ledger_rows = read_csv(args.ledger)
    selected = select_candidates(
        ledger_rows,
        args.candidate_class,
        matrix_names,
        args.sort_key,
        args.sort_order,
        args.offset,
        limit,
    )
    if not selected:
        raise SystemExit("no candidate rows selected")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.output_dir / "raw"
    probe_rows: List[Dict[str, object]] = []
    best_by_matrix: Dict[str, Dict[str, object]] = {}

    for row in selected:
        matrix = row["matrix"]
        matrix_path = args.matrix_root / f"{matrix}.mtx"
        if not matrix_path.exists() or not os.access(matrix_path, os.R_OK):
            reason = (
                f"missing_matrix:{matrix_path}"
                if not matrix_path.exists()
                else f"unreadable_matrix:{matrix_path}"
            )
            probe_rows.append(
                {
                    "matrix": matrix,
                    "forced_path": "",
                    "status": "blocked",
                    "reason": reason,
                    "current_speedup": row.get("current_speedup") or row.get("projection_speedup", ""),
                    "baseline_kernel_time_ms": row.get("baseline_kernel_time_ms", ""),
                    "forced_kernel_time_ms": "",
                    "forced_speedup_over_best_external": "",
                    "correctness_pass": 0,
                    "selected_path": "",
                    "output_csv": "",
                    "diagnostics_csv": "",
                    "log_path": "",
                    **empty_diagnostic_summary("blocked"),
                }
            )
            continue

        paths = list(dict.fromkeys(["selected"] + list(args.paths)))
        for forced_path in paths:
            stem = f"{safe_name(matrix)}_n128_{safe_name(forced_path)}"
            out_csv = raw_dir / f"{stem}.csv"
            log_path = raw_dir / f"{stem}.log"
            diag_csv = raw_dir / f"{stem}_diagnostics.csv"
            diag_log = raw_dir / f"{stem}_diagnostics.log"

            diag_code = run_command(
                build_diagnostic_cmd(args.benchmark, matrix_path, diag_csv, forced_path),
                diag_log,
                timeout_sec,
            )
            selected_path = ""
            diagnostic_summary = empty_diagnostic_summary(
                "ok" if diag_code == 0 else f"diagnostics_exit_{diag_code}"
            )
            if diag_code == 0 and diag_csv.exists() and diag_csv.stat().st_size > 0:
                diag_rows = read_csv(diag_csv)
                if diag_rows:
                    selected_path = diag_rows[0].get("selected_path", "")
                    diagnostic_summary = diagnostic_summary_from_row(diag_rows[0], "ok")
            elif diag_code == 0:
                diagnostic_summary = empty_diagnostic_summary("missing_diagnostics_row")

            code = run_command(
                build_benchmark_cmd(
                    args.benchmark,
                    matrix_path,
                    out_csv,
                    args.repeat,
                    args.reference_repeat,
                    forced_path,
                ),
                log_path,
                timeout_sec,
            )
            result_row = selected_row(out_csv) if code == 0 and out_csv.exists() else None
            ok = correctness_passed(result_row)
            baseline_ms = as_float(row["baseline_kernel_time_ms"], "baseline_kernel_time_ms", matrix)
            forced_ms = as_float(result_row["kernel_time_ms"], "kernel_time_ms", matrix) if result_row else math.nan
            forced_speedup = baseline_ms / forced_ms if ok and forced_ms > 0.0 else math.nan
            status = "ok" if code == 0 and ok else "fail"
            reason = ""
            if code != 0:
                reason = f"benchmark_exit_{code}"
            elif result_row is None:
                reason = "missing_STCC_selected_row"
            elif not ok:
                reason = "correctness_failed"

            summary = {
                "matrix": matrix,
                "forced_path": forced_path,
                "status": status,
                "reason": reason,
                "current_speedup": row.get("current_speedup") or row.get("projection_speedup", ""),
                "baseline_name": row.get("baseline_name", ""),
                "baseline_kernel_time_ms": row.get("baseline_kernel_time_ms", ""),
                "forced_kernel_time_ms": f"{forced_ms:.12g}" if math.isfinite(forced_ms) else "",
                "forced_speedup_over_best_external": f"{forced_speedup:.12g}" if math.isfinite(forced_speedup) else "",
                "correctness_pass": 1 if ok else 0,
                "selected_path": selected_path,
                "output_csv": str(out_csv),
                "diagnostics_csv": str(diag_csv),
                "log_path": str(log_path),
                **diagnostic_summary,
            }
            probe_rows.append(summary)
            if ok and math.isfinite(forced_speedup):
                current_best = best_by_matrix.get(matrix)
                if current_best is None or forced_speedup > float(str(current_best["forced_speedup_over_best_external"])):
                    best_by_matrix[matrix] = summary

    fields = (
        "matrix",
        "forced_path",
        "status",
        "reason",
        "current_speedup",
        "baseline_name",
        "baseline_kernel_time_ms",
        "forced_kernel_time_ms",
        "forced_speedup_over_best_external",
        "correctness_pass",
        "selected_path",
        "output_csv",
        "diagnostics_csv",
        "log_path",
        *DIAGNOSTIC_SUMMARY_FIELDS,
    )
    write_csv(args.output_dir / "n128_forced_path_probe_summary.csv", probe_rows, fields)

    speedups = [current_speedup(row) for row in ledger_rows if row.get("N") == "128"]
    current_by_matrix = {row["matrix"]: current_speedup(row) for row in ledger_rows if row.get("N") == "128"}
    projected_by_matrix = dict(current_by_matrix)
    improved: List[Dict[str, object]] = []
    for matrix, best in best_by_matrix.items():
        best_speedup = float(str(best["forced_speedup_over_best_external"]))
        current = current_by_matrix[matrix]
        if best_speedup > current:
            projected_by_matrix[matrix] = best_speedup
            improved.append(
                {
                    "matrix": matrix,
                    "best_forced_path": best["forced_path"],
                    "current_speedup": f"{current:.12g}",
                    "best_forced_speedup": f"{best_speedup:.12g}",
                    "log_gmean_delta": f"{math.log(best_speedup) - math.log(current):.12g}",
                }
            )
    write_csv(
        args.output_dir / "n128_forced_path_improvements.csv",
        improved,
        ("matrix", "best_forced_path", "current_speedup", "best_forced_speedup", "log_gmean_delta"),
    )
    projected_gmean = gmean(list(projected_by_matrix.values()))
    current_gmean = gmean(speedups)

    reported_paths = list(dict.fromkeys(["selected"] + list(args.paths)))
    lines = [
        "# N=128 Forced Selected-Path Probe",
        "",
        f"- Candidate rows probed: `{len(selected)}`",
        f"- Forced paths per row: `{', '.join(reported_paths)}`",
        f"- Current full-population gmean: `{current_gmean:.12g}`",
        f"- Projected gmean replacing only improved probed rows: `{projected_gmean:.12g}`",
        f"- Improved probed rows: `{len(improved)}`",
        "",
        "## Improved Rows",
        "",
    ]
    if improved:
        for item in improved:
            lines.append(
                "- `{matrix}` `{best_forced_path}`: `{current_speedup}` -> `{best_forced_speedup}` "
                "delta-log `{log_gmean_delta}`".format(**item)
            )
    else:
        lines.append("- None.")
    (args.output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        "PASS probed {rows} rows; improved={improved}; projected_gmean={gmean:.12g}".format(
            rows=len(selected),
            improved=len(improved),
            gmean=projected_gmean,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
