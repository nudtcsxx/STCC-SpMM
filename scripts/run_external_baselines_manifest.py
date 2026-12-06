#!/usr/bin/env python3
"""Run external SpMM baselines over a SuiteSparse manifest and aggregate CSV rows."""

from __future__ import annotations

import argparse
import csv
import os
import signal
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


OOM_MARKERS = (
    "out of memory",
    "cuda_error_out_of_memory",
    "cublas_status_alloc_failed",
    "cusparse_status_alloc_failed",
    "std::bad_alloc",
    "bad allocation",
    "killed",
)
NO_SUPPORTED_METHODS = "__none__"


def tail_text(path: Path, limit: int = 500) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")[-limit:].replace("\n", " | ")


def looks_like_oom(returncode: int, notes: str) -> bool:
    lowered = notes.lower()
    if any(marker in lowered for marker in OOM_MARKERS):
        return True
    return returncode in {137, -signal.SIGKILL}


def read_manifest(path: Path, repo_root: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            matrix_path = Path(row.get("path", ""))
            if not matrix_path.is_absolute():
                matrix_path = repo_root / matrix_path
            row["resolved_path"] = str(matrix_path)
            try:
                row["nnz_int"] = int(row.get("nnz", "0"))
                row["rows_int"] = int(row.get("M") or row.get("rows") or 0)
                row["cols_int"] = int(row.get("K") or row.get("cols") or 0)
            except ValueError:
                continue
            rows.append(row)
    return rows


def select_cases(rows: Sequence[Dict[str, str]], args: argparse.Namespace) -> List[Dict[str, str]]:
    filtered: List[Dict[str, str]] = []
    max_n = max(args.n) if args.n else 0
    for row in rows:
        path = Path(row["resolved_path"])
        if args.require_existing and not path.exists():
            continue
        if args.max_nnz and row["nnz_int"] > args.max_nnz:
            continue
        if args.max_rows and row["rows_int"] > args.max_rows:
            continue
        if args.max_cols and row["cols_int"] > args.max_cols:
            continue
        if args.max_output_elems and row["rows_int"] * max_n > args.max_output_elems:
            continue
        filtered.append(row)
    filtered.sort(key=lambda row: (row["nnz_int"], row["rows_int"], row.get("matrix", "")))
    if args.offset:
        filtered = filtered[args.offset :]
    if args.limit:
        filtered = filtered[: args.limit]
    return filtered


def append_csv(output: Path, input_csv: Path) -> int:
    if not input_csv.exists():
        return 0
    with input_csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames or []
    if not rows:
        return 0
    exists = output.exists()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def read_status_rows(path: Path) -> Dict[Tuple[str, int], Dict[str, str]]:
    rows: Dict[Tuple[str, int], Dict[str, str]] = {}
    if not path.exists():
        return rows
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            matrix = row.get("matrix", "")
            try:
                n_value = int(row.get("N", ""))
            except ValueError:
                continue
            if matrix:
                rows[(matrix, n_value)] = row
    return rows


def read_skip_cases(path: Optional[Path], scope: str) -> Dict[Tuple[str, Optional[int]], str]:
    skips: Dict[Tuple[str, Optional[int]], str] = {}
    if not path:
        return skips
    if not path.exists():
        raise FileNotFoundError(path)
    scope = scope.strip().lower()
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            row_scope = (row.get("scope") or "all").strip().lower()
            if row_scope not in ("all", scope):
                continue
            matrix = (row.get("matrix") or "").strip()
            if not matrix:
                continue
            status = (row.get("status") or "").strip()
            reason = (row.get("reason") or row.get("notes") or "").strip()
            evidence = (row.get("evidence") or "").strip()
            note = "; ".join(part for part in (status, reason, evidence) if part) or "known failure"
            n_text = (row.get("N") or row.get("n") or "").strip().lower()
            if n_text in ("", "*", "all"):
                skips[(matrix, None)] = note
                continue
            try:
                n_value = int(n_text)
            except ValueError as exc:
                raise ValueError(f"invalid skip-case N for {matrix}: {n_text}") from exc
            skips[(matrix, n_value)] = note
    return skips


def append_status(path: Path, fields: Sequence[str], row: Dict[str, str]) -> None:
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writerow({field: row.get(field, "") for field in fields})


def write_selection(path: Path, rows: Iterable[Dict[str, str]]) -> None:
    fields = ["matrix", "path", "M", "K", "nnz", "size_bucket", "shape_bucket", "density_bucket"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def clean_external_scratch(repo_root: Path) -> None:
    scratch_dirs = (
        repo_root / "baseline/MP-SpMM/.run_spmm_once/data_root/dataset_mp_processed",
        repo_root / "baseline/SSpMM/.run_spmm_once/benchmark/dlmc-v8/minimal",
    )
    for path in scratch_dirs:
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)


def run_case(
    script: Path,
    row: Dict[str, str],
    n: int,
    output_csv: Path,
    log_path: Path,
    args: argparse.Namespace,
    run_methods: str,
) -> Dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "SAMPLE_MATRIX": row["resolved_path"],
            "FEATURE_DIM": str(n),
            "CANONICAL_CSV": str(output_csv),
            "STOP_ON_FAILURE": "0",
            "RUN_METHODS": run_methods,
        }
    )
    if args.clean_intermediate:
        env["CLEAN_INTERMEDIATE"] = "1"
    for key in ("CUDA_ARCH", "PYTHON", "MPSPMM_PYTHON", "CUDA_HOME_FOR_TORCH", "SSPMM_VEC_LEN"):
        value = getattr(args, key.lower(), None)
        if value:
            env[key] = str(value)
    start = time.perf_counter()
    timed_out = False
    with log_path.open("w") as log:
        if args.dry_run:
            log.write("DRY_RUN: " + " ".join([str(script)]) + "\n")
            returncode = 0
        else:
            proc = subprocess.Popen(
                [str(script)],
                cwd=args.repo_root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            try:
                proc.wait(timeout=args.timeout if args.timeout > 0 else None)
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=5)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                log.write(f"\nTIMEOUT after {args.timeout}s\n")
                returncode = 124
    elapsed = time.perf_counter() - start
    notes = ""
    if timed_out:
        status = "timeout"
    elif returncode != 0:
        notes = tail_text(log_path)
        if looks_like_oom(returncode, notes):
            status = "oom"
        else:
            status = f"failed:{returncode}"
    elif output_csv.exists():
        status = "ok"
    else:
        status = "no_rows"
    if status != "ok" and not notes:
        notes = tail_text(log_path)
    return {
        "matrix": row.get("matrix", Path(row["resolved_path"]).stem),
        "N": str(n),
        "status": status,
        "seconds": f"{elapsed:.3f}",
        "artifact": str(output_csv),
        "log": str(log_path),
        "notes": notes,
    }


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=root)
    parser.add_argument("--manifest", type=Path, default=Path("results/suitesparse_1000_manifest.csv"))
    parser.add_argument("--result-dir", type=Path, default=Path(os.environ.get("STCC_RESULT_ROOT", "results")))
    parser.add_argument("--output-prefix", default="external_baselines_manifest")
    parser.add_argument("--n", nargs="+", type=int, default=[32, 128])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-nnz", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--max-cols", type=int, default=0)
    parser.add_argument("--max-output-elems", type=int, default=0)
    parser.add_argument("--require-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-script", type=Path, default=Path("scripts/run_spmm_once.sh"))
    parser.add_argument("--cuda-arch")
    parser.add_argument("--python")
    parser.add_argument("--mpspmm-python")
    parser.add_argument("--cuda-home-for-torch")
    parser.add_argument("--sspmm-vec-len")
    parser.add_argument("--run-methods")
    parser.add_argument("--run-methods-n32")
    parser.add_argument("--run-methods-n128")
    parser.add_argument("--clean-intermediate", action="store_true")
    parser.add_argument(
        "--clean-scratch-after-case",
        action="store_true",
        help="Delete large generated MP-SpMM/SSpMM scratch caches after each executed case.",
    )
    parser.add_argument("--timeout", type=int, default=900, help="Per matrix/N run timeout in seconds; 0 disables.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse prior ok per-case CSV artifacts and rebuild aggregate/status outputs.",
    )
    parser.add_argument(
        "--skip-cases",
        type=Path,
        help="CSV of known failures with scope,matrix,N,status,reason,evidence columns.",
    )
    parser.add_argument("--skip-scope", default="external", help="Scope name used when matching --skip-cases rows.")
    parser.add_argument("--progress-offset", type=int, default=0)
    parser.add_argument("--progress-total", type=int, default=0)
    return parser.parse_args()


def split_methods(methods: str) -> List[str]:
    return [method.strip() for method in methods.split(",") if method.strip()]


def methods_for_case(args: argparse.Namespace, row: Dict[str, str], n: int) -> str:
    if n == 32 and args.run_methods_n32:
        methods = split_methods(args.run_methods_n32)
    elif n == 128 and args.run_methods_n128:
        methods = split_methods(args.run_methods_n128)
    elif args.run_methods:
        methods = split_methods(args.run_methods)
    else:
        methods = split_methods(os.environ.get("RUN_METHODS", "AccSpMM,SSpMM,MPSpMM,libra"))

    if row["rows_int"] != row["cols_int"]:
        methods = [method for method in methods if method.lower() not in {"accspmm", "libra"}]
    if n != 128:
        methods = [method for method in methods if method.lower() != "libra"]
    if not methods:
        return NO_SUPPORTED_METHODS
    return ",".join(methods)


def main() -> int:
    args = parse_args()
    args.repo_root = args.repo_root.resolve()
    manifest = args.manifest if args.manifest.is_absolute() else args.repo_root / args.manifest
    result_dir = args.result_dir if args.result_dir.is_absolute() else args.repo_root / args.result_dir
    run_script = args.run_script if args.run_script.is_absolute() else args.repo_root / args.run_script
    if not args.dry_run and not shutil.which(str(run_script)) and not run_script.exists():
        raise FileNotFoundError(run_script)

    log_dir = result_dir / f"{args.output_prefix}_logs"
    one_dir = result_dir / f"{args.output_prefix}_single"
    log_dir.mkdir(parents=True, exist_ok=True)
    one_dir.mkdir(parents=True, exist_ok=True)
    aggregate_csv = result_dir / f"{args.output_prefix}.csv"
    status_csv = result_dir / f"{args.output_prefix}_status.csv"
    selection_csv = result_dir / f"{args.output_prefix}_selection.csv"
    previous_status = read_status_rows(status_csv) if args.resume else {}
    skip_path = args.skip_cases
    if skip_path and not skip_path.is_absolute():
        skip_path = args.repo_root / skip_path
    skip_cases = read_skip_cases(skip_path, args.skip_scope)
    aggregate_csv.unlink(missing_ok=True)
    status_csv.unlink(missing_ok=True)

    selected = select_cases(read_manifest(manifest, args.repo_root), args)
    write_selection(selection_csv, selected)

    status_fields = ["matrix", "N", "status", "seconds", "artifact", "log", "notes"]
    with status_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=status_fields, lineterminator="\n")
        writer.writeheader()

    total_cases = len(selected) * len(args.n)
    progress_total = args.progress_total or total_cases
    progress_current = args.progress_offset

    if args.clean_scratch_after_case:
        clean_external_scratch(args.repo_root)

    for row in selected:
        matrix_name = row.get("matrix", Path(row["resolved_path"]).stem)
        for n in args.n:
            progress_current += 1
            run_methods = methods_for_case(args, row, n)
            single_csv = one_dir / f"{matrix_name}_n{n}.csv"
            log_path = log_dir / f"{matrix_name}_n{n}.log"
            skip_reason = skip_cases.get((matrix_name, n)) or skip_cases.get((matrix_name, None))
            if skip_reason:
                append_status(
                    status_csv,
                    status_fields,
                    {
                        "matrix": matrix_name,
                        "N": str(n),
                        "status": "skipped_known_failure",
                        "seconds": "0.000",
                        "artifact": str(single_csv),
                        "log": str(log_path),
                        "notes": skip_reason,
                    },
                )
                print(
                    f"[progress {progress_current}/{progress_total}] skip matrix={matrix_name} N={n} "
                    f"status=skipped_known_failure notes={skip_reason}",
                    flush=True,
                )
                continue
            previous = previous_status.get((matrix_name, n))
            if args.resume and previous and previous.get("status") == "ok" and single_csv.exists():
                rows_added = append_csv(aggregate_csv, single_csv)
                if rows_added:
                    status = dict(previous)
                    status["artifact"] = str(single_csv)
                    append_status(status_csv, status_fields, status)
                    print(
                        f"[progress {progress_current}/{progress_total}] resume matrix={matrix_name} N={n} "
                        f"status=ok rows={rows_added} artifact={single_csv}",
                        flush=True,
                    )
                    continue
                print(
                    f"[progress {progress_current}/{progress_total}] resume artifact empty; rerun "
                    f"matrix={matrix_name} N={n} artifact={single_csv}",
                    flush=True,
                )
            single_csv.unlink(missing_ok=True)
            print(f"[progress {progress_current}/{progress_total}] start matrix={matrix_name} N={n} methods={run_methods}", flush=True)
            try:
                status = run_case(run_script, row, n, single_csv, log_path, args, run_methods)
                if args.clean_scratch_after_case:
                    clean_external_scratch(args.repo_root)
                rows_added = append_csv(aggregate_csv, single_csv) if status["status"] == "ok" else 0
                if status["status"] == "ok" and rows_added == 0:
                    status["status"] = "no_rows"
                append_status(status_csv, status_fields, status)
                print(
                    f"[progress {progress_current}/{progress_total}] done matrix={matrix_name} N={n} "
                    f"status={status['status']} rows={rows_added} seconds={status['seconds']}",
                    flush=True,
                )
            finally:
                if args.clean_scratch_after_case:
                    clean_external_scratch(args.repo_root)

    print("selection", selection_csv)
    print("status", status_csv)
    print("results", aggregate_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
