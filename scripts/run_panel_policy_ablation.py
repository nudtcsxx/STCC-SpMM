#!/usr/bin/env python3
"""Run the resumable STCC panel routing policy ablation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import resource
import signal
import shlex
import statistics
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


BUCKETS = ("small", "medium")
N_VALUES = (32, 128)
POLICIES = ("hybrid", "all-sptc", "all-cuda")
MANIFEST_FIELDS = (
    "bucket",
    "bucket_order",
    "matrix_name",
    "matrix_path",
    "declared_nnz",
    "input_sha256",
)
RESULT_FIELDS = (
    "bucket",
    "bucket_order",
    "matrix_name",
    "matrix_path",
    "declared_nnz",
    "N",
    "panel_policy",
    "execution_path",
    "decision_reason",
    "task_count",
    "sp_task_count",
    "cuda_task_count",
    "false_zero_ratio",
    "format_ms",
    "selector_ms",
    "validation_ms",
    "save_ms",
    "preprocess_total_ms",
    "kernel_time_ms",
    "end_to_end_ms",
    "correctness_max_abs",
    "correctness_max_rel",
    "coverage_status",
    "correctness_status",
    "status",
    "failure_stage",
    "return_code",
    "timed_out",
    "resource_type",
    "resource_threshold_bytes",
    "resource_observed_bytes",
    "resource_required_bytes",
    "format_path",
    "raw_csv_path",
    "notes",
)
SUMMARY_FIELDS = (
    "bucket",
    "N",
    "panel_policy",
    "expected_cases",
    "completed_cases",
    "pass_cases",
    "failed_cases",
    "median_preprocess_total_ms",
    "median_kernel_time_ms",
    "geomean_kernel_time_ms",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run STCC hybrid/all-sptc/all-cuda panel policy ablations."
    )
    parser.add_argument("--preprocess", required=True, type=Path)
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--input-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--per-bucket", type=int, default=10)
    parser.add_argument("--all-accepted", action="store_true")
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=POLICIES,
        default=list(POLICIES),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--host-start-min-gib", type=float, default=10.0)
    parser.add_argument("--host-runtime-min-gib", type=float, default=6.0)
    parser.add_argument("--host-wait-seconds", type=float, default=1800.0)
    parser.add_argument("--host-poll-seconds", type=float, default=30.0)
    parser.add_argument("--host-monitor-seconds", type=float, default=0.25)
    parser.add_argument("--preprocess-address-space-gib", type=float, default=24.0)
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_name(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)
    return cleaned or "matrix"


def sanitize(value: str, limit: int = 2000) -> str:
    return " ".join(value.replace("\x00", "").split())[-limit:]


def atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, sort_keys=True)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def atomic_write_csv(
    path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        return list(reader.fieldnames or []), list(reader)


def select_manifest(
    path: Path, per_bucket: int, all_accepted: bool = False
) -> list[dict[str, object]]:
    fields, source_rows = read_csv(path)
    required = {
        "bucket",
        "declared_nnz",
        "random_order",
        "matrix_name",
        "matrix_path",
        "accepted",
    }
    if not required.issubset(fields):
        raise RuntimeError(f"input manifest schema is missing: {sorted(required - set(fields))}")
    selected: list[dict[str, object]] = []
    for bucket in BUCKETS:
        candidates = sorted(
            (
                row
                for row in source_rows
                if row.get("bucket") == bucket
                and (all_accepted or row.get("accepted") == "1")
            ),
            key=lambda row: int(row["random_order"]),
        )
        if not all_accepted and len(candidates) < per_bucket:
            raise RuntimeError(
                f"bucket {bucket} has only {len(candidates)} accepted matrices; "
                f"need {per_bucket}"
            )
        for row in candidates if all_accepted else candidates[:per_bucket]:
            matrix = Path(row["matrix_path"]).resolve()
            if not matrix.is_file():
                raise RuntimeError(f"matrix is missing: {matrix}")
            selected.append(
                {
                    "bucket": bucket,
                    "bucket_order": int(row["random_order"]),
                    "matrix_name": row["matrix_name"],
                    "matrix_path": str(matrix),
                    "declared_nnz": int(row["declared_nnz"]),
                    "input_sha256": sha256(matrix),
                }
            )
    return selected


def case_key(row: dict[str, object]) -> tuple[str, int, str]:
    return (str(row["matrix_name"]), int(row["N"]), str(row["panel_policy"]))


def expected_keys(manifest: list[dict[str, object]]) -> set[tuple[str, int, str]]:
    return {
        (str(row["matrix_name"]), n_value, policy)
        for row in manifest
        for n_value in N_VALUES
        for policy in POLICIES
    }


def detect_gpu_name() -> str:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name",
            "--format=csv,noheader",
            "-i",
            "0",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=10,
    )
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError(f"cannot query GPU 0: {sanitize(result.stderr)}")
    return result.stdout.strip().splitlines()[0]


def key_values(text: str) -> dict[str, str]:
    return dict(re.findall(r"([A-Za-z_]+)=([^\s]+)", text))


def mem_available_bytes() -> int:
    with Path("/proc/meminfo").open(encoding="ascii") as source:
        for line in source:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable is missing from /proc/meminfo")


def wait_for_host_memory(minimum: int, wait_seconds: float, poll_seconds: float) -> tuple[bool, int]:
    deadline = time.monotonic() + wait_seconds
    while True:
        available = mem_available_bytes()
        if available >= minimum:
            return True, available
        remaining = max(0.0, deadline - time.monotonic())
        print(
            f"RESOURCE_WAIT resource=host_memory observed={available} "
            f"threshold={minimum} remaining_seconds={remaining:.0f}",
            flush=True,
        )
        if remaining <= 0:
            return False, available
        time.sleep(min(poll_seconds, remaining))


def _address_space_limiter(limit_bytes: int):
    def apply_limit() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
    return apply_limit


def run_command(
    command: list[str],
    log_path: Path,
    timeout: float,
    runtime_minimum: int,
    monitor_seconds: float,
    address_space_limit: int | None = None,
) -> tuple[int, bool, str, bool, int]:
    timed_out = False
    memory_guarded = False
    lowest_available = mem_available_bytes()
    with log_path.open("w", encoding="utf-8") as output:
        output.write(f"command={shlex.join(command)}\n")
        output.flush()
        try:
            process = subprocess.Popen(
                command,
                text=True,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=(
                    _address_space_limiter(address_space_limit)
                    if address_space_limit is not None
                    else None
                ),
            )
            deadline = time.monotonic() + timeout
            low_samples = 0
            while process.poll() is None:
                available = mem_available_bytes()
                lowest_available = min(lowest_available, available)
                low_samples = low_samples + 1 if available < runtime_minimum else 0
                if low_samples >= 3 or time.monotonic() >= deadline:
                    memory_guarded = low_samples >= 3
                    timed_out = not memory_guarded
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    if memory_guarded:
                        output.write(
                            f"RESOURCE_SKIP resource=host_memory_guard observed={available} "
                            f"threshold={runtime_minimum}\n"
                        )
                        return_code = 125
                    else:
                        output.write(f"TIMEOUT after {timeout:.0f}s\n")
                        return_code = 124
                    break
                time.sleep(monitor_seconds)
            else:
                return_code = process.returncode
        except OSError as error:
            return_code = 127
            output.write(f"EXEC_FAILED {error}\n")
    return (
        return_code,
        timed_out,
        log_path.read_text(encoding="utf-8", errors="replace"),
        memory_guarded,
        lowest_available,
    )


def empty_result(case: dict[str, object]) -> dict[str, object]:
    result = {field: "" for field in RESULT_FIELDS}
    result.update(case)
    result.update(
        {
            "correctness_status": "not_run",
            "status": "error",
            "coverage_status": "not_checked",
            "timed_out": "0",
        }
    )
    return result


def run_case(
    case: dict[str, object],
    preprocess: Path,
    runner: Path,
    output_dir: Path,
    repeat: int,
    timeout: float,
    host_start_minimum: int,
    host_runtime_minimum: int,
    host_wait_seconds: float,
    host_poll_seconds: float,
    host_monitor_seconds: float,
    preprocess_address_space: int,
) -> dict[str, object]:
    result = empty_result(case)
    matrix = Path(str(case["matrix_path"]))
    case_id = (
        f"{case['bucket']}_{int(case['bucket_order']):04d}_"
        f"{safe_name(str(case['matrix_name']))}_N{case['N']}_{case['panel_policy']}"
    )
    format_path = output_dir / "formats" / f"{case_id}.stcc"
    temporary_format = output_dir / "formats" / f"{case_id}.stcc.tmp"
    raw_csv = output_dir / "raw" / f"{case_id}.csv"
    preprocess_log = output_dir / "case-logs" / f"{case_id}.preprocess.log"
    run_log = output_dir / "case-logs" / f"{case_id}.run.log"
    temporary_format.unlink(missing_ok=True)
    raw_csv.unlink(missing_ok=True)
    started = time.perf_counter()

    def resource_skip(stage: str, observed: int) -> dict[str, object]:
        temporary_format.unlink(missing_ok=True)
        raw_csv.unlink(missing_ok=True)
        result.update(
            {
                "status": "resource_skipped",
                "failure_stage": stage,
                "return_code": "125",
                "resource_type": "host_memory_guard",
                "resource_threshold_bytes": str(host_start_minimum),
                "resource_observed_bytes": str(observed),
                "end_to_end_ms": f"{(time.perf_counter() - started) * 1000.0:.9g}",
                "notes": f"resource=host_memory_guard stage={stage} observed={observed} threshold={host_start_minimum}",
            }
        )
        print(
            f"RESOURCE_SKIP resource=host_memory_guard stage={stage} "
            f"observed={observed} threshold={host_start_minimum}",
            flush=True,
        )
        return result

    ready, observed = wait_for_host_memory(
        host_start_minimum, host_wait_seconds, host_poll_seconds
    )
    if not ready:
        return resource_skip("preprocess", observed)

    preprocess_command = [
        str(preprocess),
        "--matrix",
        str(matrix),
        "--output",
        str(temporary_format),
        "--backend",
        "panel-hybrid",
        "--format-version",
        "2",
        "--panel-policy",
        str(case["panel_policy"]),
        "--n",
        str(case["N"]),
    ]
    if case["panel_policy"] == "hybrid":
        preprocess_command.append("--disable-cuda-reroute")
    return_code, timed_out, preprocess_text, memory_guarded, observed = run_command(
        preprocess_command, preprocess_log, timeout, host_runtime_minimum,
        host_monitor_seconds, preprocess_address_space
    )
    metrics = key_values(preprocess_text)
    result.update(
        {
            "execution_path": metrics.get("execution_path", ""),
            "decision_reason": metrics.get("decision_reason", ""),
            "task_count": metrics.get("tasks", ""),
            "sp_task_count": metrics.get("sp_tasks", ""),
            "cuda_task_count": metrics.get("cuda_tasks", ""),
            "false_zero_ratio": metrics.get("false_zero_ratio", ""),
            "format_ms": metrics.get("format_ms", ""),
            "selector_ms": metrics.get("selector_ms", ""),
            "validation_ms": metrics.get("validation_ms", ""),
            "save_ms": metrics.get("save_ms", ""),
            "preprocess_total_ms": metrics.get("preprocess_total_ms", ""),
            "coverage_status": metrics.get("coverage", "not_checked"),
            "return_code": str(return_code),
            "timed_out": str(int(timed_out)),
            "format_path": str(format_path),
            "raw_csv_path": str(raw_csv),
        }
    )
    if memory_guarded:
        result.update(
            {
                "status": "resource_skipped",
                "failure_stage": "preprocess",
                "resource_type": "host_memory_guard",
                "resource_threshold_bytes": str(host_runtime_minimum),
                "resource_observed_bytes": str(observed),
                "notes": sanitize(preprocess_text),
            }
        )
        temporary_format.unlink(missing_ok=True)
        return result
    if return_code != 0 or not temporary_format.is_file():
        result.update(
            {
                "end_to_end_ms": f"{(time.perf_counter() - started) * 1000.0:.9g}",
                "failure_stage": "preprocess",
                "notes": sanitize(preprocess_text),
            }
        )
        return result
    os.replace(temporary_format, format_path)

    ready, observed = wait_for_host_memory(
        host_start_minimum, host_wait_seconds, host_poll_seconds
    )
    if not ready:
        return resource_skip("run", observed)

    run_command_line = [
        str(runner),
        "--format",
        str(format_path),
        "--n",
        str(case["N"]),
        "--repeat",
        str(repeat),
        "--csv",
        str(raw_csv),
    ]
    return_code, timed_out, run_text, memory_guarded, observed = run_command(
        run_command_line, run_log, timeout, host_runtime_minimum, host_monitor_seconds
    )
    result.update(
        {
            "return_code": str(return_code),
            "timed_out": str(int(timed_out)),
            "end_to_end_ms": f"{(time.perf_counter() - started) * 1000.0:.9g}",
        }
    )
    if memory_guarded:
        result.update(
            {
                "status": "resource_skipped",
                "failure_stage": "run",
                "resource_type": "host_memory_guard",
                "resource_threshold_bytes": str(host_runtime_minimum),
                "resource_observed_bytes": str(observed),
                "notes": sanitize(run_text),
            }
        )
        raw_csv.unlink(missing_ok=True)
        return result
    if "OOM_PREVENTED" in run_text:
        oom = key_values(run_text)
        result.update(
            {
                "status": "resource_skipped",
                "failure_stage": "run",
                "resource_type": "gpu_memory_guard",
                "resource_threshold_bytes": oom.get("reserve", ""),
                "resource_observed_bytes": oom.get("free", ""),
                "resource_required_bytes": oom.get("required", ""),
                "notes": sanitize(run_text),
            }
        )
        raw_csv.unlink(missing_ok=True)
        return result
    run_row: dict[str, str] | None = None
    if return_code in {0, 2} and raw_csv.is_file():
        try:
            _, rows = read_csv(raw_csv)
            run_row = rows[0] if len(rows) == 1 else None
        except (OSError, csv.Error):
            run_row = None
    if run_row is None:
        result.update({"failure_stage": "run", "notes": sanitize(run_text)})
        return result

    correctness = run_row.get("correctness_status", "").strip().lower()
    result.update(
        {
            "kernel_time_ms": run_row.get("kernel_time_ms", ""),
            "correctness_max_abs": run_row.get("correctness_max_abs", ""),
            "correctness_max_rel": run_row.get("correctness_max_rel", ""),
            "correctness_status": correctness,
            "status": "pass" if return_code == 0 and correctness == "pass" else "error",
            "failure_stage": "" if return_code == 0 and correctness == "pass" else "correctness",
            "notes": f"preprocess_log={preprocess_log.name};run_log={run_log.name}",
        }
    )
    return result


def numeric_values(rows: list[dict[str, object]], field: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        try:
            value = float(str(row.get(field, "")))
            if math.isfinite(value):
                values.append(value)
        except ValueError:
            pass
    return values


def write_summary(
    path: Path,
    results: dict[tuple[str, int, str], dict[str, object]],
    expected_by_bucket: Counter[str],
) -> None:
    rows: list[dict[str, object]] = []
    for bucket in BUCKETS:
        for n_value in N_VALUES:
            for policy in POLICIES:
                group = [
                    row
                    for row in results.values()
                    if row.get("bucket") == bucket
                    and int(row.get("N", 0)) == n_value
                    and row.get("panel_policy") == policy
                ]
                passed = [row for row in group if row.get("status") == "pass"]
                preprocess_times = numeric_values(passed, "preprocess_total_ms")
                kernel_times = numeric_values(passed, "kernel_time_ms")
                positive_kernel = [value for value in kernel_times if value > 0.0]
                rows.append(
                    {
                        "bucket": bucket,
                        "N": n_value,
                        "panel_policy": policy,
                        "expected_cases": expected_by_bucket[bucket],
                        "completed_cases": len(group),
                        "pass_cases": len(passed),
                        "failed_cases": len(group) - len(passed),
                        "median_preprocess_total_ms": (
                            f"{statistics.median(preprocess_times):.9g}"
                            if preprocess_times
                            else ""
                        ),
                        "median_kernel_time_ms": (
                            f"{statistics.median(kernel_times):.9g}" if kernel_times else ""
                        ),
                        "geomean_kernel_time_ms": (
                            f"{math.exp(sum(math.log(value) for value in positive_kernel) / len(positive_kernel)):.9g}"
                            if positive_kernel
                            else ""
                        ),
                    }
                )
    atomic_write_csv(path, SUMMARY_FIELDS, rows)


def sorted_results(
    results: dict[tuple[str, int, str], dict[str, object]],
    manifest: list[dict[str, object]],
) -> list[dict[str, object]]:
    matrix_order = {
        str(row["matrix_name"]): index for index, row in enumerate(manifest)
    }
    policy_order = {policy: index for index, policy in enumerate(POLICIES)}
    return sorted(
        results.values(),
        key=lambda row: (
            matrix_order.get(str(row["matrix_name"]), 10**9),
            int(row["N"]),
            policy_order.get(str(row["panel_policy"]), 10**9),
        ),
    )


def load_existing_results(path: Path) -> dict[tuple[str, int, str], dict[str, object]]:
    if not path.is_file() or path.stat().st_size == 0:
        return {}
    fields, rows = read_csv(path)
    if fields != list(RESULT_FIELDS):
        raise RuntimeError(f"cannot resume: results schema differs in {path}")
    results: dict[tuple[str, int, str], dict[str, object]] = {}
    for row in rows:
        key = case_key(row)
        if key in results:
            raise RuntimeError(f"cannot resume: duplicate result key {key}")
        results[key] = row
    return results


def validate_manifest_copy(path: Path, desired: list[dict[str, object]]) -> None:
    if not path.exists():
        atomic_write_csv(path, MANIFEST_FIELDS, desired)
        return
    fields, current = read_csv(path)
    normalized = [{field: str(row.get(field, "")) for field in MANIFEST_FIELDS} for row in desired]
    if fields != list(MANIFEST_FIELDS) or current != normalized:
        raise RuntimeError("cannot resume: selected manifest changed")


def main() -> int:
    global POLICIES
    args = parse_args()
    POLICIES = tuple(dict.fromkeys(args.policies))
    if args.per_bucket <= 0 or args.repeat <= 0 or args.timeout <= 0:
        raise SystemExit("per-bucket, repeat, and timeout must be positive")
    if min(args.host_start_min_gib, args.host_runtime_min_gib,
           args.host_wait_seconds, args.host_poll_seconds,
           args.host_monitor_seconds, args.preprocess_address_space_gib) <= 0:
        raise SystemExit("resource guard values must be positive")
    args.preprocess = args.preprocess.resolve()
    args.runner = args.runner.resolve()
    args.input_manifest = args.input_manifest.resolve()
    args.output_dir = args.output_dir.resolve()
    for executable in (args.preprocess, args.runner):
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise SystemExit(f"missing executable: {executable}")
    if not args.input_manifest.is_file():
        raise SystemExit(f"missing input manifest: {args.input_manifest}")

    manifest = select_manifest(args.input_manifest, args.per_bucket, args.all_accepted)
    keys = expected_keys(manifest)
    expected_count = len(manifest) * len(N_VALUES) * len(POLICIES)
    if len(keys) != expected_count:
        raise SystemExit(f"case expansion is not unique: {len(keys)} != {expected_count}")
    counts = Counter(str(row["bucket"]) for row in manifest)
    if args.dry_run:
        print(
            f"dry_run=pass matrices={len(manifest)} cases={len(keys)} "
            f"small={counts['small']} medium={counts['medium']} "
            f"N=32,128 policies={','.join(POLICIES)} repeat={args.repeat}"
        )
        return 0

    for directory in (
        args.output_dir,
        args.output_dir / "formats",
        args.output_dir / "raw",
        args.output_dir / "case-logs",
        args.output_dir / "metadata",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.csv"
    results_path = args.output_dir / "results.csv"
    summary_path = args.output_dir / "summary.csv"
    metadata_path = args.output_dir / "run_metadata.json"
    validate_manifest_copy(manifest_path, manifest)
    if results_path.exists() and not args.resume:
        raise SystemExit("results already exist; pass --resume to continue")
    results = load_existing_results(results_path) if args.resume else {}
    unexpected = set(results) - keys
    if unexpected:
        raise SystemExit(f"existing results contain unexpected keys: {sorted(unexpected)[:3]}")

    binary_hashes = {
        "STCC_preprocess": sha256(args.preprocess),
        "STCC_run": sha256(args.runner),
    }
    configuration = {
        "input_manifest": str(args.input_manifest),
        "selected_buckets": list(BUCKETS),
        "per_bucket": args.per_bucket,
        "all_accepted": args.all_accepted,
        "N_values": list(N_VALUES),
        "panel_policies": list(POLICIES),
        "hybrid_cuda_reroute": False,
        "format_version": 2,
        "repeat": args.repeat,
        "timeout_seconds": args.timeout,
        "preprocess": str(args.preprocess),
        "runner": str(args.runner),
        "binary_sha256": binary_hashes,
        "host_memory_guard": {
            "start_min_gib": args.host_start_min_gib,
            "runtime_min_gib": args.host_runtime_min_gib,
            "wait_seconds": args.host_wait_seconds,
            "poll_seconds": args.host_poll_seconds,
            "monitor_seconds": args.host_monitor_seconds,
            "preprocess_address_space_gib": args.preprocess_address_space_gib,
        },
    }
    started_utc = utc_now()
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        if previous.get("configuration") != configuration:
            raise SystemExit("cannot resume: run configuration or binary hashes changed")
        started_utc = str(previous.get("started_utc", started_utc))
    gpu_name = detect_gpu_name()
    metadata: dict[str, object] = {
        "configuration": configuration,
        "gpu_name": gpu_name,
        "started_utc": started_utc,
        "last_updated_utc": utc_now(),
        "status": "running",
        "expected_cases": expected_count,
        "completed_cases": len(results),
    }
    atomic_write_json(metadata_path, metadata)

    scheduled: list[dict[str, object]] = []
    for matrix in manifest:
        for n_value in N_VALUES:
            for policy in POLICIES:
                case = {
                    **matrix,
                    "N": n_value,
                    "panel_policy": policy,
                }
                previous = results.get(case_key(case))
                if previous is None or previous.get("status") != "pass":
                    scheduled.append(case)
    print(
        f"RUN_START time={utc_now()} gpu={gpu_name} matrices={len(manifest)} "
        f"total_cases={expected_count} completed_pass={expected_count - len(scheduled)} "
        f"pending={len(scheduled)} repeat={args.repeat} timeout={args.timeout:.0f}s",
        flush=True,
    )
    for ordinal, case in enumerate(scheduled, start=1):
        print(
            f"CASE_START progress={ordinal}/{len(scheduled)} bucket={case['bucket']} "
            f"matrix={case['matrix_name']} N={case['N']} policy={case['panel_policy']} "
            f"time={utc_now()}",
            flush=True,
        )
        result = run_case(
            case,
            args.preprocess,
            args.runner,
            args.output_dir,
            args.repeat,
            args.timeout,
            int(args.host_start_min_gib * 1024**3),
            int(args.host_runtime_min_gib * 1024**3),
            args.host_wait_seconds,
            args.host_poll_seconds,
            args.host_monitor_seconds,
            int(args.preprocess_address_space_gib * 1024**3),
        )
        results[case_key(case)] = result
        atomic_write_csv(results_path, RESULT_FIELDS, sorted_results(results, manifest))
        write_summary(summary_path, results, counts)
        passed_count = sum(row.get("status") == "pass" for row in results.values())
        metadata.update(
            {
                "last_updated_utc": utc_now(),
                "completed_cases": len(results),
                "pass_cases": passed_count,
                "failed_cases": len(results) - passed_count,
            }
        )
        atomic_write_json(metadata_path, metadata)
        print(
            f"CASE_END progress={ordinal}/{len(scheduled)} bucket={case['bucket']} "
            f"matrix={case['matrix_name']} N={case['N']} policy={case['panel_policy']} "
            f"status={result['status']} path={result['execution_path']} "
            f"sp_tasks={result['sp_task_count']} cuda_tasks={result['cuda_task_count']} "
            f"preprocess_ms={result['preprocess_total_ms']} kernel_ms={result['kernel_time_ms']} "
            f"failure_stage={result['failure_stage']} time={utc_now()}",
            flush=True,
        )

    missing = keys - set(results)
    passed = sum(row.get("status") == "pass" for row in results.values())
    failed = len(results) - passed
    final_status = "complete" if not missing and failed == 0 else "complete_with_failures"
    metadata.update(
        {
            "last_updated_utc": utc_now(),
            "finished_utc": utc_now(),
            "status": final_status,
            "completed_cases": len(results),
            "pass_cases": passed,
            "failed_cases": failed,
            "missing_cases": len(missing),
        }
    )
    atomic_write_json(metadata_path, metadata)
    write_summary(summary_path, results, counts)
    print(
        f"RUN_COMPLETE status={final_status} completed={len(results)}/{expected_count} "
        f"pass={passed} failed={failed} missing={len(missing)} time={utc_now()}",
        flush=True,
    )
    return 0 if final_status == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
