#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import signal
import subprocess
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


MODES = ("panel-hybrid",)
ORACLE_FIELDS = [
    "matrix", "N", "requested_mode", "execution_path", "rows", "cols", "nnz",
    "planner_fingerprint", "decision_reason", "sp_tasks", "cuda_tasks", "sp_work",
    "cuda_work", "false_zero_ratio", "layout_bytes", "preprocess_ms", "profile_ms",
    "task_plan_ms", "selector_ms", "data_layout_generation_ms", "validation_ms",
    "confidence", "fallback_used", "fallback_reason", "predicted_cuda_cost",
    "predicted_sptc_cost", "predicted_mixed_cost", "kernel_ms",
    "implementation_max_abs", "implementation_max_allowed_abs",
    "implementation_correctness", "fp32_max_abs", "fp32_max_rel",
    "fp32_max_allowed_abs", "fp32_correctness", "availability", "correctness", "failure",
]
RUN_FIELDS = [
    "round", "matrix_index", "matrix_sha256", *ORACLE_FIELDS, "status", "exit_code",
    "wall_time_s", "peak_host_rss_kb", "peak_device_memory_mib", "stcc_file_bytes",
    "preflight_host_estimate_bytes", "preflight_device_estimate_bytes",
    "preflight_host_available_bytes", "preflight_device_free_bytes",
    "command",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run resumable PanelHybrid oracle sweeps."
    )
    parser.add_argument("--binary", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--matrix-root", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--n", nargs="+", type=int, default=[32, 128])
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--poll-interval", type=float, default=0.1)
    parser.add_argument("--host-memory-fraction", type=float, default=0.75)
    parser.add_argument("--device-memory-fraction", type=float, default=0.85)
    parser.add_argument("--host-reserve-gib", type=float, default=4.0)
    parser.add_argument("--host-memory-limit-gib", type=float, default=0.0)
    parser.add_argument("--device-memory-limit-mib", type=float, default=0.0)
    parser.add_argument("--disable-preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-input-sha256", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_matrices(args: argparse.Namespace) -> list[Path]:
    if args.matrix_root is not None:
        return sorted(args.matrix_root.rglob("*.mtx"))[: args.limit]
    if args.manifest.suffix.lower() == ".csv":
        with args.manifest.open(newline="", encoding="utf-8-sig") as source:
            rows = list(csv.DictReader(source))
        values = [
            row.get("matrix_path") or row.get("path") or row.get("matrix")
            or row.get("matrix名") for row in rows
        ]
    else:
        values = []
        for line in args.manifest.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                values.append(line.split(",", 1)[0].strip())
    matrices: list[Path] = []
    for value in values:
        if not value or value.lower() in {"matrix", "matrix_path", "path"}:
            continue
        path = Path(value)
        if not path.is_absolute() and args.dataset_root is not None:
            path = args.dataset_root / path
        matrices.append(path)
        if len(matrices) >= args.limit:
            break
    return matrices


def read_rss_kb(pid: int) -> int:
    try:
        rss = 0
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(("VmHWM:", "VmRSS:")):
                rss = max(rss, int(line.split()[1]))
        return rss
    except (FileNotFoundError, ProcessLookupError, ValueError):
        return 0


def read_device_memory_mib(pid: int) -> int:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=5, check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return 0
    peak = 0
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        try:
            if len(parts) == 2 and int(parts[0]) == pid:
                peak = max(peak, int(float(parts[1])))
        except ValueError:
            continue
    return peak


def read_matrix_market_shape(path: Path) -> tuple[int, int, int, bool] | None:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as source:
            banner = source.readline().strip().lower().split()
            if len(banner) < 5 or banner[:3] != ["%%matrixmarket", "matrix", "coordinate"]:
                return None
            symmetric = banner[4] in {"symmetric", "hermitian", "skew-symmetric"}
            for line in source:
                stripped = line.strip()
                if not stripped or stripped.startswith("%"):
                    continue
                values = stripped.split()
                if len(values) < 3:
                    return None
                rows, cols, entries = map(int, values[:3])
                effective_nnz = entries * (2 if symmetric else 1)
                return rows, cols, effective_nnz, symmetric
    except (OSError, UnicodeError, ValueError):
        return None
    return None


def available_host_bytes() -> int:
    available = 0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError):
        pass
    try:
        maximum_text = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        current = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
        if maximum_text != "max":
            headroom = max(0, int(maximum_text) - current)
            available = headroom if available == 0 else min(available, headroom)
    except (OSError, ValueError):
        pass
    return available


def free_device_bytes() -> int:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=5, check=False,
        )
        values = [int(float(line.strip())) for line in result.stdout.splitlines() if line.strip()]
        return max(values) * 1024 * 1024 if values else 0
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        return 0


def estimate_case_memory(
    shape: tuple[int, int, int, bool], n: int, mode: str
) -> tuple[int, int]:
    rows, cols, nnz, _ = shape
    csr_bytes = (rows + 1) * 4 + nnz * 8
    dense_and_references = (cols + 3 * rows) * n * 4
    layout_bytes = nnz * 80 + rows * 128
    device_layout_bytes = nnz * 28 + rows * 128
    host_estimate = int((csr_bytes + dense_and_references + layout_bytes) * 1.15)
    device_dense_and_output = (cols + rows) * n * 4
    device_estimate = int((device_dense_and_output + device_layout_bytes) * 1.20)
    return host_estimate, device_estimate


def preflight_case(
    args: argparse.Namespace,
    shape: tuple[int, int, int, bool] | None,
    n: int,
    mode: str,
) -> tuple[bool, str, int, int, int, int]:
    if args.disable_preflight or shape is None:
        return True, "", 0, 0, available_host_bytes(), free_device_bytes()
    host_estimate, device_estimate = estimate_case_memory(shape, n, mode)
    host_available = available_host_bytes()
    device_free = free_device_bytes()
    if args.host_memory_limit_gib > 0:
        host_available = min(host_available or 2**63, int(args.host_memory_limit_gib * 1024**3))
    if args.device_memory_limit_mib > 0:
        device_free = min(device_free or 2**63, int(args.device_memory_limit_mib * 1024**2))
    host_budget = int(host_available * args.host_memory_fraction) if host_available else 0
    if host_available:
        host_budget = min(host_budget, max(0, host_available - int(args.host_reserve_gib * 1024**3)))
    device_budget = int(device_free * args.device_memory_fraction) if device_free else 0
    if host_available and host_estimate > host_budget:
        reason = (
            f"host preflight rejected: estimated={host_estimate} budget={host_budget} "
            f"available={host_available}"
        )
        return False, reason, host_estimate, device_estimate, host_available, device_free
    if device_free and device_estimate > device_budget:
        reason = (
            f"device preflight rejected: estimated={device_estimate} budget={device_budget} "
            f"free={device_free}"
        )
        return False, reason, host_estimate, device_estimate, host_available, device_free
    return True, "", host_estimate, device_estimate, host_available, device_free


def run_monitored(
    command: list[str], timeout: float, poll_interval: float
) -> tuple[int | None, str, float, int, int, bool]:
    started = time.monotonic()
    process = subprocess.Popen(
        command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    peak_rss = 0
    peak_device = 0
    timed_out = False
    while process.poll() is None:
        peak_rss = max(peak_rss, read_rss_kb(process.pid))
        peak_device = max(peak_device, read_device_memory_mib(process.pid))
        if time.monotonic() - started >= timeout:
            timed_out = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
            break
        time.sleep(poll_interval)
    output, _ = process.communicate()
    wall_time = time.monotonic() - started
    return process.returncode, output, wall_time, peak_rss, peak_device, timed_out


def classify(row: dict[str, str], returncode: int | None, timed_out: bool) -> str:
    if timed_out:
        return "timeout"
    if returncode != 0:
        lowered = row.get("failure", "").lower()
        if "out of memory" in lowered:
            return "oom_device" if "cuda" in lowered else "oom_host"
        if "matrix market" in lowered or "matrixmarket" in lowered:
            return "input_invalid"
        if "cuda" in lowered:
            return "cuda_runtime_error"
        return "unexpected_error"
    if row.get("availability") != "available":
        return "path_unavailable"
    if row.get("correctness") != "pass":
        return "gpu_correctness_failed"
    return "pass"


def empty_oracle_row(matrix: Path, n: int, mode: str, failure: str) -> dict[str, str]:
    row = {field: "" for field in ORACLE_FIELDS}
    row.update({
        "matrix": str(matrix), "N": str(n), "requested_mode": mode,
        "execution_path": "unavailable", "availability": "unavailable",
        "correctness": "not_run", "failure": failure.replace("\n", " ").strip(),
    })
    return row


def load_completed(path: Path) -> set[tuple[str, str, str]]:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != RUN_FIELDS:
            if reader.fieldnames is None or not set(reader.fieldnames).issubset(RUN_FIELDS):
                raise RuntimeError(f"cannot resume {path}: CSV schema differs")
            rows = list(reader)
            temporary = path.with_suffix(path.suffix + ".schema-upgrade")
            with temporary.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=RUN_FIELDS)
                writer.writeheader()
                writer.writerows({field: row.get(field, "") for field in RUN_FIELDS} for row in rows)
            temporary.replace(path)
            return load_completed(path)
        keys: set[tuple[str, str, str]] = set()
        for row in reader:
            key = (row["matrix"], row["N"], row["requested_mode"])
            if key in keys:
                raise RuntimeError(f"cannot resume {path}: duplicate key {key}")
            keys.add(key)
        return keys


def write_input_manifest(
    output_dir: Path, matrices: list[Path], skip_hash: bool
) -> dict[str, str]:
    hashes: dict[str, str] = {}
    with (output_dir / "input-manifest.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["matrix_index", "matrix", "sha256"])
        writer.writeheader()
        for index, matrix in enumerate(matrices, start=1):
            digest = "" if skip_hash else sha256(matrix)
            hashes[str(matrix)] = digest
            writer.writerow({"matrix_index": index, "matrix": str(matrix), "sha256": digest})
    return hashes


def reduce_results(output_dir: Path, rounds: int, expected_configs: int) -> bool:
    all_rows: list[dict[str, str]] = []
    complete = True
    completeness_rows: list[dict[str, object]] = []
    for round_id in range(1, rounds + 1):
        path = output_dir / f"oracle-round-{round_id}.csv"
        rows: list[dict[str, str]] = []
        if path.exists():
            with path.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
        all_rows.extend(rows)
        key_counts = Counter((row["matrix"], row["N"], row["requested_mode"]) for row in rows)
        config_modes: dict[tuple[str, str], set[str]] = {}
        for matrix, n, mode in key_counts:
            config_modes.setdefault((matrix, n), set()).add(mode)
        duplicate_keys = sum(count - 1 for count in key_counts.values() if count > 1)
        complete_configs = sum(modes == set(MODES) for modes in config_modes.values())
        missing_records = max(0, expected_configs * len(MODES) - len(key_counts))
        round_ok = (
            duplicate_keys == 0 and len(config_modes) == expected_configs
            and complete_configs == expected_configs and missing_records == 0
        )
        complete = complete and round_ok
        completeness_rows.append({
            "round": round_id, "expected_configs": expected_configs,
            "unique_configs": len(config_modes), "expected_records": expected_configs * len(MODES),
            "unique_records": len(key_counts), "complete_configs": complete_configs,
            "duplicate_keys": duplicate_keys, "missing_records": missing_records,
            "complete": int(round_ok),
        })
    with (output_dir / "completeness.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(completeness_rows[0]))
        writer.writeheader()
        writer.writerows(completeness_rows)
    failures = [row for row in all_rows if row.get("status") != "pass"]
    with (output_dir / "failures.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=RUN_FIELDS)
        writer.writeheader()
        writer.writerows(failures)
    summary = {
        "complete": complete, "records": len(all_rows),
        "status_counts": Counter(row.get("status", "") for row in all_rows),
        "path_counts": Counter(row.get("execution_path", "") for row in all_rows),
        "fallback_count": sum(row.get("fallback_used") == "1" for row in all_rows),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return complete


def main() -> int:
    args = parse_args()
    if min(args.repeat, args.rounds, args.limit) < 1 or args.timeout <= 0 or args.poll_interval <= 0:
        raise SystemExit("repeat, rounds, limit, timeout, and poll interval must be positive")
    if not 0 < args.host_memory_fraction <= 1 or not 0 < args.device_memory_fraction <= 1:
        raise SystemExit("memory fractions must be in (0, 1]")
    if min(args.host_reserve_gib, args.host_memory_limit_gib, args.device_memory_limit_mib) < 0:
        raise SystemExit("memory reserve and explicit limits must be non-negative")
    args.binary = args.binary.resolve()
    if not args.binary.is_file():
        raise SystemExit(f"oracle binary does not exist: {args.binary}")
    matrices = load_matrices(args)
    if not matrices:
        raise SystemExit("no matrices found")
    missing = [str(path) for path in matrices if not path.is_file()]
    if missing:
        raise SystemExit(f"matrix files do not exist: {missing[:3]}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if list(args.output_dir.glob("oracle-round-*.csv")) and not args.resume:
        raise SystemExit("oracle outputs already exist; use --resume or a new output directory")

    hashes = write_input_manifest(args.output_dir, matrices, args.skip_input_sha256)
    shapes = {str(matrix): read_matrix_market_shape(matrix) for matrix in matrices}
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "binary": str(args.binary),
        "binary_sha256": sha256(args.binary), "matrix_count": len(matrices), "n": args.n,
        "repeat": args.repeat, "rounds": args.rounds, "timeout": args.timeout,
        "modes": MODES, "round_2_order": "reverse" if args.rounds >= 2 else "not_applicable",
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    invocation_failures = 0
    progress_path = args.output_dir / "progress.log"
    with progress_path.open("a" if args.resume else "w", encoding="utf-8") as progress:
        for round_id in range(1, args.rounds + 1):
            output_path = args.output_dir / f"oracle-round-{round_id}.csv"
            completed_keys = load_completed(output_path) if args.resume else set()
            append = output_path.exists() and args.resume
            with output_path.open("a" if append else "w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=RUN_FIELDS)
                if not append:
                    writer.writeheader()
                ordered = list(enumerate(matrices, start=1))
                if round_id % 2 == 0:
                    ordered.reverse()
                for matrix_index, matrix in ordered:
                    for n in args.n:
                        for mode in MODES:
                            key = (str(matrix), str(n), mode)
                            if key in completed_keys:
                                continue
                            allowed, preflight_reason, host_estimate, device_estimate, host_available, device_free = preflight_case(
                                args, shapes[str(matrix)], n, mode
                            )
                            if not allowed:
                                oracle_row = empty_oracle_row(matrix, n, mode, preflight_reason)
                                row = {
                                    "round": round_id, "matrix_index": matrix_index,
                                    "matrix_sha256": hashes[str(matrix)], **oracle_row,
                                    "status": "preflight_rejected", "exit_code": "",
                                    "wall_time_s": "0", "peak_host_rss_kb": "",
                                    "peak_device_memory_mib": "", "stcc_file_bytes": "",
                                    "preflight_host_estimate_bytes": host_estimate,
                                    "preflight_device_estimate_bytes": device_estimate,
                                    "preflight_host_available_bytes": host_available,
                                    "preflight_device_free_bytes": device_free,
                                    "command": "",
                                }
                                writer.writerow(row)
                                output.flush()
                                message = (
                                    f"round={round_id} matrix={matrix_index}/{len(matrices)} N={n} "
                                    f"mode={mode} status=preflight_rejected path={matrix} "
                                    f"reason={preflight_reason}"
                                )
                                print(message, flush=True)
                                progress.write(message + "\n")
                                progress.flush()
                                continue
                            with tempfile.TemporaryDirectory(prefix="stcc-oracle-") as tmp:
                                case_csv = Path(tmp) / "case.csv"
                                command = [
                                    str(args.binary), "--matrix", str(matrix), "--n", str(n),
                                    "--repeat", str(args.repeat), "--mode", mode, "--csv", str(case_csv),
                                ]
                                returncode, stdout, wall, peak_rss, peak_device, timed_out = run_monitored(
                                    command, args.timeout, args.poll_interval
                                )
                                rows: list[dict[str, str]] = []
                                if case_csv.exists():
                                    with case_csv.open(newline="", encoding="utf-8") as source:
                                        rows = list(csv.DictReader(source))
                                if len(rows) == 1:
                                    oracle_row = {field: rows[0].get(field, "") for field in ORACLE_FIELDS}
                                    if oracle_row["requested_mode"] != mode:
                                        oracle_row = empty_oracle_row(matrix, n, mode, "oracle emitted wrong mode")
                                else:
                                    reason = "timeout" if timed_out else stdout or "oracle emitted no row"
                                    oracle_row = empty_oracle_row(matrix, n, mode, reason)
                                status = classify(oracle_row, returncode, timed_out)
                                if status not in {"pass", "path_unavailable", "input_invalid"}:
                                    invocation_failures += 1
                                row = {
                                    "round": round_id, "matrix_index": matrix_index,
                                    "matrix_sha256": hashes[str(matrix)], **oracle_row, "status": status,
                                    "exit_code": "" if returncode is None else returncode,
                                    "wall_time_s": f"{wall:.6f}", "peak_host_rss_kb": peak_rss,
                                    "peak_device_memory_mib": peak_device, "stcc_file_bytes": "",
                                    "preflight_host_estimate_bytes": host_estimate,
                                    "preflight_device_estimate_bytes": device_estimate,
                                    "preflight_host_available_bytes": host_available,
                                    "preflight_device_free_bytes": device_free,
                                    "command": " ".join(command),
                                }
                                writer.writerow(row)
                                output.flush()
                                message = (
                                    f"round={round_id} matrix={matrix_index}/{len(matrices)} N={n} "
                                    f"mode={mode} status={status} path={matrix}"
                                )
                                print(message, flush=True)
                                progress.write(message + "\n")
                                if stdout:
                                    progress.write(stdout.rstrip() + "\n")
                                progress.flush()
    complete = reduce_results(args.output_dir, args.rounds, len(matrices) * len(args.n))
    print(
        f"completed configs={len(matrices) * len(args.n) * args.rounds} "
        f"records={len(matrices) * len(args.n) * len(MODES) * args.rounds} "
        f"invocation_failures={invocation_failures} complete={complete}"
    )
    return 0 if complete and invocation_failures == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
