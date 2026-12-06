#!/usr/bin/env python3
"""Run the resumable RTX 5080 PanelHybrid random smoke test."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import signal
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


N_VALUES = (32, 128)
BUCKETS = ("small", "medium", "large")
RESULT_FIELDS = [
    "GPU名",
    "matrix名",
    "算法名",
    "N",
    "预处理算法名",
    "预处理时间ms",
    "kernel时间ms",
    "端到端时间",
    "correctness_status",
    "matrix_path",
]
MANIFEST_FIELDS = [
    "bucket",
    "declared_nnz",
    "random_order",
    "matrix_name",
    "matrix_path",
    "N32_status",
    "N128_status",
    "accepted",
    "failure_reason",
]
OOM_MARKERS = (
    "out of memory",
    "cuda_error_out_of_memory",
    "cudaerror memory",
    "cublas_status_alloc_failed",
    "cusparse_status_alloc_failed",
    "std::bad_alloc",
    "bad allocation",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the resumable RTX 5080 PanelHybrid random smoke test."
    )
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--reference-csv", type=Path)
    parser.add_argument("--seed", type=int, default=20260919)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--target-per-bucket", type=int, default=30)
    parser.add_argument("--stop-after-bucket", choices=BUCKETS)
    parser.add_argument("--resume", action="store_true")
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
    result = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)
    return result or "matrix"


def atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, sort_keys=True)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def atomic_write_csv(
    path: Path, fields: list[str], rows: list[dict[str, object]]
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def read_matrix_market_header(path: Path) -> tuple[int, int, int]:
    with path.open("r", encoding="utf-8", errors="replace") as source:
        banner = source.readline().strip().lower().split()
        if len(banner) < 5 or banner[:3] != [
            "%%matrixmarket",
            "matrix",
            "coordinate",
        ]:
            raise ValueError("only MatrixMarket coordinate matrices are supported")
        for line in source:
            stripped = line.strip()
            if not stripped or stripped.startswith("%"):
                continue
            fields = stripped.split()
            if len(fields) < 3:
                break
            rows, cols, declared_nnz = map(int, fields[:3])
            if rows <= 0 or cols <= 0 or declared_nnz < 0:
                break
            return rows, cols, declared_nnz
    raise ValueError("missing or invalid MatrixMarket size line")


def bucket_for_nnz(nnz: int) -> str | None:
    if 100_000 <= nnz < 1_000_000:
        return "small"
    if 1_000_000 <= nnz < 10_000_000:
        return "medium"
    if 10_000_000 <= nnz <= 100_000_000:
        return "large"
    return None


def build_manifest(dataset_dir: Path, seed: int) -> list[dict[str, object]]:
    candidates: dict[str, list[tuple[Path, int]]] = {bucket: [] for bucket in BUCKETS}
    unclassified: list[dict[str, object]] = []
    paths = sorted(dataset_dir.glob("*.mtx"), key=lambda path: path.name)
    for matrix in paths:
        resolved = matrix.resolve()
        try:
            _, _, declared_nnz = read_matrix_market_header(resolved)
            bucket = bucket_for_nnz(declared_nnz)
            if bucket is None:
                unclassified.append(
                    {
                        "bucket": "excluded",
                        "declared_nnz": declared_nnz,
                        "random_order": "",
                        "matrix_name": matrix.stem,
                        "matrix_path": str(resolved),
                        "N32_status": "not_applicable",
                        "N128_status": "not_applicable",
                        "accepted": "0",
                        "failure_reason": "declared nnz outside smoke-test buckets",
                    }
                )
            else:
                candidates[bucket].append((resolved, declared_nnz))
        except (OSError, UnicodeError, ValueError) as error:
            unclassified.append(
                {
                    "bucket": "unclassified",
                    "declared_nnz": "",
                    "random_order": "",
                    "matrix_name": matrix.stem,
                    "matrix_path": str(resolved),
                    "N32_status": "parse_error",
                    "N128_status": "parse_error",
                    "accepted": "0",
                    "failure_reason": f"header parse error: {error}",
                }
            )

    rng = random.Random(seed)
    manifest: list[dict[str, object]] = []
    for bucket in BUCKETS:
        ordered = candidates[bucket]
        rng.shuffle(ordered)
        for index, (matrix, declared_nnz) in enumerate(ordered, start=1):
            manifest.append(
                {
                    "bucket": bucket,
                    "declared_nnz": declared_nnz,
                    "random_order": index,
                    "matrix_name": matrix.stem,
                    "matrix_path": str(matrix),
                    "N32_status": "not_attempted",
                    "N128_status": "not_attempted",
                    "accepted": "0",
                    "failure_reason": "",
                }
            )
    manifest.extend(unclassified)
    return manifest


def load_manifest(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != MANIFEST_FIELDS:
            raise RuntimeError(f"cannot resume: manifest schema differs in {path}")
        return [dict(row) for row in reader]


def detect_gpu_name() -> str:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "NVIDIA GeForce RTX 5080"
    names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return names[0] if result.returncode == 0 and names else "NVIDIA GeForce RTX 5080"


def tail_text(path: Path, limit: int = 65536) -> str:
    try:
        with path.open("rb") as source:
            source.seek(0, os.SEEK_END)
            size = source.tell()
            source.seek(max(0, size - limit))
            return source.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def parse_oracle_row(path: Path) -> tuple[dict[str, str] | None, str]:
    if not path.is_file():
        return None, "oracle CSV was not created"
    try:
        with path.open("r", encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            rows = list(reader)
    except (OSError, csv.Error, UnicodeError) as error:
        return None, f"cannot parse oracle CSV: {error}"
    if len(rows) != 1:
        return None, f"oracle CSV contains {len(rows)} data rows"
    required = {"preprocess_ms", "kernel_ms", "availability", "correctness", "failure"}
    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
        return None, "oracle CSV schema is incomplete"
    row = rows[0]
    overflow = row.pop(None, None)
    if overflow:
        if len(overflow) == 1 and row.get("correctness") == "unavailable":
            # Compatibility with the pre-warmup oracle exception row, which
            # placed one extra numeric field before the final status columns.
            row.update(
                {
                    "implementation_correctness": "not_run",
                    "fp32_max_abs": "0",
                    "fp32_max_rel": "0",
                    "fp32_max_allowed_abs": "0",
                    "fp32_correctness": "not_run",
                    "availability": "unavailable",
                    "correctness": "not_run",
                    "failure": overflow[0],
                }
            )
        else:
            return None, "oracle CSV contains overflow fields"
    return row, ""


def classify_case(
    oracle: dict[str, str] | None,
    returncode: int | None,
    timed_out: bool,
    details: str,
) -> tuple[str, str]:
    combined = " ".join(
        [details, "" if oracle is None else oracle.get("failure", "")]
    ).strip()
    lowered = combined.lower()
    if timed_out:
        return "timeout", combined or "case timed out"
    if any(marker in lowered for marker in OOM_MARKERS) or returncode in {137, -signal.SIGKILL}:
        return "oom", combined or "process was killed while allocating memory"
    if oracle is None:
        if "matrixmarket" in lowered or "matrix market" in lowered or "parse" in lowered:
            return "parse_error", combined
        return "run_error", combined or f"oracle exited with code {returncode}"
    if returncode not in {0, None}:
        if "matrixmarket" in lowered or "matrix market" in lowered:
            return "parse_error", combined
        return "run_error", combined or f"oracle exited with code {returncode}"
    if oracle.get("availability") != "available":
        if "sptc" in lowered or "sparse tensor" in lowered or "ptx" in lowered:
            return "sptc_unavailable", combined or "SpTC path unavailable"
        return "path_unavailable", combined or "selected path unavailable"
    if oracle.get("correctness") != "pass":
        return "correctness_fail", combined or "oracle correctness did not pass"
    return "pass", ""


def decimal_text(value: str) -> str:
    try:
        return f"{float(value):.9g}"
    except (TypeError, ValueError):
        return ""


def make_result_row(
    gpu_name: str,
    matrix: Path,
    n: int,
    status: str,
    oracle: dict[str, str] | None,
) -> dict[str, object]:
    preprocess = decimal_text(oracle.get("preprocess_ms", "")) if oracle else ""
    kernel = ""
    if oracle and oracle.get("availability") == "available":
        kernel = decimal_text(oracle.get("kernel_ms", ""))
    end_to_end = ""
    if preprocess and kernel:
        end_to_end = f"{float(preprocess) + float(kernel):.9g}"
    return {
        "GPU名": gpu_name,
        "matrix名": matrix.stem,
        "算法名": "STCC-SpMM",
        "N": n,
        "预处理算法名": "STCC-SpMM",
        "预处理时间ms": preprocess,
        "kernel时间ms": kernel,
        "端到端时间": end_to_end,
        "correctness_status": status,
        "matrix_path": str(matrix),
    }


def record_path(output_dir: Path, manifest_row: dict[str, object], n: int) -> Path:
    bucket = str(manifest_row["bucket"])
    order = int(str(manifest_row["random_order"]))
    name = safe_name(str(manifest_row["matrix_name"]))
    return output_dir / "case-records" / bucket / f"{order:04d}_{name}_N{n}.json"


def artifact_paths(
    output_dir: Path, manifest_row: dict[str, object], n: int
) -> tuple[Path, Path]:
    bucket = str(manifest_row["bucket"])
    order = int(str(manifest_row["random_order"]))
    name = safe_name(str(manifest_row["matrix_name"]))
    stem = f"{order:04d}_{name}_N{n}"
    return (
        output_dir / "raw-oracle" / bucket / f"{stem}.csv",
        output_dir / "case-logs" / bucket / f"{stem}.log",
    )


def run_case(
    args: argparse.Namespace,
    gpu_name: str,
    output_dir: Path,
    manifest_row: dict[str, object],
    n: int,
) -> dict[str, object]:
    matrix = Path(str(manifest_row["matrix_path"]))
    raw_csv, log_path = artifact_paths(output_dir, manifest_row, n)
    checkpoint = record_path(output_dir, manifest_row, n)
    for path in (raw_csv.parent, log_path.parent, checkpoint.parent):
        path.mkdir(parents=True, exist_ok=True)
    command = [
        str(args.binary),
        "--matrix",
        str(matrix),
        "--n",
        str(n),
        "--warmup",
        str(args.warmup),
        "--repeat",
        str(args.repeat),
        "--mode",
        "panel-hybrid",
        "--csv",
        str(raw_csv),
    ]
    started_utc = utc_now()
    started = time.monotonic()
    returncode: int | None = None
    timed_out = False
    launch_error = ""
    with log_path.open("w", encoding="utf-8") as log:
        log.write("command=" + " ".join(command) + "\n")
        log.write(f"started_utc={started_utc}\n")
        log.flush()
        try:
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            try:
                returncode = process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=5)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                returncode = process.returncode
                log.write(f"\nTIMEOUT after {args.timeout:g} seconds\n")
        except OSError as error:
            launch_error = f"failed to launch oracle: {error}"
            log.write(launch_error + "\n")
        ended_utc = utc_now()
        wall_time = time.monotonic() - started
        log.write(f"ended_utc={ended_utc}\n")
        log.write(f"exit_code={returncode}\n")
        log.flush()

    oracle, parse_error = parse_oracle_row(raw_csv)
    details = " ".join(
        part for part in (launch_error, parse_error, tail_text(log_path)) if part
    )
    status, failure = classify_case(oracle, returncode, timed_out, details)
    record: dict[str, object] = {
        "matrix_path": str(matrix),
        "matrix_name": matrix.stem,
        "bucket": manifest_row["bucket"],
        "random_order": int(str(manifest_row["random_order"])),
        "declared_nnz": int(str(manifest_row["declared_nnz"])),
        "N": n,
        "status": status,
        "failure_reason": failure[-4000:],
        "exit_code": returncode,
        "timed_out": timed_out,
        "wall_time_s": round(wall_time, 6),
        "started_utc": started_utc,
        "ended_utc": ended_utc,
        "command": command,
        "binary_sha256": args.binary_sha256,
        "raw_oracle_csv": str(raw_csv),
        "log_path": str(log_path),
        "result": make_result_row(gpu_name, matrix, n, status, oracle),
    }
    atomic_write_json(checkpoint, record)
    return record


def load_record(
    output_dir: Path, manifest_row: dict[str, object], n: int
) -> dict[str, object] | None:
    path = record_path(output_dir, manifest_row, n)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot resume invalid checkpoint {path}: {error}") from error
    if payload.get("matrix_path") != manifest_row["matrix_path"] or payload.get("N") != n:
        raise RuntimeError(f"cannot resume mismatched checkpoint {path}")
    if payload.get("status") == "path_unavailable":
        raw_path = Path(str(payload.get("raw_oracle_csv", "")))
        log_path = Path(str(payload.get("log_path", "")))
        oracle, parse_error = parse_oracle_row(raw_path)
        details = " ".join(part for part in (parse_error, tail_text(log_path)) if part)
        status, failure = classify_case(
            oracle,
            payload.get("exit_code") if isinstance(payload.get("exit_code"), int) else None,
            bool(payload.get("timed_out")),
            details,
        )
        if status != payload.get("status"):
            payload["status"] = status
            payload["failure_reason"] = failure[-4000:]
            result = dict(payload.get("result", {}))
            result["correctness_status"] = status
            payload["result"] = result
            atomic_write_json(path, payload)
    return payload


def ordered_candidate_rows(manifest: list[dict[str, object]]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for bucket in BUCKETS:
        rows = [row for row in manifest if row["bucket"] == bucket]
        rows.sort(key=lambda row: int(str(row["random_order"])))
        result.extend(rows)
    return result


def refresh_outputs(
    output_dir: Path,
    manifest: list[dict[str, object]],
    target: int,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    attempts: list[dict[str, object]] = []
    accepted_results: list[dict[str, object]] = []
    accepted_counts = {bucket: 0 for bucket in BUCKETS}
    for row in ordered_candidate_rows(manifest):
        records = {n: load_record(output_dir, row, n) for n in N_VALUES}
        for n in N_VALUES:
            if records[n] is not None:
                attempts.append(dict(records[n]["result"]))
        statuses = {
            n: "not_attempted" if records[n] is None else str(records[n]["status"])
            for n in N_VALUES
        }
        row["N32_status"] = statuses[32]
        row["N128_status"] = statuses[128]
        accepted = all(statuses[n] == "pass" for n in N_VALUES)
        row["accepted"] = "1" if accepted else "0"
        failures = [
            f"N={n}: {statuses[n]}"
            + (
                f" ({records[n].get('failure_reason', '')})"
                if records[n] is not None and records[n].get("failure_reason")
                else ""
            )
            for n in N_VALUES
            if statuses[n] not in {"pass", "not_attempted"}
        ]
        row["failure_reason"] = " | ".join(failures)
        if accepted:
            accepted_counts[str(row["bucket"])] += 1
            if accepted_counts[str(row["bucket"])] <= target:
                accepted_results.extend(dict(records[n]["result"]) for n in N_VALUES)
    atomic_write_csv(output_dir / "all_attempts.csv", RESULT_FIELDS, attempts)
    atomic_write_csv(output_dir / "accepted_results.csv", RESULT_FIELDS, accepted_results)
    atomic_write_csv(output_dir / "sampling_manifest.csv", MANIFEST_FIELDS, manifest)
    return accepted_results, accepted_counts


def verify_reference_header(reference_csv: Path | None) -> None:
    if reference_csv is None:
        return
    with reference_csv.open("r", encoding="utf-8-sig", newline="") as source:
        header = next(csv.reader(source), None)
    if header != RESULT_FIELDS:
        raise RuntimeError(
            f"reference CSV header differs: expected {RESULT_FIELDS}, found {header}"
        )


def validate_success(
    output_dir: Path,
    manifest: list[dict[str, object]],
    accepted_results: list[dict[str, object]],
    counts: dict[str, int],
    target: int,
) -> None:
    expected_matrices = len(BUCKETS) * target
    expected_rows = expected_matrices * len(N_VALUES)
    if any(counts[bucket] != target for bucket in BUCKETS):
        raise RuntimeError(f"accepted bucket counts differ: {counts}")
    accepted_manifest = [row for row in manifest if row.get("accepted") == "1"]
    names = [str(row["matrix_path"]) for row in accepted_manifest]
    if len(names) != expected_matrices or len(set(names)) != expected_matrices:
        raise RuntimeError("accepted matrices are incomplete or duplicated")
    if len(accepted_results) != expected_rows:
        raise RuntimeError(f"accepted result row count is {len(accepted_results)}")
    n_counts = Counter(str(row["N"]) for row in accepted_results)
    if n_counts != Counter({"32": expected_matrices, "128": expected_matrices}):
        raise RuntimeError(f"accepted N counts differ: {dict(n_counts)}")
    if any(row["correctness_status"] != "pass" for row in accepted_results):
        raise RuntimeError("accepted results contain a non-pass row")
    for row in ordered_candidate_rows(manifest):
        for n in N_VALUES:
            record = load_record(output_dir, row, n)
            if record is None:
                continue
            log_path = Path(str(record.get("log_path", "")))
            raw_path = Path(str(record.get("raw_oracle_csv", "")))
            if not log_path.is_file() and not raw_path.is_file():
                raise RuntimeError(
                    f"attempt has no log or raw oracle CSV: {row['matrix_name']} N={n}"
                )


def main() -> int:
    args = parse_args()
    if args.warmup < 0 or args.repeat <= 0 or args.timeout <= 0:
        raise SystemExit("warmup must be non-negative; repeat and timeout must be positive")
    if args.target_per_bucket <= 0:
        raise SystemExit("target-per-bucket must be positive")
    args.binary = args.binary.resolve()
    args.dataset_dir = args.dataset_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    if not args.binary.is_file() or not os.access(args.binary, os.X_OK):
        raise SystemExit(f"oracle binary is not executable: {args.binary}")
    if not args.dataset_dir.is_dir():
        raise SystemExit(f"dataset directory does not exist: {args.dataset_dir}")
    verify_reference_header(args.reference_csv.resolve() if args.reference_csv else None)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "sampling_manifest.csv"
    metadata_path = args.output_dir / "run_metadata.json"
    binary_digest = sha256(args.binary)
    args.binary_sha256 = binary_digest
    configuration = {
        "dataset_dir": str(args.dataset_dir),
        "seed": args.seed,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "timeout_seconds": args.timeout,
        "target_per_bucket": args.target_per_bucket,
        "N_values": list(N_VALUES),
        "mode": "panel-hybrid",
        "binary": str(args.binary),
    }

    resuming = manifest_path.exists()
    previous_metadata: dict[str, object] = {}
    previous_binary_digest = ""
    if resuming:
        if not args.resume:
            raise SystemExit("smoke outputs already exist; pass --resume to continue")
        manifest = load_manifest(manifest_path)
        try:
            previous_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise SystemExit(f"cannot resume without valid run metadata: {error}") from error
        previous_configuration = dict(previous_metadata.get("configuration", {}))
        previous_binary_digest = previous_configuration.pop("binary_sha256", "")
        if previous_configuration != configuration:
            raise SystemExit("cannot resume: run configuration changed")
        started_utc = str(previous_metadata.get("started_utc", utc_now()))
    else:
        manifest = build_manifest(args.dataset_dir, args.seed)
        started_utc = utc_now()
        atomic_write_csv(manifest_path, MANIFEST_FIELDS, manifest)

    gpu_name = detect_gpu_name()
    binary_history = list(
        dict.fromkeys(
            [
                *(
                    previous_metadata.get("binary_sha256_history", [])
                    if resuming
                    else []
                ),
                *([previous_binary_digest] if resuming and previous_binary_digest else []),
                binary_digest,
            ]
        )
    )
    metadata: dict[str, object] = {
        "configuration": configuration,
        "binary_sha256": binary_digest,
        "binary_sha256_history": binary_history,
        "gpu_name": gpu_name,
        "started_utc": started_utc,
        "last_updated_utc": utc_now(),
        "status": "running",
    }
    atomic_write_json(metadata_path, metadata)
    accepted_results, accepted_counts = refresh_outputs(
        args.output_dir, manifest, args.target_per_bucket
    )

    stop_boundary_reached = False
    for bucket in BUCKETS:
        candidates = [row for row in ordered_candidate_rows(manifest) if row["bucket"] == bucket]
        for row in candidates:
            if accepted_counts[bucket] >= args.target_per_bucket:
                break
            records: dict[int, dict[str, object] | None] = {
                n: load_record(args.output_dir, row, n) for n in N_VALUES
            }
            for n in N_VALUES:
                if records[n] is None:
                    print(
                        f"bucket={bucket} order={row['random_order']}/{len(candidates)} "
                        f"accepted={accepted_counts[bucket]}/{args.target_per_bucket} "
                        f"matrix={row['matrix_name']} N={n} status=running",
                        flush=True,
                    )
                    records[n] = run_case(args, gpu_name, args.output_dir, row, n)
                    accepted_results, accepted_counts = refresh_outputs(
                        args.output_dir, manifest, args.target_per_bucket
                    )
                    print(
                        f"bucket={bucket} order={row['random_order']} matrix={row['matrix_name']} "
                        f"N={n} status={records[n]['status']}",
                        flush=True,
                    )
            accepted_results, accepted_counts = refresh_outputs(
                args.output_dir, manifest, args.target_per_bucket
            )
            print(
                f"bucket={bucket} order={row['random_order']} matrix={row['matrix_name']} "
                f"accepted={row['accepted']} bucket_total={accepted_counts[bucket]}",
                flush=True,
            )
        if args.stop_after_bucket == bucket:
            stop_boundary_reached = True
            break

    complete = False
    exit_code = 0
    failure = ""
    final_status = "complete"
    if stop_boundary_reached:
        required_buckets = BUCKETS[: BUCKETS.index(args.stop_after_bucket) + 1]
        complete = all(
            accepted_counts[bucket] == args.target_per_bucket
            for bucket in required_buckets
        )
        if complete:
            final_status = f"stopped_after_{args.stop_after_bucket}"
        else:
            exit_code = 2
            final_status = "failed"
            failure = f"candidate exhaustion before stop boundary: {accepted_counts}"
    else:
        try:
            complete = all(
                accepted_counts[bucket] >= args.target_per_bucket for bucket in BUCKETS
            )
            if not complete:
                raise RuntimeError(f"candidate exhaustion: accepted counts {accepted_counts}")
            validate_success(
                args.output_dir,
                manifest,
                accepted_results,
                accepted_counts,
                args.target_per_bucket,
            )
        except RuntimeError as error:
            complete = False
            exit_code = 2
            final_status = "failed"
            failure = str(error)

    metadata.update(
        {
            "last_updated_utc": utc_now(),
            "finished_utc": utc_now(),
            "status": final_status,
            "stop_after_bucket": args.stop_after_bucket,
            "accepted_counts": accepted_counts,
            "attempt_rows": sum(
                1
                for row in ordered_candidate_rows(manifest)
                for n in N_VALUES
                if load_record(args.output_dir, row, n) is not None
            ),
            "accepted_result_rows": len(accepted_results),
            "failure": failure,
        }
    )
    atomic_write_json(metadata_path, metadata)
    print(
        f"finished complete={complete} accepted={accepted_counts} "
        f"accepted_rows={len(accepted_results)} failure={failure}",
        flush=True,
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
