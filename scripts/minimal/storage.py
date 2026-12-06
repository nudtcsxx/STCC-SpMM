from __future__ import annotations

import collections
import concurrent.futures
import math
import re
import tempfile
from pathlib import Path

from .common import (
    DATASET_ROOT,
    OUTPUT_ROOT,
    PREPROCESS,
    SAMPLING_MANIFEST,
    ensure_dir,
    fmt,
    geomean,
    median,
    parse_key_values,
    read_csv,
    slug,
    write_csv,
)

POLICIES = ("hybrid", "all-sptc")
N_VALUE = 128
WORKERS = 4


def _one_storage_case(row: dict[str, str], policy: str, output: Path, temporary_root: Path) -> dict[str, object]:
    matrix = row["matrix_name"]
    matrix_path = Path(row["matrix_path"])
    if not matrix_path.exists():
        matrix_path = DATASET_ROOT / f"{matrix}.mtx"
    temporary_format = temporary_root / f"{slug(matrix)}_{policy}_n{N_VALUE}.stcc"
    log_path = output / "logs" / f"{slug(matrix)}_{policy}_n{N_VALUE}.preprocess.log"
    if not matrix_path.exists():
        return {
            "matrix": matrix,
            "bucket": row.get("bucket", ""),
            "policy": policy,
            "N": N_VALUE,
            "status": "missing_matrix",
            "error": str(matrix_path),
        }
    command = [
        str(PREPROCESS),
        "--matrix",
        str(matrix_path),
        "--backend",
        "panel-hybrid",
        "--panel-policy",
        policy,
        "--n",
        str(N_VALUE),
        "--output",
        str(temporary_format),
    ]
    import subprocess

    ensure_dir(log_path.parent)
    try:
        completed = subprocess.run(
            command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=900,
        )
        stdout = completed.stdout
        return_code = completed.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        stdout += "\nTIMEOUT after 900s\n"
        return_code = 124
    log_path.write_text(
        f"command={command}\nreturn_code={return_code}\n\n{stdout}",
        encoding="utf-8",
    )
    metrics = parse_key_values(stdout)
    format_bytes = temporary_format.stat().st_size if temporary_format.exists() else 0
    if temporary_format.exists():
        temporary_format.unlink()
    shape_match = re.search(r"matrix=(\d+)x(\d+)", stdout)
    rows = int(metrics.get("rows", shape_match.group(1) if shape_match else 0))
    cols = int(metrics.get("cols", shape_match.group(2) if shape_match else 0))
    nnz = int(metrics.get("nnz", row.get("declared_nnz", "0")))
    csr_bytes = 8 * nnz + 4 * (rows + 1) if rows > 0 else 0
    status = "pass" if return_code == 0 and format_bytes > 0 else "error"
    return {
        "matrix": matrix,
        "bucket": row.get("bucket", ""),
        "policy": policy,
        "N": N_VALUE,
        "status": status,
        "return_code": return_code,
        "M": rows,
        "K": cols,
        "nnz": nnz,
        "format_bytes": format_bytes,
        "csr_bytes": csr_bytes,
        "format_bytes_per_nnz": format_bytes / nnz if nnz > 0 else "",
        "format_over_csr": format_bytes / csr_bytes if csr_bytes > 0 else "",
        "tasks": metrics.get("tasks", ""),
        "sp_tasks": metrics.get("sp_tasks", ""),
        "cuda_tasks": metrics.get("cuda_tasks", ""),
        "false_zero_ratio": metrics.get("false_zero_ratio", ""),
        "execution_path": metrics.get("execution_path", ""),
        "format_ms": metrics.get("format_ms", ""),
        "preprocess_total_ms": metrics.get("preprocess_total_ms", ""),
        "error": " ".join(stdout.split())[-500:] if status != "pass" else "",
    }


def _write_storage_report(output: Path, rows: list[dict[str, object]]) -> None:
    paired: dict[str, dict[str, dict[str, object]]] = collections.defaultdict(dict)
    for row in rows:
        if row["status"] == "pass":
            paired[str(row["matrix"])][str(row["policy"])] = row
    paired_rows = [
        values
        for values in paired.values()
        if "hybrid" in values and "all-sptc" in values
    ]
    summary: list[dict[str, object]] = []
    for policy in POLICIES:
        current = [row for row in rows if row["policy"] == policy and row["status"] == "pass"]
        ratios_csr = [float(row["format_over_csr"]) for row in current if row["format_over_csr"] != ""]
        bytes_nnz = [float(row["format_bytes_per_nnz"]) for row in current if row["format_bytes_per_nnz"] != ""]
        summary.append(
            {
                "policy": policy,
                "success_cases": len(current),
                "geomean_format_bytes": geomean(float(row["format_bytes"]) for row in current),
                "median_format_bytes": median(float(row["format_bytes"]) for row in current),
                "geomean_bytes_per_nnz": geomean(bytes_nnz),
                "geomean_format_over_csr": geomean(ratios_csr),
                "median_format_over_csr": median(ratios_csr),
            }
        )
    if paired_rows:
        hybrid_over_sptc = [
            float(values["hybrid"]["format_bytes"]) / float(values["all-sptc"]["format_bytes"])
            for values in paired_rows
            if float(values["all-sptc"]["format_bytes"]) > 0.0
        ]
        summary.append(
            {
                "policy": "paired-hybrid/all-sptc",
                "success_cases": len(hybrid_over_sptc),
                "geomean_format_bytes": geomean(hybrid_over_sptc),
                "median_format_bytes": median(hybrid_over_sptc),
                "geomean_bytes_per_nnz": "",
                "geomean_format_over_csr": "",
                "median_format_over_csr": "",
            }
        )
    write_csv(output / "format_storage_summary.csv", summary)
    successful_matrices = len({str(row["matrix"]) for row in rows if row["status"] == "pass"})
    report = [
        "# DualBitTCF format-storage audit",
        "",
        f"Scope: {successful_matrices} successfully audited small-bucket matrices at N=128 for `hybrid` and `all-sptc` (target: 495).",
        "",
        "`format_bytes` is the actual on-disk version-2 `.stcc` file size after preprocessing. `csr_bytes` is the canonical FP32 CSR lower bound: `8*nnz + 4*(rows+1)` bytes. The comparison therefore measures the complete serialized representation, including task descriptors and both backend payloads.",
        "",
        "| Policy | Successful cases | Geomean bytes/nnz | Geomean format/CSR | Median format/CSR |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary:
        report.append(
            f"| {row['policy']} | {row['success_cases']} | "
            f"{fmt(float(row['geomean_bytes_per_nnz']), 4) if row['geomean_bytes_per_nnz'] != '' else '-'} | "
            f"{fmt(float(row['geomean_format_over_csr']), 4) if row['geomean_format_over_csr'] != '' else '-'} | "
            f"{fmt(float(row['median_format_over_csr']), 4) if row['median_format_over_csr'] != '' else '-'} |"
        )
    report += [
        "",
        "Caveats: the audit measures serialized representation size, not allocator-level peak GPU memory. The paired Hybrid/All-SpTC row is a size ratio, not a speed ratio.",
    ]
    (output / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def audit_storage(
    output_root: Path = OUTPUT_ROOT,
    *,
    limit: int = 0,
    workers: int = WORKERS,
    resume: bool = True,
) -> Path:
    output = ensure_dir(output_root / "format_storage")
    rows = [row for row in read_csv(SAMPLING_MANIFEST) if row.get("bucket") == "small"]
    rows.sort(key=lambda row: (int(row.get("random_order", "0") or 0), row["matrix_name"]))
    if limit > 0:
        rows = rows[:limit]
    results_path = output / "format_storage.csv"
    existing: dict[tuple[str, str], dict[str, object]] = {}
    if resume and results_path.exists():
        for row in read_csv(results_path):
            if row.get("status") == "pass":
                existing[(row["matrix"], row["policy"])] = dict(row)
    tasks: list[tuple[dict[str, str], str]] = []
    for row in rows:
        for policy in POLICIES:
            if (row["matrix_name"], policy) not in existing:
                tasks.append((row, policy))

    fields = [
        "matrix",
        "bucket",
        "policy",
        "N",
        "status",
        "return_code",
        "M",
        "K",
        "nnz",
        "format_bytes",
        "csr_bytes",
        "format_bytes_per_nnz",
        "format_over_csr",
        "tasks",
        "sp_tasks",
        "cuda_tasks",
        "false_zero_ratio",
        "execution_path",
        "format_ms",
        "preprocess_total_ms",
        "error",
    ]
    with tempfile.TemporaryDirectory(prefix="stcc-storage-", dir=output) as temporary:
        temporary_root = Path(temporary)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            future_map = {
                executor.submit(_one_storage_case, row, policy, output, temporary_root): (row, policy)
                for row, policy in tasks
            }
            completed_count = 0
            for future in concurrent.futures.as_completed(future_map):
                row, policy = future_map[future]
                try:
                    result = future.result()
                except Exception as error:  # pragma: no cover - defensive
                    result = {
                        "matrix": row["matrix_name"],
                        "bucket": row.get("bucket", ""),
                        "policy": policy,
                        "N": N_VALUE,
                        "status": "exception",
                        "error": repr(error),
                    }
                existing[(str(result["matrix"]), str(result["policy"]))] = result
                completed_count += 1
                if completed_count % 10 == 0 or completed_count == len(tasks):
                    ordered = sorted(existing.values(), key=lambda item: (str(item["matrix"]), str(item["policy"])))
                    write_csv(results_path, ordered, fields)
                    print(f"STORAGE progress={completed_count}/{len(tasks)} cases={len(ordered)}", flush=True)
    ordered = sorted(existing.values(), key=lambda item: (str(item["matrix"]), str(item["policy"])))
    write_csv(results_path, ordered, fields)
    _write_storage_report(output, ordered)
    return results_path
