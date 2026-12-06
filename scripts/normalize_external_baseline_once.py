#!/usr/bin/env python3
"""Normalize one-matrix external SpMM runner outputs to the STCC CSV schema."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
FLOAT_TOKEN_RE = r"(?:[0-9.eE+-]+|inf|-inf|nan)"
MPSPMM_LABEL_RE = r"MP-?SpMM"
MP_METRIC_RE = re.compile(r"^\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([0-9.eE+-]+)ms\s*,\s*([0-9.eE+-]+)")
PLAIN_METRIC_RE = re.compile(r"^\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([0-9.eE+-]+)\s*,\s*([0-9.eE+-]+)")
SSPMM_SHAPE_RE = re.compile(r"M\s*=\s*(\d+),\s*K\s*=\s*(\d+),\s*N\s*=\s*(\d+),\s*NNZ\s*=\s*(\d+)")
SSPMM_GPERF_RE = re.compile(r"Performance\s*=\s*([0-9.eE+-]+)")
MATRIX_MARKER_RE = re.compile(r"^(?:matrix|matrix_realpath)=([^\s]+)", re.MULTILINE)
FILE_PATH_MARKER_RE = re.compile(r"^\|\s*file path:\s*([^\s]+)", re.MULTILINE)
FEATURE_DIM_MARKER_RE = re.compile(r"^feature_dim=(\d+)\s*$", re.MULTILINE)


def clean_text(text: str) -> str:
    return ANSI_RE.sub("", text)


def read_text(path: Optional[Path]) -> str:
    if path is None or not path.exists():
        return ""
    return clean_text(path.read_text(encoding="utf-8", errors="replace"))


def log_matches_case(text: str, matrix: Path, n: int) -> bool:
    matrix_markers = MATRIX_MARKER_RE.findall(text) + FILE_PATH_MARKER_RE.findall(text)
    if matrix_markers and not any(Path(marker.strip()).stem == matrix.stem for marker in matrix_markers):
        return False
    feature_markers = FEATURE_DIM_MARKER_RE.findall(text)
    if feature_markers and str(n) not in feature_markers:
        return False
    return True


def read_matrix_market_shape(path: Path) -> Tuple[int, int, int]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        banner = handle.readline().strip().split()
        if len(banner) < 5 or banner[0] != "%%MatrixMarket":
            raise ValueError(f"{path} is not a MatrixMarket coordinate file")
        symmetry = banner[4].lower()

        for line in handle:
            stripped = line.strip()
            if stripped and not stripped.startswith("%"):
                rows, cols, declared_nnz = (int(item) for item in stripped.split()[:3])
                break
        else:
            raise ValueError(f"{path} is missing a MatrixMarket size line")

        if symmetry not in {"symmetric", "hermitian", "skew-symmetric"}:
            return rows, cols, declared_nnz

        expanded = 0
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("%"):
                continue
            row, col = (int(item) for item in stripped.split()[:2])
            expanded += 1 if row == col else 2
        return rows, cols, expanded


def fmt(value: Optional[float]) -> str:
    if value is None:
        return "NA"
    if math.isfinite(value):
        return f"{value:.9g}"
    return "NA"


def base_row(matrix: Path, n: int, source: str, shape: Tuple[int, int, int]) -> Dict[str, str]:
    m, k, nnz = shape
    return {
        "matrix": matrix.name,
        "M": str(m),
        "K": str(k),
        "N": str(n),
        "nnz": str(nnz),
        "method": "",
        "kernel_time_ms": "NA",
        "end_to_end_time_ms": "NA",
        "preprocess_time_ms": "NA",
        "correctness_status": "unknown",
        "correctness_max_abs": "NA",
        "correctness_max_rel": "NA",
        "source": source,
        "notes": "",
    }


def parse_accspmm(
    path: Optional[Path],
    log_path: Optional[Path],
    matrix: Path,
    n: int,
    source: str,
    shape: Tuple[int, int, int],
) -> List[Dict[str, str]]:
    log_text = read_text(log_path)
    if log_text and not log_matches_case(log_text, matrix, n):
        return []
    status_match = re.search(
        r"AccSpMM\s+correctness_status=(pass|fail)\s+max_abs_error=([0-9.eE+-]+)\s+"
        r"max_allowed_abs=([0-9.eE+-]+)\s+mismatches=(\d+)",
        log_text,
    )
    if status_match:
        correctness_status = status_match.group(1)
        max_abs_error = float(status_match.group(2))
        max_allowed_abs = float(status_match.group(3))
        mismatches = status_match.group(4)
    elif "AccSpMM correctness_status=fail" in log_text:
        correctness_status = "fail"
        max_abs_error = None
        max_allowed_abs = None
        mismatch_match = re.search(r"mismatches=(\d+)", log_text)
        mismatches = mismatch_match.group(1) if mismatch_match else "NA"
    else:
        correctness_status = "unknown"
        max_abs_error = None
        max_allowed_abs = None
        mismatches = "NA"
    internal_feature_match = re.search(r"AccSpMM\s+internal_feature_dim=(\d+)\s+requested_feature_dim=(\d+)", log_text)
    internal_feature_note = ""
    if internal_feature_match:
        internal_feature_note = (
            f"; internal_feature_dim={internal_feature_match.group(1)}"
            f"; requested_feature_dim={internal_feature_match.group(2)}"
        )

    candidates: List[List[str]] = []
    if path is not None and path.exists():
        with path.open(newline="") as handle:
            for row in csv.reader(handle):
                if len(row) < 4 or row[0].strip().lower() == "matrix":
                    continue
                if row[1].strip() == str(n):
                    candidates.append(row)
    if not candidates and log_text:
        for match in re.finditer(r"^AccSpMM result:\s*$", log_text, re.MULTILINE):
            tail = log_text[match.end() :].splitlines()
            for line in tail:
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("[") or stripped.startswith("=========="):
                    break
                try:
                    row = next(csv.reader([stripped]))
                except csv.Error:
                    break
                if len(row) >= 4 and row[1].strip() == str(n):
                    candidates.append(row)
    if not candidates:
        return []
    selected = next((row for row in reversed(candidates) if Path(row[0].strip()).stem == matrix.stem), None)
    if selected is None:
        return []
    out = base_row(matrix, n, source, shape)
    out.update(
        {
            "matrix": selected[0].strip() or matrix.name,
            "N": selected[1].strip() or str(n),
            "method": "accspmm_tf32",
            "kernel_time_ms": fmt(float(selected[2])),
            "end_to_end_time_ms": fmt(float(selected[2])),
            "correctness_status": correctness_status,
            "correctness_max_abs": fmt(max_abs_error),
            "notes": (
                f"max_allowed_abs={fmt(max_allowed_abs)}; mismatches={mismatches}; "
                f"{internal_feature_note.lstrip('; ')}; "
                f"normalized_from={path}; log={log_path}"
            ).replace("; ;", ";"),
        }
    )
    return [out]


def read_preprocess_ms(path: Optional[Path], matrix: Path) -> Optional[float]:
    if path is None or not path.exists():
        return None
    rows: List[Dict[str, str]] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
    if not rows:
        return None
    selected = next((row for row in reversed(rows) if Path(row.get("dataSet", "")).stem == matrix.stem), None)
    if selected is None:
        return None
    value = selected.get("total_time(ms)")
    return float(value) if value not in (None, "") else None


def parse_timed_stage_ms(text: str, stage: str) -> Optional[float]:
    match = re.search(rf"#\s*{re.escape(stage)}\s*\[[^\d+-]*([0-9.eE+-]+)\s*ms\]", text)
    return float(match.group(1)) if match else None


def read_mp_full_preprocess_ms(log_text: str) -> Tuple[Optional[float], Dict[str, float]]:
    stages: Dict[str, float] = {}
    for stage in (
        "pack_columns_into_units",
        "match_units",
        "padding",
        "unwrap_metadata",
    ):
        value = parse_timed_stage_ms(log_text, stage)
        if value is not None:
            stages[stage] = value
    if len(stages) != 4:
        return None, stages
    return sum(stages.values()), stages


def parse_mpspmm(
    log_path: Optional[Path],
    preprocess_csv: Optional[Path],
    matrix: Path,
    n: int,
    source: str,
    shape: Tuple[int, int, int],
) -> List[Dict[str, str]]:
    text = read_text(log_path)
    if not log_matches_case(text, matrix, n):
        return []
    feature_match = re.search(r"^feature_dim=(\d+)\s*$", text, re.MULTILINE)
    if feature_match and int(feature_match.group(1)) != n:
        return []
    metric = None
    for line in text.splitlines():
        match = MP_METRIC_RE.match(line)
        if match:
            metric = match
    if metric is None:
        return []
    csv_preprocess_ms = read_preprocess_ms(preprocess_csv, matrix)
    full_preprocess_ms, preprocess_stages = read_mp_full_preprocess_ms(text)
    preprocess_ms = full_preprocess_ms if full_preprocess_ms is not None else csv_preprocess_ms
    kernel_ms = float(metric.group(4))
    end_to_end_ms = kernel_ms + preprocess_ms if preprocess_ms is not None else None
    status_match = re.search(
        rf"{MPSPMM_LABEL_RE}\s+correctness_status=(pass|fail)\s+max_abs_error=({FLOAT_TOKEN_RE})"
        rf"(?:\s+max_allowed_abs=({FLOAT_TOKEN_RE}))?\s+mismatches=(\d+)",
        text,
    )
    if status_match:
        correctness_status = status_match.group(1)
        max_abs_error = float(status_match.group(2))
        mp_mismatches = status_match.group(4)
        mp_max_allowed = status_match.group(3)
    elif re.search(rf"{MPSPMM_LABEL_RE}\s+correctness_check=pass\b", text):
        correctness_status = "pass"
        max_abs_error = None
        mp_mismatches = "0"
        mp_max_allowed = None
    elif re.search(rf"{MPSPMM_LABEL_RE}\s+correctness_check=fail\b", text):
        correctness_status = "fail"
        max_abs_error = None
        diff_match = re.search(r"Number of different elements:\s*(\d+)", text)
        mp_mismatches = diff_match.group(1) if diff_match else "NA"
        mp_max_allowed = None
    elif "Results Check Passed" in text:
        correctness_status = "pass"
        max_abs_error = None
        mp_mismatches = "0"
        mp_max_allowed = None
    elif "Number of different elements:" in text:
        correctness_status = "fail"
        max_abs_error = None
        diff_match = re.search(r"Number of different elements:\s*(\d+)", text)
        mp_mismatches = diff_match.group(1) if diff_match else "NA"
        mp_max_allowed = None
    else:
        correctness_status = "unknown"
        max_abs_error = None
        mp_mismatches = "NA"
        mp_max_allowed = None
    out = base_row(matrix, n, source, shape)
    out.update(
        {
            "method": "mp_spmm_iterative_2_4",
            "kernel_time_ms": fmt(kernel_ms),
            "end_to_end_time_ms": fmt(end_to_end_ms),
            "preprocess_time_ms": fmt(preprocess_ms),
            "correctness_status": correctness_status,
            "correctness_max_abs": fmt(max_abs_error),
            "notes": (
                f"internal_shape=padded_M:{metric.group(1)},K:{metric.group(2)},nnz:{metric.group(3)}"
                "; "
                "preprocess=iterative_cuda_full_format"
                f"; csv_match_padding_ms={fmt(csv_preprocess_ms)}"
                f"; stages={','.join(f'{name}:{fmt(value)}' for name, value in sorted(preprocess_stages.items()))}"
                f"; max_allowed_abs={mp_max_allowed if mp_max_allowed is not None else 'NA'}"
                f"; mismatches={mp_mismatches}"
                f"; normalized_from={log_path}"
            ),
        }
    )
    return [out]


def parse_libra(log_path: Optional[Path], matrix: Path, n: int, source: str, shape: Tuple[int, int, int]) -> List[Dict[str, str]]:
    text = read_text(log_path)
    if not log_matches_case(text, matrix, n):
        return []
    elapsed = re.search(r"elapsed_ms=([0-9.eE+-]+)", text)
    if not elapsed:
        return []
    parsed_shape = re.search(r"matrix=.*?\s+rows=(\d+)\s+nnz=(\d+)\s+feature_dim=(\d+)", text)
    if parsed_shape and int(parsed_shape.group(3)) != n:
        return []
    max_abs_match = re.search(r"max_abs_error=([0-9.eE+-]+)", text)
    max_abs = float(max_abs_match.group(1)) if max_abs_match else None
    mismatches_match = re.search(r"mismatches=(\d+)", text)
    mismatches = int(mismatches_match.group(1)) if mismatches_match else None
    internal_feature_match = re.search(r"libra\s+internal_feature_dim=(\d+)\s+requested_feature_dim=(\d+)", text)
    internal_feature_note = ""
    if internal_feature_match:
        internal_feature_note = (
            f"; internal_feature_dim={internal_feature_match.group(1)}"
            f"; requested_feature_dim={internal_feature_match.group(2)}"
        )
    failed = (
        "Traceback" in text
        or "AssertionError" in text
        or (mismatches is not None and mismatches > 0)
        or (mismatches is None and max_abs is not None and max_abs > 1e-3)
    )
    passed = "PASS" in text and not failed
    out = base_row(matrix, n, source, shape)
    if parsed_shape:
        out["N"] = parsed_shape.group(3)
    out.update(
        {
            "method": "libra_tf32_cuda_v2",
            "kernel_time_ms": fmt(float(elapsed.group(1))),
            "end_to_end_time_ms": fmt(float(elapsed.group(1))),
            "correctness_status": "pass" if passed else "fail",
            "correctness_max_abs": fmt(max_abs),
            "notes": (
                f"internal_shape=rows:{parsed_shape.group(1)},nnz:{parsed_shape.group(2)}"
                f"; mismatches={mismatches if mismatches is not None else 'NA'}"
                f"{internal_feature_note}"
                f"; normalized_from={log_path}"
                if parsed_shape else f"normalized_from={log_path}"
            ),
        }
    )
    return [out]


def parse_sspmm(log_path: Optional[Path], matrix: Path, n: int, source: str, shape: Tuple[int, int, int]) -> List[Dict[str, str]]:
    text = read_text(log_path)
    if not log_matches_case(text, matrix, n):
        return []
    values_source_match = re.search(r"SSpMM\s+values_source=([a-zA-Z0-9_+-]+)", text)
    values_source = values_source_match.group(1) if values_source_match else "missing"
    explicit_fail = re.search(
        r"SSpMM\s+values_source=matrix_market\s+correctness_status=fail\s+reason=([a-zA-Z0-9_+-]+)",
        text,
    )
    if explicit_fail:
        out = base_row(matrix, n, source, shape)
        out.update(
            {
                "method": "sspmm",
                "correctness_status": "fail",
                "notes": (
                    f"values_source=matrix_market; reason={explicit_fail.group(1)}"
                    f"; normalized_from={log_path}"
                ),
            }
        )
        return [out]

    shape_match = SSPMM_SHAPE_RE.search(text)
    gperf_match = SSPMM_GPERF_RE.search(text)
    if not shape_match or not gperf_match:
        return []
    m = int(shape_match.group(1))
    k = int(shape_match.group(2))
    parsed_n = int(shape_match.group(3))
    if parsed_n != n:
        return []
    nnz = int(shape_match.group(4))
    gperf = float(gperf_match.group(1))
    kernel_ms = (2.0 * nnz * parsed_n) / (gperf * 1_000_000.0) if gperf > 0.0 else None
    max_error_match = re.search(r"max error:\s*([0-9.eE+-]+)", text)
    max_error = float(max_error_match.group(1)) if max_error_match else 0.0
    max_allowed_match = re.search(r"max allowed error:\s*([0-9.eE+-]+)", text)
    max_allowed_error = float(max_allowed_match.group(1)) if max_allowed_match else None
    if "SPMM does not agree" in text:
        status = "fail"
    elif "Results verified: they agree." in text:
        status = "pass"
    else:
        status = "unknown"
    if values_source != "matrix_market" and status == "pass":
        status = "unknown"
    out = base_row(matrix, n, source, shape)
    out.update(
        {
            "N": str(parsed_n),
            "method": "sspmm",
            "kernel_time_ms": fmt(kernel_ms),
            "end_to_end_time_ms": fmt(kernel_ms),
            "correctness_status": status,
            "correctness_max_abs": fmt(max_error),
            "notes": (
                f"internal_shape=vector_M:{m},K:{k},nnz:{nnz}"
                f"; values_source={values_source}"
                f"; max_allowed_error={fmt(max_allowed_error)}"
                f"; kernel_time_ms_derived_from_gflops; normalized_from={log_path}"
            ),
        }
    )
    return [out]


def parse_plain_timed_log(
    log_path: Optional[Path],
    matrix: Path,
    n: int,
    source: str,
    shape: Tuple[int, int, int],
    label: str,
    method: str,
) -> List[Dict[str, str]]:
    text = read_text(log_path)
    if not log_matches_case(text, matrix, n):
        return []
    feature_match = re.search(r"^feature_dim=(\d+)\s*$", text, re.MULTILINE)
    if feature_match and int(feature_match.group(1)) != n:
        return []
    preprocess_match = re.search(rf"{re.escape(label)}\s+preprocess_time_ms=({FLOAT_TOKEN_RE})", text)
    metric = None
    for line in text.splitlines():
        match = PLAIN_METRIC_RE.match(line)
        if match:
            metric = match
    if metric is None:
        return []
    preprocess_ms = float(preprocess_match.group(1)) if preprocess_match else None
    kernel_ms = float(metric.group(4))
    out = base_row(matrix, n, source, shape)
    out.update(
        {
            "M": metric.group(1),
            "K": metric.group(2),
            "N": str(n),
            "nnz": metric.group(3),
            "method": method,
            "kernel_time_ms": fmt(kernel_ms),
            "end_to_end_time_ms": fmt(kernel_ms + preprocess_ms if preprocess_ms is not None else None),
            "preprocess_time_ms": fmt(preprocess_ms),
            "notes": f"normalized_from={log_path}",
        }
    )
    return [out]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--feature-dim", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source", default="external_baseline_once")
    parser.add_argument("--accspmm-csv", type=Path)
    parser.add_argument("--accspmm-log", type=Path)
    parser.add_argument("--mpspmm-log", type=Path)
    parser.add_argument("--mpspmm-preprocess-csv", type=Path)
    parser.add_argument("--libra-log", type=Path)
    parser.add_argument("--sspmm-log", type=Path)
    parser.add_argument("--dtc-log", type=Path)
    parser.add_argument("--rode-log", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    shape = read_matrix_market_shape(args.matrix)
    rows: List[Dict[str, str]] = []
    rows.extend(parse_accspmm(args.accspmm_csv, args.accspmm_log, args.matrix, args.feature_dim, args.source, shape))
    rows.extend(parse_mpspmm(args.mpspmm_log, args.mpspmm_preprocess_csv, args.matrix, args.feature_dim, args.source, shape))
    rows.extend(parse_libra(args.libra_log, args.matrix, args.feature_dim, args.source, shape))
    rows.extend(parse_sspmm(args.sspmm_log, args.matrix, args.feature_dim, args.source, shape))
    rows.extend(parse_plain_timed_log(args.dtc_log, args.matrix, args.feature_dim, args.source, shape, "DTCSpMM", "dtc_spmm"))
    rows.extend(parse_plain_timed_log(args.rode_log, args.matrix, args.feature_dim, args.source, shape, "RoDe", "rode"))

    fieldnames = [
        "matrix",
        "M",
        "K",
        "N",
        "nnz",
        "method",
        "kernel_time_ms",
        "end_to_end_time_ms",
        "preprocess_time_ms",
        "correctness_status",
        "correctness_max_abs",
        "correctness_max_rel",
        "source",
        "notes",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})
    print(f"normalized_rows={len(rows)} output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
