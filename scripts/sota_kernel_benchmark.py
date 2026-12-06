#!/usr/bin/env python3
"""Build kernel-only STCC-vs-baseline comparison tables.

This script is intentionally a reducer/normalizer: it consumes benchmark CSVs
that use the STCC schema (or a small subset of it) and emits paired kernel-only
speedup summaries.  External 2025 SOTA adapters should write the same minimal
columns and can then be passed with --extra-csv without changing this script:

matrix,M,K,N,nnz,method,kernel_time_ms,end_to_end_time_ms,preprocess_time_ms,
correctness_max_abs,correctness_max_rel,correctness_within_tolerance

Speedup convention in the generated summaries:
  STCC_speedup_over_baseline_kernel = baseline_kernel_time / STCC_kernel_time
  > 1.0 means STCC is faster; < 1.0 means the baseline is faster.
"""

from __future__ import annotations

import argparse
import csv
import os
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


STCC_PRODUCTION_METHODS = {
    "dual_bittcf_cuda_fallback",
    "dual_bittcf_cuda_warp_tiled",
    "dual_bittcf_cuda_two_stage",
    "sptc_mma_sp_sync_ptx",
    "hybrid_sptc_mma_sp_sync_ptx_cuda",
    "STCC_vector_row_tc",
    "STCC_selected",
}

REFERENCE_OR_DEBUG_METHODS = {
    "cpu_reference",
    "dual_bittcf_cpu_fallback",
    "sptc_layout_cpu_emulation",
    "sptc_layout_cuda_emulation",
}

DEFAULT_INPUTS = [
    "suitesparse_main_results.csv",
    "suitesparse_n128_light_results.csv",
    "main_results.csv",
    "same_matrix_mpspmm.csv",
    "same_matrix_dtc.csv",
    "same_matrix_accspmm.csv",
    "same_matrix_libra.csv",
    "same_matrix_rode_sputnik.csv",
]

EXPECTED_BASELINES = [
    {
        "baseline": "FlashSparse / PPoPP 2025",
        "aliases": ["flashsparse", "flash_sparse"],
        "required_for": "2025 SOTA kernel claim",
    },
    {
        "baseline": "cuTeSpMM / 2025",
        "aliases": ["cutespmm", "cute_spmm", "cute-spmm"],
        "required_for": "2025 tensor-core SOTA comparison",
    },
    {
        "baseline": "Acc-SpMM / 2025",
        "aliases": ["accspmm", "acc_spmm", "acc-spmm"],
        "required_for": "RTX 4090 SOTA comparison",
    },
    {
        "baseline": "MP-SpMM",
        "aliases": ["mp_spmm", "mp-spmm", "mpspmm"],
        "required_for": "matching-style sparse tensor-core baseline",
    },
    {
        "baseline": "DTC-SpMM",
        "aliases": ["dtc_spmm", "dtc-spmm", "dtcspmm"],
        "required_for": "dense tensor-core transformed baseline",
    },
    {
        "baseline": "RoDe",
        "aliases": ["rode"],
        "required_for": "graph SpMM baseline",
    },
    {
        "baseline": "Sputnik",
        "aliases": ["sputnik"],
        "required_for": "CUDA sparse baseline",
    },
    {
        "baseline": "libra",
        "aliases": ["libra"],
        "required_for": "local baseline already requested",
    },
    {
        "baseline": "SSpMM / TPDS 2025",
        "aliases": ["sspmm", "s_spmm"],
        "required_for": "2025 sparse tensor-core baseline",
    },
    {
        "baseline": "Voltrix / ATC 2025",
        "aliases": ["voltrix"],
        "required_for": "2025 sparse linear algebra SOTA if GPU-compatible",
    },
    {
        "baseline": "HR-SpMM / ICS 2025",
        "aliases": ["hr_spmm", "hr-spmm", "hrspmm"],
        "required_for": "2025 hybrid/reordering SOTA comparison",
    },
]


@dataclass(frozen=True)
class ResultRow:
    matrix_raw: str
    matrix_key: str
    n: int
    m: str
    k: str
    nnz: str
    method: str
    kernel_ms: float
    end_to_end_ms: Optional[float]
    preprocess_ms: Optional[float]
    correctness_status: str
    notes: str
    source_file: str
    source_label: str
    family: str

    @property
    def case_key(self) -> Tuple[str, int]:
        return self.matrix_key, self.n


def number(value: object) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.upper() == "NA":
        return None
    try:
        value_float = float(text)
    except ValueError:
        return None
    if math.isnan(value_float) or math.isinf(value_float):
        return None
    return value_float


def int_or_zero(value: object) -> int:
    parsed = number(value)
    if parsed is None:
        return 0
    return int(parsed)


def matrix_key(raw: str) -> str:
    raw = (raw or "unknown").strip()
    if not raw:
        return "unknown"
    # STCC SuiteSparse rows often store local_dataset/dataset/foo.mtx while
    # manifests/bucket files store foo.  Normalize to stem for fair pairing.
    # Some local baseline adapters use toy_sptc while the STCC harness records
    # sptc; keep those aliases paired without touching real SuiteSparse names.
    name = Path(raw).name
    for suffix in (".mtx", ".mmio", ".npz", ".csr", ".csv"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    aliases = {
        "toy_irregular": "irregular",
        "toy_powerlaw": "powerlaw",
        "toy_matching": "matching",
        "toy_sptc": "sptc",
    }
    return aliases.get(name, name)


def method_family(method: str) -> str:
    if method in STCC_PRODUCTION_METHODS:
        return "STCC"
    if method in REFERENCE_OR_DEBUG_METHODS:
        return "reference_or_debug"
    return "baseline"


def correctness_status(row: Dict[str, str], source_file: str) -> str:
    for field in ("correctness_status", "baseline_correctness_status"):
        if field not in row:
            continue
        value = str(row.get(field, "")).strip().lower()
        if value in {"1", "true", "yes", "ok", "pass", "passed", "verified"}:
            return "pass"
        if value in {"0", "false", "no", "fail", "failed", "mismatch", "error"}:
            return "fail"
        if value in {"", "na", "n/a", "unknown"}:
            return "unknown"
    if "correctness_within_tolerance" in row:
        value = str(row.get("correctness_within_tolerance", "")).strip().lower()
        if value in {"1", "true", "yes", "ok", "pass", "passed"}:
            return "pass"
        if value in {"0", "false", "no", "fail", "failed"}:
            return "fail"
        if value in {"", "na", "n/a", "unknown"}:
            return "unknown"
    if {"verified", "mismatch"}.issubset(row):
        verified = int_or_zero(row.get("verified"))
        mismatch = int_or_zero(row.get("mismatch"))
        if verified > 0 and mismatch == 0:
            return "pass"
        if mismatch > 0:
            return "fail"
    # Older local baseline adapters may not report correctness.  Keep them in
    # kernel-only tables but surface that they are not yet paper-grade evidence.
    if source_file.startswith("same_matrix_") or source_file == "main_results.csv":
        return "unknown"
    return "unknown"


def source_label(row: Dict[str, str], source_file: str) -> str:
    return row.get("source") or Path(source_file).stem


def read_result_csv(path: Path) -> List[ResultRow]:
    if not path.exists():
        return []
    rows: List[ResultRow] = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            method = (raw.get("method") or raw.get("kernel") or "").strip()
            kernel = number(raw.get("kernel_time_ms"))
            n = int_or_zero(raw.get("N"))
            matrix = (raw.get("matrix") or raw.get("name") or "").strip()
            if not method or kernel is None or kernel <= 0.0 or n <= 0 or not matrix:
                continue
            family = method_family(method)
            rows.append(
                ResultRow(
                    matrix_raw=matrix,
                    matrix_key=matrix_key(matrix),
                    n=n,
                    m=raw.get("M", ""),
                    k=raw.get("K", ""),
                    nnz=raw.get("nnz", ""),
                    method=method,
                    kernel_ms=kernel,
                    end_to_end_ms=number(raw.get("end_to_end_time_ms")),
                    preprocess_ms=number(raw.get("preprocess_time_ms")),
                    correctness_status=correctness_status(raw, path.name),
                    notes=raw.get("notes", ""),
                    source_file=path.name,
                    source_label=source_label(raw, path.name),
                    family=family,
                )
            )
    return rows


def dedupe_best(rows: Iterable[ResultRow]) -> List[ResultRow]:
    # Several aggregate files duplicate the same toy external-baseline rows
    # (for example main_results.csv plus same_matrix_*.csv).  Keep the fastest
    # observation per matrix/N/method so summaries do not double-count them.
    best: Dict[Tuple[str, int, str], ResultRow] = {}
    for row in rows:
        key = (row.matrix_key, row.n, row.method)
        previous = best.get(key)
        if previous is None or row.kernel_ms < previous.kernel_ms:
            best[key] = row
    return sorted(best.values(), key=lambda r: (r.matrix_key, r.n, r.family, r.method, r.kernel_ms))


def is_usable_for_best(row: ResultRow, include_unknown_correctness: bool) -> bool:
    if row.correctness_status == "fail":
        return False
    if row.correctness_status == "unknown" and not include_unknown_correctness:
        return False
    return True


METHOD_FILTER_ALIASES = {
    "mp_iterative_cuda": {"mp_spmm_iterative_2_4", "mpspmm_iterative_2_4", "iterative_cuda"},
}


def parse_csv_list(value: Optional[str]) -> List[str]:
    if value is None:
        return []
    return [item.strip().lower() for item in value.split(",") if item.strip()]


def parse_method_filters(value: Optional[str]) -> Set[str]:
    filters: Set[str] = set()
    for item in parse_csv_list(value):
        filters.add(item)
        filters.update(METHOD_FILTER_ALIASES.get(item, set()))
    return filters


def method_matches(method: str, filters: Set[str]) -> bool:
    if not filters:
        return True
    method_lower = method.lower()
    return any(item == method_lower or item in method_lower for item in filters)


def best_STCC_by_case(rows: Sequence[ResultRow]) -> Dict[Tuple[str, int], ResultRow]:
    best: Dict[Tuple[str, int], ResultRow] = {}
    for row in rows:
        if row.family != "STCC" or row.correctness_status == "fail":
            continue
        previous = best.get(row.case_key)
        if previous is None or row.kernel_ms < previous.kernel_ms:
            best[row.case_key] = row
    return best


def filter_STCC_methods(rows: Sequence[ResultRow], method_filters: Set[str]) -> List[ResultRow]:
    if not method_filters:
        return list(rows)
    return [
        row
        for row in rows
        if row.family != "STCC" or method_matches(row.method, method_filters)
    ]


def best_baseline_by_case(
    rows: Sequence[ResultRow], include_unknown_correctness: bool, method_filters: Optional[Set[str]] = None
) -> Dict[Tuple[str, int], ResultRow]:
    method_filters = method_filters or set()
    best: Dict[Tuple[str, int], ResultRow] = {}
    for row in rows:
        if row.family != "baseline" or not method_matches(row.method, method_filters):
            continue
        if not is_usable_for_best(row, include_unknown_correctness):
            continue
        previous = best.get(row.case_key)
        if previous is None or row.kernel_ms < previous.kernel_ms:
            best[row.case_key] = row
    return best


def read_buckets(result_dir: Path) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for filename in ("suitesparse_matrix_buckets.csv", "matrix_buckets.csv"):
        path = result_dir / filename
        if not path.exists():
            continue
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                key = matrix_key(row.get("matrix", ""))
                if not key:
                    continue
                if filename == "suitesparse_matrix_buckets.csv":
                    bucket_label = "/".join(
                        part
                        for part in [
                            row.get("size_bucket", ""),
                            row.get("shape_bucket", ""),
                            row.get("density_bucket", ""),
                        ]
                        if part
                    )
                else:
                    bucket_label = row.get("bucket", "")
                out[key] = {
                    "bucket_label": bucket_label or "unknown",
                    "size_bucket": row.get("size_bucket", ""),
                    "shape_bucket": row.get("shape_bucket", ""),
                    "density_bucket": row.get("density_bucket", ""),
                    "bucket": row.get("bucket", ""),
                }
    return out


def gmean(values: Sequence[float]) -> Optional[float]:
    positives = [value for value in values if value > 0.0 and math.isfinite(value)]
    if not positives:
        return None
    return math.exp(sum(math.log(value) for value in positives) / len(positives))


def gmean_time(values: Sequence[float]) -> Optional[float]:
    finite = [value for value in values if value >= 0.0 and math.isfinite(value)]
    if not finite:
        return None
    if any(value == 0.0 for value in finite):
        return 0.0
    return gmean(finite)


def fmt(value: Optional[float]) -> str:
    if value is None:
        return "NA"
    return f"{value:.6g}"


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def build_paired_rows(
    rows: Sequence[ResultRow],
    buckets: Dict[str, Dict[str, str]],
    include_unknown_correctness: bool,
    baseline_method_filters: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    baseline_method_filters = baseline_method_filters or set()
    STCC_best = best_STCC_by_case(rows)
    baseline_best = best_baseline_by_case(rows, include_unknown_correctness, baseline_method_filters)
    paired: List[Dict[str, object]] = []

    for baseline in rows:
        if baseline.family != "baseline" or not method_matches(baseline.method, baseline_method_filters):
            continue
        if not is_usable_for_best(baseline, include_unknown_correctness):
            continue
        STCC = STCC_best.get(baseline.case_key)
        if STCC is None:
            continue
        speedup = baseline.kernel_ms / STCC.kernel_ms
        bucket = buckets.get(baseline.matrix_key, {})
        paired.append(
            {
                "matrix": baseline.matrix_key,
                "N": baseline.n,
                "M": baseline.m or STCC.m,
                "K": baseline.k or STCC.k,
                "nnz": baseline.nnz or STCC.nnz,
                "bucket_label": bucket.get("bucket_label", "unknown"),
                "baseline_method": baseline.method,
                "baseline_source": baseline.source_label,
                "baseline_name": baseline.method,
                "baseline_kernel_time_ms": fmt(baseline.kernel_ms),
                "baseline_correctness_status": baseline.correctness_status,
                "STCC_method": STCC.method,
                "STCC_source": STCC.source_label,
                "STCC_kernel_time_ms": fmt(STCC.kernel_ms),
                "STCC_speedup_over_baseline_kernel": fmt(speedup),
                "baseline_speedup_over_STCC_kernel": fmt(1.0 / speedup if speedup > 0.0 else None),
                "winner": "STCC" if speedup > 1.02 else ("baseline" if speedup < 0.98 else "tie"),
            }
        )

    best_rows: List[Dict[str, object]] = []
    for case, baseline in sorted(baseline_best.items()):
        STCC = STCC_best.get(case)
        if STCC is None:
            continue
        speedup = baseline.kernel_ms / STCC.kernel_ms
        bucket = buckets.get(baseline.matrix_key, {})
        best_rows.append(
            {
                "matrix": baseline.matrix_key,
                "N": baseline.n,
                "M": baseline.m or STCC.m,
                "K": baseline.k or STCC.k,
                "nnz": baseline.nnz or STCC.nnz,
                "bucket_label": bucket.get("bucket_label", "unknown"),
                "baseline_method": "best_external::" + baseline.method,
                "baseline_source": baseline.source_label,
                "baseline_name": baseline.method,
                "baseline_kernel_time_ms": fmt(baseline.kernel_ms),
                "baseline_correctness_status": baseline.correctness_status,
                "STCC_method": STCC.method,
                "STCC_source": STCC.source_label,
                "STCC_kernel_time_ms": fmt(STCC.kernel_ms),
                "STCC_speedup_over_baseline_kernel": fmt(speedup),
                "baseline_speedup_over_STCC_kernel": fmt(1.0 / speedup if speedup > 0.0 else None),
                "winner": "STCC" if speedup > 1.02 else ("baseline" if speedup < 0.98 else "tie"),
            }
        )
    return paired, best_rows


def summarize_pairs(paired: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[str, str], List[Dict[str, object]]] = {}
    for row in paired:
        groups.setdefault((str(row["baseline_method"]), str(row["baseline_source"])), []).append(row)

    out: List[Dict[str, object]] = []
    for (method, source), group in sorted(groups.items()):
        speedups = [number(row["STCC_speedup_over_baseline_kernel"]) for row in group]
        speedups = [value for value in speedups if value is not None]
        if not speedups:
            continue
        wins = sum(1 for row in group if row.get("winner") == "STCC")
        losses = sum(1 for row in group if row.get("winner") == "baseline")
        ties = len(group) - wins - losses
        out.append(
            {
                "baseline_method": method,
                "baseline_source": source,
                "paired_cases": len(group),
                "unique_matrices": len({row["matrix"] for row in group}),
                "gmean_STCC_speedup_over_baseline_kernel": fmt(gmean(speedups)),
                "avg_STCC_speedup_over_baseline_kernel": fmt(statistics.fmean(speedups)),
                "median_STCC_speedup_over_baseline_kernel": fmt(statistics.median(speedups)),
                "min_STCC_speedup_over_baseline_kernel": fmt(min(speedups)),
                "max_STCC_speedup_over_baseline_kernel": fmt(max(speedups)),
                "STCC_wins": wins,
                "baseline_wins": losses,
                "ties": ties,
                "STCC_win_rate": fmt(wins / len(group) if group else None),
                "baseline_gmean_speedup_over_STCC_kernel": fmt(
                    gmean([1.0 / value for value in speedups if value > 0.0])
                ),
            }
        )
    return out


def summarize_overall_best(best_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    speedups = [number(row["STCC_speedup_over_baseline_kernel"]) for row in best_rows]
    speedups = [value for value in speedups if value is not None]
    if not speedups:
        return []
    wins = sum(1 for row in best_rows if row.get("winner") == "STCC")
    losses = sum(1 for row in best_rows if row.get("winner") == "baseline")
    return [
        {
            "baseline_method": "best_external_overall",
            "baseline_source": "mixed",
            "paired_cases": len(best_rows),
            "unique_matrices": len({row["matrix"] for row in best_rows}),
            "gmean_STCC_speedup_over_baseline_kernel": fmt(gmean(speedups)),
            "avg_STCC_speedup_over_baseline_kernel": fmt(statistics.fmean(speedups)),
            "median_STCC_speedup_over_baseline_kernel": fmt(statistics.median(speedups)),
            "min_STCC_speedup_over_baseline_kernel": fmt(min(speedups)),
            "max_STCC_speedup_over_baseline_kernel": fmt(max(speedups)),
            "STCC_wins": wins,
            "baseline_wins": losses,
            "ties": len(best_rows) - wins - losses,
            "STCC_win_rate": fmt(wins / len(best_rows) if best_rows else None),
            "baseline_gmean_speedup_over_STCC_kernel": fmt(
                gmean([1.0 / value for value in speedups if value > 0.0])
            ),
        }
    ]


def summarize_buckets(best_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[str, int], List[Dict[str, object]]] = {}
    for row in best_rows:
        groups.setdefault((str(row.get("bucket_label", "unknown")), int(row.get("N", 0))), []).append(row)
    out: List[Dict[str, object]] = []
    for (bucket, n), group in sorted(groups.items()):
        speedups = [number(row["STCC_speedup_over_baseline_kernel"]) for row in group]
        speedups = [value for value in speedups if value is not None]
        if not speedups:
            continue
        wins = sum(1 for row in group if row.get("winner") == "STCC")
        losses = sum(1 for row in group if row.get("winner") == "baseline")
        out.append(
            {
                "bucket_label": bucket,
                "N": n,
                "paired_cases": len(group),
                "gmean_STCC_speedup_over_best_external_kernel": fmt(gmean(speedups)),
                "median_STCC_speedup_over_best_external_kernel": fmt(statistics.median(speedups)),
                "STCC_wins": wins,
                "baseline_wins": losses,
                "ties": len(group) - wins - losses,
            }
        )
    return out


def summarize_acceptance_by_n(
    best_rows: Sequence[Dict[str, object]], required_ns: Sequence[int], min_speedup: Optional[float]
) -> List[Dict[str, object]]:
    groups: Dict[int, List[Dict[str, object]]] = {}
    for row in best_rows:
        groups.setdefault(int(row.get("N", 0)), []).append(row)
    ns = list(required_ns) if required_ns else sorted(groups)
    out: List[Dict[str, object]] = []
    for n in ns:
        group = groups.get(n, [])
        speedups = [number(row["STCC_speedup_over_baseline_kernel"]) for row in group]
        speedups = [value for value in speedups if value is not None]
        gmean_speedup = gmean(speedups)
        passed = bool(speedups) and (min_speedup is None or (gmean_speedup is not None and gmean_speedup >= min_speedup))
        if not speedups:
            reason = "no_paired_cases"
        elif min_speedup is not None and gmean_speedup is not None and gmean_speedup < min_speedup:
            reason = f"gmean_below_{fmt(min_speedup)}"
        else:
            reason = ""
        out.append(
            {
                "N": n,
                "paired_cases": len(group),
                "unique_matrices": len({row["matrix"] for row in group}),
                "gmean_STCC_speedup_over_best_external_kernel": fmt(gmean_speedup),
                "median_STCC_speedup_over_best_external_kernel": fmt(
                    statistics.median(speedups) if speedups else None
                ),
                "min_required_speedup": fmt(min_speedup),
                "pass": "pass" if passed else "fail",
                "reason": reason,
            }
        )
    return out


def summarize_preprocess_acceptance(
    rows: Sequence[ResultRow],
    baseline_method_filters: Set[str],
    STCC_method_filters: Optional[Set[str]] = None,
    include_failed_baseline: bool = False,
) -> List[Dict[str, object]]:
    STCC_method_filters = STCC_method_filters or set()
    STCC_by_case: Dict[Tuple[str, int], ResultRow] = {}
    baseline_by_case: Dict[Tuple[str, int], ResultRow] = {}
    for row in rows:
        if row.preprocess_ms is None or row.preprocess_ms < 0.0:
            continue
        if (
            row.family == "STCC"
            and row.correctness_status != "fail"
            and method_matches(row.method, STCC_method_filters)
        ):
            previous = STCC_by_case.get(row.case_key)
            if previous is None or row.preprocess_ms < (previous.preprocess_ms or math.inf):
                STCC_by_case[row.case_key] = row
        elif row.family == "baseline" and method_matches(row.method, baseline_method_filters):
            if row.correctness_status == "fail" and not include_failed_baseline:
                continue
            previous = baseline_by_case.get(row.case_key)
            if previous is None or row.preprocess_ms < (previous.preprocess_ms or math.inf):
                baseline_by_case[row.case_key] = row

    paired_cases = sorted(set(STCC_by_case) & set(baseline_by_case))
    groups: Dict[int, List[Tuple[ResultRow, ResultRow]]] = {}
    for case in paired_cases:
        groups.setdefault(case[1], []).append((STCC_by_case[case], baseline_by_case[case]))

    out: List[Dict[str, object]] = []
    for n, group in sorted(groups.items()):
        STCC_times = [STCC.preprocess_ms for STCC, _ in group if STCC.preprocess_ms is not None]
        baseline_times = [baseline.preprocess_ms for _, baseline in group if baseline.preprocess_ms is not None]
        STCC_gmean = gmean_time(STCC_times)
        baseline_gmean = gmean_time(baseline_times)
        if STCC_gmean is None or baseline_gmean is None:
            speedup = None
            passed = False
            reason = "missing_preprocess_time"
        elif STCC_gmean == 0.0 and baseline_gmean > 0.0:
            speedup = math.inf
            passed = True
            reason = ""
        elif STCC_gmean > 0.0:
            speedup = baseline_gmean / STCC_gmean
            passed = STCC_gmean < baseline_gmean
            reason = "" if passed else "STCC_gmean_not_less_than_baseline"
        else:
            speedup = None
            passed = False
            reason = "both_preprocess_gmean_zero"
        out.append(
            {
                "N": n,
                "paired_cases": len(group),
                "unique_matrices": len({STCC.matrix_key for STCC, _ in group}),
                "STCC_gmean_preprocess_ms": fmt(STCC_gmean),
                "baseline_gmean_preprocess_ms": fmt(baseline_gmean),
                "baseline_over_STCC_preprocess_speedup": "inf" if speedup == math.inf else fmt(speedup),
                "baseline_methods": ";".join(sorted(baseline_method_filters)),
                "STCC_methods": ";".join(sorted(STCC_method_filters)) if STCC_method_filters else "all",
                "pass": "pass" if passed else "fail",
                "reason": reason,
            }
        )
    if not out:
        out.append(
            {
                "N": "all",
                "paired_cases": 0,
                "unique_matrices": 0,
                "STCC_gmean_preprocess_ms": "NA",
                "baseline_gmean_preprocess_ms": "NA",
                "baseline_over_STCC_preprocess_speedup": "NA",
                "baseline_methods": ";".join(sorted(baseline_method_filters)),
                "pass": "fail",
                "reason": "no_paired_preprocess_cases",
            }
        )
    return out


def scan_sspmm_status(result_dir: Path) -> Tuple[str, str]:
    path = result_dir / "sspmm_local_variants.csv"
    if not path.exists():
        return "missing", "sspmm_local_variants.csv not found"
    verified = 0
    mismatch = 0
    rows = 0
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows += 1
            verified += int_or_zero(row.get("verified"))
            mismatch += int_or_zero(row.get("mismatch"))
    if verified > 0 and mismatch == 0:
        return "present", f"variant_rows={rows}; verified={verified}; mismatch={mismatch}"
    if mismatch > 0:
        return "present_but_correctness_failed", f"variant_rows={rows}; verified={verified}; mismatch={mismatch}"
    return "present_but_unverified", f"variant_rows={rows}; verified={verified}; mismatch={mismatch}"


def missing_baseline_rows(
    rows: Sequence[ResultRow], result_dir: Path, include_unknown_correctness: bool
) -> List[Dict[str, object]]:
    method_status: Dict[str, set[str]] = {}
    method_notes: Dict[str, set[str]] = {}
    for row in rows:
        if row.family != "baseline":
            continue
        method_status.setdefault(row.method.lower(), set()).add(row.correctness_status)
        if row.notes:
            method_notes.setdefault(row.method.lower(), set()).add(row.notes)
    methods = set(method_status)
    out: List[Dict[str, object]] = []
    for expected in EXPECTED_BASELINES:
        aliases = expected["aliases"]
        matched = sorted(method for method in methods if any(alias in method for alias in aliases))
        if matched:
            unit_pattern_only = expected["baseline"].startswith("FlashSparse") and any(
                "unit_pattern_values_flashsparse" in note or "matrixmarket_field=real_ignored" in note
                for method in matched
                for note in method_notes.get(method, set())
            )
            if unit_pattern_only:
                status = "present_but_unit_pattern_only"
            elif include_unknown_correctness or any("pass" in method_status[method] for method in matched):
                status = "present"
            elif any("fail" in method_status[method] for method in matched):
                status = "present_but_correctness_failed"
            else:
                status = "present_but_unverified"
        else:
            status = "missing_adapter_or_results"
        notes = "matched_methods=" + ";".join(matched) if matched else "no comparable rows in current kernel CSVs"
        if matched and status == "present_but_unit_pattern_only":
            notes += "; FlashSparse artifact rows validate unit-valued graph pattern, not MatrixMarket numeric values"
        if matched and status == "present_but_unverified":
            notes += "; correctness=unknown"
        if matched and status == "present_but_correctness_failed":
            details = []
            for method in matched:
                statuses = ";".join(sorted(method_status.get(method, set())))
                details.append(f"{method}:{statuses}")
            notes += "; correctness_statuses=" + "|".join(details)
        if expected["baseline"].startswith("SSpMM"):
            sspmm_status, sspmm_notes = scan_sspmm_status(result_dir)
            if status != "present":
                status = sspmm_status
            notes = sspmm_notes if sspmm_status != "missing" else notes
        out.append(
            {
                "baseline": expected["baseline"],
                "status": status,
                "required_for": expected["required_for"],
                "notes": notes,
            }
        )
    return out


def write_report(
    path: Path,
    rows: Sequence[ResultRow],
    summary: Sequence[Dict[str, object]],
    best_summary: Sequence[Dict[str, object]],
    missing: Sequence[Dict[str, object]],
    outputs: Sequence[Path],
    acceptance_rows: Sequence[Dict[str, object]],
    preprocess_rows: Sequence[Dict[str, object]],
    acceptance_best_of: Set[str],
    preprocess_baseline: Set[str],
    STCC_methods: Set[str],
) -> None:
    families = {family: sum(1 for row in rows if row.family == family) for family in sorted({r.family for r in rows})}
    lines = [
        "# SOTA Kernel Benchmark Report",
        "",
        "Speedup convention: `STCC_speedup_over_baseline_kernel = baseline_kernel_time / STCC_kernel_time`; values above 1 mean STCC is faster.",
        "",
        "## Input coverage",
        "",
        f"- normalized rows: {len(rows)}",
    ]
    for family, count in families.items():
        lines.append(f"- {family}: {count}")
    current_has_2025 = False
    for item in missing:
        if item["baseline"] in {
            "FlashSparse / PPoPP 2025",
            "cuTeSpMM / 2025",
            "SSpMM / TPDS 2025",
            "Voltrix / ATC 2025",
            "HR-SpMM / ICS 2025",
        } and item["status"] == "present":
            current_has_2025 = True
    lines.extend(["", "## Key summaries", ""])
    if not current_has_2025:
        lines.append(
            "- No paper-grade 2025 SOTA baseline is present yet; current paired summaries are "
            "cuSPARSE plus local same-matrix smoke baselines."
        )
    if best_summary:
        row = next((item for item in best_summary if item.get("baseline_method") == "best_external_overall"), best_summary[0])
        lines.append(
            "- Best external overall: "
            f"{row.get('paired_cases')} paired cases, gmean STCC speedup "
            f"{row.get('gmean_STCC_speedup_over_baseline_kernel')}x, "
            f"STCC wins {row.get('STCC_wins')}/{row.get('paired_cases')}."
        )
    for item in summary[:8]:
        lines.append(
            f"- {item.get('baseline_method')} ({item.get('baseline_source')}): "
            f"n={item.get('paired_cases')}, gmean={item.get('gmean_STCC_speedup_over_baseline_kernel')}x, "
            f"wins={item.get('STCC_wins')}, losses={item.get('baseline_wins')}."
        )

    if acceptance_rows or preprocess_rows:
        lines.extend(["", "## Configured Acceptance Gates", ""])
        if acceptance_best_of:
            lines.append(
                "- Kernel best-of baseline filters: "
                f"`{','.join(sorted(acceptance_best_of))}`."
            )
        if STCC_methods:
            lines.append(f"- STCC method filters: `{','.join(sorted(STCC_methods))}`.")
        if acceptance_rows:
            lines.extend(
                [
                    "",
                    "| N | Paired cases | Gmean speedup | Required | Pass | Reason |",
                    "| ---: | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for row in acceptance_rows:
                lines.append(
                    "| {N} | {paired_cases} | `{gmean}` | `{required}` | {passed} | {reason} |".format(
                        N=row.get("N"),
                        paired_cases=row.get("paired_cases"),
                        gmean=row.get("gmean_STCC_speedup_over_best_external_kernel"),
                        required=row.get("min_required_speedup"),
                        passed=row.get("pass"),
                        reason=row.get("reason", ""),
                    )
                )
        if preprocess_rows:
            if preprocess_baseline:
                lines.append(
                    f"- Preprocessing baseline filters: `{','.join(sorted(preprocess_baseline))}`."
                )
            lines.extend(
                [
                    "",
                    "| N | Paired cases | STCC preprocess gmean ms | Baseline preprocess gmean ms | Baseline/STCC | Pass | Reason |",
                    "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for row in preprocess_rows:
                lines.append(
                    "| {N} | {paired_cases} | `{STCC}` | `{baseline}` | `{speedup}` | {passed} | {reason} |".format(
                        N=row.get("N"),
                        paired_cases=row.get("paired_cases"),
                        STCC=row.get("STCC_gmean_preprocess_ms"),
                        baseline=row.get("baseline_gmean_preprocess_ms"),
                        speedup=row.get("baseline_over_STCC_preprocess_speedup"),
                        passed=row.get("pass"),
                        reason=row.get("reason", ""),
                    )
                )

    configured_labels = {
        "Acc-SpMM / 2025",
        "MP-SpMM",
        "libra",
        "SSpMM / TPDS 2025",
    }
    configured_missing = [item for item in missing if item["baseline"] in configured_labels]
    optional_missing = [item for item in missing if item["baseline"] not in configured_labels]
    lines.extend(["", "## Configured Baseline Coverage", ""])
    for item in configured_missing:
        lines.append(f"- {item['baseline']}: {item['status']} — {item['notes']}")

    lines.extend(["", "## Optional / Not Configured Baselines", ""])
    lines.append(
        "These adapters are tracked for broader SOTA positioning but are not part of the configured SuiteSparse1000 acceptance best-of gate unless explicitly passed as comparable CSV inputs."
    )
    for item in optional_missing:
        if item["status"] != "present":
            lines.append(f"- {item['baseline']}: {item['status']} — {item['notes']}")
    lines.extend(["", "## Artifacts", ""])
    for output in outputs:
        lines.append(f"- `{output}`")
    lines.append("")
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", default=os.environ.get("STCC_RESULT_ROOT", "results"))
    parser.add_argument(
        "--input-csv",
        action="append",
        default=[],
        help="CSV path or filename under --result-dir. Can be repeated. Defaults to SuiteSparse/main STCC summaries plus same-matrix external baseline CSVs.",
    )
    parser.add_argument(
        "--extra-csv",
        action="append",
        default=[],
        help="Additional external SOTA adapter CSV path. Can be repeated.",
    )
    parser.add_argument("--output-prefix", default="sota_kernel")
    parser.add_argument(
        "--strict-correctness",
        action="store_true",
        help="Exclude baseline rows with unknown correctness from best-baseline summaries. Failed rows are always excluded.",
    )
    parser.add_argument(
        "--acceptance-best-of",
        default=None,
        help="Comma-separated baseline method filters for acceptance best-of summaries, e.g. accspmm_tf32,libra_tf32_cuda_v2,mp_spmm_iterative_2_4,sspmm.",
    )
    parser.add_argument(
        "--acceptance-min-speedup",
        type=float,
        default=None,
        help="If set, fail with nonzero exit when any --acceptance-by-n gmean speedup is below this threshold.",
    )
    parser.add_argument(
        "--acceptance-by-n",
        default=None,
        help="Comma-separated N values that must each pass --acceptance-min-speedup.",
    )
    parser.add_argument(
        "--preprocess-baseline",
        default=None,
        help="Comma-separated baseline method filters for preprocessing acceptance, e.g. mp_iterative_cuda or mp_spmm_iterative_2_4.",
    )
    parser.add_argument(
        "--preprocess-include-failed-baseline",
        action="store_true",
        help="Include baseline rows with failed kernel correctness in preprocessing-only acceptance when preprocessing time is still measured.",
    )
    parser.add_argument(
        "--STCC-methods",
        default=None,
        help="Comma-separated STCC method filters for acceptance and preprocessing summaries, e.g. STCC_selected.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = Path(__file__).resolve().parents[1] / result_dir
    result_dir.mkdir(parents=True, exist_ok=True)
    input_names = args.input_csv or DEFAULT_INPUTS
    paths: List[Path] = []
    for item in [*input_names, *args.extra_csv]:
        path = Path(item)
        if not path.is_absolute() and not path.exists():
            path = result_dir / item
        paths.append(path)

    rows = dedupe_best(row for path in paths for row in read_result_csv(path))
    include_unknown = not args.strict_correctness
    acceptance_best_of = parse_method_filters(args.acceptance_best_of)
    STCC_methods = parse_method_filters(args.STCC_methods)
    acceptance_ns = [int(item) for item in parse_csv_list(args.acceptance_by_n)] if args.acceptance_by_n else []
    preprocess_baseline = parse_method_filters(args.preprocess_baseline)
    rows_for_acceptance = filter_STCC_methods(rows, STCC_methods)
    buckets = read_buckets(result_dir)
    paired, best_rows = build_paired_rows(rows_for_acceptance, buckets, include_unknown, acceptance_best_of)
    summary = summarize_pairs(paired)
    best_summary = summarize_overall_best(best_rows) + summarize_pairs(best_rows)
    missing = missing_baseline_rows(rows, result_dir, include_unknown)
    bucket_rows = summarize_buckets(best_rows)
    acceptance_rows = summarize_acceptance_by_n(best_rows, acceptance_ns, args.acceptance_min_speedup)
    preprocess_rows = []
    if preprocess_baseline:
        preprocess_rows = summarize_preprocess_acceptance(
            rows,
            preprocess_baseline,
            STCC_methods,
            include_failed_baseline=args.preprocess_include_failed_baseline,
        )

    result_rows = [
        {
            "matrix": row.matrix_key,
            "matrix_raw": row.matrix_raw,
            "N": row.n,
            "M": row.m,
            "K": row.k,
            "nnz": row.nnz,
            "method": row.method,
            "family": row.family,
            "source_file": row.source_file,
            "source": row.source_label,
            "kernel_time_ms": fmt(row.kernel_ms),
            "end_to_end_time_ms": fmt(row.end_to_end_ms),
            "preprocess_time_ms": fmt(row.preprocess_ms),
            "correctness_status": row.correctness_status,
            "notes": row.notes,
        }
        for row in rows
    ]

    output_prefix = result_dir / args.output_prefix
    outputs = [
        output_prefix.with_name(f"{args.output_prefix}_results.csv"),
        output_prefix.with_name(f"{args.output_prefix}_paired.csv"),
        output_prefix.with_name(f"{args.output_prefix}_best_external.csv"),
        output_prefix.with_name(f"{args.output_prefix}_summary.csv"),
        output_prefix.with_name(f"{args.output_prefix}_best_external_summary.csv"),
        output_prefix.with_name(f"{args.output_prefix}_wins_by_bucket.csv"),
        output_prefix.with_name(f"{args.output_prefix}_missing_baselines.csv"),
        output_prefix.with_name(f"{args.output_prefix}_run_report.md"),
        output_prefix.with_name(f"{args.output_prefix}_acceptance_by_n.csv"),
        output_prefix.with_name(f"{args.output_prefix}_preprocess_acceptance.csv"),
    ]

    write_csv(
        outputs[0],
        [
            "matrix",
            "matrix_raw",
            "N",
            "M",
            "K",
            "nnz",
            "method",
            "family",
            "source_file",
            "source",
            "kernel_time_ms",
            "end_to_end_time_ms",
            "preprocess_time_ms",
            "correctness_status",
            "notes",
        ],
        result_rows,
    )
    pair_fields = [
        "matrix",
        "N",
        "M",
        "K",
        "nnz",
        "bucket_label",
        "baseline_method",
        "baseline_source",
        "baseline_name",
        "baseline_kernel_time_ms",
        "baseline_correctness_status",
        "STCC_method",
        "STCC_source",
        "STCC_kernel_time_ms",
        "STCC_speedup_over_baseline_kernel",
        "baseline_speedup_over_STCC_kernel",
        "winner",
    ]
    write_csv(outputs[1], pair_fields, paired)
    write_csv(outputs[2], pair_fields, best_rows)
    summary_fields = [
        "baseline_method",
        "baseline_source",
        "paired_cases",
        "unique_matrices",
        "gmean_STCC_speedup_over_baseline_kernel",
        "avg_STCC_speedup_over_baseline_kernel",
        "median_STCC_speedup_over_baseline_kernel",
        "min_STCC_speedup_over_baseline_kernel",
        "max_STCC_speedup_over_baseline_kernel",
        "STCC_wins",
        "baseline_wins",
        "ties",
        "STCC_win_rate",
        "baseline_gmean_speedup_over_STCC_kernel",
    ]
    write_csv(outputs[3], summary_fields, summary)
    write_csv(outputs[4], summary_fields, best_summary)
    write_csv(
        outputs[5],
        [
            "bucket_label",
            "N",
            "paired_cases",
            "gmean_STCC_speedup_over_best_external_kernel",
            "median_STCC_speedup_over_best_external_kernel",
            "STCC_wins",
            "baseline_wins",
            "ties",
        ],
        bucket_rows,
    )
    write_csv(outputs[6], ["baseline", "status", "required_for", "notes"], missing)
    write_report(
        outputs[7],
        rows,
        summary,
        best_summary,
        missing,
        outputs[:7],
        acceptance_rows,
        preprocess_rows,
        acceptance_best_of,
        preprocess_baseline,
        STCC_methods,
    )
    write_csv(
        outputs[8],
        [
            "N",
            "paired_cases",
            "unique_matrices",
            "gmean_STCC_speedup_over_best_external_kernel",
            "median_STCC_speedup_over_best_external_kernel",
            "min_required_speedup",
            "pass",
            "reason",
        ],
        acceptance_rows,
    )
    write_csv(
        outputs[9],
        [
            "N",
            "paired_cases",
            "unique_matrices",
            "STCC_gmean_preprocess_ms",
            "baseline_gmean_preprocess_ms",
            "baseline_over_STCC_preprocess_speedup",
            "baseline_methods",
            "pass",
            "reason",
            "STCC_methods",
        ],
        preprocess_rows,
    )

    print(f"read {len(rows)} normalized rows from {len(paths)} CSV inputs")
    for output in outputs:
        print(output)
    failures = []
    if args.acceptance_min_speedup is not None or acceptance_ns:
        failures.extend(
            f"N={row['N']} kernel acceptance failed: {row['reason'] or row['gmean_STCC_speedup_over_best_external_kernel']}"
            for row in acceptance_rows
            if row.get("pass") != "pass"
        )
    if preprocess_baseline:
        failures.extend(
            f"N={row['N']} preprocess acceptance failed: {row['reason']}"
            for row in preprocess_rows
            if row.get("pass") != "pass"
        )
    if failures:
        for failure in failures:
            print(f"ACCEPTANCE_FAIL: {failure}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
