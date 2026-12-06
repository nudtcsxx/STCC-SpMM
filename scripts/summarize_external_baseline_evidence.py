#!/usr/bin/env python3
"""Summarize paper-grade external baseline evidence for CCF-A claims.

The reducer already contains normalized SuiteSparse1000 rows.  This script makes
P7 claim discipline auditable: every counted speedup must be same-matrix and
correctness-valid, square-only external methods are reported explicitly, and
missing/restricted SOTA baselines are carried into a paper-facing ledger instead
of silently entering final claims.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


DEFAULT_RESULT_ROOT = Path(os.environ.get("STCC_RESULT_ROOT", Path(__file__).resolve().parents[1] / "result"))
DEFAULT_REDUCER_DIR = DEFAULT_RESULT_ROOT / "SuiteSparse1000-Final" / "current" / "reducer"
DEFAULT_OUTPUT_DIR = DEFAULT_RESULT_ROOT / "STCC-CCFA-Goal" / "external-baseline-evidence"
TRUTHY = {"1", "true", "yes", "ok", "pass", "passed"}
PAPER_GRADE_BASELINES = (
    "accspmm_tf32",
    "libra_tf32_cuda_v2",
    "mp_spmm_iterative_2_4",
    "sspmm",
)
RESTRICTED_BASELINES = (
    "FlashSparse / PPoPP 2025",
    "cuTeSpMM / 2025",
    "Voltrix / 2025",
)
SQUARE_LIMITED_BASELINES = {"accspmm_tf32", "libra_tf32_cuda_v2"}


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Mapping[str, object]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def is_truthy(value: object) -> bool:
    return str(value).strip().lower() in TRUTHY


def matrix_key(value: str) -> str:
    name = Path(value or "").name
    for suffix in (".mtx", ".mmio", ".npz", ".csr", ".csv"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def parse_int(value: object, default: int = 0) -> int:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return default


def require_columns(path: Path, rows: Sequence[Mapping[str, str]], columns: Iterable[str]) -> None:
    header = set(rows[0].keys()) if rows else set()
    missing = set(columns) - header
    if missing:
        raise ValueError(f"{path} missing columns: {', '.join(sorted(missing))}")


def load_missing_ledger(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.exists():
        return {}
    rows = read_csv(path)
    if not rows:
        return {}
    require_columns(path, rows, ("baseline", "status", "required_for", "notes"))
    return {row.get("baseline", ""): row for row in rows}


def shape_of(row: Mapping[str, str]) -> str:
    m = parse_int(row.get("M"))
    k = parse_int(row.get("K"))
    if m == k and m > 0:
        return "square"
    if m > k:
        return "tall"
    if k > m:
        return "wide"
    return "unknown"


def collect_result_inventory(rows: Sequence[Mapping[str, str]]) -> Dict[str, Dict[str, object]]:
    inventory: Dict[str, Dict[str, object]] = {}
    for method in PAPER_GRADE_BASELINES:
        inventory[method] = {
            "result_rows": 0,
            "result_unique_matrices": set(),
            "result_square_matrices": set(),
            "result_nonsquare_matrices": set(),
            "result_correctness_pass_rows": 0,
            "result_correctness_fail_rows": 0,
            "result_correctness_unknown_rows": 0,
        }
    for row in rows:
        method = row.get("method", "")
        if method not in inventory:
            continue
        bucket = inventory[method]
        matrix = matrix_key(row.get("matrix", ""))
        bucket["result_rows"] = int(bucket["result_rows"]) + 1
        if matrix:
            bucket["result_unique_matrices"].add(matrix)  # type: ignore[union-attr]
            if shape_of(row) == "square":
                bucket["result_square_matrices"].add(matrix)  # type: ignore[union-attr]
            else:
                bucket["result_nonsquare_matrices"].add(matrix)  # type: ignore[union-attr]
        status = str(row.get("correctness_status", "")).strip().lower()
        if status in TRUTHY:
            bucket["result_correctness_pass_rows"] = int(bucket["result_correctness_pass_rows"]) + 1
        elif status in {"fail", "failed", "0", "false", "no"}:
            bucket["result_correctness_fail_rows"] = int(bucket["result_correctness_fail_rows"]) + 1
        else:
            bucket["result_correctness_unknown_rows"] = int(bucket["result_correctness_unknown_rows"]) + 1
    return inventory


def collect_paired_claims(rows: Sequence[Mapping[str, str]]) -> Tuple[Dict[str, Dict[str, object]], List[Dict[str, object]]]:
    claims: Dict[str, Dict[str, object]] = {}
    violations: List[Dict[str, object]] = []
    for method in PAPER_GRADE_BASELINES:
        claims[method] = {
            "paired_rows": 0,
            "paired_unique_matrices": set(),
            "paired_square_matrices": set(),
            "paired_nonsquare_matrices": set(),
            "paired_n32_rows": 0,
            "paired_n128_rows": 0,
            "paired_STCC_wins": 0,
            "paired_baseline_wins": 0,
            "paired_ties": 0,
        }
    for row_index, row in enumerate(rows, start=2):
        method = row.get("baseline_name", row.get("method", ""))
        if method not in claims:
            continue
        matrix = matrix_key(row.get("matrix", ""))
        baseline_status = row.get("baseline_correctness_status", "")
        if not is_truthy(baseline_status):
            violations.append(
                {
                    "row": row_index,
                    "matrix": matrix,
                    "N": row.get("N", ""),
                    "baseline_name": method,
                    "violation": "baseline_correctness_not_pass",
                    "value": baseline_status,
                }
            )
            continue
        if not matrix:
            violations.append(
                {
                    "row": row_index,
                    "matrix": row.get("matrix", ""),
                    "N": row.get("N", ""),
                    "baseline_name": method,
                    "violation": "missing_matrix_key",
                    "value": row.get("matrix", ""),
                }
            )
            continue
        bucket = claims[method]
        bucket["paired_rows"] = int(bucket["paired_rows"]) + 1
        bucket["paired_unique_matrices"].add(matrix)  # type: ignore[union-attr]
        if shape_of(row) == "square":
            bucket["paired_square_matrices"].add(matrix)  # type: ignore[union-attr]
        else:
            bucket["paired_nonsquare_matrices"].add(matrix)  # type: ignore[union-attr]
        n = str(row.get("N", ""))
        if n == "32":
            bucket["paired_n32_rows"] = int(bucket["paired_n32_rows"]) + 1
        elif n == "128":
            bucket["paired_n128_rows"] = int(bucket["paired_n128_rows"]) + 1
        winner = str(row.get("winner", "")).strip().lower()
        if winner == "STCC":
            bucket["paired_STCC_wins"] = int(bucket["paired_STCC_wins"]) + 1
        elif winner == "baseline":
            bucket["paired_baseline_wins"] = int(bucket["paired_baseline_wins"]) + 1
        elif winner == "tie":
            bucket["paired_ties"] = int(bucket["paired_ties"]) + 1
    return claims, violations


def count_set(value: object) -> int:
    return len(value) if isinstance(value, set) else 0


def evidence_rows(
    inventory: Mapping[str, Mapping[str, object]],
    claims: Mapping[str, Mapping[str, object]],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for method in PAPER_GRADE_BASELINES:
        inv = inventory[method]
        claim = claims[method]
        square_limited = method in SQUARE_LIMITED_BASELINES
        nonsquare_claims = count_set(claim["paired_nonsquare_matrices"])
        if square_limited and nonsquare_claims == 0:
            coverage_note = "square_only_current_claim; non-square rows excluded from paper-grade claim"
        elif square_limited:
            coverage_note = "unexpected_non_square_claims_present"
        else:
            coverage_note = "square_and_non_square_coverage" if nonsquare_claims else "square_only_observed"
        rows.append(
            {
                "baseline_name": method,
                "paper_grade": "yes" if int(claim["paired_rows"]) > 0 else "no",
                "result_rows": inv["result_rows"],
                "result_unique_matrices": count_set(inv["result_unique_matrices"]),
                "result_square_matrices": count_set(inv["result_square_matrices"]),
                "result_nonsquare_matrices": count_set(inv["result_nonsquare_matrices"]),
                "result_correctness_pass_rows": inv["result_correctness_pass_rows"],
                "result_correctness_fail_rows": inv["result_correctness_fail_rows"],
                "result_correctness_unknown_rows": inv["result_correctness_unknown_rows"],
                "paired_correctness_valid_rows": claim["paired_rows"],
                "paired_unique_matrices": count_set(claim["paired_unique_matrices"]),
                "paired_square_matrices": count_set(claim["paired_square_matrices"]),
                "paired_nonsquare_matrices": count_set(claim["paired_nonsquare_matrices"]),
                "paired_n32_rows": claim["paired_n32_rows"],
                "paired_n128_rows": claim["paired_n128_rows"],
                "paired_STCC_wins": claim["paired_STCC_wins"],
                "paired_baseline_wins": claim["paired_baseline_wins"],
                "paired_ties": claim["paired_ties"],
                "coverage_note": coverage_note,
            }
        )
    return rows


def restricted_rows(missing_ledger: Mapping[str, Mapping[str, str]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for baseline in RESTRICTED_BASELINES:
        ledger_row = missing_ledger.get(baseline, {})
        status = ledger_row.get("status", "not_in_current_missing_ledger")
        notes = ledger_row.get("notes", "")
        if baseline.startswith("FlashSparse"):
            final_claim_policy = "exclude_until_numeric_correctness_pass"
        elif baseline.startswith("cuTeSpMM"):
            final_claim_policy = "exclude_until_numeric_values_and_correctness_pass"
        elif baseline.startswith("Voltrix"):
            final_claim_policy = "exclude_on_rtx4090_sm89_without_sm90a_hardware"
        else:
            final_claim_policy = "restricted"
        rows.append(
            {
                "baseline": baseline,
                "current_status": status,
                "required_for": ledger_row.get("required_for", "supplemental SOTA context"),
                "final_claim_policy": final_claim_policy,
                "notes": notes,
            }
        )
    return rows


def write_report(output_dir: Path, evidence: Sequence[Mapping[str, object]], restricted: Sequence[Mapping[str, object]], violations: Sequence[Mapping[str, object]]) -> None:
    lines = [
        "# External Baseline Evidence Ledger",
        "",
        "Paper-grade rows are counted only when the reducer has a same-matrix paired row with baseline correctness marked pass.",
        "",
        "## Paper-grade paired coverage",
        "",
        "| Baseline | Paired rows | Unique matrices | Square | Non-square | N=32 | N=128 | Coverage note |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in evidence:
        lines.append(
            "| {baseline_name} | {paired_correctness_valid_rows} | {paired_unique_matrices} | {paired_square_matrices} | {paired_nonsquare_matrices} | {paired_n32_rows} | {paired_n128_rows} | {coverage_note} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Restricted or missing SOTA baselines",
            "",
            "| Baseline | Current status | Final-claim policy | Notes |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in restricted:
        notes = str(row.get("notes", "")).replace("|", "/")
        lines.append(
            f"| {row['baseline']} | {row['current_status']} | {row['final_claim_policy']} | {notes} |"
        )
    lines.extend(
        [
            "",
            "## Audit result",
            "",
            f"- Same-matrix/correctness violations: `{len(violations)}`.",
            "- AccSpMM/libra coverage limits are explicit in `baseline_evidence_coverage.csv`.",
            "- Restricted baselines are explicit in `baseline_restricted_claims.csv`.",
        ]
    )
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reducer-dir", type=Path, default=DEFAULT_REDUCER_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--allow-violations", action="store_true")
    args = parser.parse_args()

    results_path = args.reducer_dir / "suitesparse1000_kernel_comparison_results.csv"
    paired_path = args.reducer_dir / "suitesparse1000_kernel_comparison_paired.csv"
    missing_path = args.reducer_dir / "suitesparse1000_kernel_comparison_missing_baselines.csv"
    results = read_csv(results_path)
    paired = read_csv(paired_path)
    require_columns(
        results_path,
        results,
        ("matrix", "N", "M", "K", "method", "correctness_status"),
    )
    require_columns(
        paired_path,
        paired,
        (
            "matrix",
            "N",
            "M",
            "K",
            "baseline_name",
            "baseline_correctness_status",
            "STCC_method",
            "winner",
        ),
    )

    inventory = collect_result_inventory(results)
    claims, violations = collect_paired_claims(paired)
    coverage = evidence_rows(inventory, claims)
    restricted = restricted_rows(load_missing_ledger(missing_path))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output_dir / "baseline_evidence_coverage.csv",
        coverage,
        (
            "baseline_name",
            "paper_grade",
            "result_rows",
            "result_unique_matrices",
            "result_square_matrices",
            "result_nonsquare_matrices",
            "result_correctness_pass_rows",
            "result_correctness_fail_rows",
            "result_correctness_unknown_rows",
            "paired_correctness_valid_rows",
            "paired_unique_matrices",
            "paired_square_matrices",
            "paired_nonsquare_matrices",
            "paired_n32_rows",
            "paired_n128_rows",
            "paired_STCC_wins",
            "paired_baseline_wins",
            "paired_ties",
            "coverage_note",
        ),
    )
    write_csv(
        args.output_dir / "baseline_restricted_claims.csv",
        restricted,
        ("baseline", "current_status", "required_for", "final_claim_policy", "notes"),
    )
    write_csv(
        args.output_dir / "baseline_evidence_violations.csv",
        violations,
        ("row", "matrix", "N", "baseline_name", "violation", "value"),
    )
    write_report(args.output_dir, coverage, restricted, violations)

    if violations and not args.allow_violations:
        print(f"EXTERNAL_BASELINE_EVIDENCE_FAIL: {len(violations)} violations")
        return 1
    print(f"EXTERNAL_BASELINE_EVIDENCE_PASS: wrote {args.output_dir / 'README.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
