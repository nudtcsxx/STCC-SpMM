from __future__ import annotations

import collections
import math
from pathlib import Path

from .common import (
    ARCHIVED_5080_BASELINES,
    ARCHIVED_5080_STCC,
    DATASET_ROOT,
    OUTPUT_ROOT,
    PATH_ABLATION_RESULTS,
    SAMPLING_MANIFEST,
    as_float,
    bootstrap_geomean_ci,
    ensure_dir,
    fmt,
    geomean,
    matrix_header,
    median,
    quantile,
    read_csv,
    spearman,
    stable_fold,
    write_csv,
)

THRESHOLD_GRID = (
    0.0,
    0.001,
    0.0025,
    0.005,
    0.01,
    0.02,
    0.025,
    0.03,
    0.035,
    0.04,
    0.05,
    0.075,
    0.10,
    0.15,
    0.25,
)


def _selector_cases() -> list[dict[str, object]]:
    rows = read_csv(PATH_ABLATION_RESULTS)
    by_case: dict[tuple[str, int], dict[str, dict[str, str]]] = collections.defaultdict(dict)
    for row in rows:
        if row.get("bucket") != "small" or row.get("status") != "pass":
            continue
        key = (row["matrix_name"], int(row["N"]))
        by_case[key][row["panel_policy"]] = row
    cases: list[dict[str, object]] = []
    for (matrix, n_value), policies in by_case.items():
        if "hybrid" not in policies or "all-sptc" not in policies:
            continue
        hybrid = policies["hybrid"]
        sptc = policies["all-sptc"]
        tasks = max(1, int(float(hybrid["task_count"])))
        cases.append(
            {
                "matrix": matrix,
                "N": n_value,
                "nnz": int(float(hybrid["declared_nnz"])),
                "hybrid_ms": as_float(hybrid["kernel_time_ms"]),
                "sptc_ms": as_float(sptc["kernel_time_ms"]),
                "false_zero_ratio": as_float(hybrid["false_zero_ratio"]),
                "residual_share": int(float(hybrid["cuda_task_count"])) / tasks,
                "fold": stable_fold(matrix, 5),
            }
        )
    cases.sort(key=lambda row: (int(row["N"]), str(row["matrix"])))
    return cases


def _choose_threshold(train: list[dict[str, object]]) -> float:
    thresholds = set(THRESHOLD_GRID)
    thresholds.update(float(row["residual_share"]) for row in train)
    best: tuple[float, float] | None = None
    for threshold in sorted(thresholds):
        total = 0.0
        for row in train:
            use_hybrid = int(row["N"]) == 128 and float(row["residual_share"]) >= threshold
            total += float(row["hybrid_ms"] if use_hybrid else row["sptc_ms"])
        candidate = (total, threshold)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        return 0.05
    return best[1]


def _policy_metrics(
    cases: list[dict[str, object]],
    times: list[float],
    baseline_times: list[float],
) -> dict[str, float]:
    ratios = [baseline / time for baseline, time in zip(baseline_times, times) if time > 0.0]
    return {
        "cases": float(len(cases)),
        "geomean_speedup_vs_all_sptc": geomean(ratios),
        "median_speedup_vs_all_sptc": median(ratios),
        "aggregate_time_ratio": sum(baseline_times) / sum(times),
        "wins_vs_all_sptc": float(sum(time < baseline for time, baseline in zip(times, baseline_times))),
        "total_policy_ms": sum(times),
    }


def analyze_selector(output_root: Path = OUTPUT_ROOT) -> None:
    cases = _selector_cases()
    if not cases:
        raise RuntimeError("no paired selector cases")
    output = ensure_dir(output_root / "selector_oracle")

    fold_rows: list[dict[str, object]] = []
    predictor_by_case: dict[tuple[str, int], tuple[float, int]] = {}
    for fold in range(5):
        train = [row for row in cases if int(row["fold"]) != fold]
        test = [row for row in cases if int(row["fold"]) == fold]
        threshold = _choose_threshold(train)
        fold_rows.append(
            {
                "fold": fold,
                "train_cases": len(train),
                "test_cases": len(test),
                "threshold": threshold,
                "rule": f"hybrid iff N=128 and residual_share >= {threshold:.8g}; otherwise all-sptc",
            }
        )
        for row in test:
            predictor_by_case[(str(row["matrix"]), int(row["N"]))] = (threshold, fold)

    per_case: list[dict[str, object]] = []
    for row in cases:
        key = (str(row["matrix"]), int(row["N"]))
        threshold, fold = predictor_by_case[key]
        use_hybrid = int(row["N"]) == 128 and float(row["residual_share"]) >= threshold
        per_case.append(
            {
                "matrix": row["matrix"],
                "N": row["N"],
                "nnz": row["nnz"],
                "residual_share": row["residual_share"],
                "false_zero_ratio": row["false_zero_ratio"],
                "hybrid_ms": row["hybrid_ms"],
                "all_sptc_ms": row["sptc_ms"],
                "oracle_ms": min(float(row["hybrid_ms"]), float(row["sptc_ms"])),
                "oracle_choice": "hybrid"
                if float(row["hybrid_ms"]) < float(row["sptc_ms"])
                else "all-sptc",
                "cv_threshold": threshold,
                "cv_fold": fold,
                "cv_choice": "hybrid" if use_hybrid else "all-sptc",
                "cv_ms": row["hybrid_ms"] if use_hybrid else row["sptc_ms"],
            }
        )

    baseline = [float(row["all_sptc_ms"]) for row in per_case]
    policies = {
        "all-sptc": [float(row["all_sptc_ms"]) for row in per_case],
        "all-hybrid": [float(row["hybrid_ms"]) for row in per_case],
        "oracle": [float(row["oracle_ms"]) for row in per_case],
        "cv-selector": [float(row["cv_ms"]) for row in per_case],
        "fixed-N128-residual5pct": [
            float(row["hybrid_ms"])
            if int(row["N"]) == 128 and float(row["residual_share"]) >= 0.05
            else float(row["all_sptc_ms"])
            for row in per_case
        ],
    }

    summary_rows: list[dict[str, object]] = []
    for policy, times in policies.items():
        for scope in ("all", "N32", "N128"):
            selected = [
                (row, time)
                for row, time in zip(per_case, times)
                if scope == "all" or int(row["N"]) == int(scope[1:])
            ]
            metrics = _policy_metrics(
                [row for row, _ in selected],
                [time for _, time in selected],
                [
                    float(row["all_sptc_ms"])
                    for row, _ in selected
                ],
            )
            summary_rows.append({"policy": policy, "scope": scope, **metrics})

    selector_pairs: dict[str, list[float]] = collections.defaultdict(list)
    selector_ratios: list[float] = []
    for row in per_case:
        ratio = float(row["all_sptc_ms"]) / float(row["cv_ms"])
        selector_ratios.append(ratio)
        selector_pairs[str(row["matrix"])].append(ratio)
    ci_low, ci_high = bootstrap_geomean_ci(selector_pairs)
    selector_row = next(
        row for row in summary_rows if row["policy"] == "cv-selector" and row["scope"] == "all"
    )
    selector_row["ci95_low"] = ci_low
    selector_row["ci95_high"] = ci_high

    write_csv(output / "selector_cases.csv", per_case)
    write_csv(output / "selector_folds.csv", fold_rows)
    write_csv(output / "selector_summary.csv", summary_rows)
    report = [
        "# Selector and oracle analysis",
        "",
        "Input: `result/stcc-alation-small-medium/results.csv` (complete small-bucket path-policy run).",
        f"Paired cases with both Hybrid and All-SpTC passing correctness: **{len(per_case)}**.",
        "",
        "## Cross-validated selector",
        "",
        "The selector is deliberately restricted to the form:",
        "",
        "`Hybrid if N=128 and residual_share >= threshold; otherwise All-SpTC`.",
        "",
        "Thresholds are selected on four folds and evaluated on the held-out fifth fold; folds are grouped by matrix name so the two N values of a matrix never cross folds.",
        "",
        "| Fold | Threshold | Test cases |",
        "|---:|---:|---:|",
    ]
    for row in fold_rows:
        report.append(f"| {row['fold']} | {fmt(float(row['threshold']))} | {row['test_cases']} |")
    report += [
        "",
        "## Summary",
        "",
        "| Policy | Cases | Geomean vs All-SpTC | Median | Aggregate time ratio | Wins vs All-SpTC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        if row["scope"] != "all":
            continue
        report.append(
            f"| {row['policy']} | {int(row['cases'])} | "
            f"{fmt(float(row['geomean_speedup_vs_all_sptc']), 4)}x | "
            f"{fmt(float(row['median_speedup_vs_all_sptc']), 4)}x | "
            f"{fmt(float(row['aggregate_time_ratio']), 4)}x | "
            f"{int(row['wins_vs_all_sptc'])} |"
        )
    report += [
        "",
        f"CV-selector geomean speedup 95% bootstrap CI: **[{fmt(ci_low, 4)}, {fmt(ci_high, 4)}]x**.",
        "",
        "Interpretation: the selector is a conditional policy, not evidence that Hybrid is universally better than All-SpTC. The oracle row is an upper bound and is not deployable.",
    ]
    (output / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def _quartile_bins(rows: list[dict[str, object]], feature: str) -> list[str]:
    ordered = sorted(rows, key=lambda row: (float(row[feature]), str(row["matrix"])))
    labels = ["Q1", "Q2", "Q3", "Q4"]
    result: list[str] = [""] * len(rows)
    original_index = {id(row): index for index, row in enumerate(rows)}
    for rank, row in enumerate(ordered):
        bucket = min(3, int(4 * rank / max(1, len(ordered))))
        result[original_index[id(row)]] = labels[bucket]
    return result


def _summarize_groups(
    rows: list[dict[str, object]],
    *,
    source: str,
    scope: str,
    bin_type: str,
    bin_key: str,
) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = collections.defaultdict(list)
    for row in rows:
        grouped[str(row[bin_key])].append(row)
    output: list[dict[str, object]] = []
    for label, group in sorted(grouped.items()):
        ratios = [float(row["speedup"]) for row in group]
        output.append(
            {
                "source": source,
                "scope": scope,
                "bin_type": bin_type,
                "bin": label,
                "cases": len(group),
                "geomean_speedup": geomean(ratios),
                "median_speedup": median(ratios),
                "win_rate_percent": 100.0 * sum(value > 1.0 for value in ratios) / len(ratios),
            }
        )
    return output


def analyze_sensitivity(output_root: Path = OUTPUT_ROOT) -> None:
    output = ensure_dir(output_root / "sensitivity")
    sampling = read_csv(SAMPLING_MANIFEST)
    bucket_by_name = {row["matrix_name"]: row["bucket"] for row in sampling if row.get("bucket")}
    nnz_by_name = {row["matrix_name"]: int(float(row["declared_nnz"])) for row in sampling}
    dimensions: dict[str, tuple[int, int]] = {}
    for name in bucket_by_name:
        path = DATASET_ROOT / f"{name}.mtx"
        if path.exists():
            try:
                rows, cols, _ = matrix_header(path)
                dimensions[name] = (rows, cols)
            except Exception:
                pass

    stcc_rows = {
        (row["matrix名"], row["N"]): row
        for row in read_csv(ARCHIVED_5080_STCC)
        if row.get("算法名") == "STCC-SpMM" and row.get("correctness_status") == "pass"
    }
    baseline_rows: dict[tuple[str, str], dict[str, str]] = {}
    for row in read_csv(ARCHIVED_5080_BASELINES):
        if row.get("算法名") == "cuSPARSE":
            key = (row["matrix名"], row["N"])
            if row.get("correctness_status") == "pass":
                baseline_rows[key] = row

    paired: list[dict[str, object]] = []
    for key, stcc in stcc_rows.items():
        baseline = baseline_rows.get(key)
        if baseline is None:
            continue
        matrix, n_value = key
        if matrix not in bucket_by_name:
            continue
        stcc_ms = as_float(stcc.get("kernel时间ms"))
        cusparse_ms = as_float(baseline.get("kernel时间ms"))
        if not (stcc_ms > 0.0 and cusparse_ms > 0.0):
            continue
        rows, cols = dimensions.get(matrix, (0, 0))
        density = nnz_by_name.get(matrix, 0) / max(1.0, rows * cols) if rows and cols else float("nan")
        paired.append(
            {
                "matrix": matrix,
                "N": int(n_value),
                "bucket": bucket_by_name.get(matrix, "unknown"),
                "nnz": nnz_by_name.get(matrix, 0),
                "density": density,
                "stcc_ms": stcc_ms,
                "cusparse_ms": cusparse_ms,
                "speedup": cusparse_ms / stcc_ms,
            }
        )

    summary: list[dict[str, object]] = []
    for n_value in (32, 128):
        current = [row for row in paired if int(row["N"]) == n_value]
        if not current:
            continue
        current = [dict(row) for row in current]
        density_bins = _quartile_bins(current, "density")
        for row, label in zip(current, density_bins):
            row["density_bin"] = label
        nnz_labels = []
        for row in current:
            nnz = int(row["nnz"])
            if nnz < 1_000_000:
                nnz_labels.append("nnz<1e6")
            elif nnz < 10_000_000:
                nnz_labels.append("1e6<=nnz<1e7")
            else:
                nnz_labels.append("nnz>=1e7")
        for row, label in zip(current, nnz_labels):
            row["nnz_bin"] = label
        summary.extend(_summarize_groups(current, source="archived-1000", scope=f"N{n_value}", bin_type="bucket", bin_key="bucket"))
        summary.extend(_summarize_groups(current, source="archived-1000", scope=f"N{n_value}", bin_type="density_quartile", bin_key="density_bin"))
        summary.extend(_summarize_groups(current, source="archived-1000", scope=f"N{n_value}", bin_type="nnz_bin", bin_key="nnz_bin"))

    path_rows = read_csv(PATH_ABLATION_RESULTS)
    path_by_case: dict[tuple[str, int], dict[str, dict[str, str]]] = collections.defaultdict(dict)
    for row in path_rows:
        if row.get("bucket") == "small" and row.get("status") == "pass":
            path_by_case[(row["matrix_name"], int(row["N"]))][row["panel_policy"]] = row
    path_paired: list[dict[str, object]] = []
    for (matrix, n_value), policies in path_by_case.items():
        if "hybrid" not in policies or "all-sptc" not in policies:
            continue
        hybrid = policies["hybrid"]
        sptc = policies["all-sptc"]
        hybrid_ms = as_float(hybrid["kernel_time_ms"])
        sptc_ms = as_float(sptc["kernel_time_ms"])
        if not (hybrid_ms > 0.0 and sptc_ms > 0.0):
            continue
        tasks = max(1, int(float(hybrid["task_count"])))
        path_paired.append(
            {
                "matrix": matrix,
                "N": n_value,
                "residual_share": int(float(hybrid["cuda_task_count"])) / tasks,
                "false_zero_ratio": as_float(hybrid["false_zero_ratio"]),
                "speedup": sptc_ms / hybrid_ms,
            }
        )
    for n_value in (32, 128):
        current = [dict(row) for row in path_paired if int(row["N"]) == n_value]
        if not current:
            continue
        residual_bins = _quartile_bins(current, "residual_share")
        false_bins = _quartile_bins(current, "false_zero_ratio")
        for row, residual_bin, false_bin in zip(current, residual_bins, false_bins):
            row["residual_bin"] = residual_bin
            row["false_zero_bin"] = false_bin
        summary.extend(_summarize_groups(current, source="path-ablation", scope=f"N{n_value}", bin_type="residual_share_quartile", bin_key="residual_bin"))
        summary.extend(_summarize_groups(current, source="path-ablation", scope=f"N{n_value}", bin_type="false_zero_quartile", bin_key="false_zero_bin"))

    correlation_rows: list[dict[str, object]] = []
    for n_value in (32, 128):
        current = [row for row in paired if int(row["N"]) == n_value]
        if current:
            correlation_rows.append(
                {
                    "source": "archived-1000",
                    "scope": f"N{n_value}",
                    "cases": len(current),
                    "feature": "density",
                    "spearman_vs_speedup": spearman(
                        [float(row["density"]) for row in current],
                        [float(row["speedup"]) for row in current],
                    ),
                }
            )
            correlation_rows.append(
                {
                    "source": "archived-1000",
                    "scope": f"N{n_value}",
                    "cases": len(current),
                    "feature": "log10_nnz",
                    "spearman_vs_speedup": spearman(
                        [math.log10(max(1.0, float(row["nnz"]))) for row in current],
                        [float(row["speedup"]) for row in current],
                    ),
                }
            )
        current_path = [row for row in path_paired if int(row["N"]) == n_value]
        if current_path:
            correlation_rows.append(
                {
                    "source": "path-ablation",
                    "scope": f"N{n_value}",
                    "cases": len(current_path),
                    "feature": "residual_share",
                    "spearman_vs_speedup": spearman(
                        [float(row["residual_share"]) for row in current_path],
                        [float(row["speedup"]) for row in current_path],
                    ),
                }
            )
            correlation_rows.append(
                {
                    "source": "path-ablation",
                    "scope": f"N{n_value}",
                    "cases": len(current_path),
                    "feature": "false_zero_ratio",
                    "spearman_vs_speedup": spearman(
                        [float(row["false_zero_ratio"]) for row in current_path],
                        [float(row["speedup"]) for row in current_path],
                    ),
                }
            )

    write_csv(output / "paired_1000_cases.csv", paired)
    write_csv(output / "path_ablation_cases.csv", path_paired)
    write_csv(output / "sensitivity_summary.csv", summary)
    write_csv(output / "sensitivity_correlations.csv", correlation_rows)
    report = [
        "# Sensitivity analysis",
        "",
        "## Sources",
        "",
        "- `result/5080_old_STCC-SpMM_1000_results.csv` and `result/5080_baseline_1000_results.csv`: archived RTX 5080 1000-matrix runs.",
        "- `result/stcc-alation-small-medium/results.csv`: current small-bucket path-policy ablation.",
        "",
        f"Paired STCC/cuSPARSE cases: **{len(paired)}** across N=32 and N=128.",
        f"Paired Hybrid/All-SpTC path-ablation cases: **{len(path_paired)}**.",
        "",
        "## Correlations",
        "",
        "| Source | Scope | Cases | Feature | Spearman rho |",
        "|---|---|---:|---|---:|",
    ]
    for row in correlation_rows:
        report.append(
            f"| {row['source']} | {row['scope']} | {row['cases']} | {row['feature']} | "
            f"{fmt(float(row['spearman_vs_speedup']), 4)} |"
        )
    report += [
        "",
        "The archived 1000-matrix timings are reused as existing evidence, not re-measured as part of this run. Density is computed from each MatrixMarket header; residual share and false-zero ratio come from the current path-policy ablation.",
    ]
    (output / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")
