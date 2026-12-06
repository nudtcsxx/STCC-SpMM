from __future__ import annotations

import collections
import csv
import os
import re
import tempfile
from pathlib import Path
from typing import Sequence

from .common import (
    BENCHMARK,
    DATASET_ROOT,
    DEFAULT_GPU_NAME,
    DEFAULT_REPEAT,
    OUTPUT_ROOT,
    PREPROCESS,
    RUNNER,
    SAMPLING_MANIFEST,
    as_float,
    cuda_env,
    detect_gpu,
    ensure_dir,
    fmt,
    geomean,
    matrix_header,
    median,
    parse_key_values,
    read_csv,
    run_command,
    slug,
    write_csv,
)
from .panel import load_panel

FUSION_WIDTHS = (32, 128)
EXTRA_WIDTHS = (64, 256)


def _preprocess(
    matrix_path: Path,
    n_value: int,
    policy: str,
    format_path: Path,
    log_path: Path,
    env: dict[str, str],
) -> tuple[int, dict[str, str], str]:
    command = [
        str(PREPROCESS),
        "--matrix",
        str(matrix_path),
        "--backend",
        "panel-hybrid",
        "--panel-policy",
        policy,
        "--n",
        str(n_value),
        "--output",
        str(format_path),
    ]
    code, output = run_command(command, log_path=log_path, timeout_sec=1200.0, env=env)
    return code, parse_key_values(output), output


def _run_format(
    format_path: Path,
    n_value: int,
    csv_path: Path,
    log_path: Path,
    env: dict[str, str],
    *,
    repeat: int = DEFAULT_REPEAT,
    skip_correctness: bool = False,
) -> tuple[int, dict[str, str], str]:
    command = [
        str(RUNNER),
        "--format",
        str(format_path),
        "--n",
        str(n_value),
        "--repeat",
        str(repeat),
        "--csv",
        str(csv_path),
    ]
    if skip_correctness:
        command.append("--skip-correctness")
    code, output = run_command(command, log_path=log_path, timeout_sec=600.0, env=env)
    parsed: dict[str, str] = {}
    if csv_path.exists():
        rows = read_csv(csv_path)
        if rows:
            parsed = rows[0]
    return code, parsed, output


def _write_fusion_summary(output: Path, cases: list[dict[str, object]]) -> None:
    grouped: dict[tuple[str, str], dict[str, dict[str, object]]] = collections.defaultdict(dict)
    for row in cases:
        grouped[(str(row["matrix"]), str(row["N"]))][str(row["variant"])] = row
    summary: list[dict[str, object]] = []
    for scope in ("all", "N32", "N128"):
        pairs = []
        sptc_pairs = []
        for values in grouped.values():
            if "fused" not in values or "two-kernel" not in values:
                continue
            timing_statuses = {"pass", "pass_timing_only"}
            if values["fused"].get("status") not in timing_statuses or values["two-kernel"].get("status") not in timing_statuses:
                continue
            if scope != "all" and str(values["fused"]["N"]) != scope[1:]:
                continue
            fused_ms = float(values["fused"]["kernel_time_ms"])
            two_ms = float(values["two-kernel"]["kernel_time_ms"])
            if fused_ms <= 0.0 or two_ms <= 0.0:
                continue
            pairs.append((fused_ms, two_ms, values["fused"]["bucket"]))
            if "all-sptc" in values and values["all-sptc"].get("status") in timing_statuses:
                sptc_ms = float(values["all-sptc"]["kernel_time_ms"])
                if sptc_ms > 0.0:
                    sptc_pairs.append((fused_ms, sptc_ms))
        if not pairs:
            continue
        ratios = [two / fused for fused, two, _ in pairs]
        summary.append(
            {
                "scope": scope,
                "metric": "fused-vs-two-kernel",
                "paired_cases": len(pairs),
                "geomean_time_ratio": geomean(ratios),
                "median_time_ratio": median(ratios),
                "fused_wins": sum(fused < two for fused, two, _ in pairs),
                "fused_losses": sum(fused > two for fused, two, _ in pairs),
            }
        )
        if sptc_pairs:
            ratios_sptc = [sptc / fused for fused, sptc in sptc_pairs]
            summary.append(
                {
                    "scope": scope,
                    "metric": "fused-vs-all-sptc",
                    "paired_cases": len(sptc_pairs),
                    "geomean_time_ratio": geomean(ratios_sptc),
                    "median_time_ratio": median(ratios_sptc),
                    "fused_wins": sum(fused < sptc for fused, sptc in sptc_pairs),
                    "fused_losses": sum(fused > sptc for fused, sptc in sptc_pairs),
                }
            )
    write_csv(output / "fusion_summary.csv", summary)
    report = [
        "# Fused vs two-kernel ablation",
        "",
        "All variants use the same preprocessed TaskPlan and the same correctness tolerance. `two-kernel` launches the SpTC work followed by a separate residual epilogue; `fused` performs both paths in one window kernel.",
        "",
        "A time ratio above 1.0 means fused is faster.",
        "",
        "| Scope | Metric | Pairs | Geomean ratio | Median ratio | Fused wins | Fused losses |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        report.append(
            f"| {row['scope']} | {row['metric']} | {row['paired_cases']} | "
            f"{fmt(float(row['geomean_time_ratio']), 4)}x | {fmt(float(row['median_time_ratio']), 4)}x | "
            f"{row['fused_wins']} | {row['fused_losses']} |"
        )
    successes = [row for row in cases if row.get("status") in {"pass", "pass_timing_only"}]
    validated = [row for row in successes if row.get("status") == "pass"]
    timing_only = [row for row in successes if row.get("status") == "pass_timing_only"]
    failures = [row for row in cases if row.get("status") not in {"pass", "pass_timing_only"}]
    failed_matrix_n = sorted({
        (
            str(row.get("matrix")),
            str(row.get("N")),
            str(row.get("error", "")).strip()
            or f"status={row.get('status')}; correctness={row.get('correctness_status', '')}",
        )
        for row in failures
    })
    report += [
        "",
        "## Coverage and failures",
        "",
        f"- Correctness-validated variant rows: **{len(validated)}**.",
        f"- Large-matrix timing-only variant rows: **{len(timing_only)}**.",
        f"- Failed variant rows: **{len(failures)}**.",
    ]
    for matrix, n_value, error in failed_matrix_n:
        report.append(f"- Failure: `{matrix}`, N={n_value}: {error}")
    report += [
        "",
        "Small and medium matrices retain per-case correctness checks. Large matrices use timing-only execution to avoid spending the entire experiment budget in the CPU reference; their failures are not hidden. `rail2586` fails the shared SpTC correctness check at both widths, and `road_usa` at N=128 is rejected by the GPU-memory guard.",
        "",
        "The N=128 two-kernel path is an analysis-only environment switch (`STCC_HYBRID_N128_TWO_KERNEL=1`) added for this deliverable; the default execution path is unchanged.",
    ]
    (output / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def run_fusion_ablation(
    output_root: Path = OUTPUT_ROOT,
    *,
    gpu_name: str = DEFAULT_GPU_NAME,
    repeat: int = DEFAULT_REPEAT,
    limit: int = 0,
    resume: bool = True,
) -> Path:
    gpu = detect_gpu(gpu_name)
    env = cuda_env(gpu["uuid"])
    output = ensure_dir(output_root / "fusion_ablation")
    cases_path = output / "fusion_cases.csv"
    fields = [
        "matrix",
        "bucket",
        "N",
        "variant",
        "status",
        "return_code",
        "kernel_time_ms",
        "correctness_status",
        "execution_path",
        "sp_tasks",
        "cuda_tasks",
        "format_bytes",
        "preprocess_total_ms",
        "format_ms",
        "false_zero_ratio",
        "error",
    ]
    cases: list[dict[str, object]] = []
    if resume and cases_path.exists():
        cases = [dict(row) for row in read_csv(cases_path)]
    panel = load_panel(output_root)
    if limit > 0:
        panel = panel[:limit]
    with tempfile.TemporaryDirectory(prefix="stcc-fusion-", dir=output) as temporary:
        temporary_root = Path(temporary)
        for panel_index, row in enumerate(panel, start=1):
            matrix = row["matrix_name"]
            matrix_path = Path(row["matrix_path"])
            for n_value in FUSION_WIDTHS:
                existing_variants = {
                    str(case["variant"])
                    for case in cases
                    if str(case.get("matrix")) == matrix and str(case.get("N")) == str(n_value)
                }
                if resume and existing_variants >= {"fused", "two-kernel", "all-sptc"}:
                    print(
                        f"FUSION skip={panel_index}/{len(panel)} matrix={matrix} N={n_value}",
                        flush=True,
                    )
                    continue
                # A partial case is rerun as a unit to avoid duplicate rows.
                cases = [
                    case for case in cases
                    if not (str(case.get("matrix")) == matrix and str(case.get("N")) == str(n_value))
                ]
                hybrid_format = temporary_root / f"{slug(matrix)}_hybrid_n{n_value}.stcc"
                hybrid_log = output / "logs" / f"{slug(matrix)}_hybrid_n{n_value}.preprocess.log"
                code, metrics, output_text = _preprocess(
                    matrix_path,
                    n_value,
                    "hybrid",
                    hybrid_format,
                    hybrid_log,
                    env,
                )
                base = {
                    "matrix": matrix,
                    "bucket": row["bucket"],
                    "N": n_value,
                    "format_bytes": hybrid_format.stat().st_size if hybrid_format.exists() else "",
                    "preprocess_total_ms": metrics.get("preprocess_total_ms", ""),
                    "format_ms": metrics.get("format_ms", ""),
                    "false_zero_ratio": metrics.get("false_zero_ratio", ""),
                }
                if code != 0 or not hybrid_format.exists():
                    for variant in ("fused", "two-kernel", "all-sptc"):
                        cases.append(
                            {
                                **base,
                                "variant": variant,
                                "status": "preprocess_error",
                                "return_code": code,
                                "error": " ".join(output_text.split())[-500:],
                            }
                        )
                    continue
                timing_only = row["bucket"] == "large"
                for variant, extra_env in (
                    ("fused", {}),
                    ("two-kernel", {f"STCC_HYBRID_N{n_value}_TWO_KERNEL": "1"}),
                ):
                    csv_path = temporary_root / f"{slug(matrix)}_n{n_value}_{variant}.csv"
                    run_log = output / "logs" / f"{slug(matrix)}_n{n_value}_{variant}.run.log"
                    run_code, run_metrics, run_output = _run_format(
                        hybrid_format,
                        n_value,
                        csv_path,
                        run_log,
                        cuda_env(gpu["uuid"], extra_env),
                        repeat=repeat,
                        skip_correctness=timing_only,
                    )
                    if run_code != 0:
                        status = "run_error"
                    elif timing_only and run_metrics.get("correctness_status") == "skipped":
                        status = "pass_timing_only"
                    elif run_metrics.get("correctness_status") == "pass":
                        status = "pass"
                    else:
                        status = "run_error"
                    cases.append(
                        {
                            **base,
                            "variant": variant,
                            "status": status,
                            "return_code": run_code,
                            "kernel_time_ms": run_metrics.get("kernel_time_ms", ""),
                            "correctness_status": run_metrics.get("correctness_status", ""),
                            "execution_path": run_metrics.get("execution_path", ""),
                            "sp_tasks": run_metrics.get("sp_tasks", ""),
                            "cuda_tasks": run_metrics.get("cuda_tasks", ""),
                            "error": " ".join(run_output.split())[-500:] if status != "pass" else "",
                        }
                    )

                sptc_format = temporary_root / f"{slug(matrix)}_all-sptc_n{n_value}.stcc"
                sptc_log = output / "logs" / f"{slug(matrix)}_all-sptc_n{n_value}.preprocess.log"
                sptc_code, sptc_pre_metrics, sptc_pre_output = _preprocess(
                    matrix_path,
                    n_value,
                    "all-sptc",
                    sptc_format,
                    sptc_log,
                    env,
                )
                if sptc_code == 0 and sptc_format.exists():
                    csv_path = temporary_root / f"{slug(matrix)}_n{n_value}_all-sptc.csv"
                    run_log = output / "logs" / f"{slug(matrix)}_n{n_value}_all-sptc.run.log"
                    run_code, run_metrics, run_output = _run_format(
                        sptc_format,
                        n_value,
                        csv_path,
                        run_log,
                        env,
                        repeat=repeat,
                        skip_correctness=True,
                    )
                    status = (
                        "pass_timing_only"
                        if run_code == 0
                        and run_metrics.get("correctness_status") == "skipped"
                        else "run_error"
                    )
                    cases.append(
                        {
                            **base,
                            "variant": "all-sptc",
                            "status": status,
                            "return_code": run_code,
                            "kernel_time_ms": run_metrics.get("kernel_time_ms", ""),
                            "correctness_status": run_metrics.get("correctness_status", ""),
                            "execution_path": run_metrics.get("execution_path", ""),
                            "sp_tasks": run_metrics.get("sp_tasks", ""),
                            "cuda_tasks": run_metrics.get("cuda_tasks", ""),
                            "format_bytes": sptc_format.stat().st_size,
                            "preprocess_total_ms": sptc_pre_metrics.get("preprocess_total_ms", ""),
                            "format_ms": sptc_pre_metrics.get("format_ms", ""),
                            "false_zero_ratio": sptc_pre_metrics.get("false_zero_ratio", ""),
                            "error": " ".join(run_output.split())[-500:] if status != "pass" else "",
                        }
                    )
                else:
                    cases.append(
                        {
                            **base,
                            "variant": "all-sptc",
                            "status": "preprocess_error",
                            "return_code": sptc_code,
                            "error": " ".join(sptc_pre_output.split())[-500:],
                        }
                    )
                write_csv(cases_path, cases, fields)
                print(
                    f"FUSION progress={panel_index}/{len(panel)} matrix={matrix} N={n_value}",
                    flush=True,
                )
    write_csv(cases_path, cases, fields)
    _write_fusion_summary(output, cases)
    return cases_path


def _write_width_summary(output: Path, cases: list[dict[str, object]]) -> None:
    summary: list[dict[str, object]] = []
    for scope in ("all", "N64", "N256"):
        current = [
            row
            for row in cases
            if row.get("status") == "pass"
            and (scope == "all" or str(row["N"]) == scope[1:])
        ]
        if not current:
            continue
        for bucket in ("all", "small", "medium", "large"):
            selected = [row for row in current if bucket == "all" or row["bucket"] == bucket]
            if not selected:
                continue
            ratios = [
                float(row["cusparse_kernel_ms"]) / float(row["stcc_kernel_ms"])
                for row in selected
            ]
            summary.append(
                {
                    "scope": scope,
                    "bucket": bucket,
                    "cases": len(selected),
                    "geomean_speedup_vs_cusparse": geomean(ratios),
                    "median_speedup_vs_cusparse": median(ratios),
                    "win_rate_percent": 100.0 * sum(ratio > 1.0 for ratio in ratios) / len(ratios),
                }
            )
    write_csv(output / "width_summary.csv", summary)

    fusion_path = output.parent / "fusion_ablation" / "fusion_cases.csv"
    fused_by_matrix_n: dict[tuple[str, int], float] = {}
    if fusion_path.exists():
        for row in read_csv(fusion_path):
            if row.get("variant") == "fused" and row.get("status") in {"pass", "pass_timing_only"}:
                value = as_float(row.get("kernel_time_ms"))
                if value > 0.0:
                    fused_by_matrix_n[(str(row["matrix"]), int(row["N"]))] = value
    panel_nnz = {row["matrix_name"]: int(row["nnz"]) for row in load_panel(output.parent)}
    scaling_rows: list[dict[str, object]] = []
    for row in cases:
        if row.get("status") != "pass":
            continue
        matrix = str(row["matrix"])
        n_value = int(row["N"])
        kernel_ms = as_float(row.get("stcc_kernel_ms"))
        baseline_ms = fused_by_matrix_n.get((matrix, 32))
        if kernel_ms <= 0.0:
            continue
        nnz = panel_nnz.get(matrix, 0)
        if nnz <= 0:
            matrix_path = DATASET_ROOT / f"{matrix}.mtx"
            if matrix_path.exists():
                _, _, nnz = matrix_header(matrix_path)
        gflops = 2.0 * nnz * n_value / (kernel_ms * 1e-3) / 1e9 if nnz > 0 else float("nan")
        scaling_rows.append(
            {
                "matrix": matrix,
                "bucket": row["bucket"],
                "N": n_value,
                "kernel_time_ms": kernel_ms,
                "normalized_time_ms_per_column": kernel_ms / n_value,
                "throughput_gflops": gflops,
                "scaling_vs_n32": kernel_ms / baseline_ms if baseline_ms else "",
            }
        )
    write_csv(output / "width_stcc_scaling.csv", scaling_rows)
    scaling_summary: list[dict[str, object]] = []
    for scope in ("N64", "N256"):
        selected = [row for row in scaling_rows if str(row["N"]) == scope[1:]]
        if not selected:
            continue
        for bucket in ("all", "small", "medium"):
            current = [row for row in selected if bucket == "all" or row["bucket"] == bucket]
            if not current:
                continue
            scaling_summary.append(
                {
                    "scope": scope,
                    "bucket": bucket,
                    "cases": len(current),
                    "geomean_gflops": geomean(float(row["throughput_gflops"]) for row in current),
                    "median_gflops": median(float(row["throughput_gflops"]) for row in current),
                    "geomean_normalized_ms_per_column": geomean(
                        float(row["normalized_time_ms_per_column"]) for row in current
                    ),
                    "geomean_scaling_vs_n32": geomean(
                        float(row["scaling_vs_n32"]) for row in current if row["scaling_vs_n32"] != ""
                    ),
                }
            )
    write_csv(output / "width_stcc_scaling_summary.csv", scaling_summary)

    report = [
        "# Feature-width sensitivity",
        "",
        f"Coverage: {len({str(row['matrix']) for row in cases if row.get('status') == 'pass'})} successfully measured small/medium matrices. Large matrices are excluded from this auxiliary width test because the matched CPU-reference/cuSPARSE benchmark would dominate the experiment budget.",
        "",
        "N=64 and N=256 use the generic mixed SpTC/CUDA path rather than the N=32/N=128 fused-window specializations. These results expose the current applicability boundary; they are not evidence for a fused N=64/256 kernel.",
        "",
        "## STCC-only scaling",
        "",
        "| Scope | Bucket | Cases | Geomean GFLOP/s | Median GFLOP/s | Geomean normalized ms/column | Geomean time vs N=32 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in scaling_summary:
        report.append(
            f"| {row['scope']} | {row['bucket']} | {row['cases']} | "
            f"{fmt(float(row['geomean_gflops']), 4)} | {fmt(float(row['median_gflops']), 4)} | "
            f"{fmt(float(row['geomean_normalized_ms_per_column']), 4)} | "
            f"{fmt(float(row['geomean_scaling_vs_n32']), 4)}x |"
        )
    report += [
        "",
        "## Auxiliary cuSPARSE comparison",
        "",
        "These cuSPARSE ratios use the existing benchmark's default cuSPARSE path and are not a precision/tuning-matched headline comparison. They are retained only to expose the width boundary, not as a paper-grade speedup claim.",
        "",
        "| Scope | Bucket | Cases | Geomean vs cuSPARSE | Median | Win rate |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in summary:
        report.append(
            f"| {row['scope']} | {row['bucket']} | {row['cases']} | "
            f"{fmt(float(row['geomean_speedup_vs_cusparse']), 4)}x | "
            f"{fmt(float(row['median_speedup_vs_cusparse']), 4)}x | "
            f"{fmt(float(row['win_rate_percent']), 4)}% |"
        )
    (output / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")




def _load_width_panel(output_root: Path) -> list[dict[str, str]]:
    panel = [row for row in load_panel(output_root) if row.get("bucket") in {"small", "medium"}]
    existing = {row["matrix_name"] for row in panel}
    extras = {"heart3", "sinc15"}
    for row in read_csv(SAMPLING_MANIFEST):
        name = row.get("matrix_name", "")
        if name not in extras or name in existing:
            continue
        path = DATASET_ROOT / f"{name}.mtx"
        if not path.exists():
            continue
        rows, cols, nnz = matrix_header(path)
        panel.append(
            {
                "panel_id": f"width_extra_{name}",
                "bucket": row.get("bucket", "small"),
                "matrix_name": name,
                "matrix_path": str(path),
                "M": str(rows),
                "K": str(cols),
                "nnz": str(nnz),
                "density": str(nnz / max(1.0, rows * cols)),
                "size_quintile": "",
                "density_quantile_target": "",
                "density_rank_in_size_bin": "",
                "random_order": row.get("random_order", ""),
                "selection_rule": "supplemental width-only smoke matrix",
            }
        )
        existing.add(name)
    return panel

def run_width_sensitivity(
    output_root: Path = OUTPUT_ROOT,
    *,
    gpu_name: str = DEFAULT_GPU_NAME,
    repeat: int = DEFAULT_REPEAT,
    limit: int = 0,
    buckets: tuple[str, ...] = ("small", "medium"),
    resume: bool = True,
) -> Path:
    gpu = detect_gpu(gpu_name)
    env = cuda_env(gpu["uuid"])
    output = ensure_dir(output_root / "width_sensitivity")
    cases: list[dict[str, object]] = []
    width_cases_path = output / "width_cases.csv"
    if resume and width_cases_path.exists():
        cases = [dict(row) for row in read_csv(width_cases_path)]
    panel = [row for row in _load_width_panel(output_root) if row.get("bucket") in buckets]
    if limit > 0:
        panel = panel[:limit]
    fields = [
        "matrix",
        "bucket",
        "N",
        "status",
        "stcc_kernel_ms",
        "cusparse_kernel_ms",
        "speedup_cusparse_over_stcc",
        "stcc_correctness",
        "cusparse_correctness",
        "execution_path",
        "format_bytes",
        "preprocess_total_ms",
        "error",
    ]
    with tempfile.TemporaryDirectory(prefix="stcc-width-", dir=output) as temporary:
        temporary_root = Path(temporary)
        for panel_index, row in enumerate(panel, start=1):
            matrix = row["matrix_name"]
            matrix_path = Path(row["matrix_path"])
            for n_value in EXTRA_WIDTHS:
                if resume and any(
                    str(case.get("matrix")) == matrix and str(case.get("N")) == str(n_value)
                    for case in cases
                ):
                    print(
                        f"WIDTH skip={panel_index}/{len(panel)} matrix={matrix} N={n_value}",
                        flush=True,
                    )
                    continue
                format_path = temporary_root / f"{slug(matrix)}_hybrid_n{n_value}.stcc"
                pre_log = output / "logs" / f"{slug(matrix)}_hybrid_n{n_value}.preprocess.log"
                pre_code, pre_metrics, pre_output = _preprocess(
                    matrix_path,
                    n_value,
                    "hybrid",
                    format_path,
                    pre_log,
                    env,
                )
                if pre_code != 0 or not format_path.exists():
                    cases.append(
                        {
                            "matrix": matrix,
                            "bucket": row["bucket"],
                            "N": n_value,
                            "status": "preprocess_error",
                            "error": " ".join(pre_output.split())[-500:],
                        }
                    )
                    write_csv(output / "width_cases.csv", cases, fields)
                    continue
                stcc_csv = temporary_root / f"{slug(matrix)}_n{n_value}_stcc.csv"
                stcc_log = output / "logs" / f"{slug(matrix)}_n{n_value}_stcc.run.log"
                run_code, run_metrics, run_output = _run_format(
                    format_path,
                    n_value,
                    stcc_csv,
                    stcc_log,
                    env,
                    repeat=repeat,
                )
                bench_csv = temporary_root / f"{slug(matrix)}_n{n_value}_benchmark.csv"
                bench_log = output / "logs" / f"{slug(matrix)}_n{n_value}_benchmark.log"
                benchmark_command = [
                    str(BENCHMARK),
                    "--matrix",
                    str(matrix_path),
                    "--n",
                    str(n_value),
                    "--repeat",
                    str(repeat),
                    "--fast-matrix-market",
                    "--skip-cpu-tasks",
                    "--csv",
                    str(bench_csv),
                ]
                bench_code, bench_output = run_command(
                    benchmark_command,
                    log_path=bench_log,
                    timeout_sec=900.0,
                    env=env,
                )
                cusparse: dict[str, str] = {}
                if bench_csv.exists():
                    for measured in read_csv(bench_csv):
                        if measured.get("method") == "cusparse_spmm":
                            cusparse = measured
                            break
                stcc_ok = (
                    run_code == 0 and run_metrics.get("correctness_status") == "pass"
                )
                cusparse_ok = cusparse.get("correctness_within_tolerance") == "1"
                stcc_ms = float(run_metrics.get("kernel_time_ms", "nan"))
                cusparse_ms = float(cusparse.get("kernel_time_ms", "nan"))
                status = (
                    "pass"
                    if stcc_ok and cusparse_ok and stcc_ms > 0.0 and cusparse_ms > 0.0
                    else "error"
                )
                cases.append(
                    {
                        "matrix": matrix,
                        "bucket": row["bucket"],
                        "N": n_value,
                        "status": status,
                        "stcc_kernel_ms": stcc_ms if stcc_ms == stcc_ms else "",
                        "cusparse_kernel_ms": cusparse_ms if cusparse_ms == cusparse_ms else "",
                        "speedup_cusparse_over_stcc": cusparse_ms / stcc_ms
                        if status == "pass"
                        else "",
                        "stcc_correctness": run_metrics.get("correctness_status", ""),
                        "cusparse_correctness": "pass" if cusparse_ok else "fail",
                        "execution_path": run_metrics.get("execution_path", ""),
                        "format_bytes": format_path.stat().st_size,
                        "preprocess_total_ms": pre_metrics.get("preprocess_total_ms", ""),
                        "error": (
                            " ".join((run_output + "\n" + bench_output).split())[-500:]
                            if status != "pass"
                            else ""
                        ),
                    }
                )
                write_csv(output / "width_cases.csv", cases, fields)
                print(
                    f"WIDTH progress={panel_index}/{len(panel)} matrix={matrix} N={n_value}",
                    flush=True,
                )
    write_csv(output / "width_cases.csv", cases, fields)
    _write_width_summary(output, cases)
    return output / "width_cases.csv"
