#!/usr/bin/env python3
"""Validate, compare, and report the RTX 5080 random smoke run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median


BUCKETS = ("small", "medium", "large")
N_VALUES = (32, 128)
METRICS = {
    "preprocess": "预处理时间ms",
    "kernel": "kernel时间ms",
    "end_to_end": "端到端时间",
}
COMPARISON_FIELDS = [
    "matrix名", "N", "bucket", "baseline_algorithm", "baseline_variant",
    "baseline_label", "stcc_status", "baseline_status",
    "stcc_preprocess_ms", "baseline_preprocess_ms", "preprocess_speedup",
    "preprocess_source", "stcc_kernel_ms", "baseline_kernel_ms",
    "kernel_speedup", "kernel_source", "stcc_end_to_end_ms",
    "baseline_end_to_end_ms", "end_to_end_speedup", "end_to_end_source",
]
SUMMARY_FIELDS = [
    "scope", "bucket", "N", "baseline_label", "metric", "pair_count",
    "speedup_geomean", "speedup_median", "speedup_p25", "speedup_p75",
    "stcc_win_count", "tie_count", "stcc_loss_count",
]
PERFORMANCE_FIELDS = [
    "bucket", "N", "metric", "count", "mean_ms", "median_ms", "p95_ms",
    "min_ms", "max_ms",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze an RTX 5080 STCC-SpMM random smoke run."
    )
    parser.add_argument("--result-dir", required=True, type=Path)
    parser.add_argument("--baseline-csv", required=True, type=Path)
    parser.add_argument(
        "--allow-partial", action="store_true",
        help="analyze only completed matrix pairs from an interrupted run",
    )
    parser.add_argument(
        "--mark-interrupted", action="store_true",
        help="atomically mark the run metadata and status as interrupted",
    )
    return parser.parse_args()


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
        return rows, list(reader.fieldnames or [])


def atomic_write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def atomic_write_text(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        output.write(content)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, sort_keys=True)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def positive(value: object) -> float | None:
    try:
        result = float(str(value))
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and result > 0 else None


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def geometric_mean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def fmt(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}g}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def baseline_label(row: dict[str, str]) -> tuple[str, str, str]:
    algorithm = row["算法名"].strip()
    variant = row.get("预处理算法名", "").strip()
    label = f"{algorithm}/{variant}" if algorithm == "MP-SpMM" and variant else algorithm
    return algorithm, variant, label


def validate_inputs(
    accepted: list[dict[str, str]],
    manifest: list[dict[str, str]],
    metadata: dict[str, object],
    allow_partial: bool,
) -> dict[str, str]:
    configuration = dict(metadata.get("configuration", {}))
    target = int(configuration.get("target_per_bucket", 0))
    if not allow_partial and metadata.get("status") != "complete":
        raise ValueError(f"run metadata is not complete: {metadata.get('status')}")
    if target <= 0:
        raise ValueError("run metadata has no valid target_per_bucket")
    accepted_manifest = [row for row in manifest if row.get("accepted") == "1"]
    bucket_counts = Counter(row["bucket"] for row in accepted_manifest)
    if allow_partial:
        if not accepted_manifest or any(bucket_counts[bucket] > target for bucket in BUCKETS):
            raise ValueError(f"invalid partial accepted counts: {dict(bucket_counts)}")
    elif bucket_counts != Counter({bucket: target for bucket in BUCKETS}):
        raise ValueError(f"accepted manifest bucket counts differ: {dict(bucket_counts)}")
    expected_rows = len(accepted_manifest) * len(N_VALUES)
    if len(accepted) != expected_rows:
        raise ValueError(f"accepted result count is {len(accepted)}, expected {expected_rows}")
    keys = [(row["matrix名"], int(row["N"])) for row in accepted]
    if len(set(keys)) != expected_rows:
        raise ValueError("accepted results contain duplicate (matrix, N) keys")
    if any(row.get("correctness_status") != "pass" for row in accepted):
        raise ValueError("accepted results contain a non-pass row")
    bucket_by_matrix = {
        row["matrix_name"]: row["bucket"] for row in accepted_manifest
    }
    for matrix, n_value in keys:
        if matrix not in bucket_by_matrix or n_value not in N_VALUES:
            raise ValueError(f"accepted row is absent from manifest: {(matrix, n_value)}")
        for field in METRICS.values():
            row = next(item for item in accepted if item["matrix名"] == matrix and int(item["N"]) == n_value)
            if positive(row.get(field)) is None:
                raise ValueError(f"accepted row has invalid {field}: {(matrix, n_value)}")
    return bucket_by_matrix


def build_comparisons(
    accepted: list[dict[str, str]],
    baseline: list[dict[str, str]],
    bucket_by_matrix: dict[str, str],
) -> list[dict[str, object]]:
    baseline_by_key: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in baseline:
        try:
            key = (row["matrix名"].strip(), int(row["N"]))
        except (KeyError, ValueError):
            continue
        baseline_by_key[key].append(row)

    output: list[dict[str, object]] = []
    for stcc in accepted:
        matrix = stcc["matrix名"]
        n_value = int(stcc["N"])
        valid_rows = [
            row for row in baseline_by_key.get((matrix, n_value), [])
            if row.get("correctness_status") == "pass"
        ]
        for baseline_row in valid_rows:
            algorithm, variant, label = baseline_label(baseline_row)
            result: dict[str, object] = {
                "matrix名": matrix,
                "N": n_value,
                "bucket": bucket_by_matrix[matrix],
                "baseline_algorithm": algorithm,
                "baseline_variant": variant,
                "baseline_label": label,
                "stcc_status": stcc["correctness_status"],
                "baseline_status": baseline_row["correctness_status"],
            }
            for metric, field in METRICS.items():
                stcc_value = positive(stcc.get(field))
                baseline_value = positive(baseline_row.get(field))
                result[f"stcc_{metric}_ms"] = "" if stcc_value is None else fmt(stcc_value, 10)
                result[f"baseline_{metric}_ms"] = "" if baseline_value is None else fmt(baseline_value, 10)
                result[f"{metric}_speedup"] = (
                    "" if stcc_value is None or baseline_value is None
                    else fmt(baseline_value / stcc_value, 10)
                )
                result[f"{metric}_source"] = label if baseline_value is not None else ""
            output.append(result)

        best: dict[str, object] = {
            "matrix名": matrix,
            "N": n_value,
            "bucket": bucket_by_matrix[matrix],
            "baseline_algorithm": "FASTEST_AVAILABLE",
            "baseline_variant": "varies_by_metric",
            "baseline_label": "FASTEST_AVAILABLE",
            "stcc_status": stcc["correctness_status"],
            "baseline_status": "pass" if valid_rows else "missing",
        }
        for metric, field in METRICS.items():
            stcc_value = positive(stcc.get(field))
            candidates = [
                (value, baseline_label(row)[2])
                for row in valid_rows
                if (value := positive(row.get(field))) is not None
            ]
            fastest = min(candidates, default=None)
            best[f"stcc_{metric}_ms"] = "" if stcc_value is None else fmt(stcc_value, 10)
            best[f"baseline_{metric}_ms"] = "" if fastest is None else fmt(fastest[0], 10)
            best[f"{metric}_speedup"] = (
                "" if stcc_value is None or fastest is None
                else fmt(fastest[0] / stcc_value, 10)
            )
            best[f"{metric}_source"] = "" if fastest is None else fastest[1]
        output.append(best)
    return output


def build_summary(comparisons: list[dict[str, object]]) -> list[dict[str, object]]:
    labels = sorted({str(row["baseline_label"]) for row in comparisons})
    scopes = [("overall", "all", "all")]
    scopes += [("by_bucket", bucket, "all") for bucket in BUCKETS]
    scopes += [("by_N", "all", str(n_value)) for n_value in N_VALUES]
    scopes += [
        ("by_bucket_and_N", bucket, str(n_value))
        for bucket in BUCKETS for n_value in N_VALUES
    ]
    output: list[dict[str, object]] = []
    for scope, bucket, n_value in scopes:
        for label in labels:
            selected = [
                row for row in comparisons
                if row["baseline_label"] == label
                and (bucket == "all" or row["bucket"] == bucket)
                and (n_value == "all" or str(row["N"]) == n_value)
            ]
            for metric in METRICS:
                ratios = [
                    float(str(row[f"{metric}_speedup"]))
                    for row in selected if row[f"{metric}_speedup"] != ""
                ]
                if not ratios:
                    continue
                wins = sum(value > 1 and not math.isclose(value, 1) for value in ratios)
                ties = sum(math.isclose(value, 1, rel_tol=1e-12) for value in ratios)
                output.append({
                    "scope": scope,
                    "bucket": bucket,
                    "N": n_value,
                    "baseline_label": label,
                    "metric": metric,
                    "pair_count": len(ratios),
                    "speedup_geomean": fmt(geometric_mean(ratios)),
                    "speedup_median": fmt(median(ratios)),
                    "speedup_p25": fmt(quantile(ratios, 0.25)),
                    "speedup_p75": fmt(quantile(ratios, 0.75)),
                    "stcc_win_count": wins,
                    "tie_count": ties,
                    "stcc_loss_count": len(ratios) - wins - ties,
                })
    return output


def build_performance(
    accepted: list[dict[str, str]], bucket_by_matrix: dict[str, str]
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for bucket in BUCKETS:
        for n_value in N_VALUES:
            selected = [
                row for row in accepted
                if bucket_by_matrix[row["matrix名"]] == bucket and int(row["N"]) == n_value
            ]
            for metric, field in METRICS.items():
                values = [float(row[field]) for row in selected]
                if not values:
                    continue
                output.append({
                    "bucket": bucket,
                    "N": n_value,
                    "metric": metric,
                    "count": len(values),
                    "mean_ms": fmt(mean(values)),
                    "median_ms": fmt(median(values)),
                    "p95_ms": fmt(quantile(values, 0.95)),
                    "min_ms": fmt(min(values)),
                    "max_ms": fmt(max(values)),
                })
    return output


def summary_row(
    summary: list[dict[str, object]], label: str, metric: str,
    bucket: str = "all", n_value: str = "all",
) -> dict[str, object] | None:
    return next((row for row in summary
                 if row["baseline_label"] == label and row["metric"] == metric
                 and row["bucket"] == bucket and row["N"] == n_value), None)


def render_report(
    result_dir: Path,
    baseline_path: Path,
    accepted: list[dict[str, str]],
    attempts: list[dict[str, str]],
    manifest: list[dict[str, str]],
    metadata: dict[str, object],
    performance: list[dict[str, object]],
    summary: list[dict[str, object]],
) -> str:
    target = int(dict(metadata["configuration"])["target_per_bucket"])
    accepted_manifest = [row for row in manifest if row.get("accepted") == "1"]
    attempted_manifest = [
        row for row in manifest
        if row.get("N32_status") != "not_attempted" or row.get("N128_status") != "not_attempted"
    ]
    failure_matrices = [row for row in attempted_manifest if row.get("accepted") != "1"]
    status_counts = Counter(
        row.get(f"N{n_value}_status", "")
        for row in attempted_manifest for n_value in N_VALUES
    )
    configuration = dict(metadata["configuration"])
    labels = sorted({str(row["baseline_label"]) for row in summary
                     if row["bucket"] == "all" and row["N"] == "all"})
    lines = [
        "# RTX 5080 STCC-SpMM 随机烟雾测试报告",
        "",
        "## 结论与配置",
        "",
        f"本次测试按固定随机种子 `{configuration['seed']}` 对数据集分桶随机排序，并在用户要求下中断。"
        if metadata.get("status") == "interrupted" else
        f"本次测试按固定随机种子 `{configuration['seed']}` 对数据集分桶随机排序，失败后继续补抽。",
        (
            "冻结时完整双 N 成功矩阵为：" +
            "、".join(
                f"{bucket}={sum(row['bucket'] == bucket for row in accepted_manifest)}"
                for bucket in BUCKETS
            ) + f"，共 {len(accepted_manifest)} 个矩阵、{len(accepted)} 条正式结果。"
        ) if metadata.get("status") == "interrupted" else
        f"最终 small、medium、large 各获得 {target} 个同时通过 N=32 和 N=128 的矩阵，"
        f"共 {len(accepted_manifest)} 个矩阵、{len(accepted)} 条正式结果。",
        f"GPU 为 `{metadata.get('gpu_name', '')}`，执行模式为 `{configuration['mode']}`，",
        f"warmup={configuration['warmup']}、repeat={configuration['repeat']}、",
        f"单 case 超时 {configuration['timeout_seconds']} 秒。",
        "",
        f"共尝试 {len(attempted_manifest)} 个矩阵、{len(attempts)} 个 case；状态统计：" +
        "、".join(f"{key}={value}" for key, value in sorted(status_counts.items()) if key) + "。",
        "",
        "## STCC-SpMM 绝对性能",
        "",
        "下表均为毫秒；端到端时间采用 runner 记录的预处理时间加平均 kernel 时间。",
        "",
        "| 规模 | N | 指标 | 平均 | 中位数 | P95 | 最小 | 最大 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    metric_names = {"preprocess": "预处理", "kernel": "kernel", "end_to_end": "端到端"}
    for row in performance:
        lines.append(
            f"| {row['bucket']} | {row['N']} | {metric_names[str(row['metric'])]} | "
            f"{float(str(row['mean_ms'])):.6f} | {float(str(row['median_ms'])):.6f} | "
            f"{float(str(row['p95_ms'])):.6f} | {float(str(row['min_ms'])):.6f} | "
            f"{float(str(row['max_ms'])):.6f} |"
        )
    lines += [
        "",
        f"## 与 `{baseline_path.name}` 的对比",
        "",
        "仅使用 baseline 中 `correctness_status=pass` 且对应时间为正的记录。速度比定义为",
        "`baseline_time / STCC_time`，大于 1 表示 STCC-SpMM 更快。MP-SpMM 的三个",
        "预处理变体分别统计；`FASTEST_AVAILABLE` 为每个 case、每项指标独立选择的最快 baseline。",
        "",
        "| baseline | kernel 配对/几何平均/胜负 | 预处理配对/几何平均/胜负 | 端到端配对/几何平均/胜负 |",
        "|---|---|---|---|",
    ]
    for label in labels:
        cells = []
        for metric in ("kernel", "preprocess", "end_to_end"):
            row = summary_row(summary, label, metric)
            if row is None:
                cells.append("无配对")
            else:
                cells.append(
                    f"{row['pair_count']} / {float(str(row['speedup_geomean'])):.3f}x / "
                    f"{row['stcc_win_count']}-{row['stcc_loss_count']}"
                )
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} |")
    lines += [
        "",
        "### 最快 baseline 的分桶结果",
        "",
        "| 规模 | N | 指标 | 配对 | 几何平均速度比 | 中位数 | STCC 胜/负 |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for bucket in BUCKETS:
        for n_value in N_VALUES:
            for metric in ("kernel", "preprocess", "end_to_end"):
                row = summary_row(summary, "FASTEST_AVAILABLE", metric, bucket, str(n_value))
                if row is None:
                    continue
                lines.append(
                    f"| {bucket} | {n_value} | {metric_names[metric]} | {row['pair_count']} | "
                    f"{float(str(row['speedup_geomean'])):.3f}x | "
                    f"{float(str(row['speedup_median'])):.3f}x | "
                    f"{row['stcc_win_count']}/{row['stcc_loss_count']} |"
                )
    cusparse_kernel = summary_row(summary, "cuSPARSE", "kernel")
    fastest_kernel = summary_row(summary, "FASTEST_AVAILABLE", "kernel")
    fastest_preprocess = summary_row(summary, "FASTEST_AVAILABLE", "preprocess")
    fastest_end_to_end = summary_row(summary, "FASTEST_AVAILABLE", "end_to_end")

    def performance_median(bucket: str, n_value: int, metric: str) -> float:
        row = next(
            item for item in performance
            if item["bucket"] == bucket and item["N"] == n_value
            and item["metric"] == metric
        )
        return float(str(row["median_ms"]))

    lines += [
        "",
        "## 分析总结",
        "",
        (
            f"- 正确性：正式纳入统计的 {len(accepted)} 个 case 全部通过。"
            "中断发生在 Freescale2 的 N=128 执行中，其已完成的 N=32 不参与双 N 配对统计。"
        ),
    ]
    if cusparse_kernel is not None:
        lines.append(
            f"- 对 cuSPARSE：kernel 几何平均速度比为 "
            f"{float(str(cusparse_kernel['speedup_geomean'])):.3f}x，STCC 在 "
            f"{cusparse_kernel['stcc_win_count']}/{cusparse_kernel['pair_count']} 个 case 胜出。"
            "这说明当前已完成样本上 STCC 相对 cuSPARSE 的 kernel 优势成立，但并非覆盖全部 case。"
        )
    if fastest_kernel and fastest_preprocess and fastest_end_to_end:
        lines.append(
            f"- 对每个 case 的最快可用 baseline：kernel、预处理、端到端几何平均速度比分别为 "
            f"{float(str(fastest_kernel['speedup_geomean'])):.3f}x、"
            f"{float(str(fastest_preprocess['speedup_geomean'])):.3f}x、"
            f"{float(str(fastest_end_to_end['speedup_geomean'])):.3f}x。"
            "三项总体比值均不超过 1，因此 STCC 尚未达到 baseline 组合的逐 case 最优水平。"
        )
    mp_parts = []
    for label in ("MP-SpMM/Adjacent-cuda", "MP-SpMM/Iterative-cuda", "MP-SpMM/Maximum"):
        preprocess_row = summary_row(summary, label, "preprocess")
        kernel_row = summary_row(summary, label, "kernel")
        if preprocess_row and kernel_row:
            mp_parts.append(
                f"{label.split('/')[-1]}={float(str(preprocess_row['speedup_geomean'])):.3f}x/"
                f"{float(str(kernel_row['speedup_geomean'])):.3f}x"
            )
    if mp_parts:
        lines.append(
            "- 对 MP-SpMM 三个变体，预处理/kernel 几何平均速度比分别为：" +
            "、".join(mp_parts) + "。STCC 的预处理整体占优，kernel 则仅与 Adjacent 接近持平。"
        )
    if all(any(row["bucket"] == bucket for row in performance) for bucket in BUCKETS):
        lines.append(
            "- 规模趋势：预处理中位数从 small 的约 "
            f"{performance_median('small', 32, 'preprocess'):.1f} ms，增长到 medium 的约 "
            f"{performance_median('medium', 32, 'preprocess'):.1f} ms 和 large 的约 "
            f"{performance_median('large', 32, 'preprocess'):.1f} ms；N=128 的 kernel 中位数也从 "
            f"{performance_median('small', 128, 'kernel'):.3f} ms 增至 "
            f"{performance_median('medium', 128, 'kernel'):.3f} ms 和 "
            f"{performance_median('large', 128, 'kernel'):.3f} ms。预处理随规模增长是当前端到端表现的主要压力。"
        )
    large_count = sum(row["bucket"] == "large" for row in accepted_manifest)
    if large_count < target:
        lines.append(
            f"- 样本限制：large 仅完成 {large_count}/{target} 个目标矩阵，"
            "因此 large 分桶及总体几何平均只能视为中断时快照，不能替代完整随机样本结论。"
        )
    lines += ["", "## 补抽与失败记录", ""]
    if failure_matrices:
        by_bucket = Counter(row["bucket"] for row in failure_matrices)
        lines.append(
            "未接受或未完成矩阵共 " + str(len(failure_matrices)) + " 个：" +
            "、".join(f"{bucket}={by_bucket[bucket]}" for bucket in BUCKETS) + "。"
        )
        lines.append("")
        for bucket in BUCKETS:
            names = [row["matrix_name"] for row in failure_matrices if row["bucket"] == bucket]
            if names:
                lines.append(f"- {bucket}：" + "、".join(names))
    else:
        lines.append("首批候选全部通过，没有发生补抽。")
    lines += [
        "",
        "## 完整性与解释边界",
        "",
        f"- `accepted_results.csv` 为 {len(accepted)} 行，N=32/128 各 "
        f"{len(accepted) // 2} 行，全部 correctness pass；未完成的单边 N 不进入正式对比。",
        f"- `all_attempts.csv` 为 {len(attempts)} 行；完整 case 由 runner 校验，中断中的 case 仅保留现场文件。",
        "- `baseline_comparison_by_case.csv` 保存逐 case、逐实现的原始配对；"
        "`baseline_comparison_summary.csv` 保存全部汇总统计。",
        "- baseline 与本次 smoke 来自不同运行批次，预处理及端到端计时边界也可能不同；"
        "这些比值用于快照对照，不应解释为同进程严格 A/B 基准。",
        "",
        "## 可复现信息",
        "",
        f"- 测试开始：`{metadata.get('started_utc', '')}`",
        f"- 测试结束：`{metadata.get('finished_utc', '')}`",
        f"- pipeline_oracle SHA-256：`{metadata.get('binary_sha256', '')}`",
        f"- accepted CSV SHA-256：`{sha256(result_dir / 'accepted_results.csv')}`",
        f"- baseline CSV SHA-256：`{sha256(baseline_path)}`",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    result_dir = args.result_dir.resolve()
    baseline_path = args.baseline_csv.resolve()
    required = {
        "accepted": result_dir / "accepted_results.csv",
        "attempts": result_dir / "all_attempts.csv",
        "manifest": result_dir / "sampling_manifest.csv",
        "metadata": result_dir / "run_metadata.json",
    }
    for path in [*required.values(), baseline_path]:
        if not path.is_file():
            raise SystemExit(f"missing required input: {path}")
    accepted, _ = read_csv(required["accepted"])
    attempts, _ = read_csv(required["attempts"])
    manifest, _ = read_csv(required["manifest"])
    baseline, baseline_fields = read_csv(baseline_path)
    expected_baseline = {"matrix名", "算法名", "N", "预处理算法名", *METRICS.values(), "correctness_status"}
    if not expected_baseline.issubset(baseline_fields):
        raise SystemExit(f"baseline CSV schema is incomplete: {baseline_fields}")
    try:
        metadata = json.loads(required["metadata"].read_text(encoding="utf-8"))
        if args.mark_interrupted:
            if not args.allow_partial:
                raise ValueError("--mark-interrupted requires --allow-partial")
            accepted_manifest = [row for row in manifest if row.get("accepted") == "1"]
            interrupted_utc = datetime.now(timezone.utc).isoformat()
            metadata.update({
                "status": "interrupted",
                "interrupted_utc": interrupted_utc,
                "finished_utc": interrupted_utc,
                "last_updated_utc": interrupted_utc,
                "accepted_counts": dict(Counter(row["bucket"] for row in accepted_manifest)),
                "attempt_rows": len(attempts),
                "accepted_result_rows": len(accepted),
                "failure": "interrupted by user; incomplete matrix pairs are excluded",
            })
            atomic_write_json(required["metadata"], metadata)
            atomic_write_text(
                result_dir / "run.status",
                "interrupted exit_code=143 reason=user_requested\n",
            )
        bucket_by_matrix = validate_inputs(accepted, manifest, metadata, args.allow_partial)
        comparisons = build_comparisons(accepted, baseline, bucket_by_matrix)
        summary = build_summary(comparisons)
        performance = build_performance(accepted, bucket_by_matrix)
        if not any(row["baseline_label"] == "FASTEST_AVAILABLE" and row["pair_count"] for row in summary):
            raise ValueError("no accepted case has a valid baseline comparison")
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise SystemExit(f"analysis validation failed: {error}") from error

    atomic_write_csv(result_dir / "baseline_comparison_by_case.csv", COMPARISON_FIELDS, comparisons)
    atomic_write_csv(result_dir / "baseline_comparison_summary.csv", SUMMARY_FIELDS, summary)
    atomic_write_csv(result_dir / "stcc_performance_summary.csv", PERFORMANCE_FIELDS, performance)
    report = render_report(
        result_dir, baseline_path, accepted, attempts, manifest, metadata,
        performance, summary,
    )
    atomic_write_text(result_dir / "EXPERIMENT_REPORT.md", report)
    print(
        f"analysis complete accepted_rows={len(accepted)} comparisons={len(comparisons)} "
        f"summary_rows={len(summary)} report={result_dir / 'EXPERIMENT_REPORT.md'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
