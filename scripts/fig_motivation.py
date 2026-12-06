#!/usr/bin/env python3
import argparse
import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def as_float(value, default=0.0):
    try:
        if value in ("", "NA", None):
            return default
        return float(value)
    except ValueError:
        return default


def matrix_bucket_map(result_dir):
    buckets = {}
    for row in read_rows(result_dir / "matrix_buckets.csv"):
        buckets[row["matrix"]] = row
    return buckets


def plot_matching_speedup(ax, result_dir):
    buckets = matrix_bucket_map(result_dir)
    rows = []
    for row in read_rows(result_dir / "main_results.csv"):
        if row["method"] not in {"dual_bittcf_cuda_fallback", "sptc_mma_sp_sync_ptx", "hybrid_sptc_mma_sp_sync_ptx_cuda"}:
            continue
        matrix = row["matrix"]
        if matrix not in buckets:
            continue
        rows.append(
            (
                as_float(buckets[matrix]["matching_ratio"]),
                as_float(row["speedup_over_cuda_end_to_end"], 1.0),
                as_float(row["false_zero_ratio"]),
                row["method"].replace("_", "\n"),
            )
        )
    scatter = ax.scatter(
        [r[0] for r in rows],
        [r[1] for r in rows],
        c=[r[2] for r in rows],
        cmap="viridis_r",
        s=52,
        edgecolor="#222222",
        linewidth=0.4,
    )
    ax.axhline(1.0, color="#444444", linewidth=0.8)
    ax.set_xlabel("Matching ratio")
    ax.set_ylabel("Speedup over CUDA")
    ax.set_title("A. Executable SpTC is not always profitable", fontsize=9)
    plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04, label="False-zero ratio")


def plot_crossover(ax, result_dir):
    rows = []
    for row in read_rows(result_dir / "ablation_results.csv"):
        if row["variant"] in {"only_sptc_ptx", "STCC_hybrid_ptx_cuda", "only_cuda"}:
            label = f"{row['matrix']} N={row['N']}\n{row['variant']}"
            rows.append((label, as_float(row["speedup_over_only_cuda_end_to_end"], 1.0)))
    ax.bar(range(len(rows)), [r[1] for r in rows], color="#3478b8")
    ax.axhline(1.0, color="#444444", linewidth=0.8)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], rotation=50, ha="right", fontsize=6.5)
    ax.set_ylabel("End-to-end speedup")
    ax.set_title("B. SpTC/CUDA crossover", fontsize=9)


def plot_load_balance(ax, result_dir):
    rows = read_rows(result_dir / "hbtp_ablation.csv")
    labels = [row["variant"] for row in rows]
    values = [as_float(row["max_over_avg"]) for row in rows]
    ax.bar(labels, values, color=["#b84a3a", "#5c9f5c"])
    ax.set_ylabel("max(cost) / avg(cost)")
    ax.set_title("C. MP-style task order can imbalance work", fontsize=9)


def plot_mask_schematic(ax):
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 16)
    ax.set_aspect("equal")
    for r in range(16):
        for c in range(8):
            filled = (r + c) % 3 == 0
            color = "#3478b8" if filled else "#f2f2f2"
            ax.add_patch(Rectangle((c, 15 - r), 1, 1, facecolor=color, edgecolor="#555555", linewidth=0.25))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("D. 16x8 raw occupancy is 128 bits", fontsize=9)
    ax.text(4, -1.4, "uint64 row_mask is only a compact row/group signature", ha="center", fontsize=7)


def plot_task_split(ax, result_dir):
    rows = [
        row
        for row in read_rows(result_dir / "utility_ablation.csv")
        if row["matrix"] in {"toy_matching", "toy_balance"} and row["policy"] in {"utility_aware", "no_utility"}
    ]
    labels = [f"{row['matrix']}\n{row['policy']}" for row in rows]
    sp = [as_float(row["sp_task_count"]) for row in rows]
    cuda = [as_float(row["cuda_task_count"]) for row in rows]
    x = range(len(rows))
    ax.bar(x, sp, label="SpTC tasks", color="#3478b8")
    ax.bar(x, cuda, bottom=sp, label="CUDA tasks", color="#d8893a")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Task count")
    ax.set_title("E. Utility score changes task routing", fontsize=9)
    ax.legend(fontsize=7)


def plot_false_zero(ax, result_dir):
    rows = read_rows(result_dir / "false_zero_threshold_sweep.csv")
    ax.plot([as_float(r["rho_false"]) for r in rows], [as_float(r["sp_task_ratio"]) for r in rows], marker="o")
    ax.set_xlabel("False-zero threshold")
    ax.set_ylabel("SpTC task ratio")
    ax.set_ylim(0, 1.05)
    ax.set_title("F. False-zero threshold gates SpTC", fontsize=9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", default=os.environ.get("STCC_RESULT_ROOT", "results"))
    parser.add_argument("--out-dir", default=os.environ.get("STCC_FIGURE_DIR", "figures"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = root / result_dir
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.0))
    plot_matching_speedup(axes[0, 0], result_dir)
    plot_crossover(axes[0, 1], result_dir)
    plot_load_balance(axes[0, 2], result_dir)
    plot_mask_schematic(axes[1, 0])
    plot_task_split(axes[1, 1], result_dir)
    plot_false_zero(axes[1, 2], result_dir)
    fig.tight_layout()
    out_path = out_dir / "motivation.pdf"
    fig.savefig(out_path)
    print(out_path)


if __name__ == "__main__":
    main()
