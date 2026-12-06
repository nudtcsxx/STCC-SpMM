#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def add_box(ax, x, y, w, h, title, detail, color):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=1.2,
        edgecolor="#222222",
        facecolor=color,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=10, weight="bold")
    ax.text(x + w / 2, y + h * 0.30, detail, ha="center", va="center", fontsize=7.5)


def add_arrow(ax, x0, y0, x1, y1):
    arrow = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.2,
        color="#222222",
    )
    ax.add_patch(arrow)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=os.environ.get("STCC_FIGURE_DIR", "figures"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11.4, 3.0))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3)
    ax.axis("off")

    stages = [
        ("CSR A\nDense B", "MatrixMarket or toy input", "#d7e7f6"),
        ("STCC\npreprocess", "units, top-k matching,\nutility score", "#dcecc9"),
        ("DUAL-BitTCF", "SpTC, CUDA, Hybrid\ntask lists", "#f8e2ba"),
        ("HBTP", "cost grouping and\nB-reuse ordering", "#e9d9f2"),
        ("Hybrid kernels", "mma.sp.sync PTX\n+ CUDA fallback", "#f7d1c8"),
        ("Dense C", "FP32 accumulated output", "#d9e3df"),
    ]

    x = 0.25
    y = 1.05
    w = 1.65
    h = 1.05
    gap = 0.32
    for idx, (title, detail, color) in enumerate(stages):
        add_box(ax, x, y, w, h, title, detail, color)
        if idx < len(stages) - 1:
            add_arrow(ax, x + w + 0.03, y + h / 2, x + w + gap - 0.03, y + h / 2)
        x += w + gap

    ax.text(
        3.2,
        0.42,
        "Task metadata keeps CUDA fallback offsets and PTX-compatible sparse MMA metadata side by side.",
        ha="center",
        va="center",
        fontsize=8.5,
    )
    ax.text(
        8.0,
        0.42,
        "Selector routes low-utility or high false-zero work to CUDA instead of forcing SpTC.",
        ha="center",
        va="center",
        fontsize=8.5,
    )
    ax.text(
        6.0,
        2.65,
        "STCC-SpMM execution pipeline",
        ha="center",
        va="center",
        fontsize=13,
        weight="bold",
    )

    fig.tight_layout()
    out_path = out_dir / "framework.pdf"
    fig.savefig(out_path)
    print(out_path)


if __name__ == "__main__":
    main()
