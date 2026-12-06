#!/usr/bin/env python3
import argparse
import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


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

    rows = read_rows(result_dir / "false_zero_threshold_sweep.csv")
    rho = [float(row["rho_false"]) for row in rows]
    sp_ratio = [float(row["sp_task_ratio"]) for row in rows]
    false_zero = [float(row["false_zero_ratio"]) for row in rows]

    fig, ax1 = plt.subplots(figsize=(6.2, 4.0))
    ax1.plot(rho, sp_ratio, marker="o", color="#3478b8", label="SpTC task ratio")
    ax1.set_xlabel("False-zero threshold")
    ax1.set_ylabel("SpTC task ratio")
    ax1.set_ylim(0, 1.05)

    ax2 = ax1.twinx()
    ax2.plot(rho, false_zero, marker="s", color="#b84a3a", label="False-zero ratio")
    ax2.set_ylabel("Observed false-zero ratio")
    ax2.set_ylim(0, max(false_zero + [0.1]) * 1.2)

    lines = ax1.get_lines() + ax2.get_lines()
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "false_zero.pdf")
    print(out_dir / "false_zero.pdf")


if __name__ == "__main__":
    main()
