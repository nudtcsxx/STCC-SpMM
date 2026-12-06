#!/usr/bin/env python3
import argparse
import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHOD_LABELS = {
    "dual_bittcf_cuda_fallback": "CUDA fallback",
    "sptc_mma_sp_sync_ptx": "SpTC PTX",
    "hybrid_sptc_mma_sp_sync_ptx_cuda": "STCC hybrid",
    "mp_spmm_iterative_2_4": "MP-SpMM",
    "rode_spmm": "RoDe",
    "sputnik_spmm": "Sputnik",
}


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def as_float(value):
    try:
        if value in ("", "NA", None):
            return None
        return float(value)
    except ValueError:
        return None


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

    rows = []
    for row in read_rows(result_dir / "main_results.csv"):
        if row["method"] not in METHOD_LABELS:
            continue
        speedup = as_float(row["speedup_over_cuda_end_to_end"])
        if speedup is None:
            continue
        rows.append((f"{row['matrix']}\nN={row['N']}\n{METHOD_LABELS[row['method']]}", speedup))

    labels = [row[0] for row in rows]
    values = [row[1] for row in rows]

    plt.figure(figsize=(max(8, len(values) * 0.55), 4.8))
    plt.bar(range(len(values)), values, color="#3478b8")
    plt.axhline(1.0, color="#222222", linewidth=1)
    plt.ylabel("End-to-end speedup over STCC CUDA fallback")
    plt.xticks(range(len(values)), labels, rotation=65, ha="right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "speedup.pdf")
    print(out_dir / "speedup.pdf")


if __name__ == "__main__":
    main()
