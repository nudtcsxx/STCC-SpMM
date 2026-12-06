#!/usr/bin/env python3
import argparse
import csv
import os
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


VARIANT_NO_HBTP = "no_hbtp"
VARIANT_HBTP = "hbtp_static"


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


def pivot_cv_by_matrix(rows):
    """Return {matrix: {variant: cv}} for matrices that have both variants with valid CV."""
    table = {}
    for row in rows:
        matrix = row.get("matrix")
        variant = row.get("variant")
        cv = as_float(row.get("cv"))
        if matrix is None or variant not in (VARIANT_NO_HBTP, VARIANT_HBTP) or cv is None:
            continue
        table.setdefault(matrix, {})[variant] = cv

    paired = {
        matrix: variants
        for matrix, variants in table.items()
        if VARIANT_NO_HBTP in variants and VARIANT_HBTP in variants
    }
    return paired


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

    rows = read_rows(result_dir / "hbtp_ablation.csv")
    paired = pivot_cv_by_matrix(rows)

    if not paired:
        raise SystemExit(
            f"No matrices with both {VARIANT_NO_HBTP} and {VARIANT_HBTP} CV values "
            f"found in {result_dir / 'hbtp_ablation.csv'}"
        )

    cv_no = []
    cv_hbtp = []
    reductions = []
    for variants in paired.values():
        no_cv = variants[VARIANT_NO_HBTP]
        hbtp_cv = variants[VARIANT_HBTP]
        cv_no.append(no_cv)
        cv_hbtp.append(hbtp_cv)
        if no_cv > 0:
            reductions.append((no_cv - hbtp_cv) / no_cv * 100.0)

    n_matrices = len(paired)
    n_reduced = sum(1 for variants in paired.values() if variants[VARIANT_HBTP] < variants[VARIANT_NO_HBTP])
    frac_reduced = n_reduced / n_matrices if n_matrices else 0.0
    median_reduction = statistics.median(reductions) if reductions else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))

    ax_box = axes[0]
    bp = ax_box.boxplot(
        [cv_no, cv_hbtp],
        labels=[VARIANT_NO_HBTP, VARIANT_HBTP],
        patch_artist=True,
        showmeans=True,
        meanline=True,
    )
    box_colors = ["#b84a3a", "#5c9f5c"]
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax_box.set_ylabel("Cost CV (lower is better)")
    ax_box.set_title(f"Per-matrix cost CV (N={n_matrices})", fontsize=10)
    ax_box.grid(True, axis="y", linestyle=":", linewidth=0.4, alpha=0.6)

    ax_hist = axes[1]
    ax_hist.hist(reductions, bins=20, color="#3478b8", edgecolor="#222222", alpha=0.85)
    ax_hist.axvline(0.0, color="#222222", linewidth=0.8)
    ax_hist.axvline(median_reduction, color="#b84a3a", linestyle="--", linewidth=1.0)
    ax_hist.set_xlabel("CV reduction (%) = (cv_no_hbtp - cv_hbtp) / cv_no_hbtp x 100")
    ax_hist.set_ylabel("Number of matrices")
    ax_hist.set_title("Distribution of per-matrix CV reduction", fontsize=10)
    ax_hist.grid(True, axis="y", linestyle=":", linewidth=0.4, alpha=0.6)

    annotation = (
        f"median CV reduction = {median_reduction:.1f}%\n"
        f"CV reduced on {n_reduced}/{n_matrices} matrices ({frac_reduced * 100.0:.1f}%)\n"
        f"AC-2 gates: median >= 20%, fraction >= 80%"
    )
    ax_hist.text(
        0.02,
        0.98,
        annotation,
        transform=ax_hist.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffffff", edgecolor="#888888", alpha=0.9),
    )

    fig.tight_layout()
    pdf_path = out_dir / "load_balance_cv_distribution.pdf"
    png_path = out_dir / "load_balance_cv_distribution.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    print(pdf_path)
    print(png_path)
    print(
        f"matrices={n_matrices} median_cv_reduction_pct={median_reduction:.2f} "
        f"frac_reduced={frac_reduced:.3f} ({n_reduced}/{n_matrices})"
    )


if __name__ == "__main__":
    main()
