from __future__ import annotations

import math
from pathlib import Path

from .common import (
    DATASET_ROOT,
    OUTPUT_ROOT,
    SAMPLING_MANIFEST,
    ensure_dir,
    matrix_header,
    read_csv,
    write_csv,
)

BUCKETS = ("small", "medium", "large")
DEFAULT_PER_BUCKET = 5
DENSITY_TARGETS = (0.25, 0.75, 0.50, 0.10, 0.90)


def build_panel(output_root: Path = OUTPUT_ROOT, per_bucket: int = DEFAULT_PER_BUCKET) -> Path:
    manifest = read_csv(SAMPLING_MANIFEST)
    candidates: list[dict[str, object]] = []
    for row in manifest:
        if row.get("bucket") not in BUCKETS:
            continue
        # The sampling manifest marks only ten small/medium and four large
        # matrices as already smoke-tested.  The deliverable needs five
        # matrices per bucket, so selection is from the full accepted input
        # population and each selected case is measured explicitly below.
        name = row["matrix_name"]
        path = DATASET_ROOT / f"{name}.mtx"
        if not path.exists():
            continue
        rows, cols, nnz = matrix_header(path)
        density = nnz / max(1.0, float(rows) * float(cols))
        candidates.append(
            {
                "bucket": row["bucket"],
                "matrix_name": name,
                "matrix_path": str(path),
                "M": rows,
                "K": cols,
                "nnz": nnz,
                "density": density,
                "random_order": row.get("random_order", ""),
            }
        )

    selected: list[dict[str, object]] = []
    for bucket in BUCKETS:
        bucket_rows = sorted(
            (row for row in candidates if row["bucket"] == bucket),
            key=lambda row: (float(row["nnz"]), str(row["matrix_name"])),
        )
        if len(bucket_rows) < per_bucket:
            raise RuntimeError(f"not enough accepted {bucket} matrices: {len(bucket_rows)}")
        for quintile in range(per_bucket):
            start = int(quintile * len(bucket_rows) / per_bucket)
            end = int((quintile + 1) * len(bucket_rows) / per_bucket)
            group = bucket_rows[start:end]
            ordered = sorted(group, key=lambda row: (float(row["density"]), str(row["matrix_name"])))
            target = DENSITY_TARGETS[quintile % len(DENSITY_TARGETS)]
            index = min(len(ordered) - 1, max(0, int(round(target * (len(ordered) - 1)))))
            chosen = dict(ordered[index])
            chosen["panel_id"] = f"{bucket}_{quintile + 1:02d}"
            chosen["size_quintile"] = quintile + 1
            chosen["density_quantile_target"] = target
            chosen["density_rank_in_size_bin"] = (
                0.0 if len(ordered) == 1 else index / (len(ordered) - 1)
            )
            chosen["selection_rule"] = "nnz quintile + fixed density-rank target"
            selected.append(chosen)

    output = ensure_dir(output_root / "manifest")
    path = output / "panel_15.csv"
    fields = [
        "panel_id",
        "bucket",
        "matrix_name",
        "matrix_path",
        "M",
        "K",
        "nnz",
        "density",
        "size_quintile",
        "density_quantile_target",
        "density_rank_in_size_bin",
        "random_order",
        "selection_rule",
    ]
    selected.sort(key=lambda row: (BUCKETS.index(str(row["bucket"])), int(row["size_quintile"])))
    write_csv(path, selected, fields)
    return path


def load_panel(output_root: Path = OUTPUT_ROOT) -> list[dict[str, str]]:
    return read_csv(output_root / "manifest" / "panel_15.csv")
