#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from minimal.analysis import analyze_selector, analyze_sensitivity
from minimal.common import BUILD_ROOT, OUTPUT_ROOT, REPO_ROOT, ensure_dir, gpu_catalog, hash_file, read_csv, write_json
from minimal.panel import build_panel
from minimal.resources import measure_resources
from minimal.runtime import run_fusion_ablation, run_width_sensitivity
from minimal.storage import audit_storage


def write_root_readme(output_root: Path) -> None:
    report = [
        "# STCC-SpMM minimal deliverable",
        "",
        "This directory contains the minimum evidence package for the ICASSP rebuttal.",
        "",
        "| Artifact | Purpose |",
        "|---|---|",
        "| `manifest/panel_15.csv` | Frozen 15-matrix stratified panel, five matrices per size bucket |",
        "| `selector_oracle/` | Path-policy oracle and matrix-grouped cross-validated selector |",
        "| `sensitivity/` | Size, density, nnz, residual-share, and false-zero sensitivity |",
        "| `format_storage/` | DualBitTCF serialized-format size versus canonical FP32 CSR |",
        "| `fusion_ablation/` | Fused versus two-kernel execution with identical TaskPlans |",
        "| `width_sensitivity/` | N=64/256 applicability-boundary tests |",
        "| `resources/` | Peak GPU/host memory, NVML power integration, and NCU DRAM/L2 metrics |",
        "",
        "Raw logs are retained under each artifact's `logs/` directory. The default binaries are read from `STCC_BUILD_DIR` (default: `build/`).",
        "",
        "The analyzer does not synthesize measurements. If a required case failed or a metric is unavailable, the CSV records the failure or empty value and the report states the limitation.",
    ]
    (output_root / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def write_run_metadata(output_root: Path) -> None:
    try:
        git_head = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        ).stdout.strip()
    except Exception:
        git_head = "unavailable"
    payload = {
        "repo_root": str(REPO_ROOT),
        "output_root": str(output_root),
        "python": sys.version,
        "git_head": git_head,
        "gpus": gpu_catalog(),
        "binaries": {},
    }
    for name in ("STCC_benchmark", "STCC_preprocess", "STCC_run", "format_debug_dump"):
        path = BUILD_ROOT / name
        if path.exists():
            payload["binaries"][name] = {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": hash_file(path),
            }
    write_json(output_root / "run_metadata.json", payload)


def audit(output_root: Path) -> int:
    expected = {
        "manifest": (output_root / "manifest" / "panel_15.csv", 15),
        "selector": (output_root / "selector_oracle" / "selector_summary.csv", 15),
        "sensitivity": (output_root / "sensitivity" / "sensitivity_summary.csv", 36),
        "storage": (output_root / "format_storage" / "format_storage.csv", 990),
        "fusion": (output_root / "fusion_ablation" / "fusion_cases.csv", 90),
        "width": (output_root / "width_sensitivity" / "width_cases.csv", 24),
        "resources": (output_root / "resources" / "resource_cases.csv", 15),
    }
    failed = False
    manifest: dict[str, dict[str, object]] = {}
    for label, (path, expected_rows) in expected.items():
        exists = path.exists() and path.stat().st_size > 0
        rows = read_csv(path) if exists else []
        shape_ok = len(rows) == expected_rows
        status = "PASS" if exists and shape_ok else "FAIL"
        print(f"{status} {label}: {path} rows={len(rows)} expected={expected_rows}")
        failed = failed or status == "FAIL"
        if exists:
            manifest[label] = {
                "path": str(path.relative_to(output_root)),
                "bytes": path.stat().st_size,
                "rows": len(rows),
                "sha256": hash_file(path),
            }
    write_json(output_root / "artifact_manifest.json", manifest)
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the STCC-SpMM minimal deliverable pipeline")
    parser.add_argument(
        "command",
        choices=("panel", "selector", "sensitivity", "storage", "fusion", "width", "resources", "all", "audit"),
    )
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--limit", type=int, default=0, help="limit panel/storage cases for a pilot")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--target-seconds", type=float, default=1.0)
    parser.add_argument("--no-ncu", action="store_true")
    args = parser.parse_args()
    output_root = ensure_dir(args.output_root)
    write_root_readme(output_root)
    write_run_metadata(output_root)

    if args.command == "panel":
        print(build_panel(output_root))
    elif args.command == "selector":
        analyze_selector(output_root)
    elif args.command == "sensitivity":
        analyze_sensitivity(output_root)
    elif args.command == "storage":
        print(audit_storage(output_root, limit=args.limit, workers=args.workers))
    elif args.command == "fusion":
        print(run_fusion_ablation(output_root, repeat=args.repeat, limit=args.limit))
    elif args.command == "width":
        print(run_width_sensitivity(output_root, repeat=args.repeat, limit=args.limit))
    elif args.command == "resources":
        print(
            measure_resources(
                output_root,
                limit=args.limit,
                target_seconds=args.target_seconds,
                run_ncu=not args.no_ncu,
            )
        )
    elif args.command == "all":
        build_panel(output_root)
        analyze_selector(output_root)
        analyze_sensitivity(output_root)
        audit_storage(output_root, limit=args.limit, workers=args.workers)
        run_fusion_ablation(output_root, repeat=args.repeat, limit=args.limit)
        run_width_sensitivity(output_root, repeat=args.repeat, limit=args.limit)
        measure_resources(
            output_root,
            limit=args.limit,
            target_seconds=args.target_seconds,
            run_ncu=not args.no_ncu,
        )
    elif args.command == "audit":
        return audit(output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
