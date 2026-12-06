#!/usr/bin/env python3
import argparse
import csv
import os
import subprocess
from pathlib import Path


def run(cmd):
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", default="")
    parser.add_argument("--build-dir", default=os.environ.get("STCC_BUILD_DIR", "build"))
    parser.add_argument("--out", default=str(Path(os.environ.get("STCC_RESULT_ROOT", "results")) / "baseline_results.csv"))
    parser.add_argument("--n", nargs="+", type=int, default=[32, 128])
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    build_dir = Path(args.build_dir)
    if not build_dir.is_absolute():
        build_dir = root / build_dir
    out = Path(args.out)
    if not out.is_absolute():
        out = root / out
    out.parent.mkdir(parents=True, exist_ok=True)

    run(["cmake", "-S", str(root), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"])
    run(["cmake", "--build", str(build_dir), "-j"])

    rows = []
    for n in args.n:
        tmp = out.parent / f".STCC_benchmark_n{n}.csv"
        cmd = [str(build_dir / "STCC_benchmark"), "--n", str(n), "--repeat", str(args.repeat), "--csv", str(tmp)]
        if args.matrix:
            cmd.extend(["--matrix", args.matrix])
        run(cmd)
        with tmp.open(newline="") as handle:
            reader = csv.DictReader(handle)
            rows.extend(reader)
        tmp.unlink(missing_ok=True)

    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
