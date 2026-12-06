#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", default="")
    parser.add_argument("--toy", default="irregular")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--build-dir", default=os.environ.get("STCC_BUILD_DIR", "build"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    build_dir = Path(args.build_dir)
    if not build_dir.is_absolute():
        build_dir = root / build_dir

    subprocess.run(
        ["cmake", "-S", str(root), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"],
        check=True,
        stdout=sys.stderr,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "-j"],
        check=True,
        stdout=sys.stderr,
    )

    cmd = [str(build_dir / "format_debug_dump"), "--n", str(args.n)]
    if args.matrix:
        cmd.extend(["--matrix", args.matrix])
    else:
        cmd.extend(["--toy", args.toy])
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
