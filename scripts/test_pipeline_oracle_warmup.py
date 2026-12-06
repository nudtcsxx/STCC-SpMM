#!/usr/bin/env python3
from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
from pathlib import Path


def invoke(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=30,
        check=False,
    )


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: test_pipeline_oracle_warmup.py <pipeline_oracle>", file=sys.stderr)
        return 2
    oracle = str(Path(sys.argv[1]).resolve())
    help_result = invoke([oracle, "--help"])
    if help_result.returncode != 0 or "--warmup 5" not in help_result.stdout:
        print(f"warmup default missing from help:\n{help_result.stdout}", file=sys.stderr)
        return 1
    for arguments in (["--repeat", "0"], ["--warmup", "-1"]):
        rejected = invoke([oracle, "--matrix", "unused.mtx", *arguments])
        if rejected.returncode == 0 or "invalid oracle arguments" not in rejected.stdout:
            print(f"invalid arguments accepted: {arguments}\n{rejected.stdout}", file=sys.stderr)
            return 1
    with tempfile.TemporaryDirectory(prefix="stcc-oracle-warmup-") as tmpdir:
        tmp = Path(tmpdir)
        matrix = tmp / "tiny.mtx"
        matrix.write_text(
            "%%MatrixMarket matrix coordinate real general\n1 1 1\n1 1 1\n",
            encoding="ascii",
        )
        for label, extra in (("explicit", ["--warmup", "0"]), ("default", [])):
            output = tmp / f"{label}.csv"
            result = invoke(
                [
                    oracle, "--matrix", str(matrix), "--n", "32", "--repeat", "1",
                    "--mode", "panel-hybrid", "--csv", str(output), *extra,
                ]
            )
            if result.returncode != 0:
                print(result.stdout, file=sys.stderr)
                return result.returncode
            with output.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            if len(rows) != 1:
                print(f"oracle emitted {len(rows)} rows for {label}", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
