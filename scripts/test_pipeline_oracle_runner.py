#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path


FAKE_ORACLE = r'''#!/usr/bin/env python3
import argparse
import csv

p = argparse.ArgumentParser()
p.add_argument("--matrix")
p.add_argument("--n")
p.add_argument("--repeat")
p.add_argument("--mode")
p.add_argument("--csv")
a = p.parse_args()
fields = [
    "matrix", "N", "requested_mode", "execution_path", "rows", "cols", "nnz",
    "planner_fingerprint", "decision_reason", "sp_tasks", "cuda_tasks", "sp_work",
    "cuda_work", "false_zero_ratio", "layout_bytes", "preprocess_ms", "profile_ms",
    "task_plan_ms", "selector_ms", "data_layout_generation_ms", "validation_ms",
    "confidence", "fallback_used", "fallback_reason", "predicted_cuda_cost",
    "predicted_sptc_cost", "predicted_mixed_cost", "kernel_ms",
    "implementation_max_abs", "implementation_max_allowed_abs",
    "implementation_correctness", "fp32_max_abs", "fp32_max_rel",
    "fp32_max_allowed_abs", "fp32_correctness", "availability", "correctness", "failure",
]
path = {"panel-hybrid": "mixed"}[a.mode]
row = {field: "0" for field in fields}
row.update({
    "matrix": a.matrix, "N": a.n, "requested_mode": a.mode,
    "execution_path": path, "planner_fingerprint": "1234",
    "decision_reason": "fake", "kernel_ms": "1.0", "availability": "available",
    "correctness": "pass", "failure": "", "fallback_reason": "",
})
with open(a.csv, "w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    writer.writerow(row)
'''


def matrix_text() -> str:
    return "%%MatrixMarket matrix coordinate real general\n1 1 1\n1 1 1\n"


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: test_pipeline_oracle_runner.py <runner>", file=sys.stderr)
        return 2
    runner = Path(sys.argv[1])
    with tempfile.TemporaryDirectory(prefix="stcc-oracle-runner-test-") as tmpdir:
        tmp = Path(tmpdir)
        matrices = tmp / "matrices"
        matrices.mkdir()
        for name in ("a.mtx", "b.mtx"):
            (matrices / name).write_text(matrix_text(), encoding="ascii")
        fake = tmp / "fake_oracle.py"
        fake.write_text(FAKE_ORACLE, encoding="ascii")
        fake.chmod(0o755)
        output = tmp / "output"
        command = [
            sys.executable, str(runner), "--binary", str(fake),
            "--matrix-root", str(matrices), "--output-dir", str(output),
            "--n", "32", "--repeat", "1", "--rounds", "2", "--limit", "2",
            "--timeout", "5", "--poll-interval", "0.01",
        ]
        first = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if first.returncode != 0:
            print(first.stdout, file=sys.stderr)
            return first.returncode
        before = [(path, path.read_bytes()) for path in sorted(output.glob("oracle-round-*.csv"))]
        resumed = subprocess.run(
            [*command, "--resume"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        if resumed.returncode != 0:
            print(resumed.stdout, file=sys.stderr)
            return resumed.returncode
        after = [(path, path.read_bytes()) for path in sorted(output.glob("oracle-round-*.csv"))]
        if before != after:
            print("resume changed completed oracle rows", file=sys.stderr)
            return 1
        for path, payload in after:
            rows = list(csv.DictReader(payload.decode().splitlines()))
            keys = {(row["matrix"], row["N"], row["requested_mode"]) for row in rows}
            if len(rows) != 2 or len(keys) != 2:
                print(f"incomplete or duplicate rows in {path}: {len(rows)} {len(keys)}", file=sys.stderr)
                return 1
        summary = json.loads((output / "summary.json").read_text())
        if not summary["complete"] or summary["records"] != 4:
            print(f"unexpected summary: {summary}", file=sys.stderr)
            return 1

        huge_root = tmp / "huge"
        huge_root.mkdir()
        (huge_root / "huge.mtx").write_text(
            "%%MatrixMarket matrix coordinate real general\n100000000 100000000 1\n1 1 1\n",
            encoding="ascii",
        )
        huge_output = tmp / "huge-output"
        rejected = subprocess.run(
            [
                sys.executable, str(runner), "--binary", str(fake),
                "--matrix-root", str(huge_root), "--output-dir", str(huge_output),
                "--n", "128", "--repeat", "1", "--rounds", "1", "--limit", "1",
                "--timeout", "5", "--poll-interval", "0.01",
                "--host-memory-limit-gib", "1",
            ],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        if rejected.returncode != 0:
            print(rejected.stdout, file=sys.stderr)
            return rejected.returncode
        with (huge_output / "oracle-round-1.csv").open(newline="") as source:
            rejected_rows = list(csv.DictReader(source))
        if len(rejected_rows) != 1 or any(
            row["status"] != "preflight_rejected" for row in rejected_rows
        ):
            print(f"preflight did not reject all oversized modes: {rejected_rows}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
