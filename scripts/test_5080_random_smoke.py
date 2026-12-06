#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path


FIELDS = [
    "GPU名", "matrix名", "算法名", "N", "预处理算法名", "预处理时间ms",
    "kernel时间ms", "端到端时间", "correctness_status", "matrix_path",
]
BUCKET_NNZ = {"small": 100_000, "medium": 1_000_000, "large": 10_000_000}

FAKE_ORACLE = r'''#!/usr/bin/env python3
import argparse
import csv
import json
import os
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--matrix", required=True)
p.add_argument("--n", required=True, type=int)
p.add_argument("--warmup", required=True, type=int)
p.add_argument("--repeat", required=True, type=int)
p.add_argument("--mode", required=True)
p.add_argument("--csv", required=True)
a = p.parse_args()
with open(os.environ["FAKE_INVOCATIONS"], "a", encoding="utf-8") as output:
    output.write(json.dumps(vars(a), sort_keys=True) + "\n")
behavior = json.loads(Path(os.environ["FAKE_BEHAVIORS"]).read_text()).get(Path(a.matrix).stem, "pass")
if behavior == "timeout32" and a.n == 32:
    time.sleep(30)
if behavior == "crash32" and a.n == 32:
    raise SystemExit("MatrixMarket parse error")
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
row = {field: "0" for field in fields}
row.update({
    "matrix": Path(a.matrix).stem, "N": a.n, "requested_mode": a.mode,
    "execution_path": "mixed", "planner_fingerprint": "1234",
    "decision_reason": "fake", "preprocess_ms": "2.5", "kernel_ms": "1.25",
    "availability": "available", "correctness": "pass", "failure": "",
    "fallback_reason": "", "implementation_correctness": "pass",
    "fp32_correctness": "pass",
})
if behavior == "fail32" and a.n == 32:
    row["correctness"] = "fail"
    row["implementation_correctness"] = "fail"
    row["failure"] = "intentional correctness failure"
if behavior == "oom128" and a.n == 128:
    row["availability"] = "unavailable"
    row["correctness"] = "not_run"
    row["failure"] = "CUDA out of memory, intentional"
with open(a.csv, "w", newline="", encoding="utf-8") as output:
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerow(row)
'''


def write_matrix(path: Path, nnz: int) -> None:
    path.write_text(
        f"%%MatrixMarket matrix coordinate real general\n1 1 {nnz}\n1 1 1\n",
        encoding="ascii",
    )


def expected_orders(names: dict[str, list[str]], seed: int) -> dict[str, list[str]]:
    rng = random.Random(seed)
    result: dict[str, list[str]] = {}
    for bucket in ("small", "medium", "large"):
        ordered = sorted(names[bucket])
        rng.shuffle(ordered)
        result[bucket] = ordered
    return result


def run(command: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=30,
        check=False,
    )


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: test_5080_random_smoke.py <runner>", file=sys.stderr)
        return 2
    runner = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="stcc-5080-smoke-test-") as tmpdir:
        tmp = Path(tmpdir)
        fake = tmp / "fake_oracle.py"
        fake.write_text(FAKE_ORACLE, encoding="ascii")
        fake.chmod(0o755)
        dataset = tmp / "dataset"
        dataset.mkdir()
        names = {
            bucket: [f"{bucket}_{letter}" for letter in "abcde"]
            for bucket in BUCKET_NNZ
        }
        for bucket, bucket_names in names.items():
            for name in bucket_names:
                write_matrix(dataset / f"{name}.mtx", BUCKET_NNZ[bucket])

        seed = 20260919
        orders = expected_orders(names, seed)
        behaviors: dict[str, str] = {}
        for bucket, ordered in orders.items():
            behaviors[ordered[0]] = "timeout32"
            behaviors[ordered[1]] = "oom128"
        behavior_path = tmp / "behaviors.json"
        behavior_path.write_text(json.dumps(behaviors), encoding="ascii")
        invocations = tmp / "invocations.jsonl"
        env = dict(os.environ)
        env.update(
            FAKE_BEHAVIORS=str(behavior_path),
            FAKE_INVOCATIONS=str(invocations),
        )
        output = tmp / "output"
        reference = tmp / "reference.csv"
        reference.write_text(",".join(FIELDS) + "\n", encoding="utf-8")
        command = [
            sys.executable, str(runner), "--binary", str(fake),
            "--dataset-dir", str(dataset), "--output-dir", str(output),
            "--reference-csv", str(reference), "--seed", str(seed),
            "--warmup", "3", "--repeat", "4", "--timeout", "0.1",
            "--target-per-bucket", "2",
        ]
        first = run(command, env)
        if first.returncode != 0:
            print(first.stdout, file=sys.stderr)
            return first.returncode

        with (output / "sampling_manifest.csv").open(newline="", encoding="utf-8") as source:
            manifest = list(csv.DictReader(source))
        for bucket, expected in orders.items():
            actual = [row["matrix_name"] for row in manifest if row["bucket"] == bucket]
            if actual != expected:
                print(f"non-deterministic {bucket} order: {actual} != {expected}", file=sys.stderr)
                return 1
            accepted = [row for row in manifest if row["bucket"] == bucket and row["accepted"] == "1"]
            if len(accepted) != 2:
                print(f"wrong accepted count for {bucket}: {len(accepted)}", file=sys.stderr)
                return 1
            first_row = next(row for row in manifest if row["matrix_name"] == expected[0])
            second_row = next(row for row in manifest if row["matrix_name"] == expected[1])
            if (first_row["N32_status"], first_row["N128_status"]) != ("timeout", "pass"):
                print(f"timeout case did not run both N values: {first_row}", file=sys.stderr)
                return 1
            if (second_row["N32_status"], second_row["N128_status"]) != ("pass", "oom"):
                print(f"OOM case did not run both N values: {second_row}", file=sys.stderr)
                return 1

        with (output / "accepted_results.csv").open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            accepted_rows = list(reader)
            if reader.fieldnames != FIELDS:
                print(f"wrong result header: {reader.fieldnames}", file=sys.stderr)
                return 1
        if len(accepted_rows) != 12 or any(
            row["correctness_status"] != "pass" for row in accepted_rows
        ):
            print(f"wrong accepted results: {accepted_rows}", file=sys.stderr)
            return 1
        attempt_payload = (output / "all_attempts.csv").read_bytes()
        invocation_payload = invocations.read_bytes()
        parsed_invocations = [json.loads(line) for line in invocation_payload.splitlines()]
        if any(item["warmup"] != 3 or item["repeat"] != 4 for item in parsed_invocations):
            print("warmup and repeat were not passed independently", file=sys.stderr)
            return 1
        if not list((output / "case-logs").glob("*/*.log")):
            print("case logs were not preserved", file=sys.stderr)
            return 1

        resumed = run([*command, "--resume"], env)
        if resumed.returncode != 0:
            print(resumed.stdout, file=sys.stderr)
            return resumed.returncode
        if invocations.read_bytes() != invocation_payload:
            print("resume reran completed cases", file=sys.stderr)
            return 1
        if (output / "all_attempts.csv").read_bytes() != attempt_payload:
            print("resume changed the attempt CSV", file=sys.stderr)
            return 1

        stop_output = tmp / "stop-output"
        stop_invocations = tmp / "stop-invocations.jsonl"
        stop_env = dict(env, FAKE_INVOCATIONS=str(stop_invocations))
        stopped = run(
            [
                *command[:],
                "--output-dir", str(stop_output),
                "--target-per-bucket", "1",
                "--stop-after-bucket", "medium",
            ],
            stop_env,
        )
        if stopped.returncode != 0:
            print(stopped.stdout, file=sys.stderr)
            return stopped.returncode
        stop_metadata = json.loads((stop_output / "run_metadata.json").read_text())
        if stop_metadata.get("status") != "stopped_after_medium":
            print(f"stop boundary status differs: {stop_metadata}", file=sys.stderr)
            return 1
        stop_calls = [json.loads(line) for line in stop_invocations.read_text().splitlines()]
        if any(Path(call["matrix"]).stem.startswith("large_") for call in stop_calls):
            print("large bucket ran after the medium stop boundary", file=sys.stderr)
            return 1

        exhausted_dataset = tmp / "exhausted-dataset"
        exhausted_dataset.mkdir()
        for bucket, nnz in BUCKET_NNZ.items():
            write_matrix(exhausted_dataset / f"only_{bucket}.mtx", nnz)
        exhausted_behaviors = tmp / "exhausted-behaviors.json"
        exhausted_behaviors.write_text("{}", encoding="ascii")
        exhausted_env = dict(env, FAKE_BEHAVIORS=str(exhausted_behaviors))
        exhausted = run(
            [
                sys.executable, str(runner), "--binary", str(fake),
                "--dataset-dir", str(exhausted_dataset),
                "--output-dir", str(tmp / "exhausted-output"),
                "--warmup", "0", "--repeat", "1", "--timeout", "2",
                "--target-per-bucket", "2",
            ],
            exhausted_env,
        )
        if exhausted.returncode == 0 or "candidate exhaustion" not in exhausted.stdout:
            print(f"candidate exhaustion was not reported:\n{exhausted.stdout}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
