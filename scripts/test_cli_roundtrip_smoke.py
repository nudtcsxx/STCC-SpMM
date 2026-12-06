#!/usr/bin/env python3
from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
from pathlib import Path


def mixed_matrix_text() -> str:
    entries: list[tuple[int, int, float]] = []
    for unit in range(10):
        row = 1 + unit % 2
        entries.append((row, unit * 2 + 1, 1.0))
        entries.append((row, unit * 2 + 2, -0.5))
    lines = [
        "%%MatrixMarket matrix coordinate real general",
        f"16 20 {len(entries)}",
        *(f"{row} {col} {value}" for row, col, value in entries),
    ]
    return "\n".join(lines) + "\n"


def invoke(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )


def require_rejected(command: list[str], expected: str) -> bool:
    result = invoke(command)
    if result.returncode == 0 or expected not in result.stdout:
        print(f"command was not rejected as expected: {command}\n{result.stdout}", file=sys.stderr)
        return False
    return True


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: test_cli_roundtrip_smoke.py <STCC_preprocess> <STCC_run>", file=sys.stderr)
        return 2

    preprocess = Path(sys.argv[1])
    runner = Path(sys.argv[2])
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        matrix = tmp / "mixed_cli.mtx"
        matrix.write_text(mixed_matrix_text(), encoding="ascii")
        saved: dict[tuple[str, int, int], Path] = {}

        cases = [
            (policy, n, 2)
            for policy in ("hybrid", "all-sptc", "all-cuda")
            for n in (32, 128)
        ] + [("hybrid", 32, 1)]
        expected_paths = {
            "hybrid": "mixed",
            "all-sptc": "pure_sptc",
            "all-cuda": "pure_cuda",
        }
        expected_reasons = {
            "hybrid": "panel_hybrid_fused",
            "all-sptc": "panel_forced_all_sptc",
            "all-cuda": "panel_forced_all_cuda",
        }
        expected_task_counts = {
            "hybrid": (2, 1, 1),
            "all-sptc": (2, 2, 0),
            "all-cuda": (1, 0, 1),
        }
        for policy, n, version in cases:
            encoded = tmp / f"{policy}_n{n}_v{version}.stcc"
            result_csv = tmp / f"{policy}_n{n}_v{version}.csv"
            converted = invoke([
                str(preprocess), "--matrix", str(matrix), "--backend", "panel-hybrid",
                "--format-version", str(version),
                "--panel-policy", policy,
                "--disable-cuda-reroute",
                "--n", str(n), "--output", str(encoded),
            ])
            if converted.returncode != 0:
                print(converted.stdout, file=sys.stderr)
                return converted.returncode
            fields = dict(
                token.split("=", 1)
                for token in converted.stdout.split()
                if "=" in token
            )
            counts = tuple(
                int(fields.get(key, "-1"))
                for key in ("tasks", "sp_tasks", "cuda_tasks")
            )
            if (
                fields.get("panel_policy") != policy
                or fields.get("execution_path") != expected_paths[policy]
                or fields.get("decision_reason") != expected_reasons[policy]
                or counts != expected_task_counts[policy]
            ):
                print(f"CLI policy output mismatch: {converted.stdout}", file=sys.stderr)
                return 1
            executed = invoke([
                str(runner), "--format", str(encoded), "--n", str(n),
                "--repeat", "2", "--csv", str(result_csv),
            ])
            if executed.returncode != 0:
                print(executed.stdout, file=sys.stderr)
                return executed.returncode
            with result_csv.open(newline="") as source:
                rows = list(csv.DictReader(source))
            if len(rows) != 1 or rows[0].get("correctness_status") != "pass":
                print(f"CLI round trip failed correctness: {rows}", file=sys.stderr)
                return 1
            saved[(policy, n, version)] = encoded

        representative = saved[("hybrid", 32, 2)]
        if not require_rejected(
            [str(runner), "--format", str(representative), "--n", "128", "--repeat", "1"],
            "does not match",
        ):
            return 1

        invalid_commands = [
            ([str(preprocess), "--matrix", str(matrix), "--output", str(tmp / "x"),
              "--backend", "invalid"], "--backend must be"),
            ([str(preprocess), "--matrix", str(matrix), "--output", str(tmp / "x"),
              "--format-version", "3"], "--format-version must be"),
            ([str(preprocess), "--matrix", str(matrix), "--output", str(tmp / "x"),
              "--panel-policy", "invalid"], "--panel-policy must be"),
            ([str(preprocess), "--matrix", str(matrix), "--output", str(tmp / "x"),
              "--selector-shadow"], "unknown or incomplete argument"),
        ]
        for command, expected in invalid_commands:
            if not require_rejected(command, expected):
                return 1

        payload = representative.read_bytes()
        truncated = tmp / "truncated.stcc"
        truncated.write_bytes(payload[: len(payload) // 2])
        if not require_rejected(
            [str(runner), "--format", str(truncated), "--repeat", "1"], "STCC_run failed:"
        ):
            return 1
        flipped = bytearray(payload)
        flipped[-1] ^= 0x01
        bit_flip = tmp / "bit-flip.stcc"
        bit_flip.write_bytes(flipped)
        if not require_rejected(
            [str(runner), "--format", str(bit_flip), "--repeat", "1"], "checksum mismatch"
        ):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
