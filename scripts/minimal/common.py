from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
import time
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
STCC_ROOT = REPO_ROOT
RESULT_ROOT = Path(os.environ.get("STCC_RESULT_ROOT", REPO_ROOT / "result"))
OUTPUT_ROOT = Path(
    os.environ.get("STCC_MINIMAL_OUTPUT_ROOT", RESULT_ROOT / "minimal-deliverable")
)
DATASET_ROOT = Path(os.environ.get("STCC_DATASET_ROOT", REPO_ROOT / "local_dataset" / "dataset"))
SAMPLING_MANIFEST = RESULT_ROOT / "STCC-SpMM-5080-SMOKE-TEST" / "sampling_manifest.csv"
PATH_ABLATION_RESULTS = RESULT_ROOT / "stcc-alation-small-medium" / "results.csv"
ARCHIVED_5080_STCC = RESULT_ROOT / "5080_old_STCC-SpMM_1000_results.csv"
ARCHIVED_5080_BASELINES = RESULT_ROOT / "5080_baseline_1000_results.csv"

BUILD_ROOT = Path(os.environ.get("STCC_BUILD_DIR", REPO_ROOT / "build"))
BENCHMARK = BUILD_ROOT / "STCC_benchmark"
PREPROCESS = BUILD_ROOT / "STCC_preprocess"
RUNNER = BUILD_ROOT / "STCC_run"
FORMAT_DEBUG = BUILD_ROOT / "format_debug_dump"

DEFAULT_GPU_NAME = "RTX 5080"
DEFAULT_REPEAT = 100
DEFAULT_TIMEOUT_SEC = 900.0


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[dict[str, object]], fields: Sequence[str] | None = None) -> None:
    ensure_dir(path.parent)
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    os.replace(temporary, path)


def write_json(path: Path, payload: object) -> None:
    ensure_dir(path.parent)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run_command(
    command: Sequence[str],
    *,
    log_path: Path,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    env: dict[str, str] | None = None,
) -> tuple[int, str]:
    ensure_dir(log_path.parent)
    started = time.time()
    try:
        completed = subprocess.run(
            list(command),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout_sec,
            env=env,
        )
        output = completed.stdout
        code = completed.returncode
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        output += f"\nTIMEOUT after {timeout_sec:.3f}s\n"
        code = 124
    elapsed = time.time() - started
    log_path.write_text(
        f"command={json.dumps(list(command))}\n"
        f"cwd={REPO_ROOT}\n"
        f"elapsed_sec={elapsed:.6f}\n"
        f"return_code={code}\n\n{output}",
        encoding="utf-8",
    )
    return code, output


def parse_key_values(text: str) -> dict[str, str]:
    return {match.group(1): match.group(2) for match in re.finditer(r"(\w+)=([^\s]+)", text)}


def matrix_header(path: Path) -> tuple[int, int, int]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        first = handle.readline()
        if not first.lower().startswith("%%matrixmarket"):
            raise ValueError(f"not a MatrixMarket file: {path}")
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("%"):
                continue
            values = stripped.split()
            if len(values) < 3:
                break
            return int(values[0]), int(values[1]), int(values[2])
    raise ValueError(f"missing MatrixMarket size line: {path}")


def gpu_catalog() -> list[dict[str, str]]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=uuid,index,name,memory.total,power.draw",
            "--format=csv,noheader",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    rows: list[dict[str, str]] = []
    for line in completed.stdout.splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) < 5:
            continue
        rows.append(
            {
                "uuid": values[0],
                "index": values[1],
                "name": values[2],
                "memory_total_mib": values[3],
                "power_draw_w": values[4],
            }
        )
    return rows


def detect_gpu(name_contains: str = DEFAULT_GPU_NAME) -> dict[str, str]:
    candidates = [row for row in gpu_catalog() if name_contains.lower() in row["name"].lower()]
    if not candidates:
        raise RuntimeError(f"no GPU matching {name_contains!r}")
    return candidates[0]


def cuda_env(gpu_uuid: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    if extra:
        env.update(extra)
    return env


def query_gpu(gpu_uuid: str) -> tuple[float, float, float]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            gpu_uuid,
            "--query-gpu=memory.used,power.draw,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    values = [value.strip() for value in completed.stdout.splitlines()[0].split(",")]
    return float(values[0]), float(values[1]), float(values[2])


def hash_file(path: Path, limit: int = 0) -> str:
    digest = hashlib.sha256()
    remaining = limit
    with path.open("rb") as handle:
        while True:
            size = 1024 * 1024 if remaining <= 0 else min(1024 * 1024, remaining)
            if size <= 0:
                break
            chunk = handle.read(size)
            if not chunk:
                break
            digest.update(chunk)
            if remaining > 0:
                remaining -= len(chunk)
    return digest.hexdigest()


def stable_fold(value: str, folds: int) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:16], 16) % folds


def as_float(value: object) -> float:
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")
    return parsed if math.isfinite(parsed) else float("nan")


def geomean(values: Iterable[float]) -> float:
    clean = [value for value in values if value > 0.0 and math.isfinite(value)]
    if not clean:
        return float("nan")
    return math.exp(sum(math.log(value) for value in clean) / len(clean))


def median(values: Iterable[float]) -> float:
    clean = sorted(value for value in values if math.isfinite(value))
    if not clean:
        return float("nan")
    return clean[len(clean) // 2] if len(clean) % 2 else 0.5 * (clean[len(clean) // 2 - 1] + clean[len(clean) // 2])


def quantile(values: Iterable[float], probability: float) -> float:
    clean = sorted(value for value in values if math.isfinite(value))
    if not clean:
        return float("nan")
    if len(clean) == 1:
        return clean[0]
    position = probability * (len(clean) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return clean[lower]
    fraction = position - lower
    return clean[lower] * (1.0 - fraction) + clean[upper] * fraction


def rankdata(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(indexed):
        end = index + 1
        while end < len(indexed) and indexed[end][1] == indexed[index][1]:
            end += 1
        rank = 0.5 * (index + end - 1) + 1.0
        for position in range(index, end):
            ranks[indexed[position][0]] = rank
        index = end
    return ranks


def spearman(left: Sequence[float], right: Sequence[float]) -> float:
    pairs = [(a, b) for a, b in zip(left, right) if math.isfinite(a) and math.isfinite(b)]
    if len(pairs) < 2:
        return float("nan")
    left_ranks = rankdata([pair[0] for pair in pairs])
    right_ranks = rankdata([pair[1] for pair in pairs])
    left_mean = sum(left_ranks) / len(left_ranks)
    right_mean = sum(right_ranks) / len(right_ranks)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left_ranks, right_ranks))
    left_var = sum((a - left_mean) ** 2 for a in left_ranks)
    right_var = sum((b - right_mean) ** 2 for b in right_ranks)
    denominator = math.sqrt(left_var * right_var)
    return numerator / denominator if denominator > 0.0 else float("nan")


def bootstrap_geomean_ci(
    ratios_by_matrix: dict[str, list[float]],
    *,
    samples: int = 2000,
    seed: int = 20261204,
) -> tuple[float, float]:
    names = sorted(ratios_by_matrix)
    if not names:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(samples):
        selected = [names[rng.randrange(len(names))] for _ in names]
        values = [ratio for name in selected for ratio in ratios_by_matrix[name]]
        estimates.append(geomean(values))
    estimates.sort()
    return estimates[int(0.025 * (len(estimates) - 1))], estimates[int(0.975 * (len(estimates) - 1))]


def fmt(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}g}" if math.isfinite(value) else ""


def slug(value: str) -> str:
    return "".join(character if character.isalnum() or character in "._-" else "_" for character in value)
