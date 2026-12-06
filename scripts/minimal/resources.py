from __future__ import annotations

import collections
import csv
import os
import subprocess
import tempfile
import time
from pathlib import Path

from .common import (
    DEFAULT_GPU_NAME,
    OUTPUT_ROOT,
    PREPROCESS,
    RUNNER,
    as_float,
    cuda_env,
    detect_gpu,
    ensure_dir,
    fmt,
    geomean,
    median,
    parse_key_values,
    read_csv,
    run_command,
    slug,
    write_csv,
)
from .panel import load_panel


def _read_run_csv(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    rows = read_csv(path)
    return rows[0] if rows else {}


def _idle_samples(gpu_uuid: str, count: int = 5) -> list[tuple[float, float, float]]:
    samples: list[tuple[float, float, float]] = []
    for _ in range(count):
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
        samples.append((float(values[0]), float(values[1]), float(values[2])))
        time.sleep(0.05)
    return samples


def _monitor_process(
    command: list[str],
    *,
    gpu_uuid: str,
    env: dict[str, str],
    log_path: Path,
    timeout_sec: float,
    poll_sec: float = 0.05,
) -> dict[str, object]:
    idle = _idle_samples(gpu_uuid)
    idle_memory = median(sample[0] for sample in idle)
    idle_power = median(sample[1] for sample in idle)
    ensure_dir(log_path.parent)
    started = time.time()
    samples: list[tuple[float, float, float, float]] = []
    timed_out = False
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
        )
        host_peak_rss_kib = 0
        while process.poll() is None:
            now = time.time()
            if now - started > timeout_sec:
                process.kill()
                timed_out = True
                break
            try:
                status_text = Path(f"/proc/{process.pid}/status").read_text(encoding="ascii", errors="replace")
                for status_line in status_text.splitlines():
                    if status_line.startswith("VmRSS:"):
                        host_peak_rss_kib = max(host_peak_rss_kib, int(status_line.split()[1]))
                        break
            except Exception:
                pass
            try:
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
                    timeout=5.0,
                )
                values = [value.strip() for value in completed.stdout.splitlines()[0].split(",")]
                samples.append((now, float(values[0]), float(values[1]), float(values[2])))
            except Exception:
                pass
            time.sleep(poll_sec)
        return_code = process.wait()
    finished = time.time()
    energy_j = 0.0
    for index, sample in enumerate(samples):
        end_time = samples[index + 1][0] if index + 1 < len(samples) else finished
        energy_j += max(0.0, end_time - sample[0]) * max(0.0, sample[2] - idle_power)
    return {
        "return_code": 124 if timed_out else return_code,
        "timed_out": timed_out,
        "wall_sec": finished - started,
        "idle_gpu_memory_mib": idle_memory,
        "idle_power_w": idle_power,
        "peak_gpu_memory_mib": max((sample[1] for sample in samples), default=idle_memory),
        "peak_power_w": max((sample[2] for sample in samples), default=idle_power),
        "mean_power_w": sum(sample[2] for sample in samples) / len(samples) if samples else idle_power,
        "energy_j": energy_j,
        "sample_count": len(samples),
        "host_peak_rss_kib": host_peak_rss_kib,
    }


def _parse_host_time(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    rss = None
    for line in text.splitlines():
        if "Maximum resident set size" in line:
            try:
                rss = int(line.split(":", 1)[1].strip())
            except ValueError:
                rss = None
    return {"host_peak_rss_kib": rss if rss is not None else ""}


def _parse_ncu_raw(path: Path) -> dict[str, object]:
    if not path.exists():
        return {"ncu_status": "missing"}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.startswith('"ID",') or line.startswith("ID,"):
            start = index
            break
    if start is None:
        return {"ncu_status": "no_csv"}
    reader = csv.DictReader(lines[start:])
    rows = list(reader)
    kernel_count = 0
    gpu_time_ns = 0.0
    dram_read = 0.0
    dram_write = 0.0
    throughput: list[float] = []
    l2_hit: list[float] = []
    for row in rows:
        kernel = row.get("Kernel Name") or row.get("launch__kernel_name") or ""
        if not kernel:
            continue
        def number(name: str) -> float:
            try:
                return float(row.get(name, "") or 0.0)
            except ValueError:
                return 0.0
        kernel_count += 1
        gpu_time_ns += number("gpu__time_duration.sum")
        dram_read += number("dram__bytes_read.sum")
        dram_write += number("dram__bytes_write.sum")
        throughput_value = number("dram__throughput.avg.pct_of_peak_sustained_elapsed")
        if throughput_value > 0.0:
            throughput.append(throughput_value)
        l2_hit_value = number("lts__t_sector_hit_rate.pct")
        if l2_hit_value > 0.0:
            l2_hit.append(l2_hit_value)
    return {
        "ncu_status": "ok",
        "ncu_kernel_count": kernel_count,
        "ncu_gpu_time_ns": gpu_time_ns,
        "ncu_dram_bytes_read": dram_read,
        "ncu_dram_bytes_write": dram_write,
        "ncu_dram_bytes_total": dram_read + dram_write,
        "ncu_dram_throughput_pct": sum(throughput) / len(throughput) if throughput else "",
        "ncu_l2_hit_pct": sum(l2_hit) / len(l2_hit) if l2_hit else "",
    }


def _target_repeat(fusion_cases_path: Path, matrix: str, n_value: int, target_seconds: float = 1.0) -> int:
    if not fusion_cases_path.exists():
        return 500
    rows = read_csv(fusion_cases_path)
    for row in rows:
        if (
            row.get("matrix") == matrix
            and str(row.get("N")) == str(n_value)
            and row.get("variant") == "fused"
            and row.get("status") == "pass"
        ):
            kernel_ms = as_float(row.get("kernel_time_ms"))
            if kernel_ms > 0.0:
                calls = int(target_seconds * 1000.0 / kernel_ms)
                return min(20000, max(100, calls))
    return 500


def _write_report(output: Path, rows: list[dict[str, object]]) -> None:
    successful = [row for row in rows if row.get("status") == "pass"]
    summary: list[dict[str, object]] = []
    for bucket in ("all", "small", "medium", "large"):
        selected = [row for row in successful if bucket == "all" or row["bucket"] == bucket]
        if not selected:
            continue
        summary.append(
            {
                "bucket": bucket,
                "cases": len(selected),
                "median_peak_delta_mib": median(float(row["peak_delta_mib"]) for row in selected),
                "median_host_peak_rss_mib": median(float(row["host_peak_rss_kib"]) / 1024.0 for row in selected if row.get("host_peak_rss_kib") != ""),
                "median_energy_j": median(float(row["energy_j"]) for row in selected),
                "median_energy_per_call_j": median(float(row["energy_per_call_j"]) for row in selected),
                "ncu_cases": sum(row.get("ncu_status") == "ok" for row in selected),
                "median_dram_throughput_pct": median(
                    float(row["ncu_dram_throughput_pct"])
                    for row in selected
                    if row.get("ncu_status") == "ok" and row.get("ncu_dram_throughput_pct", "") != ""
                ),
                "median_l2_hit_pct": median(
                    float(row["ncu_l2_hit_pct"])
                    for row in selected
                    if row.get("ncu_status") == "ok" and row.get("ncu_l2_hit_pct", "") != ""
                ),
            }
        )
    write_csv(output / "resource_summary.csv", summary)
    report = [
        "# Resource, memory, energy, and DRAM audit",
        "",
        "Measurements are on RTX 5080. GPU memory and power come from `nvidia-smi` polling during `STCC_run`; host RSS is sampled from `/proc/<pid>/status`; DRAM throughput and L2 hit rate come from a separate Nsight Compute pass.",
        "",
        "`peak_delta_mib` is peak used memory minus the median idle baseline. `energy_j` is the idle-power-corrected integral over the whole process, and `energy_per_call_j` divides by timed SpMM repeats (it still includes fixed process/format-load overhead).",
        "",
        "| Bucket | Cases | Median peak delta MiB | Median host RSS MiB | Median energy J | Median energy/call J | NCU cases | Median DRAM throughput | Median L2 hit rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        report.append(
            f"| {row['bucket']} | {row['cases']} | {fmt(float(row['median_peak_delta_mib']), 4)} | "
            f"{fmt(float(row['median_host_peak_rss_mib']), 4)} | {fmt(float(row['median_energy_j']), 4)} | "
            f"{fmt(float(row['median_energy_per_call_j']), 4)} | {row['ncu_cases']} | "
            f"{fmt(float(row['median_dram_throughput_pct']), 4)}% | "
            f"{fmt(float(row['median_l2_hit_pct']), 4)}% |"
        )
    report += [
        "",
        "Caveats: nvidia-smi energy is board-level and sampled at roughly 10-20 Hz; it is suitable for order-of-magnitude comparison, not joule-accurate certification. On this RTX 5080 / Nsight Compute 2025.3.1 combination, DRAM byte counters are not emitted, so the report uses DRAM throughput and L2 hit rate rather than fabricating byte totals.",
    ]
    (output / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def measure_resources(
    output_root: Path = OUTPUT_ROOT,
    *,
    gpu_name: str = DEFAULT_GPU_NAME,
    limit: int = 0,
    target_seconds: float = 1.0,
    run_ncu: bool = True,
) -> Path:
    gpu = detect_gpu(gpu_name)
    env = cuda_env(gpu["uuid"])
    output = ensure_dir(output_root / "resources")
    cases_path = output / "resource_cases.csv"
    fields = [
        "matrix",
        "bucket",
        "N",
        "status",
        "target_repeat",
        "kernel_time_ms",
        "idle_gpu_memory_mib",
        "peak_gpu_memory_mib",
        "peak_delta_mib",
        "host_peak_rss_kib",
        "idle_power_w",
        "mean_power_w",
        "peak_power_w",
        "energy_j",
        "energy_per_call_j",
        "wall_sec",
        "power_sample_count",
        "ncu_status",
        "ncu_kernel_count",
        "ncu_gpu_time_ns",
        "ncu_dram_bytes_read",
        "ncu_dram_bytes_write",
        "ncu_dram_bytes_total",
        "ncu_dram_throughput_pct",
        "ncu_l2_hit_pct",
        "format_bytes",
        "error",
    ]
    panel = load_panel(output_root)
    if limit > 0:
        panel = panel[:limit]
    fusion_path = output_root / "fusion_ablation" / "fusion_cases.csv"
    rows: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="stcc-resource-", dir=output) as temporary:
        temporary_root = Path(temporary)
        for panel_index, panel_row in enumerate(panel, start=1):
            matrix = panel_row["matrix_name"]
            matrix_path = Path(panel_row["matrix_path"])
            n_value = 128
            format_path = temporary_root / f"{slug(matrix)}_hybrid_n{n_value}.stcc"
            preprocess_log = output / "logs" / f"{slug(matrix)}_hybrid_n{n_value}.preprocess.log"
            preprocess_command = [
                str(PREPROCESS),
                "--matrix",
                str(matrix_path),
                "--backend",
                "panel-hybrid",
                "--panel-policy",
                "hybrid",
                "--n",
                str(n_value),
                "--output",
                str(format_path),
            ]
            preprocess_code, preprocess_output = run_command(
                preprocess_command,
                log_path=preprocess_log,
                timeout_sec=1200.0,
                env=env,
            )
            if preprocess_code != 0 or not format_path.exists():
                rows.append(
                    {
                        "matrix": matrix,
                        "bucket": panel_row["bucket"],
                        "N": n_value,
                        "status": "preprocess_error",
                        "error": " ".join(preprocess_output.split())[-500:],
                    }
                )
                write_csv(cases_path, rows, fields)
                continue
            repeat = _target_repeat(fusion_path, matrix, n_value, target_seconds=target_seconds)
            run_csv = temporary_root / f"{slug(matrix)}_n{n_value}_resource.csv"
            command = [
                str(RUNNER),
                "--format",
                str(format_path),
                "--n",
                str(n_value),
                "--repeat",
                str(repeat),
                "--skip-correctness",
                "--csv",
                str(run_csv),
            ]
            run_log = output / "logs" / f"{slug(matrix)}_n{n_value}_resource.run.log"
            monitor = _monitor_process(
                command,
                gpu_uuid=gpu["uuid"],
                env=env,
                log_path=run_log,
                timeout_sec=600.0,
            )
            measured = _read_run_csv(run_csv)
            status = "pass" if monitor["return_code"] == 0 and measured else "error"
            row: dict[str, object] = {
                "matrix": matrix,
                "bucket": panel_row["bucket"],
                "N": n_value,
                "status": status,
                "target_repeat": repeat,
                "kernel_time_ms": measured.get("kernel_time_ms", ""),
                "idle_gpu_memory_mib": monitor["idle_gpu_memory_mib"],
                "peak_gpu_memory_mib": monitor["peak_gpu_memory_mib"],
                "peak_delta_mib": max(0.0, float(monitor["peak_gpu_memory_mib"]) - float(monitor["idle_gpu_memory_mib"])),
                "host_peak_rss_kib": monitor.get("host_peak_rss_kib", ""),
                "idle_power_w": monitor["idle_power_w"],
                "mean_power_w": monitor["mean_power_w"],
                "peak_power_w": monitor["peak_power_w"],
                "energy_j": monitor["energy_j"],
                "energy_per_call_j": float(monitor["energy_j"]) / repeat if repeat > 0 else "",
                "wall_sec": monitor["wall_sec"],
                "power_sample_count": monitor["sample_count"],
                "format_bytes": format_path.stat().st_size,
                "error": " ".join(preprocess_output.split())[-300:] if status != "pass" else "",
            }
            if run_ncu:
                ncu_raw = output / "ncu" / f"{slug(matrix)}_n{n_value}.raw.csv"
                ncu_stdout = output / "ncu" / f"{slug(matrix)}_n{n_value}.stdout.log"
                ensure_dir(ncu_raw.parent)
                ncu_command = [
                    "ncu",
                    "--csv",
                    "--page",
                    "raw",
                    "--metrics",
                    "gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct",
                    "--target-processes",
                    "all",
                    "--launch-count",
                    "3",
                    "--force-overwrite",
                    "--log-file",
                    str(ncu_raw),
                    str(RUNNER),
                    "--format",
                    str(format_path),
                    "--n",
                    str(n_value),
                    "--repeat",
                    "1",
                    "--skip-correctness",
                ]
                ncu_code, _ = run_command(
                    ncu_command,
                    log_path=ncu_stdout,
                    timeout_sec=600.0,
                    env=env,
                )
                if ncu_code == 0:
                    row.update(_parse_ncu_raw(ncu_raw))
                else:
                    row["ncu_status"] = f"error:{ncu_code}"
            else:
                row["ncu_status"] = "skipped"
            rows.append(row)
            write_csv(cases_path, rows, fields)
            print(
                f"RESOURCE progress={panel_index}/{len(panel)} matrix={matrix} status={status}",
                flush=True,
            )
    write_csv(cases_path, rows, fields)
    _write_report(output, rows)
    return cases_path
