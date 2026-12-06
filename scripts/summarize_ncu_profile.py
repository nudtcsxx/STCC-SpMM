#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


SUMMARY_COLUMNS = [
    ("gpu__time_duration.sum", "gpu_time_ns"),
    ("sm__cycles_active.avg.pct_of_peak_sustained_elapsed", "sm_active_pct"),
    ("sm__pipe_tensor_cycles_active_v2.sum", "tensor_pipe_active_cycles"),
    ("sm__ops_path_tensor_src_fp16_dst_fp32_sparsity_on.sum", "sparse_tensor_fp16_fp32_ops"),
    ("sm__ops_path_tensor_src_fp16_dst_fp32_sparsity_off.sum", "dense_tensor_fp16_fp32_ops"),
    ("smsp__inst_executed_pipe_tensor_op_hmma_v2.sum", "hmma_tensor_insts"),
    ("lts__t_sector_hit_rate.pct", "l2_hit_pct"),
    ("lts__t_sector_hit_rate.ratio", "l2_hit_ratio"),
    ("lts__t_sectors_aperture_device_op_read.sum", "l2_read_sectors"),
    ("lts__t_sectors_aperture_device_op_write.sum", "l2_write_sectors"),
    ("dram__throughput.avg.pct_of_peak_sustained_elapsed", "dram_throughput_pct"),
    ("dram__bytes_read.sum", "dram_bytes_read"),
    ("dram__bytes_write.sum", "dram_bytes_write"),
]


def parse_float(value):
    if value is None or value == "":
        return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def read_raw_rows(path):
    lines = path.read_text().splitlines()
    csv_start = None
    for idx, line in enumerate(lines):
        if line.startswith('"ID",') or line.startswith("ID,"):
            csv_start = idx
            break
    if csv_start is None:
        raise RuntimeError(f"no CSV table found in {path}")
    reader = csv.DictReader(lines[csv_start:])
    return list(reader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = read_raw_rows(Path(args.raw))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["kernel_name"] + [alias for _, alias in SUMMARY_COLUMNS]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            kernel_name = row.get("Kernel Name") or row.get("launch__kernel_name") or ""
            if not kernel_name:
                continue
            summary = {"kernel_name": kernel_name}
            for raw_name, alias in SUMMARY_COLUMNS:
                summary[alias] = parse_float(row.get(raw_name))
            writer.writerow(summary)

    print(out_path)


if __name__ == "__main__":
    main()
