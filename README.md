# STCC-SpMM

STCC-SpMM is a research implementation of a hybrid sparse matrix-dense matrix
multiplication (SpMM) pipeline for NVIDIA GPUs. It combines bounded sparse
Tensor Core matching, a reusable dual-path representation, and fused CUDA /
SpTC execution so that irregular matrices do not need to be forced through a
single kernel family.

The repository contains the C++/CUDA implementation, command-line tools,
correctness tests, benchmark harnesses, and scripts used to reproduce the
paper and rebuttal analyses. Datasets, archived measurements, figures, build
artifacts, and third-party baseline sources are intentionally not bundled.

## Design overview

The current implementation follows this pipeline:

1. **Matrix profiling and task planning** classify row windows and estimate
   SpTC and CUDA execution costs.
2. **Bounded local matching** identifies 2:4-compatible groups without
   unbounded cross-row search or dropping nonzeros.
3. **Hybrid routing** assigns each contribution exactly once to SpTC or CUDA,
   with `hybrid`, `all-sptc`, and `all-cuda` panel policies available during
   preprocessing.
4. **DualBitTCF serialization** stores one TaskPlan together with the backend
   payloads needed by both execution paths.
5. **Fused execution** updates a shared accumulator from SpTC and CUDA work in
   the same row-window kernel. An analysis-only two-kernel mode is available
   through environment flags for fusion ablations.
6. **Persistent `.stcc` format** supports separate preprocessing and execution
   processes with schema, checksum, ownership, and accumulation validation.

Primary implementation areas:

- `src/execution_pipeline.cpp`, `src/task_planner.cpp`, and
  `src/execution_planner.cpp`: profiling, planning, and path selection.
- `src/layout_generator.cpp`, `src/padded_layout_builder.cpp`, and
  `src/format_io.cpp`: task payloads, layout validation, and `.stcc` I/O.
- `src/cuda_fallback.cu`: CUDA fallback, sparse Tensor Core PTX, and fused
  heterogeneous kernels.
- `src/spmm_cpu.cpp` and `src/sptc_kernel.cpp`: CPU reference and layout
  decoding paths.
- `tools/`: benchmark, preprocessing, batch, diagnostic, and report CLIs.
- `tests/`: executable correctness and layout smoke tests.

## Repository layout

```text
.
├── CMakeLists.txt
├── cmake/                  # GPU profile and CUDA architecture helpers
├── include/STCC/           # Public C++ headers
├── src/                    # Core C++/CUDA implementation
├── tools/                  # Command-line executables
├── tests/                  # Native correctness and smoke tests
├── scripts/                # Reproduction, benchmark, and analysis drivers
├── rebuttal.md             # Supplementary evaluation evidence
└── README.md
```

Generated data is expected under `local_dataset/`, `results/`, `result/`, and
`figures/`; these directories are ignored and are not part of the repository.

## Requirements

- CMake 3.20 or newer
- A C++17 compiler
- CUDA Toolkit and a supported NVIDIA GPU for the CUDA/SpTC paths
- Python 3 for the test harnesses and reproduction scripts
- Optional: `matplotlib` for figure generation
- Optional: Nsight Compute for profiling commands

CUDA toolkit requirements depend on the target architecture. RTX 5080
(`sm_120`) requires a CUDA toolkit that supports Blackwell, such as CUDA 12.8
or newer. RTX 4090 (`sm_89`) and RTX 3080 (`sm_86`) are also recognized by the
provided GPU profiles.

## Build

### CUDA build

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSPMM_GPU_PROFILE=auto
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Select an architecture explicitly when auto-detection is unsuitable:

```bash
-DSPMM_GPU_PROFILE=rtx3080   # sm_86
-DSPMM_GPU_PROFILE=rtx4090   # sm_89
-DSPMM_GPU_PROFILE=rtx5080   # sm_120
```

Raw CUDA architectures such as `86`, `89`, or `120` are also accepted.

### CPU-only build

The CPU reference, planning, conversion, and format paths do not require CUDA:

```bash
cmake -S . -B build-cpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTCC_ENABLE_CUDA=OFF
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
```

### Optional SSpMM vector-row path

The vector-row TC path is optional because its source is maintained by the
separate SSpMM project. Point CMake at an SSpMM source root containing
`src/sspmm.cu` and `include/sspmm.cuh`:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSPMM_GPU_PROFILE=rtx4090 \
  -DSTCC_SSPMM_ROOT=/path/to/SSpMM/SSpMM
```

Without `STCC_SSPMM_ROOT`, the rest of STCC-SpMM still builds and runs.

## Quick start

Run the built-in deterministic toy workload:

```bash
./build/STCC_benchmark --toy sptc --n 32 --repeat 5
./build/STCC_benchmark --toy irregular --n 128 --repeat 5
```

Run a MatrixMarket matrix:

```bash
./build/STCC_benchmark --matrix /path/to/matrix.mtx --n 128 --repeat 5
```

Write benchmark rows to CSV:

```bash
./build/STCC_benchmark \
  --matrix /path/to/matrix.mtx \
  --n 32 128 \
  --repeat 10 \
  --csv results/matrix_benchmark.csv
```

Preprocess once and execute the persistent format separately:

```bash
./build/STCC_preprocess \
  --matrix /path/to/A.mtx \
  --backend panel-hybrid \
  --panel-policy hybrid \
  --n 32 \
  --output /path/to/A.stcc

./build/STCC_run \
  --format /path/to/A.stcc \
  --n 32 \
  --repeat 50 \
  --csv results/A_n32.csv
```

`STCC_preprocess` supports `--panel-policy hybrid|all-sptc|all-cuda`.
Preprocessing validates task ownership, offsets, exact-once coverage, and
accumulation flags before writing the versioned `.stcc` payload.

## Scripts

Run the toy-level report bundle:

```bash
scripts/run_all.sh
```

Run a smoke benchmark over the first local MatrixMarket files:

```bash
STCC_DATASET_ROOT=/path/to/matrices scripts/run_local_dataset_smoke.sh
```

Run the minimal rebuttal evidence driver:

```bash
python3 scripts/run_minimal_deliverable.py all
python3 scripts/run_minimal_deliverable.py audit
```

The full minimal pipeline requires the frozen panel and archived result inputs
described in its code. They are not bundled with this repository. Set
`STCC_DATASET_ROOT` and `STCC_RESULT_ROOT` to their external locations when
those inputs are available.

Other core drivers include:

- `scripts/benchmark.py`: configure, build, and run toy or MatrixMarket benchmarks.
- `scripts/run_pipeline_oracle.py`: resumable hybrid-path oracle sweeps.
- `scripts/run_panel_policy_ablation.py`: panel routing ablations.
- `scripts/run_5080_random_smoke.py` and `scripts/analyze_5080_random_smoke.py`:
  resumable random smoke runs and comparison reports.
- `scripts/reproduce_external_baselines.sh` and
  `scripts/run_external_baselines_manifest.py`: optional same-matrix baseline
  orchestration.
- `scripts/sota_kernel_benchmark.py`: normalize benchmark CSVs and produce
  paired kernel-only comparison summaries.
- `scripts/ncu_profile_template.sh`: focused Nsight Compute profiling.

Third-party baselines are optional. Place their checkouts under a directory and
set `BASELINE_ROOT` when using the external reproduction drivers. Their build
instructions and licenses remain the responsibility of their upstream projects.

## Data and result paths

The scripts recognize these optional environment overrides:

| Variable | Meaning | Default |
|---|---|---|
| `STCC_BUILD_DIR` | CMake build directory | `build/` |
| `STCC_DATASET_ROOT` | Directory containing MatrixMarket inputs | `local_dataset/dataset/` |
| `STCC_RESULT_ROOT` | Benchmark and analysis output root | `results/` or `result/` depending on the script |
| `STCC_MINIMAL_OUTPUT_ROOT` | Minimal-deliverable output directory | `result/minimal-deliverable/` |
| `STCC_FIGURE_DIR` | Figure output directory | `figures/` |
| `BASELINE_ROOT` | Third-party baseline checkouts | `baseline/` |
| `SPMM_GPU_PROFILE` | CUDA GPU profile | `auto` |

Exact CLI defaults are available with `--help` on each script.

## Evaluation evidence

The supplementary evidence for the ICASSP review, including routing ablations,
fusion isolation, representation-size accounting, width sensitivity, resource
measurements, and reproducibility notes, is available in
[`rebuttal.md`](rebuttal.md).

The rebuttal project URL is:

<https://github.com/nudtcsxx/STCC-SpMM>

## Scope and limitations

- This is a research implementation, not a production sparse library.
- The strongest fused specializations target `N=32` and `N=128`; wider feature
  dimensions use the generic mixed path.
- Not every matrix is guaranteed to benefit from hybrid routing. Routing is
  input-dependent, and `all-sptc` or `all-cuda` can be preferable.
- Datasets, archived benchmark CSVs, NCU captures, and published figures are
  not stored in this repository.
- External baseline and 2025 SOTA adapters are optional and are not vendored.
- No license file is included in this snapshot. Contact the authors before
  redistributing the code beyond the terms of the associated publication or
  repository.
