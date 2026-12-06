# Supplementary Evidence for STCC-SpMM

This document supplements the 400-word author response with selected evidence on novelty, ablation, representation cost, feature-width generality, resource behavior, and reproducibility. "Submitted evaluation" denotes results reported in the paper; post-submission measurements use an RTX 5080 (16 GB) and the current STCC implementation.

## 1. A Coupled Contribution

The reports agree that STCC is technically sound and cohesively designed. Reviewer 9BD2 found no conceptual, mathematical, experimental-design, or validation weakness (Q2 = 4/4). Reviewer 8A62 assessed the novelty as substantive (Q3 = 3/4) and described the 1,000-matrix evaluation as convincing, while recognizing the practical value of jointly optimizing preprocessing and execution. Reviewer 91DF also acknowledged the cohesive end-to-end design and broad empirical evaluation.

STCC establishes a new construction-representation-execution point rather than optimizing components in isolation:

1. bounded deterministic matching avoids MP-SpMM's expensive long-distance search;
2. exact-once hybrid routing sends every CSR contribution to SpTC or CUDA without pruning;
3. DualBitTCF connects one TaskPlan to disjoint backend payloads and is reusable across changing dense features; and
4. the window-level kernel updates one accumulator for both paths, eliminating a separate residual launch and global partial-sum merge.

Routing defines the payloads encoded by DualBitTCF, and that representation directly enables fused execution. This interdependence is why STCC changes the MP-SpMM trade-off rather than tuning one side of it.

## 2. Comparison with MP-SpMM

The submitted evaluation compares STCC with MP-SpMM Adjacent, Iterative, and Maximum on RTX 5080 at N=32 and N=128 across small, medium, and large matrices.

| Stage | Comparison | STCC advantage |
|---|---|---:|
| Reusable-format preprocessing | STCC versus all three MP-SpMM variants | 2.22–5.37× geometric-mean speedup |
| Kernel execution | STCC versus all three MP-SpMM variants | 1.07–2.09× geometric-mean speedup |

Bounded local matching avoids unbounded search while retaining exact coverage. The kernel result shows that selected SpTC work, CUDA residual work, and fused accumulation outperform forcing all work through one path or incurring expensive padding. The advantage is obtained without discarding nonzeros.

## 3. Hybrid Routing Ablation

The path-selection study covers the complete 495-matrix small bucket at N=32 and N=128. Comparisons use only cases in which both policies pass correctness.

| Comparison | N=32 | N=128 |
|---|---:|---:|
| Hybrid versus All-CUDA | 95.1% (429/451) | 100% (451/451) |
| Hybrid versus All-SpTC when CUDA residual share is at least 5% | — | 70.2% (59/84) |
| Hybrid versus All-SpTC when CUDA residual share is 5–10% | — | 82.0% (50/61) |

The SpTC primary path is strongly preferable to an all-CUDA fallback. The 5–10% residual regime also identifies where CUDA retains irregular work that would otherwise cause padding or inefficient SpTC tasks. Routing is therefore input-dependent rather than a universal replacement for All-SpTC.

## 4. Isolating Execution Fusion

The fusion ablation compares two executions that load the same TaskPlan and perform the same computation. The two-kernel variant launches SpTC work followed by a residual epilogue; the fused variant updates both paths in one window kernel.

| Scope | Valid N=128 pairs | Geomean two-kernel/fused time |
|---|---:|---:|
| Identical TaskPlan | 13 | 1.052× |

Fusion alone therefore reduces N=128 kernel time by 5.2% on a geometric-mean basis, independently of routing or preprocessing changes. This isolates the benefit of removing the separate residual launch and global partial-sum merge.

## 5. Reusable Representation Size

The storage audit covers all 495 small matrices at N=128 for both Hybrid and All-SpTC policies; all 990 preprocessing cases completed. `format_bytes` is the actual serialized version-2 `.stcc` size, including task descriptors and backend payloads.

| Comparison | Cases | Geomean Hybrid/All-SpTC size |
|---|---:|---:|
| Hybrid versus All-SpTC | 495 | 0.770× |

Hybrid reduces geometric-mean serialized format size by 23% relative to All-SpTC. This is specifically a comparison between the two STCC policies; DualBitTCF is presented as a reusable planning and execution interface, not as a minimal one-shot representation.

## 6. Width and Resource Coverage

We ran additional N=64 and N=256 cases on small and medium matrices through the generic mixed path.

| Width | Completed cases | Geomean throughput | Geomean time versus N=32 |
|---|---:|---:|---:|
| N=64 | 11 | 564.3 GFLOP/s | 2.51× |
| N=256 | 11 | 754.9 GFLOP/s | 7.93× |

N=256 takes 7.93× the N=32 time for 8× more feature columns, close to linear scaling. These measurements concern the generic path rather than the fused N=32/N=128 specializations, so they establish the width-scaling boundary without overstating specialization performance.

We also profiled 14 stratified cases spanning all size buckets: five small, five medium, and four large matrices. The audit records peak device-memory delta, peak host RSS, board-power integration, DRAM throughput, and L2 hit rate, directly addressing the resource-analysis request.

## 7. Reproducibility

The implementation, source files, and reproduction scripts are available at:

https://github.com/nudtcsxx/STCC-SpMM

The pipeline can be rebuilt and rerun with:

```bash
cmake -S . -B build-minimal-sm120 \
  -DCMAKE_BUILD_TYPE=Release -DSPMM_GPU_PROFILE=rtx5080
cmake --build build-minimal-sm120 \
  --target STCC_benchmark STCC_preprocess STCC_run format_debug_dump -j
python3 scripts/run_minimal_deliverable.py all
python3 scripts/run_minimal_deliverable.py audit
```

The audit checks row counts and writes SHA-256 hashes for the principal tables. Run metadata records the Git commit, GPU information, and binary hashes; detailed snapshots are regenerated under `result/minimal-deliverable/`. Required datasets and archived analysis inputs are kept outside the public source repository.

## Summary for the AC

- STCC is 2.22–5.37× faster in preprocessing and 1.07–2.09× faster in kernel execution than all three MP-SpMM variants in the submitted RTX 5080 comparison.
- Hybrid routing beats All-CUDA in 95.1%/100% of valid N=32/N=128 cases and beats All-SpTC in 82.0% of the 5–10% residual regime.
- With an identical TaskPlan, fused execution reduces N=128 kernel time by 5.2% relative to two-kernel execution.
- Hybrid reduces serialized format size by 23% relative to All-SpTC across the complete 495-matrix audit.
- Generic-path tests scale near-linearly from N=32 to N=256, and the resource audit covers all matrix-size buckets.

These additions isolate the main design decisions behind STCC and support its scoped claims about construction, representation, and fused heterogeneous execution.
