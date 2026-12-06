#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "STCC/csr.hpp"
#include "STCC/dual_bittcf.hpp"

namespace STCC {

struct CudaRunResult {
  bool available = false;
  bool ok = false;
  float elapsed_ms = 0.0F;
  // AC-5 fairness: full end-to-end host wall-clock covering allocation,
  // descriptor setup, H2D/D2H transfers, SpMM, output clear, and cleanup.
  // 0.0 when not requested. Measured with a host steady_clock around the
  // entire device-side scope (see run_cusparse_baseline measure_fair_end_to_end).
  double fair_end_to_end_ms = 0.0;
  std::string cuda_row_kernel = "generic";
  std::string message;
};

struct CudaFallbackOptions {
  bool use_two_stage_reduction = false;
  bool use_warp_tiled = false;
  bool use_row_n32_warp = false;
  bool use_row_n128_shared = false;
};

struct CudaRowKernelN128Diagnostics {
  std::string kernel = "generic";
  int64_t output_elements = 0;
  uint32_t task_count = 0;
  double avg_task_nnz = 0.0;
  uint32_t max_task_nnz = 0;
  double accumulating_task_ratio = 0.0;
  bool eligible = false;
  bool warp4_candidate = false;
  bool sparse_near_square_output = false;
};

struct Tf32WindowTCAdaptiveDiagnostics {
  bool should_build_adaptive_groups = false;
  bool use_adaptive_groups = false;
  int imbalance_degree = 0;
  uint32_t window_count = 0;
  uint32_t tile_count = 0;
  double avg_tiles_per_window = 0.0;
  uint32_t adaptive_group_count = 0;
  uint32_t max_tiles_per_group = 0;
  double avg_tiles_per_group = 0.0;
};

CudaRunResult run_cuda_fallback(const DualBitTCF& format,
                                const DenseMatrix& dense_b,
                                int output_rows,
                                std::vector<float>* output,
                                const CudaFallbackOptions& options = {},
                                int repeat = 1,
                                int warmup = 5);

std::string diagnose_cuda_row_kernel_n128(const DualBitTCF& format,
                                          int dense_cols,
                                          const CudaFallbackOptions& options = {});

CudaRowKernelN128Diagnostics diagnose_cuda_row_kernel_n128_details(
    const DualBitTCF& format,
    int dense_cols,
    const CudaFallbackOptions& options = {});

CudaRunResult run_sptc_layout_cuda_emulation(const DualBitTCF& format,
                                             const DenseMatrix& dense_b,
                                             int output_rows,
                                             std::vector<float>* output);

CudaRunResult run_sptc_mma_ptx(const DualBitTCF& format,
                               const DenseMatrix& dense_b,
                               int output_rows,
                               std::vector<float>* output,
                               int repeat = 1,
                               int warmup = 5);

CudaRunResult run_vector_row_tc(const DualBitTCF& format,
                                const DenseMatrix& dense_b,
                                int output_rows,
                                std::vector<float>* output,
                                int repeat = 1);

CudaRunResult run_tf32_window_tc(const DualBitTCF& format,
                                 const DenseMatrix& dense_b,
                                 int output_rows,
                                 std::vector<float>* output,
                                 int repeat = 1);

bool tf32_window_tc_uses_packed_dense_b(const DualBitTCF& format,
                                        int dense_cols);

Tf32WindowTCAdaptiveDiagnostics diagnose_tf32_window_tc_adaptive(
    const DualBitTCF& format,
    int dense_cols);

CudaRunResult run_hybrid_sptc_mma_ptx_cuda(const DualBitTCF& format,
                                           const DenseMatrix& dense_b,
                                           int output_rows,
                                           std::vector<float>* output,
                                           int repeat = 1,
                                           int warmup = 5);

CudaRunResult run_cusparse_baseline(const CSRMatrix& csr,
                                    const DenseMatrix& dense_b,
                                    std::vector<float>* output,
                                    bool measure_fair_end_to_end = false,
                                    int repeat = 1);

}  // namespace STCC
