#include "STCC/cuda_fallback.hpp"

namespace STCC {

CudaRunResult run_cuda_fallback(const DualBitTCF&,
                                const DenseMatrix&,
                                int,
                                std::vector<float>*,
                                const CudaFallbackOptions&,
                                int,
                                int) {
  CudaRunResult result;
  result.available = false;
  result.ok = false;
  result.message = "CUDA fallback was not built";
  return result;
}

std::string diagnose_cuda_row_kernel_n128(const DualBitTCF&, int, const CudaFallbackOptions&) {
  return "generic";
}

CudaRowKernelN128Diagnostics diagnose_cuda_row_kernel_n128_details(
    const DualBitTCF&,
    int,
    const CudaFallbackOptions&) {
  return {};
}

CudaRunResult run_sptc_layout_cuda_emulation(const DualBitTCF&,
                                             const DenseMatrix&,
                                             int,
                                             std::vector<float>*) {
  CudaRunResult result;
  result.available = false;
  result.ok = false;
  result.message = "CUDA fallback was not built";
  return result;
}

CudaRunResult run_sptc_mma_ptx(const DualBitTCF&,
                               const DenseMatrix&,
                               int,
                               std::vector<float>*,
                               int,
                               int) {
  CudaRunResult result;
  result.available = false;
  result.ok = false;
  result.message = "CUDA fallback was not built";
  return result;
}

CudaRunResult run_vector_row_tc(const DualBitTCF&,
                                const DenseMatrix&,
                                int,
                                std::vector<float>*,
                                int) {
  CudaRunResult result;
  result.available = false;
  result.ok = false;
  result.message = "CUDA fallback was not built";
  return result;
}

CudaRunResult run_tf32_window_tc(const DualBitTCF&,
                                 const DenseMatrix&,
                                 int,
                                 std::vector<float>*,
                                 int) {
  CudaRunResult result;
  result.available = false;
  result.ok = false;
  result.message = "CUDA fallback was not built";
  return result;
}

bool tf32_window_tc_uses_packed_dense_b(const DualBitTCF&, int) {
  return false;
}

Tf32WindowTCAdaptiveDiagnostics diagnose_tf32_window_tc_adaptive(const DualBitTCF&, int) {
  return {};
}

CudaRunResult run_hybrid_sptc_mma_ptx_cuda(const DualBitTCF&,
                                           const DenseMatrix&,
                                           int,
                                           std::vector<float>*,
                                           int,
                                           int) {
  CudaRunResult result;
  result.available = false;
  result.ok = false;
  result.message = "CUDA fallback was not built";
  return result;
}

CudaRunResult run_cusparse_baseline(const CSRMatrix&,
                                    const DenseMatrix&,
                                    std::vector<float>*,
                                    bool,
                                    int) {
  CudaRunResult result;
  result.available = false;
  result.ok = false;
  result.message = "CUDA fallback was not built";
  return result;
}

}  // namespace STCC
