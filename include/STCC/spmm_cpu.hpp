#pragma once

#include <vector>

#include "STCC/csr.hpp"
#include "STCC/dual_bittcf.hpp"

namespace STCC {

struct ErrorStats {
  float max_abs = 0.0F;
  float max_rel = 0.0F;
  float max_expected_abs = 0.0F;
  float max_allowed_abs = 0.0F;
  bool within_tolerance = true;
};

std::vector<float> reference_spmm(const CSRMatrix& csr, const DenseMatrix& dense_b);
std::vector<float> reference_spmm_half_inputs(const CSRMatrix& csr,
                                              const DenseMatrix& dense_b);
std::vector<float> reference_spmm_tf32_inputs(const CSRMatrix& csr,
                                              const DenseMatrix& dense_b);
std::vector<float> execute_tasks_cpu(const DualBitTCF& format,
                                     const DenseMatrix& dense_b,
                                     int output_rows);
std::vector<float> execute_sptc_tasks_cpu_emulation(const DualBitTCF& format,
                                                    const DenseMatrix& dense_b,
                                                    int output_rows);
std::vector<float> reference_hybrid_spmm(const DualBitTCF& format,
                                         const DenseMatrix& dense_b,
                                         int output_rows);
ErrorStats compare_outputs(const std::vector<float>& actual,
                           const std::vector<float>& expected);
ErrorStats compare_outputs(const std::vector<float>& actual,
                           const std::vector<float>& expected,
                           const CSRMatrix& csr,
                           const DenseMatrix& dense_b);
ErrorStats compare_outputs_half_quantized(const std::vector<float>& actual,
                                          const std::vector<float>& expected,
                                          const CSRMatrix& csr,
                                          const DenseMatrix& dense_b);

}  // namespace STCC
