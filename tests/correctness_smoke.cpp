#include <iostream>
#include <string>

#include "STCC/converter.hpp"
#include "STCC/cuda_fallback.hpp"
#include "STCC/spmm_cpu.hpp"

int main() {
  const std::string kinds[] = {"irregular", "regular", "powerlaw"};
  const int ns[] = {32, 128};

  for (const std::string& kind : kinds) {
    const STCC::CSRMatrix csr = STCC::make_toy_matrix(kind);
    for (int n : ns) {
      const STCC::DenseMatrix dense_b = STCC::make_deterministic_dense(csr.cols, n);
      STCC::ConversionParams params;
      params.n_tile = n;
      params.heavy_row_threshold = 4;
      params.heavy_segment_nnz = 3;
      const STCC::DualBitTCF format = STCC::convert_csr_to_dual_bittcf(csr, params);
      const std::vector<float> reference = STCC::reference_spmm(csr, dense_b);
      const std::vector<float> task_output = STCC::execute_tasks_cpu(format, dense_b, csr.rows);
      const STCC::ErrorStats error = STCC::compare_outputs(task_output, reference);
      if (error.max_abs > 1.0e-5F) {
        std::cerr << "CPU task smoke failed for " << kind << " N=" << n
                  << " max_abs=" << error.max_abs << " max_rel=" << error.max_rel << "\n";
        return 1;
      }

      std::vector<float> cuda_output;
      const STCC::CudaRunResult cuda_result =
          STCC::run_cuda_fallback(format, dense_b, csr.rows, &cuda_output);
      if (cuda_result.available) {
        if (!cuda_result.ok) {
          std::cerr << "CUDA fallback smoke failed to run for " << kind << " N=" << n
                    << ": " << cuda_result.message << "\n";
          return 1;
        }
        const STCC::ErrorStats cuda_error = STCC::compare_outputs(cuda_output, reference);
        if (cuda_error.max_abs > 1.0e-5F) {
          std::cerr << "CUDA fallback smoke mismatch for " << kind << " N=" << n
                    << " max_abs=" << cuda_error.max_abs
                    << " max_rel=" << cuda_error.max_rel << "\n";
          return 1;
        }
      }

      STCC::CudaFallbackOptions warp_tiled;
      warp_tiled.use_warp_tiled = true;
      std::vector<float> warp_tiled_output;
      const STCC::CudaRunResult warp_tiled_result =
          STCC::run_cuda_fallback(format, dense_b, csr.rows, &warp_tiled_output, warp_tiled);
      if (warp_tiled_result.available) {
        if (!warp_tiled_result.ok) {
          std::cerr << "CUDA warp-tiled fallback smoke failed to run for " << kind << " N=" << n
                    << ": " << warp_tiled_result.message << "\n";
          return 1;
        }
        const STCC::ErrorStats warp_tiled_error =
            STCC::compare_outputs(warp_tiled_output, reference);
        if (warp_tiled_error.max_abs > 1.0e-5F) {
          std::cerr << "CUDA warp-tiled fallback mismatch for " << kind << " N=" << n
                    << " max_abs=" << warp_tiled_error.max_abs
                    << " max_rel=" << warp_tiled_error.max_rel << "\n";
          return 1;
        }
      }

      STCC::CudaFallbackOptions two_stage;
      two_stage.use_two_stage_reduction = true;
      std::vector<float> two_stage_output;
      const STCC::CudaRunResult two_stage_result =
          STCC::run_cuda_fallback(format, dense_b, csr.rows, &two_stage_output, two_stage);
      if (two_stage_result.available) {
        if (!two_stage_result.ok) {
          std::cerr << "CUDA two-stage fallback smoke failed to run for " << kind << " N=" << n
                    << ": " << two_stage_result.message << "\n";
          return 1;
        }
        const STCC::ErrorStats two_stage_error =
            STCC::compare_outputs(two_stage_output, reference);
        if (two_stage_error.max_abs > 1.0e-5F) {
          std::cerr << "CUDA two-stage fallback mismatch for " << kind << " N=" << n
                    << " max_abs=" << two_stage_error.max_abs
                    << " max_rel=" << two_stage_error.max_rel << "\n";
          return 1;
        }
      }
    }
  }

  return 0;
}
