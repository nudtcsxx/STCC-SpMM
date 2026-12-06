#include <iostream>
#include <string>
#include <vector>

#include "STCC/converter.hpp"
#include "STCC/cuda_fallback.hpp"
#include "STCC/spmm_cpu.hpp"
#include "STCC/sptc_kernel.hpp"

int main() {
  const STCC::CSRMatrix csr = STCC::make_toy_matrix("sptc");

  STCC::ConversionParams params;
  params.n_tile = 128;
  params.enable_sptc_candidates = true;
  params.theta_sptc = 0.0F;
  params.rho_false = 0.1F;

  const STCC::DualBitTCF format = STCC::convert_csr_to_dual_bittcf(csr, params);
  if (format.sp_task_ids.empty()) {
    std::cerr << "expected at least one SpTC candidate task\n";
    return 1;
  }
  bool saw_padded_tc = false;

  for (uint32_t task_id : format.sp_task_ids) {
    if (task_id >= format.tasks.size()) {
      std::cerr << "invalid SpTC task id " << task_id << "\n";
      return 1;
    }
    const STCC::TaskDesc& task = format.tasks[task_id];
    saw_padded_tc = saw_padded_tc || (task.flags & STCC::kTaskFlagPaddedTc) != 0U;
    if ((task.flags & STCC::kTaskFlagSptcLayout) == 0) {
      std::cerr << "SpTC task is missing layout flag: " << task_id << "\n";
      return 1;
    }

    if ((task.flags & STCC::kTaskFlagPaddedTc) == 0U) {
      std::string message;
      if (!STCC::validate_sptc_task_layout(format, task, &message)) {
        std::cerr << "SpTC task layout validation failed for task " << task_id << ": "
                  << message << "\n";
        return 1;
      }

      const uint32_t group_count = STCC::sptc_group_count_for_task(task);
      for (uint32_t group = 0; group < group_count; ++group) {
        const STCC::SpTCGroupMeta meta =
            STCC::decode_sptc_group_metadata(format.sp_metadata[task.meta_offset + group]);
        int selected_real = 0;
        if ((meta.real_mask & static_cast<uint8_t>(1U << meta.pos0)) != 0) {
          ++selected_real;
        }
        if ((meta.real_mask & static_cast<uint8_t>(1U << meta.pos1)) != 0) {
          ++selected_real;
        }
        if (selected_real > 2) {
          std::cerr << "metadata selected more than two real values\n";
          return 1;
        }
      }
    }
  }

  if (!saw_padded_tc) {
    std::cerr << "expected MP-style padded TC tasks\n";
    return 1;
  }

  if (!format.sp_metadata.empty() && format.sp_values.size() != format.sp_metadata.size() * 2U) {
    std::cerr << "expected two compact A values per SpTC metadata group\n";
    return 1;
  }

  const STCC::DenseMatrix dense_b = STCC::make_deterministic_dense(csr.cols, 128);
  const std::vector<float> sptc_output =
      STCC::execute_sptc_tasks_cpu_emulation(format, dense_b, csr.rows);
  const std::vector<float> expected = STCC::reference_spmm(csr, dense_b);

  const STCC::ErrorStats error = STCC::compare_outputs(sptc_output, expected);
  if (error.max_abs > 1.0e-5F) {
    std::cerr << "SpTC layout CPU emulation mismatch: max_abs=" << error.max_abs
              << " max_rel=" << error.max_rel << "\n";
    return 1;
  }

  std::vector<float> cuda_emulation;
  const STCC::CudaRunResult cuda_result =
      STCC::run_sptc_layout_cuda_emulation(format, dense_b, csr.rows, &cuda_emulation);
  if (cuda_result.available) {
    if (!cuda_result.ok) {
      std::cerr << "SpTC layout CUDA emulation failed: " << cuda_result.message << "\n";
      return 1;
    }
    const STCC::ErrorStats cuda_error = STCC::compare_outputs(cuda_emulation, expected);
    if (cuda_error.max_abs > 1.0e-5F) {
      std::cerr << "SpTC layout CUDA emulation mismatch: max_abs=" << cuda_error.max_abs
                << " max_rel=" << cuda_error.max_rel << "\n";
      return 1;
    }
  }

  for (const int hybrid_n : {32, 128}) {
    STCC::ConversionParams hybrid_params;
    hybrid_params.n_tile = hybrid_n;
    hybrid_params.enable_sptc_candidates = true;
    hybrid_params.theta_sptc = 0.0F;
    hybrid_params.rho_false = 0.1F;
    const STCC::DualBitTCF hybrid_format = STCC::convert_csr_to_dual_bittcf(csr, hybrid_params);
    const STCC::DenseMatrix hybrid_b = STCC::make_deterministic_dense(csr.cols, hybrid_n);
    std::vector<float> hybrid_output;
    const STCC::CudaRunResult hybrid_result =
        STCC::run_hybrid_sptc_mma_ptx_cuda(hybrid_format, hybrid_b, csr.rows, &hybrid_output);
    if (hybrid_result.available) {
      if (!hybrid_result.ok) {
        std::cerr << "Hybrid SpTC mma.sp.sync PTX/CUDA failed for N=" << hybrid_n << ": "
                  << hybrid_result.message << "\n";
        return 1;
      }
      const std::vector<float> hybrid_reference =
          STCC::reference_spmm_half_inputs(csr, hybrid_b);
      const STCC::ErrorStats hybrid_error =
          STCC::compare_outputs(hybrid_output, hybrid_reference);
      if (hybrid_error.max_abs > 1.0e-2F) {
        std::cerr << "Hybrid SpTC mma.sp.sync PTX/CUDA mismatch for N=" << hybrid_n
                  << ": max_abs=" << hybrid_error.max_abs
                  << " max_rel=" << hybrid_error.max_rel << "\n";
        return 1;
      }
    }
  }

  const STCC::CSRMatrix ptx_csr = STCC::make_toy_matrix("sptc");
  for (const int n_tile : {8, 32, 128}) {
    STCC::ConversionParams ptx_params;
    ptx_params.n_tile = n_tile;
    ptx_params.short_row_threshold = 32;
    ptx_params.short_rows_per_task = 16;
    ptx_params.enable_sptc_candidates = true;
    ptx_params.theta_sptc = 0.0F;
    ptx_params.rho_false = 0.1F;
    const STCC::DualBitTCF ptx_format = STCC::convert_csr_to_dual_bittcf(ptx_csr, ptx_params);
    const STCC::DenseMatrix ptx_b = STCC::make_deterministic_dense(ptx_csr.cols, n_tile);
    std::vector<float> ptx_output;
    const STCC::CudaRunResult ptx_result =
        STCC::run_sptc_mma_ptx(ptx_format, ptx_b, ptx_csr.rows, &ptx_output);
    if (ptx_result.available) {
      if (!ptx_result.ok) {
        std::cerr << "SpTC mma.sp.sync PTX tiled failed for N=" << n_tile << ": "
                  << ptx_result.message << "\n";
        return 1;
      }
      const std::vector<float> ptx_reference =
          STCC::reference_spmm_half_inputs(ptx_csr, ptx_b);
      const STCC::ErrorStats ptx_error = STCC::compare_outputs(ptx_output, ptx_reference);
      if (ptx_error.max_abs > 1.0e-2F) {
        std::cerr << "SpTC mma.sp.sync PTX tiled mismatch for N=" << n_tile
                  << ": max_abs=" << ptx_error.max_abs << " max_rel=" << ptx_error.max_rel
                  << "\n";
        return 1;
      }
    }
  }

  return 0;
}
