#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "STCC/converter.hpp"
#include "STCC/hybrid_selector.hpp"
#include "STCC/spmm_cpu.hpp"

int main() {
  const std::string kinds[] = {"matching", "balance"};
  for (const std::string& kind : kinds) {
    const STCC::CSRMatrix csr = STCC::make_toy_matrix(kind);
    STCC::ConversionParams params;
    params.n_tile = 128;
    params.enable_sptc_candidates = true;
    params.build_hybrid = true;
    params.theta_sptc = 0.0F;
    params.rho_false = 0.75F;

    STCC::DualBitTCF format;
    try {
      format = STCC::convert_csr_to_dual_bittcf(csr, params);
      format = STCC::apply_hybrid_selector(std::move(format), STCC::SelectorParams{}, 128);
    } catch (const std::exception& error) {
      std::cerr << "pipeline regression conversion failed for " << kind << ": "
                << error.what() << "\n";
      return 1;
    }

    if (format.tasks.empty()) {
      std::cerr << "pipeline regression produced no tasks for " << kind << "\n";
      return 1;
    }

    const STCC::DenseMatrix dense_b = STCC::make_deterministic_dense(csr.cols, 128);
    const std::vector<float> cuda_tasks =
        STCC::execute_tasks_cpu(format, dense_b, csr.rows);
    const std::vector<float> sptc_tasks =
        STCC::execute_sptc_tasks_cpu_emulation(format, dense_b, csr.rows);
    const size_t expected = static_cast<size_t>(csr.rows) * 128U;
    if (cuda_tasks.size() != expected || sptc_tasks.size() != expected) {
      std::cerr << "pipeline regression output shape mismatch for " << kind << "\n";
      return 1;
    }
  }
  return 0;
}
