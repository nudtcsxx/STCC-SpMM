#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "STCC/cuda_fallback.hpp"
#include "STCC/format_io.hpp"
#include "STCC/spmm_cpu.hpp"

int main(int argc, char** argv) {
  try {
    if (argc != 4) {
      throw std::invalid_argument("usage: STCC_batch_run INPUT.tsv OUTPUT.csv REPEAT");
    }
    const int repeat = std::stoi(argv[3]);
    if (repeat < 1) throw std::invalid_argument("REPEAT must be positive");
    std::ifstream input(argv[1]);
    std::ofstream output_csv(argv[2]);
    if (!input || !output_csv) throw std::runtime_error("failed to open input or output");
    output_csv << "matrix_name,N,previous_status,kernel_time_ms,status,message\n";
    std::string line;
    size_t ordinal = 0;
    while (std::getline(input, line)) {
      std::istringstream fields(line);
      std::string name, n_text, previous_status, format_path;
      if (!std::getline(fields, name, '\t') || !std::getline(fields, n_text, '\t') ||
          !std::getline(fields, previous_status, '\t') ||
          !std::getline(fields, format_path) || format_path.empty()) {
        throw std::runtime_error("invalid input line: " + line);
      }
      const STCC::DualBitTCF format = STCC::load_dual_bittcf(format_path);
      const STCC::DenseMatrix dense_b =
          STCC::make_deterministic_dense(format.stats.cols, format.n_tile);
      std::vector<float> computed;
      STCC::CudaRunResult run;
      if (format.execution_path == STCC::ExecutionPath::PureSpTC) {
        run = STCC::run_sptc_mma_ptx(
            format, dense_b, format.stats.rows, &computed, repeat, 100);
      } else if (format.execution_path == STCC::ExecutionPath::Mixed) {
        run = STCC::run_hybrid_sptc_mma_ptx_cuda(
            format, dense_b, format.stats.rows, &computed, repeat, 100);
      } else {
        STCC::CudaFallbackOptions options;
        options.use_warp_tiled = true;
        options.use_row_n32_warp = format.n_tile == 32;
        options.use_row_n128_shared = format.n_tile == 128;
        run = STCC::run_cuda_fallback(
            format, dense_b, format.stats.rows, &computed, options, repeat, 100);
      }
      output_csv << name << ',' << n_text << ',' << previous_status << ','
                 << run.elapsed_ms << ',' << (run.available && run.ok ? "pass" : "error")
                 << ",\"" << run.message << "\"\n";
      output_csv.flush();
      std::cout << "BATCH_PROGRESS ordinal=" << ++ordinal << " matrix=" << name
                << " N=" << n_text << " kernel_ms=" << run.elapsed_ms << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "STCC_batch_run failed: " << error.what() << '\n';
    return 1;
  }
}
