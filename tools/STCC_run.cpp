#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "STCC/csr.hpp"
#include "STCC/cuda_fallback.hpp"
#include "STCC/format_io.hpp"
#include "STCC/spmm_cpu.hpp"

namespace {

struct Args {
  std::string format;
  std::string csv;
  int n = 0;
  int repeat = 50;
  bool skip_correctness = false;
};

void usage(const char* argv0) {
  std::cerr << "Usage: " << argv0
            << " --format A.stcc [--n 32|128] [--repeat 50] [--csv result.csv]\n";
}

Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--format" && i + 1 < argc) {
      args.format = argv[++i];
    } else if (arg == "--n" && i + 1 < argc) {
      args.n = std::stoi(argv[++i]);
    } else if (arg == "--repeat" && i + 1 < argc) {
      args.repeat = std::stoi(argv[++i]);
    } else if (arg == "--skip-correctness") {
      args.skip_correctness = true;
    } else if (arg == "--csv" && i + 1 < argc) {
      args.csv = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      usage(argv[0]);
      std::exit(0);
    } else {
      usage(argv[0]);
      throw std::invalid_argument("unknown or incomplete argument: " + arg);
    }
  }
  if (args.format.empty() || args.repeat < 1) {
    usage(argv[0]);
    throw std::invalid_argument("--format is required and --repeat must be positive");
  }
  if (args.n != 0 && (args.n < 8 || args.n % 8 != 0)) {
    throw std::invalid_argument("--n must be at least 8 and divisible by 8");
  }
  return args;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    const STCC::DualBitTCF format = STCC::load_dual_bittcf(args.format);
    if (args.n != 0 && args.n != format.n_tile) {
      throw std::invalid_argument("--n does not match the N stored in the preprocessed format (" +
                                  std::to_string(format.n_tile) + ")");
    }
    const STCC::DenseMatrix dense_b =
        STCC::make_deterministic_dense(format.stats.cols, format.n_tile);
    std::vector<float> expected;
    if (!args.skip_correctness) {
      expected = STCC::reference_hybrid_spmm(format, dense_b, format.stats.rows);
    }
    std::vector<float> output;
    STCC::CudaRunResult run;
    constexpr int kBenchmarkWarmup = 100;
    switch (format.execution_path) {
      case STCC::ExecutionPath::PureCuda: {
        STCC::CudaFallbackOptions options;
        options.use_warp_tiled = true;
        options.use_row_n32_warp = format.n_tile == 32;
        options.use_row_n128_shared = format.n_tile == 128;
        run = STCC::run_cuda_fallback(format, dense_b, format.stats.rows,
                                      &output, options, args.repeat,
                                      kBenchmarkWarmup);
        break;
      }
      case STCC::ExecutionPath::PureSpTC:
        run = STCC::run_sptc_mma_ptx(format, dense_b, format.stats.rows,
                                     &output, args.repeat, kBenchmarkWarmup);
        break;
      case STCC::ExecutionPath::Mixed:
        run = STCC::run_hybrid_sptc_mma_ptx_cuda(
            format, dense_b, format.stats.rows, &output, args.repeat,
            kBenchmarkWarmup);
        break;
    }
    if (!run.available || !run.ok) {
      throw std::runtime_error(run.message);
    }
    const STCC::ErrorStats error = args.skip_correctness
                                       ? STCC::ErrorStats{}
                                       : STCC::compare_outputs(output, expected);

    std::ostream* out = &std::cout;
    std::ofstream csv;
    if (!args.csv.empty()) {
      csv.open(args.csv);
      if (!csv) {
        throw std::runtime_error("failed to open CSV output: " + args.csv);
      }
      out = &csv;
    }
    *out << "format,source,N,execution_path,rows,cols,nnz,sp_tasks,cuda_tasks,kernel_time_ms,"
            "correctness_max_abs,correctness_max_rel,correctness_status\n";
    *out << args.format << "," << format.source_name << "," << format.n_tile << ","
         << STCC::execution_path_name(format.execution_path) << ","
         << format.stats.rows << "," << format.stats.cols << "," << format.stats.nnz << ","
         << format.sp_task_ids.size() << "," << format.cuda_task_ids.size() << ","
         << run.elapsed_ms << "," << error.max_abs << "," << error.max_rel << ","
         << (args.skip_correctness ? "skipped"
                                   : (error.within_tolerance ? "pass" : "fail"))
         << "\n";
    return args.skip_correctness || error.within_tolerance ? 0 : 2;
  } catch (const std::exception& error) {
    std::cerr << "STCC_run failed: " << error.what() << "\n";
    return 1;
  }
}
