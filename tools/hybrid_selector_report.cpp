#include <fstream>
#include <iostream>
#include <string>

#include "STCC/converter.hpp"
#include "STCC/hybrid_selector.hpp"
#include "STCC/spmm_cpu.hpp"
#include "STCC/sptc_kernel.hpp"

namespace {

struct Args {
  std::string matrix;
  std::string toy = "matching";
  std::string out_dir = "results";
  int n = 128;
};

void usage(const char* argv0) {
  std::cerr << "Usage: " << argv0
            << " [--matrix path.mtx] [--toy irregular|regular|powerlaw|matching|balance]"
            << " [--n 128] [--out-dir results]\n";
}

Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--matrix" && i + 1 < argc) {
      args.matrix = argv[++i];
    } else if (arg == "--toy" && i + 1 < argc) {
      args.toy = argv[++i];
    } else if (arg == "--n" && i + 1 < argc) {
      args.n = std::stoi(argv[++i]);
    } else if (arg == "--out-dir" && i + 1 < argc) {
      args.out_dir = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      usage(argv[0]);
      std::exit(0);
    } else {
      usage(argv[0]);
      throw std::runtime_error("unknown argument: " + arg);
    }
  }
  return args;
}

void write_mode(std::ofstream& out, const STCC::CSRMatrix& csr, int n,
                STCC::ExecutionMode mode) {
  STCC::ConversionParams conversion;
  conversion.n_tile = n;
  conversion.enable_sptc_candidates = true;
  conversion.build_hybrid = true;
  conversion.theta_sptc = 0.0F;
  conversion.rho_false = 0.75F;
  STCC::DualBitTCF format = STCC::convert_csr_to_dual_bittcf(csr, conversion);

  STCC::SelectorParams selector;
  selector.mode = mode;
  format = STCC::apply_hybrid_selector(format, selector, n);
  STCC::mark_sptc_tasks_for_cuda_fallback(&format);

  const double task_count = static_cast<double>(std::max<uint32_t>(1, format.stats.task_count));
  out << csr.name << "," << n << "," << STCC::execution_mode_name(mode) << ","
      << format.stats.sp_task_count << "," << format.stats.cuda_task_count << ","
      << format.stats.hybrid_task_count << ","
      << static_cast<double>(format.stats.sp_task_count) / task_count << ","
      << static_cast<double>(format.stats.cuda_task_count) / task_count << ","
      << format.stats.false_zero_ratio << ","
      << STCC::query_sptc_kernel_status().message << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    const STCC::CSRMatrix csr =
        args.matrix.empty() ? STCC::make_toy_matrix(args.toy) : STCC::read_matrix_market(args.matrix);
    std::ofstream out(args.out_dir + "/hybrid_vs_single_path.csv");
    out << "matrix,N,mode,sp_task_count,cuda_task_count,hybrid_task_count,sp_task_ratio,"
           "cuda_task_ratio,false_zero_ratio,sptc_status\n";
    write_mode(out, csr, args.n, STCC::ExecutionMode::PanelHybrid);
    std::cout << "wrote hybrid selector report to " << args.out_dir << "\n";
  } catch (const std::exception& error) {
    std::cerr << "hybrid_selector_report failed: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
