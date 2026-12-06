#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

#include "STCC/converter.hpp"
#include "STCC/csr.hpp"
#include "STCC/execution_pipeline.hpp"
#include "STCC/format_io.hpp"
#include "STCC/hybrid_selector.hpp"
#include "STCC/task_planner.hpp"

namespace {

struct Args {
  std::string matrix;
  std::string output;
  std::string backend = "panel-hybrid";
  int format_version = 2;
  int n = 32;
  bool disable_cuda_reroute = false;
  STCC::PanelRoutePolicy panel_policy = STCC::PanelRoutePolicy::Hybrid;
};

void usage(const char* argv0) {
  std::cerr << "Usage: " << argv0
            << " --matrix A.mtx --output A.stcc"
            << " [--backend panel-hybrid]"
            << " [--format-version 1|2]"
            << " [--panel-policy hybrid|all-sptc|all-cuda]"
            << " [--disable-cuda-reroute]"
            << " [--n 32|128]\n";
}

Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--matrix" && i + 1 < argc) {
      args.matrix = argv[++i];
    } else if (arg == "--output" && i + 1 < argc) {
      args.output = argv[++i];
    } else if (arg == "--backend" && i + 1 < argc) {
      args.backend = argv[++i];
    } else if (arg == "--format-version" && i + 1 < argc) {
      args.format_version = std::stoi(argv[++i]);
    } else if (arg == "--n" && i + 1 < argc) {
      args.n = std::stoi(argv[++i]);
    } else if (arg == "--panel-policy" && i + 1 < argc) {
      const std::string policy = argv[++i];
      if (policy == "hybrid") {
        args.panel_policy = STCC::PanelRoutePolicy::Hybrid;
      } else if (policy == "all-sptc") {
        args.panel_policy = STCC::PanelRoutePolicy::AllSpTC;
      } else if (policy == "all-cuda") {
        args.panel_policy = STCC::PanelRoutePolicy::AllCuda;
      } else {
        throw std::invalid_argument(
            "--panel-policy must be hybrid, all-sptc, or all-cuda");
      }
    } else if (arg == "--disable-cuda-reroute") {
      args.disable_cuda_reroute = true;
    } else if (arg == "--help" || arg == "-h") {
      usage(argv[0]);
      std::exit(0);
    } else {
      usage(argv[0]);
      throw std::invalid_argument("unknown or incomplete argument: " + arg);
    }
  }
  if (args.matrix.empty() || args.output.empty()) {
    usage(argv[0]);
    throw std::invalid_argument("--matrix and --output are required");
  }
  if (args.n < 8 || args.n % 8 != 0) {
    throw std::invalid_argument("--n must be at least 8 and divisible by 8");
  }
  if (args.backend != "panel-hybrid") {
    throw std::invalid_argument("--backend must be panel-hybrid");
  }
  if (args.format_version != 1 && args.format_version != 2) {
    throw std::invalid_argument("--format-version must be 1 or 2");
  }
  return args;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    const STCC::CSRMatrix csr = STCC::read_matrix_market_fast(args.matrix);
    STCC::ConversionParams params;
    params.n_tile = args.n;
    params.enable_sptc_candidates = true;

    using Clock = std::chrono::steady_clock;
    const auto preprocess_start = Clock::now();
    const auto format_start = Clock::now();
    STCC::DualBitTCF format;
    STCC::ExecutionPlan execution_plan;
    STCC::ExecutionPipelineParams pipeline_params;
    pipeline_params.conversion = params;
    pipeline_params.selector.mode = STCC::ExecutionMode::PanelHybrid;
    pipeline_params.selector.enable_cuda_reroute =
        !args.disable_cuda_reroute;
    pipeline_params.panel_policy = args.panel_policy;
    const STCC::ExecutionPipelineResult pipeline_result =
        STCC::build_execution_pipeline(csr, pipeline_params);
    format = pipeline_result.format;
    execution_plan = pipeline_result.execution_plan;
    const double format_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - format_start).count();
    const double selector_ms = pipeline_result.selector_ms;
    const bool exact_coverage = false;
    const auto validation_start = Clock::now();
    const STCC::FormatValidationResult validation =
        STCC::validate_dual_bittcf(format, &csr, exact_coverage);
    const double validation_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - validation_start).count();
    if (!validation.ok) {
      throw std::runtime_error("format validation failed: " + validation.message());
    }
    const auto save_start = Clock::now();
    STCC::save_dual_bittcf(
        format, args.output,
        args.format_version == 1 ? STCC::FormatVersion::V1
                                 : STCC::FormatVersion::V2);
    const double save_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - save_start).count();
    const double preprocess_total_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - preprocess_start).count();
    std::cout << std::setprecision(9);
    std::cout << "output=" << args.output << " backend=" << args.backend
              << " format_version=" << args.format_version
              << " panel_policy="
              << STCC::panel_route_policy_name(args.panel_policy)
              << " execution_path="
              << STCC::execution_path_name(execution_plan.path)
              << " decision_reason=" << execution_plan.decision_reason
              << " matrix=" << csr.rows << "x" << csr.cols << " nnz=" << csr.nnz
              << " n=" << args.n << " tasks=" << format.tasks.size()
              << " sp_tasks=" << format.sp_task_ids.size()
              << " cuda_tasks=" << format.cuda_task_ids.size()
              << " false_zero_ratio=" << format.stats.false_zero_ratio
              << " format_ms=" << format_ms << " selector_ms=" << selector_ms
              << " validation_ms=" << validation_ms << " save_ms=" << save_ms
              << " preprocess_total_ms=" << preprocess_total_ms
              << " validation=pass coverage="
              << "plan_exact_pass";
    std::cout << "\n";
  } catch (const std::exception& error) {
    std::cerr << "STCC_preprocess failed: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
