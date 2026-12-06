#include <chrono>
#include <array>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "STCC/csr.hpp"
#include "STCC/cuda_fallback.hpp"
#include "STCC/execution_pipeline.hpp"
#include "STCC/spmm_cpu.hpp"

namespace {

struct Args {
  std::string matrix;
  std::string csv;
  std::string mode = "panel-hybrid";
  int n = 32;
  int repeat = 20;
  int warmup = 5;
};

void usage(const char* program) {
  std::cerr << "Usage: " << program
            << " --matrix A.mtx [--n 32|128] [--repeat 20] [--warmup 5]"
            << " [--mode panel-hybrid] [--csv result.csv]\n";
}

Args parse_args(int argc, char** argv) {
  Args args;
  for (int index = 1; index < argc; ++index) {
    const std::string arg = argv[index];
    if (arg == "--matrix" && index + 1 < argc) {
      args.matrix = argv[++index];
    } else if (arg == "--csv" && index + 1 < argc) {
      args.csv = argv[++index];
    } else if (arg == "--mode" && index + 1 < argc) {
      args.mode = argv[++index];
    } else if (arg == "--n" && index + 1 < argc) {
      args.n = std::stoi(argv[++index]);
    } else if (arg == "--repeat" && index + 1 < argc) {
      args.repeat = std::stoi(argv[++index]);
    } else if (arg == "--warmup" && index + 1 < argc) {
      args.warmup = std::stoi(argv[++index]);
    } else if (arg == "--help" || arg == "-h") {
      usage(argv[0]);
      std::exit(0);
    } else {
      usage(argv[0]);
      throw std::invalid_argument("unknown or incomplete argument: " + arg);
    }
  }
  if (args.matrix.empty() || args.repeat <= 0 || args.warmup < 0 || args.n < 8 ||
      args.n % 8 != 0) {
    throw std::invalid_argument("invalid oracle arguments");
  }
  if (args.mode != "panel-hybrid") {
    throw std::invalid_argument("invalid oracle mode");
  }
  return args;
}

STCC::ExecutionMode selector_mode(const std::string&) {
  return STCC::ExecutionMode::PanelHybrid;
}

STCC::CudaRunResult run_format(const STCC::DualBitTCF& format,
                               const STCC::DenseMatrix& dense,
                               std::vector<float>* output, int repeat,
                               int warmup) {
  switch (format.execution_path) {
    case STCC::ExecutionPath::PureCuda: {
      STCC::CudaFallbackOptions options;
      options.use_warp_tiled = true;
      options.use_row_n32_warp = dense.cols == 32;
      options.use_row_n128_shared = dense.cols == 128;
      return STCC::run_cuda_fallback(format, dense, format.stats.rows, output,
                                     options, repeat, warmup);
    }
    case STCC::ExecutionPath::PureSpTC:
      return STCC::run_sptc_mma_ptx(format, dense, format.stats.rows, output,
                                    repeat, warmup);
    case STCC::ExecutionPath::Mixed:
      return STCC::run_hybrid_sptc_mma_ptx_cuda(
          format, dense, format.stats.rows, output, repeat, warmup);
  }
  throw std::logic_error("unknown execution path");
}

std::string csv_text(const std::string& value) {
  if (value.find_first_of(",\"\r\n") == std::string::npos) {
    return value;
  }
  std::string escaped = "\"";
  for (const char ch : value) {
    if (ch == '\"') escaped.push_back('\"');
    escaped.push_back(ch);
  }
  escaped.push_back('\"');
  return escaped;
}

template <size_t Size>
void write_csv_row(std::ostream& out,
                   const std::array<std::string, Size>& fields) {
  for (size_t index = 0; index < fields.size(); ++index) {
    if (index != 0) out << ',';
    out << csv_text(fields[index]);
  }
  out << '\n';
}

void write_header(std::ostream& out) {
  out << "matrix,N,requested_mode,execution_path,rows,cols,nnz,"
         "planner_fingerprint,decision_reason,sp_tasks,cuda_tasks,"
         "sp_work,cuda_work,false_zero_ratio,layout_bytes,preprocess_ms,"
         "profile_ms,task_plan_ms,selector_ms,data_layout_generation_ms,"
         "validation_ms,confidence,fallback_used,fallback_reason,"
         "predicted_cuda_cost,predicted_sptc_cost,predicted_mixed_cost,"
         "kernel_ms,implementation_max_abs,implementation_max_allowed_abs,"
         "implementation_correctness,fp32_max_abs,fp32_max_rel,"
         "fp32_max_allowed_abs,fp32_correctness,"
         "availability,correctness,failure\n";
}

void run_one(const STCC::CSRMatrix& csr, const STCC::DenseMatrix& dense,
             const std::vector<float>& expected, const Args& args,
             const std::string& mode, std::ostream& out) {
  using Clock = std::chrono::steady_clock;
  try {
    STCC::ExecutionPipelineParams params;
    params.conversion.n_tile = args.n;
    params.selector.mode = selector_mode(mode);
    const auto start = Clock::now();
    const STCC::ExecutionPipelineResult pipeline =
        STCC::build_execution_pipeline(csr, params);
    const double preprocess_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();

    uint64_t sp_work = 0;
    uint64_t cuda_work = 0;
    for (const STCC::TaskDesc& task : pipeline.format.tasks) {
      if (task.path_type == static_cast<uint8_t>(STCC::PathType::SpTC)) {
        sp_work += task.nnz_count;
      } else {
        cuda_work += task.nnz_count;
      }
    }
    std::vector<float> output;
    const STCC::CudaRunResult run =
        run_format(pipeline.format, dense, &output, args.repeat, args.warmup);
    STCC::ErrorStats implementation_error;
    STCC::ErrorStats fp32_error;
    std::string correctness = "not_run";
    if (run.available && run.ok) {
      const std::vector<float> format_expected =
          STCC::reference_hybrid_spmm(pipeline.format, dense, csr.rows);
      implementation_error =
          STCC::compare_outputs(output, format_expected, csr, dense);
      fp32_error = pipeline.execution_plan.path == STCC::ExecutionPath::PureCuda
                         ? STCC::compare_outputs(output, expected, csr, dense)
                         : STCC::compare_outputs_half_quantized(output, expected,
                                                                csr, dense);
      correctness = implementation_error.within_tolerance &&
                            fp32_error.within_tolerance
                        ? "pass"
                        : "fail";
    }
    out << csv_text(csr.name) << "," << args.n << "," << csv_text(mode) << ","
        << csv_text(STCC::execution_path_name(pipeline.execution_plan.path)) << ","
        << csr.rows << "," << csr.cols << "," << csr.nnz << ","
        << pipeline.task_plan.planner_fingerprint << ","
        << csv_text(pipeline.execution_plan.decision_reason) << ","
        << pipeline.format.sp_task_ids.size() << ","
        << pipeline.format.cuda_task_ids.size() << "," << sp_work << ","
        << cuda_work << "," << pipeline.format.stats.false_zero_ratio << ","
        << pipeline.format.stats.metadata_bytes << "," << preprocess_ms << ","
        << pipeline.profile_ms << "," << pipeline.task_plan_ms << ","
        << pipeline.selector_ms << ","
        << pipeline.data_layout_generation_ms << ","
        << pipeline.validation_ms << ","
        << pipeline.execution_plan.confidence << ","
        << "0,,"
        << pipeline.execution_plan.predicted_cuda_ms << ","
        << pipeline.execution_plan.predicted_sptc_ms << ","
        << pipeline.execution_plan.predicted_mixed_ms << ","
        << run.elapsed_ms << "," << implementation_error.max_abs << ","
        << implementation_error.max_allowed_abs << ","
        << (implementation_error.within_tolerance ? "pass" : "fail") << ","
        << fp32_error.max_abs << "," << fp32_error.max_rel << ","
        << fp32_error.max_allowed_abs << ","
        << (fp32_error.within_tolerance ? "pass" : "fail")
        << "," << (run.available ? "available" : "unavailable") << ","
        << correctness << "," << csv_text(run.ok ? "" : run.message) << "\n";
  } catch (const std::exception& error) {
    const std::array<std::string, 38> fields = {
        csr.name,
        std::to_string(args.n),
        mode,
        "unavailable",
        std::to_string(csr.rows),
        std::to_string(csr.cols),
        std::to_string(csr.nnz),
        "0",  // planner_fingerprint
        "",   // decision_reason
        "0",  // sp_tasks
        "0",  // cuda_tasks
        "0",  // sp_work
        "0",  // cuda_work
        "0",  // false_zero_ratio
        "0",  // layout_bytes
        "0",  // preprocess_ms
        "0",  // profile_ms
        "0",  // task_plan_ms
        "0",  // selector_ms
        "0",  // data_layout_generation_ms
        "0",  // validation_ms
        "0",  // confidence
        "0",  // fallback_used
        "",   // fallback_reason
        "0",  // predicted_cuda_cost
        "0",  // predicted_sptc_cost
        "0",  // predicted_mixed_cost
        "0",  // kernel_ms
        "0",  // implementation_max_abs
        "0",  // implementation_max_allowed_abs
        "not_run",
        "0",  // fp32_max_abs
        "0",  // fp32_max_rel
        "0",  // fp32_max_allowed_abs
        "not_run",
        "unavailable",
        "not_run",
        error.what(),
    };
    write_csv_row(out, fields);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    const STCC::CSRMatrix csr = STCC::read_matrix_market_fast(args.matrix);
    const STCC::DenseMatrix dense =
        STCC::make_deterministic_dense(csr.cols, args.n);
    const std::vector<float> expected = STCC::reference_spmm(csr, dense);
    std::ofstream file;
    std::ostream* out = &std::cout;
    if (!args.csv.empty()) {
      file.open(args.csv);
      if (!file) {
        throw std::runtime_error("failed to open oracle CSV: " + args.csv);
      }
      out = &file;
    }
    *out << std::setprecision(9);
    write_header(*out);
    run_one(csr, dense, expected, args, args.mode, *out);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "pipeline_oracle failed: " << error.what() << "\n";
    return 1;
  }
}
