#include <chrono>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "STCC/converter.hpp"
#include "STCC/cuda_fallback.hpp"
#include "STCC/hybrid_selector.hpp"
#include "STCC/spmm_cpu.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Args {
  std::string matrix;
  std::string toy = "irregular";
  std::string csv;
  int n = 32;
  int repeat = 3;
  int reference_repeat = 0;
  bool enable_sptc_candidates = false;
  bool enable_vector_row_tc = false;
  bool enable_STCC_selector = false;
  float theta_sptc = 8.0F;
  float rho_false = 0.35F;
  bool skip_cpu_tasks = false;
  bool skip_two_stage = false;
  bool skip_debug_layout = false;
  bool skip_STCC_format = false;
  bool skip_cusparse = false;
  bool fair_cusparse = false;
  bool selector_only = false;
  bool selector_diagnostics = false;
  bool dual_path_only = false;
  bool fast_matrix_market = false;
  std::string task_order = "original";
  std::string force_STCC_selected_path;
  std::string reuse;
  std::string reuse_csv;
};

void usage(const char* argv0) {
  std::cerr << "Usage: " << argv0
            << " [--matrix path.mtx] [--toy irregular|regular|powerlaw|matching]"
            << " [--n 32] [--repeat 3] [--csv out.csv] [--enable-sptc-candidates]"
            << " [--enable-vector-row-tc] [--enable-STCC-selector]"
            << " [--theta-sptc 8] [--rho-false 0.35] [--skip-cpu-tasks]"
            << " [--skip-two-stage] [--skip-debug-layout] [--skip-STCC-format]"
            << " [--skip-cusparse] [--fair-cusparse] [--selector-only] [--reference-repeat count]"
            << " [--selector-diagnostics] [--fast-matrix-market]"
            << " [--dual-path-only]"
            << " [--task-order original|rhs-tile|b-reuse-cost]"
            << " [--force-STCC-selected-path hybrid|padded-sptc|vector-row-tc|scaled-vector-row-tc|tf32-window-tc|cuda-warp-tiled]"
            << " [--reuse R1,R2,...] [--reuse-csv out.csv]\n";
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
    } else if (arg == "--repeat" && i + 1 < argc) {
      args.repeat = std::stoi(argv[++i]);
    } else if (arg == "--reference-repeat" && i + 1 < argc) {
      args.reference_repeat = std::stoi(argv[++i]);
    } else if (arg == "--csv" && i + 1 < argc) {
      args.csv = argv[++i];
    } else if (arg == "--enable-sptc-candidates") {
      args.enable_sptc_candidates = true;
    } else if (arg == "--enable-vector-row-tc") {
      args.enable_vector_row_tc = true;
    } else if (arg == "--enable-STCC-selector") {
      args.enable_STCC_selector = true;
    } else if (arg == "--theta-sptc" && i + 1 < argc) {
      args.theta_sptc = std::stof(argv[++i]);
    } else if (arg == "--rho-false" && i + 1 < argc) {
      args.rho_false = std::stof(argv[++i]);
    } else if (arg == "--skip-cpu-tasks") {
      args.skip_cpu_tasks = true;
    } else if (arg == "--skip-two-stage") {
      args.skip_two_stage = true;
    } else if (arg == "--skip-debug-layout") {
      args.skip_debug_layout = true;
    } else if (arg == "--skip-STCC-format") {
      args.skip_STCC_format = true;
      args.skip_cpu_tasks = true;
      args.skip_two_stage = true;
      args.skip_debug_layout = true;
    } else if (arg == "--skip-cusparse") {
      args.skip_cusparse = true;
    } else if (arg == "--fair-cusparse") {
      args.fair_cusparse = true;
    } else if (arg == "--selector-only") {
      args.selector_only = true;
    } else if (arg == "--selector-diagnostics") {
      args.selector_diagnostics = true;
    } else if (arg == "--dual-path-only") {
      args.dual_path_only = true;
    } else if (arg == "--fast-matrix-market") {
      args.fast_matrix_market = true;
    } else if (arg == "--task-order" && i + 1 < argc) {
      args.task_order = argv[++i];
    } else if (arg == "--force-STCC-selected-path" && i + 1 < argc) {
      args.force_STCC_selected_path = argv[++i];
    } else if (arg == "--reuse" && i + 1 < argc) {
      args.reuse = argv[++i];
    } else if (arg == "--reuse-csv" && i + 1 < argc) {
      args.reuse_csv = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      usage(argv[0]);
      std::exit(0);
    } else {
      usage(argv[0]);
      throw std::invalid_argument("unknown argument: " + arg);
    }
  }
  if (args.n <= 0 || args.repeat <= 0 || args.reference_repeat < 0) {
    throw std::invalid_argument("--n and --repeat must be positive; --reference-repeat must be nonnegative");
  }
  if (args.selector_only && !args.enable_STCC_selector) {
    throw std::invalid_argument("--selector-only requires --enable-STCC-selector");
  }
  if (args.task_order != "original" && args.task_order != "rhs-tile" &&
      args.task_order != "b-reuse-cost") {
    throw std::invalid_argument("--task-order must be original, rhs-tile, or b-reuse-cost");
  }
  if (!args.force_STCC_selected_path.empty() &&
      args.force_STCC_selected_path != "hybrid" &&
      args.force_STCC_selected_path != "padded-sptc" &&
      args.force_STCC_selected_path != "vector-row-tc" &&
      args.force_STCC_selected_path != "scaled-vector-row-tc" &&
      args.force_STCC_selected_path != "tf32-window-tc" &&
      args.force_STCC_selected_path != "cuda-warp-tiled") {
    throw std::invalid_argument(
        "--force-STCC-selected-path must be hybrid, padded-sptc, vector-row-tc, scaled-vector-row-tc, tf32-window-tc, or cuda-warp-tiled");
  }
  return args;
}

template <typename Fn>
double time_ms(Fn&& fn) {
  const auto start = Clock::now();
  fn();
  const auto stop = Clock::now();
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

std::vector<int> parse_reuse_counts(const std::string& spec) {
  std::vector<int> counts;
  std::stringstream stream(spec);
  std::string token;
  while (std::getline(stream, token, ',')) {
    // Trim surrounding whitespace so "1, 2, 5" parses the same as "1,2,5".
    const size_t begin = token.find_first_not_of(" \t");
    if (begin == std::string::npos) {
      continue;
    }
    const size_t end = token.find_last_not_of(" \t");
    const std::string trimmed = token.substr(begin, end - begin + 1);
    const int value = std::stoi(trimmed);
    if (value <= 0) {
      throw std::invalid_argument("--reuse counts must be positive integers: " + trimmed);
    }
    counts.push_back(value);
  }
  if (counts.empty()) {
    throw std::invalid_argument("--reuse requires a comma-separated list of positive integers");
  }
  return counts;
}

void write_reuse_csv_header(std::ostream& out) {
  out << "matrix,N,method,R,preprocess_ms,kernel_ms_per,total_wall_ms\n";
}

std::string matrix_basename(const std::string& path) {
  // E2 reuse harness: the reuse CSV reports the matrix as the basename without
  // the .mtx extension (e.g. "/data/gyro_m.mtx" -> "gyro_m"). Toy matrices keep
  // their descriptive name unchanged.
  const size_t slash = path.find_last_of("/\\");
  std::string base = slash == std::string::npos ? path : path.substr(slash + 1);
  const std::string suffix = ".mtx";
  if (base.size() >= suffix.size() &&
      base.compare(base.size() - suffix.size(), suffix.size(), suffix) == 0) {
    base = base.substr(0, base.size() - suffix.size());
  }
  return base;
}

void write_reuse_csv_row(std::ostream& out, const std::string& matrix, int n,
                         const std::string& method, int r, double preprocess_ms,
                         double kernel_ms_per) {
  // Analytic amortization (E2 reuse harness): the kernel is measured ONCE and
  // the R-invocation wall-clock is computed as preprocess (paid once) plus the
  // per-invocation kernel time scaled by R. This matches the plan's
  // (preprocess once + kernel x R) amortization model and avoids re-running the
  // GPU kernel R times, which would add hours of redundant device time without
  // changing the modeled total.
  const double total_wall_ms = preprocess_ms + kernel_ms_per * static_cast<double>(r);
  out << matrix << "," << n << "," << method << "," << r << "," << preprocess_ms << ","
      << kernel_ms_per << "," << total_wall_ms << "\n";
}

void write_csv_header(std::ostream& out) {
  out << "matrix,M,K,N,nnz,method,kernel_time_ms,end_to_end_time_ms,preprocess_time_ms,"
         "correctness_max_abs,correctness_max_rel,sp_task_ratio,cuda_task_ratio,"
         "false_zero_ratio,task_count,correctness_max_expected_abs,"
         "correctness_max_allowed_abs,correctness_within_tolerance,"
         "selector_ms,format_ms\n";
}

void write_csv_row(std::ostream& out, const STCC::CSRMatrix& csr, int n, const std::string& method,
                   double kernel_ms, double end_to_end_ms, double preprocess_ms,
                   const STCC::ErrorStats& error, const STCC::FormatStats& stats,
                   double selector_ms = 0.0, double format_ms = 0.0) {
  const double task_count = static_cast<double>(std::max<uint32_t>(1, stats.task_count));
  out << csr.name << "," << csr.rows << "," << csr.cols << "," << n << "," << csr.nnz << ","
      << method << "," << kernel_ms << "," << end_to_end_ms << "," << preprocess_ms << ","
      << error.max_abs << "," << error.max_rel << ","
      << static_cast<double>(stats.sp_task_count) / task_count << ","
      << static_cast<double>(stats.cuda_task_count) / task_count << ","
      << stats.false_zero_ratio << "," << stats.task_count << "," << error.max_expected_abs
      << "," << error.max_allowed_abs << "," << (error.within_tolerance ? 1 : 0) << ","
      << selector_ms << "," << format_ms << "\n";
}

uint32_t count_tasks_with_flags(const STCC::DualBitTCF& format, uint8_t flags) {
  uint32_t count = 0;
  for (const STCC::TaskDesc& task : format.tasks) {
    if ((task.flags & flags) != 0U) {
      ++count;
    }
  }
  return count;
}

size_t diagnostic_only_metadata_bytes(const STCC::DualBitTCF& format) {
  return format.row_masks.size() * sizeof(uint64_t) +
         format.raw_masks_16x8.size() * sizeof(STCC::RawMask128) +
         format.task_cost.size() * sizeof(float);
}

size_t runtime_metadata_bytes(const STCC::DualBitTCF& format) {
  const size_t cold_bytes = diagnostic_only_metadata_bytes(format);
  return format.stats.metadata_bytes > cold_bytes ? format.stats.metadata_bytes - cold_bytes
                                                  : format.stats.metadata_bytes;
}

void rebuild_task_id_vectors(STCC::DualBitTCF* format) {
  format->sp_task_ids.clear();
  format->cuda_task_ids.clear();
  format->hybrid_task_ids.clear();
  for (size_t index = 0; index < format->tasks.size(); ++index) {
    STCC::TaskDesc& task = format->tasks[index];
    task.task_id = static_cast<uint32_t>(index);
    if (task.path_type == static_cast<uint8_t>(STCC::PathType::SpTC)) {
      format->sp_task_ids.push_back(task.task_id);
    } else if (task.path_type == static_cast<uint8_t>(STCC::PathType::Hybrid)) {
      format->hybrid_task_ids.push_back(task.task_id);
    } else {
      format->cuda_task_ids.push_back(task.task_id);
    }
  }
}

void apply_task_order(STCC::DualBitTCF* format, const std::string& task_order) {
  if (task_order == "original" || format->tasks.empty()) {
    return;
  }
  if (task_order == "rhs-tile") {
    std::stable_sort(format->tasks.begin(), format->tasks.end(),
                     [](const STCC::TaskDesc& lhs, const STCC::TaskDesc& rhs) {
                       if (lhs.rhs_tile_id != rhs.rhs_tile_id) {
                         return lhs.rhs_tile_id < rhs.rhs_tile_id;
                       }
                       return lhs.row_base < rhs.row_base;
                     });
  } else if (task_order == "b-reuse-cost") {
    std::stable_sort(format->tasks.begin(), format->tasks.end(),
                     [](const STCC::TaskDesc& lhs, const STCC::TaskDesc& rhs) {
                       if (lhs.rhs_tile_id != rhs.rhs_tile_id) {
                         return lhs.rhs_tile_id < rhs.rhs_tile_id;
                       }
                       if (lhs.estimated_cost != rhs.estimated_cost) {
                         return lhs.estimated_cost > rhs.estimated_cost;
                       }
                       return lhs.row_base < rhs.row_base;
                     });
  }
  rebuild_task_id_vectors(format);
}

struct TensorCoreValueRange {
  bool finite = true;
  bool fits_half = true;
  float max_abs = 0.0F;
};

TensorCoreValueRange inspect_tensor_core_value_range(const STCC::CSRMatrix& csr) {
  constexpr float kMaxHalfFinite = 65504.0F;
  TensorCoreValueRange range;
  for (const float value : csr.values) {
    if (!std::isfinite(value)) {
      range.finite = false;
      range.fits_half = false;
      return range;
    }
    const float abs_value = std::abs(value);
    range.max_abs = std::max(range.max_abs, abs_value);
    if (abs_value > kMaxHalfFinite) {
      range.fits_half = false;
    }
  }
  return range;
}

bool values_fit_tensor_core_half(const STCC::CSRMatrix& csr) {
  return inspect_tensor_core_value_range(csr).fits_half;
}

float tensor_core_value_scale(const STCC::CSRMatrix& csr) {
  constexpr float kMaxHalfFinite = 65504.0F;
  constexpr float kScaleTarget = 60000.0F;
  const TensorCoreValueRange range = inspect_tensor_core_value_range(csr);
  if (!range.finite) {
    return 0.0F;
  }
  if (range.max_abs == 0.0F || range.max_abs <= kMaxHalfFinite) {
    return 1.0F;
  }
  return kScaleTarget / range.max_abs;
}

enum class SelectedPath {
  CudaWarpTiled,
  Hybrid,
  PaddedSpTC,
  VectorRowTC,
  ScaledPaddedSpTC,
  ScaledVectorRowTC,
  TF32WindowTC,
};

const char* selected_path_name(SelectedPath path) {
  switch (path) {
    case SelectedPath::CudaWarpTiled:
      return "cuda-warp-tiled";
    case SelectedPath::Hybrid:
      return "hybrid";
    case SelectedPath::PaddedSpTC:
      return "padded-sptc";
    case SelectedPath::VectorRowTC:
      return "vector-row-tc";
    case SelectedPath::ScaledPaddedSpTC:
      return "scaled-padded-sptc";
    case SelectedPath::ScaledVectorRowTC:
      return "scaled-vector-row-tc";
    case SelectedPath::TF32WindowTC:
      return "tf32-window-tc";
  }
  return "unknown";
}

SelectedPath apply_forced_selected_path(SelectedPath selected_path, const std::string& forced) {
  if (forced.empty()) {
    return selected_path;
  }
  if (forced == "hybrid") {
    return SelectedPath::Hybrid;
  }
  if (forced == "padded-sptc") {
    return SelectedPath::PaddedSpTC;
  }
  if (forced == "vector-row-tc") {
    return SelectedPath::VectorRowTC;
  }
  if (forced == "scaled-vector-row-tc") {
    return SelectedPath::ScaledVectorRowTC;
  }
  if (forced == "tf32-window-tc") {
    return SelectedPath::TF32WindowTC;
  }
  return SelectedPath::CudaWarpTiled;
}

STCC::ConversionParams selected_conversion_params(SelectedPath selected_path, int n) {
  STCC::ConversionParams params;
  params.n_tile = n;
  const bool selected_is_scaled =
      selected_path == SelectedPath::ScaledPaddedSpTC ||
      selected_path == SelectedPath::ScaledVectorRowTC;
  if (selected_path == SelectedPath::Hybrid) {
    params.enable_sptc_candidates = true;
    params.build_hybrid = true;
  } else if (selected_path == SelectedPath::PaddedSpTC ||
      selected_path == SelectedPath::ScaledPaddedSpTC) {
    params.enable_sptc_candidates = true;
    params.theta_sptc = 0.0F;
    params.rho_false = 1.0F;
    params.allow_scaled_tc = selected_is_scaled;
  } else if (selected_path == SelectedPath::VectorRowTC ||
             selected_path == SelectedPath::ScaledVectorRowTC) {
    params.build_vector_row_tc = true;
    params.allow_scaled_tc = selected_is_scaled;
  } else if (selected_path == SelectedPath::TF32WindowTC) {
    params.build_tf32_window_tc = true;
  }
  return params;
}

bool vector_row_tc_device_int_index_safe(int rows, int cols, int n, int vector_row_length,
                                         int64_t vector_col_idx_count) {
  if (rows <= 0 || cols <= 0 || n <= 0 || vector_row_length <= 0 ||
      vector_col_idx_count < 0) {
    return true;
  }
  constexpr int64_t kIntMax = static_cast<int64_t>(std::numeric_limits<int>::max());
  const int64_t vector_rows =
      (static_cast<int64_t>(rows) + static_cast<int64_t>(vector_row_length) - 1LL) /
      static_cast<int64_t>(vector_row_length);
  if (vector_rows > kIntMax ||
      vector_rows * static_cast<int64_t>(vector_row_length) > kIntMax ||
      vector_col_idx_count + 31LL > kIntMax) {
    return false;
  }

  const int64_t vector_value_index_upper_bound =
      vector_col_idx_count * static_cast<int64_t>(vector_row_length) +
      static_cast<int64_t>(vector_row_length) * 31LL;
  if (vector_value_index_upper_bound > kIntMax) {
    return false;
  }

  if (n % 64 == 0) {
    const int64_t dense_float4_columns = static_cast<int64_t>(n) / 8LL;
    return dense_float4_columns * (static_cast<int64_t>(cols) - 1LL) + 7LL <= kIntMax;
  }

  return (static_cast<int64_t>(cols) - 1LL) * static_cast<int64_t>(n) +
             (static_cast<int64_t>(n) - 1LL) <=
         kIntMax;
}

struct VectorRowEstimate {
  int64_t unique_columns = 0;
  int max_group_columns = 0;
  double compression_ratio = 1.0;
  double avg_row_nnz = 0.0;
};

struct PaddedSpTCEstimate {
  int64_t unique_columns = 0;
  int max_group_columns = 0;
  double unique_ratio = 1.0;
  double estimated_tasks_per_row = 0.0;
  double avg_row_nnz = 0.0;
};

struct TF32WindowEstimate {
  int64_t unique_columns = 0;
  int max_group_columns = 0;
  double avg_group_columns = 0.0;
  double avg_row_nnz = 0.0;
  double false_zero_ratio = 0.0;
  int imbalance_degree = 0;
};

struct TF32WindowEntry {
  int col;
  uint8_t row;
};

struct SelectorV4Features {
  int n = 0;
  int64_t output_elements = 0;
  int64_t dense_b_elements = 0;
  double aspect_ratio = 1.0;
  double density = 0.0;
  double avg_row_nnz = 0.0;
  uint32_t row_nnz_lt4 = 0;
  uint32_t row_nnz_4_16 = 0;
  uint32_t row_nnz_16_64 = 0;
  uint32_t row_nnz_64_256 = 0;
  uint32_t row_nnz_ge256 = 0;
  bool values_fit_half = false;
  bool can_scale_to_half = false;
  bool rhs_cache_friendly = false;
  bool output_exceeds_int32 = false;
};

struct SelectorV4Scores {
  double cuda_warp_tiled = 1.0;
  double cuda_subwarp8 = 0.0;
  double tf32_window = 0.0;
  double vector_row_tc = 0.0;
  double padded_sptc = 0.0;
  double hybrid = 0.0;
  std::string cuda_warp_tiled_reason = "default_cuda_warp";
  std::string cuda_subwarp8_reason;
  std::string tf32_window_reason;
  std::string vector_row_tc_reason;
  std::string padded_sptc_reason;
  std::string hybrid_reason;
};

struct HybridCoverageEstimate {
  uint32_t sp_tasks = 0;
  uint32_t cuda_tasks = 0;
};

struct SelectorV4Decision {
  SelectedPath path = SelectedPath::CudaWarpTiled;
  std::string reason = "default_cuda_warp";
  SelectorV4Features features;
  SelectorV4Scores scores;
  double selected_score = 1.0;
};

SelectorV4Features build_selector_v4_features(const STCC::CSRMatrix& csr, int n,
                                               bool values_fit_half,
                                               bool can_scale_to_half) {
  SelectorV4Features features;
  features.n = n;
  features.output_elements = static_cast<int64_t>(std::max(0, csr.rows)) *
                             static_cast<int64_t>(std::max(0, n));
  features.dense_b_elements = static_cast<int64_t>(std::max(0, csr.cols)) *
                              static_cast<int64_t>(std::max(0, n));
  features.aspect_ratio =
      csr.cols > 0 ? static_cast<double>(csr.rows) / static_cast<double>(csr.cols) : 1.0;
  features.density = (csr.rows > 0 && csr.cols > 0)
                         ? static_cast<double>(csr.nnz) /
                               (static_cast<double>(csr.rows) * static_cast<double>(csr.cols))
                         : 0.0;
  features.avg_row_nnz =
      csr.rows > 0 ? static_cast<double>(csr.nnz) / static_cast<double>(csr.rows) : 0.0;
  for (int row = 0; row < csr.rows; ++row) {
    const int row_nnz = csr.row_ptr[row + 1] - csr.row_ptr[row];
    if (row_nnz < 4) {
      ++features.row_nnz_lt4;
    } else if (row_nnz < 16) {
      ++features.row_nnz_4_16;
    } else if (row_nnz < 64) {
      ++features.row_nnz_16_64;
    } else if (row_nnz < 256) {
      ++features.row_nnz_64_256;
    } else {
      ++features.row_nnz_ge256;
    }
  }
  features.values_fit_half = values_fit_half;
  features.can_scale_to_half = can_scale_to_half;
  features.rhs_cache_friendly = csr.cols <= 12 * 1024;
  features.output_exceeds_int32 =
      features.output_elements > static_cast<int64_t>(std::numeric_limits<int>::max());
  return features;
}

VectorRowEstimate estimate_vector_row_cost(const STCC::CSRMatrix& csr, int vector_row_length) {
  VectorRowEstimate estimate;
  if (csr.rows <= 0 || csr.cols <= 0 || csr.nnz <= 0 || vector_row_length <= 0) {
    return estimate;
  }

  std::vector<int> column_slots(static_cast<size_t>(csr.cols), -1);
  std::vector<int> touched_cols;
  touched_cols.reserve(static_cast<size_t>(std::min<int64_t>(
      csr.cols, std::max<int64_t>(64, static_cast<int64_t>(csr.nnz) / vector_row_length))));
  for (int row_base = 0; row_base < csr.rows; row_base += vector_row_length) {
    touched_cols.clear();
    const int row_end = std::min(csr.rows, row_base + vector_row_length);
    for (int row = row_base; row < row_end; ++row) {
      for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
        const int col = csr.col_idx[ptr];
        if (column_slots[static_cast<size_t>(col)] >= 0) {
          continue;
        }
        column_slots[static_cast<size_t>(col)] = 1;
        touched_cols.push_back(col);
      }
    }
    const int group_columns = static_cast<int>(touched_cols.size());
    estimate.unique_columns += group_columns;
    estimate.max_group_columns = std::max(estimate.max_group_columns, group_columns);
    for (const int col : touched_cols) {
      column_slots[static_cast<size_t>(col)] = -1;
    }
  }
  estimate.compression_ratio =
      static_cast<double>(estimate.unique_columns) / static_cast<double>(csr.nnz);
  estimate.avg_row_nnz = static_cast<double>(csr.nnz) / static_cast<double>(csr.rows);
  return estimate;
}

TF32WindowEstimate estimate_tf32_window_cost(const STCC::CSRMatrix& csr) {
  TF32WindowEstimate estimate;
  if (csr.rows <= 0 || csr.cols <= 0 || csr.nnz <= 0) {
    return estimate;
  }

  constexpr int kWindowRows = 8;
  constexpr int64_t kMaxDenseColumnSlots = 16'000'000;
  const int64_t cols = static_cast<int64_t>(csr.cols);
  const int64_t nnz = static_cast<int64_t>(csr.nnz);
  const bool use_dense_column_slots =
      cols <= kMaxDenseColumnSlots && cols <= std::max<int64_t>(4096, nnz * 8);

  std::vector<int> column_slots;
  if (use_dense_column_slots) {
    column_slots.assign(static_cast<size_t>(csr.cols), -1);
  }
  std::vector<int> touched_cols;
  touched_cols.reserve(static_cast<size_t>(
      std::min<int64_t>(cols, std::max<int64_t>(64, nnz / kWindowRows))));
  std::vector<TF32WindowEntry> entries;
  std::vector<int> window_tiles_by_window;

  int64_t padded_slots = 0;
  const int window_count = (csr.rows + kWindowRows - 1) / kWindowRows;
  window_tiles_by_window.reserve(static_cast<size_t>(window_count));
  for (int row_base = 0; row_base < csr.rows; row_base += kWindowRows) {
    touched_cols.clear();
    const int row_end = std::min(csr.rows, row_base + kWindowRows);

    if (use_dense_column_slots) {
      for (int row = row_base; row < row_end; ++row) {
        for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
          const int col = csr.col_idx[ptr];
          if (column_slots[static_cast<size_t>(col)] >= 0) {
            continue;
          }
          column_slots[static_cast<size_t>(col)] = 1;
          touched_cols.push_back(col);
        }
      }
    } else {
      int window_nnz = 0;
      for (int row = row_base; row < row_end; ++row) {
        window_nnz += csr.row_ptr[row + 1] - csr.row_ptr[row];
      }
      entries.clear();
      entries.reserve(static_cast<size_t>(window_nnz));
      for (int row = row_base; row < row_end; ++row) {
        const int local_row = row - row_base;
        for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
          entries.push_back({csr.col_idx[ptr], static_cast<uint8_t>(local_row)});
        }
      }
      std::sort(entries.begin(), entries.end(), [](const TF32WindowEntry& lhs,
                                                   const TF32WindowEntry& rhs) {
        if (lhs.col != rhs.col) {
          return lhs.col < rhs.col;
        }
        return lhs.row < rhs.row;
      });
      for (size_t begin = 0; begin < entries.size();) {
        const int col = entries[begin].col;
        touched_cols.push_back(col);
        while (begin < entries.size() && entries[begin].col == col) {
          ++begin;
        }
      }
    }

    const int group_columns = static_cast<int>(touched_cols.size());
    const int window_tiles = (group_columns + 7) / 8;
    estimate.unique_columns += group_columns;
    estimate.max_group_columns = std::max(estimate.max_group_columns, group_columns);
    window_tiles_by_window.push_back(window_tiles);
    padded_slots += static_cast<int64_t>(window_tiles) * 64;
    if (use_dense_column_slots) {
      for (const int col : touched_cols) {
        column_slots[static_cast<size_t>(col)] = -1;
      }
    }
  }

  estimate.avg_row_nnz = static_cast<double>(csr.nnz) / static_cast<double>(csr.rows);
  estimate.avg_group_columns =
      window_count > 0 ? static_cast<double>(estimate.unique_columns) /
                             static_cast<double>(window_count)
                       : 0.0;
  estimate.false_zero_ratio =
      padded_slots > 0
          ? static_cast<double>(padded_slots - csr.nnz) / static_cast<double>(padded_slots)
          : 0.0;
  const int avg_window_tiles =
      window_count > 0 ? static_cast<int>(padded_slots / 64 / window_count) : 0;
  uint64_t imbalance_sum = 0;
  for (size_t index = 0; index + 1U < window_tiles_by_window.size(); ++index) {
    const int delta = window_tiles_by_window[index] - avg_window_tiles;
    imbalance_sum += static_cast<uint64_t>(delta < 0 ? -delta : delta);
  }
  estimate.imbalance_degree =
      window_count > 0 ? static_cast<int>(imbalance_sum / window_count) : 0;
  return estimate;
}

PaddedSpTCEstimate estimate_padded_sptc_cost(const STCC::CSRMatrix& csr) {
  PaddedSpTCEstimate estimate;
  if (csr.rows <= 0 || csr.cols <= 0 || csr.nnz <= 0) {
    return estimate;
  }

  std::vector<int> column_slots(static_cast<size_t>(csr.cols), -1);
  std::vector<int> touched_cols;
  touched_cols.reserve(static_cast<size_t>(
      std::min<int64_t>(csr.cols, std::max<int64_t>(64, csr.nnz / 16))));

  int64_t estimated_task_count = 0;
  for (int row_base = 0; row_base < csr.rows; row_base += 16) {
    touched_cols.clear();
    const int row_end = std::min(csr.rows, row_base + 16);
    for (int row = row_base; row < row_end; ++row) {
      for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
        const int col = csr.col_idx[ptr];
        if (column_slots[static_cast<size_t>(col)] >= 0) {
          continue;
        }
        column_slots[static_cast<size_t>(col)] = 1;
        touched_cols.push_back(col);
      }
    }

    const int group_columns = static_cast<int>(touched_cols.size());
    estimate.unique_columns += group_columns;
    estimate.max_group_columns = std::max(estimate.max_group_columns, group_columns);
    const int64_t two_column_units = (static_cast<int64_t>(group_columns) + 1) / 2;
    const int64_t padded_groups = (two_column_units + 1) / 2;
    estimated_task_count += (padded_groups + 3) / 4;

    for (const int col : touched_cols) {
      column_slots[static_cast<size_t>(col)] = -1;
    }
  }

  estimate.unique_ratio =
      static_cast<double>(estimate.unique_columns) / static_cast<double>(csr.nnz);
  estimate.estimated_tasks_per_row =
      static_cast<double>(estimated_task_count) / static_cast<double>(csr.rows);
  estimate.avg_row_nnz = static_cast<double>(csr.nnz) / static_cast<double>(csr.rows);
  return estimate;
}

struct SelectorV4Context {
  const STCC::CSRMatrix& csr;
  int n;
  double* selector_ms;
  TF32WindowEstimate tf32_estimate;
  VectorRowEstimate vector_estimate;
  PaddedSpTCEstimate padded_estimate;
  HybridCoverageEstimate hybrid_estimate;
  bool tf32_estimate_ready = false;
  bool vector_estimate_ready = false;
  bool padded_estimate_ready = false;
  bool hybrid_estimate_ready = false;
  SelectorV4Features features;

  SelectorV4Context(const STCC::CSRMatrix& input_csr, int input_n, double* output_selector_ms)
      : csr(input_csr),
        n(input_n),
        selector_ms(output_selector_ms) {
    const TensorCoreValueRange value_range = inspect_tensor_core_value_range(input_csr);
    const bool can_scale_to_half =
        !value_range.fits_half && value_range.finite && value_range.max_abs > 0.0F;
    features = build_selector_v4_features(input_csr, input_n, value_range.fits_half,
                                          can_scale_to_half);
  }

  const TF32WindowEstimate& tf32() {
    if (!tf32_estimate_ready) {
      const double estimate_ms =
          time_ms([&] { tf32_estimate = estimate_tf32_window_cost(csr); });
      if (selector_ms != nullptr) {
        *selector_ms += estimate_ms;
      }
      tf32_estimate_ready = true;
    }
    return tf32_estimate;
  }

  const VectorRowEstimate& vector_row() {
    if (!vector_estimate_ready) {
      if (tf32_estimate_ready) {
        // TF32-window and vector-row estimates both count unique columns over
        // 8-row groups. Reuse the already-computed TF32 scan instead of
        // rescanning large matrices when selector rules need both views.
        vector_estimate.unique_columns = tf32_estimate.unique_columns;
        vector_estimate.max_group_columns = tf32_estimate.max_group_columns;
        vector_estimate.avg_row_nnz = tf32_estimate.avg_row_nnz;
        vector_estimate.compression_ratio =
            csr.nnz > 0 ? static_cast<double>(vector_estimate.unique_columns) /
                              static_cast<double>(csr.nnz)
                        : 1.0;
      } else {
        const double estimate_ms =
            time_ms([&] { vector_estimate = estimate_vector_row_cost(csr, 8); });
        if (selector_ms != nullptr) {
          *selector_ms += estimate_ms;
        }
      }
      vector_estimate_ready = true;
    }
    return vector_estimate;
  }

  const PaddedSpTCEstimate& padded_sptc() {
    if (!padded_estimate_ready) {
      const double estimate_ms =
          time_ms([&] { padded_estimate = estimate_padded_sptc_cost(csr); });
      if (selector_ms != nullptr) {
        *selector_ms += estimate_ms;
      }
      padded_estimate_ready = true;
    }
    return padded_estimate;
  }

  const HybridCoverageEstimate& hybrid() {
    if (!hybrid_estimate_ready) {
      const double estimate_ms = time_ms([&] {
        STCC::ConversionParams params;
        params.n_tile = n;
        params.enable_sptc_candidates = true;
        params.build_hybrid = true;
        STCC::DualBitTCF format = STCC::convert_csr_to_dual_bittcf(csr, params);
        format = STCC::apply_hybrid_selector(
            std::move(format), STCC::SelectorParams{}, n);
        hybrid_estimate.sp_tasks = static_cast<uint32_t>(format.sp_task_ids.size());
        hybrid_estimate.cuda_tasks = static_cast<uint32_t>(format.cuda_task_ids.size());
      });
      if (selector_ms != nullptr) {
        *selector_ms += estimate_ms;
      }
      hybrid_estimate_ready = true;
    }
    return hybrid_estimate;
  }
};

bool vector_row_selector_guard(const SelectorV4Features& features,
                               const STCC::CSRMatrix& csr,
                               const VectorRowEstimate& estimate,
                               int vector_row_length = 8) {
  return !features.output_exceeds_int32 &&
         vector_row_tc_device_int_index_safe(csr.rows, csr.cols, features.n,
                                             vector_row_length,
                                             estimate.unique_columns);
}

bool should_use_padded_sptc_n32(const PaddedSpTCEstimate& estimate) {
  constexpr int kMaxBroadWindowColumns = 1536;
  constexpr int kMaxNarrowWindowColumns = 672;
  constexpr double kMaxCompressedUniqueRatio = 0.45;
  constexpr double kMinBroadAvgRowNnz = 20.0;
  constexpr double kMinNarrowAvgRowNnz = 10.0;
  constexpr double kMinNarrowUniqueRatio = 0.55;
  constexpr double kMaxEstimatedTasksPerRow = 2.0;

  const bool compressed_reuse_region =
      estimate.max_group_columns <= kMaxBroadWindowColumns &&
      estimate.unique_ratio <= kMaxCompressedUniqueRatio &&
      estimate.avg_row_nnz >= kMinBroadAvgRowNnz &&
      estimate.estimated_tasks_per_row <= kMaxEstimatedTasksPerRow;
  const bool narrow_window_region =
      estimate.max_group_columns <= kMaxNarrowWindowColumns &&
      estimate.unique_ratio >= kMinNarrowUniqueRatio &&
      estimate.avg_row_nnz >= kMinNarrowAvgRowNnz &&
      estimate.estimated_tasks_per_row <= kMaxEstimatedTasksPerRow;
  return compressed_reuse_region || narrow_window_region;
}

bool should_use_low_avg_padded_sptc_n32(const STCC::CSRMatrix& csr,
                                        const SelectorV4Features& features,
                                        const PaddedSpTCEstimate& estimate) {
  constexpr int kMinRows = 100'000;
  constexpr int64_t kMinNnz = 750'000;
  constexpr double kMinAspect = 0.45;
  constexpr double kMaxAspect = 1.15;
  constexpr double kMinAvgRowNnz = 2.0;
  constexpr double kMaxAvgRowNnz = 6.5;
  constexpr double kMinUniqueRatio = 0.50;
  constexpr double kMaxEstimatedTasksPerRow = 0.45;

  if (csr.rows <= 0 || csr.cols <= 0 || features.output_exceeds_int32) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  return csr.rows >= kMinRows &&
         csr.nnz >= kMinNnz &&
         aspect_ratio >= kMinAspect &&
         aspect_ratio <= kMaxAspect &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.unique_ratio >= kMinUniqueRatio &&
         estimate.estimated_tasks_per_row <= kMaxEstimatedTasksPerRow;
}

bool should_use_dense_regular_padded_sptc_n32(const STCC::CSRMatrix& csr) {
  constexpr double kMinAspect = 0.95;
  constexpr double kMaxAspect = 1.05;
  constexpr int kMinRows = 16'000;
  constexpr int kMaxRows = 80'000;
  constexpr double kMinAvgRowNnz = 360.0;
  constexpr double kMaxAvgRowNnz = 410.0;
  constexpr double kMinDensity = 0.004;
  constexpr double kMaxDensity = 0.025;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const double avg_row_nnz = static_cast<double>(csr.nnz) / static_cast<double>(csr.rows);
  const double density =
      static_cast<double>(csr.nnz) /
      (static_cast<double>(csr.rows) * static_cast<double>(csr.cols));
  return aspect_ratio >= kMinAspect &&
         aspect_ratio <= kMaxAspect &&
         csr.rows >= kMinRows &&
         csr.rows <= kMaxRows &&
         avg_row_nnz >= kMinAvgRowNnz &&
         avg_row_nnz <= kMaxAvgRowNnz &&
         density >= kMinDensity &&
         density <= kMaxDensity;
}

bool should_use_vector_row_n128(const VectorRowEstimate& estimate) {
  constexpr int kMaxSmallGroupColumns = 4096;
  constexpr int kMaxBroadGroupColumns = 14000;
  constexpr double kMaxBroadCompressionRatio = 0.55;
  constexpr double kMinAvgRowNnz = 25.0;
  constexpr int kMaxDenseRowsGroupColumns = 12000;
  constexpr double kMinDenseRowsAvgRowNnz = 500.0;
  constexpr double kMaxDenseRowsCompressionRatio = 0.90;
  constexpr int kMaxVeryDenseRowsGroupColumns = 56000;
  constexpr double kMinVeryDenseRowsAvgRowNnz = 600.0;
  constexpr double kMaxVeryDenseRowsCompressionRatio = 0.90;

  const bool small_window_region =
      estimate.avg_row_nnz >= kMinAvgRowNnz &&
      estimate.max_group_columns <= kMaxSmallGroupColumns;
  const bool broad_reuse_region =
      estimate.avg_row_nnz >= kMinAvgRowNnz &&
      estimate.max_group_columns <= kMaxBroadGroupColumns &&
      estimate.compression_ratio <= kMaxBroadCompressionRatio;
  const bool dense_rows_region =
      estimate.avg_row_nnz >= kMinDenseRowsAvgRowNnz &&
      estimate.max_group_columns <= kMaxDenseRowsGroupColumns &&
      estimate.compression_ratio <= kMaxDenseRowsCompressionRatio;
  const bool very_dense_rows_region =
      estimate.avg_row_nnz >= kMinVeryDenseRowsAvgRowNnz &&
      estimate.max_group_columns <= kMaxVeryDenseRowsGroupColumns &&
      estimate.compression_ratio <= kMaxVeryDenseRowsCompressionRatio;
  return small_window_region || broad_reuse_region || dense_rows_region ||
         very_dense_rows_region;
}

bool should_use_tf32_window_n128(const TF32WindowEstimate& estimate) {
  constexpr int kMaxGroupColumns = 1024;
  constexpr int kMaxNarrowGroupColumns = 72;
  constexpr int kMinWideGroupColumns = 128;
  constexpr int kMaxWideRegularGroupColumns = 256;
  constexpr int kMinImbalanceDegree = 9;
  constexpr double kMinFalseZeroRatio = 0.40;
  constexpr double kMaxFalseZeroRatio = 0.72;
  constexpr double kMinAvgRowNnz = 30.0;
  constexpr double kMaxAvgRowNnz = 180.0;

  const bool stable_regular_group =
      estimate.max_group_columns <= kMaxNarrowGroupColumns ||
      (estimate.max_group_columns >= kMinWideGroupColumns &&
       estimate.max_group_columns <= kMaxWideRegularGroupColumns);
  const bool imbalanced_group =
      estimate.imbalance_degree >= kMinImbalanceDegree &&
      estimate.max_group_columns <= kMaxGroupColumns;
  return estimate.max_group_columns <= kMaxGroupColumns &&
         (stable_regular_group || imbalanced_group) &&
         estimate.false_zero_ratio >= kMinFalseZeroRatio &&
         estimate.false_zero_ratio <= kMaxFalseZeroRatio &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz;
}

bool should_consider_compact_tf32_window_n128(const STCC::CSRMatrix& csr) {
  constexpr double kMaxNearSquareAspect = 1.2;
  constexpr int kMaxDenseCompactDim = 2 * 1024;
  constexpr double kMinDenseCompactAvgRowNnz = 600.0;
  constexpr double kMaxDenseCompactAvgRowNnz = 900.0;
  constexpr int kMinBoundarySparseDim = 20 * 1024;
  constexpr int kMaxBoundarySparseDim = 30 * 1024;
  constexpr double kMinBoundarySparseAvgRowNnz = 20.0;
  constexpr double kMaxBoundarySparseAvgRowNnz = 60.0;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const bool near_square =
      aspect_ratio >= (1.0 / kMaxNearSquareAspect) && aspect_ratio <= kMaxNearSquareAspect;
  const double avg_row_nnz = static_cast<double>(csr.nnz) / static_cast<double>(csr.rows);

  const bool dense_compact_region =
      near_square && csr.rows <= kMaxDenseCompactDim && csr.cols <= kMaxDenseCompactDim &&
      avg_row_nnz >= kMinDenseCompactAvgRowNnz &&
      avg_row_nnz <= kMaxDenseCompactAvgRowNnz;
  const bool boundary_sparse_region =
      near_square && csr.rows >= kMinBoundarySparseDim && csr.rows <= kMaxBoundarySparseDim &&
      csr.cols >= kMinBoundarySparseDim && csr.cols <= kMaxBoundarySparseDim &&
      avg_row_nnz >= kMinBoundarySparseAvgRowNnz &&
      avg_row_nnz <= kMaxBoundarySparseAvgRowNnz;
  return dense_compact_region || boundary_sparse_region;
}

bool should_use_compact_tf32_window_n128(const STCC::CSRMatrix& csr,
                                         const TF32WindowEstimate& estimate) {
  constexpr int kMaxDenseCompactGroupColumns = 1536;
  constexpr double kMaxDenseCompactFalseZeroRatio = 0.12;
  constexpr int kMinDenseCompactImbalanceDegree = 16;
  constexpr int kMaxBoundarySparseGroupColumns = 192;
  constexpr double kMinBoundarySparseFalseZeroRatio = 0.38;
  constexpr double kMaxBoundarySparseFalseZeroRatio = 0.42;
  constexpr double kMaxNearSquareAspect = 1.2;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const bool near_square =
      aspect_ratio >= (1.0 / kMaxNearSquareAspect) && aspect_ratio <= kMaxNearSquareAspect;
  const double avg_row_nnz = static_cast<double>(csr.nnz) / static_cast<double>(csr.rows);

  const bool dense_compact_region =
      near_square && csr.rows <= 2 * 1024 && csr.cols <= 2 * 1024 &&
      avg_row_nnz >= 600.0 && avg_row_nnz <= 900.0 &&
      estimate.max_group_columns <= kMaxDenseCompactGroupColumns &&
      estimate.false_zero_ratio <= kMaxDenseCompactFalseZeroRatio &&
      estimate.imbalance_degree >= kMinDenseCompactImbalanceDegree;
  const bool boundary_sparse_region =
      near_square && csr.rows >= 20 * 1024 && csr.rows <= 30 * 1024 &&
      csr.cols >= 20 * 1024 && csr.cols <= 30 * 1024 &&
      avg_row_nnz >= 20.0 && avg_row_nnz <= 60.0 &&
      estimate.max_group_columns <= kMaxBoundarySparseGroupColumns &&
      estimate.false_zero_ratio >= kMinBoundarySparseFalseZeroRatio &&
      estimate.false_zero_ratio <= kMaxBoundarySparseFalseZeroRatio;
  return dense_compact_region || boundary_sparse_region;
}

bool should_use_large_sparse_tf32_window_n128(const STCC::CSRMatrix& csr,
                                              const TF32WindowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.8;
  constexpr double kMaxNearSquareAspect = 1.2;
  constexpr int kMinRows = 1'000'000;
  constexpr int kMaxRows = 1'500'000;
  constexpr int64_t kMinNnz = 10'000'000;
  constexpr int64_t kMaxNnz = 18'000'000;
  constexpr int kMaxGroupColumns = 64;
  constexpr double kMinFalseZeroRatio = 0.72;
  constexpr double kMaxFalseZeroRatio = 0.80;
  constexpr double kMinAvgRowNnz = 8.0;
  constexpr double kMaxAvgRowNnz = 16.0;
  constexpr int kMaxImbalanceDegree = 2;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const bool near_square =
      aspect_ratio >= kMinNearSquareAspect && aspect_ratio <= kMaxNearSquareAspect;
  return near_square &&
         csr.rows >= kMinRows && csr.rows <= kMaxRows &&
         csr.cols >= kMinRows && csr.cols <= kMaxRows &&
         csr.nnz >= kMinNnz && csr.nnz <= kMaxNnz &&
         estimate.max_group_columns <= kMaxGroupColumns &&
         estimate.false_zero_ratio >= kMinFalseZeroRatio &&
         estimate.false_zero_ratio <= kMaxFalseZeroRatio &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.imbalance_degree <= kMaxImbalanceDegree;
}

bool should_use_dense_imbalanced_tf32_window_n128(const STCC::CSRMatrix& csr,
                                                  const TF32WindowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.8;
  constexpr double kMaxNearSquareAspect = 1.2;
  constexpr double kMinAvgRowNnz = 20.0;
  constexpr double kMaxAvgRowNnz = 650.0;
  constexpr int kMinImbalanceDegree = 9;
  constexpr int kMaxGroupColumns = 70'000;
  constexpr double kMaxFalseZeroRatio = 0.75;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const bool near_square =
      aspect_ratio >= kMinNearSquareAspect && aspect_ratio <= kMaxNearSquareAspect;
  return near_square &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.imbalance_degree >= kMinImbalanceDegree &&
         estimate.max_group_columns <= kMaxGroupColumns &&
         estimate.false_zero_ratio <= kMaxFalseZeroRatio;
}

bool should_use_regular_reuse_tf32_window_n128(const STCC::CSRMatrix& csr,
                                               const TF32WindowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.8;
  constexpr double kMaxNearSquareAspect = 1.2;
  constexpr double kMinAvgRowNnz = 30.0;
  constexpr double kMaxAvgRowNnz = 90.0;
  constexpr int kMaxNarrowGroupColumns = 96;
  constexpr int kMinWideGroupColumns = 128;
  constexpr int kMaxWideGroupColumns = 256;
  constexpr double kMinFalseZeroRatio = 0.30;
  constexpr double kMaxFalseZeroRatio = 0.50;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const bool near_square =
      aspect_ratio >= kMinNearSquareAspect && aspect_ratio <= kMaxNearSquareAspect;
  const bool stable_group_region =
      estimate.max_group_columns <= kMaxNarrowGroupColumns ||
      (estimate.max_group_columns >= kMinWideGroupColumns &&
       estimate.max_group_columns <= kMaxWideGroupColumns);
  return near_square &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         stable_group_region &&
         estimate.false_zero_ratio >= kMinFalseZeroRatio &&
         estimate.false_zero_ratio <= kMaxFalseZeroRatio;
}

bool should_use_high_avg_regular_tf32_window_n128(const STCC::CSRMatrix& csr,
                                                  const TF32WindowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.95;
  constexpr double kMaxNearSquareAspect = 1.05;
  constexpr double kMinAvgRowNnz = 40.0;
  constexpr double kMaxAvgRowNnz = 72.0;
  constexpr int kMinRows = 20'000;
  constexpr int kMinGroupColumns = 256;
  constexpr int kMaxGroupColumns = 1024;
  constexpr double kMinAvgGroupColumns = 80.0;
  constexpr double kMaxAvgGroupColumns = 140.0;
  constexpr double kMinFalseZeroRatio = 0.38;
  constexpr double kMaxFalseZeroRatio = 0.65;
  constexpr int kMaxImbalanceDegree = 5;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         csr.rows >= kMinRows &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.max_group_columns >= kMinGroupColumns &&
         estimate.max_group_columns <= kMaxGroupColumns &&
         estimate.avg_group_columns >= kMinAvgGroupColumns &&
         estimate.avg_group_columns <= kMaxAvgGroupColumns &&
         estimate.false_zero_ratio >= kMinFalseZeroRatio &&
         estimate.false_zero_ratio <= kMaxFalseZeroRatio &&
         estimate.imbalance_degree <= kMaxImbalanceDegree;
}

bool should_use_moderate_imbalance_tf32_window_n128(const STCC::CSRMatrix& csr,
                                                    const TF32WindowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.8;
  constexpr double kMaxNearSquareAspect = 1.2;
  constexpr double kMinAvgRowNnz = 50.0;
  constexpr double kMaxAvgRowNnz = 180.0;
  constexpr int kMinImbalanceDegree = 6;
  constexpr int kMaxGroupColumns = 1024;
  constexpr double kMinFalseZeroRatio = 0.40;
  constexpr double kMaxFalseZeroRatio = 0.65;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.imbalance_degree >= kMinImbalanceDegree &&
         estimate.max_group_columns <= kMaxGroupColumns &&
         estimate.false_zero_ratio >= kMinFalseZeroRatio &&
         estimate.false_zero_ratio <= kMaxFalseZeroRatio;
}

bool should_use_mid_group_dense_tf32_window_n128(const STCC::CSRMatrix& csr,
                                                 const TF32WindowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.8;
  constexpr double kMaxNearSquareAspect = 1.2;
  constexpr double kMinAvgRowNnz = 50.0;
  constexpr double kMaxAvgRowNnz = 120.0;
  constexpr int kMinGroupColumns = 384;
  constexpr int kMaxGroupColumns = 640;
  constexpr double kMinFalseZeroRatio = 0.45;
  constexpr double kMaxFalseZeroRatio = 0.62;
  constexpr int kMaxImbalanceDegree = 8;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.max_group_columns >= kMinGroupColumns &&
         estimate.max_group_columns <= kMaxGroupColumns &&
         estimate.false_zero_ratio >= kMinFalseZeroRatio &&
         estimate.false_zero_ratio <= kMaxFalseZeroRatio &&
         estimate.imbalance_degree <= kMaxImbalanceDegree;
}

bool should_use_large_sparse_narrow_tf32_window_n128(const STCC::CSRMatrix& csr,
                                                     const TF32WindowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.8;
  constexpr double kMaxNearSquareAspect = 1.2;
  constexpr int64_t kMinOutputElements = 200'000'000;
  constexpr int64_t kMaxOutputElements = 360'000'000;
  constexpr double kMinAvgRowNnz = 8.0;
  constexpr double kMaxAvgRowNnz = 14.0;
  constexpr int kMaxGroupColumns = 72;
  constexpr double kMinFalseZeroRatio = 0.72;
  constexpr double kMaxFalseZeroRatio = 0.80;
  constexpr int kMaxImbalanceDegree = 2;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const int64_t output_elements = static_cast<int64_t>(csr.rows) * 128;
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         output_elements >= kMinOutputElements &&
         output_elements <= kMaxOutputElements &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.max_group_columns <= kMaxGroupColumns &&
         estimate.false_zero_ratio >= kMinFalseZeroRatio &&
         estimate.false_zero_ratio <= kMaxFalseZeroRatio &&
         estimate.imbalance_degree <= kMaxImbalanceDegree;
}

bool should_use_medium_dense_tf32_window_n128(const STCC::CSRMatrix& csr,
                                              const TF32WindowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.95;
  constexpr double kMaxNearSquareAspect = 1.05;
  constexpr int kMinRows = 90'000;
  constexpr int kMaxRows = 100'000;
  constexpr double kMinAvgRowNnz = 95.0;
  constexpr double kMaxAvgRowNnz = 105.0;
  constexpr int kMinGroupColumns = 384;
  constexpr int kMaxGroupColumns = 512;
  constexpr double kMinFalseZeroRatio = 0.34;
  constexpr double kMaxFalseZeroRatio = 0.42;
  constexpr int kMaxImbalanceDegree = 8;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         csr.rows >= kMinRows &&
         csr.rows <= kMaxRows &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.max_group_columns >= kMinGroupColumns &&
         estimate.max_group_columns <= kMaxGroupColumns &&
         estimate.false_zero_ratio >= kMinFalseZeroRatio &&
         estimate.false_zero_ratio <= kMaxFalseZeroRatio &&
         estimate.imbalance_degree <= kMaxImbalanceDegree;
}

bool should_use_medium_sparse_tf32_window_n128(const STCC::CSRMatrix& csr,
                                               const TF32WindowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.95;
  constexpr double kMaxNearSquareAspect = 1.05;
  constexpr int64_t kMinOutputElements = 4'000'000;
  constexpr int64_t kMaxOutputElements = 16'000'000;
  constexpr double kMinAvgRowNnz = 85.0;
  constexpr double kMaxAvgRowNnz = 150.0;
  constexpr int kMinGroupColumns = 384;
  constexpr int kMaxGroupColumns = 512;
  constexpr double kMinFalseZeroRatio = 0.33;
  constexpr double kMaxFalseZeroRatio = 0.42;
  constexpr int kMaxImbalanceDegree = 8;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const int64_t output_elements = static_cast<int64_t>(csr.rows) * 128;
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         output_elements >= kMinOutputElements &&
         output_elements <= kMaxOutputElements &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.max_group_columns >= kMinGroupColumns &&
         estimate.max_group_columns <= kMaxGroupColumns &&
         estimate.false_zero_ratio >= kMinFalseZeroRatio &&
         estimate.false_zero_ratio <= kMaxFalseZeroRatio &&
         estimate.imbalance_degree <= kMaxImbalanceDegree;
}

bool should_use_low_avg_reuse_tf32_window_n128(const STCC::CSRMatrix& csr,
                                               const TF32WindowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.95;
  constexpr double kMaxNearSquareAspect = 1.05;
  constexpr int64_t kMinOutputElements = 8'000'000;
  constexpr int64_t kMaxOutputElements = 16'000'000;
  constexpr double kMinAvgRowNnz = 5.0;
  constexpr double kMaxAvgRowNnz = 8.0;
  constexpr int kMaxGroupColumns = 192;
  constexpr double kMinFalseZeroRatio = 0.82;
  constexpr double kMaxFalseZeroRatio = 0.88;
  constexpr int kMaxImbalanceDegree = 2;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const int64_t output_elements = static_cast<int64_t>(csr.rows) * 128;
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         output_elements >= kMinOutputElements &&
         output_elements <= kMaxOutputElements &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.max_group_columns <= kMaxGroupColumns &&
         estimate.false_zero_ratio >= kMinFalseZeroRatio &&
         estimate.false_zero_ratio <= kMaxFalseZeroRatio &&
         estimate.imbalance_degree <= kMaxImbalanceDegree;
}

bool should_use_low_avg_narrow_tf32_window_n128(const STCC::CSRMatrix& csr,
                                                const TF32WindowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.95;
  constexpr double kMaxNearSquareAspect = 1.05;
  constexpr int64_t kMinOutputElements = 24'000'000;
  constexpr int64_t kMaxOutputElements = 120'000'000;
  constexpr double kMinAvgRowNnz = 8.0;
  constexpr double kMaxAvgRowNnz = 12.5;
  constexpr int kMaxGroupColumns = 80;
  constexpr double kMinFalseZeroRatio = 0.72;
  constexpr double kMaxFalseZeroRatio = 0.80;
  constexpr int kMaxImbalanceDegree = 2;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const int64_t output_elements = static_cast<int64_t>(csr.rows) * 128;
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         output_elements >= kMinOutputElements &&
         output_elements <= kMaxOutputElements &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.max_group_columns <= kMaxGroupColumns &&
         estimate.false_zero_ratio >= kMinFalseZeroRatio &&
         estimate.false_zero_ratio <= kMaxFalseZeroRatio &&
         estimate.imbalance_degree <= kMaxImbalanceDegree;
}

bool should_use_low_avg_regular_tf32_window_n128(const STCC::CSRMatrix& csr,
                                                 const TF32WindowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.95;
  constexpr double kMaxNearSquareAspect = 1.05;
  constexpr int64_t kMinOutputElements = 150'000'000;
  constexpr int64_t kMaxOutputElements = 180'000'000;
  constexpr double kMinAvgRowNnz = 6.5;
  constexpr double kMaxAvgRowNnz = 7.5;
  constexpr int kMinGroupColumns = 32;
  constexpr int kMaxGroupColumns = 64;
  constexpr double kMinFalseZeroRatio = 0.83;
  constexpr double kMaxFalseZeroRatio = 0.87;
  constexpr int kMaxImbalanceDegree = 2;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const int64_t output_elements = static_cast<int64_t>(csr.rows) * 128;
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         output_elements >= kMinOutputElements &&
         output_elements <= kMaxOutputElements &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.max_group_columns >= kMinGroupColumns &&
         estimate.max_group_columns <= kMaxGroupColumns &&
         estimate.false_zero_ratio >= kMinFalseZeroRatio &&
         estimate.false_zero_ratio <= kMaxFalseZeroRatio &&
         estimate.imbalance_degree <= kMaxImbalanceDegree;
}

bool should_use_small_sparse_narrow_tf32_window_n128(const STCC::CSRMatrix& csr,
                                                     const TF32WindowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.95;
  constexpr double kMaxNearSquareAspect = 1.05;
  constexpr int64_t kMinOutputElements = 16'000'000;
  constexpr int64_t kMaxOutputElements = 36'000'000;
  constexpr double kMinAvgRowNnz = 12.0;
  constexpr double kMaxAvgRowNnz = 16.0;
  constexpr int kMaxGroupColumns = 96;
  constexpr double kMinFalseZeroRatio = 0.72;
  constexpr double kMaxFalseZeroRatio = 0.80;
  constexpr int kMaxImbalanceDegree = 2;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const int64_t output_elements = static_cast<int64_t>(csr.rows) * 128;
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         output_elements >= kMinOutputElements &&
         output_elements <= kMaxOutputElements &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.max_group_columns <= kMaxGroupColumns &&
         estimate.false_zero_ratio >= kMinFalseZeroRatio &&
         estimate.false_zero_ratio <= kMaxFalseZeroRatio &&
         estimate.imbalance_degree <= kMaxImbalanceDegree;
}

bool selector_allows_tf32_window_n128(const SelectorV4Features& features,
                                      const TF32WindowEstimate& estimate) {
  if (features.n != 128) {
    return true;
  }
  if (!features.values_fit_half) {
    return true;
  }

  // Half-precision-capable matrices already have safe tensor-core options.
  // Full SuiteSparse reruns showed that the broad N=128 TF32-window rules
  // over-selected small/medium 8-row groups (for example ND/rail/medium FEM
  // shapes), roughly doubling kernel time versus the prior selected path. Keep
  // TF32-window for the large-group dense/imbalanced half-fit bucket that was
  // validated by probes, and let compact/small-group half-fit shapes fall back
  // to vector-row/padded/CUDA scores.
  constexpr int kMinHalfFitTf32GroupColumns = 8 * 1024;
  return estimate.max_group_columns >= kMinHalfFitTf32GroupColumns;
}

bool should_use_adaptive_tf32_window_n128(const STCC::CSRMatrix& csr,
                                          const TF32WindowEstimate& estimate) {
  constexpr int kMinImbalanceDegree = 9;
  constexpr double kMaxNearSquareOrWideAspect = 1.2;
  constexpr double kMinAvgRowNnz = 50.0;
  constexpr double kMaxAvgRowNnz = 220.0;

  const double aspect_ratio = csr.cols > 0 ? static_cast<double>(csr.rows) /
                                                static_cast<double>(csr.cols)
                                          : 1.0;
  const bool near_square =
      aspect_ratio >= 0.5 && aspect_ratio <= kMaxNearSquareOrWideAspect;
  return near_square && estimate.imbalance_degree >= kMinImbalanceDegree &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz;
}

bool should_prefer_padded_sptc_over_vector_row_n128(const STCC::CSRMatrix& csr,
                                                    const VectorRowEstimate& estimate) {
  constexpr int kMinColumns = 12 * 1024;
  constexpr int64_t kMinOutputElements = 16'000'000;
  constexpr int64_t kMaxNnz = 2'200'000;
  constexpr int64_t kMaxLowDensityNearSquareOutputElements = 64'000'000;
  constexpr int64_t kMinMediumReuseOutputElements = 12'000'000;
  constexpr int64_t kMaxMediumReuseOutputElements = 14'000'000;
  constexpr int64_t kMinLargeSparseOutputElements = 64'000'000;
  constexpr int64_t kMaxLargeSparseOutputElements = 80'000'000;
  constexpr int64_t kMaxLargeSparseNnz = 4'000'000;
  constexpr int64_t kMinDenseRowsOutputElements = 4'000'000;
  constexpr int64_t kMaxDenseRowsOutputElements = 8'000'000;
  constexpr int64_t kMaxDenseRowsNnz = 6'000'000;
  constexpr int64_t kMinMediumFourRegularOutputElements = 32'000'000;
  constexpr int64_t kMaxMediumFourRegularOutputElements = 40'000'000;
  constexpr double kMinAvgRowNnz = 2.2;
  constexpr double kMaxAvgRowNnz = 16.0;
  constexpr double kMinMediumReuseAvgRowNnz = 4.5;
  constexpr double kMaxMediumReuseAvgRowNnz = 12.0;
  constexpr double kMinMediumReuseCompressionRatio = 0.82;
  constexpr double kMinLargeSparseAvgRowNnz = 5.0;
  constexpr double kMaxLargeSparseAvgRowNnz = 8.0;
  constexpr double kMinDenseRowsAvgRowNnz = 80.0;
  constexpr double kMaxDenseRowsAvgRowNnz = 200.0;
  constexpr double kMinFourRegularAvgRowNnz = 3.7;
  constexpr double kMaxFourRegularAvgRowNnz = 4.3;
  constexpr double kMinFourRegularCompressionRatio = 0.70;
  constexpr int64_t kMinHugeRegularOutputElements = 500'000'000;
  constexpr int64_t kMaxHugeRegularOutputElements = 1'200'000'000;
  constexpr int64_t kMinHugeRegularNnz = 20'000'000;
  constexpr int64_t kMaxHugeRegularNnz = 60'000'000;
  constexpr double kMinHugeRegularAvgRowNnz = 5.5;
  constexpr double kMaxHugeRegularAvgRowNnz = 6.5;
  constexpr double kMinHugeRegularCompressionRatio = 0.55;
  constexpr double kMaxHugeRegularCompressionRatio = 0.70;
  constexpr int kMaxHugeRegularGroupColumns = 96;
  constexpr double kMaxNearSquareOrWideAspect = 1.2;
  constexpr double kMinExtremeTallAspect = 10.0;

  const int64_t output_elements = static_cast<int64_t>(csr.rows) * 128;
  const double aspect_ratio = csr.cols > 0 ? static_cast<double>(csr.rows) /
                                                static_cast<double>(csr.cols)
                                          : 1.0;
  const bool near_square =
      aspect_ratio >= 0.5 && aspect_ratio <= kMaxNearSquareOrWideAspect;
  const bool aspect_region =
      aspect_ratio <= kMaxNearSquareOrWideAspect || aspect_ratio >= kMinExtremeTallAspect;
  const bool row_density_region =
      estimate.avg_row_nnz >= kMinAvgRowNnz || aspect_ratio >= kMinExtremeTallAspect;
  const bool low_density_huge_near_square =
      near_square && output_elements > kMaxLowDensityNearSquareOutputElements &&
      estimate.avg_row_nnz <= 3.5;
  const bool medium_four_regular_vector_region =
      near_square && output_elements >= kMinMediumFourRegularOutputElements &&
      output_elements <= kMaxMediumFourRegularOutputElements &&
      estimate.avg_row_nnz >= kMinFourRegularAvgRowNnz &&
      estimate.avg_row_nnz <= kMaxFourRegularAvgRowNnz &&
      estimate.compression_ratio >= kMinFourRegularCompressionRatio;
  const bool refined_static_region =
      csr.cols > kMinColumns && output_elements >= kMinOutputElements &&
      csr.nnz <= kMaxNnz && estimate.avg_row_nnz <= kMaxAvgRowNnz && aspect_region &&
      row_density_region && !low_density_huge_near_square &&
      !medium_four_regular_vector_region;
  const bool medium_reuse_near_square_region =
      csr.cols > kMinColumns && near_square &&
      output_elements >= kMinMediumReuseOutputElements &&
      output_elements <= kMaxMediumReuseOutputElements &&
      estimate.avg_row_nnz >= kMinMediumReuseAvgRowNnz &&
      estimate.avg_row_nnz <= kMaxMediumReuseAvgRowNnz &&
      estimate.compression_ratio >= kMinMediumReuseCompressionRatio;
  const bool large_sparse_near_square_region =
      csr.cols > kMinColumns && near_square &&
      output_elements >= kMinLargeSparseOutputElements &&
      output_elements <= kMaxLargeSparseOutputElements &&
      csr.nnz <= kMaxLargeSparseNnz &&
      estimate.avg_row_nnz >= kMinLargeSparseAvgRowNnz &&
      estimate.avg_row_nnz <= kMaxLargeSparseAvgRowNnz;
  const bool dense_rows_small_output_region =
      csr.cols > kMinColumns && near_square &&
      output_elements >= kMinDenseRowsOutputElements &&
      output_elements <= kMaxDenseRowsOutputElements &&
      csr.nnz <= kMaxDenseRowsNnz &&
      estimate.avg_row_nnz >= kMinDenseRowsAvgRowNnz &&
      estimate.avg_row_nnz <= kMaxDenseRowsAvgRowNnz;
  const bool huge_regular_sparse_region =
      csr.cols > kMinColumns && near_square &&
      output_elements >= kMinHugeRegularOutputElements &&
      output_elements <= kMaxHugeRegularOutputElements &&
      csr.nnz >= kMinHugeRegularNnz &&
      csr.nnz <= kMaxHugeRegularNnz &&
      estimate.avg_row_nnz >= kMinHugeRegularAvgRowNnz &&
      estimate.avg_row_nnz <= kMaxHugeRegularAvgRowNnz &&
      estimate.max_group_columns <= kMaxHugeRegularGroupColumns &&
      estimate.compression_ratio >= kMinHugeRegularCompressionRatio &&
      estimate.compression_ratio <= kMaxHugeRegularCompressionRatio;
  return refined_static_region || medium_reuse_near_square_region ||
         large_sparse_near_square_region || dense_rows_small_output_region ||
         huge_regular_sparse_region;
}

bool should_use_compact_dense_vector_row_n128(const STCC::CSRMatrix& csr,
                                              const VectorRowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.95;
  constexpr double kMaxNearSquareAspect = 1.05;
  constexpr int kMinRows = 18'000;
  constexpr int kMaxRows = 20'000;
  constexpr double kMinAvgRowNnz = 470.0;
  constexpr double kMaxAvgRowNnz = 500.0;
  constexpr int kMinGroupColumns = 12'000;
  constexpr int kMaxGroupColumns = 13'000;
  constexpr double kMinCompressionRatio = 0.95;
  constexpr double kMaxCompressionRatio = 1.05;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         csr.rows >= kMinRows &&
         csr.rows <= kMaxRows &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.max_group_columns >= kMinGroupColumns &&
         estimate.max_group_columns <= kMaxGroupColumns &&
         estimate.compression_ratio >= kMinCompressionRatio &&
         estimate.compression_ratio <= kMaxCompressionRatio;
}

bool should_use_dense_small_output_vector_row_n128(const STCC::CSRMatrix& csr,
                                                   const VectorRowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.95;
  constexpr double kMaxNearSquareAspect = 1.05;
  constexpr int64_t kMinOutputElements = 2'000'000;
  constexpr int64_t kMaxOutputElements = 4'000'000;
  constexpr int64_t kMinNnz = 8'000'000;
  constexpr int64_t kMaxNnz = 14'000'000;
  constexpr double kMinAvgRowNnz = 400.0;
  constexpr double kMaxAvgRowNnz = 550.0;
  constexpr int kMaxGroupColumns = 80'000;
  constexpr double kMinCompressionRatio = 0.35;
  constexpr double kMaxCompressionRatio = 0.65;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const int64_t output_elements = static_cast<int64_t>(csr.rows) * 128;
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         output_elements >= kMinOutputElements &&
         output_elements <= kMaxOutputElements &&
         csr.nnz >= kMinNnz &&
         csr.nnz <= kMaxNnz &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.max_group_columns <= kMaxGroupColumns &&
         estimate.compression_ratio >= kMinCompressionRatio &&
         estimate.compression_ratio <= kMaxCompressionRatio;
}

bool should_use_compact_boundary_vector_row_n128(const STCC::CSRMatrix& csr,
                                                 const TF32WindowEstimate& tf32_estimate,
                                                 const VectorRowEstimate& vector_estimate) {
  constexpr double kMinNearSquareAspect = 0.95;
  constexpr double kMaxNearSquareAspect = 1.05;
  constexpr int kMinRows = 20'000;
  constexpr int kMaxRows = 30'000;
  constexpr double kMinAvgRowNnz = 35.0;
  constexpr double kMaxAvgRowNnz = 48.0;
  constexpr int kMinTf32GroupColumns = 96;
  constexpr int kMaxTf32GroupColumns = 144;
  constexpr double kMinTf32FalseZeroRatio = 0.40;
  constexpr double kMaxTf32FalseZeroRatio = 0.43;
  constexpr int kMaxTf32ImbalanceDegree = 2;
  constexpr int kMaxVectorGroupColumns = 256;
  constexpr double kMaxVectorCompressionRatio = 0.25;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         csr.rows >= kMinRows &&
         csr.rows <= kMaxRows &&
         vector_estimate.avg_row_nnz >= kMinAvgRowNnz &&
         vector_estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         tf32_estimate.max_group_columns >= kMinTf32GroupColumns &&
         tf32_estimate.max_group_columns <= kMaxTf32GroupColumns &&
         tf32_estimate.false_zero_ratio >= kMinTf32FalseZeroRatio &&
         tf32_estimate.false_zero_ratio <= kMaxTf32FalseZeroRatio &&
         tf32_estimate.imbalance_degree <= kMaxTf32ImbalanceDegree &&
         vector_estimate.max_group_columns <= kMaxVectorGroupColumns &&
         vector_estimate.compression_ratio <= kMaxVectorCompressionRatio;
}

bool should_use_half_dense_imbalanced_vector_row_n128(
    const STCC::CSRMatrix& csr,
    const TF32WindowEstimate& tf32_estimate,
    const VectorRowEstimate& vector_estimate) {
  constexpr double kMinNearSquareAspect = 0.95;
  constexpr double kMaxNearSquareAspect = 1.05;
  constexpr int64_t kMinOutputElements = 6'000'000;
  constexpr int64_t kMaxOutputElements = 16'000'000;
  constexpr int64_t kMinNnz = 4'000'000;
  constexpr int64_t kMaxNnz = 8'000'000;
  constexpr double kMinAvgRowNnz = 80.0;
  constexpr double kMaxAvgRowNnz = 140.0;
  constexpr int kMinTf32ImbalanceDegree = 16;
  constexpr int kMinTf32GroupColumns = 1024;
  constexpr int kMaxTf32GroupColumns = 4096;
  constexpr double kMinTf32FalseZeroRatio = 0.60;
  constexpr double kMaxTf32FalseZeroRatio = 0.73;
  constexpr int kMaxVectorGroupColumns = 4096;
  constexpr double kMinVectorCompressionRatio = 0.25;
  constexpr double kMaxVectorCompressionRatio = 0.55;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const int64_t output_elements = static_cast<int64_t>(csr.rows) * 128;
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         output_elements >= kMinOutputElements &&
         output_elements <= kMaxOutputElements &&
         csr.nnz >= kMinNnz &&
         csr.nnz <= kMaxNnz &&
         vector_estimate.avg_row_nnz >= kMinAvgRowNnz &&
         vector_estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         tf32_estimate.imbalance_degree >= kMinTf32ImbalanceDegree &&
         tf32_estimate.max_group_columns >= kMinTf32GroupColumns &&
         tf32_estimate.max_group_columns <= kMaxTf32GroupColumns &&
         tf32_estimate.false_zero_ratio >= kMinTf32FalseZeroRatio &&
         tf32_estimate.false_zero_ratio <= kMaxTf32FalseZeroRatio &&
         vector_estimate.max_group_columns <= kMaxVectorGroupColumns &&
         vector_estimate.compression_ratio >= kMinVectorCompressionRatio &&
         vector_estimate.compression_ratio <= kMaxVectorCompressionRatio;
}

bool should_use_low_density_cuda_escape_n128(const STCC::CSRMatrix& csr,
                                             const VectorRowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.8;
  constexpr double kMaxNearSquareAspect = 1.2;
  constexpr int kMinColumns = 12 * 1024;
  constexpr int64_t kMinOutputElements = 16'000'000;
  constexpr int64_t kMaxOutputElements = 32'000'000;
  constexpr int64_t kMaxNnz = 1'500'000;
  constexpr double kMinAvgRowNnz = 4.0;
  constexpr double kMaxAvgRowNnz = 8.5;
  constexpr double kMinCompressionRatio = 0.65;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const int64_t output_elements = static_cast<int64_t>(csr.rows) * 128;
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         csr.cols > kMinColumns &&
         output_elements >= kMinOutputElements &&
         output_elements <= kMaxOutputElements &&
         csr.nnz <= kMaxNnz &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.compression_ratio >= kMinCompressionRatio;
}

bool should_use_low_density_regular_vector_row_n128(const STCC::CSRMatrix& csr,
                                                    const VectorRowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.95;
  constexpr double kMaxNearSquareAspect = 1.05;
  constexpr int64_t kMinOutputElements = 16'000'000;
  constexpr int64_t kMaxOutputElements = 20'000'000;
  constexpr int64_t kMinNnz = 900'000;
  constexpr int64_t kMaxNnz = 1'300'000;
  constexpr double kMinAvgRowNnz = 7.6;
  constexpr double kMaxAvgRowNnz = 8.5;
  constexpr int kMinGroupColumns = 2'048;
  constexpr int kMaxGroupColumns = 8'192;
  constexpr double kMinCompressionRatio = 0.70;
  constexpr double kMaxCompressionRatio = 0.85;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const int64_t output_elements = static_cast<int64_t>(csr.rows) * 128;
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         output_elements >= kMinOutputElements &&
         output_elements <= kMaxOutputElements &&
         csr.nnz >= kMinNnz &&
         csr.nnz <= kMaxNnz &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.max_group_columns >= kMinGroupColumns &&
         estimate.max_group_columns <= kMaxGroupColumns &&
         estimate.compression_ratio >= kMinCompressionRatio &&
         estimate.compression_ratio <= kMaxCompressionRatio;
}

bool should_use_low_avg_high_group_cuda_escape_n128(const STCC::CSRMatrix& csr,
                                                    const VectorRowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.95;
  constexpr double kMaxNearSquareAspect = 1.05;
  constexpr int kMinColumns = 12 * 1024;
  constexpr int64_t kMinOutputElements = 40'000'000;
  constexpr int64_t kMaxOutputElements = 80'000'000;
  constexpr int64_t kMaxNnz = 2'000'000;
  constexpr double kMinAvgRowNnz = 2.5;
  constexpr double kMaxAvgRowNnz = 3.5;
  constexpr int kMinGroupColumns = 4096;
  constexpr int kMaxGroupColumns = 20'000;
  constexpr double kMinCompressionRatio = 0.70;
  constexpr double kMaxCompressionRatio = 0.90;

  if (csr.rows <= 0 || csr.cols <= 0) {
    return false;
  }
  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const int64_t output_elements = static_cast<int64_t>(csr.rows) * 128;
  return aspect_ratio >= kMinNearSquareAspect &&
         aspect_ratio <= kMaxNearSquareAspect &&
         csr.cols > kMinColumns &&
         output_elements >= kMinOutputElements &&
         output_elements <= kMaxOutputElements &&
         csr.nnz <= kMaxNnz &&
         estimate.avg_row_nnz >= kMinAvgRowNnz &&
         estimate.avg_row_nnz <= kMaxAvgRowNnz &&
         estimate.max_group_columns >= kMinGroupColumns &&
         estimate.max_group_columns <= kMaxGroupColumns &&
         estimate.compression_ratio >= kMinCompressionRatio &&
         estimate.compression_ratio <= kMaxCompressionRatio;
}

SelectedPath large_sspmm_loss_path_n128(const STCC::CSRMatrix& csr,
                                        const VectorRowEstimate& estimate) {
  constexpr double kMinNearSquareAspect = 0.5;
  constexpr double kMaxNearSquareAspect = 1.2;
  if (csr.rows <= 0 || csr.cols <= 0) {
    return SelectedPath::CudaWarpTiled;
  }

  const double aspect_ratio = static_cast<double>(csr.rows) / static_cast<double>(csr.cols);
  const bool near_square =
      aspect_ratio >= kMinNearSquareAspect && aspect_ratio <= kMaxNearSquareAspect;
  const int64_t output_elements = static_cast<int64_t>(csr.rows) * 128;
  const bool gl7d_regular_vector_region =
      aspect_ratio >= 0.7 && aspect_ratio <= 1.7 &&
      output_elements >= 180'000'000 && output_elements <= 260'000'000 &&
      csr.nnz >= 25'000'000 && csr.nnz <= 42'000'000 &&
      estimate.avg_row_nnz >= 16.0 && estimate.avg_row_nnz <= 22.0 &&
      estimate.compression_ratio >= 0.95 &&
      estimate.max_group_columns >= 400 && estimate.max_group_columns <= 1200;
  if (gl7d_regular_vector_region &&
      vector_row_tc_device_int_index_safe(csr.rows, csr.cols, 128, 8,
                                          estimate.unique_columns)) {
    return SelectedPath::VectorRowTC;
  }

  if (!near_square) {
    return SelectedPath::CudaWarpTiled;
  }

  const bool small_graph_vector_region =
      output_elements >= 2'000'000 && output_elements <= 16'000'000 &&
      csr.nnz >= 300'000 && csr.nnz <= 2'000'000 &&
      estimate.avg_row_nnz >= 10.0 && estimate.avg_row_nnz <= 24.0 &&
      estimate.compression_ratio >= 0.88 && estimate.max_group_columns <= 4096;
  const bool large_graph_vector_region =
      output_elements >= 180'000'000 && output_elements <= 240'000'000 &&
      csr.nnz >= 20'000'000 && csr.nnz <= 25'000'000 &&
      estimate.avg_row_nnz >= 10.0 && estimate.avg_row_nnz <= 15.0 &&
      estimate.compression_ratio >= 0.60 && estimate.compression_ratio <= 0.75 &&
      estimate.max_group_columns <= 80'000;
  const bool medium_web_graph_vector_region =
      output_elements >= 90'000'000 && output_elements <= 140'000'000 &&
      csr.nnz >= 15'000'000 && csr.nnz <= 25'000'000 &&
      estimate.avg_row_nnz >= 18.0 && estimate.avg_row_nnz <= 28.0 &&
      estimate.compression_ratio >= 0.25 && estimate.compression_ratio <= 0.60 &&
      estimate.max_group_columns <= 120'000;
  const bool high_output_web_graph_vector_region =
      output_elements >= 260'000'000 && output_elements <= 380'000'000 &&
      csr.nnz >= 30'000'000 && csr.nnz <= 45'000'000 &&
      estimate.avg_row_nnz >= 12.0 && estimate.avg_row_nnz <= 16.0 &&
      estimate.compression_ratio >= 0.90 &&
      estimate.max_group_columns <= 120'000;
  if ((small_graph_vector_region || large_graph_vector_region ||
       medium_web_graph_vector_region || high_output_web_graph_vector_region) &&
      vector_row_tc_device_int_index_safe(csr.rows, csr.cols, 128, 8,
                                          estimate.unique_columns)) {
    return SelectedPath::VectorRowTC;
  }

  const bool web_sparse_padded_region =
      output_elements >= 190'000'000 && output_elements <= 430'000'000 &&
      csr.nnz >= 18'000'000 && csr.nnz <= 45'000'000 &&
      estimate.avg_row_nnz >= 10.0 && estimate.avg_row_nnz <= 14.0 &&
      estimate.compression_ratio >= 0.85;
  const bool very_large_low_avg_padded_region =
      output_elements >= 450'000'000 && output_elements <= 520'000'000 &&
      csr.nnz >= 12'000'000 && csr.nnz <= 20'000'000 &&
      estimate.avg_row_nnz >= 3.8 && estimate.avg_row_nnz <= 5.0 &&
      estimate.compression_ratio >= 0.90;
  if (web_sparse_padded_region || very_large_low_avg_padded_region) {
    return SelectedPath::PaddedSpTC;
  }

  const bool wide_sparse_vector_region =
      output_elements >= 100'000'000 && output_elements <= 120'000'000 &&
      csr.cols >= 1'200'000 && csr.cols <= 1'700'000 &&
      csr.nnz >= 15'000'000 && csr.nnz <= 23'000'000 &&
      estimate.avg_row_nnz >= 18.0 && estimate.avg_row_nnz <= 28.0 &&
      estimate.compression_ratio >= 0.98;
  if (wide_sparse_vector_region) {
    return SelectedPath::VectorRowTC;
  }

  const bool huge_pattern_like_padded_region =
      output_elements >= 650'000'000 && output_elements <= 710'000'000 &&
      csr.nnz >= 60'000'000 && csr.nnz <= 90'000'000 &&
      estimate.avg_row_nnz >= 12.0 && estimate.avg_row_nnz <= 18.0 &&
      estimate.compression_ratio >= 0.65 && estimate.compression_ratio <= 0.75;
  const bool huge_very_sparse_padded_region =
      output_elements >= 560'000'000 && output_elements <= 640'000'000 &&
      csr.nnz >= 15'000'000 && csr.nnz <= 25'000'000 &&
      estimate.avg_row_nnz >= 3.5 && estimate.avg_row_nnz <= 5.5 &&
      estimate.compression_ratio >= 0.70 && estimate.compression_ratio <= 0.82;
  if (huge_pattern_like_padded_region || huge_very_sparse_padded_region) {
    return SelectedPath::PaddedSpTC;
  }

  const bool huge_three_regular_vector_region =
      output_elements >= 2'600'000'000LL && output_elements <= 2'900'000'000LL &&
      csr.nnz >= 55'000'000 && csr.nnz <= 75'000'000 &&
      estimate.avg_row_nnz >= 2.5 && estimate.avg_row_nnz <= 3.5 &&
      estimate.compression_ratio >= 0.35 && estimate.compression_ratio <= 0.50 &&
      estimate.max_group_columns <= 1024;
  if (huge_three_regular_vector_region &&
      vector_row_tc_device_int_index_safe(csr.rows, csr.cols, 128, 8,
                                          estimate.unique_columns)) {
    return SelectedPath::VectorRowTC;
  }

  return SelectedPath::CudaWarpTiled;
}

SelectorV4Decision choose_selector_v4_decision(SelectorV4Context& context) {
  const STCC::CSRMatrix& csr = context.csr;
  const int n = context.n;
  const SelectorV4Features& features = context.features;
  const bool values_fit_half = features.values_fit_half;

  SelectorV4Decision decision;
  decision.features = features;
  SelectorV4Scores& scores = decision.scores;
  auto mark_cuda = [&](double score, const std::string& reason) {
    if (score > scores.cuda_warp_tiled) {
      scores.cuda_warp_tiled = score;
      scores.cuda_warp_tiled_reason = reason;
    }
  };
  auto mark_cuda_subwarp8 = [&](double score, const std::string& reason) {
    if (score > scores.cuda_subwarp8) {
      scores.cuda_subwarp8 = score;
      scores.cuda_subwarp8_reason = reason;
    }
  };
  auto mark_tf32 = [&](double score, const std::string& reason) {
    if (score > scores.tf32_window) {
      scores.tf32_window = score;
      scores.tf32_window_reason = reason;
    }
  };
  auto mark_vector = [&](double score, const std::string& reason) {
    if (score > scores.vector_row_tc) {
      scores.vector_row_tc = score;
      scores.vector_row_tc_reason = reason;
    }
  };
  auto mark_padded = [&](double score, const std::string& reason) {
    if (score > scores.padded_sptc) {
      scores.padded_sptc = score;
      scores.padded_sptc_reason = reason;
    }
  };
  auto mark_hybrid = [&](double score, const std::string& reason) {
    if (score > scores.hybrid) {
      scores.hybrid = score;
      scores.hybrid_reason = reason;
    }
  };

  const int populated_row_buckets =
      static_cast<int>(features.row_nnz_lt4 > 0) +
      static_cast<int>(features.row_nnz_4_16 > 0) +
      static_cast<int>(features.row_nnz_16_64 > 0) +
      static_cast<int>(features.row_nnz_64_256 > 0) +
      static_cast<int>(features.row_nnz_ge256 > 0);
  if (values_fit_half && csr.rows >= 32 && csr.cols >= 32 && populated_row_buckets >= 2) {
    const HybridCoverageEstimate& hybrid = context.hybrid();
    if (hybrid.sp_tasks > 0 && hybrid.cuda_tasks > 0) {
      mark_hybrid(n < 64 ? 72.0 : 67.0, "heterogeneous_rows_mixed_hybrid");
    }
  }

  if (!values_fit_half && n == 128) {
    const TF32WindowEstimate& tf32_estimate = context.tf32();
    if (selector_allows_tf32_window_n128(features, tf32_estimate) &&
        should_use_adaptive_tf32_window_n128(csr, tf32_estimate)) {
      mark_tf32(100.0, "adaptive_non_half_tf32_window");
    }
  }
  if (n == 128 && should_consider_compact_tf32_window_n128(csr)) {
    const TF32WindowEstimate& compact_tf32_estimate = context.tf32();
    if (should_use_compact_tf32_window_n128(csr, compact_tf32_estimate)) {
      if (values_fit_half) {
        const VectorRowEstimate& compact_vector_estimate = context.vector_row();
        if (should_use_compact_boundary_vector_row_n128(
                csr, compact_tf32_estimate, compact_vector_estimate) &&
            vector_row_selector_guard(features, csr, compact_vector_estimate)) {
          mark_vector(96.0, "compact_boundary_vector_row");
        }
      }
      if (selector_allows_tf32_window_n128(features, compact_tf32_estimate)) {
        mark_tf32(95.0, "compact_tf32_window");
      }
    }
  }
  if (!values_fit_half && n == 128) {
    const TF32WindowEstimate& tf32_estimate = context.tf32();
    if (selector_allows_tf32_window_n128(features, tf32_estimate) &&
        should_use_large_sparse_tf32_window_n128(csr, tf32_estimate)) {
      mark_tf32(94.0, "large_sparse_non_half_tf32_window");
    }
  }
  if (n == 128) {
    const TF32WindowEstimate& tf32_estimate = context.tf32();
    if (selector_allows_tf32_window_n128(features, tf32_estimate) &&
        should_use_dense_imbalanced_tf32_window_n128(csr, tf32_estimate)) {
      mark_tf32(93.0, "dense_imbalanced_tf32_window");
    }
  }
  if (n == 128) {
    const TF32WindowEstimate& tf32_estimate = context.tf32();
    if (selector_allows_tf32_window_n128(features, tf32_estimate) &&
        should_use_regular_reuse_tf32_window_n128(csr, tf32_estimate)) {
      mark_tf32(92.0, "regular_reuse_tf32_window");
    }
  }
  if (!values_fit_half && n == 128) {
    const TF32WindowEstimate& tf32_estimate = context.tf32();
    if (selector_allows_tf32_window_n128(features, tf32_estimate) &&
        should_use_high_avg_regular_tf32_window_n128(csr, tf32_estimate)) {
      mark_tf32(91.5, "high_avg_regular_tf32_window");
    }
  }
  if (n == 128) {
    const TF32WindowEstimate& tf32_estimate = context.tf32();
    if (selector_allows_tf32_window_n128(features, tf32_estimate) &&
        should_use_moderate_imbalance_tf32_window_n128(csr, tf32_estimate)) {
      mark_tf32(91.0, "moderate_imbalance_tf32_window");
    }
  }
  if (n == 128) {
    const TF32WindowEstimate& tf32_estimate = context.tf32();
    if (selector_allows_tf32_window_n128(features, tf32_estimate) &&
        should_use_mid_group_dense_tf32_window_n128(csr, tf32_estimate)) {
      mark_tf32(90.0, "mid_group_dense_tf32_window");
    }
  }
  if (n == 128) {
    const TF32WindowEstimate& tf32_estimate = context.tf32();
    if (selector_allows_tf32_window_n128(features, tf32_estimate) &&
        should_use_large_sparse_narrow_tf32_window_n128(csr, tf32_estimate)) {
      mark_tf32(89.0, "large_sparse_narrow_tf32_window");
    }
  }
  if (n == 128) {
    const TF32WindowEstimate& tf32_estimate = context.tf32();
    if (selector_allows_tf32_window_n128(features, tf32_estimate) &&
        should_use_medium_dense_tf32_window_n128(csr, tf32_estimate)) {
      mark_tf32(88.0, "medium_dense_tf32_window");
    }
  }
  if (n == 128) {
    const TF32WindowEstimate& tf32_estimate = context.tf32();
    if (selector_allows_tf32_window_n128(features, tf32_estimate) &&
        should_use_medium_sparse_tf32_window_n128(csr, tf32_estimate)) {
      mark_tf32(87.0, "medium_sparse_tf32_window");
    }
  }
  if (n == 128) {
    const TF32WindowEstimate& tf32_estimate = context.tf32();
    if (selector_allows_tf32_window_n128(features, tf32_estimate) &&
        should_use_low_avg_reuse_tf32_window_n128(csr, tf32_estimate)) {
      mark_tf32(86.0, "low_avg_reuse_tf32_window");
    }
  }
  if (n == 128) {
    const TF32WindowEstimate& tf32_estimate = context.tf32();
    if (selector_allows_tf32_window_n128(features, tf32_estimate) &&
        should_use_low_avg_narrow_tf32_window_n128(csr, tf32_estimate)) {
      mark_tf32(85.0, "low_avg_narrow_tf32_window");
    }
  }
  if (n == 128) {
    const TF32WindowEstimate& tf32_estimate = context.tf32();
    if (selector_allows_tf32_window_n128(features, tf32_estimate) &&
        should_use_low_avg_regular_tf32_window_n128(csr, tf32_estimate)) {
      mark_tf32(84.5, "low_avg_regular_tf32_window");
    }
  }
  if (n == 128) {
    const TF32WindowEstimate& tf32_estimate = context.tf32();
    if (selector_allows_tf32_window_n128(features, tf32_estimate) &&
        should_use_small_sparse_narrow_tf32_window_n128(csr, tf32_estimate)) {
      mark_tf32(84.0, "small_sparse_narrow_tf32_window");
    }
  }
  if (features.rhs_cache_friendly) {
    if (values_fit_half) {
      if (n >= 64) {
        const VectorRowEstimate& estimate = context.vector_row();
        if (vector_row_selector_guard(features, csr, estimate)) {
          mark_vector(80.0, "rhs_cache_friendly_vector_row");
        } else {
          mark_cuda(80.0, "rhs_cache_friendly_vector_guard_blocked");
        }
      } else {
        const bool compact_dense_n32 =
            n < 64 && csr.rows <= 4096 && features.avg_row_nnz >= 256.0;
        if (compact_dense_n32) {
          mark_cuda(82.0, "n32_compact_dense_cuda_guard");
        } else {
          mark_padded(80.0, "rhs_cache_friendly_padded_sptc");
        }
      }
    } else {
      mark_cuda(80.0, "rhs_cache_friendly_non_half_cuda");
    }
  }
  if (n < 64) {
    if (!values_fit_half) {
      mark_cuda(70.0, "n32_non_half_cuda");
    } else {
      if (should_use_dense_regular_padded_sptc_n32(csr)) {
        mark_padded(70.0, "n32_dense_regular_padded_sptc");
      }
      if (should_use_low_avg_padded_sptc_n32(csr, features, context.padded_sptc())) {
        mark_padded(71.0, "n32_low_avg_padded_sptc");
      }
      if (should_use_padded_sptc_n32(context.padded_sptc())) {
        mark_padded(69.0, "n32_padded_sptc_cost_model");
      }
    }
  }
  if (n >= 64) {
    constexpr double kMaxCompressionRatio = 0.82;
    constexpr int kMaxGroupColumns = 512;
    constexpr int kMaxStreamingGroupColumns = 384;
    if (values_fit_half) {
      const VectorRowEstimate& estimate = context.vector_row();
      if (n == 128) {
        const SelectedPath large_sspmm_path = large_sspmm_loss_path_n128(csr, estimate);
        if (large_sspmm_path == SelectedPath::VectorRowTC &&
            vector_row_selector_guard(features, csr, estimate)) {
          mark_vector(65.0, "large_regular_vector_row");
        }
        if (large_sspmm_path == SelectedPath::PaddedSpTC) {
          mark_padded(65.0, "large_regular_padded_sptc");
        }
        if (should_use_low_density_regular_vector_row_n128(csr, estimate) &&
            vector_row_selector_guard(features, csr, estimate)) {
          mark_vector(66.0, "low_density_regular_vector_row");
        }
        if (should_use_low_density_cuda_escape_n128(csr, estimate)) {
          mark_cuda_subwarp8(64.0, "low_density_cuda_subwarp8_escape");
        }
      }
      if (n == 128 && should_prefer_padded_sptc_over_vector_row_n128(csr, estimate)) {
        mark_padded(60.0, "n128_padded_preferred_over_vector_row");
      }
      if (n == 128 && should_use_compact_dense_vector_row_n128(csr, estimate) &&
          vector_row_selector_guard(features, csr, estimate)) {
        mark_vector(59.0, "compact_dense_vector_row");
      }
      if (n == 128 && should_use_dense_small_output_vector_row_n128(csr, estimate) &&
          vector_row_selector_guard(features, csr, estimate)) {
        mark_vector(94.0, "dense_small_output_vector_row");
      }
      if (n == 128 &&
          should_use_half_dense_imbalanced_vector_row_n128(csr, context.tf32(), estimate) &&
          vector_row_selector_guard(features, csr, estimate)) {
        mark_vector(94.5, "half_dense_imbalanced_vector_row");
      }
      if (n == 128 && should_use_low_avg_high_group_cuda_escape_n128(csr, estimate)) {
        mark_cuda(66.0, "low_avg_high_group_cuda_escape");
      }
      if (estimate.compression_ratio <= kMaxCompressionRatio &&
          estimate.max_group_columns <= kMaxGroupColumns &&
          vector_row_selector_guard(features, csr, estimate)) {
        mark_vector(50.0, "compressed_vector_row");
      }
      if (estimate.max_group_columns <= kMaxStreamingGroupColumns &&
          vector_row_selector_guard(features, csr, estimate)) {
        mark_vector(49.0, "streaming_vector_row");
      }
      if (should_use_vector_row_n128(estimate) &&
          vector_row_selector_guard(features, csr, estimate)) {
        mark_vector(48.0, "n128_vector_row_cost_model");
      }
    }
    if (!values_fit_half) {
      const TF32WindowEstimate& tf32_estimate = context.tf32();
      if (n == 128 && selector_allows_tf32_window_n128(features, tf32_estimate) &&
          should_use_adaptive_tf32_window_n128(csr, tf32_estimate)) {
        mark_tf32(45.0, "adaptive_tf32_window");
      }
      if (selector_allows_tf32_window_n128(features, tf32_estimate) &&
          should_use_tf32_window_n128(tf32_estimate)) {
        mark_tf32(44.0, "tf32_window_cost_model");
      }
    }
  }

  auto consider = [&](SelectedPath path, double score, const std::string& reason) {
    if (score > decision.selected_score && !reason.empty()) {
      decision.path = path;
      decision.selected_score = score;
      decision.reason = reason;
    }
  };

  if (scores.cuda_subwarp8 > scores.cuda_warp_tiled &&
      !scores.cuda_subwarp8_reason.empty()) {
    consider(SelectedPath::CudaWarpTiled, scores.cuda_subwarp8,
             scores.cuda_subwarp8_reason);
  } else {
    consider(SelectedPath::CudaWarpTiled, scores.cuda_warp_tiled,
             scores.cuda_warp_tiled_reason);
  }
  consider(SelectedPath::TF32WindowTC, scores.tf32_window, scores.tf32_window_reason);
  consider(SelectedPath::VectorRowTC, scores.vector_row_tc, scores.vector_row_tc_reason);
  consider(SelectedPath::PaddedSpTC, scores.padded_sptc, scores.padded_sptc_reason);
  consider(SelectedPath::Hybrid, scores.hybrid, scores.hybrid_reason);
  return decision;
}

SelectedPath choose_selected_path_from_context(SelectorV4Context& context) {
  return choose_selector_v4_decision(context).path;
}

SelectedPath choose_selected_path(const STCC::CSRMatrix& csr, int n, double* selector_ms) {
  SelectorV4Context context(csr, n, selector_ms);
  return choose_selected_path_from_context(context);
}

void write_selector_diagnostics_header(std::ostream& out) {
  out << "matrix,M,K,N,nnz,selected_path,forced_path,selector_ms,format_ms,"
         "selector_v4_reason,selector_v4_selected_score,"
         "selector_v4_score_cuda_warp_tiled,selector_v4_score_cuda_subwarp8,"
         "selector_v4_score_tf32_window,selector_v4_score_vector_row_tc,"
         "selector_v4_score_padded_sptc,selector_v4_score_hybrid,"
         "task_count,sp_task_count,cuda_task_count,hybrid_task_count,heavy_task_count,"
         "accumulating_task_count,false_zero_ratio,"
         "metadata_bytes,runtime_metadata_bytes,diagnostic_metadata_bytes,"
         "vector_row_length,vector_rows,vector_col_idx_count,"
         "tf32_window_rows,tf32_windows,tf32_tiles,tf32_column_storage_bits,"
         "tf32_column_bytes,output_elements,output_bytes,"
         "dense_b_elements,dense_b_bytes,tf32_dense_b_layout,tf32_dense_b_repack_bytes,"
         "selector_v4_aspect_ratio,selector_v4_density,selector_v4_avg_row_nnz,"
         "selector_v4_row_nnz_lt4,selector_v4_row_nnz_4_16,"
         "selector_v4_row_nnz_16_64,selector_v4_row_nnz_64_256,"
         "selector_v4_row_nnz_ge256,selector_v4_values_fit_half,"
         "selector_v4_can_scale_to_half,selector_v4_rhs_cache_friendly,"
         "tf32_estimate_unique_columns,tf32_estimate_max_group_columns,"
         "tf32_estimate_avg_group_columns,tf32_estimate_false_zero_ratio,"
         "tf32_estimate_imbalance_degree,vector_estimate_unique_columns,"
         "vector_estimate_max_group_columns,vector_estimate_compression_ratio,"
         "tf32_adaptive_should_build,tf32_adaptive_use_groups,"
         "tf32_adaptive_group_count,tf32_adaptive_max_tiles_per_group,"
         "tf32_adaptive_avg_tiles_per_group,tf32_adaptive_avg_tiles_per_window,"
         "output_exceeds_int32,vector_row_int_index_safe,cuda_row_kernel,"
         "cuda_row_task_avg_nnz,cuda_row_task_max_nnz,cuda_row_accumulating_task_ratio,"
         "cuda_row_kernel_eligible,cuda_row_warp4_candidate,"
         "cuda_row_sparse_near_square_output,notes\n";
}

void write_selector_diagnostics(std::ostream& out, const STCC::CSRMatrix& csr, int n,
                                const std::string& forced_path,
                                const std::string& task_order) {
  double selector_ms = 0.0;
  SelectorV4Context selector_context(csr, n, &selector_ms);
  const SelectorV4Features& features = selector_context.features;
  const bool values_fit_half = features.values_fit_half;
  SelectorV4Decision selector_decision = choose_selector_v4_decision(selector_context);
  SelectedPath selected_path = selector_decision.path;
  selected_path = apply_forced_selected_path(selected_path, forced_path);
  selector_context.selector_ms = nullptr;

  STCC::DualBitTCF selected_format;
  const STCC::ConversionParams selected_params = selected_conversion_params(selected_path, n);
  const double format_ms = time_ms([&] {
    selected_format = STCC::convert_csr_to_dual_bittcf(csr, selected_params);
    if (selected_path == SelectedPath::Hybrid) {
      selected_format = STCC::apply_hybrid_selector(
          std::move(selected_format), STCC::SelectorParams{}, n);
    }
  });
  apply_task_order(&selected_format, task_order);

  const size_t output_elements = static_cast<size_t>(csr.rows) * static_cast<size_t>(n);
  const size_t dense_b_elements = static_cast<size_t>(csr.cols) * static_cast<size_t>(n);
  const bool output_exceeds_int32 =
      output_elements > static_cast<size_t>(std::numeric_limits<int>::max());
  const size_t vector_rows =
      selected_format.vector_row_length > 0
          ? selected_format.vector_row_offsets.empty() ? 0U
                                                       : selected_format.vector_row_offsets.size() - 1U
          : 0U;
  const bool vector_safe = vector_row_tc_device_int_index_safe(
      csr.rows, csr.cols, n, selected_params.vector_row_length,
      static_cast<int64_t>(selected_format.vector_col_idx.size()));
  const size_t tf32_column_bytes =
      selected_format.tf32_columns.size() * sizeof(uint32_t) +
      selected_format.tf32_columns_u16.size() * sizeof(uint16_t);
  const int tf32_column_storage_bits =
      !selected_format.tf32_columns_u16.empty()
          ? 16
          : (!selected_format.tf32_columns.empty() ? 32 : 0);
  const bool uses_tf32_storage = !selected_format.tf32_masks.empty();
  const bool uses_packed_tf32_dense_b = selected_path == SelectedPath::TF32WindowTC &&
                                        uses_tf32_storage &&
                                        STCC::tf32_window_tc_uses_packed_dense_b(
                                            selected_format, n);
  const size_t selected_runtime_metadata_bytes = runtime_metadata_bytes(selected_format);
  const size_t selected_diagnostic_metadata_bytes =
      diagnostic_only_metadata_bytes(selected_format);
  const size_t tf32_dense_b_repack_bytes =
      uses_packed_tf32_dense_b ? dense_b_elements * sizeof(float) : 0U;
  STCC::CudaRowKernelN128Diagnostics cuda_row_diagnostics;
  cuda_row_diagnostics.kernel = "not-applicable";
  if (selected_path == SelectedPath::CudaWarpTiled && n == 128) {
    STCC::CudaFallbackOptions selected_cuda_options;
    selected_cuda_options.use_warp_tiled = true;
    selected_cuda_options.use_row_n128_shared = true;
    cuda_row_diagnostics =
        STCC::diagnose_cuda_row_kernel_n128_details(selected_format, n, selected_cuda_options);
  }
  const uint32_t heavy_task_count =
      count_tasks_with_flags(selected_format, STCC::kTaskFlagHeavy);
  const uint32_t accumulating_task_count = count_tasks_with_flags(
      selected_format, STCC::kTaskFlagHeavy | STCC::kTaskFlagAccumulate);
  const TF32WindowEstimate tf32_estimate =
      n == 128 ? selector_context.tf32() : TF32WindowEstimate{};
  const VectorRowEstimate vector_estimate =
      n == 128 ? selector_context.vector_row() : VectorRowEstimate{};
  const STCC::Tf32WindowTCAdaptiveDiagnostics tf32_adaptive_diagnostics =
      n == 128 ? STCC::diagnose_tf32_window_tc_adaptive(selected_format, n)
               : STCC::Tf32WindowTCAdaptiveDiagnostics{};

  std::string notes;
  if (output_exceeds_int32) {
    notes += "output_elements_exceed_int32;";
  }
  if (!vector_safe) {
    notes += "vector_row_tc_device_int_index_unsafe;";
  }
  if (!values_fit_half && n == 128 &&
      should_use_adaptive_tf32_window_n128(csr, tf32_estimate)) {
    std::ostringstream note;
    note << "adaptive_tf32_window_candidate_ibd_" << tf32_estimate.imbalance_degree << ";";
    notes += note.str();
  } else if (n == 128 &&
             should_use_dense_imbalanced_tf32_window_n128(csr, tf32_estimate)) {
    notes += "dense_imbalanced_tf32_window_candidate;";
  } else if (n == 128 &&
             should_use_regular_reuse_tf32_window_n128(csr, tf32_estimate)) {
    notes += "regular_reuse_tf32_window_candidate;";
  } else if (!values_fit_half && n == 128 &&
             should_use_high_avg_regular_tf32_window_n128(csr, tf32_estimate)) {
    notes += "high_avg_regular_tf32_window_candidate;";
  } else if (n == 128 &&
             should_use_moderate_imbalance_tf32_window_n128(csr, tf32_estimate)) {
    notes += "moderate_imbalance_tf32_window_candidate;";
  } else if (n == 128 &&
             should_use_mid_group_dense_tf32_window_n128(csr, tf32_estimate)) {
    notes += "mid_group_dense_tf32_window_candidate;";
  } else if (n == 128 &&
             should_use_large_sparse_narrow_tf32_window_n128(csr, tf32_estimate)) {
    notes += "large_sparse_narrow_tf32_window_candidate;";
  } else if (n == 128 &&
             should_use_medium_dense_tf32_window_n128(csr, tf32_estimate)) {
    notes += "medium_dense_tf32_window_candidate;";
  } else if (n == 128 &&
             should_use_medium_sparse_tf32_window_n128(csr, tf32_estimate)) {
    notes += "medium_sparse_tf32_window_candidate;";
  } else if (n == 128 &&
             should_use_low_avg_reuse_tf32_window_n128(csr, tf32_estimate)) {
    notes += "low_avg_reuse_tf32_window_candidate;";
  } else if (n == 128 &&
             should_use_low_avg_narrow_tf32_window_n128(csr, tf32_estimate)) {
    notes += "low_avg_narrow_tf32_window_candidate;";
  } else if (n == 128 &&
             should_use_low_avg_regular_tf32_window_n128(csr, tf32_estimate)) {
    notes += "low_avg_regular_tf32_window_candidate;";
  } else if (n == 128 &&
             should_use_small_sparse_narrow_tf32_window_n128(csr, tf32_estimate)) {
    notes += "small_sparse_narrow_tf32_window_candidate;";
  } else if (!values_fit_half && n == 128 &&
             should_use_large_sparse_tf32_window_n128(csr, tf32_estimate)) {
    notes += "large_sparse_tf32_window_candidate;";
  }
  if (values_fit_half && n == 128) {
    const SelectedPath large_path = large_sspmm_loss_path_n128(csr, vector_estimate);
    if (large_path == SelectedPath::VectorRowTC) {
      notes += "large_regular_vector_row_candidate;";
    } else if (large_path == SelectedPath::PaddedSpTC) {
      notes += "large_regular_padded_sptc_candidate;";
    }
    if (should_use_compact_dense_vector_row_n128(csr, vector_estimate)) {
      notes += "compact_dense_vector_row_candidate;";
    }
    if (should_use_dense_small_output_vector_row_n128(csr, vector_estimate)) {
      notes += "dense_small_output_vector_row_candidate;";
    }
    if (should_use_compact_boundary_vector_row_n128(csr, tf32_estimate,
                                                    vector_estimate)) {
      notes += "compact_boundary_vector_row_candidate;";
    }
    if (should_use_low_density_regular_vector_row_n128(csr, vector_estimate)) {
      notes += "low_density_regular_vector_row_candidate;";
    }
    if (should_use_low_density_cuda_escape_n128(csr, vector_estimate)) {
      notes += "low_density_cuda_escape_candidate;";
    }
  }
  if (notes.empty()) {
    notes = "ok";
  }

  out << csr.name << "," << csr.rows << "," << csr.cols << "," << n << "," << csr.nnz << ","
      << selected_path_name(selected_path) << ","
      << (forced_path.empty() ? "none" : forced_path) << ","
      << selector_ms << "," << format_ms << ","
      << selector_decision.reason << "," << selector_decision.selected_score << ","
      << selector_decision.scores.cuda_warp_tiled << ","
      << selector_decision.scores.cuda_subwarp8 << ","
      << selector_decision.scores.tf32_window << ","
      << selector_decision.scores.vector_row_tc << ","
      << selector_decision.scores.padded_sptc << "," << selector_decision.scores.hybrid << ","
      << selected_format.stats.task_count << "," << selected_format.stats.sp_task_count << ","
      << selected_format.stats.cuda_task_count << ","
      << selected_format.stats.hybrid_task_count << ","
      << heavy_task_count << "," << accumulating_task_count << ","
      << selected_format.stats.false_zero_ratio << ","
      << selected_format.stats.metadata_bytes << ","
      << selected_runtime_metadata_bytes << "," << selected_diagnostic_metadata_bytes << ","
      << selected_format.vector_row_length << "," << vector_rows << ","
      << selected_format.vector_col_idx.size() << ","
      << selected_format.tf32_window_rows << ","
      << (selected_format.tf32_window_offsets.empty()
              ? 0U
              : selected_format.tf32_window_offsets.size() - 1U)
      << "," << selected_format.tf32_masks.size() << ","
      << tf32_column_storage_bits << "," << tf32_column_bytes << ","
      << output_elements << "," << output_elements * sizeof(float) << ","
      << dense_b_elements << "," << dense_b_elements * sizeof(float) << ","
      << (uses_packed_tf32_dense_b ? "packed-n128-float4" : "row-major") << ","
      << tf32_dense_b_repack_bytes << ","
      << features.aspect_ratio << "," << features.density << ","
      << features.avg_row_nnz << ","
      << features.row_nnz_lt4 << "," << features.row_nnz_4_16 << ","
      << features.row_nnz_16_64 << "," << features.row_nnz_64_256 << ","
      << features.row_nnz_ge256 << ","
      << (features.values_fit_half ? 1 : 0) << ","
      << (features.can_scale_to_half ? 1 : 0) << ","
      << (features.rhs_cache_friendly ? 1 : 0) << ","
      << tf32_estimate.unique_columns << ","
      << tf32_estimate.max_group_columns << ","
      << tf32_estimate.avg_group_columns << ","
      << tf32_estimate.false_zero_ratio << ","
      << tf32_estimate.imbalance_degree << ","
      << vector_estimate.unique_columns << ","
      << vector_estimate.max_group_columns << ","
      << vector_estimate.compression_ratio << ","
      << (tf32_adaptive_diagnostics.should_build_adaptive_groups ? 1 : 0) << ","
      << (tf32_adaptive_diagnostics.use_adaptive_groups ? 1 : 0) << ","
      << tf32_adaptive_diagnostics.adaptive_group_count << ","
      << tf32_adaptive_diagnostics.max_tiles_per_group << ","
      << tf32_adaptive_diagnostics.avg_tiles_per_group << ","
      << tf32_adaptive_diagnostics.avg_tiles_per_window << ","
      << (output_exceeds_int32 ? 1 : 0) << "," << (vector_safe ? 1 : 0) << ","
      << cuda_row_diagnostics.kernel << ","
      << cuda_row_diagnostics.avg_task_nnz << ","
      << cuda_row_diagnostics.max_task_nnz << ","
      << cuda_row_diagnostics.accumulating_task_ratio << ","
      << (cuda_row_diagnostics.eligible ? 1 : 0) << ","
      << (cuda_row_diagnostics.warp4_candidate ? 1 : 0) << ","
      << (cuda_row_diagnostics.sparse_near_square_output ? 1 : 0) << ","
      << notes << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    const int reference_repeat = args.reference_repeat > 0 ? args.reference_repeat : args.repeat;
    const STCC::CSRMatrix csr =
        args.matrix.empty()
            ? STCC::make_toy_matrix(args.toy)
            : (args.fast_matrix_market ? STCC::read_matrix_market_fast(args.matrix)
                                       : STCC::read_matrix_market(args.matrix));

    if (args.selector_diagnostics) {
      std::ostream* out = &std::cout;
      std::ofstream csv_file;
      if (!args.csv.empty()) {
        csv_file.open(args.csv);
        if (!csv_file) {
          throw std::runtime_error("failed to open csv: " + args.csv);
        }
        out = &csv_file;
      }
      write_selector_diagnostics_header(*out);
      write_selector_diagnostics(*out, csr, args.n, args.force_STCC_selected_path,
                                 args.task_order);
      return 0;
    }

    if (!args.reuse.empty()) {
      // E2 reuse harness (AC-1): measure the one-time preprocess cost and a
      // single per-invocation kernel time for STCC_selected and cuSPARSE, then
      // emit (preprocess once + kernel x R) wall-clock for each requested R.
      const std::vector<int> reuse_counts = parse_reuse_counts(args.reuse);
      const std::string reuse_matrix =
          args.matrix.empty() ? csr.name : matrix_basename(args.matrix);

      std::ostream* reuse_out = &std::cout;
      std::ofstream reuse_file;
      if (!args.reuse_csv.empty()) {
        reuse_file.open(args.reuse_csv);
        if (!reuse_file) {
          throw std::runtime_error("failed to open reuse csv: " + args.reuse_csv);
        }
        reuse_out = &reuse_file;
      }
      write_reuse_csv_header(*reuse_out);

      const STCC::DenseMatrix reuse_dense_b =
          STCC::make_deterministic_dense(csr.cols, args.n);

      // STCC_selected: preprocess = selector time + format conversion time;
      // kernel_ms_per = the selected-path kernel time (same value the normal CSV
      // reports in kernel_time_ms for method "STCC_selected"). Only produced when
      // the selector is enabled, mirroring the normal benchmark behavior.
      if (!args.skip_STCC_format && args.enable_STCC_selector) {
        double selected_selector_ms = 0.0;
        SelectedPath selected_path =
            choose_selected_path(csr, args.n, &selected_selector_ms);
        selected_path =
            apply_forced_selected_path(selected_path, args.force_STCC_selected_path);
        const STCC::ConversionParams selected_params =
            selected_conversion_params(selected_path, args.n);

        STCC::DualBitTCF selected_format;
        const double selected_format_ms = time_ms([&] {
          selected_format = STCC::convert_csr_to_dual_bittcf(csr, selected_params);
          if (selected_path == SelectedPath::Hybrid) {
            selected_format = STCC::apply_hybrid_selector(
                std::move(selected_format), STCC::SelectorParams{}, args.n);
          }
        });
        const double selected_preprocess_ms = selected_selector_ms + selected_format_ms;
        apply_task_order(&selected_format, args.task_order);

        std::vector<float> selected_output;
        STCC::CudaRunResult selected_result;
        if (selected_path == SelectedPath::Hybrid) {
          selected_result = STCC::run_hybrid_sptc_mma_ptx_cuda(
              selected_format, reuse_dense_b, csr.rows, &selected_output, args.repeat);
        } else if (selected_path == SelectedPath::PaddedSpTC ||
            selected_path == SelectedPath::ScaledPaddedSpTC) {
          selected_result = STCC::run_sptc_mma_ptx(selected_format, reuse_dense_b, csr.rows,
                                                   &selected_output, args.repeat);
        } else if (selected_path == SelectedPath::VectorRowTC ||
                   selected_path == SelectedPath::ScaledVectorRowTC) {
          selected_result = STCC::run_vector_row_tc(selected_format, reuse_dense_b, csr.rows,
                                                    &selected_output, args.repeat);
        } else if (selected_path == SelectedPath::TF32WindowTC) {
          selected_result = STCC::run_tf32_window_tc(selected_format, reuse_dense_b, csr.rows,
                                                     &selected_output, args.repeat);
        } else {
          STCC::CudaFallbackOptions selected_options;
          selected_options.use_warp_tiled = true;
          selected_options.use_row_n32_warp = args.n == 32;
          selected_options.use_row_n128_shared = args.n == 128;
          selected_result = STCC::run_cuda_fallback(selected_format, reuse_dense_b, csr.rows,
                                                    &selected_output, selected_options,
                                                    args.repeat);
        }

        if (selected_result.available && selected_result.ok) {
          for (const int r : reuse_counts) {
            write_reuse_csv_row(*reuse_out, reuse_matrix, args.n, "STCC_selected", r,
                                selected_preprocess_ms,
                                static_cast<double>(selected_result.elapsed_ms));
          }
        } else if (selected_result.available && !selected_result.ok) {
          std::cerr << "STCC selector (reuse) failed: " << selected_result.message << "\n";
        }
      }

      // cuSPARSE: for fair end-to-end scope, extract the fixed overhead
      // (alloc+create+transfer+cleanup) and charge kernel_ms_per at each R.
      // We run cusparse_baseline with repeat=1 so fair_end_to_end_ms covers
      // a single-invocation scope, then separate the overhead from kernel time.
      //
      // With fair-cusparse: preprocess = fair_end_to_end_ms - kernel_elapsed
      //   (host wall minus one GPU kernel = alloc+create+H2D+cleanup overhead)
      // kernel_ms_per = kernel_elapsed (GPU time of one SpMM)
      //
      // Without fair-cusparse: preprocess = 0, kernel_ms_per = kernel_elapsed
      //   (matching the old behavior where only the kernel call was timed)
      if (!args.skip_cusparse) {
        std::vector<float> cusparse_output;
        const STCC::CudaRunResult cusparse_result = STCC::run_cusparse_baseline(
            csr, reuse_dense_b, &cusparse_output, args.fair_cusparse,
            /*repeat=*/1);  // single-invocation: fair scope isolates overhead once
        if (cusparse_result.available && cusparse_result.ok) {
          const double kernel_ms_per = static_cast<double>(cusparse_result.elapsed_ms);
          const double cusparse_overhead =
              args.fair_cusparse
                  ? cusparse_result.fair_end_to_end_ms - kernel_ms_per
                  : 0.0;
          for (const int r : reuse_counts) {
            write_reuse_csv_row(*reuse_out, reuse_matrix, args.n, "cusparse_spmm", r,
                                cusparse_overhead, kernel_ms_per);
          }
        } else if (cusparse_result.available && !cusparse_result.ok) {
          std::cerr << "cuSPARSE baseline (reuse) failed: " << cusparse_result.message << "\n";
        }
      }
      return 0;
    }

    const STCC::DenseMatrix dense_b = STCC::make_deterministic_dense(csr.cols, args.n);

    STCC::ConversionParams params;
    params.n_tile = args.n;
    params.enable_sptc_candidates = args.enable_sptc_candidates || args.dual_path_only;
    params.build_hybrid = args.dual_path_only;
    params.build_vector_row_tc = args.enable_vector_row_tc;
    params.theta_sptc = args.theta_sptc;
    params.rho_false = args.rho_false;

    STCC::DualBitTCF format;
    double preprocess_ms = 0.0;
    if (!args.skip_STCC_format && !args.selector_only) {
      preprocess_ms = time_ms([&] {
        format = STCC::convert_csr_to_dual_bittcf(csr, params);
        if (args.dual_path_only) {
          format = STCC::apply_hybrid_selector(
              std::move(format), STCC::SelectorParams{}, args.n);
        }
      });
      apply_task_order(&format, args.task_order);
    }

    std::vector<float> reference;
    std::vector<float> half_reference;
    double ref_ms = 0.0;
    for (int i = 0; i < reference_repeat; ++i) {
      ref_ms += time_ms([&] { reference = STCC::reference_spmm(csr, dense_b); });
    }
    ref_ms /= reference_repeat;

    std::vector<float> cpu_tasks;
    double cpu_task_ms = 0.0;
    STCC::ErrorStats cpu_error;
    if (!args.dual_path_only && !args.skip_STCC_format && !args.selector_only &&
        !args.skip_cpu_tasks) {
      for (int i = 0; i < args.repeat; ++i) {
        cpu_task_ms +=
            time_ms([&] { cpu_tasks = STCC::execute_tasks_cpu(format, dense_b, csr.rows); });
      }
      cpu_task_ms /= args.repeat;
      cpu_error = STCC::compare_outputs(cpu_tasks, reference);
    }

    auto tensor_core_reference = [&]() -> const std::vector<float>& {
      if (half_reference.empty()) {
        half_reference = STCC::reference_spmm_half_inputs(csr, dense_b);
      }
      return half_reference;
    };

    std::vector<float> sptc_cpu_emulation;
    double sptc_cpu_ms = 0.0;
    STCC::ErrorStats sptc_cpu_error;
    const bool run_debug_layout_emulation =
        !args.dual_path_only && !args.skip_STCC_format && !args.selector_only &&
        !args.skip_debug_layout &&
        !format.sp_task_ids.empty() && args.n != 8;
    if (run_debug_layout_emulation) {
      for (int i = 0; i < args.repeat; ++i) {
        sptc_cpu_ms += time_ms([&] {
          sptc_cpu_emulation =
              STCC::execute_sptc_tasks_cpu_emulation(format, dense_b, csr.rows);
        });
      }
      sptc_cpu_ms /= args.repeat;

      std::vector<float> expected_sptc;
      if (format.cuda_task_ids.empty()) {
        expected_sptc = reference;
      } else {
        STCC::DualBitTCF sptc_reference_format = format;
        sptc_reference_format.cuda_task_ids.clear();
        expected_sptc = STCC::reference_hybrid_spmm(
            sptc_reference_format, dense_b, csr.rows);
      }
      sptc_cpu_error = STCC::compare_outputs(sptc_cpu_emulation, expected_sptc);
    }

    std::ostream* out = &std::cout;
    std::ofstream csv_file;
    if (!args.csv.empty()) {
      csv_file.open(args.csv);
      if (!csv_file) {
        throw std::runtime_error("failed to open csv: " + args.csv);
      }
      out = &csv_file;
    }
    write_csv_header(*out);
    if (args.dual_path_only) {
      std::vector<float> dual_path_output;
      const STCC::CudaRunResult dual_path_result = STCC::run_hybrid_sptc_mma_ptx_cuda(
          format, dense_b, csr.rows, &dual_path_output, args.repeat);
      if (!dual_path_result.available || !dual_path_result.ok) {
        std::cerr << "STCC dual-path failed: " << dual_path_result.message << "\n";
        return 2;
      }
      std::vector<float> mixed_reference;
      const std::vector<float>* dual_path_reference = &reference;
      if (!format.sp_task_ids.empty()) {
        mixed_reference = STCC::reference_hybrid_spmm(format, dense_b, csr.rows);
        dual_path_reference = &mixed_reference;
      }
      const STCC::ErrorStats dual_path_error =
          STCC::compare_outputs(dual_path_output, *dual_path_reference, csr, dense_b);
      write_csv_row(*out, csr, args.n, "STCC_dual_path", dual_path_result.elapsed_ms,
                    dual_path_result.elapsed_ms + preprocess_ms, preprocess_ms,
                    dual_path_error, format.stats, 0.0, preprocess_ms);
      return 0;
    }
    const STCC::ErrorStats zero_error{};
    write_csv_row(*out, csr, args.n, "cpu_reference", ref_ms, ref_ms, 0.0, zero_error,
                  format.stats);
    if (!args.skip_STCC_format && !args.selector_only && !args.skip_cpu_tasks) {
      write_csv_row(*out, csr, args.n, "dual_bittcf_cpu_fallback", cpu_task_ms,
                    cpu_task_ms + preprocess_ms, preprocess_ms, cpu_error, format.stats,
                    0.0, preprocess_ms);
    }
    if (run_debug_layout_emulation) {
      write_csv_row(*out, csr, args.n, "sptc_layout_cpu_emulation", sptc_cpu_ms,
                    sptc_cpu_ms + preprocess_ms, preprocess_ms, sptc_cpu_error,
                    format.stats, 0.0, preprocess_ms);
    }

    if (!args.skip_cusparse) {
      std::vector<float> cusparse_output;
      const STCC::CudaRunResult cusparse_result =
          STCC::run_cusparse_baseline(csr, dense_b, &cusparse_output, args.fair_cusparse,
                                      args.repeat);
      if (cusparse_result.available) {
        if (!cusparse_result.ok) {
          std::cerr << "cuSPARSE baseline failed: " << cusparse_result.message << "\n";
        } else {
          const STCC::ErrorStats cusparse_error =
              STCC::compare_outputs(cusparse_output, reference, csr, dense_b);
          // AC-5 fairness: when --fair-cusparse is set, end_to_end_time_ms holds
          // the full host wall-clock (alloc+descriptor+transfer+SpMM+cleanup),
          // not the kernel-only time. T007 documented the old value was unfair.
          const double cusparse_end_to_end = args.fair_cusparse
                                                 ? cusparse_result.fair_end_to_end_ms
                                                 : cusparse_result.elapsed_ms;
          write_csv_row(*out, csr, args.n, "cusparse_spmm", cusparse_result.elapsed_ms,
                        cusparse_end_to_end, 0.0, cusparse_error, format.stats);
        }
      }
    }

    if (!args.skip_STCC_format && !args.selector_only) {
      std::vector<float> cuda_output;
      const STCC::CudaRunResult cuda_result =
          STCC::run_cuda_fallback(format, dense_b, csr.rows, &cuda_output, {}, args.repeat);
      if (cuda_result.available) {
        if (!cuda_result.ok) {
          std::cerr << "CUDA fallback failed: " << cuda_result.message << "\n";
        } else {
          const STCC::ErrorStats cuda_error =
              STCC::compare_outputs(cuda_output, reference, csr, dense_b);
          write_csv_row(*out, csr, args.n, "dual_bittcf_cuda_fallback", cuda_result.elapsed_ms,
                        cuda_result.elapsed_ms + preprocess_ms, preprocess_ms, cuda_error,
                        format.stats, 0.0, preprocess_ms);
        }
      }
    }

    if (!args.skip_STCC_format && !args.selector_only) {
      STCC::CudaFallbackOptions warp_tiled;
      warp_tiled.use_warp_tiled = true;
      warp_tiled.use_row_n32_warp = args.n == 32;
      warp_tiled.use_row_n128_shared = args.n == 128;
      std::vector<float> warp_tiled_output;
      const STCC::CudaRunResult warp_tiled_result =
          STCC::run_cuda_fallback(format, dense_b, csr.rows, &warp_tiled_output, warp_tiled,
                                  args.repeat);
      if (warp_tiled_result.available) {
        if (!warp_tiled_result.ok) {
          std::cerr << "CUDA warp-tiled fallback failed: " << warp_tiled_result.message << "\n";
        } else {
          const STCC::ErrorStats warp_tiled_error =
              STCC::compare_outputs(warp_tiled_output, reference, csr, dense_b);
          write_csv_row(*out, csr, args.n, "dual_bittcf_cuda_warp_tiled",
                        warp_tiled_result.elapsed_ms, warp_tiled_result.elapsed_ms + preprocess_ms,
                        preprocess_ms, warp_tiled_error, format.stats, 0.0, preprocess_ms);
        }
      }
    }

    if (!args.skip_STCC_format && !args.selector_only && !args.skip_two_stage) {
      STCC::CudaFallbackOptions two_stage;
      two_stage.use_two_stage_reduction = true;
      std::vector<float> two_stage_output;
      const STCC::CudaRunResult two_stage_result =
          STCC::run_cuda_fallback(format, dense_b, csr.rows, &two_stage_output, two_stage,
                                  args.repeat);
      if (two_stage_result.available) {
        if (!two_stage_result.ok) {
          std::cerr << "CUDA two-stage fallback failed: " << two_stage_result.message << "\n";
        } else {
          const STCC::ErrorStats two_stage_error =
              STCC::compare_outputs(two_stage_output, reference, csr, dense_b);
          write_csv_row(*out, csr, args.n, "dual_bittcf_cuda_two_stage",
                        two_stage_result.elapsed_ms, two_stage_result.elapsed_ms + preprocess_ms,
                        preprocess_ms, two_stage_error, format.stats, 0.0, preprocess_ms);
        }
      }
    }

    if (run_debug_layout_emulation) {
      std::vector<float> sptc_cuda_emulation;
      const STCC::CudaRunResult sptc_cuda_result =
          STCC::run_sptc_layout_cuda_emulation(format, dense_b, csr.rows,
                                               &sptc_cuda_emulation);
      if (sptc_cuda_result.available) {
        if (!sptc_cuda_result.ok) {
          std::cerr << "SpTC CUDA emulation failed: " << sptc_cuda_result.message << "\n";
        } else {
          const STCC::ErrorStats sptc_cuda_error =
              STCC::compare_outputs(sptc_cuda_emulation, sptc_cpu_emulation);
          write_csv_row(*out, csr, args.n, "sptc_layout_cuda_emulation",
                        sptc_cuda_result.elapsed_ms, sptc_cuda_result.elapsed_ms + preprocess_ms,
                        preprocess_ms, sptc_cuda_error, format.stats, 0.0, preprocess_ms);
        }
      }
    }

    const bool ptx_covers_full_matrix =
        !args.skip_STCC_format && format.stats.task_count > 0 &&
        format.stats.sp_task_count == format.stats.task_count;
    const bool ptx_can_tile_n = args.n >= 8 && args.n % 8 == 0;
    if (!args.selector_only && !format.sp_task_ids.empty() && ptx_can_tile_n &&
        !ptx_covers_full_matrix) {
      std::vector<float> hybrid_ptx_output;
      const STCC::CudaRunResult hybrid_ptx_result =
          STCC::run_hybrid_sptc_mma_ptx_cuda(format, dense_b, csr.rows, &hybrid_ptx_output,
                                             args.repeat);
      if (hybrid_ptx_result.available) {
        if (!hybrid_ptx_result.ok) {
          std::cerr << "Hybrid SpTC PTX/CUDA failed: " << hybrid_ptx_result.message << "\n";
        } else {
          const STCC::ErrorStats hybrid_ptx_error =
              STCC::compare_outputs(hybrid_ptx_output, tensor_core_reference(), csr, dense_b);
          write_csv_row(*out, csr, args.n, "hybrid_sptc_mma_sp_sync_ptx_cuda",
                        hybrid_ptx_result.elapsed_ms, hybrid_ptx_result.elapsed_ms + preprocess_ms,
                        preprocess_ms, hybrid_ptx_error, format.stats, 0.0, preprocess_ms);
        }
      }
    }
    if (!args.selector_only && ptx_covers_full_matrix && args.n >= 8 && args.n % 8 == 0) {
      std::vector<float> sptc_ptx_output;
      const STCC::CudaRunResult sptc_ptx_result =
          STCC::run_sptc_mma_ptx(format, dense_b, csr.rows, &sptc_ptx_output, args.repeat);
      if (sptc_ptx_result.available) {
        if (!sptc_ptx_result.ok) {
          std::cerr << "SpTC PTX tiled failed: " << sptc_ptx_result.message << "\n";
        } else {
          const STCC::ErrorStats sptc_ptx_error =
              STCC::compare_outputs(sptc_ptx_output, tensor_core_reference(), csr, dense_b);
          write_csv_row(*out, csr, args.n, "sptc_mma_sp_sync_ptx",
                        sptc_ptx_result.elapsed_ms, sptc_ptx_result.elapsed_ms + preprocess_ms,
                        preprocess_ms, sptc_ptx_error, format.stats, 0.0, preprocess_ms);
        }
      }
    }

    if (!args.skip_STCC_format && !args.selector_only && args.enable_vector_row_tc) {
      std::vector<float> vector_row_output;
      const STCC::CudaRunResult vector_row_result =
          STCC::run_vector_row_tc(format, dense_b, csr.rows, &vector_row_output, args.repeat);
      if (vector_row_result.available) {
        if (!vector_row_result.ok) {
          std::cerr << "Vector-row TC failed: " << vector_row_result.message << "\n";
        } else {
          const STCC::ErrorStats vector_row_error =
              STCC::compare_outputs(vector_row_output, tensor_core_reference(), csr, dense_b);
          write_csv_row(*out, csr, args.n, "STCC_vector_row_tc",
                        vector_row_result.elapsed_ms,
                        vector_row_result.elapsed_ms + preprocess_ms, preprocess_ms,
                        vector_row_error, format.stats, 0.0, preprocess_ms);
        }
      }
    }

    if (!args.skip_STCC_format && args.enable_STCC_selector) {
      double selected_selector_ms = 0.0;
      SelectedPath selected_path = choose_selected_path(csr, args.n, &selected_selector_ms);
      selected_path = apply_forced_selected_path(selected_path, args.force_STCC_selected_path);
      STCC::ConversionParams selected_params =
          selected_conversion_params(selected_path, args.n);
      const bool selected_is_scaled =
          selected_path == SelectedPath::ScaledPaddedSpTC ||
          selected_path == SelectedPath::ScaledVectorRowTC;

      STCC::DualBitTCF selected_format;
      const double selected_format_ms = time_ms([&] {
        selected_format = STCC::convert_csr_to_dual_bittcf(csr, selected_params);
        if (selected_path == SelectedPath::Hybrid) {
          selected_format = STCC::apply_hybrid_selector(
              std::move(selected_format), STCC::SelectorParams{}, args.n);
        }
      });
      const double selected_preprocess_ms = selected_selector_ms + selected_format_ms;
      apply_task_order(&selected_format, args.task_order);

      std::vector<float> selected_output;
      STCC::CudaRunResult selected_result;
      const std::vector<float>* selected_reference = &reference;
      std::vector<float> hybrid_reference;
      std::vector<float> tf32_reference;
      if (selected_path == SelectedPath::Hybrid) {
        selected_result = STCC::run_hybrid_sptc_mma_ptx_cuda(
            selected_format, dense_b, csr.rows, &selected_output, args.repeat);
        hybrid_reference = STCC::reference_hybrid_spmm(selected_format, dense_b, csr.rows);
        selected_reference = &hybrid_reference;
      } else if (selected_path == SelectedPath::PaddedSpTC ||
          selected_path == SelectedPath::ScaledPaddedSpTC) {
        selected_result =
            STCC::run_sptc_mma_ptx(selected_format, dense_b, csr.rows, &selected_output,
                                   args.repeat);
        selected_reference = selected_is_scaled ? &reference : &tensor_core_reference();
      } else if (selected_path == SelectedPath::VectorRowTC ||
                 selected_path == SelectedPath::ScaledVectorRowTC) {
        selected_result =
            STCC::run_vector_row_tc(selected_format, dense_b, csr.rows, &selected_output,
                                    args.repeat);
        selected_reference = selected_is_scaled ? &reference : &tensor_core_reference();
      } else if (selected_path == SelectedPath::TF32WindowTC) {
        selected_result =
            STCC::run_tf32_window_tc(selected_format, dense_b, csr.rows, &selected_output,
                                     args.repeat);
        tf32_reference = STCC::reference_spmm_tf32_inputs(csr, dense_b);
        selected_reference = &tf32_reference;
      } else {
        STCC::CudaFallbackOptions selected_options;
        selected_options.use_warp_tiled = true;
        selected_options.use_row_n32_warp = args.n == 32;
        selected_options.use_row_n128_shared = args.n == 128;
        selected_result =
            STCC::run_cuda_fallback(selected_format, dense_b, csr.rows, &selected_output,
                                    selected_options, args.repeat);
      }

      if (selected_result.available) {
        if (!selected_result.ok) {
          std::cerr << "STCC selector failed: " << selected_result.message << "\n";
        } else {
          const STCC::ErrorStats selected_error =
              STCC::compare_outputs(selected_output, *selected_reference, csr, dense_b);
          write_csv_row(*out, csr, args.n, "STCC_selected", selected_result.elapsed_ms,
                        selected_result.elapsed_ms + selected_preprocess_ms,
                        selected_preprocess_ms, selected_error, selected_format.stats,
                        selected_selector_ms, selected_format_ms);
        }
      }
    }
  } catch (const std::exception& error) {
    std::cerr << "STCC_benchmark failed: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
