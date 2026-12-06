#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "STCC/converter.hpp"
#include "STCC/sptc_kernel.hpp"

namespace {

void usage(const char* argv0) {
  std::cerr << "Usage: " << argv0
            << " [--matrix path.mtx] [--toy irregular|regular|powerlaw|matching]"
            << " [--n 32] [--enable-sptc-candidates] [--theta-sptc 0]"
            << " [--rho-false 0.75] [--summary-csv out.csv]"
            << " [--row-group-hist-csv out.csv]"
            << " [--row-group-window-csv out.csv]"
            << " [--tf32-adaptive-flush-csv out.csv]"
            << " [--fast-matrix-market] [--summary-only]\n";
}

bool is_empty_or_missing(const std::string& path) {
  std::ifstream in(path);
  return !in.good() || in.peek() == std::ifstream::traits_type::eof();
}

void write_summary_csv(const std::string& path,
                       const STCC::CSRMatrix& csr,
                       int n_tile,
                       const STCC::DualBitTCF& format) {
  const bool write_header = is_empty_or_missing(path);
  std::ofstream out(path, std::ios::app);
  if (!out) {
    throw std::runtime_error("failed to open summary csv: " + path);
  }
  if (write_header) {
    out << "matrix,rows,cols,N,nnz,task_count,sp_task_count,cuda_task_count,"
           "padded_task_count,accumulating_task_count,full_span_task_count,"
           "row_group_count,avg_tasks_per_row_group,max_tasks_per_row_group,"
           "single_task_row_group_count,k_column_slots,unique_k_columns,k_column_reuse,"
           "sp_ptx_value_count,sp_ptx_metadata_count,sp_ptx_k_column_count,"
           "packed_k_column_count,metadata_bytes,false_zero_ratio\n";
  }

  std::unordered_map<uint32_t, uint32_t> row_group_counts;
  uint32_t padded_task_count = 0;
  uint32_t accumulating_task_count = 0;
  uint32_t full_span_task_count = 0;
  for (const uint32_t task_id : format.sp_task_ids) {
    if (task_id >= format.tasks.size()) {
      continue;
    }
    const STCC::TaskDesc& task = format.tasks[task_id];
    ++row_group_counts[task.row_base];
    if ((task.flags & STCC::kTaskFlagPaddedTc) != 0U) {
      ++padded_task_count;
    }
    if ((task.flags & STCC::kTaskFlagAccumulate) != 0U) {
      ++accumulating_task_count;
    }
    if (task.row_span == 16U) {
      ++full_span_task_count;
    }
  }

  uint64_t max_tasks_per_row_group = 0;
  uint64_t single_task_row_group_count = 0;
  for (const auto& [row_base, count] : row_group_counts) {
    (void)row_base;
    max_tasks_per_row_group = std::max<uint64_t>(max_tasks_per_row_group, count);
    if (count == 1U) {
      ++single_task_row_group_count;
    }
  }

  std::unordered_set<uint32_t> unique_k_columns;
  unique_k_columns.reserve(format.sp_ptx_k_columns.size());
  for (const uint32_t col : format.sp_ptx_k_columns) {
    unique_k_columns.insert(col);
  }

  const double row_group_count = static_cast<double>(row_group_counts.size());
  const double avg_tasks_per_row_group =
      row_group_count == 0.0 ? 0.0
                             : static_cast<double>(format.sp_task_ids.size()) / row_group_count;
  const double k_column_reuse =
      unique_k_columns.empty()
          ? 0.0
          : static_cast<double>(format.sp_ptx_k_columns.size()) /
                static_cast<double>(unique_k_columns.size());

  out << csr.name << "," << csr.rows << "," << csr.cols << "," << n_tile << "," << csr.nnz
      << "," << format.stats.task_count << "," << format.stats.sp_task_count << ","
      << format.stats.cuda_task_count << "," << padded_task_count << ","
      << accumulating_task_count << "," << full_span_task_count << ","
      << row_group_counts.size() << "," << avg_tasks_per_row_group << ","
      << max_tasks_per_row_group << "," << single_task_row_group_count << ","
      << format.sp_ptx_k_columns.size() << "," << unique_k_columns.size() << ","
      << k_column_reuse << "," << format.sp_ptx_values.size() << ","
      << format.sp_ptx_metadata.size() << "," << format.sp_ptx_k_columns.size() << ","
      << format.sp_ptx_k_columns_packed16.size() << "," << format.stats.metadata_bytes << ","
      << format.stats.false_zero_ratio << "\n";
}

struct RowGroupStats {
  uint32_t task_count = 0;
  uint32_t full_span_task_count = 0;
  uint64_t real_nnz = 0;
  uint64_t false_zero = 0;
  std::vector<uint32_t> k_columns;
};

std::vector<RowGroupStats> collect_row_group_stats(const STCC::DualBitTCF& format) {
  std::map<uint32_t, RowGroupStats> row_groups;
  for (uint32_t sp_index = 0; sp_index < static_cast<uint32_t>(format.sp_task_ids.size());
       ++sp_index) {
    const uint32_t task_id = format.sp_task_ids[sp_index];
    if (task_id >= format.tasks.size()) {
      continue;
    }
    const STCC::TaskDesc& task = format.tasks[task_id];
    RowGroupStats& group = row_groups[task.row_base];
    ++group.task_count;
    if (task.row_span == 16U) {
      ++group.full_span_task_count;
    }
    group.real_nnz += task.nnz_count;
    group.false_zero += task.false_zero_count;

    const size_t k_base = static_cast<size_t>(sp_index) * 16U;
    if (k_base < format.sp_ptx_k_columns.size()) {
      const size_t k_end = std::min(k_base + 16U, format.sp_ptx_k_columns.size());
      group.k_columns.insert(group.k_columns.end(),
                             format.sp_ptx_k_columns.begin() + k_base,
                             format.sp_ptx_k_columns.begin() + k_end);
    }
  }

  std::vector<RowGroupStats> groups;
  groups.reserve(row_groups.size());
  for (auto& [row_base, group] : row_groups) {
    (void)row_base;
    groups.push_back(std::move(group));
  }
  return groups;
}

struct RowGroupHistogramStats {
  uint64_t row_group_count = 0;
  uint64_t total_tasks = 0;
  uint64_t full_span_task_count = 0;
  uint64_t k_column_slots = 0;
  uint64_t unique_k_columns = 0;
  uint64_t real_nnz = 0;
  uint64_t false_zero = 0;
};

void write_row_group_histogram_csv(const std::string& path,
                                   const STCC::CSRMatrix& csr,
                                   int n_tile,
                                   const STCC::DualBitTCF& format) {
  const bool write_header = is_empty_or_missing(path);
  std::ofstream out(path, std::ios::app);
  if (!out) {
    throw std::runtime_error("failed to open row group histogram csv: " + path);
  }
  if (write_header) {
    out << "matrix,N,tasks_per_row_group,row_group_count,total_tasks,"
           "full_span_task_count,k_column_slots,unique_k_columns,k_column_reuse,"
           "real_nnz,false_zero,false_zero_ratio\n";
  }

  std::vector<RowGroupStats> row_groups = collect_row_group_stats(format);

  std::map<uint32_t, RowGroupHistogramStats> histogram;
  for (RowGroupStats& group : row_groups) {
    std::sort(group.k_columns.begin(), group.k_columns.end());
    const auto unique_end = std::unique(group.k_columns.begin(), group.k_columns.end());
    const uint64_t unique_k_columns =
        static_cast<uint64_t>(std::distance(group.k_columns.begin(), unique_end));

    RowGroupHistogramStats& bucket = histogram[group.task_count];
    ++bucket.row_group_count;
    bucket.total_tasks += group.task_count;
    bucket.full_span_task_count += group.full_span_task_count;
    bucket.k_column_slots += group.k_columns.size();
    bucket.unique_k_columns += unique_k_columns;
    bucket.real_nnz += group.real_nnz;
    bucket.false_zero += group.false_zero;
  }

  for (const auto& [tasks_per_row_group, bucket] : histogram) {
    const double k_column_reuse =
        bucket.unique_k_columns == 0U
            ? 0.0
            : static_cast<double>(bucket.k_column_slots) /
                  static_cast<double>(bucket.unique_k_columns);
    const double false_zero_ratio =
        bucket.real_nnz + bucket.false_zero == 0U
            ? 0.0
            : static_cast<double>(bucket.false_zero) /
                  static_cast<double>(bucket.real_nnz + bucket.false_zero);
    out << csr.name << "," << n_tile << "," << tasks_per_row_group << ","
        << bucket.row_group_count << "," << bucket.total_tasks << ","
        << bucket.full_span_task_count << "," << bucket.k_column_slots << ","
        << bucket.unique_k_columns << "," << k_column_reuse << ","
        << bucket.real_nnz << "," << bucket.false_zero << "," << false_zero_ratio << "\n";
  }
}

void write_row_group_window_csv(const std::string& path,
                                const STCC::CSRMatrix& csr,
                                int n_tile,
                                const STCC::DualBitTCF& format) {
  const bool write_header = is_empty_or_missing(path);
  std::ofstream out(path, std::ios::app);
  if (!out) {
    throw std::runtime_error("failed to open row group window csv: " + path);
  }
  if (write_header) {
    out << "matrix,N,window_row_groups,window_count,row_group_count,total_tasks,"
           "k_column_slots,window_unique_k_columns,k_column_window_reuse,"
           "avg_window_slots,avg_window_unique_k_columns,"
           "avg_adjacent_shared_k_columns,avg_adjacent_jaccard\n";
  }

  std::vector<RowGroupStats> row_groups = collect_row_group_stats(format);
  if (row_groups.empty()) {
    return;
  }

  uint64_t total_tasks = 0;
  uint64_t total_k_column_slots = 0;
  std::vector<std::vector<uint32_t>> unique_group_columns;
  unique_group_columns.reserve(row_groups.size());
  for (RowGroupStats& group : row_groups) {
    total_tasks += group.task_count;
    total_k_column_slots += group.k_columns.size();
    std::sort(group.k_columns.begin(), group.k_columns.end());
    const auto unique_end = std::unique(group.k_columns.begin(), group.k_columns.end());
    unique_group_columns.emplace_back(group.k_columns.begin(), unique_end);
  }

  double adjacent_shared_sum = 0.0;
  double adjacent_jaccard_sum = 0.0;
  uint64_t adjacent_pair_count = 0;
  for (size_t i = 1; i < unique_group_columns.size(); ++i) {
    const std::vector<uint32_t>& left = unique_group_columns[i - 1U];
    const std::vector<uint32_t>& right = unique_group_columns[i];
    size_t left_pos = 0;
    size_t right_pos = 0;
    uint64_t shared = 0;
    while (left_pos < left.size() && right_pos < right.size()) {
      if (left[left_pos] == right[right_pos]) {
        ++shared;
        ++left_pos;
        ++right_pos;
      } else if (left[left_pos] < right[right_pos]) {
        ++left_pos;
      } else {
        ++right_pos;
      }
    }
    const uint64_t union_count = static_cast<uint64_t>(left.size() + right.size()) - shared;
    adjacent_shared_sum += static_cast<double>(shared);
    adjacent_jaccard_sum +=
        union_count == 0U ? 0.0 : static_cast<double>(shared) / static_cast<double>(union_count);
    ++adjacent_pair_count;
  }
  const double avg_adjacent_shared =
      adjacent_pair_count == 0U ? 0.0 : adjacent_shared_sum / adjacent_pair_count;
  const double avg_adjacent_jaccard =
      adjacent_pair_count == 0U ? 0.0 : adjacent_jaccard_sum / adjacent_pair_count;

  const uint32_t window_sizes[] = {1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U};
  for (const uint32_t window_size : window_sizes) {
    if (window_size > row_groups.size()) {
      continue;
    }

    uint64_t window_count = 0;
    uint64_t window_unique_sum = 0;
    for (size_t begin = 0; begin < row_groups.size(); begin += window_size) {
      const size_t end = std::min(begin + static_cast<size_t>(window_size), row_groups.size());
      std::vector<uint32_t> window_columns;
      for (size_t index = begin; index < end; ++index) {
        window_columns.insert(window_columns.end(),
                              row_groups[index].k_columns.begin(),
                              row_groups[index].k_columns.end());
      }
      std::sort(window_columns.begin(), window_columns.end());
      const auto unique_end = std::unique(window_columns.begin(), window_columns.end());
      window_unique_sum +=
          static_cast<uint64_t>(std::distance(window_columns.begin(), unique_end));
      ++window_count;
    }

    const double k_column_window_reuse =
        window_unique_sum == 0U
            ? 0.0
            : static_cast<double>(total_k_column_slots) / static_cast<double>(window_unique_sum);
    const double avg_window_slots =
        window_count == 0U ? 0.0 : static_cast<double>(total_k_column_slots) / window_count;
    const double avg_window_unique =
        window_count == 0U ? 0.0 : static_cast<double>(window_unique_sum) / window_count;

    out << csr.name << "," << n_tile << "," << window_size << "," << window_count << ","
        << row_groups.size() << "," << total_tasks << "," << total_k_column_slots << ","
        << window_unique_sum << "," << k_column_window_reuse << "," << avg_window_slots << ","
        << avg_window_unique << "," << avg_adjacent_shared << "," << avg_adjacent_jaccard
        << "\n";
  }
}

int tf32_window_imbalance_degree(const std::vector<uint32_t>& window_offsets) {
  if (window_offsets.size() < 2U) {
    return 0;
  }
  const uint32_t window_count = static_cast<uint32_t>(window_offsets.size() - 1U);
  if (window_count == 0U) {
    return 0;
  }
  const uint32_t avg_tc_blocks = window_offsets.back() / window_count;
  uint64_t imbalance_sum = 0;
  for (size_t offset_index = 1; offset_index + 1U < window_offsets.size();
       ++offset_index) {
    const int64_t current_tc_blocks =
        static_cast<int64_t>(window_offsets[offset_index] - window_offsets[offset_index - 1U]);
    const int64_t delta = current_tc_blocks - static_cast<int64_t>(avg_tc_blocks);
    imbalance_sum += static_cast<uint64_t>(delta < 0 ? -delta : delta);
  }
  return static_cast<int>(imbalance_sum / window_count);
}

std::vector<uint32_t> build_tf32_adaptive_group_offsets(
    const std::vector<uint32_t>& window_offsets) {
  std::vector<uint32_t> group_offsets;
  const uint32_t tile_count = window_offsets.empty() ? 0U : window_offsets.back();
  group_offsets.reserve(tile_count / 16U + 2U);
  group_offsets.push_back(0U);

  constexpr uint32_t kTargetNum = 24U;
  constexpr uint32_t kLoadTime = 3U;
  constexpr uint32_t kComputeTime = 1U;
  constexpr uint32_t kWriteTime = 2U;
  constexpr uint32_t kTarget = kTargetNum * (kLoadTime + kComputeTime) + kWriteTime;

  uint32_t current_group_time = 0U;
  uint32_t current_group_size = 0U;
  for (uint32_t window = 0; window + 1U < window_offsets.size(); ++window) {
    const uint32_t tile_begin = window_offsets[window];
    const uint32_t tile_end = window_offsets[window + 1U];
    for (uint32_t tile = tile_begin; tile < tile_end; ++tile) {
      const uint32_t local_tile = tile - tile_begin;
      const uint32_t additional_time =
          local_tile == 0U ? kLoadTime + kComputeTime + kWriteTime
                           : kLoadTime + kComputeTime;
      if (current_group_size > 0U && current_group_time + additional_time > kTarget) {
        group_offsets.push_back(tile);
        current_group_time = 0U;
        current_group_size = 0U;
      }
      current_group_time += additional_time;
      ++current_group_size;
    }
  }
  if (group_offsets.back() != tile_count) {
    group_offsets.push_back(tile_count);
  }
  return group_offsets;
}

void write_tf32_adaptive_flush_csv(const std::string& path,
                                   const STCC::CSRMatrix& csr,
                                   int n_tile,
                                   const STCC::DualBitTCF& format) {
  const bool write_header = is_empty_or_missing(path);
  std::ofstream out(path, std::ios::app);
  if (!out) {
    throw std::runtime_error("failed to open TF32 adaptive flush csv: " + path);
  }
  if (write_header) {
    out << "matrix,N,rows,cols,nnz,tf32_windows,tf32_tiles,imbalance_degree,"
           "use_adaptive,adaptive_groups,flush_segments,full_window_segments,"
           "partial_segments,full_window_segment_ratio,total_segment_tiles,"
           "full_window_tiles,full_window_tile_ratio,largest_group_tiles,"
           "avg_group_tiles,false_zero_ratio,metadata_bytes\n";
  }

  const uint32_t window_count =
      format.tf32_window_offsets.empty()
          ? 0U
          : static_cast<uint32_t>(format.tf32_window_offsets.size() - 1U);
  const uint32_t tile_count =
      format.tf32_window_offsets.empty() ? 0U : format.tf32_window_offsets.back();
  const int imbalance_degree = tf32_window_imbalance_degree(format.tf32_window_offsets);
  const std::vector<uint32_t> group_offsets =
      build_tf32_adaptive_group_offsets(format.tf32_window_offsets);
  const bool use_adaptive =
      n_tile == 128 && imbalance_degree > 8 && group_offsets.size() > 2U;

  uint64_t flush_segments = 0;
  uint64_t full_window_segments = 0;
  uint64_t total_segment_tiles = 0;
  uint64_t full_window_tiles = 0;
  uint32_t largest_group_tiles = 0;
  uint64_t group_tile_sum = 0;

  if (tile_count > 0U && use_adaptive) {
    std::vector<uint32_t> tile_window_ids(tile_count, 0U);
    for (uint32_t window = 0; window < window_count; ++window) {
      for (uint32_t tile = format.tf32_window_offsets[window];
           tile < format.tf32_window_offsets[window + 1U]; ++tile) {
        tile_window_ids[tile] = window;
      }
    }

    const auto record_segment = [&](uint32_t window, uint32_t begin, uint32_t end) {
      if (begin >= end) {
        return;
      }
      ++flush_segments;
      const uint32_t segment_tiles = end - begin;
      total_segment_tiles += segment_tiles;
      if (begin == format.tf32_window_offsets[window] &&
          end == format.tf32_window_offsets[window + 1U]) {
        ++full_window_segments;
        full_window_tiles += segment_tiles;
      }
    };

    for (size_t group = 0; group + 1U < group_offsets.size(); ++group) {
      const uint32_t group_begin = group_offsets[group];
      const uint32_t group_end = group_offsets[group + 1U];
      if (group_begin >= group_end) {
        continue;
      }
      largest_group_tiles = std::max(largest_group_tiles, group_end - group_begin);
      group_tile_sum += group_end - group_begin;
      uint32_t segment_begin = group_begin;
      uint32_t current_window = tile_window_ids[group_begin];
      for (uint32_t tile = group_begin + 1U; tile < group_end; ++tile) {
        const uint32_t window = tile_window_ids[tile];
        if (window != current_window) {
          record_segment(current_window, segment_begin, tile);
          segment_begin = tile;
          current_window = window;
        }
      }
      record_segment(current_window, segment_begin, group_end);
    }
  }

  const double full_window_segment_ratio =
      flush_segments == 0U ? 0.0
                           : static_cast<double>(full_window_segments) /
                                 static_cast<double>(flush_segments);
  const double full_window_tile_ratio =
      total_segment_tiles == 0U ? 0.0
                                : static_cast<double>(full_window_tiles) /
                                      static_cast<double>(total_segment_tiles);
  const uint64_t adaptive_group_count = group_offsets.empty() ? 0U : group_offsets.size() - 1U;
  const double avg_group_tiles =
      adaptive_group_count == 0U ? 0.0
                                 : static_cast<double>(group_tile_sum) /
                                       static_cast<double>(adaptive_group_count);

  out << csr.name << "," << n_tile << "," << csr.rows << "," << csr.cols << ","
      << csr.nnz << "," << window_count << "," << tile_count << ","
      << imbalance_degree << "," << (use_adaptive ? 1 : 0) << ","
      << adaptive_group_count << "," << flush_segments << "," << full_window_segments
      << "," << (flush_segments - full_window_segments) << ","
      << full_window_segment_ratio << "," << total_segment_tiles << ","
      << full_window_tiles << "," << full_window_tile_ratio << ","
      << largest_group_tiles << "," << avg_group_tiles << ","
      << format.stats.false_zero_ratio << "," << format.stats.metadata_bytes << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string matrix_path;
  std::string toy = "irregular";
  int n_tile = 32;
  bool enable_sptc_candidates = false;
  float theta_sptc = 8.0F;
  float rho_false = 0.35F;
  std::string summary_csv;
  std::string row_group_hist_csv;
  std::string row_group_window_csv;
  std::string tf32_adaptive_flush_csv;
  bool fast_matrix_market = false;
  bool summary_only = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--matrix" && i + 1 < argc) {
      matrix_path = argv[++i];
    } else if (arg == "--toy" && i + 1 < argc) {
      toy = argv[++i];
    } else if (arg == "--n" && i + 1 < argc) {
      n_tile = std::stoi(argv[++i]);
    } else if (arg == "--enable-sptc-candidates") {
      enable_sptc_candidates = true;
    } else if (arg == "--theta-sptc" && i + 1 < argc) {
      theta_sptc = std::stof(argv[++i]);
    } else if (arg == "--rho-false" && i + 1 < argc) {
      rho_false = std::stof(argv[++i]);
    } else if (arg == "--summary-csv" && i + 1 < argc) {
      summary_csv = argv[++i];
    } else if (arg == "--row-group-hist-csv" && i + 1 < argc) {
      row_group_hist_csv = argv[++i];
    } else if (arg == "--row-group-window-csv" && i + 1 < argc) {
      row_group_window_csv = argv[++i];
    } else if (arg == "--tf32-adaptive-flush-csv" && i + 1 < argc) {
      tf32_adaptive_flush_csv = argv[++i];
    } else if (arg == "--fast-matrix-market") {
      fast_matrix_market = true;
    } else if (arg == "--summary-only") {
      summary_only = true;
    } else if (arg == "--help" || arg == "-h") {
      usage(argv[0]);
      return 0;
    } else {
      usage(argv[0]);
      return 2;
    }
  }

  try {
    const STCC::CSRMatrix csr =
        matrix_path.empty()
            ? STCC::make_toy_matrix(toy)
            : (fast_matrix_market ? STCC::read_matrix_market_fast(matrix_path)
                                  : STCC::read_matrix_market(matrix_path));
    const bool needs_default_format =
        !summary_csv.empty() || !row_group_hist_csv.empty() || !row_group_window_csv.empty() ||
        !summary_only || tf32_adaptive_flush_csv.empty();

    STCC::DualBitTCF format;
    if (needs_default_format) {
      STCC::ConversionParams params;
      params.n_tile = n_tile;
      params.enable_sptc_candidates = enable_sptc_candidates;
      params.collect_diagnostics = true;
      params.theta_sptc = theta_sptc;
      params.rho_false = rho_false;
      format = STCC::convert_csr_to_dual_bittcf(csr, params);
    }

    if (!tf32_adaptive_flush_csv.empty()) {
      STCC::ConversionParams tf32_params;
      tf32_params.n_tile = n_tile;
      tf32_params.build_tf32_window_tc = true;
      const STCC::DualBitTCF tf32_format = STCC::convert_csr_to_dual_bittcf(csr, tf32_params);
      write_tf32_adaptive_flush_csv(tf32_adaptive_flush_csv, csr, n_tile, tf32_format);
    }

    if (summary_only && !tf32_adaptive_flush_csv.empty() && !needs_default_format) {
      return 0;
    }

    if (!summary_csv.empty()) {
      write_summary_csv(summary_csv, csr, n_tile, format);
    }
    if (!row_group_hist_csv.empty()) {
      write_row_group_histogram_csv(row_group_hist_csv, csr, n_tile, format);
    }
    if (!row_group_window_csv.empty()) {
      write_row_group_window_csv(row_group_window_csv, csr, n_tile, format);
    }
    if (summary_only &&
        (!summary_csv.empty() || !row_group_hist_csv.empty() || !row_group_window_csv.empty() ||
         !tf32_adaptive_flush_csv.empty())) {
      return 0;
    }

    std::cout << "{\n";
    std::cout << "  \"matrix\": \"" << csr.name << "\",\n";
    std::cout << "  \"rows\": " << csr.rows << ",\n";
    std::cout << "  \"cols\": " << csr.cols << ",\n";
    std::cout << "  \"nnz\": " << csr.nnz << ",\n";
    std::cout << "  \"task_count\": " << format.stats.task_count << ",\n";
    std::cout << "  \"cuda_task_count\": " << format.stats.cuda_task_count << ",\n";
    std::cout << "  \"sp_task_count\": " << format.stats.sp_task_count << ",\n";
    std::cout << "  \"false_zero_ratio\": " << format.stats.false_zero_ratio << ",\n";
    std::cout << "  \"metadata_bytes\": " << format.stats.metadata_bytes << ",\n";
    std::cout << "  \"tasks\": [\n";
    for (size_t i = 0; i < format.tasks.size(); ++i) {
      const STCC::TaskDesc& task = format.tasks[i];
      const STCC::RawMask128 raw = format.raw_masks_16x8[i];
      std::cout << "    {\"task_id\": " << task.task_id
                << ", \"path\": \"" << STCC::path_type_name(task.path_type)
                << "\", \"row_base\": " << task.row_base
                << ", \"row_span\": " << task.row_span
                << ", \"rhs_tile_id\": " << task.rhs_tile_id
                << ", \"nnz\": " << task.nnz_count
                << ", \"index_offset\": " << task.index_offset
                << ", \"value_offset\": " << task.value_offset
                << ", \"meta_offset\": " << task.meta_offset
                << ", \"false_zero\": " << task.false_zero_count
                << ", \"cost\": " << task.estimated_cost
                << ", \"sptc_value_count\": " << STCC::sptc_value_count_for_task(task)
                << ", \"sptc_group_count\": " << STCC::sptc_group_count_for_task(task)
                << ", \"row_mask\": " << format.row_masks[i]
                << ", \"raw_mask_lo\": " << raw.lo
                << ", \"raw_mask_hi\": " << raw.hi << "}";
      if (i + 1 != format.tasks.size()) {
        std::cout << ",";
      }
      std::cout << "\n";
    }
    std::cout << "  ]\n";
    std::cout << "  ,\"sp_metadata\": [\n";
    for (size_t i = 0; i < format.sp_metadata.size(); ++i) {
      const STCC::SpTCGroupMeta meta = STCC::decode_sptc_group_metadata(format.sp_metadata[i]);
      std::cout << "    {\"offset\": " << i
                << ", \"encoded\": " << format.sp_metadata[i]
                << ", \"row_local\": " << static_cast<int>(meta.row_local)
                << ", \"group_id\": " << static_cast<int>(meta.group_id)
                << ", \"pos0\": " << static_cast<int>(meta.pos0)
                << ", \"pos1\": " << static_cast<int>(meta.pos1)
                << ", \"real_mask\": " << static_cast<int>(meta.real_mask)
                << ", \"valid\": " << (meta.valid ? "true" : "false") << "}";
      if (i + 1 != format.sp_metadata.size()) {
        std::cout << ",";
      }
      std::cout << "\n";
    }
    std::cout << "  ],\n";
    std::cout << "  \"sp_value_count\": " << format.sp_values.size() << "\n";
    std::cout << "  ,\"sp_ptx_value_count\": " << format.sp_ptx_values.size() << ",\n";
    std::cout << "  \"sp_ptx_metadata_count\": " << format.sp_ptx_metadata.size() << ",\n";
    std::cout << "  \"sp_ptx_k_column_count\": " << format.sp_ptx_k_columns.size() << ",\n";
    std::cout << "  \"sp_ptx_k_column_packed16_count\": "
              << format.sp_ptx_k_columns_packed16.size() << "\n";
    std::cout << "}\n";
  } catch (const std::exception& error) {
    std::cerr << "format_debug_dump failed: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
