#include "STCC/STCC_preprocess.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>

namespace STCC {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start, Clock::time_point stop) {
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

uint8_t encode_hist_code(const CSRMatrix& csr, int row_base, int row_span) {
  int empty = 0;
  int short_rows = 0;
  int medium_rows = 0;
  int long_rows = 0;
  for (int row = row_base; row < std::min(csr.rows, row_base + row_span); ++row) {
    const int nnz = csr.row_ptr[row + 1] - csr.row_ptr[row];
    if (nnz == 0) {
      ++empty;
    } else if (nnz <= 4) {
      ++short_rows;
    } else if (nnz <= 16) {
      ++medium_rows;
    } else {
      ++long_rows;
    }
  }
  return static_cast<uint8_t>((std::min(empty, 3) << 6) | (std::min(short_rows, 3) << 4) |
                              (std::min(medium_rows, 3) << 2) | std::min(long_rows, 3));
}

uint16_t count_unique_cols(const CSRMatrix& csr, int row_base, int row_span) {
  std::vector<int> cols;
  for (int row = row_base; row < std::min(csr.rows, row_base + row_span); ++row) {
    for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
      cols.push_back(csr.col_idx[ptr]);
    }
  }
  std::sort(cols.begin(), cols.end());
  cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
  return static_cast<uint16_t>(std::min<size_t>(cols.size(), std::numeric_limits<uint16_t>::max()));
}

uint16_t popcount64(uint64_t value) {
#if defined(__GNUG__)
  return static_cast<uint16_t>(__builtin_popcountll(value));
#else
  uint16_t count = 0;
  while (value != 0) {
    value &= value - 1;
    ++count;
  }
  return count;
#endif
}

}  // namespace

std::vector<Unit> build_units(const CSRMatrix& csr, const ConversionParams& params) {
  std::vector<Unit> units;
  uint32_t unit_id = 0;
  for (int row_base = 0; row_base < csr.rows; row_base += params.row_window) {
    const int row_span = std::min(params.row_window, csr.rows - row_base);
    const int window_id = row_base / params.row_window;
    int nnz = 0;
    int first_col = csr.cols;
    for (int row = row_base; row < row_base + row_span; ++row) {
      for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
        ++nnz;
        first_col = std::min(first_col, csr.col_idx[ptr]);
      }
    }
    if (nnz == 0) {
      continue;
    }

    Unit unit;
    unit.unit_id = unit_id++;
    unit.window_id = static_cast<uint32_t>(window_id);
    unit.row_base = static_cast<uint32_t>(row_base);
    unit.col_base = static_cast<uint32_t>(first_col == csr.cols ? 0 : first_col);
    unit.row_mask = build_row_mask_for_rows(row_base, row_span);
    unit.nnz =
        static_cast<uint16_t>(std::min<int>(nnz, std::numeric_limits<uint16_t>::max()));
    unit.group_id = static_cast<uint8_t>(window_id % 255);
    unit.hist_code = encode_hist_code(csr, row_base, row_span);
    unit.b_tile_id = static_cast<uint16_t>(unit.col_base / std::max(1, params.rhs_tile_width));
    const uint16_t unique_cols = count_unique_cols(csr, row_base, row_span);
    unit.utility_hint =
        static_cast<float>(unit.nnz) + 0.25F * static_cast<float>(unique_cols) -
        0.1F * static_cast<float>(row_span);
    units.push_back(unit);
  }
  return units;
}

MatchEdge score_pair(const Unit& lhs, const Unit& rhs) {
  MatchEdge edge;
  edge.u = lhs.unit_id;
  edge.v = rhs.unit_id;
  const uint16_t overlap = popcount64(lhs.row_mask & rhs.row_mask);
  const uint16_t row_union = popcount64(lhs.row_mask | rhs.row_mask);
  edge.real_nnz = static_cast<uint16_t>(
      std::min<int>(lhs.nnz + rhs.nnz, std::numeric_limits<uint16_t>::max()));
  edge.false_zero = static_cast<uint16_t>(
      std::max<int>(0, 2 * static_cast<int>(row_union) - static_cast<int>(edge.real_nnz)));
  edge.rhs_reuse = lhs.b_tile_id == rhs.b_tile_id ? 1 : 0;
  edge.write_cost = static_cast<uint16_t>(std::abs(static_cast<int>(lhs.row_base) -
                                                   static_cast<int>(rhs.row_base)));
  edge.feasible = overlap <= row_union;
  const float saved_blocks = 1.0F;
  edge.score = 2.0F * saved_blocks + 2.0F * static_cast<float>(edge.real_nnz) -
               1.5F * static_cast<float>(edge.false_zero) +
               0.5F * static_cast<float>(edge.rhs_reuse) -
               1.0F * static_cast<float>(edge.write_cost > 16 ? 1 : 0);
  return edge;
}

PreprocessReport run_STCC_preprocess_mvp(const CSRMatrix& csr, const ConversionParams& params,
                                         int top_k) {
  const auto start = Clock::now();
  PreprocessReport report;
  report.units = build_units(csr, params);

  const auto candidate_start = Clock::now();
  std::vector<uint8_t> matched(report.units.size(), 0);
  for (size_t i = 0; i < report.units.size(); ++i) {
    if (matched[i]) {
      continue;
    }
    std::vector<MatchEdge> candidates;
    for (size_t j = i + 1; j < report.units.size(); ++j) {
      if (matched[j]) {
        continue;
      }
      MatchEdge edge = score_pair(report.units[i], report.units[j]);
      if (edge.feasible) {
        candidates.push_back(edge);
      }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const MatchEdge& lhs, const MatchEdge& rhs) { return lhs.score > rhs.score; });
    if (top_k > 0 && static_cast<int>(candidates.size()) > top_k) {
      candidates.resize(static_cast<size_t>(top_k));
    }
    if (!candidates.empty() && candidates.front().score > params.theta_sptc) {
      const MatchEdge& best = candidates.front();
      const auto rhs_it =
          std::find_if(report.units.begin(), report.units.end(),
                       [&](const Unit& unit) { return unit.unit_id == best.v; });
      if (rhs_it != report.units.end()) {
        matched[i] = 1;
        matched[static_cast<size_t>(std::distance(report.units.begin(), rhs_it))] = 1;
        report.selected_edges.push_back(best);
      }
    }
  }
  const auto candidate_stop = Clock::now();

  report.matched_units =
      static_cast<uint32_t>(std::accumulate(matched.begin(), matched.end(), uint32_t{0}));
  report.cuda_units = static_cast<uint32_t>(report.units.size()) - report.matched_units;
  report.matching_ratio = report.units.empty()
                              ? 0.0F
                              : static_cast<float>(report.matched_units) /
                                    static_cast<float>(report.units.size());

  const auto conversion_start = Clock::now();
  ConversionParams diagnostic_params = params;
  diagnostic_params.collect_diagnostics = true;
  report.format = convert_csr_to_dual_bittcf(csr, diagnostic_params);
  const auto conversion_stop = Clock::now();

  report.false_zero_ratio = report.format.stats.false_zero_ratio;
  report.padding_ratio = report.format.stats.padding_ratio;
  report.candidate_time_ms = elapsed_ms(candidate_start, candidate_stop);
  report.conversion_time_ms = elapsed_ms(conversion_start, conversion_stop);
  report.preprocess_time_ms = elapsed_ms(start, Clock::now());
  return report;
}

}  // namespace STCC
