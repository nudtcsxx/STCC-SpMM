#pragma once

#include <cstdint>
#include <vector>

#include "STCC/converter.hpp"
#include "STCC/csr.hpp"

namespace STCC {

struct Unit {
  uint32_t unit_id = 0;
  uint32_t window_id = 0;
  uint32_t row_base = 0;
  uint32_t col_base = 0;
  uint64_t row_mask = 0;
  uint16_t nnz = 0;
  uint8_t group_id = 0;
  uint8_t hist_code = 0;
  uint16_t b_tile_id = 0;
  float utility_hint = 0.0F;
};

struct MatchEdge {
  uint32_t u = 0;
  uint32_t v = 0;
  float score = 0.0F;
  uint16_t false_zero = 0;
  uint16_t real_nnz = 0;
  uint16_t rhs_reuse = 0;
  uint16_t write_cost = 0;
  bool feasible = false;
};

struct PreprocessReport {
  std::vector<Unit> units;
  std::vector<MatchEdge> selected_edges;
  DualBitTCF format;
  double preprocess_time_ms = 0.0;
  double candidate_time_ms = 0.0;
  double conversion_time_ms = 0.0;
  uint32_t matched_units = 0;
  uint32_t cuda_units = 0;
  float matching_ratio = 0.0F;
  float false_zero_ratio = 0.0F;
  float padding_ratio = 0.0F;
};

std::vector<Unit> build_units(const CSRMatrix& csr, const ConversionParams& params);
MatchEdge score_pair(const Unit& lhs, const Unit& rhs);
PreprocessReport run_STCC_preprocess_mvp(const CSRMatrix& csr, const ConversionParams& params,
                                         int top_k);

}  // namespace STCC
