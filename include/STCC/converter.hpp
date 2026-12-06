#pragma once

#include "STCC/csr.hpp"
#include "STCC/dual_bittcf.hpp"

namespace STCC {

struct ConversionParams {
  int row_window = 16;
  int n_tile = 32;
  int short_row_threshold = 8;
  int short_rows_per_task = 4;
  int heavy_row_threshold = 128;
  int heavy_segment_nnz = 128;
  int rhs_tile_width = 32;
  int vector_row_length = 8;
  bool build_vector_row_tc = false;
  bool build_tf32_window_tc = false;
  bool enable_sptc_candidates = false;
  bool build_hybrid = false;
  bool allow_scaled_tc = false;
  bool collect_diagnostics = false;
  float theta_sptc = 8.0F;
  float rho_false = 0.35F;
};

DualBitTCF convert_csr_to_dual_bittcf(const CSRMatrix& csr,
                                      const ConversionParams& params);

uint64_t build_row_mask_for_rows(int row_base, int row_span);
RawMask128 build_raw_mask_16x8(const CSRMatrix& csr, int row_base, int col_base);

}  // namespace STCC
