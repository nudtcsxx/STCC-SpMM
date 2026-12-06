#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "STCC/csr.hpp"
#include "STCC/execution_plan.hpp"

namespace STCC::detail {

struct PaddedSourceEntry {
  int col = 0;
  float value = 0.0F;
  uint8_t local_row = 0;
  uint64_t source_index = 0;
};

struct PaddedGroupLayout {
  std::array<int, 4> columns = {0, 0, 0, 0};
  std::array<std::array<float, 4>, 16> values = {};
  std::array<std::array<uint8_t, 2>, 16> selected_positions = {};
  uint8_t real_column_mask = 0;
  uint32_t real_nnz = 0;
  uint32_t false_zero_count = 0;
};

enum class PanelTaskRoute : uint8_t {
  SpTC,
  CUDA,
};

struct PanelTaskLayout {
  uint32_t panel_index = 0;
  PanelTaskRoute route = PanelTaskRoute::CUDA;
  std::array<PaddedGroupLayout, 4> groups = {};
  std::vector<PaddedSourceEntry> source_entries;
};

struct PaddedBlockLayout {
  int row_base = 0;
  int row_span = 0;
  uint32_t unique_column_count = 0;
  std::vector<PanelTaskLayout> tasks;
};

struct PaddedLayoutWorkspace {
  float value_scale = 1.0F;
  int n_tile = 32;
  PanelRoutePolicy panel_policy = PanelRoutePolicy::Hybrid;
  std::vector<PaddedBlockLayout> blocks;
};

PaddedBlockLayout build_padded_block_layout(const CSRMatrix& csr, int row_base,
                                             float value_scale, int n_tile,
                                             PanelRoutePolicy panel_policy,
                                             bool sptc_available = true);

PaddedLayoutWorkspace build_padded_layout_workspace(const CSRMatrix& csr,
                                                     float value_scale, int n_tile,
                                                     PanelRoutePolicy panel_policy,
                                                     bool sptc_available = true);

}  // namespace STCC::detail
