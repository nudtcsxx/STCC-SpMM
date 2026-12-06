#include "padded_layout_builder.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace STCC::detail {
namespace {

struct WindowEntry {
  int col = 0;
  uint8_t row = 0;
  float value = 0.0F;
  uint64_t source_index = 0;
};

struct MpUnit {
  std::array<int, 2> columns = {0, 0};
  std::array<int, 2> value_slots = {-1, -1};
  uint32_t occupancy = 0;
};

bool source_entry_row_order(const PaddedSourceEntry& lhs,
                            const PaddedSourceEntry& rhs) {
  if (lhs.local_row != rhs.local_row) {
    return lhs.local_row < rhs.local_row;
  }
  if (lhs.col != rhs.col) {
    return lhs.col < rhs.col;
  }
  return lhs.source_index < rhs.source_index;
}

void sort_cuda_source_entries(std::vector<PaddedSourceEntry>* entries) {
  std::stable_sort(entries->begin(), entries->end(), source_entry_row_order);
}

float routing_weight(const char* name, float fallback) {
  const char* text = std::getenv(name);
  if (text == nullptr || text[0] == '\0') {
    return fallback;
  }
  char* end = nullptr;
  const float value = std::strtof(text, &end);
  return end != text && *end == '\0' && std::isfinite(value) && value >= 0.0F
             ? value
             : fallback;
}

const std::array<float, 16>& values_for_slot(
    const std::vector<std::array<float, 16>>& values, int slot) {
  static const std::array<float, 16> zero_values = {};
  return slot >= 0 ? values[static_cast<size_t>(slot)] : zero_values;
}

bool units_match(uint32_t lhs, uint32_t rhs) {
  constexpr uint32_t kHighBitsInPairs = 0xaaaaaaaaU;
  const uint32_t combined = lhs | rhs;
  return (((lhs & rhs) | ((combined << 1U) & combined)) &
          kHighBitsInPairs) == 0U;
}

void pick_positions(uint8_t real_mask, uint8_t* pos0, uint8_t* pos1) {
  uint8_t positions[4] = {0, 1, 2, 3};
  int count = 0;
  for (uint8_t pos = 0; pos < 4U; ++pos) {
    if ((real_mask & static_cast<uint8_t>(1U << pos)) != 0U) {
      positions[count++] = pos;
    }
  }
  for (uint8_t pos = 0; count < 2 && pos < 4U; ++pos) {
    if ((real_mask & static_cast<uint8_t>(1U << pos)) == 0U) {
      positions[count++] = pos;
    }
  }
  *pos0 = std::min(positions[0], positions[1]);
  *pos1 = std::max(positions[0], positions[1]);
}

PaddedGroupLayout make_group(
    const MpUnit& first, const MpUnit* second,
    const std::vector<std::array<float, 16>>& column_values) {
  PaddedGroupLayout group;
  group.columns[0] = first.columns[0];
  group.columns[1] = first.columns[1];
  if (first.value_slots[0] >= 0) {
    group.real_column_mask |= 1U << 0U;
  }
  if (first.value_slots[1] >= 0) {
    group.real_column_mask |= 1U << 1U;
  }
  if (second != nullptr) {
    group.columns[2] = second->columns[0];
    group.columns[3] = second->columns[1];
    if (second->value_slots[0] >= 0) {
      group.real_column_mask |= 1U << 2U;
    }
    if (second->value_slots[1] >= 0) {
      group.real_column_mask |= 1U << 3U;
    }
  }

  const std::array<const std::array<float, 16>*, 4> values = {
      &values_for_slot(column_values, first.value_slots[0]),
      &values_for_slot(column_values, first.value_slots[1]),
      second == nullptr
          ? &values_for_slot(column_values, -1)
          : &values_for_slot(column_values, second->value_slots[0]),
      second == nullptr
          ? &values_for_slot(column_values, -1)
          : &values_for_slot(column_values, second->value_slots[1]),
  };
  for (size_t row = 0; row < 16U; ++row) {
    uint8_t real_mask = 0;
    for (uint8_t position = 0; position < 4U; ++position) {
      group.values[row][position] = (*values[position])[row];
      if (group.values[row][position] != 0.0F) {
        real_mask |= static_cast<uint8_t>(1U << position);
      }
    }
    uint8_t pos0 = 0;
    uint8_t pos1 = 1;
    pick_positions(real_mask, &pos0, &pos1);
    group.selected_positions[row] = {pos0, pos1};
    const uint32_t selected_real =
        ((real_mask & static_cast<uint8_t>(1U << pos0)) != 0U ? 1U : 0U) +
        ((real_mask & static_cast<uint8_t>(1U << pos1)) != 0U ? 1U : 0U);
    group.real_nnz += selected_real;
    group.false_zero_count += 2U - selected_real;
  }
  return group;
}

PaddedGroupLayout make_zero_group() {
  MpUnit zero;
  return make_group(zero, nullptr, {});
}

}  // namespace

PaddedBlockLayout build_padded_block_layout(const CSRMatrix& csr, int row_base,
                                             float value_scale, int n_tile,
                                             PanelRoutePolicy panel_policy,
                                             bool sptc_available) {
  if (panel_policy != PanelRoutePolicy::Hybrid &&
      panel_policy != PanelRoutePolicy::AllSpTC &&
      panel_policy != PanelRoutePolicy::AllCuda) {
    throw std::invalid_argument("invalid panel route policy");
  }
  if (n_tile <= 0) {
    throw std::invalid_argument("panel N tile must be positive");
  }
  PaddedBlockLayout block;
  block.row_base = row_base;
  if (row_base < 0 || row_base >= csr.rows) {
    return block;
  }
  block.row_span = std::min(16, csr.rows - row_base);

  std::vector<WindowEntry> entries;
  for (int local_row = 0; local_row < block.row_span; ++local_row) {
    const int row = row_base + local_row;
    for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
      entries.push_back({csr.col_idx[static_cast<size_t>(ptr)],
                         static_cast<uint8_t>(local_row),
                         csr.values[static_cast<size_t>(ptr)],
                         static_cast<uint64_t>(ptr)});
    }
  }
  if (entries.empty()) {
    return block;
  }
  std::sort(entries.begin(), entries.end(),
            [](const WindowEntry& lhs, const WindowEntry& rhs) {
              if (lhs.col != rhs.col) {
                return lhs.col < rhs.col;
              }
              return lhs.row < rhs.row;
            });

  std::vector<int> columns;
  std::vector<uint32_t> column_source_nnz;
  std::vector<std::array<float, 16>> column_values;
  for (size_t begin = 0; begin < entries.size();) {
    const int column = entries[begin].col;
    columns.push_back(column);
    column_values.emplace_back();
    column_values.back().fill(0.0F);
    size_t end = begin;
    while (end < entries.size() && entries[end].col == column) {
      column_values.back()[entries[end].row] += entries[end].value * value_scale;
      ++end;
    }
    column_source_nnz.push_back(static_cast<uint32_t>(end - begin));
    begin = end;
  }
  block.unique_column_count = static_cast<uint32_t>(columns.size());

  constexpr size_t kPanelColumns = 64U;
  constexpr size_t kGroupsPerSptcTask = 4U;
  constexpr size_t kMaxCudaTaskNnz = 65535U;
  size_t panel_entry_begin = 0;
  for (size_t panel_begin = 0, panel_index = 0;
       panel_begin < columns.size();
       panel_begin += kPanelColumns, ++panel_index) {
    const size_t panel_end = std::min(columns.size(), panel_begin + kPanelColumns);
    size_t panel_entry_end = panel_entry_begin;
    while (panel_entry_end < entries.size() &&
           entries[panel_entry_end].col <= columns[panel_end - 1U]) {
      ++panel_entry_end;
    }

    if (panel_policy == PanelRoutePolicy::AllCuda ||
        (panel_policy == PanelRoutePolicy::Hybrid && !sptc_available)) {
      std::vector<PaddedSourceEntry> panel_entries;
      panel_entries.reserve(panel_entry_end - panel_entry_begin);
      for (size_t entry_index = panel_entry_begin;
           entry_index < panel_entry_end; ++entry_index) {
        const WindowEntry& entry = entries[entry_index];
        panel_entries.push_back(
            {entry.col, entry.value, entry.row, entry.source_index});
      }
      sort_cuda_source_entries(&panel_entries);
      for (size_t begin = 0; begin < panel_entries.size();
           begin += kMaxCudaTaskNnz) {
        PanelTaskLayout task;
        task.panel_index = static_cast<uint32_t>(panel_index);
        task.route = PanelTaskRoute::CUDA;
        const size_t end =
            std::min(panel_entries.size(), begin + kMaxCudaTaskNnz);
        task.source_entries.assign(panel_entries.begin() + begin,
                                   panel_entries.begin() + end);
        block.tasks.push_back(std::move(task));
      }
      panel_entry_begin = panel_entry_end;
      continue;
    }

    if (panel_policy == PanelRoutePolicy::AllSpTC) {
      constexpr float kMaxHalfFinite = 65504.0F;
      for (size_t column = panel_begin; column < panel_end; ++column) {
        for (const float value : column_values[column]) {
          if (!std::isfinite(value) || std::abs(value) > kMaxHalfFinite) {
            throw std::runtime_error(
                "all-sptc panel contains a value that cannot be represented safely as FP16");
          }
        }
      }
    }

    std::vector<MpUnit> units;
    units.reserve((panel_end - panel_begin + 1U) / 2U);
    for (size_t column = panel_begin; column < panel_end; column += 2U) {
      MpUnit unit;
      unit.columns[0] = columns[column];
      unit.value_slots[0] = static_cast<int>(column);
      if (column + 1U < panel_end) {
        unit.columns[1] = columns[column + 1U];
        unit.value_slots[1] = static_cast<int>(column + 1U);
      }
      for (uint32_t row = 0; row < 16U; ++row) {
        uint32_t count = column_values[column][row] != 0.0F ? 1U : 0U;
        if (column + 1U < panel_end && column_values[column + 1U][row] != 0.0F) {
          ++count;
        }
        unit.occupancy |= count << (row * 2U);
      }
      units.push_back(unit);
    }

    std::vector<uint8_t> matched(units.size(), 0U);
    std::vector<std::pair<size_t, size_t>> matched_pairs;
    for (size_t first = 0; first < units.size(); ++first) {
      if (matched[first] != 0U) {
        continue;
      }
      for (size_t second = first + 1U; second < units.size(); ++second) {
        if (matched[second] == 0U &&
            units_match(units[first].occupancy, units[second].occupancy)) {
          matched[first] = 1U;
          matched[second] = 1U;
          matched_pairs.emplace_back(first, second);
          break;
        }
      }
    }

    std::vector<std::pair<size_t, size_t>> sptc_groups;
    if (panel_policy == PanelRoutePolicy::AllSpTC) {
      sptc_groups = matched_pairs;
      for (size_t unit = 0; unit < units.size(); ++unit) {
        if (matched[unit] == 0U) {
          sptc_groups.emplace_back(unit, std::numeric_limits<size_t>::max());
        }
      }
    } else {
      sptc_groups = matched_pairs;
      for (size_t unit = 0; unit < units.size(); ++unit) {
        if (matched[unit] == 0U) {
          sptc_groups.emplace_back(unit, std::numeric_limits<size_t>::max());
        }
      }
      const auto group_source_nnz = [&](const std::pair<size_t, size_t>& group) {
        uint32_t count = 0U;
        const std::array<size_t, 2> owners = {group.first, group.second};
        for (const size_t unit : owners) {
          if (unit == std::numeric_limits<size_t>::max()) {
            continue;
          }
          const size_t first_column = panel_begin + unit * 2U;
          count += column_source_nnz[first_column];
          if (first_column + 1U < panel_end) {
            count += column_source_nnz[first_column + 1U];
          }
        }
        return count;
      };
      std::stable_sort(
          sptc_groups.begin(), sptc_groups.end(),
          [&](const auto& lhs, const auto& rhs) {
            return group_source_nnz(lhs) > group_source_nnz(rhs);
          });

      const bool low_row_density =
          csr.rows > 0 &&
          static_cast<double>(csr.nnz) / static_cast<double>(csr.rows) <= 8.0;
      const float nnz_weight =
          n_tile == 128
              ? routing_weight("STCC_HYBRID_N128_RESIDUAL_NNZ_WEIGHT",
                               low_row_density ? 0.3125F : 2.0F)
              : routing_weight("STCC_HYBRID_N32_RESIDUAL_NNZ_WEIGHT",
                               low_row_density ? 0.25F : 0.5F);
      const float row_weight =
          n_tile == 128
              ? routing_weight("STCC_HYBRID_N128_RESIDUAL_ROW_WEIGHT", 0.0F)
              : routing_weight("STCC_HYBRID_N32_RESIDUAL_ROW_WEIGHT", 0.0F);
      size_t best_group_count = std::min(kGroupsPerSptcTask,
                                         sptc_groups.size());
      float best_cost = std::numeric_limits<float>::infinity();
      for (size_t selected = best_group_count;;) {
        std::vector<uint8_t> selected_columns(panel_end - panel_begin, 0U);
        for (size_t group = 0; group < selected; ++group) {
          const std::array<size_t, 2> owners = {
              sptc_groups[group].first, sptc_groups[group].second};
          for (const size_t unit : owners) {
            if (unit == std::numeric_limits<size_t>::max()) {
              continue;
            }
            const size_t first_column = unit * 2U;
            selected_columns[first_column] = 1U;
            if (first_column + 1U < selected_columns.size()) {
              selected_columns[first_column + 1U] = 1U;
            }
          }
        }
        uint32_t residual_nnz = 0U;
        uint16_t residual_rows = 0U;
        uint16_t row_mask = 0U;
        for (size_t entry_index = panel_entry_begin;
             entry_index < panel_entry_end; ++entry_index) {
          const WindowEntry& entry = entries[entry_index];
          const auto column = std::lower_bound(columns.begin() + panel_begin,
                                               columns.begin() + panel_end,
                                               entry.col);
          const size_t local_column = static_cast<size_t>(
              column - (columns.begin() + panel_begin));
          if (selected_columns[local_column] == 0U) {
            ++residual_nnz;
            row_mask |= static_cast<uint16_t>(1U << entry.row);
          }
        }
        for (uint16_t mask = row_mask; mask != 0U; mask >>= 1U) {
          residual_rows += mask & 1U;
        }
        const float cost =
            static_cast<float>((selected + kGroupsPerSptcTask - 1U) /
                               kGroupsPerSptcTask) +
            nnz_weight * static_cast<float>(residual_nnz) +
            row_weight * static_cast<float>(residual_rows);
        if (cost < best_cost) {
          best_cost = cost;
          best_group_count = selected;
        }
        if (selected == sptc_groups.size()) {
          break;
        }
        selected = std::min(sptc_groups.size(),
                            selected + kGroupsPerSptcTask);
      }
      sptc_groups.resize(best_group_count);
    }

    std::vector<size_t> column_owner(panel_end - panel_begin,
                                     std::numeric_limits<size_t>::max());
    for (size_t group_begin = 0; group_begin < sptc_groups.size();
         group_begin += kGroupsPerSptcTask) {
      PanelTaskLayout task;
      task.panel_index = static_cast<uint32_t>(panel_index);
      task.route = PanelTaskRoute::SpTC;
      const size_t task_index = block.tasks.size();
      for (size_t local_group = 0; local_group < kGroupsPerSptcTask;
           ++local_group) {
        if (group_begin + local_group >= sptc_groups.size()) {
          task.groups[local_group] = make_zero_group();
          continue;
        }
        const auto pair = sptc_groups[group_begin + local_group];
        const bool has_second = pair.second != std::numeric_limits<size_t>::max();
        task.groups[local_group] = make_group(
            units[pair.first], has_second ? &units[pair.second] : nullptr,
            column_values);
        const std::array<size_t, 2> owners = {pair.first, pair.second};
        for (const size_t unit_index : owners) {
          if (unit_index == std::numeric_limits<size_t>::max()) {
            continue;
          }
          const size_t first_column = panel_begin + unit_index * 2U;
          column_owner[first_column - panel_begin] = task_index;
          if (first_column + 1U < panel_end) {
            column_owner[first_column + 1U - panel_begin] = task_index;
          }
        }
      }
      block.tasks.push_back(std::move(task));
    }

    size_t cuda_task_begin = std::numeric_limits<size_t>::max();
    if (panel_policy == PanelRoutePolicy::Hybrid) {
      cuda_task_begin = block.tasks.size();
      PanelTaskLayout cuda_task;
      cuda_task.panel_index = static_cast<uint32_t>(panel_index);
      cuda_task.route = PanelTaskRoute::CUDA;
      block.tasks.push_back(std::move(cuda_task));
      for (size_t column = panel_begin; column < panel_end; ++column) {
        if (column_owner[column - panel_begin] ==
            std::numeric_limits<size_t>::max()) {
          column_owner[column - panel_begin] = cuda_task_begin;
        }
      }
    }

    for (size_t entry_index = panel_entry_begin;
         entry_index < panel_entry_end; ++entry_index) {
      const WindowEntry& entry = entries[entry_index];
      const auto column = std::lower_bound(columns.begin() + panel_begin,
                                           columns.begin() + panel_end,
                                           entry.col);
      if (column == columns.begin() + panel_end || *column != entry.col) {
        throw std::logic_error("panel layout builder lost a source column");
      }
      const size_t owner = column_owner[static_cast<size_t>(column -
                                                             (columns.begin() + panel_begin))];
      block.tasks[owner].source_entries.push_back(
          {entry.col, entry.value, entry.row, entry.source_index});
    }
    panel_entry_begin = panel_entry_end;

    if (cuda_task_begin == std::numeric_limits<size_t>::max()) {
      continue;
    }
    if (block.tasks[cuda_task_begin].source_entries.empty()) {
      block.tasks.erase(block.tasks.begin() +
                        static_cast<std::ptrdiff_t>(cuda_task_begin));
      continue;
    }
    sort_cuda_source_entries(&block.tasks[cuda_task_begin].source_entries);
    if (block.tasks[cuda_task_begin].source_entries.size() > kMaxCudaTaskNnz) {
      std::vector<PaddedSourceEntry> residual =
          std::move(block.tasks[cuda_task_begin].source_entries);
      block.tasks.erase(block.tasks.begin() + static_cast<std::ptrdiff_t>(cuda_task_begin));
      for (size_t begin = 0; begin < residual.size(); begin += kMaxCudaTaskNnz) {
        PanelTaskLayout shard;
        shard.panel_index = static_cast<uint32_t>(panel_index);
        shard.route = PanelTaskRoute::CUDA;
        const size_t end = std::min(residual.size(), begin + kMaxCudaTaskNnz);
        shard.source_entries.assign(residual.begin() + begin, residual.begin() + end);
        block.tasks.push_back(std::move(shard));
      }
    }
  }
  return block;
}

PaddedLayoutWorkspace build_padded_layout_workspace(const CSRMatrix& csr,
                                                     float value_scale, int n_tile,
                                                     PanelRoutePolicy panel_policy,
                                                     bool sptc_available) {
  PaddedLayoutWorkspace workspace;
  workspace.value_scale = value_scale;
  workspace.n_tile = n_tile;
  workspace.panel_policy = panel_policy;
  workspace.blocks.reserve(static_cast<size_t>((csr.rows + 15) / 16));
  for (int row_base = 0; row_base < csr.rows; row_base += 16) {
    workspace.blocks.push_back(
        build_padded_block_layout(csr, row_base, value_scale, n_tile,
                                  panel_policy, sptc_available));
  }
  if (panel_policy == PanelRoutePolicy::Hybrid && sptc_available) {
    bool has_sptc = false;
    bool has_cuda = false;
    PaddedBlockLayout* best_block = nullptr;
    size_t best_task = 0U;
    size_t best_source_nnz = std::numeric_limits<size_t>::max();
    for (PaddedBlockLayout& block : workspace.blocks) {
      size_t block_sptc = 0U;
      for (const PanelTaskLayout& task : block.tasks) {
        has_sptc |= task.route == PanelTaskRoute::SpTC;
        has_cuda |= task.route == PanelTaskRoute::CUDA;
        block_sptc += task.route == PanelTaskRoute::SpTC ? 1U : 0U;
      }
      if (block_sptc < 2U) {
        continue;
      }
      for (size_t task_index = 0; task_index < block.tasks.size(); ++task_index) {
        const PanelTaskLayout& task = block.tasks[task_index];
        if (task.route == PanelTaskRoute::SpTC &&
            task.source_entries.size() < best_source_nnz) {
          best_block = &block;
          best_task = task_index;
          best_source_nnz = task.source_entries.size();
        }
      }
    }
    if (has_sptc && !has_cuda && best_block != nullptr) {
      best_block->tasks[best_task].route = PanelTaskRoute::CUDA;
    }
  }
  return workspace;
}

}  // namespace STCC::detail
