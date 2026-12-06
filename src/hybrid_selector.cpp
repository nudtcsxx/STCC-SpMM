#include "STCC/hybrid_selector.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

namespace STCC {
namespace {

void rebuild_path_lists(DualBitTCF* format) {
  format->sp_task_ids.clear();
  format->cuda_task_ids.clear();
  format->hybrid_task_ids.clear();
  for (const TaskDesc& task : format->tasks) {
    if (task.path_type == static_cast<uint8_t>(PathType::SpTC)) {
      format->sp_task_ids.push_back(task.task_id);
    } else if (task.path_type == static_cast<uint8_t>(PathType::Hybrid)) {
      format->hybrid_task_ids.push_back(task.task_id);
    } else {
      format->cuda_task_ids.push_back(task.task_id);
    }
  }
  format->stats.task_count = static_cast<uint32_t>(format->tasks.size());
  format->stats.sp_task_count = static_cast<uint32_t>(format->sp_task_ids.size());
  format->stats.cuda_task_count = static_cast<uint32_t>(format->cuda_task_ids.size());
  format->stats.hybrid_task_count = static_cast<uint32_t>(format->hybrid_task_ids.size());
  format->stats.false_zero_count = 0;
  format->stats.real_nnz_in_tasks = 0;
  for (const TaskDesc& task : format->tasks) {
    format->stats.real_nnz_in_tasks += task.nnz_count;
    if (task.path_type == static_cast<uint8_t>(PathType::SpTC)) {
      format->stats.false_zero_count += task.false_zero_count;
    }
  }
  const float real = static_cast<float>(format->stats.real_nnz_in_tasks);
  const float false_zero = static_cast<float>(format->stats.false_zero_count);
  format->stats.false_zero_ratio =
      real + false_zero == 0.0F ? 0.0F : false_zero / (real + false_zero);
  format->stats.padding_ratio = real == 0.0F ? 0.0F : false_zero / real;
  if (!format->sp_task_ids.empty() && !format->cuda_task_ids.empty()) {
    format->execution_path = ExecutionPath::Mixed;
  } else if (!format->sp_task_ids.empty()) {
    format->execution_path = ExecutionPath::PureSpTC;
  } else {
    format->execution_path = ExecutionPath::PureCuda;
  }
  format->stats.metadata_bytes = format->tasks.size() * sizeof(TaskDesc) +
                                 format->sp_values.size() * sizeof(float) +
                                 format->sp_metadata.size() * sizeof(uint32_t) +
                                 format->sp_ptx_values.size() * sizeof(float) +
                                 format->sp_ptx_metadata.size() * sizeof(uint32_t) +
                                 format->sp_ptx_k_columns.size() * sizeof(uint32_t) +
                                 format->sp_ptx_k_columns_packed16.size() * sizeof(uint32_t) +
                                 format->padded_tc_block_starts.size() * sizeof(uint32_t) +
                                 format->padded_tc_block_ends.size() * sizeof(uint32_t) +
                                 format->padded_tc_block_ranges.size() * sizeof(uint32_t) +
                                 cuda_storage_count(*format) * (sizeof(int) + sizeof(float)) +
                                 format->cuda_row_id_local.size() * sizeof(uint16_t) +
                                 format->vector_row_offsets.size() * sizeof(int) +
                                 format->vector_col_idx.size() * sizeof(int) +
                                 format->vector_values.size() * sizeof(float) +
                                 format->tf32_window_offsets.size() * sizeof(uint32_t) +
                                 format->tf32_tile_offsets.size() * sizeof(uint32_t) +
                                 format->tf32_columns.size() * sizeof(uint32_t) +
                                 format->tf32_columns_u16.size() * sizeof(uint16_t) +
                                 format->tf32_masks.size() * sizeof(uint64_t) +
                                 format->tf32_values.size() * sizeof(float) +
                                 format->row_masks.size() * sizeof(uint64_t) +
                                 format->raw_masks_16x8.size() * sizeof(RawMask128) +
                                 format->task_cost.size() * sizeof(float);
}

void compact_sptc_ptx_storage(DualBitTCF* format,
                              const std::vector<uint32_t>& old_sp_task_ids) {
  const size_t old_count = old_sp_task_ids.size();
  if (format->sp_ptx_values.size() != old_count * 128U ||
      format->sp_ptx_metadata.size() != old_count * 8U ||
      format->sp_ptx_k_columns.size() != old_count * 16U) {
    return;
  }
  std::vector<size_t> old_ordinal(format->tasks.size(), std::numeric_limits<size_t>::max());
  for (size_t index = 0; index < old_sp_task_ids.size(); ++index) {
    if (old_sp_task_ids[index] < old_ordinal.size()) {
      old_ordinal[old_sp_task_ids[index]] = index;
    }
  }

  std::vector<float> values;
  std::vector<uint32_t> metadata;
  std::vector<uint32_t> columns;
  std::vector<uint32_t> packed_columns;
  const bool has_packed_columns = format->sp_ptx_k_columns_packed16.size() == old_count * 8U;
  for (const TaskDesc& task : format->tasks) {
    if (task.path_type != static_cast<uint8_t>(PathType::SpTC)) {
      continue;
    }
    const size_t ordinal = old_ordinal[task.task_id];
    if (ordinal == std::numeric_limits<size_t>::max()) {
      continue;
    }
    values.insert(values.end(), format->sp_ptx_values.begin() + ordinal * 128U,
                  format->sp_ptx_values.begin() + (ordinal + 1U) * 128U);
    metadata.insert(metadata.end(), format->sp_ptx_metadata.begin() + ordinal * 8U,
                    format->sp_ptx_metadata.begin() + (ordinal + 1U) * 8U);
    columns.insert(columns.end(), format->sp_ptx_k_columns.begin() + ordinal * 16U,
                   format->sp_ptx_k_columns.begin() + (ordinal + 1U) * 16U);
    if (has_packed_columns) {
      packed_columns.insert(packed_columns.end(),
                            format->sp_ptx_k_columns_packed16.begin() + ordinal * 8U,
                            format->sp_ptx_k_columns_packed16.begin() + (ordinal + 1U) * 8U);
    }
  }
  format->sp_ptx_values = std::move(values);
  format->sp_ptx_metadata = std::move(metadata);
  format->sp_ptx_k_columns = std::move(columns);
  format->sp_ptx_k_columns_packed16 = std::move(packed_columns);
  format->padded_tc_block_starts.clear();
  format->padded_tc_block_ends.clear();
  format->padded_tc_block_ranges.clear();
}

void coalesce_padded_cuda_fallbacks(DualBitTCF* format) {
  if (format == nullptr || format->tasks.empty()) {
    return;
  }
  const int* old_cols = cuda_col_idx_data(*format);
  const float* old_values = cuda_values_data(*format);
  const std::vector<uint16_t> old_row_ids = format->cuda_row_id_local;

  std::vector<TaskDesc> tasks;
  std::vector<int> cols;
  std::vector<float> values;
  std::vector<uint16_t> row_ids;
  tasks.reserve(format->tasks.size());
  cols.reserve(cuda_storage_count(*format));
  values.reserve(cuda_storage_count(*format));
  row_ids.reserve(old_row_ids.size());

  auto copy_task = [&](const TaskDesc& source) {
    TaskDesc task = source;
    task.task_id = static_cast<uint32_t>(tasks.size());
    task.index_offset = static_cast<uint32_t>(cols.size());
    task.row_id_offset = static_cast<uint32_t>(row_ids.size());
    if (source.path_type != static_cast<uint8_t>(PathType::SpTC)) {
      for (uint32_t local = 0; local < source.nnz_count; ++local) {
        const uint32_t offset = source.index_offset + local;
        cols.push_back(old_cols[offset]);
        values.push_back(old_values[offset]);
        if (source.row_span > 1U) {
          row_ids.push_back(old_row_ids[source.row_id_offset + local]);
        }
      }
    }
    tasks.push_back(task);
  };

  for (size_t index = 0; index < format->tasks.size();) {
    const TaskDesc& first = format->tasks[index];
    if ((first.flags & kTaskFlagPaddedTc) == 0U) {
      copy_task(first);
      ++index;
      continue;
    }

    const uint32_t row_base = first.row_base;
    const uint16_t row_span = first.row_span;
    std::array<std::vector<std::pair<int, float>>, 16> fallback_rows;
    bool block_has_sptc = false;
    size_t end = index;
    while (end < format->tasks.size()) {
      const TaskDesc& source = format->tasks[end];
      if ((source.flags & kTaskFlagPaddedTc) == 0U || source.row_base != row_base) {
        break;
      }
      if (source.path_type == static_cast<uint8_t>(PathType::SpTC)) {
        block_has_sptc = true;
        copy_task(source);
      } else {
        for (uint32_t local = 0; local < source.nnz_count; ++local) {
          const uint32_t offset = source.index_offset + local;
          const uint16_t local_row = old_row_ids[source.row_id_offset + local];
          fallback_rows[local_row].emplace_back(old_cols[offset], old_values[offset]);
        }
      }
      ++end;
    }

    auto append_fallback_task = [&](uint16_t first_row, uint16_t task_row_span,
                                    size_t entry_begin, size_t entry_count,
                                    bool heavy) {
      TaskDesc task;
      task.task_id = static_cast<uint32_t>(tasks.size());
      task.row_base = row_base + first_row;
      task.index_offset = static_cast<uint32_t>(cols.size());
      task.row_id_offset = static_cast<uint32_t>(row_ids.size());
      task.output_offset = task.row_base * static_cast<uint32_t>(format->n_tile);
      task.nnz_count = static_cast<uint16_t>(entry_count);
      task.row_span = task_row_span;
      task.expected_fma = static_cast<uint16_t>(std::min<size_t>(
          entry_count * static_cast<size_t>(format->n_tile),
          std::numeric_limits<uint16_t>::max()));
      task.n_tile_id = static_cast<uint8_t>(format->n_tile / 32);
      task.path_type = static_cast<uint8_t>(PathType::CUDA);
      task.flags = block_has_sptc || heavy ? kTaskFlagAccumulate : 0U;
      if (task_row_span > 1U) {
        task.flags |= kTaskFlagShortPack;
      }
      if (heavy) {
        task.flags |= kTaskFlagHeavy;
      }
      const auto& first_entries = fallback_rows[first_row];
      task.rhs_tile_id = static_cast<uint16_t>(std::min<int>(
          first_entries[entry_begin].first / 32, std::numeric_limits<uint16_t>::max()));
      task.estimated_cost = static_cast<float>(entry_count) *
                                (1.0F + 0.008F * static_cast<float>(format->n_tile)) +
                            2.0F;
      task.balance_group_id = static_cast<uint8_t>(std::min<int>(
          static_cast<int>(task.estimated_cost / 256.0F),
          std::numeric_limits<uint8_t>::max()));
      if (task_row_span == 1U) {
        for (size_t entry = entry_begin; entry < entry_begin + entry_count; ++entry) {
          cols.push_back(first_entries[entry].first);
          values.push_back(first_entries[entry].second);
        }
      } else {
        for (uint16_t local = 0; local < task_row_span; ++local) {
          for (const auto& entry : fallback_rows[first_row + local]) {
            cols.push_back(entry.first);
            values.push_back(entry.second);
            row_ids.push_back(local);
          }
        }
      }
      tasks.push_back(task);
    };

    constexpr size_t kShortRowNnz = 8U;
    constexpr size_t kShortRowsPerTask = 4U;
    constexpr size_t kHeavyRowNnz = 128U;
    for (uint16_t local_row = 0; local_row < row_span;) {
      const auto& entries = fallback_rows[local_row];
      if (entries.empty()) {
        ++local_row;
        continue;
      }
      if (entries.size() > kHeavyRowNnz) {
        for (size_t begin = 0; begin < entries.size(); begin += kHeavyRowNnz) {
          append_fallback_task(local_row, 1U, begin,
                               std::min(kHeavyRowNnz, entries.size() - begin), true);
        }
        ++local_row;
        continue;
      }
      if (entries.size() <= kShortRowNnz) {
        uint16_t packed_rows = 1;
        size_t packed_nnz = entries.size();
        while (local_row + packed_rows < row_span &&
               packed_rows < kShortRowsPerTask &&
               !fallback_rows[local_row + packed_rows].empty() &&
               fallback_rows[local_row + packed_rows].size() <= kShortRowNnz) {
          packed_nnz += fallback_rows[local_row + packed_rows].size();
          ++packed_rows;
        }
        append_fallback_task(local_row, packed_rows, 0U, packed_nnz, false);
        local_row += packed_rows;
        continue;
      }
      append_fallback_task(local_row, 1U, 0U, entries.size(), false);
      ++local_row;
    }
    index = end;
  }

  format->tasks = std::move(tasks);
  format->cuda_col_idx = std::move(cols);
  format->cuda_values = std::move(values);
  format->cuda_row_id_local = std::move(row_ids);
  format->external_cuda_col_idx = nullptr;
  format->external_cuda_values = nullptr;
  format->external_cuda_nnz = 0;
}

}  // namespace

const char* execution_mode_name(ExecutionMode mode) {
  switch (mode) {
    case ExecutionMode::PanelHybrid:
      return "panel_hybrid";
  }
  return "unknown";
}

DualBitTCF apply_hybrid_selector(DualBitTCF format, const SelectorParams& params, int n) {
  static_cast<void>(n);
  if (params.mode != ExecutionMode::PanelHybrid) {
    throw std::invalid_argument("unknown execution mode");
  }
  const std::vector<uint32_t> old_sp_task_ids = format.sp_task_ids;
  compact_sptc_ptx_storage(&format, old_sp_task_ids);
  coalesce_padded_cuda_fallbacks(&format);
  rebuild_path_lists(&format);
  return format;
}

}  // namespace STCC
