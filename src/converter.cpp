#include "STCC/converter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

#include "STCC/layout_generator.hpp"
#include "STCC/hybrid_selector.hpp"
#include "STCC/sptc_kernel.hpp"
#include "STCC/task_planner.hpp"

namespace STCC {
namespace {

struct Block24Estimate {
  bool feasible = true;
  int real_nnz = 0;
  int false_zero = 0;
};

struct WindowEntry {
  int col = 0;
  uint8_t row = 0;
  float value = 0.0F;
};

struct SptcOccupancyEntry {
  int col_base = 0;
  uint8_t group_slot = 0;
};

constexpr int kTf32WindowRows = 8;

bool env_flag_enabled(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') {
    return false;
  }
  return value[0] != '0';
}

Block24Estimate estimate_16x8_2to4(const CSRMatrix& csr, int row_base, int row_span,
                                   int col_base) {
  Block24Estimate estimate;
  const int max_row = std::min(csr.rows, row_base + row_span);
  const int max_col = std::min(csr.cols, col_base + 8);
  for (int row = row_base; row < max_row; ++row) {
    int group_counts[2] = {0, 0};
    for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
      const int col = csr.col_idx[ptr];
      if (col < col_base || col >= max_col) {
        continue;
      }
      const int group = (col - col_base) / 4;
      ++group_counts[group];
      ++estimate.real_nnz;
    }
    for (const int count : group_counts) {
      if (count > 2) {
        estimate.feasible = false;
      } else {
        estimate.false_zero += std::max(0, 2 - count);
      }
    }
  }
  return estimate;
}

float estimate_task_cost(uint32_t nnz_count, uint16_t false_zero_count, uint16_t row_span,
                         int n_tile, bool reduction) {
  const float rhs_load_bytes = static_cast<float>(nnz_count) * n_tile * sizeof(float);
  return 1.0F * static_cast<float>(nnz_count) +
         1.5F * static_cast<float>(false_zero_count) +
         0.002F * rhs_load_bytes +
         2.0F * static_cast<float>(row_span) +
         (reduction ? 16.0F : 0.0F);
}

float tensor_core_value_scale(const CSRMatrix& csr, bool allow_scaled_tc) {
  constexpr float kMaxHalfFinite = 65504.0F;
  constexpr float kScaleTarget = 60000.0F;
  float max_abs = 0.0F;
  for (const float value : csr.values) {
    if (!std::isfinite(value)) {
      return 0.0F;
    }
    max_abs = std::max(max_abs, std::abs(value));
  }
  if (max_abs == 0.0F) {
    return 1.0F;
  }
  if (max_abs <= kMaxHalfFinite) {
    return 1.0F;
  }
  if (!allow_scaled_tc) {
    return 0.0F;
  }
  return kScaleTarget / max_abs;
}

bool csr_rows_sorted_by_column(const CSRMatrix& csr) {
  if (csr.rows <= 0 || static_cast<int>(csr.row_ptr.size()) != csr.rows + 1) {
    return false;
  }
  for (int row = 0; row < csr.rows; ++row) {
    const int row_begin = csr.row_ptr[row];
    const int row_end = csr.row_ptr[row + 1];
    for (int ptr = row_begin + 1; ptr < row_end; ++ptr) {
      if (csr.col_idx[ptr] < csr.col_idx[ptr - 1]) {
        return false;
      }
    }
  }
  return true;
}

void collect_sorted_tf32_window(const CSRMatrix& csr, int row_begin, int row_end,
                                std::vector<int>* touched_cols,
                                std::vector<std::array<float, kTf32WindowRows>>* touched_values) {
  std::array<int, kTf32WindowRows> ptrs = {};
  std::array<int, kTf32WindowRows> ends = {};
  for (int local_row = 0; local_row < kTf32WindowRows; ++local_row) {
    const int row = row_begin + local_row;
    if (row < row_end) {
      ptrs[static_cast<size_t>(local_row)] = csr.row_ptr[row];
      ends[static_cast<size_t>(local_row)] = csr.row_ptr[row + 1];
    }
  }

  while (true) {
    int next_col = std::numeric_limits<int>::max();
    for (int local_row = 0; local_row < kTf32WindowRows; ++local_row) {
      const size_t row_index = static_cast<size_t>(local_row);
      if (ptrs[row_index] < ends[row_index]) {
        next_col = std::min(next_col, csr.col_idx[ptrs[row_index]]);
      }
    }
    if (next_col == std::numeric_limits<int>::max()) {
      break;
    }

    touched_cols->push_back(next_col);
    touched_values->emplace_back();
    std::array<float, kTf32WindowRows>& values = touched_values->back();
    values.fill(0.0F);
    for (int local_row = 0; local_row < kTf32WindowRows; ++local_row) {
      const size_t row_index = static_cast<size_t>(local_row);
      while (ptrs[row_index] < ends[row_index] &&
             csr.col_idx[ptrs[row_index]] == next_col) {
        values[row_index] += csr.values[ptrs[row_index]];
        ++ptrs[row_index];
      }
    }
  }
}

void build_vector_row_tc_storage(const CSRMatrix& csr, int vector_row_length,
                                 DualBitTCF* format, float value_scale) {
  if (format == nullptr || vector_row_length <= 0 || csr.rows <= 0 || csr.cols <= 0) {
    return;
  }
  const int vec_len = vector_row_length;
  const int vector_rows = (csr.rows + vec_len - 1) / vec_len;
  format->vector_row_length = vec_len;
  format->vector_row_offsets.assign(static_cast<size_t>(vector_rows) + 1U, 0);

  std::vector<int> column_slots(static_cast<size_t>(csr.cols), -1);
  std::vector<int> touched_cols;
  std::vector<std::array<float, 16>> touched_values;
  touched_cols.reserve(static_cast<size_t>(std::min<int64_t>(csr.cols, std::max<int64_t>(64, csr.nnz / 8))));
  touched_values.reserve(touched_cols.capacity());
  for (int vector_row = 0; vector_row < vector_rows; ++vector_row) {
    touched_cols.clear();
    touched_values.clear();
    const int row_begin = vector_row * vec_len;
    const int row_end = std::min(csr.rows, row_begin + vec_len);
    for (int row = row_begin; row < row_end; ++row) {
      const int local_row = row - row_begin;
      for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
        const int col = csr.col_idx[ptr];
        int slot = column_slots[static_cast<size_t>(col)];
        if (slot < 0) {
          slot = static_cast<int>(touched_values.size());
          column_slots[static_cast<size_t>(col)] = slot;
          touched_cols.push_back(col);
          touched_values.emplace_back();
          touched_values.back().fill(0.0F);
        }
        touched_values[static_cast<size_t>(slot)][static_cast<size_t>(local_row)] +=
            csr.values[ptr] * value_scale;
      }
    }
    std::sort(touched_cols.begin(), touched_cols.end());
    for (const int col : touched_cols) {
      const int slot = column_slots[static_cast<size_t>(col)];
      format->vector_col_idx.push_back(col);
      const std::array<float, 16>& values = touched_values[static_cast<size_t>(slot)];
      for (int local_row = 0; local_row < vec_len; ++local_row) {
        format->vector_values.push_back(values[static_cast<size_t>(local_row)]);
      }
      column_slots[static_cast<size_t>(col)] = -1;
    }
    format->vector_row_offsets[static_cast<size_t>(vector_row) + 1U] =
        static_cast<int>(format->vector_col_idx.size());
  }
}

void build_tf32_window_tc_storage(const CSRMatrix& csr, DualBitTCF* format) {
  if (format == nullptr || csr.rows <= 0 || csr.cols <= 0) {
    return;
  }

  constexpr int kWindowRows = kTf32WindowRows;
  constexpr int64_t kMaxDenseColumnSlots = 16'000'000;
  format->tf32_window_rows = kWindowRows;
  const int window_count = (csr.rows + kWindowRows - 1) / kWindowRows;
  format->tf32_window_offsets.assign(static_cast<size_t>(window_count) + 1U, 0U);
  format->tf32_tile_offsets.clear();
  format->tf32_columns.clear();
  format->tf32_columns_u16.clear();
  format->tf32_masks.clear();
  format->tf32_values.clear();
  format->tf32_tile_offsets.push_back(0U);

  const size_t nnz_count = static_cast<size_t>(std::max<int64_t>(0, csr.nnz));
  const size_t estimated_tile_count =
      (nnz_count + 7U) / 8U + static_cast<size_t>(window_count);
  format->tf32_tile_offsets.reserve(estimated_tile_count + 1U);
  const bool use_u16_columns =
      csr.cols <= 65535 && !env_flag_enabled("STCC_TF32_DISABLE_U16_COLUMNS");
  if (use_u16_columns) {
    format->tf32_columns_u16.reserve(estimated_tile_count * 8U);
  } else {
    format->tf32_columns.reserve(estimated_tile_count * 8U);
  }
  format->tf32_masks.reserve(estimated_tile_count);
  format->tf32_values.reserve(nnz_count);

  const int64_t cols = static_cast<int64_t>(csr.cols);
  const int64_t nnz = std::max<int64_t>(0, static_cast<int64_t>(csr.nnz));
  const double avg_row_nnz =
      csr.rows > 0 ? static_cast<double>(nnz) / static_cast<double>(csr.rows) : 0.0;
  const bool use_sorted_row_merge =
      avg_row_nnz <= 128.0 && csr_rows_sorted_by_column(csr);
  const bool use_dense_column_slots =
      !use_sorted_row_merge && cols <= kMaxDenseColumnSlots &&
      cols <= std::max<int64_t>(4096, nnz * 8);

  std::vector<int> column_slots;
  if (use_dense_column_slots) {
    column_slots.assign(static_cast<size_t>(csr.cols), -1);
  }
  std::vector<int> touched_cols;
  std::vector<std::array<float, kWindowRows>> touched_values;
  std::vector<WindowEntry> entries;
  touched_cols.reserve(static_cast<size_t>(
      std::min<int64_t>(cols, std::max<int64_t>(64, nnz / kWindowRows))));
  touched_values.reserve(touched_cols.capacity());

  for (int window = 0; window < window_count; ++window) {
    touched_cols.clear();
    touched_values.clear();
    const int row_begin = window * kWindowRows;
    const int row_end = std::min(csr.rows, row_begin + kWindowRows);

    if (use_sorted_row_merge) {
      collect_sorted_tf32_window(csr, row_begin, row_end, &touched_cols, &touched_values);
    } else if (use_dense_column_slots) {
      for (int row = row_begin; row < row_end; ++row) {
        const int local_row = row - row_begin;
        for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
          const int col = csr.col_idx[ptr];
          int slot = column_slots[static_cast<size_t>(col)];
          if (slot < 0) {
            slot = static_cast<int>(touched_values.size());
            column_slots[static_cast<size_t>(col)] = slot;
            touched_cols.push_back(col);
            touched_values.emplace_back();
            touched_values.back().fill(0.0F);
          }
          touched_values[static_cast<size_t>(slot)][static_cast<size_t>(local_row)] +=
              csr.values[ptr];
        }
      }
      std::sort(touched_cols.begin(), touched_cols.end());
    } else {
      int window_nnz = 0;
      for (int row = row_begin; row < row_end; ++row) {
        window_nnz += csr.row_ptr[row + 1] - csr.row_ptr[row];
      }
      entries.clear();
      entries.reserve(static_cast<size_t>(window_nnz));
      for (int row = row_begin; row < row_end; ++row) {
        const int local_row = row - row_begin;
        for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
          entries.push_back(
              {csr.col_idx[ptr], static_cast<uint8_t>(local_row), csr.values[ptr]});
        }
      }
      std::sort(entries.begin(), entries.end(), [](const WindowEntry& lhs,
                                                   const WindowEntry& rhs) {
        if (lhs.col != rhs.col) {
          return lhs.col < rhs.col;
        }
        return lhs.row < rhs.row;
      });

      for (size_t begin = 0; begin < entries.size();) {
        const int col = entries[begin].col;
        touched_cols.push_back(col);
        touched_values.emplace_back();
        touched_values.back().fill(0.0F);
        std::array<float, kWindowRows>& values = touched_values.back();
        size_t end = begin;
        while (end < entries.size() && entries[end].col == col) {
          values[entries[end].row] += entries[end].value;
          ++end;
        }
        begin = end;
      }
    }

    for (size_t tile_begin = 0; tile_begin < touched_cols.size(); tile_begin += 8U) {
      uint64_t mask = 0;
      const uint32_t value_offset = static_cast<uint32_t>(format->tf32_values.size());
      format->tf32_masks.push_back(0U);
      for (int local_col = 0; local_col < 8; ++local_col) {
        const size_t col_index = tile_begin + static_cast<size_t>(local_col);
        const bool active_col = col_index < touched_cols.size();
        if (use_u16_columns) {
          const uint16_t col =
              active_col ? static_cast<uint16_t>(touched_cols[col_index])
                         : std::numeric_limits<uint16_t>::max();
          format->tf32_columns_u16.push_back(col);
        } else {
          const uint32_t col =
              active_col ? static_cast<uint32_t>(touched_cols[col_index])
                         : std::numeric_limits<uint32_t>::max();
          format->tf32_columns.push_back(col);
        }
      }
      for (int local_row = 0; local_row < kWindowRows; ++local_row) {
        for (int local_col = 0; local_col < 8; ++local_col) {
          const size_t col_index = tile_begin + static_cast<size_t>(local_col);
          if (col_index >= touched_cols.size()) {
            continue;
          }
          const int slot =
              use_dense_column_slots
                  ? column_slots[static_cast<size_t>(touched_cols[col_index])]
                  : static_cast<int>(col_index);
          const float value = touched_values[static_cast<size_t>(slot)]
                                           [static_cast<size_t>(local_row)];
          if (value == 0.0F) {
            continue;
          }
          const int bit = local_row * 8 + local_col;
          mask |= uint64_t{1} << bit;
          format->tf32_values.push_back(value);
        }
      }
      format->tf32_masks.back() = mask;
      format->tf32_tile_offsets.push_back(
          value_offset + static_cast<uint32_t>(format->tf32_values.size() - value_offset));
    }

    if (use_dense_column_slots) {
      for (const int col : touched_cols) {
        column_slots[static_cast<size_t>(col)] = -1;
      }
    }
    format->tf32_window_offsets[static_cast<size_t>(window) + 1U] =
        static_cast<uint32_t>(format->tf32_masks.size());
  }
}

void finalize_tf32_window_only_stats(DualBitTCF* format) {
  if (format == nullptr) {
    return;
  }
  format->stats.task_count = static_cast<uint32_t>(format->tasks.size());
  format->stats.sp_task_count = static_cast<uint32_t>(format->sp_task_ids.size());
  format->stats.cuda_task_count = static_cast<uint32_t>(format->cuda_task_ids.size());
  format->stats.hybrid_task_count = static_cast<uint32_t>(format->hybrid_task_ids.size());
  format->stats.real_nnz_in_tasks = static_cast<uint64_t>(format->tf32_values.size());
  const uint64_t padded_slots = static_cast<uint64_t>(format->tf32_masks.size()) * 64U;
  format->stats.false_zero_count =
      padded_slots > format->stats.real_nnz_in_tasks
          ? padded_slots - format->stats.real_nnz_in_tasks
          : 0U;
  format->stats.metadata_bytes =
      format->tf32_window_offsets.size() * sizeof(uint32_t) +
      format->tf32_tile_offsets.size() * sizeof(uint32_t) +
      format->tf32_columns.size() * sizeof(uint32_t) +
      format->tf32_columns_u16.size() * sizeof(uint16_t) +
      format->tf32_masks.size() * sizeof(uint64_t) +
      format->tf32_values.size() * sizeof(float);
  const float real = static_cast<float>(format->stats.real_nnz_in_tasks);
  const float false_zero = static_cast<float>(format->stats.false_zero_count);
  format->stats.false_zero_ratio =
      (real + false_zero) == 0.0F ? 0.0F : false_zero / (real + false_zero);
  format->stats.padding_ratio = real == 0.0F ? 0.0F : false_zero / real;
}

void finalize_vector_row_only_stats(DualBitTCF* format) {
  if (format == nullptr) {
    return;
  }
  const uint64_t padded_slots = static_cast<uint64_t>(format->vector_values.size());
  const uint64_t real =
      static_cast<uint64_t>(std::max<int64_t>(0, format->stats.nnz));
  format->stats.task_count =
      static_cast<uint32_t>(format->vector_row_offsets.empty()
                                ? 0U
                                : format->vector_row_offsets.size() - 1U);
  format->stats.sp_task_count = 0;
  format->stats.cuda_task_count = 0;
  format->stats.hybrid_task_count = 0;
  format->stats.real_nnz_in_tasks = real;
  format->stats.false_zero_count = padded_slots > real ? padded_slots - real : 0U;
  format->stats.metadata_bytes =
      format->vector_row_offsets.size() * sizeof(int) +
      format->vector_col_idx.size() * sizeof(int) +
      format->vector_values.size() * sizeof(float);
  const float real_f = static_cast<float>(format->stats.real_nnz_in_tasks);
  const float false_zero = static_cast<float>(format->stats.false_zero_count);
  format->stats.false_zero_ratio =
      (real_f + false_zero) == 0.0F ? 0.0F : false_zero / (real_f + false_zero);
  format->stats.padding_ratio = real_f == 0.0F ? 0.0F : false_zero / real_f;
}

void pick_sptc_positions(uint8_t real_mask, uint8_t* pos0, uint8_t* pos1) {
  uint8_t positions[4] = {0, 1, 2, 3};
  int count = 0;
  for (uint8_t pos = 0; pos < 4; ++pos) {
    if ((real_mask & static_cast<uint8_t>(1U << pos)) != 0) {
      positions[count++] = pos;
    }
  }
  for (uint8_t pos = 0; count < 2 && pos < 4; ++pos) {
    if ((real_mask & static_cast<uint8_t>(1U << pos)) == 0) {
      positions[count++] = pos;
    }
  }
  *pos0 = positions[0];
  *pos1 = positions[1];
  if (*pos1 < *pos0) {
    const uint8_t tmp = *pos0;
    *pos0 = *pos1;
    *pos1 = tmp;
  }
}

void append_sptc_layout(DualBitTCF* format, const CSRMatrix& csr, const TaskDesc& task) {
  for (uint32_t local_row = 0; local_row < task.row_span; ++local_row) {
    const uint32_t row = task.row_base + local_row;
    for (uint8_t group = 0; group < 4; ++group) {
      const int group_col_base = static_cast<int>(task.col_base) + static_cast<int>(group) * 4;
      float group_values[4] = {0.0F, 0.0F, 0.0F, 0.0F};
      uint8_t real_mask = 0;
      if (row < static_cast<uint32_t>(csr.rows)) {
        for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
          const int local_col = csr.col_idx[ptr] - group_col_base;
          if (local_col < 0 || local_col >= 4) {
            continue;
          }
          group_values[local_col] = csr.values[ptr];
          real_mask |= static_cast<uint8_t>(1U << static_cast<uint8_t>(local_col));
        }
      }

      uint8_t pos0 = 0;
      uint8_t pos1 = 1;
      pick_sptc_positions(real_mask, &pos0, &pos1);
      format->sp_metadata.push_back(
          encode_sptc_group_metadata(static_cast<uint8_t>(local_row), group, pos0, pos1,
                                     real_mask));
      format->sp_values.push_back(group_values[pos0]);
      format->sp_values.push_back(group_values[pos1]);
    }
  }
}

void append_sptc_ptx_layout(DualBitTCF* format, const CSRMatrix& csr, const TaskDesc& task) {
  const uint32_t value_offset = static_cast<uint32_t>(format->sp_ptx_values.size());
  const uint32_t metadata_offset = static_cast<uint32_t>(format->sp_ptx_metadata.size());
  (void)value_offset;
  (void)metadata_offset;

  float group_values[16][4][4] = {};
  uint8_t group_positions[16][4][2] = {};
  for (uint32_t local_row = 0; local_row < 16U; ++local_row) {
    const uint32_t row = task.row_base + local_row;
    for (uint8_t group = 0; group < 4; ++group) {
      const int group_col_base = static_cast<int>(task.col_base) + static_cast<int>(group) * 4;
      float dense_group[4] = {0.0F, 0.0F, 0.0F, 0.0F};
      uint8_t real_mask = 0;
      if (local_row < task.row_span && row < static_cast<uint32_t>(csr.rows)) {
        for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
          const int local_col = csr.col_idx[ptr] - group_col_base;
          if (local_col < 0 || local_col >= 4) {
            continue;
          }
          dense_group[local_col] = csr.values[ptr];
          real_mask |= static_cast<uint8_t>(1U << static_cast<uint8_t>(local_col));
        }
      }

      uint8_t pos0 = 0;
      uint8_t pos1 = 1;
      pick_sptc_positions(real_mask, &pos0, &pos1);
      group_positions[local_row][group][0] = pos0;
      group_positions[local_row][group][1] = pos1;
      group_values[local_row][group][0] = dense_group[pos0];
      group_values[local_row][group][1] = dense_group[pos1];
    }
  }

  // MP-SpMM-compatible compressed A order for m16n8k16:
  // row-major compressed K for rows 0..7, then rows 8..15.
  for (uint32_t half_row_base = 0; half_row_base < 16U; half_row_base += 8U) {
    for (uint32_t local_half_row = 0; local_half_row < 8U; ++local_half_row) {
      const uint32_t local_row = half_row_base + local_half_row;
      for (uint32_t group = 0; group < 4U; ++group) {
        format->sp_ptx_values.push_back(group_values[local_row][group][0]);
        format->sp_ptx_values.push_back(group_values[local_row][group][1]);
      }
    }
  }

  for (uint32_t row_pair = 0; row_pair < 8U; ++row_pair) {
    uint8_t pair_positions[16] = {};
    for (uint32_t group = 0; group < 4U; ++group) {
      pair_positions[group * 2U] = group_positions[row_pair][group][0];
      pair_positions[group * 2U + 1U] = group_positions[row_pair][group][1];
      pair_positions[8U + group * 2U] = group_positions[row_pair + 8U][group][0];
      pair_positions[8U + group * 2U + 1U] = group_positions[row_pair + 8U][group][1];
    }
    format->sp_ptx_metadata.push_back(encode_sptc_ptx_metadata_word(pair_positions));
  }

  for (uint32_t k = 0; k < 16U; ++k) {
    format->sp_ptx_k_columns.push_back(task.col_base + k);
  }
}

void append_task(DualBitTCF* format, const CSRMatrix& csr, uint32_t row_base, uint32_t row_span,
                 int start_ptr, int end_ptr, const ConversionParams& params, uint8_t flags,
                 const TaskEstimate* planned = nullptr) {
  if (end_ptr <= start_ptr) {
    return;
  }
  if (planned != nullptr &&
      (planned->row_begin != row_base || planned->row_end != row_base + row_span ||
       planned->source_begin != static_cast<uint64_t>(start_ptr) ||
       planned->source_end != static_cast<uint64_t>(end_ptr) ||
       planned->flags != flags)) {
    throw std::logic_error("task plan and data layout generation input differ");
  }

  TaskDesc task;
  task.task_id = static_cast<uint32_t>(format->tasks.size());
  task.row_base = row_base;
  task.col_base = 0;
  task.value_offset = static_cast<uint32_t>(format->sp_values.size());
  task.meta_offset = static_cast<uint32_t>(format->sp_metadata.size());
  task.index_offset = static_cast<uint32_t>(format->cuda_col_idx.size());
  task.row_id_offset = static_cast<uint32_t>(format->cuda_row_id_local.size());
  task.output_offset = row_base * static_cast<uint32_t>(params.n_tile);
  task.nnz_count = static_cast<uint16_t>(
      std::min<int>(end_ptr - start_ptr, std::numeric_limits<uint16_t>::max()));
  task.row_span = static_cast<uint16_t>(row_span);
  task.expected_fma = static_cast<uint16_t>(
      std::min<int>((end_ptr - start_ptr) * params.n_tile, std::numeric_limits<uint16_t>::max()));
  task.n_tile_id = static_cast<uint8_t>(params.n_tile / 32);
  task.flags = flags;

  int min_col = csr.cols;
  for (uint32_t row = row_base; row < row_base + row_span; ++row) {
    const int row_start = std::max(start_ptr, csr.row_ptr[row]);
    const int row_end = std::min(end_ptr, csr.row_ptr[row + 1]);
    for (int ptr = row_start; ptr < row_end; ++ptr) {
      min_col = std::min(min_col, csr.col_idx[ptr]);
    }
  }
  const int rhs_tile_width = std::max(1, params.rhs_tile_width);
  task.rhs_tile_id = static_cast<uint16_t>(
      std::min<int>(min_col == csr.cols ? 0 : min_col / rhs_tile_width,
                    std::numeric_limits<uint16_t>::max()));

  if (planned != nullptr) {
    task.false_zero_count = static_cast<uint16_t>(std::min<uint32_t>(
        planned->false_zero_count, std::numeric_limits<uint16_t>::max()));
    task.path_type = static_cast<uint8_t>(PathType::CUDA);
  } else if (params.enable_sptc_candidates || params.collect_diagnostics) {
    const Block24Estimate estimate =
        estimate_16x8_2to4(csr, static_cast<int>(row_base), static_cast<int>(row_span), 0);
    const Block24Estimate estimate_hi =
        row_span == 16 ? estimate_16x8_2to4(csr, static_cast<int>(row_base),
                                            static_cast<int>(row_span), 8)
                       : Block24Estimate{};
    task.false_zero_count = static_cast<uint16_t>(
        std::min<int>(estimate.false_zero + estimate_hi.false_zero,
                      std::numeric_limits<uint16_t>::max()));
    task.path_type = static_cast<uint8_t>(PathType::CUDA);
  } else {
    task.path_type = static_cast<uint8_t>(PathType::CUDA);
  }

  const bool reduction = (flags & kTaskFlagHeavy) != 0;
  task.estimated_cost =
      planned != nullptr
          ? planned->cuda_cost
          : estimate_task_cost(task.nnz_count, task.false_zero_count, task.row_span,
                               params.n_tile, reduction);
  task.balance_group_id = static_cast<uint8_t>(
      std::min<int>(task.estimated_cost / 256.0F, std::numeric_limits<uint8_t>::max()));

  for (uint32_t row = row_base; row < row_base + row_span; ++row) {
    const int row_start = std::max(start_ptr, csr.row_ptr[row]);
    const int row_end = std::min(end_ptr, csr.row_ptr[row + 1]);
    for (int ptr = row_start; ptr < row_end; ++ptr) {
      format->cuda_col_idx.push_back(csr.col_idx[ptr]);
      format->cuda_values.push_back(csr.values[ptr]);
      format->cuda_row_id_local.push_back(static_cast<uint16_t>(row - row_base));
    }
  }

  if (params.collect_diagnostics) {
    format->row_masks.push_back(build_row_mask_for_rows(static_cast<int>(row_base),
                                                         static_cast<int>(row_span)));
    format->raw_masks_16x8.push_back(build_raw_mask_16x8(csr, static_cast<int>(row_base), 0));
    format->task_cost.push_back(task.estimated_cost);
  }

  if (task.path_type == static_cast<uint8_t>(PathType::SpTC)) {
    append_sptc_layout(format, csr, task);
    append_sptc_ptx_layout(format, csr, task);
    task.flags |= kTaskFlagSptcLayout;
    format->sp_task_ids.push_back(task.task_id);
  } else if (task.path_type == static_cast<uint8_t>(PathType::Hybrid)) {
    format->hybrid_task_ids.push_back(task.task_id);
  } else {
    format->cuda_task_ids.push_back(task.task_id);
  }
  format->stats.false_zero_count += task.false_zero_count;
  format->stats.real_nnz_in_tasks += task.nnz_count;
  format->tasks.push_back(task);
}

void append_default_single_row_task(DualBitTCF* format, const CSRMatrix& csr, int row,
                                    int start_ptr, int end_ptr, const ConversionParams& params,
                                    uint8_t flags, const TaskEstimate* planned = nullptr) {
  if (end_ptr <= start_ptr) {
    return;
  }
  if (planned != nullptr &&
      (planned->row_begin != static_cast<uint32_t>(row) ||
       planned->row_end != static_cast<uint32_t>(row + 1) ||
       planned->source_begin != static_cast<uint64_t>(start_ptr) ||
       planned->source_end != static_cast<uint64_t>(end_ptr) ||
       planned->flags != flags)) {
    throw std::logic_error("task plan and data layout generation input differ");
  }

  const uint32_t nnz_count = static_cast<uint32_t>(end_ptr - start_ptr);
  TaskDesc task;
  task.task_id = static_cast<uint32_t>(format->tasks.size());
  task.row_base = static_cast<uint32_t>(row);
  task.index_offset = static_cast<uint32_t>(start_ptr);
  task.row_id_offset = static_cast<uint32_t>(format->cuda_row_id_local.size());
  task.output_offset = static_cast<uint32_t>(row) * static_cast<uint32_t>(params.n_tile);
  task.nnz_count =
      static_cast<uint16_t>(std::min<uint32_t>(nnz_count, std::numeric_limits<uint16_t>::max()));
  task.row_span = 1;
  task.expected_fma = static_cast<uint16_t>(
      std::min<uint32_t>(nnz_count * static_cast<uint32_t>(params.n_tile),
                         std::numeric_limits<uint16_t>::max()));
  task.n_tile_id = static_cast<uint8_t>(params.n_tile / 32);
  task.path_type = static_cast<uint8_t>(PathType::CUDA);
  task.flags = flags;
  const int rhs_tile_width = std::max(1, params.rhs_tile_width);
  const int first_col = csr.col_idx[start_ptr];
  task.rhs_tile_id =
      static_cast<uint16_t>(std::min<int>(first_col / rhs_tile_width,
                                          std::numeric_limits<uint16_t>::max()));
  const bool reduction = (flags & kTaskFlagHeavy) != 0;
  task.estimated_cost =
      planned != nullptr
          ? planned->cuda_cost
          : estimate_task_cost(task.nnz_count, 0, task.row_span, params.n_tile,
                               reduction);
  task.balance_group_id = static_cast<uint8_t>(
      std::min<int>(task.estimated_cost / 256.0F, std::numeric_limits<uint8_t>::max()));

  format->cuda_task_ids.push_back(task.task_id);
  format->stats.real_nnz_in_tasks += task.nnz_count;
  format->tasks.push_back(task);
}

void append_packed_single_row_task(DualBitTCF* format, const CSRMatrix& csr, int row,
                                   const std::vector<int>& cols,
                                   const std::vector<float>& values, size_t begin, size_t end,
                                   const ConversionParams& params, uint8_t flags) {
  (void)csr;
  if (end <= begin) {
    return;
  }

  TaskDesc task;
  task.task_id = static_cast<uint32_t>(format->tasks.size());
  task.row_base = static_cast<uint32_t>(row);
  task.index_offset = static_cast<uint32_t>(format->cuda_col_idx.size());
  task.row_id_offset = static_cast<uint32_t>(format->cuda_row_id_local.size());
  task.output_offset = static_cast<uint32_t>(row) * static_cast<uint32_t>(params.n_tile);
  task.nnz_count = static_cast<uint16_t>(
      std::min<size_t>(end - begin, std::numeric_limits<uint16_t>::max()));
  task.row_span = 1;
  task.expected_fma = static_cast<uint16_t>(
      std::min<uint32_t>(static_cast<uint32_t>(task.nnz_count) *
                             static_cast<uint32_t>(params.n_tile),
                         std::numeric_limits<uint16_t>::max()));
  task.n_tile_id = static_cast<uint8_t>(params.n_tile / 32);
  task.path_type = static_cast<uint8_t>(PathType::CUDA);
  task.flags = flags;
  const int rhs_tile_width = std::max(1, params.rhs_tile_width);
  const int first_col = cols[begin];
  task.rhs_tile_id =
      static_cast<uint16_t>(std::min<int>(first_col / rhs_tile_width,
                                          std::numeric_limits<uint16_t>::max()));
  const bool reduction = (flags & (kTaskFlagHeavy | kTaskFlagAccumulate)) != 0;
  task.estimated_cost = estimate_task_cost(task.nnz_count, 0, task.row_span, params.n_tile,
                                           reduction);
  task.balance_group_id = static_cast<uint8_t>(
      std::min<int>(task.estimated_cost / 256.0F, std::numeric_limits<uint8_t>::max()));

  for (size_t i = begin; i < end; ++i) {
    format->cuda_col_idx.push_back(cols[i]);
    format->cuda_values.push_back(values[i]);
  }

  format->cuda_task_ids.push_back(task.task_id);
  format->stats.real_nnz_in_tasks += task.nnz_count;
  format->tasks.push_back(task);
}

void append_packed_single_row_tasks(DualBitTCF* format, const CSRMatrix& csr, int row,
                                    const std::vector<int>& cols,
                                    const std::vector<float>& values,
                                    const ConversionParams& params, uint8_t flags) {
  if (cols.empty()) {
    return;
  }
  const size_t max_chunk =
      static_cast<size_t>(std::max(1, std::min(params.heavy_segment_nnz,
                                               static_cast<int>(std::numeric_limits<uint16_t>::max()))));
  for (size_t begin = 0; begin < cols.size(); begin += max_chunk) {
    append_packed_single_row_task(format, csr, row, cols, values, begin,
                                  std::min(begin + max_chunk, cols.size()), params, flags);
  }
}

void reserve_default_storage(DualBitTCF* format, const CSRMatrix& csr,
                             const ConversionParams& params) {
  if (!params.enable_sptc_candidates && !params.collect_diagnostics) {
    format->external_cuda_col_idx = csr.col_idx.data();
    format->external_cuda_values = csr.values.data();
    format->external_cuda_nnz = static_cast<size_t>(csr.nnz);
  } else {
    format->cuda_col_idx.reserve(static_cast<size_t>(csr.nnz));
    format->cuda_values.reserve(static_cast<size_t>(csr.nnz));
  }
  format->cuda_row_id_local.reserve(
      params.short_rows_per_task > 1 ? static_cast<size_t>(csr.nnz) / 8 : 0);
  format->tasks.reserve(static_cast<size_t>(csr.rows));
  format->cuda_task_ids.reserve(static_cast<size_t>(csr.rows));
  if (params.enable_sptc_candidates) {
    format->sp_task_ids.reserve(static_cast<size_t>(csr.nnz / 32 + csr.rows / 16 + 1));
  }
  if (params.collect_diagnostics) {
    format->row_masks.reserve(static_cast<size_t>(csr.rows));
    format->raw_masks_16x8.reserve(static_cast<size_t>(csr.rows));
    format->task_cost.reserve(static_cast<size_t>(csr.rows));
  }
}

bool is_sptc_window_candidate(const Block24Estimate& estimate,
                              const ConversionParams& params) {
  if (!estimate.feasible || estimate.real_nnz == 0) {
    return false;
  }
  const float false_ratio =
      static_cast<float>(estimate.false_zero) /
      static_cast<float>(estimate.real_nnz + estimate.false_zero);
  const float utility_score = 2.0F * static_cast<float>(estimate.real_nnz) -
                              1.5F * static_cast<float>(estimate.false_zero) + 8.0F;
  return utility_score > params.theta_sptc && false_ratio < params.rho_false;
}

bool col_in_sptc_window(int col, const std::vector<int>& col_bases) {
  return std::binary_search(col_bases.begin(), col_bases.end(), (col / 16) * 16);
}

void append_sptc_window_task(DualBitTCF* format, const CSRMatrix& csr, int row_base,
                             int col_base, const Block24Estimate& estimate,
                             const ConversionParams& params) {
  TaskDesc task;
  task.task_id = static_cast<uint32_t>(format->tasks.size());
  task.row_base = static_cast<uint32_t>(row_base);
  task.col_base = static_cast<uint32_t>(col_base);
  task.value_offset = static_cast<uint32_t>(format->sp_values.size());
  task.meta_offset = static_cast<uint32_t>(format->sp_metadata.size());
  task.index_offset = static_cast<uint32_t>(format->cuda_col_idx.size());
  task.row_id_offset = static_cast<uint32_t>(format->cuda_row_id_local.size());
  task.output_offset = static_cast<uint32_t>(row_base) * static_cast<uint32_t>(params.n_tile);
  task.nnz_count = static_cast<uint16_t>(
      std::min<int>(estimate.real_nnz, std::numeric_limits<uint16_t>::max()));
  task.false_zero_count = static_cast<uint16_t>(
      std::min<int>(estimate.false_zero, std::numeric_limits<uint16_t>::max()));
  task.mma_count = 1;
  task.row_span = 16;
  task.rhs_tile_id = static_cast<uint16_t>(
      std::min<int>(col_base / std::max(1, params.rhs_tile_width),
                    std::numeric_limits<uint16_t>::max()));
  task.expected_mma = 1;
  task.expected_fma = static_cast<uint16_t>(
      std::min<int>(estimate.real_nnz * params.n_tile, std::numeric_limits<uint16_t>::max()));
  task.n_tile_id = static_cast<uint8_t>(params.n_tile / 32);
  task.path_type = static_cast<uint8_t>(PathType::SpTC);
  task.flags = kTaskFlagSptcCandidate | kTaskFlagSptcLayout | kTaskFlagSptcFallback |
               kTaskFlagAccumulate;
  task.estimated_cost = estimate_task_cost(task.nnz_count, task.false_zero_count, task.row_span,
                                           params.n_tile, true);
  task.balance_group_id = static_cast<uint8_t>(
      std::min<int>(task.estimated_cost / 256.0F, std::numeric_limits<uint8_t>::max()));

  for (int row = row_base; row < row_base + 16; ++row) {
    for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
      const int col = csr.col_idx[ptr];
      if (col < col_base || col >= col_base + 16) {
        continue;
      }
      format->cuda_col_idx.push_back(col);
      format->cuda_values.push_back(csr.values[ptr]);
      format->cuda_row_id_local.push_back(static_cast<uint16_t>(row - row_base));
    }
  }

  append_sptc_layout(format, csr, task);
  append_sptc_ptx_layout(format, csr, task);
  format->sp_task_ids.push_back(task.task_id);
  format->stats.false_zero_count += task.false_zero_count;
  format->stats.real_nnz_in_tasks += task.nnz_count;
  format->tasks.push_back(task);
}


[[maybe_unused]] bool append_sptc_tiled_row_block(
    DualBitTCF* format, const CSRMatrix& csr, int row_base,
    const ConversionParams& params) {
  if (!params.enable_sptc_candidates || row_base + 16 > csr.rows || csr.cols < 16) {
    return false;
  }

  std::vector<SptcOccupancyEntry> occupancy;
  size_t block_nnz = 0;
  for (int row = row_base; row < row_base + 16; ++row) {
    block_nnz += static_cast<size_t>(csr.row_ptr[row + 1] - csr.row_ptr[row]);
  }
  occupancy.reserve(block_nnz);
  for (int row = row_base; row < row_base + 16; ++row) {
    for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
      const int col = csr.col_idx[ptr];
      const int col_base = (col / 16) * 16;
      if (col_base + 16 > csr.cols) {
        continue;
      }
      const int local_row = row - row_base;
      const int group = (col - col_base) / 4;
      occupancy.push_back(
          {col_base, static_cast<uint8_t>(local_row * 4 + group)});
    }
  }
  if (occupancy.empty()) {
    return false;
  }
  std::sort(occupancy.begin(), occupancy.end(),
            [](const SptcOccupancyEntry& lhs, const SptcOccupancyEntry& rhs) {
              if (lhs.col_base != rhs.col_base) {
                return lhs.col_base < rhs.col_base;
              }
              return lhs.group_slot < rhs.group_slot;
            });

  std::vector<int> accepted_col_bases;
  std::vector<Block24Estimate> accepted_estimates;
  for (size_t window_begin = 0; window_begin < occupancy.size();) {
    const int col_base = occupancy[window_begin].col_base;
    size_t window_end = window_begin;
    Block24Estimate estimate;
    estimate.false_zero = 16 * 4 * 2;
    while (window_end < occupancy.size() && occupancy[window_end].col_base == col_base) {
      const uint8_t group_slot = occupancy[window_end].group_slot;
      size_t group_end = window_end;
      while (group_end < occupancy.size() && occupancy[group_end].col_base == col_base &&
             occupancy[group_end].group_slot == group_slot) {
        ++group_end;
      }
      const int group_nnz = static_cast<int>(group_end - window_end);
      estimate.real_nnz += group_nnz;
      estimate.false_zero -= std::min(group_nnz, 2);
      if (group_nnz > 2) {
        estimate.feasible = false;
      }
      window_end = group_end;
    }
    if (is_sptc_window_candidate(estimate, params)) {
      accepted_col_bases.push_back(col_base);
      accepted_estimates.push_back(estimate);
    }
    window_begin = window_end;
  }
  if (accepted_col_bases.empty()) {
    return false;
  }

  for (size_t index = 0; index < accepted_col_bases.size(); ++index) {
    append_sptc_window_task(format, csr, row_base, accepted_col_bases[index],
                            accepted_estimates[index], params);
  }

  for (int row = row_base; row < row_base + 16; ++row) {
    std::vector<int> residual_cols;
    std::vector<float> residual_values;
    const int row_nnz = csr.row_ptr[row + 1] - csr.row_ptr[row];
    residual_cols.reserve(static_cast<size_t>(row_nnz));
    residual_values.reserve(static_cast<size_t>(row_nnz));
    for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
      if (col_in_sptc_window(csr.col_idx[ptr], accepted_col_bases)) {
        continue;
      }
      residual_cols.push_back(csr.col_idx[ptr]);
      residual_values.push_back(csr.values[ptr]);
    }
    append_packed_single_row_tasks(format, csr, row, residual_cols, residual_values, params,
                                   kTaskFlagAccumulate);
  }

  return true;
}

}  // namespace

uint64_t build_row_mask_for_rows(int row_base, int row_span) {
  (void)row_base;
  uint64_t mask = 0;
  const int clamped_span = std::min(row_span, 64);
  for (int row = 0; row < clamped_span; ++row) {
    mask |= (uint64_t{1} << row);
  }
  return mask;
}

RawMask128 build_raw_mask_16x8(const CSRMatrix& csr, int row_base, int col_base) {
  RawMask128 mask;
  const int max_row = std::min(csr.rows, row_base + 16);
  const int max_col = std::min(csr.cols, col_base + 8);
  for (int row = row_base; row < max_row; ++row) {
    for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
      const int col = csr.col_idx[ptr];
      if (col < col_base || col >= max_col) {
        continue;
      }
      const int bit = (row - row_base) * 8 + (col - col_base);
      if (bit < 64) {
        mask.lo |= (uint64_t{1} << bit);
      } else {
        mask.hi |= (uint64_t{1} << (bit - 64));
      }
    }
  }
  return mask;
}

DualBitTCF convert_csr_to_dual_bittcf(const CSRMatrix& csr, const ConversionParams& params) {
  if (csr.rows < 0 || csr.cols < 0 || static_cast<int>(csr.row_ptr.size()) != csr.rows + 1) {
    throw std::invalid_argument("invalid CSR matrix");
  }
  if (params.n_tile <= 0 || params.short_rows_per_task <= 0 || params.heavy_segment_nnz <= 0) {
    throw std::invalid_argument("invalid conversion parameters");
  }
  if (params.vector_row_length != 8 && params.vector_row_length != 16) {
    throw std::invalid_argument("vector_row_length must be 8 or 16");
  }

  ConversionParams effective_params = params;
  const float tc_value_scale = tensor_core_value_scale(csr, params.allow_scaled_tc);
  const bool tc_values_available = tc_value_scale > 0.0F;
  if (effective_params.enable_sptc_candidates) {
    HardwareCapabilities capabilities;
    capabilities.allow_sptc_value_scaling = params.allow_scaled_tc;
    const MatrixProfile profile =
        analyze_csr(csr, effective_params.n_tile, capabilities);
    PlannerParams planner_params;
    planner_params.n_tile = effective_params.n_tile;
    planner_params.enable_sptc_candidates = true;
    planner_params.tc_value_scale = tc_value_scale;
    const TaskPlan plan = build_task_plan(csr, profile, planner_params);
    const ExecutionPlan execution =
        choose_execution_plan(profile, plan, SelectorParams{});
    ConversionParams panel_params = effective_params;
    panel_params.build_vector_row_tc = false;
    panel_params.build_tf32_window_tc = false;
    panel_params.collect_diagnostics = false;
    panel_params.build_hybrid = execution.path == ExecutionPath::Mixed;
    return generate_panel_hybrid_data_layout(csr, plan, execution,
                                             panel_params);
  }
  if (!effective_params.enable_sptc_candidates &&
      !effective_params.build_vector_row_tc &&
      !effective_params.build_tf32_window_tc) {
    HardwareCapabilities capabilities;
    capabilities.allow_sptc_value_scaling = params.allow_scaled_tc;
    const MatrixProfile profile =
        analyze_csr(csr, effective_params.n_tile, capabilities);
    PlannerParams planner_params;
    planner_params.n_tile = effective_params.n_tile;
    planner_params.short_row_threshold = effective_params.short_row_threshold;
    planner_params.short_rows_per_task = effective_params.short_rows_per_task;
    planner_params.heavy_row_threshold = effective_params.heavy_row_threshold;
    planner_params.heavy_segment_nnz = effective_params.heavy_segment_nnz;
    planner_params.collect_diagnostics = effective_params.collect_diagnostics;
    const TaskPlan plan = build_task_plan(csr, profile, planner_params);
    return generate_cuda_data_layout(csr, plan, effective_params);
  }

  DualBitTCF format;
  format.source_name = csr.name;
  format.n_tile = effective_params.n_tile;
  format.stats.rows = csr.rows;
  format.stats.cols = csr.cols;
  format.stats.nnz = csr.nnz;
  format.tc_value_scale = tc_value_scale > 0.0F ? tc_value_scale : 1.0F;
  format.tc_output_scale = tc_value_scale > 0.0F ? 1.0F / tc_value_scale : 1.0F;
  if (effective_params.build_tf32_window_tc && !effective_params.build_vector_row_tc &&
      !effective_params.enable_sptc_candidates && !effective_params.collect_diagnostics) {
    build_tf32_window_tc_storage(csr, &format);
    finalize_tf32_window_only_stats(&format);
    return format;
  }
  if (effective_params.build_vector_row_tc && !effective_params.build_tf32_window_tc &&
      !effective_params.enable_sptc_candidates && !effective_params.collect_diagnostics &&
      tc_values_available) {
    build_vector_row_tc_storage(csr, effective_params.vector_row_length, &format,
                                format.tc_value_scale);
    finalize_vector_row_only_stats(&format);
    return format;
  }
  if (effective_params.build_vector_row_tc && tc_values_available) {
    build_vector_row_tc_storage(csr, effective_params.vector_row_length, &format,
                                format.tc_value_scale);
  }
  if (effective_params.build_tf32_window_tc) {
    build_tf32_window_tc_storage(csr, &format);
  }
  reserve_default_storage(&format, csr, effective_params);
  if (!effective_params.enable_sptc_candidates) {
    PlannerParams planner_params;
    planner_params.n_tile = effective_params.n_tile;
    planner_params.short_row_threshold = effective_params.short_row_threshold;
    planner_params.short_rows_per_task = effective_params.short_rows_per_task;
    planner_params.heavy_row_threshold = effective_params.heavy_row_threshold;
    planner_params.heavy_segment_nnz = effective_params.heavy_segment_nnz;
    planner_params.enable_sptc_candidates = false;
    planner_params.collect_diagnostics = effective_params.collect_diagnostics;
    HardwareCapabilities capabilities;
    capabilities.sparse_tensor_cores = false;
    const MatrixProfile profile =
        analyze_csr(csr, effective_params.n_tile, capabilities);
    const TaskPlan plan = build_task_plan(csr, profile, planner_params);
    for (const TaskEstimate& planned : plan.tasks) {
      const int start = static_cast<int>(planned.source_begin);
      const int end = static_cast<int>(planned.source_end);
      const uint32_t row_span = planned.row_end - planned.row_begin;
      if (effective_params.collect_diagnostics) {
        append_task(&format, csr, planned.row_begin, row_span, start, end,
                    effective_params, planned.flags, &planned);
      } else {
        append_default_single_row_task(
            &format, csr, static_cast<int>(planned.row_begin), start, end,
            effective_params, planned.flags, &planned);
      }
    }
  }

  format.stats.task_count = static_cast<uint32_t>(format.tasks.size());
  format.stats.sp_task_count = static_cast<uint32_t>(format.sp_task_ids.size());
  format.stats.cuda_task_count = static_cast<uint32_t>(format.cuda_task_ids.size());
  format.stats.hybrid_task_count = static_cast<uint32_t>(format.hybrid_task_ids.size());
  format.stats.metadata_bytes = format.tasks.size() * sizeof(TaskDesc) +
                                format.sp_values.size() * sizeof(float) +
                                format.sp_metadata.size() * sizeof(uint32_t) +
                                format.sp_ptx_values.size() * sizeof(float) +
                                format.sp_ptx_metadata.size() * sizeof(uint32_t) +
                                format.sp_ptx_k_columns.size() * sizeof(uint32_t) +
                                format.sp_ptx_k_columns_packed16.size() * sizeof(uint32_t) +
                                format.padded_tc_block_ranges.size() * sizeof(uint32_t) +
                                cuda_storage_count(format) * (sizeof(int) + sizeof(float)) +
                                format.cuda_row_id_local.size() * sizeof(uint16_t) +
                                format.vector_row_offsets.size() * sizeof(int) +
                                format.vector_col_idx.size() * sizeof(int) +
                                format.vector_values.size() * sizeof(float) +
                                format.tf32_window_offsets.size() * sizeof(uint32_t) +
                                format.tf32_tile_offsets.size() * sizeof(uint32_t) +
                                format.tf32_columns.size() * sizeof(uint32_t) +
                                format.tf32_columns_u16.size() * sizeof(uint16_t) +
                                format.tf32_masks.size() * sizeof(uint64_t) +
                                format.tf32_values.size() * sizeof(float) +
                                format.row_masks.size() * sizeof(uint64_t) +
                                format.raw_masks_16x8.size() * sizeof(RawMask128) +
                                format.task_cost.size() * sizeof(float);
  const float real = static_cast<float>(format.stats.real_nnz_in_tasks);
  const float false_zero = static_cast<float>(format.stats.false_zero_count);
  format.stats.false_zero_ratio =
      (real + false_zero) == 0.0F ? 0.0F : false_zero / (real + false_zero);
  format.stats.padding_ratio = real == 0.0F ? 0.0F : false_zero / real;

  if (!format.sp_task_ids.empty() && !format.cuda_task_ids.empty()) {
    format.execution_path = ExecutionPath::Mixed;
  } else if (!format.sp_task_ids.empty()) {
    format.execution_path = ExecutionPath::PureSpTC;
  } else {
    format.execution_path = ExecutionPath::PureCuda;
  }
  format.decision_reason = "legacy_converter";

  return format;
}

}  // namespace STCC
