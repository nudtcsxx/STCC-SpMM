#include "STCC/spmm_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "STCC/sptc_kernel.hpp"

namespace STCC {
namespace {

uint32_t float_to_bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

float bits_to_float(uint32_t bits) {
  float value = 0.0F;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

uint16_t float_to_half_bits(float value) {
  const uint32_t bits = float_to_bits(value);
  const uint32_t sign = (bits >> 16U) & 0x8000U;
  const uint32_t mantissa = bits & 0x007fffffU;
  const int exponent = static_cast<int>((bits >> 23U) & 0xffU);

  if (exponent == 255) {
    return static_cast<uint16_t>(sign | (mantissa == 0 ? 0x7c00U : 0x7e00U));
  }

  int half_exponent = exponent - 127 + 15;
  if (half_exponent >= 31) {
    return static_cast<uint16_t>(sign | 0x7c00U);
  }
  if (half_exponent <= 0) {
    if (half_exponent < -10) {
      return static_cast<uint16_t>(sign);
    }
    uint32_t mantissa_with_hidden = mantissa | 0x00800000U;
    const uint32_t shift = static_cast<uint32_t>(14 - half_exponent);
    uint32_t half_mantissa = mantissa_with_hidden >> shift;
    const uint32_t remainder = mantissa_with_hidden & ((1U << shift) - 1U);
    const uint32_t halfway = 1U << (shift - 1U);
    if (remainder > halfway || (remainder == halfway && (half_mantissa & 1U) != 0U)) {
      ++half_mantissa;
    }
    return static_cast<uint16_t>(sign | half_mantissa);
  }

  uint32_t half_mantissa = mantissa >> 13U;
  const uint32_t remainder = mantissa & 0x1fffU;
  if (remainder > 0x1000U || (remainder == 0x1000U && (half_mantissa & 1U) != 0U)) {
    ++half_mantissa;
    if (half_mantissa == 0x400U) {
      half_mantissa = 0U;
      ++half_exponent;
      if (half_exponent >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00U);
      }
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(half_exponent) << 10U) |
                               half_mantissa);
}

float half_bits_to_float(uint16_t half) {
  const uint32_t sign = (static_cast<uint32_t>(half & 0x8000U)) << 16U;
  uint32_t exponent = (half >> 10U) & 0x1fU;
  uint32_t mantissa = half & 0x03ffU;
  uint32_t bits = sign;
  if (exponent == 0U) {
    if (mantissa == 0U) {
      return bits_to_float(bits);
    }
    exponent = 1U;
    while ((mantissa & 0x0400U) == 0U) {
      mantissa <<= 1U;
      --exponent;
    }
    mantissa &= 0x03ffU;
    bits |= ((exponent + (127U - 15U)) << 23U) | (mantissa << 13U);
    return bits_to_float(bits);
  }
  if (exponent == 31U) {
    bits |= 0x7f800000U | (mantissa << 13U);
    return bits_to_float(bits);
  }
  bits |= ((exponent + (127U - 15U)) << 23U) | (mantissa << 13U);
  return bits_to_float(bits);
}

float round_to_half_float(float value) {
  return half_bits_to_float(float_to_half_bits(value));
}

float round_to_tf32_float(float value) {
  const uint32_t bits = float_to_bits(value);
  const uint32_t exponent = bits & 0x7f800000U;
  if (exponent == 0x7f800000U) {
    return value;
  }
  const uint32_t rounded = bits + 0x00001000U;
  return bits_to_float(rounded & 0xffffe000U);
}

}  // namespace

std::vector<float> reference_spmm(const CSRMatrix& csr, const DenseMatrix& dense_b) {
  if (csr.cols != dense_b.rows) {
    throw std::invalid_argument("CSR columns must match dense B rows");
  }
  std::vector<float> output(static_cast<size_t>(csr.rows) * dense_b.cols, 0.0F);
  for (int row = 0; row < csr.rows; ++row) {
    for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
      const int col = csr.col_idx[ptr];
      const float value = csr.values[ptr];
      for (int n = 0; n < dense_b.cols; ++n) {
        output[static_cast<size_t>(row) * dense_b.cols + n] += value * dense_b(col, n);
      }
    }
  }
  return output;
}

std::vector<float> reference_spmm_half_inputs(const CSRMatrix& csr,
                                              const DenseMatrix& dense_b) {
  if (csr.cols != dense_b.rows) {
    throw std::invalid_argument("CSR columns must match dense B rows");
  }
  std::vector<float> output(static_cast<size_t>(csr.rows) * dense_b.cols, 0.0F);
  for (int row = 0; row < csr.rows; ++row) {
    for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
      const int col = csr.col_idx[ptr];
      const float value = round_to_half_float(csr.values[ptr]);
      for (int n = 0; n < dense_b.cols; ++n) {
        const float rhs = round_to_half_float(
            dense_b.values[static_cast<size_t>(col) * dense_b.cols + n]);
        output[static_cast<size_t>(row) * dense_b.cols + n] += value * rhs;
      }
    }
  }
  return output;
}

std::vector<float> reference_spmm_tf32_inputs(const CSRMatrix& csr,
                                              const DenseMatrix& dense_b) {
  if (csr.cols != dense_b.rows) {
    throw std::invalid_argument("CSR columns must match dense B rows");
  }
  std::vector<float> output(static_cast<size_t>(csr.rows) * dense_b.cols, 0.0F);
  for (int row = 0; row < csr.rows; ++row) {
    for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
      const int col = csr.col_idx[ptr];
      const float value = round_to_tf32_float(csr.values[ptr]);
      for (int n = 0; n < dense_b.cols; ++n) {
        const float rhs = round_to_tf32_float(
            dense_b.values[static_cast<size_t>(col) * dense_b.cols + n]);
        output[static_cast<size_t>(row) * dense_b.cols + n] += value * rhs;
      }
    }
  }
  return output;
}

std::vector<float> execute_tasks_cpu(const DualBitTCF& format,
                                     const DenseMatrix& dense_b,
                                     int output_rows) {
  std::vector<float> output(static_cast<size_t>(output_rows) * dense_b.cols, 0.0F);
  const int* col_idx = cuda_col_idx_data(format);
  const float* values = cuda_values_data(format);
  for (const TaskDesc& task : format.tasks) {
    if (task.path_type == static_cast<uint8_t>(PathType::SpTC)) {
      continue;
    }
    for (uint32_t local = 0; local < task.nnz_count; ++local) {
      const uint32_t offset = task.index_offset + local;
      const uint16_t local_row =
          task.row_span == 1U ? 0U : format.cuda_row_id_local[task.row_id_offset + local];
      const int row = static_cast<int>(task.row_base + local_row);
      const int col = static_cast<int>(col_idx[offset]);
      const float value = values[offset];
      for (int n = 0; n < dense_b.cols; ++n) {
        output[static_cast<size_t>(row) * dense_b.cols + n] += value * dense_b(col, n);
      }
    }
  }
  return output;
}

std::vector<float> execute_sptc_tasks_cpu_emulation(const DualBitTCF& format,
                                                    const DenseMatrix& dense_b,
                                                    int output_rows) {
  std::vector<float> output(static_cast<size_t>(output_rows) * dense_b.cols, 0.0F);
  for (uint32_t task_id : format.sp_task_ids) {
    if (task_id >= format.tasks.size()) {
      throw std::invalid_argument("invalid SpTC task id");
    }
    const TaskDesc& task = format.tasks[task_id];
    if ((task.flags & kTaskFlagPaddedTc) != 0U) {
      const size_t sp_index = static_cast<size_t>(task.value_offset) / 128U;
      const size_t value_base = sp_index * 128U;
      const size_t metadata_base = sp_index * 8U;
      const size_t k_base = sp_index * 16U;
      if (value_base + 128U > format.sp_ptx_values.size() ||
          metadata_base + 8U > format.sp_ptx_metadata.size() ||
          k_base + 16U > format.sp_ptx_k_columns.size()) {
        throw std::invalid_argument("invalid padded SpTC PTX layout range");
      }
      for (uint32_t row_pair = 0; row_pair < 8U; ++row_pair) {
        uint8_t positions[16] = {};
        decode_sptc_ptx_metadata_word(format.sp_ptx_metadata[metadata_base + row_pair],
                                      positions);
        for (uint32_t local_row = 0; local_row < 16U; local_row += 8U) {
          const int row = static_cast<int>(task.row_base + local_row + row_pair);
          if (row >= output_rows) {
            continue;
          }
          const size_t row_value_base = value_base + local_row * 8U + row_pair * 8U;
          for (uint32_t group = 0; group < 4U; ++group) {
            for (uint32_t lane = 0; lane < 2U; ++lane) {
              const uint8_t position = positions[(local_row == 0U ? 0U : 8U) + group * 2U + lane];
              const uint32_t k_slot = group * 4U + position;
              const uint32_t col = format.sp_ptx_k_columns[k_base + k_slot];
              if (col == std::numeric_limits<uint32_t>::max() ||
                  col >= static_cast<uint32_t>(dense_b.rows)) {
                continue;
              }
              const float value = format.sp_ptx_values[row_value_base + group * 2U + lane];
              if (value == 0.0F) {
                continue;
              }
              for (int n = 0; n < dense_b.cols; ++n) {
                output[static_cast<size_t>(row) * dense_b.cols + n] +=
                    value * dense_b(static_cast<int>(col), n);
              }
            }
          }
        }
      }
      continue;
    }
    std::string validation_message;
    if (!validate_sptc_task_layout(format, task, &validation_message)) {
      throw std::invalid_argument("invalid SpTC task layout: " + validation_message);
    }

    const uint32_t group_count = sptc_group_count_for_task(task);
    for (uint32_t group = 0; group < group_count; ++group) {
      const SpTCGroupMeta meta =
          decode_sptc_group_metadata(format.sp_metadata[task.meta_offset + group]);
      const uint32_t values_offset = task.value_offset + group * 2U;
      const uint8_t positions[2] = {meta.pos0, meta.pos1};
      for (uint32_t lane = 0; lane < 2; ++lane) {
        if ((meta.real_mask & static_cast<uint8_t>(1U << positions[lane])) == 0) {
          continue;
        }
        const int row = static_cast<int>(task.row_base + meta.row_local);
        const int col =
            static_cast<int>(task.col_base + static_cast<uint32_t>(meta.group_id) * 4U +
                             positions[lane]);
        const float value = format.sp_values[values_offset + lane];
        for (int n = 0; n < dense_b.cols; ++n) {
          output[static_cast<size_t>(row) * dense_b.cols + n] += value * dense_b(col, n);
        }
      }
    }
  }
  if (format.tc_output_scale != 1.0F) {
    for (float& value : output) {
      value *= format.tc_output_scale;
    }
  }
  return output;
}

std::vector<float> reference_hybrid_spmm(const DualBitTCF& format,
                                         const DenseMatrix& dense_b,
                                         int output_rows) {
  if (format.stats.cols != dense_b.rows || output_rows != format.stats.rows) {
    throw std::invalid_argument("hybrid format dimensions do not match dense B/output");
  }
  std::vector<float> output(static_cast<size_t>(output_rows) * dense_b.cols, 0.0F);
  const int* col_idx = cuda_col_idx_data(format);
  const float* values = cuda_values_data(format);
  for (const uint32_t task_id : format.cuda_task_ids) {
    if (task_id >= format.tasks.size()) {
      throw std::invalid_argument("invalid CUDA task id");
    }
    const TaskDesc& task = format.tasks[task_id];
    for (uint32_t local = 0; local < task.nnz_count; ++local) {
      const uint32_t offset = task.index_offset + local;
      const uint16_t local_row =
          task.row_span == 1U ? 0U : format.cuda_row_id_local[task.row_id_offset + local];
      const int row = static_cast<int>(task.row_base + local_row);
      const int col = col_idx[offset];
      for (int n = 0; n < dense_b.cols; ++n) {
        output[static_cast<size_t>(row) * dense_b.cols + n] +=
            values[offset] * dense_b(col, n);
      }
    }
  }

  for (size_t sp_index = 0; sp_index < format.sp_task_ids.size(); ++sp_index) {
    const uint32_t task_id = format.sp_task_ids[sp_index];
    if (task_id >= format.tasks.size()) {
      throw std::invalid_argument("invalid SpTC task id");
    }
    const TaskDesc& task = format.tasks[task_id];
    const size_t value_base = sp_index * 128U;
    const size_t metadata_base = sp_index * 8U;
    const size_t k_base = sp_index * 16U;
    if (value_base + 128U > format.sp_ptx_values.size() ||
        metadata_base + 8U > format.sp_ptx_metadata.size() ||
        k_base + 16U > format.sp_ptx_k_columns.size()) {
      throw std::invalid_argument("invalid hybrid SpTC PTX layout range");
    }
    for (uint32_t row_pair = 0; row_pair < 8U; ++row_pair) {
      uint8_t positions[16] = {};
      decode_sptc_ptx_metadata_word(format.sp_ptx_metadata[metadata_base + row_pair], positions);
      for (uint32_t half_row_base = 0; half_row_base < 16U; half_row_base += 8U) {
        const uint32_t local_row = half_row_base + row_pair;
        if (local_row >= task.row_span || task.row_base + local_row >=
                                              static_cast<uint32_t>(output_rows)) {
          continue;
        }
        const int row = static_cast<int>(task.row_base + local_row);
        const size_t row_values = value_base + half_row_base * 8U + row_pair * 8U;
        for (uint32_t group = 0; group < 4U; ++group) {
          for (uint32_t lane = 0; lane < 2U; ++lane) {
            const size_t position_index =
                (half_row_base == 0U ? 0U : 8U) + group * 2U + lane;
            const uint32_t k_slot = group * 4U + positions[position_index];
            const uint32_t col = format.sp_ptx_k_columns[k_base + k_slot];
            if (col >= static_cast<uint32_t>(dense_b.rows)) {
              continue;
            }
            const float value = round_to_half_float(
                format.sp_ptx_values[row_values + group * 2U + lane]);
            for (int n = 0; n < dense_b.cols; ++n) {
              const float rhs = round_to_half_float(dense_b(static_cast<int>(col), n));
              output[static_cast<size_t>(row) * dense_b.cols + n] +=
                  value * format.tc_output_scale * rhs;
            }
          }
        }
      }
    }
  }
  return output;
}

ErrorStats compare_outputs(const std::vector<float>& actual,
                           const std::vector<float>& expected) {
  if (actual.size() != expected.size()) {
    throw std::invalid_argument("output sizes differ");
  }
  ErrorStats stats;
  for (size_t i = 0; i < actual.size(); ++i) {
    const float abs_error = std::abs(actual[i] - expected[i]);
    const float denom = std::max(1.0e-6F, std::abs(expected[i]));
    const float rel_error = abs_error / denom;
    stats.max_abs = std::max(stats.max_abs, abs_error);
    stats.max_rel = std::max(stats.max_rel, rel_error);
    stats.max_expected_abs = std::max(stats.max_expected_abs, std::abs(expected[i]));
  }
  stats.max_allowed_abs = std::max(1.0e-5F, 1.0e-5F * stats.max_expected_abs);
  stats.within_tolerance = stats.max_abs <= stats.max_allowed_abs;
  return stats;
}

ErrorStats compare_outputs(const std::vector<float>& actual,
                           const std::vector<float>& expected,
                           const CSRMatrix& csr,
                           const DenseMatrix& dense_b) {
  if (actual.size() != expected.size()) {
    throw std::invalid_argument("output sizes differ");
  }

  float max_dense_abs = 0.0F;
  for (const float value : dense_b.values) {
    max_dense_abs = std::max(max_dense_abs, std::abs(value));
  }

  std::vector<double> row_scale_bounds(static_cast<size_t>(csr.rows), 0.0);
  constexpr double fp32_unit_roundoff = 5.960464477539063e-8;  // 2^-24
  for (int row = 0; row < csr.rows; ++row) {
    double row_abs_sum = 0.0;
    for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
      row_abs_sum += std::abs(static_cast<double>(csr.values[ptr]));
    }
    const int row_nnz = csr.row_ptr[row + 1] - csr.row_ptr[row];
    const double gamma_denom = 1.0 - static_cast<double>(row_nnz) * fp32_unit_roundoff;
    const double gamma =
        gamma_denom > 0.0
            ? (static_cast<double>(row_nnz) * fp32_unit_roundoff) / gamma_denom
            : 1.0;
    row_scale_bounds[static_cast<size_t>(row)] =
        gamma * row_abs_sum * static_cast<double>(max_dense_abs);
  }

  // FP32 SpMM implementations may legally accumulate row terms in different orders
  // (serial CPU reference, cuSPARSE reductions, and atomic CUDA fallback paths). For
  // high-dynamic-range SuiteSparse matrices, a fixed absolute threshold reports
  // false mismatches even when errors are inside the row dot-product FP32 rounding
  // envelope. Keep the legacy max_abs/max_rel fields, but add a scale-aware
  // pass/fail envelope for production sweeps.
  ErrorStats stats;
  for (size_t i = 0; i < actual.size(); ++i) {
    const float abs_error = std::abs(actual[i] - expected[i]);
    const float denom = std::max(1.0e-6F, std::abs(expected[i]));
    const float rel_error = abs_error / denom;
    const int row = static_cast<int>(i / static_cast<size_t>(dense_b.cols));
    const double expected_bound = 1.0e-5 * std::abs(static_cast<double>(expected[i]));
    const double allowed =
        std::max({1.0e-5, row_scale_bounds[static_cast<size_t>(row)], expected_bound});
    stats.max_abs = std::max(stats.max_abs, abs_error);
    stats.max_rel = std::max(stats.max_rel, rel_error);
    stats.max_expected_abs = std::max(stats.max_expected_abs, std::abs(expected[i]));
    stats.max_allowed_abs =
        std::max(stats.max_allowed_abs, static_cast<float>(allowed));
    stats.within_tolerance =
        stats.within_tolerance && static_cast<double>(abs_error) <= allowed;
  }
  return stats;
}

ErrorStats compare_outputs_half_quantized(const std::vector<float>& actual,
                                          const std::vector<float>& expected,
                                          const CSRMatrix& csr,
                                          const DenseMatrix& dense_b) {
  if (actual.size() != expected.size() ||
      actual.size() != static_cast<size_t>(csr.rows) * dense_b.cols ||
      csr.cols != dense_b.rows) {
    throw std::invalid_argument("quantized output dimensions differ");
  }

  float max_dense_abs = 0.0F;
  float max_dense_half_error = 0.0F;
  for (const float value : dense_b.values) {
    max_dense_abs = std::max(max_dense_abs, std::abs(value));
    max_dense_half_error = std::max(
        max_dense_half_error, std::abs(round_to_half_float(value) - value));
  }

  ErrorStats stats;
  constexpr double fp32_unit_roundoff = 5.960464477539063e-8;  // 2^-24
  for (int row = 0; row < csr.rows; ++row) {
    double row_abs_sum = 0.0;
    double row_half_error_sum = 0.0;
    for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
      const double lhs = static_cast<double>(csr.values[ptr]);
      const double half_lhs =
          static_cast<double>(round_to_half_float(csr.values[ptr]));
      row_abs_sum += std::abs(lhs);
      row_half_error_sum += std::abs(half_lhs - lhs);
    }
    const int row_nnz = csr.row_ptr[row + 1] - csr.row_ptr[row];
    const double gamma_denom =
        1.0 - static_cast<double>(row_nnz) * fp32_unit_roundoff;
    const double gamma =
        gamma_denom > 0.0
            ? (static_cast<double>(row_nnz) * fp32_unit_roundoff) /
                  gamma_denom
            : 1.0;
    const double accumulation_bound =
        gamma * row_abs_sum * static_cast<double>(max_dense_abs);
    const double quantization_bound =
        row_half_error_sum * static_cast<double>(max_dense_abs) +
        row_abs_sum * static_cast<double>(max_dense_half_error) +
        row_half_error_sum * static_cast<double>(max_dense_half_error);
    for (int n = 0; n < dense_b.cols; ++n) {
      const size_t index = static_cast<size_t>(row) * dense_b.cols + n;
      const float abs_error = std::abs(actual[index] - expected[index]);
      const float denom = std::max(1.0e-6F, std::abs(expected[index]));
      const double allowed =
          quantization_bound +
          std::max({1.0e-5, accumulation_bound,
                    1.0e-5 * std::abs(static_cast<double>(expected[index]))});
      stats.max_abs = std::max(stats.max_abs, abs_error);
      stats.max_rel = std::max(stats.max_rel, abs_error / denom);
      stats.max_expected_abs =
          std::max(stats.max_expected_abs, std::abs(expected[index]));
      stats.max_allowed_abs =
          std::max(stats.max_allowed_abs, static_cast<float>(allowed));
      stats.within_tolerance =
          stats.within_tolerance && static_cast<double>(abs_error) <= allowed;
    }
  }
  return stats;
}

}  // namespace STCC
