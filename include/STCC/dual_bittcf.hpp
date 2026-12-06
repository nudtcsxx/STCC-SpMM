#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "STCC/execution_plan.hpp"

namespace STCC {

enum class PathType : uint8_t {
  SpTC = 0,
  CUDA = 1,
  Hybrid = 2,
};

inline constexpr uint8_t kTaskFlagHeavy = 1U << 0U;
inline constexpr uint8_t kTaskFlagShortPack = 1U << 1U;
inline constexpr uint8_t kTaskFlagSptcCandidate = 1U << 2U;
inline constexpr uint8_t kTaskFlagSptcFallback = 1U << 3U;
inline constexpr uint8_t kTaskFlagSptcLayout = 1U << 4U;
inline constexpr uint8_t kTaskFlagAccumulate = 1U << 5U;
inline constexpr uint8_t kTaskFlagPaddedTc = 1U << 6U;

struct TaskDesc {
  uint32_t task_id = 0;
  uint32_t row_base = 0;
  uint32_t col_base = 0;
  uint32_t value_offset = 0;
  uint32_t meta_offset = 0;
  uint32_t index_offset = 0;
  uint32_t row_id_offset = 0;
  uint32_t output_offset = 0;
  uint16_t nnz_count = 0;
  uint16_t false_zero_count = 0;
  uint16_t mma_count = 0;
  uint16_t row_span = 0;
  uint16_t rhs_tile_id = 0;
  uint16_t expected_mma = 0;
  uint16_t expected_fma = 0;
  uint8_t path_type = static_cast<uint8_t>(PathType::CUDA);
  uint8_t balance_group_id = 0;
  uint8_t n_tile_id = 0;
  uint8_t flags = 0;
  float estimated_cost = 0.0F;
};

struct RawMask128 {
  uint64_t lo = 0;
  uint64_t hi = 0;
};

struct FormatStats {
  int rows = 0;
  int cols = 0;
  int64_t nnz = 0;
  uint32_t task_count = 0;
  uint32_t sp_task_count = 0;
  uint32_t cuda_task_count = 0;
  uint32_t hybrid_task_count = 0;
  uint64_t false_zero_count = 0;
  uint64_t real_nnz_in_tasks = 0;
  size_t metadata_bytes = 0;
  float padding_ratio = 0.0F;
  float false_zero_ratio = 0.0F;
};

struct DualBitTCF {
  std::string source_name;
  int n_tile = 0;
  uint32_t format_version = 2;
  ExecutionPath execution_path = ExecutionPath::PureCuda;
  uint64_t planner_fingerprint = 0;
  std::string decision_reason;

  std::vector<TaskDesc> tasks;
  std::vector<uint32_t> sp_task_ids;
  std::vector<uint32_t> cuda_task_ids;
  std::vector<uint32_t> hybrid_task_ids;

  std::vector<float> sp_values;
  std::vector<uint32_t> sp_metadata;
  std::vector<float> sp_ptx_values;
  std::vector<uint32_t> sp_ptx_metadata;
  std::vector<uint32_t> sp_ptx_k_columns;
  std::vector<uint32_t> sp_ptx_k_columns_packed16;
  std::vector<uint32_t> padded_tc_block_starts;
  std::vector<uint32_t> padded_tc_block_ends;
  std::vector<uint32_t> padded_tc_block_ranges;

  std::vector<int> cuda_col_idx;
  std::vector<float> cuda_values;
  std::vector<uint16_t> cuda_row_id_local;
  const int* external_cuda_col_idx = nullptr;
  const float* external_cuda_values = nullptr;
  size_t external_cuda_nnz = 0;

  int vector_row_length = 0;
  std::vector<int> vector_row_offsets;
  std::vector<int> vector_col_idx;
  std::vector<float> vector_values;

  int tf32_window_rows = 0;
  std::vector<uint32_t> tf32_window_offsets;
  std::vector<uint32_t> tf32_tile_offsets;
  std::vector<uint32_t> tf32_columns;
  std::vector<uint16_t> tf32_columns_u16;
  std::vector<uint64_t> tf32_masks;
  std::vector<float> tf32_values;

  std::vector<uint64_t> row_masks;
  std::vector<RawMask128> raw_masks_16x8;
  std::vector<float> task_cost;

  float tc_value_scale = 1.0F;
  float tc_output_scale = 1.0F;

  FormatStats stats;
};

inline const char* path_type_name(uint8_t value) {
  switch (static_cast<PathType>(value)) {
    case PathType::SpTC:
      return "SpTC";
    case PathType::CUDA:
      return "CUDA";
    case PathType::Hybrid:
      return "Hybrid";
  }
  return "Unknown";
}

inline const int* cuda_col_idx_data(const DualBitTCF& format) {
  return format.external_cuda_col_idx != nullptr ? format.external_cuda_col_idx
                                                 : format.cuda_col_idx.data();
}

inline const float* cuda_values_data(const DualBitTCF& format) {
  return format.external_cuda_values != nullptr ? format.external_cuda_values
                                                : format.cuda_values.data();
}

inline size_t cuda_storage_count(const DualBitTCF& format) {
  return format.external_cuda_col_idx != nullptr ? format.external_cuda_nnz
                                                 : format.cuda_col_idx.size();
}

inline bool has_vector_row_tc_storage(const DualBitTCF& format) {
  return format.vector_row_length > 0 && !format.vector_row_offsets.empty() &&
         !format.vector_col_idx.empty() && !format.vector_values.empty();
}

inline bool has_tf32_window_tc_storage(const DualBitTCF& format) {
  const bool has_columns = !format.tf32_columns.empty() || !format.tf32_columns_u16.empty();
  return format.tf32_window_rows == 8 && format.tf32_window_offsets.size() >= 2U &&
         !format.tf32_tile_offsets.empty() && has_columns && !format.tf32_masks.empty();
}

}  // namespace STCC
