#include "STCC/cuda_fallback.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cusparse.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <initializer_list>
#include <unordered_map>
#include <sstream>
#include <vector>

#if STCC_HAS_VECTOR_ROW_TC
#include "sspmm.cuh"
#endif

namespace STCC {
namespace {

std::string cuda_error_message(cudaError_t error, const char* action);

constexpr size_t kGpuMinimumReserveBytes = size_t{2} * 1024U * 1024U * 1024U;

bool checked_sum_bytes(std::initializer_list<size_t> values, size_t* total) {
  size_t sum = 0;
  for (const size_t value : values) {
    if (value > std::numeric_limits<size_t>::max() - sum) return false;
    sum += value;
  }
  *total = sum;
  return true;
}

bool gpu_memory_guard(size_t required, CudaRunResult* result) {
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  const cudaError_t error = cudaMemGetInfo(&free_bytes, &total_bytes);
  if (error != cudaSuccess) {
    result->message = cuda_error_message(error, "cudaMemGetInfo");
    return false;
  }
  const size_t reserve = std::max(kGpuMinimumReserveBytes, total_bytes / 8U);
  const bool overflow = required > std::numeric_limits<size_t>::max() - reserve;
  if (overflow || required + reserve > free_bytes) {
    std::ostringstream message;
    message << "OOM_PREVENTED resource=gpu_memory_guard required=" << required
            << " free=" << free_bytes << " total=" << total_bytes
            << " reserve=" << reserve;
    result->message = message.str();
    return false;
  }
  return true;
}

struct Tf32AdaptiveGroups {
  std::vector<uint32_t> group_offsets;
  std::vector<uint32_t> tile_row_bases;
  std::vector<uint16_t> tile_window_ids;
  int imbalance_degree = 0;
  bool use_compact_window_ids = false;
};

struct HybridWindowDesc {
  uint32_t row_base = 0;
  uint32_t sp_begin = 0;
  uint32_t sp_end = 0;
  uint32_t residual_row_offsets_base = 0;
  uint16_t row_span = 0;
  uint16_t reserved = 0;
};

struct HybridFusedLayout {
  std::vector<HybridWindowDesc> windows;
  std::vector<uint32_t> residual_row_offsets;
  std::vector<int> residual_columns;
  std::vector<float> residual_values;
  size_t residual_window_count = 0;
  bool contiguous_natural_order = false;
  bool split_windows = false;
  bool valid = false;
};

bool env_flag_enabled(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') {
    return false;
  }
  return value[0] != '0';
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

Tf32AdaptiveGroups build_tf32_adaptive_groups(const DualBitTCF& format,
                                              int imbalance_degree) {
  Tf32AdaptiveGroups groups;
  const uint32_t tile_count = static_cast<uint32_t>(format.tf32_masks.size());
  const uint32_t window_count =
      static_cast<uint32_t>(format.tf32_window_offsets.empty()
                                ? 0U
                                : format.tf32_window_offsets.size() - 1U);
  groups.use_compact_window_ids = window_count <= 0xffffU;
  if (groups.use_compact_window_ids) {
    groups.tile_window_ids.assign(tile_count, 0U);
  } else {
    groups.tile_row_bases.assign(tile_count, 0U);
  }
  groups.imbalance_degree = imbalance_degree;
  groups.group_offsets.reserve(tile_count / 16U + 2U);
  groups.group_offsets.push_back(0U);

  const double avg_tiles_per_window =
      window_count == 0U ? 0.0
                         : static_cast<double>(tile_count) / static_cast<double>(window_count);
  uint32_t target_num = 24U;
  if (imbalance_degree >= 50 && avg_tiles_per_window >= 45.0 &&
      avg_tiles_per_window <= 110.0) {
    target_num = 32U;
  } else if (imbalance_degree >= 30 && avg_tiles_per_window >= 32.0 &&
             avg_tiles_per_window <= 45.0) {
    target_num = 16U;
  } else if (imbalance_degree >= 10 && imbalance_degree <= 16 &&
             avg_tiles_per_window >= 40.0 && avg_tiles_per_window <= 55.0) {
    target_num = 16U;
  }
  constexpr uint32_t kLoadTime = 3U;
  constexpr uint32_t kComputeTime = 1U;
  constexpr uint32_t kWriteTime = 2U;
  const uint32_t target = target_num * (kLoadTime + kComputeTime) + kWriteTime;

  uint32_t current_group_time = 0U;
  uint32_t current_group_size = 0U;
  for (uint32_t window = 0; window + 1U < format.tf32_window_offsets.size(); ++window) {
    const uint32_t tile_begin = format.tf32_window_offsets[window];
    const uint32_t tile_end = format.tf32_window_offsets[window + 1U];
    for (uint32_t tile = tile_begin; tile < tile_end; ++tile) {
      if (groups.use_compact_window_ids) {
        groups.tile_window_ids[tile] = static_cast<uint16_t>(window);
      } else {
        groups.tile_row_bases[tile] = window * 8U;
      }
      const uint32_t local_tile = tile - tile_begin;
      const uint32_t additional_time =
          local_tile == 0U ? kLoadTime + kComputeTime + kWriteTime
                           : kLoadTime + kComputeTime;
      if (current_group_size > 0U && current_group_time + additional_time > target) {
        groups.group_offsets.push_back(tile);
        current_group_time = 0U;
        current_group_size = 0U;
      }
      current_group_time += additional_time;
      ++current_group_size;
    }
  }
  if (groups.group_offsets.back() != tile_count) {
    groups.group_offsets.push_back(tile_count);
  }
  return groups;
}

double tf32_window_avg_tiles_per_window(const DualBitTCF& format) {
  const uint32_t window_count =
      static_cast<uint32_t>(format.tf32_window_offsets.empty()
                                ? 0U
                                : format.tf32_window_offsets.size() - 1U);
  if (window_count == 0U) {
    return 0.0;
  }
  return static_cast<double>(format.tf32_masks.size()) / static_cast<double>(window_count);
}

bool should_build_tf32_adaptive_groups_n128(const DualBitTCF& format,
                                            int dense_cols,
                                            int imbalance_degree) {
  if (env_flag_enabled("STCC_TF32_DISABLE_ADAPTIVE_GROUPS")) {
    return false;
  }
  if (dense_cols != 128 || format.tf32_window_offsets.size() < 2U ||
      format.tf32_masks.empty()) {
    return false;
  }
  constexpr int kLegacyMinImbalanceDegree = 9;
  constexpr int kExpandedMinImbalanceDegree = 6;
  constexpr double kMinAvgTilesPerWindow = 32.0;
  if (imbalance_degree >= kLegacyMinImbalanceDegree) {
    return true;
  }
  return imbalance_degree >= kExpandedMinImbalanceDegree &&
         tf32_window_avg_tiles_per_window(format) >= kMinAvgTilesPerWindow;
}

Tf32WindowTCAdaptiveDiagnostics tf32_window_tc_adaptive_diagnostics(
    const DualBitTCF& format,
    int dense_cols) {
  Tf32WindowTCAdaptiveDiagnostics diagnostics;
  diagnostics.window_count = static_cast<uint32_t>(
      format.tf32_window_offsets.empty() ? 0U : format.tf32_window_offsets.size() - 1U);
  diagnostics.tile_count = static_cast<uint32_t>(
      std::min<size_t>(format.tf32_masks.size(),
                       static_cast<size_t>(std::numeric_limits<uint32_t>::max())));
  diagnostics.avg_tiles_per_window = tf32_window_avg_tiles_per_window(format);
  diagnostics.imbalance_degree =
      dense_cols == 128 ? tf32_window_imbalance_degree(format.tf32_window_offsets) : 0;
  diagnostics.should_build_adaptive_groups =
      should_build_tf32_adaptive_groups_n128(format, dense_cols,
                                             diagnostics.imbalance_degree);
  if (!diagnostics.should_build_adaptive_groups) {
    return diagnostics;
  }

  const Tf32AdaptiveGroups groups =
      build_tf32_adaptive_groups(format, diagnostics.imbalance_degree);
  diagnostics.use_adaptive_groups = groups.group_offsets.size() > 2U;
  if (!diagnostics.use_adaptive_groups) {
    return diagnostics;
  }
  diagnostics.adaptive_group_count =
      static_cast<uint32_t>(groups.group_offsets.size() - 1U);
  uint32_t max_tiles_per_group = 0U;
  for (size_t group = 0; group + 1U < groups.group_offsets.size(); ++group) {
    max_tiles_per_group = std::max(
        max_tiles_per_group, groups.group_offsets[group + 1U] - groups.group_offsets[group]);
  }
  diagnostics.max_tiles_per_group = max_tiles_per_group;
  diagnostics.avg_tiles_per_group =
      diagnostics.adaptive_group_count == 0U
          ? 0.0
          : static_cast<double>(diagnostics.tile_count) /
                static_cast<double>(diagnostics.adaptive_group_count);
  return diagnostics;
}

double tf32_window_false_zero_ratio(const DualBitTCF& format) {
  const uint64_t padded_slots = static_cast<uint64_t>(format.tf32_masks.size()) * 64U;
  if (padded_slots == 0U) {
    return 0.0;
  }
  const uint64_t real_values =
      static_cast<uint64_t>(std::min<size_t>(format.tf32_values.size(), padded_slots));
  return static_cast<double>(padded_slots - real_values) / static_cast<double>(padded_slots);
}

bool tf32_window_tc_should_pack_dense_b(const DualBitTCF& format, int dense_cols) {
  if (dense_cols != 128 || !has_tf32_window_tc_storage(format)) {
    return false;
  }
  if (env_flag_enabled("STCC_TF32_DISABLE_PACKED_DENSE_B")) {
    return false;
  }

  const Tf32WindowTCAdaptiveDiagnostics diagnostics =
      tf32_window_tc_adaptive_diagnostics(format, dense_cols);
  if (diagnostics.use_adaptive_groups) {
    return true;
  }

  // Packed RHS improves dense/adaptive TF32-window buckets by making each
  // warp's four RHS values contiguous.  For sparse, non-adaptive windows with
  // high padding, the extra host-side repack plus changed access pattern showed
  // small regressions in top45 evidence.  Keep those rows on the original
  // row-major RHS path using only structural features, not matrix names.
  if (diagnostics.avg_tiles_per_window < 12.0 &&
      tf32_window_false_zero_ratio(format) >= 0.70) {
    return false;
  }

  return true;
}

#define STCC_SPMMA16816(RD0, RD1, RD2, RD3, RA0, RA1, RB0, RB1, RC0, RC1, RC2, RC3, RM) \
  asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 " \
               "{%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%8, %9, %10, %11}, %12, 0x1;"   \
               : "=f"(RD0), "=f"(RD1), "=f"(RD2), "=f"(RD3)                            \
               : "r"(RA0), "r"(RA1), "r"(RB0), "r"(RB1), "f"(RC0), "f"(RC1),          \
                 "f"(RC2), "f"(RC3), "r"(RM))

#define STCC_HALF2(pointer) (reinterpret_cast<const half2*>(&(pointer))[0])
#define STCC_UINT32(pointer) (reinterpret_cast<const uint32_t*>(&(pointer))[0])
#define STCC_UINT64(pointer) (reinterpret_cast<const uint64_t*>(&(pointer))[0])

__device__ __forceinline__ void STCC_tf32_m16n8k8(const float* mat_a,
                                                  const float* mat_b,
                                                  float* mat_c) {
  const uint32_t* a = reinterpret_cast<const uint32_t*>(mat_a);
  const uint32_t* b = reinterpret_cast<const uint32_t*>(mat_b);
  asm volatile(
      "cvt.rna.tf32.f32 %4, %4;\n"
      "cvt.rna.tf32.f32 %5, %5;\n"
      "cvt.rna.tf32.f32 %6, %6;\n"
      "cvt.rna.tf32.f32 %7, %7;\n"
      "cvt.rna.tf32.f32 %8, %8;\n"
      "cvt.rna.tf32.f32 %9, %9;\n"
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32"
      "{%0, %1, %2, %3},"
      "{%4, %5, %6, %7},"
      "{%8, %9},"
      "{%0, %1, %2, %3};\n"
      : "+f"(mat_c[0]), "+f"(mat_c[1]), "+f"(mat_c[2]), "+f"(mat_c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ void cuda_fallback_spmm_kernel(const TaskDesc* tasks,
                                          int task_count,
                                          const int* col_idx,
                                          const float* values,
                                          const uint16_t* row_id_local,
                                          const float* dense_b,
                                          int n_cols,
                                          float* output) {
  const int task_index = blockIdx.x;
  if (task_index >= task_count) {
    return;
  }

  const TaskDesc task = tasks[task_index];
  const bool needs_atomic =
      (task.flags & (kTaskFlagHeavy | kTaskFlagAccumulate)) != 0U;
  const bool use_row_accum = n_cols >= 128;
  if (use_row_accum && task.row_span == 1U) {
    const int row = static_cast<int>(task.row_base);
    for (int n = threadIdx.x; n < n_cols; n += blockDim.x) {
      float sum = 0.0F;
      for (uint32_t local = 0; local < task.nnz_count; ++local) {
        const uint32_t offset = task.index_offset + local;
        const int col = static_cast<int>(col_idx[offset]);
        sum += values[offset] * dense_b[static_cast<size_t>(col) * n_cols + n];
      }
      float* out = &output[static_cast<size_t>(row) * n_cols + n];
      if (needs_atomic) {
        atomicAdd(out, sum);
      } else {
        *out = sum;
      }
    }
    return;
  }

  if (use_row_accum && !needs_atomic && task.row_span <= 4U) {
    for (uint32_t local_row = 0; local_row < task.row_span; ++local_row) {
      const int row = static_cast<int>(task.row_base + local_row);
      for (int n = threadIdx.x; n < n_cols; n += blockDim.x) {
        float sum = 0.0F;
        for (uint32_t local = 0; local < task.nnz_count; ++local) {
          const uint32_t offset = task.index_offset + local;
          if (row_id_local[task.row_id_offset + local] != local_row) {
            continue;
          }
          const int col = static_cast<int>(col_idx[offset]);
          sum += values[offset] * dense_b[static_cast<size_t>(col) * n_cols + n];
        }
        output[static_cast<size_t>(row) * n_cols + n] = sum;
      }
    }
    return;
  }

  for (uint32_t local = 0; local < task.nnz_count; ++local) {
    const uint32_t offset = task.index_offset + local;
    const int row = static_cast<int>(
        task.row_base + (task.row_span == 1U ? 0U : row_id_local[task.row_id_offset + local]));
    const int col = static_cast<int>(col_idx[offset]);
    const float value = values[offset];
    for (int n = threadIdx.x; n < n_cols; n += blockDim.x) {
      float* out = &output[static_cast<size_t>(row) * n_cols + n];
      const float product = value * dense_b[static_cast<size_t>(col) * n_cols + n];
      if (needs_atomic) {
        atomicAdd(out, product);
      } else {
        *out += product;
      }
    }
  }
}

__global__ void cuda_selected_spmm_kernel(const TaskDesc* tasks,
                                          const uint32_t* task_ids,
                                          int task_count,
                                          const int* col_idx,
                                          const float* values,
                                          const uint16_t* row_id_local,
                                          const float* dense_b,
                                          int n_cols,
                                          float* output) {
  const int selected_index = blockIdx.x;
  if (selected_index >= task_count) {
    return;
  }

  const TaskDesc task = tasks[task_ids[selected_index]];
  const bool needs_atomic =
      (task.flags & (kTaskFlagHeavy | kTaskFlagAccumulate)) != 0U;
  const bool use_row_accum = n_cols >= 128;
  if (use_row_accum && task.row_span == 1U) {
    const int row = static_cast<int>(task.row_base);
    for (int n = threadIdx.x; n < n_cols; n += blockDim.x) {
      float sum = 0.0F;
      for (uint32_t local = 0; local < task.nnz_count; ++local) {
        const uint32_t offset = task.index_offset + local;
        const int col = static_cast<int>(col_idx[offset]);
        sum += values[offset] * dense_b[static_cast<size_t>(col) * n_cols + n];
      }
      float* out = &output[static_cast<size_t>(row) * n_cols + n];
      if (needs_atomic) {
        atomicAdd(out, sum);
      } else {
        *out = sum;
      }
    }
    return;
  }

  if (use_row_accum && !needs_atomic && task.row_span <= 4U) {
    for (uint32_t local_row = 0; local_row < task.row_span; ++local_row) {
      const int row = static_cast<int>(task.row_base + local_row);
      for (int n = threadIdx.x; n < n_cols; n += blockDim.x) {
        float sum = 0.0F;
        for (uint32_t local = 0; local < task.nnz_count; ++local) {
          const uint32_t offset = task.index_offset + local;
          if (row_id_local[task.row_id_offset + local] != local_row) {
            continue;
          }
          const int col = static_cast<int>(col_idx[offset]);
          sum += values[offset] * dense_b[static_cast<size_t>(col) * n_cols + n];
        }
        output[static_cast<size_t>(row) * n_cols + n] = sum;
      }
    }
    return;
  }

  for (uint32_t local = 0; local < task.nnz_count; ++local) {
    const uint32_t offset = task.index_offset + local;
    const int row = static_cast<int>(
        task.row_base + (task.row_span == 1U ? 0U : row_id_local[task.row_id_offset + local]));
    const int col = static_cast<int>(col_idx[offset]);
    const float value = values[offset];
    for (int n = threadIdx.x; n < n_cols; n += blockDim.x) {
      float* out = &output[static_cast<size_t>(row) * n_cols + n];
      const float product = value * dense_b[static_cast<size_t>(col) * n_cols + n];
      if (needs_atomic) {
        atomicAdd(out, product);
      } else {
        *out += product;
      }
    }
  }
}

__device__ float accumulate_task_row_feature(const TaskDesc& task,
                                             uint32_t local_row,
                                             int n,
                                             const int* col_idx,
                                             const float* values,
                                             const uint16_t* row_id_local,
                                             const float* dense_b,
                                             int n_cols) {
  float sum = 0.0F;
  if (task.row_span == 1U) {
    for (uint32_t local = 0; local < task.nnz_count; ++local) {
      const uint32_t offset = task.index_offset + local;
      const int col = static_cast<int>(col_idx[offset]);
      sum += values[offset] * dense_b[static_cast<size_t>(col) * n_cols + n];
    }
    return sum;
  }

  for (uint32_t local = 0; local < task.nnz_count; ++local) {
    const uint32_t offset = task.index_offset + local;
    if (row_id_local[task.row_id_offset + local] != local_row) {
      continue;
    }
    const int col = static_cast<int>(col_idx[offset]);
    sum += values[offset] * dense_b[static_cast<size_t>(col) * n_cols + n];
  }
  return sum;
}

__device__ float accumulate_single_row_warp_broadcast(const TaskDesc& task,
                                                      int lane,
                                                      int n,
                                                      const int* col_idx,
                                                      const float* values,
                                                      const float* dense_b,
                                                      int n_cols) {
  constexpr unsigned kFullWarp = 0xffffffffU;
  float sum = 0.0F;
  for (uint32_t base = 0; base < task.nnz_count; base += 32U) {
    const uint32_t local = base + static_cast<uint32_t>(lane);
    const bool active = local < task.nnz_count;
    const uint32_t offset = task.index_offset + local;
    const int loaded_col = active ? static_cast<int>(col_idx[offset]) : 0;
    const float loaded_value = active ? values[offset] : 0.0F;
    const int active_count = min(32, static_cast<int>(task.nnz_count - base));
    for (int source_lane = 0; source_lane < active_count; ++source_lane) {
      const int col = __shfl_sync(kFullWarp, loaded_col, source_lane);
      const float value = __shfl_sync(kFullWarp, loaded_value, source_lane);
      sum += value * dense_b[static_cast<size_t>(col) * n_cols + n];
    }
  }
  return sum;
}

__global__ void cuda_warp_spmm_kernel(const TaskDesc* tasks,
                                      int task_count,
                                      const int* col_idx,
                                      const float* values,
                                      const uint16_t* row_id_local,
                                      const float* dense_b,
                                      int n_cols,
                                      float* output) {
  constexpr int kWarpSize = 32;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp_in_block = threadIdx.x / kWarpSize;
  const int warps_per_block = blockDim.x / kWarpSize;
  const int task_index = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_block;
  const int n = static_cast<int>(blockIdx.y) * kWarpSize + lane;
  if (task_index >= task_count || n >= n_cols) {
    return;
  }

  const TaskDesc task = tasks[task_index];
  const bool needs_atomic =
      (task.flags & (kTaskFlagHeavy | kTaskFlagAccumulate)) != 0U;
  if (task.row_span == 1U) {
    const int row = static_cast<int>(task.row_base);
    const float sum = accumulate_single_row_warp_broadcast(task, lane, n, col_idx, values,
                                                           dense_b, n_cols);
    float* out = &output[static_cast<size_t>(row) * n_cols + n];
    if (needs_atomic) {
      atomicAdd(out, sum);
    } else {
      *out = sum;
    }
    return;
  }

  for (uint32_t local_row = 0; local_row < task.row_span; ++local_row) {
    const int row = static_cast<int>(task.row_base + local_row);
    const float sum = accumulate_task_row_feature(task, local_row, n, col_idx, values,
                                                  row_id_local, dense_b, n_cols);
    float* out = &output[static_cast<size_t>(row) * n_cols + n];
    if (needs_atomic) {
      atomicAdd(out, sum);
    } else {
      *out = sum;
    }
  }
}

__global__ void cuda_selected_warp_spmm_kernel(const TaskDesc* tasks,
                                               const uint32_t* task_ids,
                                               int task_count,
                                               const int* col_idx,
                                               const float* values,
                                               const uint16_t* row_id_local,
                                               const float* dense_b,
                                               int n_cols,
                                               float* output) {
  constexpr int kWarpSize = 32;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp_in_block = threadIdx.x / kWarpSize;
  const int warps_per_block = blockDim.x / kWarpSize;
  const int selected_index = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_block;
  const int n = static_cast<int>(blockIdx.y) * kWarpSize + lane;
  if (selected_index >= task_count || n >= n_cols) {
    return;
  }

  const TaskDesc task = tasks[task_ids[selected_index]];
  const bool needs_atomic =
      (task.flags & (kTaskFlagHeavy | kTaskFlagAccumulate)) != 0U;
  if (task.row_span == 1U) {
    const int row = static_cast<int>(task.row_base);
    const float sum = accumulate_single_row_warp_broadcast(task, lane, n, col_idx, values,
                                                           dense_b, n_cols);
    float* out = &output[static_cast<size_t>(row) * n_cols + n];
    if (needs_atomic) {
      atomicAdd(out, sum);
    } else {
      *out = sum;
    }
    return;
  }

  for (uint32_t local_row = 0; local_row < task.row_span; ++local_row) {
    const int row = static_cast<int>(task.row_base + local_row);
    const float sum = accumulate_task_row_feature(task, local_row, n, col_idx, values,
                                                  row_id_local, dense_b, n_cols);
    float* out = &output[static_cast<size_t>(row) * n_cols + n];
    if (needs_atomic) {
      atomicAdd(out, sum);
    } else {
      *out = sum;
    }
  }
}

__global__ void cuda_selected_rowsorted_n32_kernel(
    const TaskDesc* tasks, const uint32_t* task_ids, int task_count,
    const int* col_idx, const float* values, const uint16_t* row_id_local,
    const float* dense_b, float* output) {
  constexpr unsigned kFullWarp = 0xffffffffU;
  constexpr int kWarpSize = 32;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp_in_block = threadIdx.x / kWarpSize;
  const int warps_per_block = blockDim.x / kWarpSize;
  const int selected_index =
      static_cast<int>(blockIdx.x) * warps_per_block + warp_in_block;
  if (selected_index >= task_count) {
    return;
  }

  const TaskDesc task = tasks[task_ids[selected_index]];
  const bool needs_atomic =
      (task.flags & (kTaskFlagHeavy | kTaskFlagAccumulate)) != 0U;
  uint32_t cursor = 0U;
  for (uint32_t local_row = 0; local_row < task.row_span; ++local_row) {
    uint32_t row_begin = 0U;
    uint32_t row_end = 0U;
    if (lane == 0) {
      row_begin = cursor;
      if (task.row_span == 1U) {
        cursor = task.nnz_count;
      } else {
        while (cursor < task.nnz_count &&
               row_id_local[task.row_id_offset + cursor] == local_row) {
          ++cursor;
        }
      }
      row_end = cursor;
    }
    row_begin = __shfl_sync(kFullWarp, row_begin, 0);
    row_end = __shfl_sync(kFullWarp, row_end, 0);
    if (row_begin == row_end) {
      continue;
    }

    float sum = 0.0F;
    for (uint32_t local = row_begin; local < row_end; ++local) {
      const uint32_t offset = task.index_offset + local;
      const int col = col_idx[offset];
      sum += values[offset] * dense_b[static_cast<size_t>(col) * 32U + lane];
    }
    float* out =
        &output[static_cast<size_t>(task.row_base + local_row) * 32U + lane];
    if (needs_atomic) {
      atomicAdd(out, sum);
    } else {
      *out = sum;
    }
  }
}

__global__ void cuda_selected_rowsorted_n128_kernel(
    const TaskDesc* tasks, const uint32_t* task_ids, int task_count,
    const int* col_idx, const float* values, const uint16_t* row_id_local,
    const float* dense_b, float* output) {
  constexpr unsigned kFullWarp = 0xffffffffU;
  constexpr int kWarpSize = 32;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp_in_block = threadIdx.x / kWarpSize;
  const int warps_per_block = blockDim.x / kWarpSize;
  const int selected_index =
      static_cast<int>(blockIdx.x) * warps_per_block + warp_in_block;
  if (selected_index >= task_count) {
    return;
  }

  const TaskDesc task = tasks[task_ids[selected_index]];
  const bool needs_atomic =
      (task.flags & (kTaskFlagHeavy | kTaskFlagAccumulate)) != 0U;
  uint32_t cursor = 0U;
  for (uint32_t local_row = 0; local_row < task.row_span; ++local_row) {
    uint32_t row_begin = 0U;
    uint32_t row_end = 0U;
    if (lane == 0) {
      row_begin = cursor;
      if (task.row_span == 1U) {
        cursor = task.nnz_count;
      } else {
        while (cursor < task.nnz_count &&
               row_id_local[task.row_id_offset + cursor] == local_row) {
          ++cursor;
        }
      }
      row_end = cursor;
    }
    row_begin = __shfl_sync(kFullWarp, row_begin, 0);
    row_end = __shfl_sync(kFullWarp, row_end, 0);
    if (row_begin == row_end) {
      continue;
    }

    float4 sum = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    for (uint32_t local = row_begin; local < row_end; ++local) {
      const uint32_t offset = task.index_offset + local;
      const int col = col_idx[offset];
      const float value = values[offset];
      const float4 dense = reinterpret_cast<const float4*>(
          dense_b + static_cast<size_t>(col) * 128U)[lane];
      sum.x += value * dense.x;
      sum.y += value * dense.y;
      sum.z += value * dense.z;
      sum.w += value * dense.w;
    }
    float* out = output +
                 static_cast<size_t>(task.row_base + local_row) * 128U +
                 static_cast<size_t>(lane) * 4U;
    if (needs_atomic) {
      atomicAdd(out, sum.x);
      atomicAdd(out + 1, sum.y);
      atomicAdd(out + 2, sum.z);
      atomicAdd(out + 3, sum.w);
    } else {
      reinterpret_cast<float4*>(out)[0] = sum;
    }
  }
}

__global__ void cuda_row_n32_warp_kernel(const TaskDesc* tasks,
                                         int task_count,
                                         const int* col_idx,
                                         const float* values,
                                         const uint16_t* row_id_local,
                                         const float* dense_b,
                                         float* output) {
  constexpr int kWarpSize = 32;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp_in_block = threadIdx.x / kWarpSize;
  const int warps_per_block = blockDim.x / kWarpSize;
  const int task_index = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_block;
  if (task_index >= task_count) {
    return;
  }

  const TaskDesc task = tasks[task_index];
  const bool needs_atomic =
      (task.flags & (kTaskFlagHeavy | kTaskFlagAccumulate)) != 0U;
  if (task.row_span == 1U) {
    float sum = 0.0F;
    for (uint32_t local = 0; local < task.nnz_count; ++local) {
      const uint32_t offset = task.index_offset + local;
      const int col = static_cast<int>(col_idx[offset]);
      sum += values[offset] * dense_b[static_cast<size_t>(col) * 32U + lane];
    }
    float* out = &output[static_cast<size_t>(task.row_base) * 32U + lane];
    if (needs_atomic) {
      atomicAdd(out, sum);
    } else {
      *out = sum;
    }
    return;
  }

  for (uint32_t local_row = 0; local_row < task.row_span; ++local_row) {
    float sum = 0.0F;
    for (uint32_t local = 0; local < task.nnz_count; ++local) {
      const uint32_t offset = task.index_offset + local;
      if (row_id_local[task.row_id_offset + local] != local_row) {
        continue;
      }
      const int col = static_cast<int>(col_idx[offset]);
      sum += values[offset] * dense_b[static_cast<size_t>(col) * 32U + lane];
    }
    const int row = static_cast<int>(task.row_base + local_row);
    float* out = &output[static_cast<size_t>(row) * 32U + lane];
    if (needs_atomic) {
      atomicAdd(out, sum);
    } else {
      *out = sum;
    }
  }
}

__global__ void cuda_row_n32_subwarp4_kernel(const TaskDesc* tasks,
                                             int task_count,
                                             const int* col_idx,
                                             const float* values,
                                             const float* dense_b,
                                             float* output) {
  constexpr int kWarpSize = 32;
  constexpr int kRowsPerWarp = 4;
  constexpr int kLanesPerRow = kWarpSize / kRowsPerWarp;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int row_lane = lane & (kLanesPerRow - 1);
  const int row_slot = lane / kLanesPerRow;
  const int warp_in_block = threadIdx.x / kWarpSize;
  const int warps_per_block = blockDim.x / kWarpSize;
  const int warp_index = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_block;
  const int task_index = warp_index * kRowsPerWarp + row_slot;
  if (task_index >= task_count) {
    return;
  }

  const TaskDesc task = tasks[task_index];
  float4 sum = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  for (uint32_t local = 0; local < task.nnz_count; ++local) {
    const uint32_t offset = task.index_offset + local;
    const int col = static_cast<int>(col_idx[offset]);
    const float value = values[offset];
    const float4 rhs =
        reinterpret_cast<const float4*>(&dense_b[static_cast<size_t>(col) * 32U])[row_lane];
    sum.x += value * rhs.x;
    sum.y += value * rhs.y;
    sum.z += value * rhs.z;
    sum.w += value * rhs.w;
  }
  reinterpret_cast<float4*>(&output[static_cast<size_t>(task.row_base) * 32U])[row_lane] = sum;
}

__global__ void cuda_row_n32_subwarp8_kernel(const TaskDesc* tasks,
                                             int task_count,
                                             const int* col_idx,
                                             const float* values,
                                             const float* dense_b,
                                             float* output) {
  constexpr int kWarpSize = 32;
  constexpr int kRowsPerWarp = 8;
  constexpr int kLanesPerRow = kWarpSize / kRowsPerWarp;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int row_lane = lane & (kLanesPerRow - 1);
  const int row_slot = lane / kLanesPerRow;
  const int warp_in_block = threadIdx.x / kWarpSize;
  const int warps_per_block = blockDim.x / kWarpSize;
  const int warp_index = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_block;
  const int task_index = warp_index * kRowsPerWarp + row_slot;
  if (task_index >= task_count) {
    return;
  }

  const TaskDesc task = tasks[task_index];
  float4 sum0 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  float4 sum1 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  for (uint32_t local = 0; local < task.nnz_count; ++local) {
    const uint32_t offset = task.index_offset + local;
    const int col = static_cast<int>(col_idx[offset]);
    const float value = values[offset];
    const float4* rhs4 =
        reinterpret_cast<const float4*>(&dense_b[static_cast<size_t>(col) * 32U]);
    const float4 rhs0 = rhs4[row_lane];
    const float4 rhs1 = rhs4[row_lane + 4];
    sum0.x += value * rhs0.x;
    sum0.y += value * rhs0.y;
    sum0.z += value * rhs0.z;
    sum0.w += value * rhs0.w;
    sum1.x += value * rhs1.x;
    sum1.y += value * rhs1.y;
    sum1.z += value * rhs1.z;
    sum1.w += value * rhs1.w;
  }
  float4* out4 = reinterpret_cast<float4*>(&output[static_cast<size_t>(task.row_base) * 32U]);
  out4[row_lane] = sum0;
  out4[row_lane + 4] = sum1;
}

__global__ void cuda_row_n32_subwarp2_kernel(const TaskDesc* tasks,
                                             int task_count,
                                             const int* col_idx,
                                             const float* values,
                                             const float* dense_b,
                                             float* output) {
  constexpr int kWarpSize = 32;
  constexpr int kRowsPerWarp = 2;
  constexpr int kLanesPerRow = kWarpSize / kRowsPerWarp;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int row_lane = lane & (kLanesPerRow - 1);
  const int row_slot = lane / kLanesPerRow;
  const int warp_in_block = threadIdx.x / kWarpSize;
  const int warps_per_block = blockDim.x / kWarpSize;
  const int warp_index = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_block;
  const int task_index = warp_index * kRowsPerWarp + row_slot;
  if (task_index >= task_count) {
    return;
  }

  const TaskDesc task = tasks[task_index];
  float2 sum = make_float2(0.0F, 0.0F);
  for (uint32_t local = 0; local < task.nnz_count; ++local) {
    const uint32_t offset = task.index_offset + local;
    const int col = static_cast<int>(col_idx[offset]);
    const float value = values[offset];
    const float2 rhs =
        reinterpret_cast<const float2*>(&dense_b[static_cast<size_t>(col) * 32U])[row_lane];
    sum.x += value * rhs.x;
    sum.y += value * rhs.y;
  }
  reinterpret_cast<float2*>(&output[static_cast<size_t>(task.row_base) * 32U])[row_lane] = sum;
}

__global__ void cuda_row_n128_warp4_kernel(const TaskDesc* tasks,
                                           int task_count,
                                           const int* col_idx,
                                           const float* values,
                                           const float* dense_b,
                                           float* output) {
  constexpr int kWarpSize = 32;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp_in_block = threadIdx.x / kWarpSize;
  const int warps_per_block = blockDim.x / kWarpSize;
  const int task_index = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_block;
  if (task_index >= task_count) {
    return;
  }

  const TaskDesc task = tasks[task_index];
  if (task.row_span != 1U) {
    return;
  }

  float4 sum = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  const int n_base = lane * 4;
  for (uint32_t local = 0; local < task.nnz_count; ++local) {
    const uint32_t offset = task.index_offset + local;
    const int col = static_cast<int>(col_idx[offset]);
    const float value = values[offset];
    const float4 rhs =
        *reinterpret_cast<const float4*>(&dense_b[static_cast<size_t>(col) * 128U + n_base]);
    sum.x += value * rhs.x;
    sum.y += value * rhs.y;
    sum.z += value * rhs.z;
    sum.w += value * rhs.w;
  }

  float* out = &output[static_cast<size_t>(task.row_base) * 128U + n_base];
  if ((task.flags & (kTaskFlagHeavy | kTaskFlagAccumulate)) != 0U) {
    atomicAdd(out, sum.x);
    atomicAdd(out + 1, sum.y);
    atomicAdd(out + 2, sum.z);
    atomicAdd(out + 3, sum.w);
  } else {
    *reinterpret_cast<float4*>(out) = sum;
  }
}

__global__ void cuda_row_n128_subwarp4_kernel(const TaskDesc* tasks,
                                              int task_count,
                                              const int* col_idx,
                                              const float* values,
                                              const float* dense_b,
                                              float* output) {
  constexpr int kWarpSize = 32;
  constexpr int kRowsPerWarp = 4;
  constexpr int kLanesPerRow = kWarpSize / kRowsPerWarp;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int row_lane = lane & (kLanesPerRow - 1);
  const int row_slot = lane / kLanesPerRow;
  const int warp_in_block = threadIdx.x / kWarpSize;
  const int warps_per_block = blockDim.x / kWarpSize;
  const int warp_index = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_block;
  const int task_index = warp_index * kRowsPerWarp + row_slot;
  if (task_index >= task_count) {
    return;
  }

  const TaskDesc task = tasks[task_index];
  if (task.row_span != 1U) {
    return;
  }

  float4 sum0 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  float4 sum1 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  float4 sum2 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  float4 sum3 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  for (uint32_t local = 0; local < task.nnz_count; ++local) {
    const uint32_t offset = task.index_offset + local;
    const int col = static_cast<int>(col_idx[offset]);
    const float value = values[offset];
    const float4* rhs4 =
        reinterpret_cast<const float4*>(&dense_b[static_cast<size_t>(col) * 128U]);
    const float4 rhs0 = rhs4[row_lane];
    const float4 rhs1 = rhs4[row_lane + 8];
    const float4 rhs2 = rhs4[row_lane + 16];
    const float4 rhs3 = rhs4[row_lane + 24];
    sum0.x += value * rhs0.x;
    sum0.y += value * rhs0.y;
    sum0.z += value * rhs0.z;
    sum0.w += value * rhs0.w;
    sum1.x += value * rhs1.x;
    sum1.y += value * rhs1.y;
    sum1.z += value * rhs1.z;
    sum1.w += value * rhs1.w;
    sum2.x += value * rhs2.x;
    sum2.y += value * rhs2.y;
    sum2.z += value * rhs2.z;
    sum2.w += value * rhs2.w;
    sum3.x += value * rhs3.x;
    sum3.y += value * rhs3.y;
    sum3.z += value * rhs3.z;
    sum3.w += value * rhs3.w;
  }

  float4* out4 = reinterpret_cast<float4*>(
      &output[static_cast<size_t>(task.row_base) * 128U]);
  const bool needs_atomic =
      (task.flags & (kTaskFlagHeavy | kTaskFlagAccumulate)) != 0U;
  if (needs_atomic) {
    float* out = reinterpret_cast<float*>(out4);
    const int base0 = static_cast<int>(row_lane) * 4;
    atomicAdd(out + base0, sum0.x);
    atomicAdd(out + base0 + 1, sum0.y);
    atomicAdd(out + base0 + 2, sum0.z);
    atomicAdd(out + base0 + 3, sum0.w);
    const int base1 = (static_cast<int>(row_lane) + 8) * 4;
    atomicAdd(out + base1, sum1.x);
    atomicAdd(out + base1 + 1, sum1.y);
    atomicAdd(out + base1 + 2, sum1.z);
    atomicAdd(out + base1 + 3, sum1.w);
    const int base2 = (static_cast<int>(row_lane) + 16) * 4;
    atomicAdd(out + base2, sum2.x);
    atomicAdd(out + base2 + 1, sum2.y);
    atomicAdd(out + base2 + 2, sum2.z);
    atomicAdd(out + base2 + 3, sum2.w);
    const int base3 = (static_cast<int>(row_lane) + 24) * 4;
    atomicAdd(out + base3, sum3.x);
    atomicAdd(out + base3 + 1, sum3.y);
    atomicAdd(out + base3 + 2, sum3.z);
    atomicAdd(out + base3 + 3, sum3.w);
  } else {
    out4[row_lane] = sum0;
    out4[row_lane + 8] = sum1;
    out4[row_lane + 16] = sum2;
    out4[row_lane + 24] = sum3;
  }
}

__global__ void cuda_row_n128_subwarp8_kernel(const TaskDesc* tasks,
                                              int task_count,
                                              const int* col_idx,
                                              const float* values,
                                              const float* dense_b,
                                              float* output) {
  constexpr int kWarpSize = 32;
  constexpr int kRowsPerWarp = 8;
  constexpr int kLanesPerRow = kWarpSize / kRowsPerWarp;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int row_lane = lane & (kLanesPerRow - 1);
  const int row_slot = lane / kLanesPerRow;
  const int warp_in_block = threadIdx.x / kWarpSize;
  const int warps_per_block = blockDim.x / kWarpSize;
  const int warp_index = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_block;
  const int task_index = warp_index * kRowsPerWarp + row_slot;
  if (task_index >= task_count) {
    return;
  }

  const TaskDesc task = tasks[task_index];
  if (task.row_span != 1U) {
    return;
  }

  float4 sum0 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  float4 sum1 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  float4 sum2 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  float4 sum3 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  float4 sum4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  float4 sum5 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  float4 sum6 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  float4 sum7 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  for (uint32_t local = 0; local < task.nnz_count; ++local) {
    const uint32_t offset = task.index_offset + local;
    const int col = static_cast<int>(col_idx[offset]);
    const float value = values[offset];
    const float4* rhs4 =
        reinterpret_cast<const float4*>(&dense_b[static_cast<size_t>(col) * 128U]);
    const float4 rhs0 = rhs4[row_lane];
    const float4 rhs1 = rhs4[row_lane + 4];
    const float4 rhs2 = rhs4[row_lane + 8];
    const float4 rhs3 = rhs4[row_lane + 12];
    const float4 rhs4v = rhs4[row_lane + 16];
    const float4 rhs5 = rhs4[row_lane + 20];
    const float4 rhs6 = rhs4[row_lane + 24];
    const float4 rhs7 = rhs4[row_lane + 28];
    sum0.x += value * rhs0.x;
    sum0.y += value * rhs0.y;
    sum0.z += value * rhs0.z;
    sum0.w += value * rhs0.w;
    sum1.x += value * rhs1.x;
    sum1.y += value * rhs1.y;
    sum1.z += value * rhs1.z;
    sum1.w += value * rhs1.w;
    sum2.x += value * rhs2.x;
    sum2.y += value * rhs2.y;
    sum2.z += value * rhs2.z;
    sum2.w += value * rhs2.w;
    sum3.x += value * rhs3.x;
    sum3.y += value * rhs3.y;
    sum3.z += value * rhs3.z;
    sum3.w += value * rhs3.w;
    sum4.x += value * rhs4v.x;
    sum4.y += value * rhs4v.y;
    sum4.z += value * rhs4v.z;
    sum4.w += value * rhs4v.w;
    sum5.x += value * rhs5.x;
    sum5.y += value * rhs5.y;
    sum5.z += value * rhs5.z;
    sum5.w += value * rhs5.w;
    sum6.x += value * rhs6.x;
    sum6.y += value * rhs6.y;
    sum6.z += value * rhs6.z;
    sum6.w += value * rhs6.w;
    sum7.x += value * rhs7.x;
    sum7.y += value * rhs7.y;
    sum7.z += value * rhs7.z;
    sum7.w += value * rhs7.w;
  }

  float4* out4 = reinterpret_cast<float4*>(
      &output[static_cast<size_t>(task.row_base) * 128U]);
  const bool needs_atomic =
      (task.flags & (kTaskFlagHeavy | kTaskFlagAccumulate)) != 0U;
  if (needs_atomic) {
    float* out = reinterpret_cast<float*>(out4);
    const int base0 = static_cast<int>(row_lane) * 4;
    atomicAdd(out + base0, sum0.x);
    atomicAdd(out + base0 + 1, sum0.y);
    atomicAdd(out + base0 + 2, sum0.z);
    atomicAdd(out + base0 + 3, sum0.w);
    const int base1 = (static_cast<int>(row_lane) + 4) * 4;
    atomicAdd(out + base1, sum1.x);
    atomicAdd(out + base1 + 1, sum1.y);
    atomicAdd(out + base1 + 2, sum1.z);
    atomicAdd(out + base1 + 3, sum1.w);
    const int base2 = (static_cast<int>(row_lane) + 8) * 4;
    atomicAdd(out + base2, sum2.x);
    atomicAdd(out + base2 + 1, sum2.y);
    atomicAdd(out + base2 + 2, sum2.z);
    atomicAdd(out + base2 + 3, sum2.w);
    const int base3 = (static_cast<int>(row_lane) + 12) * 4;
    atomicAdd(out + base3, sum3.x);
    atomicAdd(out + base3 + 1, sum3.y);
    atomicAdd(out + base3 + 2, sum3.z);
    atomicAdd(out + base3 + 3, sum3.w);
    const int base4 = (static_cast<int>(row_lane) + 16) * 4;
    atomicAdd(out + base4, sum4.x);
    atomicAdd(out + base4 + 1, sum4.y);
    atomicAdd(out + base4 + 2, sum4.z);
    atomicAdd(out + base4 + 3, sum4.w);
    const int base5 = (static_cast<int>(row_lane) + 20) * 4;
    atomicAdd(out + base5, sum5.x);
    atomicAdd(out + base5 + 1, sum5.y);
    atomicAdd(out + base5 + 2, sum5.z);
    atomicAdd(out + base5 + 3, sum5.w);
    const int base6 = (static_cast<int>(row_lane) + 24) * 4;
    atomicAdd(out + base6, sum6.x);
    atomicAdd(out + base6 + 1, sum6.y);
    atomicAdd(out + base6 + 2, sum6.z);
    atomicAdd(out + base6 + 3, sum6.w);
    const int base7 = (static_cast<int>(row_lane) + 28) * 4;
    atomicAdd(out + base7, sum7.x);
    atomicAdd(out + base7 + 1, sum7.y);
    atomicAdd(out + base7 + 2, sum7.z);
    atomicAdd(out + base7 + 3, sum7.w);
  } else {
    out4[row_lane] = sum0;
    out4[row_lane + 4] = sum1;
    out4[row_lane + 8] = sum2;
    out4[row_lane + 12] = sum3;
    out4[row_lane + 16] = sum4;
    out4[row_lane + 20] = sum5;
    out4[row_lane + 24] = sum6;
    out4[row_lane + 28] = sum7;
  }
}

__global__ void cuda_row_n128_shared_kernel(const TaskDesc* tasks,
                                            int task_count,
                                            const int* col_idx,
                                            const float* values,
                                            const float* dense_b,
                                            float* output) {
  extern __shared__ unsigned char shared_storage[];
  int* shared_cols = reinterpret_cast<int*>(shared_storage);
  float* shared_values =
      reinterpret_cast<float*>(shared_storage + blockDim.x * sizeof(int));

  const int task_index = static_cast<int>(blockIdx.x);
  if (task_index >= task_count) {
    return;
  }

  const TaskDesc task = tasks[task_index];
  const uint32_t nnz = task.nnz_count;
  for (uint32_t local = static_cast<uint32_t>(threadIdx.x); local < nnz;
       local += static_cast<uint32_t>(blockDim.x)) {
    const uint32_t offset = task.index_offset + local;
    shared_cols[local] = col_idx[offset];
    shared_values[local] = values[offset];
  }
  __syncthreads();

  const int n = static_cast<int>(threadIdx.x);
  float sum = 0.0F;
  if (n < 128) {
    for (uint32_t local = 0; local < nnz; ++local) {
      sum += shared_values[local] *
             dense_b[static_cast<size_t>(shared_cols[local]) * 128U + n];
    }
    output[static_cast<size_t>(task.row_base) * 128U + n] = sum;
  }
}

__global__ void cuda_fallback_partial_kernel(const TaskDesc* tasks,
                                             int task_count,
                                             const int* col_idx,
                                             const float* values,
                                             const uint16_t* row_id_local,
                                             const float* dense_b,
                                             int n_cols,
                                             int partial_row_stride,
                                             float* partial) {
  const int task_index = blockIdx.x;
  if (task_index >= task_count) {
    return;
  }

  const TaskDesc task = tasks[task_index];
  if (task.row_span == 1U) {
    for (int n = threadIdx.x; n < n_cols; n += blockDim.x) {
      float sum = 0.0F;
      for (uint32_t local = 0; local < task.nnz_count; ++local) {
        const uint32_t offset = task.index_offset + local;
        const int col = static_cast<int>(col_idx[offset]);
        sum += values[offset] * dense_b[static_cast<size_t>(col) * n_cols + n];
      }
      partial[static_cast<size_t>(task_index) * partial_row_stride * n_cols + n] = sum;
    }
    return;
  }

  if (task.row_span <= static_cast<uint32_t>(partial_row_stride)) {
    for (uint32_t local_row = 0; local_row < task.row_span; ++local_row) {
      for (int n = threadIdx.x; n < n_cols; n += blockDim.x) {
        float sum = 0.0F;
        for (uint32_t local = 0; local < task.nnz_count; ++local) {
          const uint32_t offset = task.index_offset + local;
          if (row_id_local[task.row_id_offset + local] != local_row) {
            continue;
          }
          const int col = static_cast<int>(col_idx[offset]);
          sum += values[offset] * dense_b[static_cast<size_t>(col) * n_cols + n];
        }
        partial[(static_cast<size_t>(task_index) * partial_row_stride + local_row) * n_cols +
                n] = sum;
      }
    }
    return;
  }

  for (uint32_t local = 0; local < task.nnz_count; ++local) {
    const uint32_t offset = task.index_offset + local;
    const int local_row = static_cast<int>(row_id_local[task.row_id_offset + local]);
    const int col = static_cast<int>(col_idx[offset]);
    const float value = values[offset];
    for (int n = threadIdx.x; n < n_cols; n += blockDim.x) {
      atomicAdd(&partial[(static_cast<size_t>(task_index) * partial_row_stride + local_row) *
                             n_cols +
                         n],
                value * dense_b[static_cast<size_t>(col) * n_cols + n]);
    }
  }
}

__global__ void cuda_fallback_reduce_kernel(const TaskDesc* tasks,
                                            int task_count,
                                            const float* partial,
                                            int n_cols,
                                            int partial_row_stride,
                                            float* output) {
  const int task_index = blockIdx.x;
  if (task_index >= task_count) {
    return;
  }

  const TaskDesc task = tasks[task_index];
  const bool needs_atomic =
      (task.flags & (kTaskFlagHeavy | kTaskFlagAccumulate)) != 0U;
  for (int local_row = 0; local_row < task.row_span; ++local_row) {
    const int row = static_cast<int>(task.row_base) + local_row;
    for (int n = threadIdx.x; n < n_cols; n += blockDim.x) {
      const float value =
          partial[(static_cast<size_t>(task_index) * partial_row_stride + local_row) * n_cols +
                  n];
      float* out = &output[static_cast<size_t>(row) * n_cols + n];
      if (needs_atomic) {
        atomicAdd(out, value);
      } else {
        *out = value;
      }
    }
  }
}

__global__ void sptc_mma_ptx_tiled_kernel(const TaskDesc* tasks,
                                          const uint32_t* sp_task_ids,
                                          int sp_task_count,
                                          const half* sp_ptx_values,
                                          const uint32_t* sp_ptx_metadata,
                                          const uint32_t* sp_ptx_k_columns,
                                          const half* dense_b,
                                          int n_cols,
                                          float* output) {
  if (sp_task_count <= 0 || n_cols < 8 || blockIdx.x >= sp_task_count) {
    return;
  }
  const int n_tile_base = static_cast<int>(blockIdx.y) * 8;
  if (n_tile_base >= n_cols) {
    return;
  }

  const unsigned laneid = threadIdx.x;
  if (laneid >= 32) {
    return;
  }
  const unsigned group_id = laneid >> 2;
  const unsigned thread_in_group = laneid & 0x3U;
  const unsigned thread_in_group_x2 = thread_in_group << 1U;
  const uint32_t task_id = sp_task_ids[blockIdx.x];
  const TaskDesc task = tasks[task_id];

  const size_t a_base = static_cast<size_t>(blockIdx.x) * 128U;
  const size_t k_base = static_cast<size_t>(blockIdx.x) * 16U;
  const unsigned sparse_a_idx_0 = group_id * 8U + thread_in_group_x2;
  const unsigned sparse_a_idx_1 = sparse_a_idx_0 + 64U;

  uint32_t ra[2];
  uint32_t rb[2] = {0U, 0U};
  float rc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  ra[0] = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptx_values[a_base + sparse_a_idx_0]));
  ra[1] = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptx_values[a_base + sparse_a_idx_1]));

  const unsigned row_b0 = thread_in_group_x2;
  const unsigned row_b1 = thread_in_group_x2 + 1U;
  const unsigned row_b2 = thread_in_group_x2 + 8U;
  const unsigned row_b3 = thread_in_group_x2 + 9U;
  half* rb_half = reinterpret_cast<half*>(rb);
  rb_half[0] = __ldg(&dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b0]) * n_cols +
                              n_tile_base + group_id]);
  rb_half[1] = __ldg(&dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b1]) * n_cols +
                              n_tile_base + group_id]);
  rb_half[2] = __ldg(&dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b2]) * n_cols +
                              n_tile_base + group_id]);
  rb_half[3] = __ldg(&dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b3]) * n_cols +
                              n_tile_base + group_id]);

  const uint32_t metadata = __ldg(&sp_ptx_metadata[static_cast<size_t>(blockIdx.x) * 8U +
                                                   group_id]);
  __syncwarp();
  STCC_SPMMA16816(rc[0], rc[1], rc[2], rc[3], ra[0], ra[1], rb[0], rb[1], rc[0], rc[1],
                  rc[2], rc[3], metadata);

  const size_t c_base = static_cast<size_t>(task.row_base) * n_cols;
  atomicAdd(&output[c_base + static_cast<size_t>(group_id) * n_cols + n_tile_base +
                    thread_in_group_x2],
            rc[0]);
  atomicAdd(&output[c_base + static_cast<size_t>(group_id) * n_cols + n_tile_base +
                    thread_in_group_x2 + 1U],
            rc[1]);
  atomicAdd(&output[c_base + static_cast<size_t>(group_id + 8U) * n_cols + n_tile_base +
                    thread_in_group_x2],
            rc[2]);
  atomicAdd(&output[c_base + static_cast<size_t>(group_id + 8U) * n_cols + n_tile_base +
                    thread_in_group_x2 + 1U],
            rc[3]);
}

__global__ void sptc_mma_ptx_grouped_kernel(const TaskDesc* tasks,
                                            const uint32_t* sp_task_ids,
                                            const uint32_t* sp_group_offsets,
                                            int sp_group_count,
                                            const half* sp_ptx_values,
                                            const uint32_t* sp_ptx_metadata,
                                            const uint32_t* sp_ptx_k_columns,
                                            const half* dense_b,
                                            int n_cols,
                                            float* output) {
  if (sp_group_count <= 0 || n_cols < 8 || blockIdx.x >= sp_group_count) {
    return;
  }
  const int n_tile_base = static_cast<int>(blockIdx.y) * 8;
  if (n_tile_base >= n_cols) {
    return;
  }

  const unsigned laneid = threadIdx.x;
  if (laneid >= 32) {
    return;
  }
  const unsigned group_id = laneid >> 2;
  const unsigned thread_in_group = laneid & 0x3U;
  const unsigned thread_in_group_x2 = thread_in_group << 1U;
  const unsigned sparse_a_idx_0 = group_id * 8U + thread_in_group_x2;
  const unsigned sparse_a_idx_1 = sparse_a_idx_0 + 64U;
  const unsigned row_b0 = thread_in_group_x2;
  const unsigned row_b1 = thread_in_group_x2 + 1U;
  const unsigned row_b2 = thread_in_group_x2 + 8U;
  const unsigned row_b3 = thread_in_group_x2 + 9U;

  const uint32_t begin = sp_group_offsets[blockIdx.x];
  const uint32_t end = sp_group_offsets[blockIdx.x + 1U];
  if (begin >= end) {
    return;
  }

  float rc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  for (uint32_t sp_index = begin; sp_index < end; ++sp_index) {
    const size_t a_base = static_cast<size_t>(sp_index) * 128U;
    const size_t k_base = static_cast<size_t>(sp_index) * 16U;
    uint32_t ra[2];
    uint32_t rb[2] = {0U, 0U};
    ra[0] = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptx_values[a_base + sparse_a_idx_0]));
    ra[1] = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptx_values[a_base + sparse_a_idx_1]));

    half* rb_half = reinterpret_cast<half*>(rb);
    rb_half[0] = __ldg(&dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b0]) *
                                n_cols +
                                n_tile_base + group_id]);
    rb_half[1] = __ldg(&dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b1]) *
                                n_cols +
                                n_tile_base + group_id]);
    rb_half[2] = __ldg(&dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b2]) *
                                n_cols +
                                n_tile_base + group_id]);
    rb_half[3] = __ldg(&dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b3]) *
                                n_cols +
                                n_tile_base + group_id]);

    const uint32_t metadata =
        __ldg(&sp_ptx_metadata[static_cast<size_t>(sp_index) * 8U + group_id]);
    STCC_SPMMA16816(rc[0], rc[1], rc[2], rc[3], ra[0], ra[1], rb[0], rb[1], rc[0],
                    rc[1], rc[2], rc[3], metadata);
  }

  const TaskDesc task = tasks[sp_task_ids[begin]];
  const size_t c_base = static_cast<size_t>(task.row_base) * n_cols;
  if (group_id < task.row_span) {
    output[c_base + static_cast<size_t>(group_id) * n_cols + n_tile_base + thread_in_group_x2] +=
        rc[0];
    output[c_base + static_cast<size_t>(group_id) * n_cols + n_tile_base + thread_in_group_x2 +
           1U] += rc[1];
  }
  if (group_id + 8U < task.row_span) {
    output[c_base + static_cast<size_t>(group_id + 8U) * n_cols + n_tile_base +
           thread_in_group_x2] += rc[2];
    output[c_base + static_cast<size_t>(group_id + 8U) * n_cols + n_tile_base +
           thread_in_group_x2 + 1U] += rc[3];
  }
}

__global__ void sptc_mma_ptx_grouped_n32_kernel(const TaskDesc* tasks,
                                                const uint32_t* sp_task_ids,
                                                const uint32_t* sp_group_offsets,
                                                int sp_group_count,
                                                const half* sp_ptx_values,
                                                const uint32_t* sp_ptx_metadata,
                                                const uint32_t* sp_ptx_k_columns,
                                                const half* dense_b,
                                                int n_cols,
                                                float* output) {
  if (sp_group_count <= 0 || blockIdx.x >= sp_group_count) {
    return;
  }
  const unsigned wid = threadIdx.y;
  const unsigned laneid = threadIdx.x;

  const unsigned group_id = laneid >> 2U;
  const unsigned thread_in_group = laneid & 0x3U;
  const unsigned thread_in_group_x2 = thread_in_group << 1U;
  const unsigned thread_in_group_x4 = thread_in_group << 2U;
  const unsigned warp_offset = wid << 4U;
  const unsigned sparse_a_idx_0 = group_id * 8U + thread_in_group_x2;
  const unsigned sparse_a_idx_1 = sparse_a_idx_0 + 64U;
  const unsigned row_b0 = thread_in_group_x2;
  const unsigned row_b1 = thread_in_group_x2 + 1U;
  const unsigned row_b2 = thread_in_group_x2 + 8U;
  const unsigned row_b3 = thread_in_group_x2 + 9U;
  const unsigned dense_b_idx_base = (group_id << 1U) + warp_offset;

  const uint32_t begin = sp_group_offsets[blockIdx.x];
  const uint32_t end = sp_group_offsets[blockIdx.x + 1U];
  if (begin >= end) {
    return;
  }

  float rc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  for (uint32_t sp_index = begin; sp_index < end; ++sp_index) {
    const size_t a_base = static_cast<size_t>(sp_index) * 128U;
    const size_t k_base = static_cast<size_t>(sp_index) * 16U;
    uint32_t ra[2];
    uint32_t rb[4];
    ra[0] = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptx_values[a_base + sparse_a_idx_0]));
    ra[1] = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptx_values[a_base + sparse_a_idx_1]));

    const uint32_t loaded0 = STCC_UINT32(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b0]) * n_cols +
                dense_b_idx_base]);
    const uint32_t loaded1 = STCC_UINT32(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b1]) * n_cols +
                dense_b_idx_base]);
    const uint32_t loaded2 = STCC_UINT32(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b2]) * n_cols +
                dense_b_idx_base]);
    const uint32_t loaded3 = STCC_UINT32(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b3]) * n_cols +
                dense_b_idx_base]);
    rb[0] = (loaded0 & 0x0000ffffU) | (loaded1 << 16U);
    rb[1] = (loaded2 & 0x0000ffffU) | (loaded3 << 16U);
    rb[2] = (loaded0 >> 16U) | (loaded1 & 0xffff0000U);
    rb[3] = (loaded2 >> 16U) | (loaded3 & 0xffff0000U);

    const uint32_t metadata =
        __ldg(&sp_ptx_metadata[static_cast<size_t>(sp_index) * 8U + group_id]);
    STCC_SPMMA16816(rc[0], rc[1], rc[2], rc[3], ra[0], ra[1], rb[0], rb[1], rc[0],
                    rc[1], rc[2], rc[3], metadata);
    STCC_SPMMA16816(rc[4], rc[5], rc[6], rc[7], ra[0], ra[1], rb[2], rb[3], rc[4],
                    rc[5], rc[6], rc[7], metadata);
  }

  const TaskDesc task = tasks[sp_task_ids[begin]];
  const size_t c_base = static_cast<size_t>(task.row_base) * n_cols + warp_offset;
  const size_t out0 = c_base + static_cast<size_t>(group_id) * n_cols + thread_in_group_x4;
  const size_t out1 = out0 + 2U;
  const size_t out2 = out0 + static_cast<size_t>(n_cols) * 8U;
  const size_t out3 = out1 + static_cast<size_t>(n_cols) * 8U;
  if (task.row_span == 16U) {
    *reinterpret_cast<float2*>(output + out0) = make_float2(rc[0], rc[4]);
    *reinterpret_cast<float2*>(output + out1) = make_float2(rc[1], rc[5]);
    *reinterpret_cast<float2*>(output + out2) = make_float2(rc[2], rc[6]);
    *reinterpret_cast<float2*>(output + out3) = make_float2(rc[3], rc[7]);
    return;
  }
  if (group_id < task.row_span) {
    *reinterpret_cast<float2*>(output + out0) = make_float2(rc[0], rc[4]);
    *reinterpret_cast<float2*>(output + out1) = make_float2(rc[1], rc[5]);
  }
  if (group_id + 8U < task.row_span) {
    *reinterpret_cast<float2*>(output + out2) = make_float2(rc[2], rc[6]);
    *reinterpret_cast<float2*>(output + out3) = make_float2(rc[3], rc[7]);
  }
}

template <bool kPaddedOutput>
__global__ void sptc_mma_ptx_window_n32_kernel(int output_rows,
                                               const uint32_t* padded_tc_block_starts,
                                               const uint32_t* padded_tc_block_ends,
                                               const half* sp_ptx_values,
                                               const uint32_t* sp_ptx_metadata,
                                               const uint32_t* sp_ptx_k_columns,
                                               const half* dense_b,
                                               float* output) {
  const unsigned block_id = blockIdx.x;
  const unsigned row_base = block_id * 16U;
  if constexpr (!kPaddedOutput) {
    if (row_base >= static_cast<unsigned>(output_rows)) {
      return;
    }
  }

  const uint32_t begin = padded_tc_block_starts[block_id];
  const uint32_t end = padded_tc_block_ends[block_id];
  if (begin >= end) {
    return;
  }

  const unsigned wid = threadIdx.y;
  const unsigned laneid = threadIdx.x;
  const unsigned group_id = laneid >> 2U;
  const unsigned thread_in_group = laneid & 0x3U;
  const unsigned thread_in_group_x2 = thread_in_group << 1U;
  const unsigned thread_in_group_x4 = thread_in_group << 2U;
  const unsigned warp_offset = wid << 4U;
  const unsigned dense_b_idx_base = (group_id << 1U) + warp_offset;

  const unsigned sparse_a_idx_0 = group_id * 8U + thread_in_group_x2;
  const unsigned sparse_a_idx_1 = sparse_a_idx_0 + 64U;
  const unsigned row_b0 = thread_in_group_x2;
  const unsigned row_b1 = thread_in_group_x2 + 1U;
  const unsigned row_b2 = thread_in_group_x2 + 8U;
  const unsigned row_b3 = thread_in_group_x2 + 9U;

  float rc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  for (uint32_t sp_index = begin; sp_index < end; ++sp_index) {
    const size_t a_base = static_cast<size_t>(sp_index) * 128U;
    const size_t k_base = static_cast<size_t>(sp_index) * 16U;
    uint32_t ra[2];
    uint32_t rb[4];
    ra[0] = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptx_values[a_base + sparse_a_idx_0]));
    ra[1] = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptx_values[a_base + sparse_a_idx_1]));

    const uint32_t loaded0 = STCC_UINT32(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b0]) * 32U +
                dense_b_idx_base]);
    const uint32_t loaded1 = STCC_UINT32(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b1]) * 32U +
                dense_b_idx_base]);
    const uint32_t loaded2 = STCC_UINT32(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b2]) * 32U +
                dense_b_idx_base]);
    const uint32_t loaded3 = STCC_UINT32(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b3]) * 32U +
                dense_b_idx_base]);
    rb[0] = (loaded0 & 0x0000ffffU) | (loaded1 << 16U);
    rb[1] = (loaded2 & 0x0000ffffU) | (loaded3 << 16U);
    rb[2] = (loaded0 >> 16U) | (loaded1 & 0xffff0000U);
    rb[3] = (loaded2 >> 16U) | (loaded3 & 0xffff0000U);

    const uint32_t metadata =
        __ldg(&sp_ptx_metadata[static_cast<size_t>(sp_index) * 8U + group_id]);
    STCC_SPMMA16816(rc[0], rc[1], rc[2], rc[3], ra[0], ra[1], rb[0], rb[1], rc[0],
                    rc[1], rc[2], rc[3], metadata);
    STCC_SPMMA16816(rc[4], rc[5], rc[6], rc[7], ra[0], ra[1], rb[2], rb[3], rc[4],
                    rc[5], rc[6], rc[7], metadata);
  }

  const size_t c_base = static_cast<size_t>(row_base) * 32U + warp_offset;
  const size_t out0 = c_base + static_cast<size_t>(group_id) * 32U + thread_in_group_x4;
  const size_t out1 = out0 + 2U;
  const size_t out2 = out0 + 256U;
  const size_t out3 = out1 + 256U;
  if constexpr (kPaddedOutput) {
    *reinterpret_cast<float2*>(output + out0) = make_float2(rc[0], rc[4]);
    *reinterpret_cast<float2*>(output + out1) = make_float2(rc[1], rc[5]);
    *reinterpret_cast<float2*>(output + out2) = make_float2(rc[2], rc[6]);
    *reinterpret_cast<float2*>(output + out3) = make_float2(rc[3], rc[7]);
    return;
  } else if (row_base + 16U <= static_cast<unsigned>(output_rows)) {
    *reinterpret_cast<float2*>(output + out0) = make_float2(rc[0], rc[4]);
    *reinterpret_cast<float2*>(output + out1) = make_float2(rc[1], rc[5]);
    *reinterpret_cast<float2*>(output + out2) = make_float2(rc[2], rc[6]);
    *reinterpret_cast<float2*>(output + out3) = make_float2(rc[3], rc[7]);
    return;
  }
  if (row_base + group_id < static_cast<unsigned>(output_rows)) {
    *reinterpret_cast<float2*>(output + out0) = make_float2(rc[0], rc[4]);
    *reinterpret_cast<float2*>(output + out1) = make_float2(rc[1], rc[5]);
  }
  if (row_base + group_id + 8U < static_cast<unsigned>(output_rows)) {
    *reinterpret_cast<float2*>(output + out2) = make_float2(rc[2], rc[6]);
    *reinterpret_cast<float2*>(output + out3) = make_float2(rc[3], rc[7]);
  }
}

__global__ void sptc_mma_ptx_window_n32_padded_kernel(
    const uint32_t* padded_tc_block_ranges,
    const half* sp_ptx_values,
    const uint32_t* sp_ptx_metadata,
    const uint32_t* sp_ptx_k_columns,
    const half* dense_b,
    float* output) {
  const unsigned block_id = blockIdx.x;
  const unsigned row_base = block_id * 16U;
  const uint32_t begin = padded_tc_block_ranges[static_cast<size_t>(block_id) * 2U];
  const uint32_t end = padded_tc_block_ranges[static_cast<size_t>(block_id) * 2U + 1U];
  if (begin >= end) {
    return;
  }

  const unsigned wid = threadIdx.y;
  const unsigned laneid = threadIdx.x;
  const unsigned group_id = laneid >> 2U;
  const unsigned thread_in_group = laneid & 0x3U;
  const unsigned thread_in_group_x2 = thread_in_group << 1U;
  const unsigned thread_in_group_x4 = thread_in_group << 2U;
  const unsigned warp_offset = wid << 4U;
  const unsigned dense_b_idx_base = (group_id << 1U) + warp_offset;

  const unsigned sparse_a_idx_0 = group_id * 8U + thread_in_group_x2;
  const unsigned sparse_a_idx_1 = sparse_a_idx_0 + 64U;
  const unsigned row_b0 = thread_in_group_x2;
  const unsigned row_b1 = thread_in_group_x2 + 1U;
  const unsigned row_b2 = thread_in_group_x2 + 8U;
  const unsigned row_b3 = thread_in_group_x2 + 9U;

  float rc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  for (uint32_t sp_index = begin; sp_index < end; ++sp_index) {
    const size_t a_base = static_cast<size_t>(sp_index) * 128U;
    const size_t k_base = static_cast<size_t>(sp_index) * 16U;
    uint32_t ra[2];
    uint32_t rb[4];
    ra[0] = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptx_values[a_base + sparse_a_idx_0]));
    ra[1] = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptx_values[a_base + sparse_a_idx_1]));

    const uint32_t loaded0 = STCC_UINT32(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b0]) * 32U +
                dense_b_idx_base]);
    const uint32_t loaded1 = STCC_UINT32(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b1]) * 32U +
                dense_b_idx_base]);
    const uint32_t loaded2 = STCC_UINT32(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b2]) * 32U +
                dense_b_idx_base]);
    const uint32_t loaded3 = STCC_UINT32(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b3]) * 32U +
                dense_b_idx_base]);
    rb[0] = (loaded0 & 0x0000ffffU) | (loaded1 << 16U);
    rb[1] = (loaded2 & 0x0000ffffU) | (loaded3 << 16U);
    rb[2] = (loaded0 >> 16U) | (loaded1 & 0xffff0000U);
    rb[3] = (loaded2 >> 16U) | (loaded3 & 0xffff0000U);

    const uint32_t metadata =
        __ldg(&sp_ptx_metadata[static_cast<size_t>(sp_index) * 8U + group_id]);
    STCC_SPMMA16816(rc[0], rc[1], rc[2], rc[3], ra[0], ra[1], rb[0], rb[1], rc[0],
                    rc[1], rc[2], rc[3], metadata);
    STCC_SPMMA16816(rc[4], rc[5], rc[6], rc[7], ra[0], ra[1], rb[2], rb[3], rc[4],
                    rc[5], rc[6], rc[7], metadata);
  }

  const size_t c_base = static_cast<size_t>(row_base) * 32U + warp_offset;
  const size_t out0 = c_base + static_cast<size_t>(group_id) * 32U + thread_in_group_x4;
  const size_t out2 = out0 + 256U;
  *reinterpret_cast<float4*>(output + out0) = make_float4(rc[0], rc[4], rc[1], rc[5]);
  *reinterpret_cast<float4*>(output + out2) = make_float4(rc[2], rc[6], rc[3], rc[7]);
}

__global__ void sptc_mma_ptx_window_n32_padded_packed16_kernel(
    const uint32_t* padded_tc_block_ranges,
    const half* sp_ptx_values,
    const uint32_t* sp_ptx_metadata,
    const uint32_t* sp_ptx_k_columns_packed16,
    const half* dense_b,
    float* output) {
  const unsigned block_id = blockIdx.x;
  const unsigned row_base = block_id * 16U;
  const uint32_t begin = padded_tc_block_ranges[static_cast<size_t>(block_id) * 2U];
  const uint32_t end = padded_tc_block_ranges[static_cast<size_t>(block_id) * 2U + 1U];
  if (begin >= end) {
    return;
  }

  const unsigned wid = threadIdx.y;
  const unsigned laneid = threadIdx.x;
  const unsigned group_id = laneid >> 2U;
  const unsigned thread_in_group = laneid & 0x3U;
  const unsigned thread_in_group_x2 = thread_in_group << 1U;
  const unsigned thread_in_group_x4 = thread_in_group << 2U;
  const unsigned warp_offset = wid << 4U;
  const unsigned dense_b_idx_base = (group_id << 1U) + warp_offset;

  const unsigned sparse_a_idx_0 = group_id * 8U + thread_in_group_x2;
  const unsigned sparse_a_idx_1 = sparse_a_idx_0 + 64U;

  float rc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  for (uint32_t sp_index = begin; sp_index < end; ++sp_index) {
    const size_t a_base = static_cast<size_t>(sp_index) * 128U;
    const size_t k_base = static_cast<size_t>(sp_index) * 8U;
    uint32_t ra[2];
    uint32_t rb[4];
    ra[0] = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptx_values[a_base + sparse_a_idx_0]));
    ra[1] = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptx_values[a_base + sparse_a_idx_1]));

    const uint32_t packed01 = __ldg(&sp_ptx_k_columns_packed16[k_base + thread_in_group]);
    const uint32_t packed23 = __ldg(&sp_ptx_k_columns_packed16[k_base + 4U + thread_in_group]);
    const uint32_t col0 = packed01 & 0xffffU;
    const uint32_t col1 = packed01 >> 16U;
    const uint32_t col2 = packed23 & 0xffffU;
    const uint32_t col3 = packed23 >> 16U;
    const uint32_t loaded0 =
        STCC_UINT32(dense_b[static_cast<size_t>(col0) * 32U + dense_b_idx_base]);
    const uint32_t loaded1 =
        STCC_UINT32(dense_b[static_cast<size_t>(col1) * 32U + dense_b_idx_base]);
    const uint32_t loaded2 =
        STCC_UINT32(dense_b[static_cast<size_t>(col2) * 32U + dense_b_idx_base]);
    const uint32_t loaded3 =
        STCC_UINT32(dense_b[static_cast<size_t>(col3) * 32U + dense_b_idx_base]);
    rb[0] = (loaded0 & 0x0000ffffU) | (loaded1 << 16U);
    rb[1] = (loaded2 & 0x0000ffffU) | (loaded3 << 16U);
    rb[2] = (loaded0 >> 16U) | (loaded1 & 0xffff0000U);
    rb[3] = (loaded2 >> 16U) | (loaded3 & 0xffff0000U);

    const uint32_t metadata =
        __ldg(&sp_ptx_metadata[static_cast<size_t>(sp_index) * 8U + group_id]);
    STCC_SPMMA16816(rc[0], rc[1], rc[2], rc[3], ra[0], ra[1], rb[0], rb[1], rc[0],
                    rc[1], rc[2], rc[3], metadata);
    STCC_SPMMA16816(rc[4], rc[5], rc[6], rc[7], ra[0], ra[1], rb[2], rb[3], rc[4],
                    rc[5], rc[6], rc[7], metadata);
  }

  const size_t c_base = static_cast<size_t>(row_base) * 32U + warp_offset;
  const size_t out0 = c_base + static_cast<size_t>(group_id) * 32U + thread_in_group_x4;
  const size_t out2 = out0 + 256U;
  *reinterpret_cast<float4*>(output + out0) = make_float4(rc[0], rc[4], rc[1], rc[5]);
  *reinterpret_cast<float4*>(output + out2) = make_float4(rc[2], rc[6], rc[3], rc[7]);
}

__global__ void sptc_mma_ptx_grouped_n32_full_kernel(const TaskDesc* tasks,
                                                     const uint32_t* sp_task_ids,
                                                     const uint32_t* sp_group_offsets,
                                                     int sp_group_count,
                                                     const half* sp_ptx_values,
                                                     const uint32_t* sp_ptx_metadata,
                                                     const uint32_t* sp_ptx_k_columns,
                                                     const half* dense_b,
                                                     int n_cols,
                                                     float* output) {
  if (sp_group_count <= 0 || blockIdx.x >= sp_group_count || n_cols != 32) {
    return;
  }
  const unsigned wid = threadIdx.y;
  const unsigned laneid = threadIdx.x;
  const unsigned group_id = laneid >> 2U;
  const unsigned thread_in_group = laneid & 0x3U;
  const unsigned thread_in_group_x2 = thread_in_group << 1U;
  const unsigned thread_in_group_x4 = thread_in_group << 2U;
  const unsigned warp_offset = wid << 4U;
  const unsigned sparse_a_idx_0 = group_id * 8U + thread_in_group_x2;
  const unsigned sparse_a_idx_1 = sparse_a_idx_0 + 64U;
  const unsigned row_b0 = thread_in_group_x2;
  const unsigned row_b1 = thread_in_group_x2 + 1U;
  const unsigned row_b2 = thread_in_group_x2 + 8U;
  const unsigned row_b3 = thread_in_group_x2 + 9U;
  const unsigned dense_b_idx_base = (group_id << 1U) + warp_offset;
  const uint32_t begin = sp_group_offsets[blockIdx.x];
  const uint32_t end = sp_group_offsets[blockIdx.x + 1U];
  if (begin >= end) {
    return;
  }
  float rc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  for (uint32_t sp_index = begin; sp_index < end; ++sp_index) {
    const size_t a_base = static_cast<size_t>(sp_index) * 128U;
    const size_t k_base = static_cast<size_t>(sp_index) * 16U;
    uint32_t ra[2];
    uint32_t rb[4];
    ra[0] = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptx_values[a_base + sparse_a_idx_0]));
    ra[1] = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptx_values[a_base + sparse_a_idx_1]));
    const uint32_t loaded0 = STCC_UINT32(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b0]) * 32U +
                dense_b_idx_base]);
    const uint32_t loaded1 = STCC_UINT32(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b1]) * 32U +
                dense_b_idx_base]);
    const uint32_t loaded2 = STCC_UINT32(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b2]) * 32U +
                dense_b_idx_base]);
    const uint32_t loaded3 = STCC_UINT32(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b3]) * 32U +
                dense_b_idx_base]);
    rb[0] = (loaded0 & 0x0000ffffU) | (loaded1 << 16U);
    rb[1] = (loaded2 & 0x0000ffffU) | (loaded3 << 16U);
    rb[2] = (loaded0 >> 16U) | (loaded1 & 0xffff0000U);
    rb[3] = (loaded2 >> 16U) | (loaded3 & 0xffff0000U);
    const uint32_t metadata =
        __ldg(&sp_ptx_metadata[static_cast<size_t>(sp_index) * 8U + group_id]);
    STCC_SPMMA16816(rc[0], rc[1], rc[2], rc[3], ra[0], ra[1], rb[0], rb[1], rc[0],
                    rc[1], rc[2], rc[3], metadata);
    STCC_SPMMA16816(rc[4], rc[5], rc[6], rc[7], ra[0], ra[1], rb[2], rb[3], rc[4],
                    rc[5], rc[6], rc[7], metadata);
  }
  const TaskDesc task = tasks[sp_task_ids[begin]];
  const size_t c_base = static_cast<size_t>(task.row_base) * 32U + warp_offset;
  const size_t out0 = c_base + static_cast<size_t>(group_id) * 32U + thread_in_group_x4;
  const size_t out1 = out0 + 2U;
  const size_t out2 = out0 + 256U;
  const size_t out3 = out1 + 256U;
  *reinterpret_cast<float2*>(output + out0) = make_float2(rc[0], rc[4]);
  *reinterpret_cast<float2*>(output + out1) = make_float2(rc[1], rc[5]);
  *reinterpret_cast<float2*>(output + out2) = make_float2(rc[2], rc[6]);
  *reinterpret_cast<float2*>(output + out3) = make_float2(rc[3], rc[7]);
}

__global__ void sptc_mma_ptx_grouped_n128_kernel(const TaskDesc* tasks,
                                                 const uint32_t* sp_task_ids,
                                                 const uint32_t* sp_group_offsets,
                                                 int sp_group_count,
                                                 const half* sp_ptx_values,
                                                 const uint32_t* sp_ptx_metadata,
                                                 const uint32_t* sp_ptx_k_columns,
                                                 const half* dense_b,
                                                 int n_cols,
                                                 float* output) {
  if (sp_group_count <= 0 || blockIdx.x >= sp_group_count || n_cols <= 0) {
    return;
  }
  const unsigned wid = threadIdx.y;
  const unsigned laneid = threadIdx.x;
  if (laneid >= 32 || (wid << 5U) >= static_cast<unsigned>(n_cols)) {
    return;
  }

  const unsigned group_id = laneid >> 2U;
  const unsigned thread_in_group = laneid & 0x3U;
  const unsigned thread_in_group_x2 = thread_in_group << 1U;
  const unsigned warp_offset = wid << 5U;
  const unsigned sparse_a_idx_0 = group_id * 8U + thread_in_group_x2;
  const unsigned sparse_a_idx_1 = sparse_a_idx_0 + 64U;
  const unsigned row_b0 = thread_in_group_x2;
  const unsigned row_b1 = thread_in_group_x2 + 1U;
  const unsigned row_b2 = thread_in_group_x2 + 8U;
  const unsigned row_b3 = thread_in_group_x2 + 9U;
  const unsigned dense_b_idx_base = (group_id << 2U) + warp_offset;

  const uint32_t begin = sp_group_offsets[blockIdx.x];
  const uint32_t end = sp_group_offsets[blockIdx.x + 1U];

  float rc[16] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F,
                  0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  for (uint32_t sp_index = begin; sp_index < end; ++sp_index) {
    const size_t a_base = static_cast<size_t>(sp_index) * 128U;
    const size_t k_base = static_cast<size_t>(sp_index) * 16U;
    uint32_t ra[2];
    uint32_t rb[8];
    ra[0] = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptx_values[a_base + sparse_a_idx_0]));
    ra[1] = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptx_values[a_base + sparse_a_idx_1]));

    const uint64_t loaded0 = STCC_UINT64(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b0]) * n_cols +
                dense_b_idx_base]);
    const uint64_t loaded1 = STCC_UINT64(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b1]) * n_cols +
                dense_b_idx_base]);
    const uint64_t loaded2 = STCC_UINT64(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b2]) * n_cols +
                dense_b_idx_base]);
    const uint64_t loaded3 = STCC_UINT64(
        dense_b[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b3]) * n_cols +
                dense_b_idx_base]);
    const half* t0 = reinterpret_cast<const half*>(&loaded0);
    const half* t1 = reinterpret_cast<const half*>(&loaded1);
    const half* t2 = reinterpret_cast<const half*>(&loaded2);
    const half* t3 = reinterpret_cast<const half*>(&loaded3);
    half* rb_half = reinterpret_cast<half*>(rb);
    rb_half[0] = t0[0];
    rb_half[1] = t1[0];
    rb_half[2] = t2[0];
    rb_half[3] = t3[0];
    rb_half[4] = t0[1];
    rb_half[5] = t1[1];
    rb_half[6] = t2[1];
    rb_half[7] = t3[1];
    rb_half[8] = t0[2];
    rb_half[9] = t1[2];
    rb_half[10] = t2[2];
    rb_half[11] = t3[2];
    rb_half[12] = t0[3];
    rb_half[13] = t1[3];
    rb_half[14] = t2[3];
    rb_half[15] = t3[3];

    const uint32_t metadata =
        __ldg(&sp_ptx_metadata[static_cast<size_t>(sp_index) * 8U + group_id]);
    STCC_SPMMA16816(rc[0], rc[1], rc[2], rc[3], ra[0], ra[1], rb[0], rb[1], rc[0],
                    rc[1], rc[2], rc[3], metadata);
    STCC_SPMMA16816(rc[4], rc[5], rc[6], rc[7], ra[0], ra[1], rb[2], rb[3], rc[4],
                    rc[5], rc[6], rc[7], metadata);
    STCC_SPMMA16816(rc[8], rc[9], rc[10], rc[11], ra[0], ra[1], rb[4], rb[5], rc[8],
                    rc[9], rc[10], rc[11], metadata);
    STCC_SPMMA16816(rc[12], rc[13], rc[14], rc[15], ra[0], ra[1], rb[6], rb[7],
                    rc[12], rc[13], rc[14], rc[15], metadata);
  }

  const TaskDesc task = tasks[sp_task_ids[begin]];
  const size_t c_base = static_cast<size_t>(task.row_base) * n_cols + warp_offset;
  const size_t out0 =
      c_base + static_cast<size_t>(group_id) * n_cols + static_cast<size_t>(thread_in_group) * 8U;
  const size_t out1 = out0 + 4U;
  const size_t out2 = out0 + static_cast<size_t>(n_cols) * 8U;
  const size_t out3 = out1 + static_cast<size_t>(n_cols) * 8U;
  if (group_id < task.row_span) {
    *reinterpret_cast<float4*>(output + out0) = make_float4(rc[0], rc[4], rc[8], rc[12]);
    *reinterpret_cast<float4*>(output + out1) = make_float4(rc[1], rc[5], rc[9], rc[13]);
  }
  if (group_id + 8U < task.row_span) {
    *reinterpret_cast<float4*>(output + out2) = make_float4(rc[2], rc[6], rc[10], rc[14]);
    *reinterpret_cast<float4*>(output + out3) = make_float4(rc[3], rc[7], rc[11], rc[15]);
  }
}

template <bool kPackedColumns, bool kHasResidual, bool kContiguousWindows = false>
__global__ void hybrid_fused_window_n32_kernel(
    const HybridWindowDesc* windows, int window_count,
    const uint32_t* block_ranges, int output_rows,
    const uint32_t* sp_task_ids, const half* sp_ptx_values,
    const uint32_t* sp_ptx_metadata, const uint32_t* sp_ptx_k_columns,
    const half* dense_b_half, const int* residual_columns,
    const float* residual_values, const uint32_t* residual_row_offsets,
    const float* dense_b_float, float* output) {
  if (blockIdx.x >= static_cast<unsigned>(window_count)) {
    return;
  }
  uint32_t row_base;
  uint32_t sp_begin;
  uint32_t sp_end;
  uint32_t residual_row_offsets_base;
  uint16_t row_span;
  uint16_t has_residual;
  if constexpr (kContiguousWindows) {
    row_base = blockIdx.x * 16U;
    sp_begin = block_ranges[static_cast<size_t>(blockIdx.x) * 2U];
    sp_end = block_ranges[static_cast<size_t>(blockIdx.x) * 2U + 1U];
    residual_row_offsets_base = blockIdx.x * 17U;
    row_span = static_cast<uint16_t>(
        min(16, output_rows - static_cast<int>(row_base)));
    has_residual =
        residual_row_offsets[residual_row_offsets_base] !=
                residual_row_offsets[residual_row_offsets_base + 16U]
            ? 1U
            : 0U;
  } else {
    const HybridWindowDesc window = windows[blockIdx.x];
    row_base = window.row_base;
    sp_begin = window.sp_begin;
    sp_end = window.sp_end;
    residual_row_offsets_base = window.residual_row_offsets_base;
    row_span = window.row_span;
    has_residual = window.reserved;
  }
  const unsigned wid = threadIdx.y;
  const unsigned laneid = threadIdx.x;
  const unsigned group_id = laneid >> 2U;
  const unsigned thread_in_group = laneid & 0x3U;
  const unsigned thread_in_group_x2 = thread_in_group << 1U;
  const unsigned thread_in_group_x4 = thread_in_group << 2U;
  const unsigned warp_offset = wid << 4U;
  const unsigned sparse_a_idx_0 = group_id * 8U + thread_in_group_x2;
  const unsigned sparse_a_idx_1 = sparse_a_idx_0 + 64U;
  const unsigned row_b0 = thread_in_group_x2;
  const unsigned row_b1 = thread_in_group_x2 + 1U;
  const unsigned row_b2 = thread_in_group_x2 + 8U;
  const unsigned row_b3 = thread_in_group_x2 + 9U;
  const unsigned dense_b_idx_base = (group_id << 1U) + warp_offset;

  float rc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  for (uint32_t sp_index = sp_begin; sp_index < sp_end;
       ++sp_index) {
    const size_t a_base = static_cast<size_t>(sp_index) * 128U;
    const size_t k_base = static_cast<size_t>(sp_index) *
                          (kPackedColumns ? 8U : 16U);
    uint32_t ra[2];
    uint32_t rb[4];
    ra[0] = __ldg(reinterpret_cast<const uint32_t*>(
        &sp_ptx_values[a_base + sparse_a_idx_0]));
    ra[1] = __ldg(reinterpret_cast<const uint32_t*>(
        &sp_ptx_values[a_base + sparse_a_idx_1]));
    uint32_t loaded0;
    uint32_t loaded1;
    uint32_t loaded2;
    uint32_t loaded3;
    if constexpr (kPackedColumns) {
      const uint32_t packed01 =
          __ldg(&sp_ptx_k_columns[k_base + thread_in_group]);
      const uint32_t packed23 =
          __ldg(&sp_ptx_k_columns[k_base + 4U + thread_in_group]);
      loaded0 = STCC_UINT32(
          dense_b_half[static_cast<size_t>(packed01 & 0xffffU) * 32U +
                       dense_b_idx_base]);
      loaded1 = STCC_UINT32(
          dense_b_half[static_cast<size_t>(packed01 >> 16U) * 32U +
                       dense_b_idx_base]);
      loaded2 = STCC_UINT32(
          dense_b_half[static_cast<size_t>(packed23 & 0xffffU) * 32U +
                       dense_b_idx_base]);
      loaded3 = STCC_UINT32(
          dense_b_half[static_cast<size_t>(packed23 >> 16U) * 32U +
                       dense_b_idx_base]);
    } else {
      loaded0 = STCC_UINT32(
          dense_b_half[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b0]) * 32U +
                       dense_b_idx_base]);
      loaded1 = STCC_UINT32(
          dense_b_half[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b1]) * 32U +
                       dense_b_idx_base]);
      loaded2 = STCC_UINT32(
          dense_b_half[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b2]) * 32U +
                       dense_b_idx_base]);
      loaded3 = STCC_UINT32(
          dense_b_half[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b3]) * 32U +
                       dense_b_idx_base]);
    }
    rb[0] = (loaded0 & 0x0000ffffU) | (loaded1 << 16U);
    rb[1] = (loaded2 & 0x0000ffffU) | (loaded3 << 16U);
    rb[2] = (loaded0 >> 16U) | (loaded1 & 0xffff0000U);
    rb[3] = (loaded2 >> 16U) | (loaded3 & 0xffff0000U);
    const uint32_t metadata =
        __ldg(&sp_ptx_metadata[static_cast<size_t>(sp_index) * 8U + group_id]);
    STCC_SPMMA16816(rc[0], rc[1], rc[2], rc[3], ra[0], ra[1], rb[0], rb[1],
                    rc[0], rc[1], rc[2], rc[3], metadata);
    STCC_SPMMA16816(rc[4], rc[5], rc[6], rc[7], ra[0], ra[1], rb[2], rb[3],
                    rc[4], rc[5], rc[6], rc[7], metadata);
  }

  if constexpr (kHasResidual) {
    if (has_residual != 0U) {
      const unsigned feature_base = warp_offset + thread_in_group_x4;
      if (group_id < row_span) {
        const uint32_t offsets = residual_row_offsets_base + group_id;
        for (uint32_t entry = residual_row_offsets[offsets];
             entry < residual_row_offsets[offsets + 1U]; ++entry) {
          const int col = residual_columns[entry];
          const float value = residual_values[entry];
          const float4 dense = *reinterpret_cast<const float4*>(
              dense_b_float + static_cast<size_t>(col) * 32U + feature_base);
          rc[0] += value * dense.x;
          rc[4] += value * dense.y;
          rc[1] += value * dense.z;
          rc[5] += value * dense.w;
        }
      }
      if (group_id + 8U < row_span) {
        const uint32_t offsets = residual_row_offsets_base + group_id + 8U;
        for (uint32_t entry = residual_row_offsets[offsets];
             entry < residual_row_offsets[offsets + 1U]; ++entry) {
          const int col = residual_columns[entry];
          const float value = residual_values[entry];
          const float4 dense = *reinterpret_cast<const float4*>(
              dense_b_float + static_cast<size_t>(col) * 32U + feature_base);
          rc[2] += value * dense.x;
          rc[6] += value * dense.y;
          rc[3] += value * dense.z;
          rc[7] += value * dense.w;
        }
      }
    }
  }

  const size_t c_base = static_cast<size_t>(row_base) * 32U + warp_offset;
  const size_t out0 = c_base + static_cast<size_t>(group_id) * 32U +
                      thread_in_group_x4;
  const size_t out1 = out0 + 2U;
  const size_t out2 = out0 + 256U;
  const size_t out3 = out1 + 256U;
  if (row_span == 16U) {
    *reinterpret_cast<float4*>(output + out0) =
        make_float4(rc[0], rc[4], rc[1], rc[5]);
    *reinterpret_cast<float4*>(output + out2) =
        make_float4(rc[2], rc[6], rc[3], rc[7]);
    return;
  }
  if (group_id < row_span) {
    *reinterpret_cast<float2*>(output + out0) = make_float2(rc[0], rc[4]);
    *reinterpret_cast<float2*>(output + out1) = make_float2(rc[1], rc[5]);
  }
  if (group_id + 8U < row_span) {
    *reinterpret_cast<float2*>(output + out2) = make_float2(rc[2], rc[6]);
    *reinterpret_cast<float2*>(output + out3) = make_float2(rc[3], rc[7]);
  }
}

template <bool kHasResidual>
__global__ void hybrid_fused_window_n128_kernel(
    const HybridWindowDesc* windows, int window_count,
    const uint32_t* sp_task_ids, const half* sp_ptx_values,
    const uint32_t* sp_ptx_metadata, const uint32_t* sp_ptx_k_columns,
    const half* dense_b_half, const int* residual_columns,
    const float* residual_values, const uint32_t* residual_row_offsets,
    const float* dense_b_float, float* output) {
  if (blockIdx.x >= static_cast<unsigned>(window_count)) {
    return;
  }
  const HybridWindowDesc window = windows[blockIdx.x];
  const unsigned wid = threadIdx.y;
  const unsigned laneid = threadIdx.x;
  const unsigned group_id = laneid >> 2U;
  const unsigned thread_in_group = laneid & 0x3U;
  const unsigned thread_in_group_x2 = thread_in_group << 1U;
  const unsigned warp_offset = wid << 5U;
  const unsigned sparse_a_idx_0 = group_id * 8U + thread_in_group_x2;
  const unsigned sparse_a_idx_1 = sparse_a_idx_0 + 64U;
  const unsigned row_b0 = thread_in_group_x2;
  const unsigned row_b1 = thread_in_group_x2 + 1U;
  const unsigned row_b2 = thread_in_group_x2 + 8U;
  const unsigned row_b3 = thread_in_group_x2 + 9U;
  const unsigned dense_b_idx_base = (group_id << 2U) + warp_offset;

  float rc[16] = {};
  for (uint32_t sp_index = window.sp_begin; sp_index < window.sp_end;
       ++sp_index) {
    const size_t a_base = static_cast<size_t>(sp_index) * 128U;
    const size_t k_base = static_cast<size_t>(sp_index) * 16U;
    uint32_t ra[2];
    uint32_t rb[8];
    ra[0] = __ldg(reinterpret_cast<const uint32_t*>(
        &sp_ptx_values[a_base + sparse_a_idx_0]));
    ra[1] = __ldg(reinterpret_cast<const uint32_t*>(
        &sp_ptx_values[a_base + sparse_a_idx_1]));
    const uint64_t loaded0 = STCC_UINT64(
        dense_b_half[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b0]) * 128U +
                     dense_b_idx_base]);
    const uint64_t loaded1 = STCC_UINT64(
        dense_b_half[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b1]) * 128U +
                     dense_b_idx_base]);
    const uint64_t loaded2 = STCC_UINT64(
        dense_b_half[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b2]) * 128U +
                     dense_b_idx_base]);
    const uint64_t loaded3 = STCC_UINT64(
        dense_b_half[static_cast<size_t>(sp_ptx_k_columns[k_base + row_b3]) * 128U +
                     dense_b_idx_base]);
    const half* t0 = reinterpret_cast<const half*>(&loaded0);
    const half* t1 = reinterpret_cast<const half*>(&loaded1);
    const half* t2 = reinterpret_cast<const half*>(&loaded2);
    const half* t3 = reinterpret_cast<const half*>(&loaded3);
    half* rb_half = reinterpret_cast<half*>(rb);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      rb_half[i * 4] = t0[i];
      rb_half[i * 4 + 1] = t1[i];
      rb_half[i * 4 + 2] = t2[i];
      rb_half[i * 4 + 3] = t3[i];
    }
    const uint32_t metadata =
        __ldg(&sp_ptx_metadata[static_cast<size_t>(sp_index) * 8U + group_id]);
    STCC_SPMMA16816(rc[0], rc[1], rc[2], rc[3], ra[0], ra[1], rb[0], rb[1],
                    rc[0], rc[1], rc[2], rc[3], metadata);
    STCC_SPMMA16816(rc[4], rc[5], rc[6], rc[7], ra[0], ra[1], rb[2], rb[3],
                    rc[4], rc[5], rc[6], rc[7], metadata);
    STCC_SPMMA16816(rc[8], rc[9], rc[10], rc[11], ra[0], ra[1], rb[4], rb[5],
                    rc[8], rc[9], rc[10], rc[11], metadata);
    STCC_SPMMA16816(rc[12], rc[13], rc[14], rc[15], ra[0], ra[1], rb[6], rb[7],
                    rc[12], rc[13], rc[14], rc[15], metadata);
  }

  if constexpr (kHasResidual) {
    const unsigned feature_base = warp_offset + thread_in_group * 8U;
    if (group_id < window.row_span) {
      const uint32_t offsets = window.residual_row_offsets_base + group_id;
      for (uint32_t entry = residual_row_offsets[offsets];
           entry < residual_row_offsets[offsets + 1U]; ++entry) {
        const int col = residual_columns[entry];
        const float value = residual_values[entry];
        const float4 dense0 = *reinterpret_cast<const float4*>(
            dense_b_float + static_cast<size_t>(col) * 128U + feature_base);
        const float4 dense1 = *reinterpret_cast<const float4*>(
            dense_b_float + static_cast<size_t>(col) * 128U + feature_base + 4U);
        rc[0] += value * dense0.x;
        rc[4] += value * dense0.y;
        rc[8] += value * dense0.z;
        rc[12] += value * dense0.w;
        rc[1] += value * dense1.x;
        rc[5] += value * dense1.y;
        rc[9] += value * dense1.z;
        rc[13] += value * dense1.w;
      }
    }
    if (group_id + 8U < window.row_span) {
      const uint32_t offsets = window.residual_row_offsets_base + group_id + 8U;
      for (uint32_t entry = residual_row_offsets[offsets];
           entry < residual_row_offsets[offsets + 1U]; ++entry) {
        const int col = residual_columns[entry];
        const float value = residual_values[entry];
        const float4 dense0 = *reinterpret_cast<const float4*>(
            dense_b_float + static_cast<size_t>(col) * 128U + feature_base);
        const float4 dense1 = *reinterpret_cast<const float4*>(
            dense_b_float + static_cast<size_t>(col) * 128U + feature_base + 4U);
        rc[2] += value * dense0.x;
        rc[6] += value * dense0.y;
        rc[10] += value * dense0.z;
        rc[14] += value * dense0.w;
        rc[3] += value * dense1.x;
        rc[7] += value * dense1.y;
        rc[11] += value * dense1.z;
        rc[15] += value * dense1.w;
      }
    }
  }

  const size_t c_base = static_cast<size_t>(window.row_base) * 128U + warp_offset;
  const size_t out0 = c_base + static_cast<size_t>(group_id) * 128U +
                      static_cast<size_t>(thread_in_group) * 8U;
  const size_t out1 = out0 + 4U;
  const size_t out2 = out0 + 1024U;
  const size_t out3 = out1 + 1024U;
  if (group_id < window.row_span) {
    *reinterpret_cast<float4*>(output + out0) =
        make_float4(rc[0], rc[4], rc[8], rc[12]);
    *reinterpret_cast<float4*>(output + out1) =
        make_float4(rc[1], rc[5], rc[9], rc[13]);
  }
  if (group_id + 8U < window.row_span) {
    *reinterpret_cast<float4*>(output + out2) =
        make_float4(rc[2], rc[6], rc[10], rc[14]);
    *reinterpret_cast<float4*>(output + out3) =
        make_float4(rc[3], rc[7], rc[11], rc[15]);
  }
}

__global__ void hybrid_residual_epilogue_n32_kernel(
    const HybridWindowDesc* windows, int window_count,
    const uint32_t* padded_tc_block_ranges,
    const int* residual_columns, const float* residual_values,
    const uint32_t* residual_row_offsets, const float* dense_b,
    float* output) {
  if (blockIdx.x >= static_cast<unsigned>(window_count)) return;
  const HybridWindowDesc window = windows[blockIdx.x];
  const unsigned col = threadIdx.x;
  const unsigned row = threadIdx.y;
  if (col >= 32U || row >= window.row_span) return;
  float sum = 0.0F;
  const uint32_t offset = window.residual_row_offsets_base + row;
  for (uint32_t entry = residual_row_offsets[offset];
       entry < residual_row_offsets[offset + 1U]; ++entry) {
    sum += residual_values[entry] *
           dense_b[static_cast<size_t>(residual_columns[entry]) * 32U + col];
  }
  const size_t output_index =
      static_cast<size_t>(window.row_base + row) * 32U + col;
  const size_t block_id = static_cast<size_t>(window.row_base) / 16U;
  if (padded_tc_block_ranges[block_id * 2U] ==
      padded_tc_block_ranges[block_id * 2U + 1U]) {
    output[output_index] = sum;
  } else {
    output[output_index] += sum;
  }
}

__global__ void hybrid_residual_epilogue_n128_kernel(
    const HybridWindowDesc* windows, int window_count,
    const int* residual_columns, const float* residual_values,
    const uint32_t* residual_row_offsets, const float* dense_b,
    float* output) {
  if (blockIdx.x >= static_cast<unsigned>(window_count)) return;
  const HybridWindowDesc window = windows[blockIdx.x];
  const unsigned col4 = threadIdx.x;
  const unsigned row = threadIdx.y;
  if (col4 >= 32U || row >= window.row_span) return;
  float4 sum = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  const uint32_t offset = window.residual_row_offsets_base + row;
  for (uint32_t entry = residual_row_offsets[offset];
       entry < residual_row_offsets[offset + 1U]; ++entry) {
    const int col = residual_columns[entry];
    const float value = residual_values[entry];
    const float4 dense = reinterpret_cast<const float4*>(
        dense_b + static_cast<size_t>(col) * 128U)[col4];
    sum.x += value * dense.x;
    sum.y += value * dense.y;
    sum.z += value * dense.z;
    sum.w += value * dense.w;
  }
  float4* out = reinterpret_cast<float4*>(
      output + static_cast<size_t>(window.row_base + row) * 128U);
  const float4 prior = out[col4];
  out[col4] = make_float4(prior.x + sum.x, prior.y + sum.y,
                         prior.z + sum.z, prior.w + sum.w);
}

__global__ void scale_output_kernel(float* output, size_t count, float scale) {
  const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    output[index] *= scale;
  }
}

template <typename ColumnT>
__device__ __forceinline__ uint32_t load_tf32_column(const ColumnT* columns,
                                                     size_t index) {
  return static_cast<uint32_t>(__ldg(&columns[index]));
}

template <bool kPackedDenseB>
__device__ __forceinline__ float4 load_tf32_dense_b_fragment(const float* dense_b,
                                                             uint32_t dense_row,
                                                             int n_cols,
                                                             unsigned local_warp_id,
                                                             unsigned group_id) {
  if constexpr (kPackedDenseB) {
    const size_t packed_base =
        (static_cast<size_t>(dense_row) * 4U + local_warp_id) * 32U +
        static_cast<size_t>(group_id) * 4U;
    return *reinterpret_cast<const float4*>(&dense_b[packed_base]);
  } else {
    const unsigned col_b02 = group_id + (local_warp_id << 5U);
    const unsigned col_b13 = group_id + 8U + (local_warp_id << 5U);
    const size_t source0 = static_cast<size_t>(dense_row) * n_cols + col_b02;
    const size_t source1 = static_cast<size_t>(dense_row) * n_cols + col_b13;
    return make_float4(__ldg(&dense_b[source0]), __ldg(&dense_b[source1]),
                       __ldg(&dense_b[source0 + 16U]), __ldg(&dense_b[source1 + 16U]));
  }
}

template <bool kPackedDenseB, typename ColumnT>
__global__ void tf32_window_tc_kernel(const uint32_t* window_offsets,
                                      const uint32_t* tile_offsets,
                                      const ColumnT* columns,
                                      const uint64_t* masks,
                                      const float* values,
                                      const float* dense_b,
                                      int output_rows,
                                      int dense_rows,
                                      int n_cols,
                                      float* output) {
  const int window = static_cast<int>(blockIdx.x);
  const int row_base = window * 8;
  if (row_base >= output_rows) {
    return;
  }
  const unsigned laneid = threadIdx.x;
  const unsigned local_warp_id = threadIdx.y;
  const unsigned tid = (local_warp_id << 5U) + laneid;
  const unsigned group_id = laneid >> 2U;
  const unsigned thread_in_group = laneid & 0x3U;

  const unsigned row_a = group_id;
  const unsigned col_a0 = thread_in_group;
  const unsigned col_a1 = thread_in_group + 4U;
  const unsigned row01 = thread_in_group;
  const unsigned row23 = thread_in_group + 4U;

  __shared__ float shared_a[64];
  __shared__ uint32_t shared_columns[8];

  const uint32_t tile_begin = window_offsets[window];
  const uint32_t tile_end = window_offsets[window + 1];
  float frag_c0[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  float frag_c1[4] = {0.0F, 0.0F, 0.0F, 0.0F};

  for (uint32_t tile = tile_begin; tile < tile_end; ++tile) {
    if (tid < 64U) {
      const uint64_t mask = masks[tile];
      const bool present = (mask & (uint64_t{1} << tid)) != 0U;
      if (present) {
        const uint32_t local_idx = __popcll(mask << (63U - tid));
        shared_a[tid] = __ldg(&values[tile_offsets[tile] + local_idx - 1U]);
      } else {
        shared_a[tid] = 0.0F;
      }
    }
    if (tid < 8U) {
      shared_columns[tid] =
          load_tf32_column(columns, static_cast<size_t>(tile) * 8U + tid);
    }
    __syncthreads();

    float frag_a[2];
    float frag_b00[4];
    float frag_b01[4];
    frag_a[0] = shared_a[row_a * 8U + col_a0];
    frag_a[1] = shared_a[row_a * 8U + col_a1];

    const uint32_t dense_row_idx01 = shared_columns[row01];
    const uint32_t dense_row_idx23 = shared_columns[row23];
    if (dense_row_idx01 >= static_cast<uint32_t>(dense_rows)) {
      frag_b00[0] = 0.0F;
      frag_b00[1] = 0.0F;
      frag_b01[0] = 0.0F;
      frag_b01[1] = 0.0F;
    } else {
      const float4 rhs =
          load_tf32_dense_b_fragment<kPackedDenseB>(dense_b, dense_row_idx01, n_cols,
                                                    local_warp_id, group_id);
      frag_b00[0] = rhs.x;
      frag_b00[1] = rhs.y;
      frag_b01[0] = rhs.z;
      frag_b01[1] = rhs.w;
    }
    if (dense_row_idx23 >= static_cast<uint32_t>(dense_rows)) {
      frag_b00[2] = 0.0F;
      frag_b00[3] = 0.0F;
      frag_b01[2] = 0.0F;
      frag_b01[3] = 0.0F;
    } else {
      const float4 rhs =
          load_tf32_dense_b_fragment<kPackedDenseB>(dense_b, dense_row_idx23, n_cols,
                                                    local_warp_id, group_id);
      frag_b00[2] = rhs.x;
      frag_b00[3] = rhs.y;
      frag_b01[2] = rhs.z;
      frag_b01[3] = rhs.w;
    }

    STCC_tf32_m16n8k8(frag_b00, frag_a, frag_c0);
    STCC_tf32_m16n8k8(frag_b01, frag_a, frag_c1);
    __syncthreads();
  }

  for (uint32_t i = 0; i < 4U; ++i) {
    const uint32_t row_c = (thread_in_group << 1U) + (i & 0x1U);
    const uint32_t col_c = (i < 2U ? group_id : group_id + 8U) + (local_warp_id << 5U);
    const int row = row_base + static_cast<int>(row_c);
    if (row >= output_rows || col_c + 16U >= static_cast<uint32_t>(n_cols)) {
      continue;
    }
    output[static_cast<size_t>(row) * n_cols + col_c] = frag_c0[i];
    output[static_cast<size_t>(row) * n_cols + col_c + 16U] = frag_c1[i];
  }
}

__device__ __forceinline__ void flush_tf32_window_fragments(float* output,
                                                            int output_rows,
                                                            int n_cols,
                                                            int row_base,
                                                            unsigned group_id,
                                                            unsigned local_warp_id,
                                                            unsigned thread_in_group,
                                                            float* frag_c0,
                                                            float* frag_c1) {
  #pragma unroll
  for (uint32_t i = 0; i < 4U; ++i) {
    const uint32_t row_c = (thread_in_group << 1U) + (i & 0x1U);
    const uint32_t col_c = (i < 2U ? group_id : group_id + 8U) + (local_warp_id << 5U);
    const int row = row_base + static_cast<int>(row_c);
    if (row < output_rows && col_c + 16U < static_cast<uint32_t>(n_cols)) {
      atomicAdd(&output[static_cast<size_t>(row) * n_cols + col_c], frag_c0[i]);
      atomicAdd(&output[static_cast<size_t>(row) * n_cols + col_c + 16U], frag_c1[i]);
    }
    frag_c0[i] = 0.0F;
    frag_c1[i] = 0.0F;
  }
}

template <bool kCompactWindowIds, bool kPackedDenseB, typename ColumnT>
__global__ void tf32_window_tc_adaptive_kernel(const uint32_t* group_offsets,
                                               const uint32_t* tile_row_bases,
                                               const uint16_t* tile_window_ids,
                                               const uint32_t* tile_offsets,
                                               const ColumnT* columns,
                                               const uint64_t* masks,
                                               const float* values,
                                               const float* dense_b,
                                               int output_rows,
                                               int dense_rows,
                                               int n_cols,
                                               float* output) {
  const uint32_t group = blockIdx.x;
  const uint32_t tile_begin = group_offsets[group];
  const uint32_t tile_end = group_offsets[group + 1U];
  if (tile_begin >= tile_end) {
    return;
  }

  const unsigned laneid = threadIdx.x;
  const unsigned local_warp_id = threadIdx.y;
  const unsigned tid = (local_warp_id << 5U) + laneid;
  const unsigned mma_group_id = laneid >> 2U;
  const unsigned thread_in_group = laneid & 0x3U;

  const unsigned row_a = mma_group_id;
  const unsigned col_a0 = thread_in_group;
  const unsigned col_a1 = thread_in_group + 4U;
  const unsigned row01 = thread_in_group;
  const unsigned row23 = thread_in_group + 4U;

  __shared__ float shared_a[64];
  __shared__ uint32_t shared_columns[8];

  float frag_c0[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  float frag_c1[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  uint32_t current_row_base =
      kCompactWindowIds ? static_cast<uint32_t>(tile_window_ids[tile_begin]) * 8U
                        : tile_row_bases[tile_begin];

  for (uint32_t tile = tile_begin; tile < tile_end; ++tile) {
    const uint32_t tile_row_base =
        kCompactWindowIds ? static_cast<uint32_t>(tile_window_ids[tile]) * 8U
                          : tile_row_bases[tile];
    if (tile != tile_begin && tile_row_base != current_row_base) {
      flush_tf32_window_fragments(output, output_rows, n_cols,
                                  static_cast<int>(current_row_base), mma_group_id,
                                  local_warp_id, thread_in_group, frag_c0, frag_c1);
      current_row_base = tile_row_base;
    }

    if (tid < 64U) {
      const uint64_t mask = masks[tile];
      const bool present = (mask & (uint64_t{1} << tid)) != 0U;
      if (present) {
        const uint32_t local_idx = __popcll(mask << (63U - tid));
        shared_a[tid] = __ldg(&values[tile_offsets[tile] + local_idx - 1U]);
      } else {
        shared_a[tid] = 0.0F;
      }
    }
    if (tid < 8U) {
      shared_columns[tid] =
          load_tf32_column(columns, static_cast<size_t>(tile) * 8U + tid);
    }
    __syncthreads();

    float frag_a[2];
    float frag_b00[4];
    float frag_b01[4];
    frag_a[0] = shared_a[row_a * 8U + col_a0];
    frag_a[1] = shared_a[row_a * 8U + col_a1];

    const uint32_t dense_row_idx01 = shared_columns[row01];
    const uint32_t dense_row_idx23 = shared_columns[row23];
    if (dense_row_idx01 >= static_cast<uint32_t>(dense_rows)) {
      frag_b00[0] = 0.0F;
      frag_b00[1] = 0.0F;
      frag_b01[0] = 0.0F;
      frag_b01[1] = 0.0F;
    } else {
      const float4 rhs =
          load_tf32_dense_b_fragment<kPackedDenseB>(dense_b, dense_row_idx01, n_cols,
                                                    local_warp_id, mma_group_id);
      frag_b00[0] = rhs.x;
      frag_b00[1] = rhs.y;
      frag_b01[0] = rhs.z;
      frag_b01[1] = rhs.w;
    }
    if (dense_row_idx23 >= static_cast<uint32_t>(dense_rows)) {
      frag_b00[2] = 0.0F;
      frag_b00[3] = 0.0F;
      frag_b01[2] = 0.0F;
      frag_b01[3] = 0.0F;
    } else {
      const float4 rhs =
          load_tf32_dense_b_fragment<kPackedDenseB>(dense_b, dense_row_idx23, n_cols,
                                                    local_warp_id, mma_group_id);
      frag_b00[2] = rhs.x;
      frag_b00[3] = rhs.y;
      frag_b01[2] = rhs.z;
      frag_b01[3] = rhs.w;
    }

    STCC_tf32_m16n8k8(frag_b00, frag_a, frag_c0);
    STCC_tf32_m16n8k8(frag_b01, frag_a, frag_c1);
    __syncthreads();
  }

  flush_tf32_window_fragments(output, output_rows, n_cols, static_cast<int>(current_row_base),
                              mma_group_id, local_warp_id, thread_in_group, frag_c0, frag_c1);
}

__device__ uint8_t decode_sptc_pos0(uint32_t metadata) {
  return static_cast<uint8_t>((metadata >> 9U) & 0x03U);
}

__device__ uint8_t decode_sptc_pos1(uint32_t metadata) {
  return static_cast<uint8_t>((metadata >> 7U) & 0x03U);
}

__device__ uint8_t decode_sptc_real_mask(uint32_t metadata) {
  return static_cast<uint8_t>((metadata >> 3U) & 0x0FU);
}

__device__ uint8_t decode_sptc_group_id(uint32_t metadata) {
  return static_cast<uint8_t>((metadata >> 11U) & 0x03U);
}

__device__ uint8_t decode_sptc_row_local(uint32_t metadata) {
  return static_cast<uint8_t>((metadata >> 13U) & 0x0FU);
}

__global__ void sptc_layout_emulation_kernel(const TaskDesc* tasks,
                                             int task_count,
                                             const uint32_t* sp_task_ids,
                                             int sp_task_count,
                                             const float* sp_values,
                                             const uint32_t* sp_metadata,
                                             const float* dense_b,
                                             int n_cols,
                                             float* output) {
  const int sp_task_index = blockIdx.x;
  if (sp_task_index >= sp_task_count) {
    return;
  }

  const uint32_t task_id = sp_task_ids[sp_task_index];
  if (task_id >= static_cast<uint32_t>(task_count)) {
    return;
  }

  const TaskDesc task = tasks[task_id];
  const bool needs_atomic = (task.flags & kTaskFlagAccumulate) != 0U;
  const uint32_t group_count = static_cast<uint32_t>(task.row_span) * 4U;
  for (uint32_t group = 0; group < group_count; ++group) {
    const uint32_t metadata = sp_metadata[task.meta_offset + group];
    if ((metadata & 0x1U) == 0U) {
      continue;
    }

    const uint8_t row_local = decode_sptc_row_local(metadata);
    const uint8_t group_id = decode_sptc_group_id(metadata);
    const uint8_t real_mask = decode_sptc_real_mask(metadata);
    const uint8_t positions[2] = {decode_sptc_pos0(metadata), decode_sptc_pos1(metadata)};
    const uint32_t value_offset = task.value_offset + group * 2U;

    for (uint32_t lane = 0; lane < 2U; ++lane) {
      const uint8_t pos = positions[lane];
      if ((real_mask & static_cast<uint8_t>(1U << pos)) == 0U) {
        continue;
      }
      const int row = static_cast<int>(task.row_base + row_local);
      const int col = static_cast<int>(task.col_base + static_cast<uint32_t>(group_id) * 4U + pos);
      const float value = sp_values[value_offset + lane];
      for (int n = threadIdx.x; n < n_cols; n += blockDim.x) {
        float* out = &output[static_cast<size_t>(row) * n_cols + n];
        const float product = value * dense_b[static_cast<size_t>(col) * n_cols + n];
        if (needs_atomic) {
          atomicAdd(out, product);
        } else {
          *out += product;
        }
      }
    }
  }
}

std::string cuda_error_message(cudaError_t error, const char* action) {
  std::ostringstream stream;
  stream << action << ": " << cudaGetErrorString(error);
  return stream.str();
}

std::string cusparse_error_message(cusparseStatus_t status, const char* action) {
  std::ostringstream stream;
  stream << action << ": cusparse status " << static_cast<int>(status);
  return stream.str();
}

enum class CudaRowKernelN128 {
  Generic,
  Subwarp8,
  Subwarp4,
  Warp4,
  Shared,
};

const char* cuda_row_kernel_n128_name(CudaRowKernelN128 kernel) {
  switch (kernel) {
    case CudaRowKernelN128::Generic:
      return "generic";
    case CudaRowKernelN128::Subwarp8:
      return "subwarp8";
    case CudaRowKernelN128::Subwarp4:
      return "subwarp4";
    case CudaRowKernelN128::Warp4:
      return "warp4";
    case CudaRowKernelN128::Shared:
      return "shared";
  }
  return "generic";
}

struct CudaRowKernelN128Choice {
  CudaRowKernelN128 kernel = CudaRowKernelN128::Generic;
  uint64_t output_elements = 0;
  uint32_t task_count = 0;
  double avg_task_nnz = 0.0;
  uint32_t max_task_nnz = 0;
  double accumulating_task_ratio = 0.0;
  bool eligible = false;
  bool warp4_candidate = false;
  bool sparse_near_square_output = false;
  uint16_t shared_max_nnz = 0;
};

CudaRowKernelN128Choice choose_cuda_row_kernel_n128(const DualBitTCF& format,
                                                    int dense_cols,
                                                    const CudaFallbackOptions& options) {
  CudaRowKernelN128Choice choice;
  if (!options.use_warp_tiled || !options.use_row_n128_shared || dense_cols != 128 ||
      options.use_two_stage_reduction) {
    return choice;
  }

  bool eligible = true;
  uint64_t total_nnz = 0;
  uint16_t max_nnz = 0;
  uint32_t accumulating_tasks = 0;
  for (const TaskDesc& task : format.tasks) {
    if (task.row_span != 1U || task.nnz_count > 512U) {
      eligible = false;
    }
    if ((task.flags & (kTaskFlagHeavy | kTaskFlagAccumulate)) != 0U) {
      ++accumulating_tasks;
    }
    total_nnz += task.nnz_count;
    max_nnz = std::max<uint16_t>(max_nnz, task.nnz_count);
  }
  choice.task_count = static_cast<uint32_t>(
      std::min<size_t>(format.tasks.size(), static_cast<size_t>(std::numeric_limits<uint32_t>::max())));
  choice.shared_max_nnz = max_nnz;
  choice.max_task_nnz = max_nnz;
  choice.output_elements =
      static_cast<uint64_t>(format.stats.rows) * static_cast<uint64_t>(dense_cols);
  if (!format.tasks.empty()) {
    choice.avg_task_nnz =
        static_cast<double>(total_nnz) / static_cast<double>(format.tasks.size());
    choice.accumulating_task_ratio =
        static_cast<double>(accumulating_tasks) / static_cast<double>(format.tasks.size());
  }
  if (!eligible || format.tasks.empty()) {
    return choice;
  }

  const double avg_nnz = choice.avg_task_nnz;
  const double accumulating_ratio = choice.accumulating_task_ratio;
  choice.avg_task_nnz = avg_nnz;
  choice.accumulating_task_ratio = accumulating_ratio;
  choice.eligible = true;
  const double aspect_ratio =
      format.stats.cols > 0 ? static_cast<double>(format.stats.rows) /
                                  static_cast<double>(format.stats.cols)
                            : 1.0;
  const bool near_square = aspect_ratio >= 0.5 && aspect_ratio <= 2.0;
  const bool wide = aspect_ratio < 0.5;
  const bool short_task_region = avg_nnz <= 18.0;
  const bool near_square_split_region =
      near_square && accumulating_ratio >= 0.05 && avg_nnz <= 96.0 &&
      (avg_nnz >= 30.0 || accumulating_ratio < 0.10);
  const bool wide_strong_split_region =
      wide && accumulating_ratio >= 0.40 && avg_nnz <= 80.0;
  const bool no_accumulating_tasks = accumulating_tasks == 0;
  const bool use_warp4 =
      max_nnz <= 512U &&
      (no_accumulating_tasks
           ? avg_nnz <= 96.0
           : (short_task_region || near_square_split_region || wide_strong_split_region));
  const uint64_t output_elements = choice.output_elements;
  choice.warp4_candidate = use_warp4;
  const bool sparse_near_square_output =
      no_accumulating_tasks && near_square && output_elements >= 8000000ULL &&
      output_elements <= 260000000ULL;
  choice.sparse_near_square_output = sparse_near_square_output;
  const bool low_density_accumulating_escape =
      !no_accumulating_tasks && near_square && output_elements >= 16000000ULL &&
      output_elements <= 32000000ULL && avg_nnz <= 8.5 && max_nnz <= 128U &&
      accumulating_ratio <= 0.03;
  if (use_warp4 && max_nnz <= 64U && sparse_near_square_output && avg_nnz <= 4.5 &&
      output_elements <= 12000000ULL && format.tasks.size() <= 120000U) {
    choice.kernel = CudaRowKernelN128::Subwarp4;
    return choice;
  }
  if (use_warp4 && low_density_accumulating_escape) {
    choice.kernel = CudaRowKernelN128::Subwarp8;
    return choice;
  }
  if (use_warp4 && max_nnz <= 64U && sparse_near_square_output && avg_nnz <= 8.5) {
    choice.kernel = CudaRowKernelN128::Subwarp8;
    return choice;
  }
  if (use_warp4) {
    choice.kernel = CudaRowKernelN128::Warp4;
    return choice;
  }
  if (no_accumulating_tasks && max_nnz <= 128U &&
      (format.tasks.size() <= 50000U || avg_nnz >= 6.0)) {
    choice.kernel = CudaRowKernelN128::Shared;
  }
  return choice;
}

}  // namespace

std::string diagnose_cuda_row_kernel_n128(const DualBitTCF& format,
                                          int dense_cols,
                                          const CudaFallbackOptions& options) {
  return cuda_row_kernel_n128_name(choose_cuda_row_kernel_n128(format, dense_cols, options).kernel);
}

CudaRowKernelN128Diagnostics diagnose_cuda_row_kernel_n128_details(
    const DualBitTCF& format,
    int dense_cols,
    const CudaFallbackOptions& options) {
  const CudaRowKernelN128Choice choice =
      choose_cuda_row_kernel_n128(format, dense_cols, options);
  CudaRowKernelN128Diagnostics diagnostics;
  diagnostics.kernel = cuda_row_kernel_n128_name(choice.kernel);
  diagnostics.output_elements = choice.output_elements > static_cast<uint64_t>(
                                                        std::numeric_limits<int64_t>::max())
                                      ? std::numeric_limits<int64_t>::max()
                                      : static_cast<int64_t>(choice.output_elements);
  diagnostics.task_count = choice.task_count;
  diagnostics.avg_task_nnz = choice.avg_task_nnz;
  diagnostics.max_task_nnz = choice.max_task_nnz;
  diagnostics.accumulating_task_ratio = choice.accumulating_task_ratio;
  diagnostics.eligible = choice.eligible;
  diagnostics.warp4_candidate = choice.warp4_candidate;
  diagnostics.sparse_near_square_output = choice.sparse_near_square_output;
  return diagnostics;
}

Tf32WindowTCAdaptiveDiagnostics diagnose_tf32_window_tc_adaptive(
    const DualBitTCF& format,
    int dense_cols) {
  return tf32_window_tc_adaptive_diagnostics(format, dense_cols);
}

bool tf32_window_tc_uses_packed_dense_b(const DualBitTCF& format, int dense_cols) {
  return tf32_window_tc_should_pack_dense_b(format, dense_cols);
}

CudaRunResult run_cuda_fallback(const DualBitTCF& format,
                                const DenseMatrix& dense_b,
                                int output_rows,
                                std::vector<float>* output,
                                const CudaFallbackOptions& options,
                                int repeat,
                                int warmup) {
  CudaRunResult result;
  result.available = true;
  if (output == nullptr) {
    result.message = "output pointer is null";
    return result;
  }

  output->assign(static_cast<size_t>(output_rows) * dense_b.cols, 0.0F);
  if (format.tasks.empty()) {
    result.ok = true;
    result.message = "no tasks";
    return result;
  }
  for (const TaskDesc& task : format.tasks) {
    if ((task.flags & kTaskFlagPaddedTc) != 0U &&
        (task.flags & kTaskFlagSptcFallback) == 0U) {
      result.available = false;
      result.message = "CUDA fallback is unavailable for padded TC-only tasks";
      return result;
    }
  }

  TaskDesc* d_tasks = nullptr;
  int* d_col_idx = nullptr;
  float* d_values = nullptr;
  uint16_t* d_row_id_local = nullptr;
  float* d_dense_b = nullptr;
  float* d_output = nullptr;
  float* d_partial = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;

  const size_t task_bytes = format.tasks.size() * sizeof(TaskDesc);
  const size_t cuda_count = cuda_storage_count(format);
  const size_t col_bytes = cuda_count * sizeof(int);
  const size_t value_bytes = cuda_count * sizeof(float);
  const size_t row_id_bytes = format.cuda_row_id_local.size() * sizeof(uint16_t);
  const size_t dense_bytes = dense_b.values.size() * sizeof(float);
  const size_t output_bytes = output->size() * sizeof(float);
  const size_t partial_rows_per_task = 16;
  const size_t partial_bytes =
      options.use_two_stage_reduction
          ? format.tasks.size() * partial_rows_per_task * dense_b.cols * sizeof(float)
          : 0;

  size_t required_bytes = 0;
  if (!checked_sum_bytes(
          {task_bytes, col_bytes, value_bytes, row_id_bytes, dense_bytes,
           output_bytes, partial_bytes},
          &required_bytes)) {
    result.message = "OOM_PREVENTED resource=gpu_memory_guard reason=byte_count_overflow";
    return result;
  }
  if (!gpu_memory_guard(required_bytes, &result)) return result;

  auto fail = [&](cudaError_t error, const char* action) {
    result.message = cuda_error_message(error, action);
    cudaFree(d_tasks);
    cudaFree(d_col_idx);
    cudaFree(d_values);
    cudaFree(d_row_id_local);
    cudaFree(d_dense_b);
    cudaFree(d_output);
    cudaFree(d_partial);
    if (start != nullptr) cudaEventDestroy(start);
    if (stop != nullptr) cudaEventDestroy(stop);
    return result;
  };

  cudaError_t error = cudaMalloc(&d_tasks, task_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc tasks");
  if (!format.cuda_task_ids.empty()) {
    error = cudaMalloc(&d_col_idx, col_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc col_idx");
    error = cudaMalloc(&d_values, value_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc values");
    if (row_id_bytes > 0) {
      error = cudaMalloc(&d_row_id_local, row_id_bytes);
      if (error != cudaSuccess) return fail(error, "cudaMalloc row ids");
    }
  }
  error = cudaMalloc(&d_dense_b, dense_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc dense B");
  error = cudaMalloc(&d_output, output_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc output");
  if (options.use_two_stage_reduction) {
    error = cudaMalloc(&d_partial, partial_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc partial");
  }

  error = cudaMemcpy(d_tasks, format.tasks.data(), task_bytes, cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy tasks");
  if (!format.cuda_task_ids.empty()) {
    error = cudaMemcpy(d_col_idx, cuda_col_idx_data(format), col_bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy col_idx");
    error = cudaMemcpy(d_values, cuda_values_data(format), value_bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy values");
    if (row_id_bytes > 0) {
      error = cudaMemcpy(d_row_id_local, format.cuda_row_id_local.data(), row_id_bytes,
                         cudaMemcpyHostToDevice);
      if (error != cudaSuccess) return fail(error, "cudaMemcpy row ids");
    }
  }
  error = cudaMemcpy(d_dense_b, dense_b.values.data(), dense_bytes, cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy dense B");
  error = cudaMemset(d_output, 0, output_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMemset output");
  if (options.use_two_stage_reduction) {
    error = cudaMemset(d_partial, 0, partial_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMemset partial");
  }

  error = cudaEventCreate(&start);
  if (error != cudaSuccess) return fail(error, "cudaEventCreate start");
  error = cudaEventCreate(&stop);
  if (error != cudaSuccess) return fail(error, "cudaEventCreate stop");

  repeat = std::max(1, repeat);
  warmup = std::max(0, warmup);
  const int threads = dense_b.cols <= 64 ? 64 : 128;
  int n32_subwarp_rows = 1;
  const CudaRowKernelN128Choice row_n128_choice =
      choose_cuda_row_kernel_n128(format, dense_b.cols, options);
  result.cuda_row_kernel = cuda_row_kernel_n128_name(row_n128_choice.kernel);
  const uint16_t row_n128_shared_max_nnz = row_n128_choice.shared_max_nnz;
  if (options.use_row_n32_warp && dense_b.cols == 32 && !options.use_two_stage_reduction) {
    uint64_t total_nnz = 0;
    uint16_t max_nnz = 0;
    uint32_t short4_tasks = 0;
    bool eligible = true;
    for (const TaskDesc& task : format.tasks) {
      if (task.row_span != 1U ||
          (task.flags & (kTaskFlagHeavy | kTaskFlagAccumulate)) != 0U) {
        eligible = false;
        break;
      }
      total_nnz += task.nnz_count;
      max_nnz = std::max<uint16_t>(max_nnz, task.nnz_count);
      if (task.nnz_count <= 4U) {
        ++short4_tasks;
      }
    }
    if (eligible && !format.tasks.empty()) {
      const double avg_nnz =
          static_cast<double>(total_nnz) / static_cast<double>(format.tasks.size());
      const double short4_ratio =
          static_cast<double>(short4_tasks) / static_cast<double>(format.tasks.size());
      if (avg_nnz <= 96.0 && max_nnz <= 512U) {
        n32_subwarp_rows = 8;
      } else if (avg_nnz <= 12.0 && (max_nnz <= 16U || short4_ratio >= 0.20)) {
        n32_subwarp_rows = 4;
      } else if (max_nnz <= 40U && avg_nnz <= 18.0) {
        n32_subwarp_rows = 2;
      }
    }
  }
  auto clear_buffers = [&]() -> cudaError_t {
    cudaError_t clear_error = cudaMemset(d_output, 0, output_bytes);
    if (clear_error != cudaSuccess) {
      return clear_error;
    }
    if (options.use_two_stage_reduction) {
      clear_error = cudaMemset(d_partial, 0, partial_bytes);
    }
    return clear_error;
  };

  auto launch_kernel = [&]() -> cudaError_t {
    if (options.use_two_stage_reduction) {
      cuda_fallback_partial_kernel<<<static_cast<int>(format.tasks.size()), threads>>>(
          d_tasks, static_cast<int>(format.tasks.size()), d_col_idx, d_values, d_row_id_local,
          d_dense_b, dense_b.cols, static_cast<int>(partial_rows_per_task), d_partial);
      cudaError_t launch_error = cudaGetLastError();
      if (launch_error != cudaSuccess) {
        return launch_error;
      }
      cuda_fallback_reduce_kernel<<<static_cast<int>(format.tasks.size()), threads>>>(
          d_tasks, static_cast<int>(format.tasks.size()), d_partial, dense_b.cols,
          static_cast<int>(partial_rows_per_task), d_output);
      return cudaGetLastError();
    }
    if (options.use_warp_tiled) {
      if (row_n128_choice.kernel == CudaRowKernelN128::Subwarp8) {
        constexpr int row_warp_threads = 256;
        constexpr int row_warps_per_block = row_warp_threads / 32;
        constexpr size_t rows_per_warp = 8;
        const size_t warp_count = (format.tasks.size() + rows_per_warp - 1) / rows_per_warp;
        const dim3 grid(static_cast<unsigned>(
            (warp_count + row_warps_per_block - 1) / row_warps_per_block));
        cuda_row_n128_subwarp8_kernel<<<grid, row_warp_threads>>>(
            d_tasks, static_cast<int>(format.tasks.size()), d_col_idx, d_values,
            d_dense_b, d_output);
        return cudaGetLastError();
      }
      if (row_n128_choice.kernel == CudaRowKernelN128::Subwarp4) {
        constexpr int row_warp_threads = 256;
        constexpr int row_warps_per_block = row_warp_threads / 32;
        constexpr size_t rows_per_warp = 4;
        const size_t warp_count = (format.tasks.size() + rows_per_warp - 1) / rows_per_warp;
        const dim3 grid(static_cast<unsigned>(
            (warp_count + row_warps_per_block - 1) / row_warps_per_block));
        cuda_row_n128_subwarp4_kernel<<<grid, row_warp_threads>>>(
            d_tasks, static_cast<int>(format.tasks.size()), d_col_idx, d_values,
            d_dense_b, d_output);
        return cudaGetLastError();
      }
      if (row_n128_choice.kernel == CudaRowKernelN128::Warp4) {
        constexpr int row_warp_threads = 256;
        constexpr int row_warps_per_block = row_warp_threads / 32;
        const dim3 grid(static_cast<unsigned>(
            (format.tasks.size() + row_warps_per_block - 1) / row_warps_per_block));
        cuda_row_n128_warp4_kernel<<<grid, row_warp_threads>>>(
            d_tasks, static_cast<int>(format.tasks.size()), d_col_idx, d_values,
            d_dense_b, d_output);
        return cudaGetLastError();
      }
      if (row_n128_choice.kernel == CudaRowKernelN128::Shared) {
        constexpr int row_threads = 128;
        const size_t shared_bytes =
            static_cast<size_t>(row_n128_shared_max_nnz) * (sizeof(int) + sizeof(float));
        cuda_row_n128_shared_kernel<<<static_cast<int>(format.tasks.size()), row_threads,
                                      shared_bytes>>>(
            d_tasks, static_cast<int>(format.tasks.size()), d_col_idx, d_values,
            d_dense_b, d_output);
        return cudaGetLastError();
      }
      if (options.use_row_n32_warp && dense_b.cols == 32) {
        constexpr int row_warp_threads = 256;
        constexpr int row_warps_per_block = row_warp_threads / 32;
        if (n32_subwarp_rows == 8) {
          constexpr size_t rows_per_warp = 8;
          const size_t warp_count = (format.tasks.size() + rows_per_warp - 1) / rows_per_warp;
          const dim3 grid(static_cast<unsigned>(
              (warp_count + row_warps_per_block - 1) / row_warps_per_block));
          cuda_row_n32_subwarp8_kernel<<<grid, row_warp_threads>>>(
              d_tasks, static_cast<int>(format.tasks.size()), d_col_idx, d_values,
              d_dense_b, d_output);
        } else if (n32_subwarp_rows == 4) {
          constexpr size_t rows_per_warp = 4;
          const size_t warp_count = (format.tasks.size() + rows_per_warp - 1) / rows_per_warp;
          const dim3 grid(static_cast<unsigned>(
              (warp_count + row_warps_per_block - 1) / row_warps_per_block));
          cuda_row_n32_subwarp4_kernel<<<grid, row_warp_threads>>>(
              d_tasks, static_cast<int>(format.tasks.size()), d_col_idx, d_values,
              d_dense_b, d_output);
        } else if (n32_subwarp_rows == 2) {
          constexpr size_t rows_per_warp = 2;
          const size_t warp_count = (format.tasks.size() + rows_per_warp - 1) / rows_per_warp;
          const dim3 grid(static_cast<unsigned>(
              (warp_count + row_warps_per_block - 1) / row_warps_per_block));
          cuda_row_n32_subwarp2_kernel<<<grid, row_warp_threads>>>(
              d_tasks, static_cast<int>(format.tasks.size()), d_col_idx, d_values,
              d_dense_b, d_output);
        } else {
          const dim3 grid(static_cast<unsigned>(
              (format.tasks.size() + row_warps_per_block - 1) / row_warps_per_block));
          cuda_row_n32_warp_kernel<<<grid, row_warp_threads>>>(
              d_tasks, static_cast<int>(format.tasks.size()), d_col_idx, d_values,
              d_row_id_local, d_dense_b, d_output);
        }
        return cudaGetLastError();
      }
      constexpr int warp_threads = 256;
      constexpr int warps_per_block = warp_threads / 32;
      const dim3 grid(
          static_cast<unsigned>((format.tasks.size() + warps_per_block - 1) / warps_per_block),
          static_cast<unsigned>((dense_b.cols + 31) / 32));
      cuda_warp_spmm_kernel<<<grid, warp_threads>>>(
          d_tasks, static_cast<int>(format.tasks.size()), d_col_idx, d_values, d_row_id_local,
          d_dense_b, dense_b.cols, d_output);
      return cudaGetLastError();
    } else {
      cuda_fallback_spmm_kernel<<<static_cast<int>(format.tasks.size()), threads>>>(
          d_tasks, static_cast<int>(format.tasks.size()), d_col_idx, d_values, d_row_id_local,
          d_dense_b, dense_b.cols, d_output);
      return cudaGetLastError();
    }
  };

  for (int i = 0; i < warmup; ++i) {
    error = clear_buffers();
    if (error != cudaSuccess) return fail(error, "cudaMemset fallback warmup buffers");
    error = launch_kernel();
    if (error != cudaSuccess) return fail(error, "cuda fallback warmup launch");
  }
  error = clear_buffers();
  if (error != cudaSuccess) return fail(error, "cudaMemset fallback timed buffers");
  error = cudaEventRecord(start);
  if (error != cudaSuccess) return fail(error, "cudaEventRecord start");
  for (int i = 0; i < repeat; ++i) {
    error = launch_kernel();
    if (error != cudaSuccess) return fail(error, "cuda fallback timed launch");
  }
  error = cudaEventRecord(stop);
  if (error != cudaSuccess) return fail(error, "cudaEventRecord stop");
  error = cudaEventSynchronize(stop);
  if (error != cudaSuccess) return fail(error, "cudaEventSynchronize stop");
  error = cudaEventElapsedTime(&result.elapsed_ms, start, stop);
  if (error != cudaSuccess) return fail(error, "cudaEventElapsedTime");
  result.elapsed_ms /= static_cast<float>(repeat);

  error = clear_buffers();
  if (error != cudaSuccess) return fail(error, "cudaMemset fallback output buffers");
  error = launch_kernel();
  if (error != cudaSuccess) return fail(error, "cuda fallback output launch");
  error = cudaMemcpy(output->data(), d_output, output_bytes, cudaMemcpyDeviceToHost);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy output");

  cudaFree(d_tasks);
  cudaFree(d_col_idx);
  cudaFree(d_values);
  cudaFree(d_row_id_local);
  cudaFree(d_dense_b);
  cudaFree(d_output);
  cudaFree(d_partial);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  result.ok = true;
  result.message = options.use_two_stage_reduction
                       ? "ok: two-stage reduction"
                       : (options.use_warp_tiled
                              ? ("ok: warp-tiled fallback cuda_row_kernel=" +
                                 result.cuda_row_kernel)
                              : "ok: atomic");
  return result;
}

CudaRunResult run_sptc_layout_cuda_emulation(const DualBitTCF& format,
                                             const DenseMatrix& dense_b,
                                             int output_rows,
                                             std::vector<float>* output) {
  CudaRunResult result;
  result.available = true;
  if (output == nullptr) {
    result.message = "output pointer is null";
    return result;
  }

  output->assign(static_cast<size_t>(output_rows) * dense_b.cols, 0.0F);
  if (format.sp_task_ids.empty()) {
    result.ok = true;
    result.message = "no SpTC tasks";
    return result;
  }
  for (const uint32_t task_id : format.sp_task_ids) {
    if (task_id < format.tasks.size() &&
        (format.tasks[task_id].flags & kTaskFlagPaddedTc) != 0U) {
      result.available = false;
      result.message = "debug SpTC layout CUDA emulation is unavailable for padded TC tasks";
      return result;
    }
  }

  TaskDesc* d_tasks = nullptr;
  uint32_t* d_sp_task_ids = nullptr;
  float* d_sp_values = nullptr;
  uint32_t* d_sp_metadata = nullptr;
  float* d_dense_b = nullptr;
  float* d_output = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;

  const size_t task_bytes = format.tasks.size() * sizeof(TaskDesc);
  const size_t sp_task_id_bytes = format.sp_task_ids.size() * sizeof(uint32_t);
  const size_t sp_value_bytes = format.sp_values.size() * sizeof(float);
  const size_t sp_metadata_bytes = format.sp_metadata.size() * sizeof(uint32_t);
  const size_t dense_bytes = dense_b.values.size() * sizeof(float);
  const size_t output_bytes = output->size() * sizeof(float);

  auto fail = [&](cudaError_t error, const char* action) {
    result.message = cuda_error_message(error, action);
    cudaFree(d_tasks);
    cudaFree(d_sp_task_ids);
    cudaFree(d_sp_values);
    cudaFree(d_sp_metadata);
    cudaFree(d_dense_b);
    cudaFree(d_output);
    if (start != nullptr) cudaEventDestroy(start);
    if (stop != nullptr) cudaEventDestroy(stop);
    return result;
  };

  cudaError_t error = cudaMalloc(&d_tasks, task_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc tasks");
  error = cudaMalloc(&d_sp_task_ids, sp_task_id_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc sp task ids");
  error = cudaMalloc(&d_sp_values, sp_value_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc sp values");
  error = cudaMalloc(&d_sp_metadata, sp_metadata_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc sp metadata");
  error = cudaMalloc(&d_dense_b, dense_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc dense B");
  error = cudaMalloc(&d_output, output_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc output");

  error = cudaMemcpy(d_tasks, format.tasks.data(), task_bytes, cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy tasks");
  error = cudaMemcpy(d_sp_task_ids, format.sp_task_ids.data(), sp_task_id_bytes,
                     cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy sp task ids");
  error = cudaMemcpy(d_sp_values, format.sp_values.data(), sp_value_bytes,
                     cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy sp values");
  error = cudaMemcpy(d_sp_metadata, format.sp_metadata.data(), sp_metadata_bytes,
                     cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy sp metadata");
  error = cudaMemcpy(d_dense_b, dense_b.values.data(), dense_bytes, cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy dense B");
  error = cudaMemset(d_output, 0, output_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMemset output");

  error = cudaEventCreate(&start);
  if (error != cudaSuccess) return fail(error, "cudaEventCreate start");
  error = cudaEventCreate(&stop);
  if (error != cudaSuccess) return fail(error, "cudaEventCreate stop");

  const int threads = dense_b.cols <= 64 ? 64 : 128;
  error = cudaEventRecord(start);
  if (error != cudaSuccess) return fail(error, "cudaEventRecord start");
  sptc_layout_emulation_kernel<<<static_cast<int>(format.sp_task_ids.size()), threads>>>(
      d_tasks, static_cast<int>(format.tasks.size()), d_sp_task_ids,
      static_cast<int>(format.sp_task_ids.size()), d_sp_values, d_sp_metadata, d_dense_b,
      dense_b.cols, d_output);
  error = cudaGetLastError();
  if (error != cudaSuccess) return fail(error, "sptc_layout_emulation_kernel launch");
  error = cudaEventRecord(stop);
  if (error != cudaSuccess) return fail(error, "cudaEventRecord stop");
  error = cudaEventSynchronize(stop);
  if (error != cudaSuccess) return fail(error, "cudaEventSynchronize stop");
  error = cudaEventElapsedTime(&result.elapsed_ms, start, stop);
  if (error != cudaSuccess) return fail(error, "cudaEventElapsedTime");

  error = cudaMemcpy(output->data(), d_output, output_bytes, cudaMemcpyDeviceToHost);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy output");

  cudaFree(d_tasks);
  cudaFree(d_sp_task_ids);
  cudaFree(d_sp_values);
  cudaFree(d_sp_metadata);
  cudaFree(d_dense_b);
  cudaFree(d_output);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  result.ok = true;
  result.message = "ok: SpTC layout CUDA emulation";
  return result;
}

CudaRunResult run_sptc_mma_ptx(const DualBitTCF& format,
                               const DenseMatrix& dense_b,
                               int output_rows,
                               std::vector<float>* output,
                               int repeat,
                               int warmup) {
  CudaRunResult result;
  result.available = true;
  if (output == nullptr) {
    result.message = "output pointer is null";
    return result;
  }
  output->assign(static_cast<size_t>(output_rows) * dense_b.cols, 0.0F);
  if (format.sp_task_ids.empty()) {
    result.ok = true;
    result.message = "no SpTC tasks";
    return result;
  }
  if (dense_b.cols < 8) {
    result.message = "PTX kernel requires N >= 8";
    return result;
  }
  repeat = std::max(1, repeat);
  warmup = std::max(0, warmup);
  if (format.sp_ptx_values.size() < format.sp_task_ids.size() * 128U ||
      format.sp_ptx_metadata.size() < format.sp_task_ids.size() * 8U ||
      format.sp_ptx_k_columns.size() < format.sp_task_ids.size() * 16U) {
    result.message = "PTX SpTC layout storage is incomplete";
    return result;
  }
  const size_t padded_tc_block_count = format.padded_tc_block_starts.size();
  bool use_window_n32 = dense_b.cols == 32 &&
                        padded_tc_block_count == format.padded_tc_block_ends.size() &&
                        padded_tc_block_count == static_cast<size_t>((output_rows + 15) / 16);
  std::vector<uint32_t> fallback_padded_tc_ranges;
  const uint32_t* padded_tc_block_ranges = nullptr;
  if (use_window_n32) {
    for (size_t block = 0; block < padded_tc_block_count; ++block) {
      if (format.padded_tc_block_starts[block] == format.padded_tc_block_ends[block]) {
        use_window_n32 = false;
        break;
      }
    }
    if (use_window_n32) {
      if (format.padded_tc_block_ranges.size() == padded_tc_block_count * 2U) {
        padded_tc_block_ranges = format.padded_tc_block_ranges.data();
      } else {
        fallback_padded_tc_ranges.resize(padded_tc_block_count * 2U);
        for (size_t block = 0; block < padded_tc_block_count; ++block) {
          fallback_padded_tc_ranges[block * 2U] = format.padded_tc_block_starts[block];
          fallback_padded_tc_ranges[block * 2U + 1U] = format.padded_tc_block_ends[block];
        }
        padded_tc_block_ranges = fallback_padded_tc_ranges.data();
      }
    }
  }

  std::vector<uint32_t> sp_group_offsets;
  if (!use_window_n32) {
    sp_group_offsets.reserve(format.sp_task_ids.size() + 1U);
    sp_group_offsets.push_back(0U);
    uint32_t previous_row_base = format.tasks[format.sp_task_ids.front()].row_base;
    for (uint32_t index = 1; index < static_cast<uint32_t>(format.sp_task_ids.size()); ++index) {
      const TaskDesc& task = format.tasks[format.sp_task_ids[index]];
      const uint32_t row_base = task.row_base;
      if (row_base != previous_row_base) {
        sp_group_offsets.push_back(index);
        previous_row_base = row_base;
      }
    }
    sp_group_offsets.push_back(static_cast<uint32_t>(format.sp_task_ids.size()));
  }

  TaskDesc* d_tasks = nullptr;
  uint32_t* d_sp_task_ids = nullptr;
  uint32_t* d_sp_group_offsets = nullptr;
  uint32_t* d_padded_tc_block_ranges = nullptr;
  half* d_sp_ptx_values = nullptr;
  uint32_t* d_sp_ptx_metadata = nullptr;
  uint32_t* d_sp_ptx_k_columns = nullptr;
  uint32_t* d_sp_ptx_k_columns_packed16 = nullptr;
  half* d_dense_b = nullptr;
  float* d_output = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  cudaStream_t benchmark_stream = nullptr;
  cudaGraph_t benchmark_graph = nullptr;
  cudaGraphExec_t benchmark_graph_exec = nullptr;

  std::vector<half> sp_ptx_values_half(format.sp_ptx_values.size());
  for (size_t i = 0; i < format.sp_ptx_values.size(); ++i) {
    sp_ptx_values_half[i] = __float2half(format.sp_ptx_values[i]);
  }
  std::vector<half> dense_b_half(dense_b.values.size());
  for (size_t i = 0; i < dense_b.values.size(); ++i) {
    dense_b_half[i] = __float2half(dense_b.values[i]);
  }

  const size_t task_bytes = format.tasks.size() * sizeof(TaskDesc);
  const size_t sp_task_id_bytes = format.sp_task_ids.size() * sizeof(uint32_t);
  const size_t sp_group_count =
      use_window_n32 ? padded_tc_block_count : sp_group_offsets.size() - 1U;
  const size_t sp_group_offset_bytes = sp_group_offsets.size() * sizeof(uint32_t);
  const size_t padded_tc_block_range_bytes = padded_tc_block_count * 2U * sizeof(uint32_t);
  const size_t sp_value_bytes = sp_ptx_values_half.size() * sizeof(half);
  const size_t sp_metadata_bytes = format.sp_ptx_metadata.size() * sizeof(uint32_t);
  const size_t sp_k_col_bytes = format.sp_ptx_k_columns.size() * sizeof(uint32_t);
  const bool use_window_n32_packed_columns =
      use_window_n32 && dense_b.rows <= 65536 &&
      format.sp_ptx_k_columns_packed16.size() == format.sp_task_ids.size() * 8U;
  const size_t sp_k_col_packed16_bytes =
      use_window_n32_packed_columns ? format.sp_ptx_k_columns_packed16.size() * sizeof(uint32_t)
                                    : 0U;
  const size_t dense_bytes = dense_b_half.size() * sizeof(half);
  const size_t logical_output_bytes = output->size() * sizeof(float);
  const size_t device_output_rows =
      use_window_n32 ? padded_tc_block_count * 16U : static_cast<size_t>(output_rows);
  const size_t device_output_bytes = device_output_rows * static_cast<size_t>(dense_b.cols) *
                                     sizeof(float);
  const size_t device_output_count = device_output_rows * static_cast<size_t>(dense_b.cols);
  const bool apply_tc_output_scale = format.tc_output_scale != 1.0F;

  size_t required_bytes = 0;
  const size_t path_descriptor_bytes =
      use_window_n32
          ? padded_tc_block_range_bytes
          : task_bytes + sp_task_id_bytes + sp_group_offset_bytes;
  const size_t path_column_bytes = use_window_n32_packed_columns
                                       ? sp_k_col_packed16_bytes
                                       : sp_k_col_bytes;
  if (!checked_sum_bytes(
          {path_descriptor_bytes, sp_value_bytes, sp_metadata_bytes,
           path_column_bytes, dense_bytes, device_output_bytes},
          &required_bytes)) {
    result.message = "OOM_PREVENTED resource=gpu_memory_guard reason=byte_count_overflow";
    return result;
  }
  if (!gpu_memory_guard(required_bytes, &result)) return result;

  auto fail = [&](cudaError_t error, const char* action) {
    result.message = cuda_error_message(error, action);
    cudaFree(d_tasks);
    cudaFree(d_sp_task_ids);
    cudaFree(d_sp_group_offsets);
    cudaFree(d_padded_tc_block_ranges);
    cudaFree(d_sp_ptx_values);
    cudaFree(d_sp_ptx_metadata);
    cudaFree(d_sp_ptx_k_columns);
    cudaFree(d_sp_ptx_k_columns_packed16);
    cudaFree(d_dense_b);
    cudaFree(d_output);
    if (benchmark_graph_exec != nullptr) cudaGraphExecDestroy(benchmark_graph_exec);
    if (benchmark_graph != nullptr) cudaGraphDestroy(benchmark_graph);
    if (benchmark_stream != nullptr) cudaStreamDestroy(benchmark_stream);
    if (start != nullptr) cudaEventDestroy(start);
    if (stop != nullptr) cudaEventDestroy(stop);
    return result;
  };

  cudaError_t error = cudaSuccess;
  if (use_window_n32) {
    error = cudaMalloc(&d_padded_tc_block_ranges, padded_tc_block_range_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc padded TC block ranges");
  } else {
    error = cudaMalloc(&d_tasks, task_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc tasks");
    error = cudaMalloc(&d_sp_task_ids, sp_task_id_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc sp task ids");
    error = cudaMalloc(&d_sp_group_offsets, sp_group_offset_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc sp group offsets");
  }
  error = cudaMalloc(&d_sp_ptx_values, sp_value_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc sp ptx values");
  error = cudaMalloc(&d_sp_ptx_metadata, sp_metadata_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc sp ptx metadata");
  if (use_window_n32_packed_columns) {
    error = cudaMalloc(&d_sp_ptx_k_columns_packed16, sp_k_col_packed16_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc packed sp ptx k columns");
  } else {
    error = cudaMalloc(&d_sp_ptx_k_columns, sp_k_col_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc sp ptx k columns");
  }
  error = cudaMalloc(&d_dense_b, dense_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc dense B");
  error = cudaMalloc(&d_output, device_output_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc output");

  if (use_window_n32) {
    error = cudaMemcpy(d_padded_tc_block_ranges, padded_tc_block_ranges,
                       padded_tc_block_range_bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy padded TC block ranges");
  } else {
    error = cudaMemcpy(d_tasks, format.tasks.data(), task_bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy tasks");
    error = cudaMemcpy(d_sp_task_ids, format.sp_task_ids.data(), sp_task_id_bytes,
                       cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy sp task ids");
    error = cudaMemcpy(d_sp_group_offsets, sp_group_offsets.data(), sp_group_offset_bytes,
                       cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy sp group offsets");
  }
  error = cudaMemcpy(d_sp_ptx_values, sp_ptx_values_half.data(), sp_value_bytes,
                     cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy sp ptx values");
  error = cudaMemcpy(d_sp_ptx_metadata, format.sp_ptx_metadata.data(), sp_metadata_bytes,
                     cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy sp ptx metadata");
  if (use_window_n32_packed_columns) {
    error = cudaMemcpy(d_sp_ptx_k_columns_packed16, format.sp_ptx_k_columns_packed16.data(),
                       sp_k_col_packed16_bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy packed sp ptx k columns");
  } else {
    error = cudaMemcpy(d_sp_ptx_k_columns, format.sp_ptx_k_columns.data(), sp_k_col_bytes,
                       cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy sp ptx k columns");
  }
  error = cudaMemcpy(d_dense_b, dense_b_half.data(), dense_bytes, cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy dense B");
  error = cudaMemset(d_output, 0, device_output_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMemset output");

  error = cudaEventCreate(&start);
  if (error != cudaSuccess) return fail(error, "cudaEventCreate start");
  error = cudaEventCreate(&stop);
  if (error != cudaSuccess) return fail(error, "cudaEventCreate stop");
  error = cudaStreamCreateWithFlags(&benchmark_stream, cudaStreamNonBlocking);
  if (error != cudaSuccess) return fail(error, "cudaStreamCreate benchmark");

  if (dense_b.cols == 32) {
    if (use_window_n32_packed_columns) {
      error = cudaFuncSetAttribute(sptc_mma_ptx_window_n32_padded_packed16_kernel,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    } else if (use_window_n32) {
      error = cudaFuncSetAttribute(sptc_mma_ptx_window_n32_padded_kernel,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    } else {
      error = cudaFuncSetAttribute(sptc_mma_ptx_grouped_n32_kernel,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    }
    if (error != cudaSuccess) return fail(error, "cudaFuncSetAttribute n32 TC kernel");
  } else if (dense_b.cols == 128) {
    error = cudaFuncSetAttribute(sptc_mma_ptx_grouped_n128_kernel,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    if (error != cudaSuccess) return fail(error, "cudaFuncSetAttribute n128 TC kernel");
  }

  auto launch_grouped_kernel = [&]() -> cudaError_t {
    if (dense_b.cols == 32) {
      const dim3 grid(static_cast<unsigned>(sp_group_count));
      const dim3 block(32U, 2U);
      if (use_window_n32_packed_columns) {
        sptc_mma_ptx_window_n32_padded_packed16_kernel<<<grid, block, 0, benchmark_stream>>>(
            d_padded_tc_block_ranges, d_sp_ptx_values, d_sp_ptx_metadata,
            d_sp_ptx_k_columns_packed16, d_dense_b, d_output);
      } else if (use_window_n32) {
        sptc_mma_ptx_window_n32_padded_kernel<<<grid, block, 0, benchmark_stream>>>(
            d_padded_tc_block_ranges, d_sp_ptx_values, d_sp_ptx_metadata, d_sp_ptx_k_columns,
            d_dense_b, d_output);
      } else {
        sptc_mma_ptx_grouped_n32_kernel<<<grid, block, 0, benchmark_stream>>>(
            d_tasks, d_sp_task_ids, d_sp_group_offsets,
            static_cast<int>(sp_group_count), d_sp_ptx_values,
            d_sp_ptx_metadata, d_sp_ptx_k_columns, d_dense_b, dense_b.cols, d_output);
      }
    } else if (dense_b.cols == 128) {
      const dim3 grid(static_cast<unsigned>(sp_group_count));
      const dim3 block(32U, 4U);
      sptc_mma_ptx_grouped_n128_kernel<<<grid, block, 0, benchmark_stream>>>(
          d_tasks, d_sp_task_ids, d_sp_group_offsets,
          static_cast<int>(sp_group_count), d_sp_ptx_values,
          d_sp_ptx_metadata, d_sp_ptx_k_columns, d_dense_b, dense_b.cols, d_output);
    } else {
      const dim3 grid(static_cast<unsigned>(sp_group_count),
                      static_cast<unsigned>((dense_b.cols + 7) / 8));
      sptc_mma_ptx_grouped_kernel<<<grid, 32, 0, benchmark_stream>>>(
          d_tasks, d_sp_task_ids, d_sp_group_offsets,
          static_cast<int>(sp_group_count), d_sp_ptx_values,
          d_sp_ptx_metadata, d_sp_ptx_k_columns, d_dense_b, dense_b.cols, d_output);
    }
    cudaError_t launch_error = cudaGetLastError();
    if (launch_error != cudaSuccess) {
      return launch_error;
    }
    if (apply_tc_output_scale) {
      constexpr int scale_threads = 256;
      const int scale_blocks =
          static_cast<int>((device_output_count + scale_threads - 1U) / scale_threads);
      scale_output_kernel<<<scale_blocks, scale_threads, 0, benchmark_stream>>>(
          d_output, device_output_count, format.tc_output_scale);
      return cudaGetLastError();
    }
    return cudaSuccess;
  };

  for (int i = 0; i < warmup; ++i) {
    error = cudaMemsetAsync(d_output, 0, device_output_bytes, benchmark_stream);
    if (error != cudaSuccess) return fail(error, "cudaMemset output warmup");
    error = launch_grouped_kernel();
    if (error != cudaSuccess) return fail(error, "sptc_mma_ptx_grouped warmup launch");
  }
  error = cudaMemsetAsync(d_output, 0, device_output_bytes, benchmark_stream);
  if (error != cudaSuccess) return fail(error, "cudaMemset output before timed launch");
  const bool use_cuda_graph =
      !env_flag_enabled("STCC_SPTC_DISABLE_CUDA_GRAPH");
  if (use_cuda_graph) {
    error = cudaStreamSynchronize(benchmark_stream);
    if (error != cudaSuccess) return fail(error, "cudaStreamSynchronize before graph capture");
    error = cudaStreamBeginCapture(benchmark_stream, cudaStreamCaptureModeThreadLocal);
    if (error != cudaSuccess) return fail(error, "cudaStreamBeginCapture SpTC graph");
    error = launch_grouped_kernel();
    if (error != cudaSuccess) return fail(error, "SpTC graph capture launch");
    error = cudaStreamEndCapture(benchmark_stream, &benchmark_graph);
    if (error != cudaSuccess) return fail(error, "cudaStreamEndCapture SpTC graph");
    error = cudaGraphInstantiate(&benchmark_graph_exec, benchmark_graph, nullptr, nullptr, 0);
    if (error != cudaSuccess) return fail(error, "cudaGraphInstantiate SpTC graph");
  }
  error = cudaEventRecord(start, benchmark_stream);
  if (error != cudaSuccess) return fail(error, "cudaEventRecord start");
  for (int i = 0; i < repeat; ++i) {
    error = use_cuda_graph
                ? cudaGraphLaunch(benchmark_graph_exec, benchmark_stream)
                : launch_grouped_kernel();
    if (error != cudaSuccess) return fail(error, "sptc_mma_ptx_grouped timed launch");
  }
  error = cudaEventRecord(stop, benchmark_stream);
  if (error != cudaSuccess) return fail(error, "cudaEventRecord stop");
  error = cudaEventSynchronize(stop);
  if (error != cudaSuccess) return fail(error, "cudaEventSynchronize stop");
  error = cudaEventElapsedTime(&result.elapsed_ms, start, stop);
  if (error != cudaSuccess) return fail(error, "cudaEventElapsedTime");
  result.elapsed_ms /= static_cast<float>(repeat);
  if (use_window_n32 && device_output_rows != static_cast<size_t>(output_rows)) {
    std::vector<float> padded_output(device_output_rows * static_cast<size_t>(dense_b.cols));
    error = cudaMemcpy(padded_output.data(), d_output, device_output_bytes,
                       cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy padded output");
    for (int row = 0; row < output_rows; ++row) {
      std::copy_n(padded_output.data() + static_cast<size_t>(row) * dense_b.cols,
                  static_cast<size_t>(dense_b.cols),
                  output->data() + static_cast<size_t>(row) * dense_b.cols);
    }
  } else {
    error = cudaMemcpy(output->data(), d_output, logical_output_bytes, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy output");
  }

  cudaFree(d_tasks);
  cudaFree(d_sp_task_ids);
  cudaFree(d_sp_group_offsets);
  cudaFree(d_padded_tc_block_ranges);
  cudaFree(d_sp_ptx_values);
  cudaFree(d_sp_ptx_metadata);
  cudaFree(d_sp_ptx_k_columns);
  cudaFree(d_sp_ptx_k_columns_packed16);
  cudaFree(d_dense_b);
  cudaFree(d_output);
  if (benchmark_graph_exec != nullptr) cudaGraphExecDestroy(benchmark_graph_exec);
  if (benchmark_graph != nullptr) cudaGraphDestroy(benchmark_graph);
  cudaStreamDestroy(benchmark_stream);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  result.ok = true;
  result.message = "ok: mma.sp.sync PTX grouped";
  return result;
}

CudaRunResult run_vector_row_tc(const DualBitTCF& format,
                                const DenseMatrix& dense_b,
                                int output_rows,
                                std::vector<float>* output,
                                int repeat) {
  CudaRunResult result;
  result.available = true;
  if (output == nullptr) {
    result.message = "output pointer is null";
    return result;
  }
  output->assign(static_cast<size_t>(output_rows) * dense_b.cols, 0.0F);
#if !STCC_HAS_VECTOR_ROW_TC
  result.available = false;
  result.message = "vector-row tensor-core backend was not built";
  return result;
#else
  if (!has_vector_row_tc_storage(format)) {
    result.available = false;
    result.message = "vector-row tensor-core storage is empty";
    return result;
  }
  if (format.vector_row_length != 8 && format.vector_row_length != 16) {
    result.message = "vector-row tensor-core backend supports vector length 8 or 16";
    return result;
  }
  if (dense_b.cols < 64 || dense_b.cols % 64 != 0) {
    result.message = "vector-row tensor-core backend requires N divisible by 64";
    return result;
  }
  repeat = std::max(1, repeat);

  const int vector_rows =
      static_cast<int>(format.vector_row_offsets.empty() ? 0
                                                         : format.vector_row_offsets.size() - 1U);
  const int padded_output_rows = vector_rows * format.vector_row_length;
  int* d_row_indices = nullptr;
  int* d_row_offsets = nullptr;
  int* d_col_idx = nullptr;
  half* d_values = nullptr;
  half* d_dense_b = nullptr;
  float* d_output = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;

  std::vector<int> row_indices(static_cast<size_t>(std::max(0, vector_rows)));
  for (int row = 0; row < vector_rows; ++row) {
    row_indices[static_cast<size_t>(row)] = row;
  }
  std::vector<half> values_half(format.vector_values.size());
  for (size_t i = 0; i < format.vector_values.size(); ++i) {
    values_half[i] = __float2half(format.vector_values[i]);
  }
  std::vector<half> dense_b_half(dense_b.values.size());
  for (size_t i = 0; i < dense_b.values.size(); ++i) {
    dense_b_half[i] = __float2half(dense_b.values[i]);
  }

  const size_t row_index_bytes = row_indices.size() * sizeof(int);
  const size_t row_offset_bytes = format.vector_row_offsets.size() * sizeof(int);
  const size_t col_bytes = format.vector_col_idx.size() * sizeof(int);
  const size_t value_bytes = values_half.size() * sizeof(half);
  const size_t dense_bytes = dense_b_half.size() * sizeof(half);
  const size_t output_bytes =
      static_cast<size_t>(padded_output_rows) * dense_b.cols * sizeof(float);
  const size_t output_count = static_cast<size_t>(padded_output_rows) * dense_b.cols;
  const bool apply_tc_output_scale = format.tc_output_scale != 1.0F;

  auto fail = [&](cudaError_t error, const char* action) {
    result.message = cuda_error_message(error, action);
    cudaFree(d_row_indices);
    cudaFree(d_row_offsets);
    cudaFree(d_col_idx);
    cudaFree(d_values);
    cudaFree(d_dense_b);
    cudaFree(d_output);
    if (start != nullptr) cudaEventDestroy(start);
    if (stop != nullptr) cudaEventDestroy(stop);
    return result;
  };

  cudaError_t error = cudaMalloc(&d_row_indices, row_index_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc vector row indices");
  error = cudaMalloc(&d_row_offsets, row_offset_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc vector row offsets");
  error = cudaMalloc(&d_col_idx, col_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc vector col_idx");
  error = cudaMalloc(&d_values, value_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc vector values");
  error = cudaMalloc(&d_dense_b, dense_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc vector dense B");
  error = cudaMalloc(&d_output, output_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc vector output");

  error = cudaMemcpy(d_row_indices, row_indices.data(), row_index_bytes, cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy vector row indices");
  error = cudaMemcpy(d_row_offsets, format.vector_row_offsets.data(), row_offset_bytes,
                     cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy vector row offsets");
  error = cudaMemcpy(d_col_idx, format.vector_col_idx.data(), col_bytes, cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy vector col_idx");
  error = cudaMemcpy(d_values, values_half.data(), value_bytes, cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy vector values");
  error = cudaMemcpy(d_dense_b, dense_b_half.data(), dense_bytes, cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy vector dense B");
  error = cudaMemset(d_output, 0, output_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMemset vector output");

  error = cudaEventCreate(&start);
  if (error != cudaSuccess) return fail(error, "cudaEventCreate start");
  error = cudaEventCreate(&stop);
  if (error != cudaSuccess) return fail(error, "cudaEventCreate stop");

  auto launch = [&]() -> cudaError_t {
    const cudaError_t launch_error =
        spmm::SSpMM(vector_rows, format.vector_row_length, dense_b.cols, dense_b.rows,
                    d_row_indices, d_row_offsets, d_col_idx, d_values, d_dense_b, d_output);
    if (launch_error != cudaSuccess) {
      return launch_error;
    }
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
      return error;
    }
    if (apply_tc_output_scale) {
      constexpr int scale_threads = 256;
      const int scale_blocks =
          static_cast<int>((output_count + scale_threads - 1U) / scale_threads);
      scale_output_kernel<<<scale_blocks, scale_threads>>>(
          d_output, output_count, format.tc_output_scale);
      return cudaGetLastError();
    }
    return cudaSuccess;
  };

  for (int warmup = 0; warmup < std::min(5, repeat); ++warmup) {
    error = cudaMemset(d_output, 0, output_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMemset vector output warmup");
    error = launch();
    if (error != cudaSuccess) return fail(error, "vector-row tensor-core warmup launch");
  }
  error = cudaMemset(d_output, 0, output_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMemset vector output before timed launch");
  error = cudaEventRecord(start);
  if (error != cudaSuccess) return fail(error, "cudaEventRecord start");
  for (int i = 0; i < repeat; ++i) {
    error = launch();
    if (error != cudaSuccess) return fail(error, "vector-row tensor-core timed launch");
  }
  error = cudaEventRecord(stop);
  if (error != cudaSuccess) return fail(error, "cudaEventRecord stop");
  error = cudaEventSynchronize(stop);
  if (error != cudaSuccess) return fail(error, "cudaEventSynchronize stop");
  error = cudaEventElapsedTime(&result.elapsed_ms, start, stop);
  if (error != cudaSuccess) return fail(error, "cudaEventElapsedTime");
  result.elapsed_ms /= static_cast<float>(repeat);

  std::vector<float> padded_output(static_cast<size_t>(padded_output_rows) * dense_b.cols);
  error = cudaMemcpy(padded_output.data(), d_output, output_bytes, cudaMemcpyDeviceToHost);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy vector output");
  for (int row = 0; row < output_rows; ++row) {
    std::copy_n(padded_output.data() + static_cast<size_t>(row) * dense_b.cols, dense_b.cols,
                output->data() + static_cast<size_t>(row) * dense_b.cols);
  }

  cudaFree(d_row_indices);
  cudaFree(d_row_offsets);
  cudaFree(d_col_idx);
  cudaFree(d_values);
  cudaFree(d_dense_b);
  cudaFree(d_output);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  result.ok = true;
  result.message = "ok: vector-row tensor-core";
  return result;
#endif
}

CudaRunResult run_tf32_window_tc(const DualBitTCF& format,
                                 const DenseMatrix& dense_b,
                                 int output_rows,
                                 std::vector<float>* output,
                                 int repeat) {
  CudaRunResult result;
  result.available = true;
  if (output == nullptr) {
    result.message = "output pointer is null";
    return result;
  }

  output->assign(static_cast<size_t>(output_rows) * dense_b.cols, 0.0F);
  if (output_rows <= 0 || dense_b.cols <= 0) {
    result.ok = true;
    result.message = "empty output";
    return result;
  }
  if (!has_tf32_window_tc_storage(format)) {
    result.available = false;
    result.message = "TF32 window tensor-core storage is empty";
    return result;
  }
  if (dense_b.cols < 32 || dense_b.cols > 512 || dense_b.cols % 32 != 0) {
    result.message = "TF32 window tensor-core backend requires N in [32, 512] and divisible by 32";
    return result;
  }
  const bool use_u16_columns = !format.tf32_columns_u16.empty();
  const size_t expected_column_count = format.tf32_masks.size() * 8U;
  const size_t actual_column_count =
      use_u16_columns ? format.tf32_columns_u16.size() : format.tf32_columns.size();
  if (format.tf32_tile_offsets.size() != format.tf32_masks.size() + 1U ||
      actual_column_count != expected_column_count) {
    result.message = "TF32 window tensor-core storage is inconsistent";
    return result;
  }

  repeat = std::max(1, repeat);
  const int window_count = static_cast<int>(format.tf32_window_offsets.size() - 1U);
  const int adaptive_imbalance_degree =
      dense_b.cols == 128 ? tf32_window_imbalance_degree(format.tf32_window_offsets) : 0;
  const bool should_build_adaptive_groups =
      should_build_tf32_adaptive_groups_n128(format, dense_b.cols, adaptive_imbalance_degree);
  Tf32AdaptiveGroups adaptive_groups;
  if (should_build_adaptive_groups) {
    adaptive_groups = build_tf32_adaptive_groups(format, adaptive_imbalance_degree);
  }
  const bool use_adaptive_groups =
      should_build_adaptive_groups && adaptive_groups.group_offsets.size() > 2U;
  uint32_t* d_window_offsets = nullptr;
  uint32_t* d_group_offsets = nullptr;
  uint32_t* d_tile_row_bases = nullptr;
  uint16_t* d_tile_window_ids = nullptr;
  uint32_t* d_tile_offsets = nullptr;
  uint32_t* d_columns = nullptr;
  uint16_t* d_columns_u16 = nullptr;
  uint64_t* d_masks = nullptr;
  float* d_values = nullptr;
  float* d_dense_b = nullptr;
  float* d_output = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;

  const size_t window_offset_bytes = format.tf32_window_offsets.size() * sizeof(uint32_t);
  const size_t group_offset_bytes = adaptive_groups.group_offsets.size() * sizeof(uint32_t);
  const size_t tile_row_base_bytes = adaptive_groups.tile_row_bases.size() * sizeof(uint32_t);
  const size_t tile_window_id_bytes = adaptive_groups.tile_window_ids.size() * sizeof(uint16_t);
  const size_t tile_offset_bytes = format.tf32_tile_offsets.size() * sizeof(uint32_t);
  const size_t column_bytes =
      use_u16_columns ? format.tf32_columns_u16.size() * sizeof(uint16_t)
                      : format.tf32_columns.size() * sizeof(uint32_t);
  const size_t mask_bytes = format.tf32_masks.size() * sizeof(uint64_t);
  const size_t value_bytes = format.tf32_values.size() * sizeof(float);
  const size_t dense_bytes = dense_b.values.size() * sizeof(float);
  const size_t output_bytes =
      static_cast<size_t>(output_rows) * dense_b.cols * sizeof(float);
  const bool use_packed_dense_b = tf32_window_tc_should_pack_dense_b(format, dense_b.cols);
  std::vector<float> packed_dense_b;
  if (use_packed_dense_b) {
    packed_dense_b.assign(dense_b.values.size(), 0.0F);
    for (int row = 0; row < dense_b.rows; ++row) {
      const size_t input_base = static_cast<size_t>(row) * dense_b.cols;
      for (int warp = 0; warp < 4; ++warp) {
        const size_t packed_base = (static_cast<size_t>(row) * 4U + warp) * 32U;
        const int warp_base_col = warp * 32;
        for (int group = 0; group < 8; ++group) {
          const size_t out = packed_base + static_cast<size_t>(group) * 4U;
          packed_dense_b[out + 0U] = dense_b.values[input_base + warp_base_col + group];
          packed_dense_b[out + 1U] = dense_b.values[input_base + warp_base_col + group + 8];
          packed_dense_b[out + 2U] = dense_b.values[input_base + warp_base_col + group + 16];
          packed_dense_b[out + 3U] = dense_b.values[input_base + warp_base_col + group + 24];
        }
      }
    }
  }

  auto fail = [&](cudaError_t error, const char* action) {
    result.message = cuda_error_message(error, action);
    cudaFree(d_window_offsets);
    cudaFree(d_group_offsets);
    cudaFree(d_tile_row_bases);
    cudaFree(d_tile_window_ids);
    cudaFree(d_tile_offsets);
    cudaFree(d_columns);
    cudaFree(d_columns_u16);
    cudaFree(d_masks);
    cudaFree(d_values);
    cudaFree(d_dense_b);
    cudaFree(d_output);
    if (start != nullptr) cudaEventDestroy(start);
    if (stop != nullptr) cudaEventDestroy(stop);
    return result;
  };

  cudaError_t error = cudaMalloc(&d_window_offsets, window_offset_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc TF32 window offsets");
  if (use_adaptive_groups) {
    error = cudaMalloc(&d_group_offsets, group_offset_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc TF32 adaptive group offsets");
    if (adaptive_groups.use_compact_window_ids) {
      error = cudaMalloc(&d_tile_window_ids, tile_window_id_bytes);
      if (error != cudaSuccess) return fail(error, "cudaMalloc TF32 adaptive tile window ids");
    } else {
      error = cudaMalloc(&d_tile_row_bases, tile_row_base_bytes);
      if (error != cudaSuccess) return fail(error, "cudaMalloc TF32 adaptive tile row bases");
    }
  }
  error = cudaMalloc(&d_tile_offsets, tile_offset_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc TF32 tile offsets");
  if (use_u16_columns) {
    error = cudaMalloc(&d_columns_u16, column_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc TF32 u16 columns");
  } else {
    error = cudaMalloc(&d_columns, column_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc TF32 columns");
  }
  error = cudaMalloc(&d_masks, mask_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc TF32 masks");
  if (value_bytes > 0U) {
    error = cudaMalloc(&d_values, value_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc TF32 values");
  }
  error = cudaMalloc(&d_dense_b, dense_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc TF32 dense B");
  error = cudaMalloc(&d_output, output_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc TF32 output");

  error = cudaMemcpy(d_window_offsets, format.tf32_window_offsets.data(), window_offset_bytes,
                     cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy TF32 window offsets");
  if (use_adaptive_groups) {
    error = cudaMemcpy(d_group_offsets, adaptive_groups.group_offsets.data(), group_offset_bytes,
                       cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy TF32 adaptive group offsets");
    if (adaptive_groups.use_compact_window_ids) {
      error = cudaMemcpy(d_tile_window_ids, adaptive_groups.tile_window_ids.data(),
                         tile_window_id_bytes, cudaMemcpyHostToDevice);
      if (error != cudaSuccess) return fail(error, "cudaMemcpy TF32 adaptive tile window ids");
    } else {
      error = cudaMemcpy(d_tile_row_bases, adaptive_groups.tile_row_bases.data(),
                         tile_row_base_bytes, cudaMemcpyHostToDevice);
      if (error != cudaSuccess) return fail(error, "cudaMemcpy TF32 adaptive tile row bases");
    }
  }
  error = cudaMemcpy(d_tile_offsets, format.tf32_tile_offsets.data(), tile_offset_bytes,
                     cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy TF32 tile offsets");
  if (use_u16_columns) {
    error = cudaMemcpy(d_columns_u16, format.tf32_columns_u16.data(), column_bytes,
                       cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy TF32 u16 columns");
  } else {
    error = cudaMemcpy(d_columns, format.tf32_columns.data(), column_bytes,
                       cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy TF32 columns");
  }
  error = cudaMemcpy(d_masks, format.tf32_masks.data(), mask_bytes, cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy TF32 masks");
  if (value_bytes > 0U) {
    error = cudaMemcpy(d_values, format.tf32_values.data(), value_bytes,
                       cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy TF32 values");
  }
  error = cudaMemcpy(d_dense_b,
                     use_packed_dense_b ? packed_dense_b.data() : dense_b.values.data(),
                     dense_bytes, cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy TF32 dense B");
  error = cudaMemset(d_output, 0, output_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMemset TF32 output");

  error = cudaEventCreate(&start);
  if (error != cudaSuccess) return fail(error, "cudaEventCreate start");
  error = cudaEventCreate(&stop);
  if (error != cudaSuccess) return fail(error, "cudaEventCreate stop");

  auto launch = [&]() -> cudaError_t {
    const dim3 block(32U, static_cast<unsigned>(dense_b.cols / 32), 1U);
    if (use_adaptive_groups) {
      const dim3 grid(static_cast<unsigned>(adaptive_groups.group_offsets.size() - 1U));
      if (adaptive_groups.use_compact_window_ids) {
        if (use_u16_columns) {
          if (use_packed_dense_b) {
            tf32_window_tc_adaptive_kernel<true, true><<<grid, block>>>(
                d_group_offsets, nullptr, d_tile_window_ids, d_tile_offsets, d_columns_u16,
                d_masks, d_values, d_dense_b, output_rows, dense_b.rows, dense_b.cols,
                d_output);
          } else {
            tf32_window_tc_adaptive_kernel<true, false><<<grid, block>>>(
                d_group_offsets, nullptr, d_tile_window_ids, d_tile_offsets, d_columns_u16,
                d_masks, d_values, d_dense_b, output_rows, dense_b.rows, dense_b.cols,
                d_output);
          }
        } else {
          if (use_packed_dense_b) {
            tf32_window_tc_adaptive_kernel<true, true><<<grid, block>>>(
                d_group_offsets, nullptr, d_tile_window_ids, d_tile_offsets, d_columns, d_masks,
                d_values, d_dense_b, output_rows, dense_b.rows, dense_b.cols, d_output);
          } else {
            tf32_window_tc_adaptive_kernel<true, false><<<grid, block>>>(
                d_group_offsets, nullptr, d_tile_window_ids, d_tile_offsets, d_columns, d_masks,
                d_values, d_dense_b, output_rows, dense_b.rows, dense_b.cols, d_output);
          }
        }
      } else {
        if (use_u16_columns) {
          if (use_packed_dense_b) {
            tf32_window_tc_adaptive_kernel<false, true><<<grid, block>>>(
                d_group_offsets, d_tile_row_bases, nullptr, d_tile_offsets, d_columns_u16,
                d_masks, d_values, d_dense_b, output_rows, dense_b.rows, dense_b.cols,
                d_output);
          } else {
            tf32_window_tc_adaptive_kernel<false, false><<<grid, block>>>(
                d_group_offsets, d_tile_row_bases, nullptr, d_tile_offsets, d_columns_u16,
                d_masks, d_values, d_dense_b, output_rows, dense_b.rows, dense_b.cols,
                d_output);
          }
        } else {
          if (use_packed_dense_b) {
            tf32_window_tc_adaptive_kernel<false, true><<<grid, block>>>(
                d_group_offsets, d_tile_row_bases, nullptr, d_tile_offsets, d_columns, d_masks,
                d_values, d_dense_b, output_rows, dense_b.rows, dense_b.cols, d_output);
          } else {
            tf32_window_tc_adaptive_kernel<false, false><<<grid, block>>>(
                d_group_offsets, d_tile_row_bases, nullptr, d_tile_offsets, d_columns, d_masks,
                d_values, d_dense_b, output_rows, dense_b.rows, dense_b.cols, d_output);
          }
        }
      }
    } else {
      const dim3 grid(static_cast<unsigned>(window_count));
      if (use_u16_columns) {
        if (use_packed_dense_b) {
          tf32_window_tc_kernel<true><<<grid, block>>>(
              d_window_offsets, d_tile_offsets, d_columns_u16, d_masks, d_values, d_dense_b,
              output_rows, dense_b.rows, dense_b.cols, d_output);
        } else {
          tf32_window_tc_kernel<false><<<grid, block>>>(
              d_window_offsets, d_tile_offsets, d_columns_u16, d_masks, d_values, d_dense_b,
              output_rows, dense_b.rows, dense_b.cols, d_output);
        }
      } else {
        if (use_packed_dense_b) {
          tf32_window_tc_kernel<true><<<grid, block>>>(
              d_window_offsets, d_tile_offsets, d_columns, d_masks, d_values, d_dense_b,
              output_rows, dense_b.rows, dense_b.cols, d_output);
        } else {
          tf32_window_tc_kernel<false><<<grid, block>>>(
              d_window_offsets, d_tile_offsets, d_columns, d_masks, d_values, d_dense_b,
              output_rows, dense_b.rows, dense_b.cols, d_output);
        }
      }
    }
    return cudaGetLastError();
  };

  for (int warmup = 0; warmup < std::min(5, repeat); ++warmup) {
    error = cudaMemset(d_output, 0, output_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMemset TF32 warmup output");
    error = launch();
    if (error != cudaSuccess) return fail(error, "TF32 window warmup launch");
  }
  error = cudaMemset(d_output, 0, output_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMemset TF32 timed output");
  error = cudaEventRecord(start);
  if (error != cudaSuccess) return fail(error, "cudaEventRecord start");
  for (int i = 0; i < repeat; ++i) {
    error = launch();
    if (error != cudaSuccess) return fail(error, "TF32 window timed launch");
  }
  error = cudaEventRecord(stop);
  if (error != cudaSuccess) return fail(error, "cudaEventRecord stop");
  error = cudaEventSynchronize(stop);
  if (error != cudaSuccess) return fail(error, "cudaEventSynchronize stop");
  error = cudaEventElapsedTime(&result.elapsed_ms, start, stop);
  if (error != cudaSuccess) return fail(error, "cudaEventElapsedTime");
  result.elapsed_ms /= static_cast<float>(repeat);

  error = cudaMemset(d_output, 0, output_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMemset TF32 final output");
  error = launch();
  if (error != cudaSuccess) return fail(error, "TF32 window final launch");
  error = cudaMemcpy(output->data(), d_output, output_bytes, cudaMemcpyDeviceToHost);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy TF32 output");

  cudaFree(d_window_offsets);
  cudaFree(d_group_offsets);
  cudaFree(d_tile_row_bases);
  cudaFree(d_tile_window_ids);
  cudaFree(d_tile_offsets);
  cudaFree(d_columns);
  cudaFree(d_columns_u16);
  cudaFree(d_masks);
  cudaFree(d_values);
  cudaFree(d_dense_b);
  cudaFree(d_output);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  result.ok = true;
  result.message = use_adaptive_groups ? "ok: adaptive TF32 window tensor-core"
                                       : "ok: TF32 window tensor-core";
  return result;
}

namespace {

bool selected_cuda_rows_are_sorted(const DualBitTCF& format) {
  for (const uint32_t task_id : format.cuda_task_ids) {
    if (task_id >= format.tasks.size()) {
      return false;
    }
    const TaskDesc& task = format.tasks[task_id];
    if (task.row_span <= 1U) {
      continue;
    }
    const size_t begin = task.row_id_offset;
    const size_t count = task.nnz_count;
    if (begin > format.cuda_row_id_local.size() ||
        count > format.cuda_row_id_local.size() - begin) {
      return false;
    }
    uint16_t previous = 0U;
    for (size_t local = 0; local < count; ++local) {
      const uint16_t row = format.cuda_row_id_local[begin + local];
      if (row >= task.row_span || (local != 0U && row < previous)) {
        return false;
      }
      previous = row;
    }
  }
  return true;
}

HybridFusedLayout build_hybrid_fused_layout(const DualBitTCF& format) {
  HybridFusedLayout layout;
  if (format.decision_reason != "panel_hybrid_fused" ||
      format.sp_task_ids.empty() || format.cuda_task_ids.empty()) {
    return layout;
  }

  std::unordered_map<uint32_t, size_t> window_by_row_base;
  for (uint32_t begin = 0; begin < format.sp_task_ids.size();) {
    const uint32_t first_task_id = format.sp_task_ids[begin];
    if (first_task_id >= format.tasks.size()) {
      return {};
    }
    const TaskDesc& first = format.tasks[first_task_id];
    uint32_t end = begin + 1U;
    while (end < format.sp_task_ids.size()) {
      const uint32_t task_id = format.sp_task_ids[end];
      if (task_id >= format.tasks.size() ||
          format.tasks[task_id].row_base != first.row_base) {
        break;
      }
      if (format.tasks[task_id].row_span != first.row_span) {
        return {};
      }
      ++end;
    }
    if (!layout.windows.empty() &&
        first.row_base <= layout.windows.back().row_base) {
      return {};
    }
    HybridWindowDesc window;
    window.row_base = first.row_base;
    window.row_span = first.row_span;
    window.sp_begin = begin;
    window.sp_end = end;
    window.residual_row_offsets_base = static_cast<uint32_t>(
        layout.residual_row_offsets.size());
    window_by_row_base.emplace(window.row_base, layout.windows.size());
    layout.windows.push_back(window);
    layout.residual_row_offsets.resize(
        layout.residual_row_offsets.size() + 17U, 0U);
    begin = end;
  }

  std::vector<std::vector<uint32_t>> cuda_tasks(layout.windows.size());
  for (const uint32_t task_id : format.cuda_task_ids) {
    if (task_id >= format.tasks.size()) {
      return {};
    }
    const TaskDesc& task = format.tasks[task_id];
    const auto window = window_by_row_base.find(task.row_base);
    if (window == window_by_row_base.end() ||
        task.row_span != layout.windows[window->second].row_span) {
      return {};
    }
    cuda_tasks[window->second].push_back(task_id);
  }

  const size_t cuda_count = cuda_storage_count(format);
  const int* cuda_columns = cuda_col_idx_data(format);
  const float* cuda_values = cuda_values_data(format);
  for (size_t window_index = 0; window_index < layout.windows.size();
       ++window_index) {
    std::array<std::vector<std::pair<int, float>>, 16> rows;
    const HybridWindowDesc& window = layout.windows[window_index];
    for (const uint32_t task_id : cuda_tasks[window_index]) {
      const TaskDesc& task = format.tasks[task_id];
      if (static_cast<uint64_t>(task.index_offset) + task.nnz_count >
              cuda_count ||
          (task.row_span > 1U &&
           static_cast<uint64_t>(task.row_id_offset) + task.nnz_count >
               format.cuda_row_id_local.size())) {
        return {};
      }
      for (uint32_t local = 0; local < task.nnz_count; ++local) {
        const uint16_t row =
            task.row_span == 1U
                ? 0U
                : format.cuda_row_id_local[task.row_id_offset + local];
        if (row >= task.row_span || row >= rows.size()) {
          return {};
        }
        const size_t offset = task.index_offset + local;
        rows[row].emplace_back(cuda_columns[offset], cuda_values[offset]);
      }
    }
    for (size_t row = 0; row < rows.size(); ++row) {
      const size_t offset_index = window.residual_row_offsets_base + row;
      if (layout.residual_columns.size() >
          std::numeric_limits<uint32_t>::max()) {
        return {};
      }
      layout.residual_row_offsets[offset_index] =
          static_cast<uint32_t>(layout.residual_columns.size());
      std::stable_sort(rows[row].begin(), rows[row].end(),
                       [](const auto& lhs, const auto& rhs) {
                         return lhs.first < rhs.first;
                       });
      for (const auto& entry : rows[row]) {
        layout.residual_columns.push_back(entry.first);
        layout.residual_values.push_back(entry.second);
      }
    }
    layout.residual_row_offsets[window.residual_row_offsets_base + 16U] =
        static_cast<uint32_t>(layout.residual_columns.size());
    layout.windows[window_index].reserved =
        layout.residual_row_offsets[window.residual_row_offsets_base] !=
                layout.residual_row_offsets[window.residual_row_offsets_base + 16U]
            ? 1U
            : 0U;
  }
  layout.residual_window_count = static_cast<size_t>(std::count_if(
      layout.windows.begin(), layout.windows.end(),
      [](const HybridWindowDesc& window) { return window.reserved != 0U; }));
  const bool aggressive_n32_split =
      format.n_tile == 32 &&
      (env_flag_enabled("STCC_HYBRID_N32_SPLIT_ALL") ||
       env_flag_enabled("STCC_HYBRID_N32_TWO_KERNEL")) &&
      layout.residual_window_count > 0U &&
      layout.residual_window_count < layout.windows.size();
  layout.split_windows = aggressive_n32_split ||
                         (layout.windows.size() >= 4096U &&
                          layout.residual_window_count * 16U <
                              layout.windows.size());
  if (layout.split_windows || format.n_tile != 32) {
    const auto first_clean = std::stable_partition(
        layout.windows.begin(), layout.windows.end(),
        [](const HybridWindowDesc& window) { return window.reserved != 0U; });
    layout.residual_window_count =
        static_cast<size_t>(first_clean - layout.windows.begin());
  } else {
    const size_t block_count =
        static_cast<size_t>((format.stats.rows + 15) / 16);
    layout.contiguous_natural_order =
        layout.windows.size() == block_count &&
        format.padded_tc_block_ranges.size() == block_count * 2U;
    for (size_t block = 0;
         layout.contiguous_natural_order && block < block_count; ++block) {
      const HybridWindowDesc& window = layout.windows[block];
      layout.contiguous_natural_order =
          window.row_base == block * 16U &&
          window.residual_row_offsets_base == block * 17U &&
          window.sp_begin == format.padded_tc_block_ranges[block * 2U] &&
          window.sp_end == format.padded_tc_block_ranges[block * 2U + 1U];
    }
  }
  layout.valid = !layout.windows.empty();
  return layout;
}

}  // namespace

CudaRunResult run_hybrid_sptc_mma_ptx_cuda(const DualBitTCF& format,
                                           const DenseMatrix& dense_b,
                                           int output_rows,
                                           std::vector<float>* output,
                                           int repeat,
                                           int warmup) {
  CudaRunResult result;
  result.available = true;
  if (output == nullptr) {
    result.message = "output pointer is null";
    return result;
  }
  output->assign(static_cast<size_t>(output_rows) * dense_b.cols, 0.0F);
  if (dense_b.cols < 8 || dense_b.cols % 8 != 0) {
    result.message = "hybrid PTX/CUDA path requires N >= 8 and N divisible by 8";
    return result;
  }
  if (repeat < 1) {
    repeat = 1;
  }
  warmup = std::max(0, warmup);
  if (format.sp_task_ids.empty()) {
    CudaFallbackOptions options;
    options.use_warp_tiled = true;
    options.use_row_n32_warp = dense_b.cols == 32;
    options.use_row_n128_shared = dense_b.cols == 128;
    return run_cuda_fallback(format, dense_b, output_rows, output, options,
                             repeat, warmup);
  }
  if (format.sp_ptx_values.size() < format.sp_task_ids.size() * 128U ||
      format.sp_ptx_metadata.size() < format.sp_task_ids.size() * 8U ||
      format.sp_ptx_k_columns.size() < format.sp_task_ids.size() * 16U) {
    result.message = "PTX SpTC layout storage is incomplete";
    return result;
  }
  const bool use_rowsorted_cuda =
      !format.cuda_task_ids.empty() &&
      (dense_b.cols == 32 || dense_b.cols == 128) &&
      selected_cuda_rows_are_sorted(format);
  const HybridFusedLayout fused_layout =
      (dense_b.cols == 32 || dense_b.cols == 128)
          ? build_hybrid_fused_layout(format)
          : HybridFusedLayout{};
  const bool use_fused_windows = fused_layout.valid;
  const bool split_fused_windows =
      use_fused_windows && fused_layout.split_windows;
  const bool use_contiguous_fused_n32 =
      use_fused_windows && dense_b.cols == 32 &&
      fused_layout.contiguous_natural_order;
  const size_t n32_block_count = static_cast<size_t>((output_rows + 15) / 16);
  const bool use_two_kernel_n32 =
      use_fused_windows && dense_b.cols == 32 &&
      env_flag_enabled("STCC_HYBRID_N32_TWO_KERNEL") &&
      format.padded_tc_block_ranges.size() == n32_block_count * 2U;
  const bool use_two_kernel_n128 =
      use_fused_windows && dense_b.cols == 128 &&
      env_flag_enabled("STCC_HYBRID_N128_TWO_KERNEL");
  const bool use_fused_packed_columns =
      use_fused_windows && dense_b.cols == 32 && dense_b.rows <= 65536 &&
      format.sp_ptx_k_columns_packed16.size() ==
          format.sp_task_ids.size() * 8U;

  std::vector<uint32_t> sp_group_offsets;
  sp_group_offsets.reserve(format.sp_task_ids.size() + 1U);
  sp_group_offsets.push_back(0U);
  uint32_t previous_row_base = format.tasks[format.sp_task_ids.front()].row_base;
  for (uint32_t index = 1; index < static_cast<uint32_t>(format.sp_task_ids.size()); ++index) {
    const uint32_t row_base = format.tasks[format.sp_task_ids[index]].row_base;
    if (row_base != previous_row_base) {
      sp_group_offsets.push_back(index);
      previous_row_base = row_base;
    }
  }
  sp_group_offsets.push_back(static_cast<uint32_t>(format.sp_task_ids.size()));

  TaskDesc* d_tasks = nullptr;
  uint32_t* d_cuda_task_ids = nullptr;
  uint32_t* d_sp_task_ids = nullptr;
  uint32_t* d_sp_group_offsets = nullptr;
  HybridWindowDesc* d_fused_windows = nullptr;
  uint32_t* d_fused_block_ranges = nullptr;
  uint32_t* d_fused_row_offsets = nullptr;
  int* d_col_idx = nullptr;
  float* d_values = nullptr;
  uint16_t* d_row_id_local = nullptr;
  float* d_dense_b_float = nullptr;
  half* d_dense_b_half = nullptr;
  half* d_sp_ptx_values = nullptr;
  uint32_t* d_sp_ptx_metadata = nullptr;
  uint32_t* d_sp_ptx_k_columns = nullptr;
  uint32_t* d_sp_ptx_k_columns_packed16 = nullptr;
  float* d_output = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  cudaStream_t benchmark_stream = nullptr;
  cudaGraph_t benchmark_graph = nullptr;
  cudaGraphExec_t benchmark_graph_exec = nullptr;

  std::vector<half> sp_ptx_values_half(format.sp_ptx_values.size());
  for (size_t i = 0; i < format.sp_ptx_values.size(); ++i) {
    sp_ptx_values_half[i] = __float2half(format.sp_ptx_values[i]);
  }
  std::vector<half> dense_b_half(dense_b.values.size());
  for (size_t i = 0; i < dense_b.values.size(); ++i) {
    dense_b_half[i] = __float2half(dense_b.values[i]);
  }

  const size_t task_bytes = format.tasks.size() * sizeof(TaskDesc);
  const size_t cuda_task_id_bytes = format.cuda_task_ids.size() * sizeof(uint32_t);
  const size_t sp_task_id_bytes = format.sp_task_ids.size() * sizeof(uint32_t);
  const size_t sp_group_count = sp_group_offsets.size() - 1U;
  const size_t sp_group_offset_bytes = sp_group_offsets.size() * sizeof(uint32_t);
  const size_t fused_window_bytes =
      fused_layout.windows.size() * sizeof(HybridWindowDesc);
  const size_t fused_block_range_bytes =
      (use_contiguous_fused_n32 || use_two_kernel_n32)
          ? format.padded_tc_block_ranges.size() * sizeof(uint32_t)
          : 0U;
  const size_t fused_row_offset_bytes =
      fused_layout.residual_row_offsets.size() * sizeof(uint32_t);
  const size_t cuda_count = use_fused_windows
                                ? fused_layout.residual_columns.size()
                                : cuda_storage_count(format);
  const size_t col_bytes = cuda_count * sizeof(int);
  const size_t value_bytes = cuda_count * sizeof(float);
  const size_t row_id_bytes = format.cuda_row_id_local.size() * sizeof(uint16_t);
  const size_t dense_float_bytes = dense_b.values.size() * sizeof(float);
  const size_t dense_half_bytes = dense_b_half.size() * sizeof(half);
  const size_t sp_value_bytes = sp_ptx_values_half.size() * sizeof(half);
  const size_t sp_metadata_bytes = format.sp_ptx_metadata.size() * sizeof(uint32_t);
  const size_t sp_k_col_bytes = format.sp_ptx_k_columns.size() * sizeof(uint32_t);
  const size_t sp_k_col_packed16_bytes =
      format.sp_ptx_k_columns_packed16.size() * sizeof(uint32_t);
  const size_t output_bytes = output->size() * sizeof(float);
  const size_t device_output_bytes =
      use_two_kernel_n32 ? n32_block_count * 16U * 32U * sizeof(float)
                         : output_bytes;

  size_t required_bytes = 0;
  if (!checked_sum_bytes(
          {task_bytes, cuda_task_id_bytes, sp_task_id_bytes,
           sp_group_offset_bytes, fused_window_bytes, fused_block_range_bytes,
           fused_row_offset_bytes, col_bytes, value_bytes, row_id_bytes,
           dense_float_bytes, dense_half_bytes, sp_value_bytes,
           sp_metadata_bytes, sp_k_col_bytes,
           use_fused_packed_columns ? sp_k_col_packed16_bytes : 0U,
           device_output_bytes},
          &required_bytes)) {
    result.message = "OOM_PREVENTED resource=gpu_memory_guard reason=byte_count_overflow";
    return result;
  }
  if (!gpu_memory_guard(required_bytes, &result)) return result;

  auto fail = [&](cudaError_t error, const char* action) {
    result.message = cuda_error_message(error, action);
    cudaFree(d_tasks);
    cudaFree(d_cuda_task_ids);
    cudaFree(d_sp_task_ids);
    cudaFree(d_sp_group_offsets);
    cudaFree(d_fused_windows);
    cudaFree(d_fused_block_ranges);
    cudaFree(d_fused_row_offsets);
    cudaFree(d_col_idx);
    cudaFree(d_values);
    cudaFree(d_row_id_local);
    cudaFree(d_dense_b_float);
    cudaFree(d_dense_b_half);
    cudaFree(d_sp_ptx_values);
    cudaFree(d_sp_ptx_metadata);
    cudaFree(d_sp_ptx_k_columns);
    cudaFree(d_sp_ptx_k_columns_packed16);
    cudaFree(d_output);
    if (benchmark_graph_exec != nullptr) cudaGraphExecDestroy(benchmark_graph_exec);
    if (benchmark_graph != nullptr) cudaGraphDestroy(benchmark_graph);
    if (benchmark_stream != nullptr) cudaStreamDestroy(benchmark_stream);
    if (start != nullptr) cudaEventDestroy(start);
    if (stop != nullptr) cudaEventDestroy(stop);
    return result;
  };

  cudaError_t error = cudaMalloc(&d_tasks, task_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc tasks");
  if (!format.cuda_task_ids.empty()) {
    error = cudaMalloc(&d_cuda_task_ids, cuda_task_id_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc cuda task ids");
  }
  error = cudaMalloc(&d_sp_task_ids, sp_task_id_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc sp task ids");
  error = cudaMalloc(&d_sp_group_offsets, sp_group_offset_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc sp group offsets");
  if (use_fused_windows) {
    error = cudaMalloc(&d_fused_windows, fused_window_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc fused windows");
    if (use_contiguous_fused_n32 || use_two_kernel_n32) {
      error = cudaMalloc(&d_fused_block_ranges, fused_block_range_bytes);
      if (error != cudaSuccess) return fail(error, "cudaMalloc fused block ranges");
    }
    error = cudaMalloc(&d_fused_row_offsets, fused_row_offset_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc fused row offsets");
  }
  error = cudaMalloc(&d_col_idx, col_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc col_idx");
  error = cudaMalloc(&d_values, value_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc values");
  error = cudaMalloc(&d_row_id_local, row_id_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc row ids");
  error = cudaMalloc(&d_dense_b_float, dense_float_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc dense B float");
  error = cudaMalloc(&d_dense_b_half, dense_half_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc dense B half");
  error = cudaMalloc(&d_sp_ptx_values, sp_value_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc sp ptx values");
  error = cudaMalloc(&d_sp_ptx_metadata, sp_metadata_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc sp ptx metadata");
  error = cudaMalloc(&d_sp_ptx_k_columns, sp_k_col_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc sp ptx k columns");
  if (use_fused_packed_columns) {
    error = cudaMalloc(&d_sp_ptx_k_columns_packed16,
                       sp_k_col_packed16_bytes);
    if (error != cudaSuccess) return fail(error, "cudaMalloc packed sp columns");
  }
  error = cudaMalloc(&d_output, device_output_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMalloc output");

  error = cudaMemcpy(d_tasks, format.tasks.data(), task_bytes, cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy tasks");
  if (!format.cuda_task_ids.empty()) {
    error = cudaMemcpy(d_cuda_task_ids, format.cuda_task_ids.data(), cuda_task_id_bytes,
                       cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy cuda task ids");
  }
  error = cudaMemcpy(d_sp_task_ids, format.sp_task_ids.data(), sp_task_id_bytes,
                     cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy sp task ids");
  error = cudaMemcpy(d_sp_group_offsets, sp_group_offsets.data(), sp_group_offset_bytes,
                     cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy sp group offsets");
  if (use_fused_windows) {
    error = cudaMemcpy(d_fused_windows, fused_layout.windows.data(),
                       fused_window_bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy fused windows");
    if (use_contiguous_fused_n32 || use_two_kernel_n32) {
      error = cudaMemcpy(d_fused_block_ranges,
                         format.padded_tc_block_ranges.data(),
                         fused_block_range_bytes, cudaMemcpyHostToDevice);
      if (error != cudaSuccess) return fail(error, "cudaMemcpy fused block ranges");
    }
    error = cudaMemcpy(d_fused_row_offsets,
                       fused_layout.residual_row_offsets.data(),
                       fused_row_offset_bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy fused row offsets");
  }
  const int* host_cuda_columns = use_fused_windows
                                     ? fused_layout.residual_columns.data()
                                     : cuda_col_idx_data(format);
  const float* host_cuda_values = use_fused_windows
                                      ? fused_layout.residual_values.data()
                                      : cuda_values_data(format);
  error = cudaMemcpy(d_col_idx, host_cuda_columns, col_bytes, cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy col_idx");
  error = cudaMemcpy(d_values, host_cuda_values, value_bytes, cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy values");
  error = cudaMemcpy(d_row_id_local, format.cuda_row_id_local.data(), row_id_bytes,
                     cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy row ids");
  error = cudaMemcpy(d_dense_b_float, dense_b.values.data(), dense_float_bytes,
                     cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy dense B float");
  error = cudaMemcpy(d_dense_b_half, dense_b_half.data(), dense_half_bytes,
                     cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy dense B half");
  error = cudaMemcpy(d_sp_ptx_values, sp_ptx_values_half.data(), sp_value_bytes,
                     cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy sp ptx values");
  error = cudaMemcpy(d_sp_ptx_metadata, format.sp_ptx_metadata.data(), sp_metadata_bytes,
                     cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy sp ptx metadata");
  error = cudaMemcpy(d_sp_ptx_k_columns, format.sp_ptx_k_columns.data(), sp_k_col_bytes,
                     cudaMemcpyHostToDevice);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy sp ptx k columns");
  if (use_fused_packed_columns) {
    error = cudaMemcpy(d_sp_ptx_k_columns_packed16,
                       format.sp_ptx_k_columns_packed16.data(),
                       sp_k_col_packed16_bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail(error, "cudaMemcpy packed sp columns");
  }
  error = cudaMemset(d_output, 0, device_output_bytes);
  if (error != cudaSuccess) return fail(error, "cudaMemset output");

  error = cudaEventCreate(&start);
  if (error != cudaSuccess) return fail(error, "cudaEventCreate start");
  error = cudaEventCreate(&stop);
  if (error != cudaSuccess) return fail(error, "cudaEventCreate stop");
  error = cudaStreamCreateWithFlags(&benchmark_stream, cudaStreamNonBlocking);
  if (error != cudaSuccess) return fail(error, "cudaStreamCreate hybrid benchmark");
  if (dense_b.cols == 32) {
    if (use_two_kernel_n32) {
      error = cudaFuncSetAttribute(
          use_fused_packed_columns
              ? reinterpret_cast<const void*>(
                    sptc_mma_ptx_window_n32_padded_packed16_kernel)
              : reinterpret_cast<const void*>(
                    sptc_mma_ptx_window_n32_padded_kernel),
          cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    } else if (use_fused_windows) {
      if (use_contiguous_fused_n32 && use_fused_packed_columns) {
        error = cudaFuncSetAttribute(
            hybrid_fused_window_n32_kernel<true, true, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 0);
      } else if (use_contiguous_fused_n32) {
        error = cudaFuncSetAttribute(
            hybrid_fused_window_n32_kernel<false, true, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 0);
      } else if (use_fused_packed_columns) {
        error = cudaFuncSetAttribute(hybrid_fused_window_n32_kernel<true, true>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 0);
      } else {
        error = cudaFuncSetAttribute(hybrid_fused_window_n32_kernel<false, true>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 0);
      }
    } else if (output_rows % 16 == 0) {
      error = cudaFuncSetAttribute(sptc_mma_ptx_grouped_n32_full_kernel,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    } else {
      error = cudaFuncSetAttribute(sptc_mma_ptx_grouped_n32_kernel,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    }
    if (error != cudaSuccess) return fail(error, "cudaFuncSetAttribute n32 TC kernel");
  } else if (dense_b.cols == 128) {
    if (use_two_kernel_n128) {
      error = cudaFuncSetAttribute(sptc_mma_ptx_grouped_n128_kernel,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    } else if (use_fused_windows) {
      error = cudaFuncSetAttribute(
          hybrid_fused_window_n128_kernel<true>,
          cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    } else {
      error = cudaFuncSetAttribute(sptc_mma_ptx_grouped_n128_kernel,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    }
    if (error != cudaSuccess) return fail(error, "cudaFuncSetAttribute n128 TC kernel");
  }
  auto launch_paths = [&]() -> cudaError_t {
    if (use_two_kernel_n32) {
      const dim3 block(32U, 2U);
      if (use_fused_packed_columns) {
        sptc_mma_ptx_window_n32_padded_packed16_kernel<<<
            static_cast<unsigned>(n32_block_count), block, 0,
            benchmark_stream>>>(
            d_fused_block_ranges, d_sp_ptx_values, d_sp_ptx_metadata,
            d_sp_ptx_k_columns_packed16, d_dense_b_half, d_output);
      } else {
        sptc_mma_ptx_window_n32_padded_kernel<<<
            static_cast<unsigned>(n32_block_count), block, 0,
            benchmark_stream>>>(
            d_fused_block_ranges, d_sp_ptx_values, d_sp_ptx_metadata,
            d_sp_ptx_k_columns, d_dense_b_half, d_output);
      }
      cudaError_t launch_error = cudaGetLastError();
      if (launch_error != cudaSuccess) return launch_error;
      if (fused_layout.residual_window_count > 0U) {
        const dim3 residual_block(32U, 16U);
        hybrid_residual_epilogue_n32_kernel<<<
            static_cast<unsigned>(fused_layout.residual_window_count),
            residual_block, 0, benchmark_stream>>>(
            d_fused_windows,
            static_cast<int>(fused_layout.residual_window_count),
            d_fused_block_ranges, d_col_idx, d_values, d_fused_row_offsets,
            d_dense_b_float, d_output);
      }
    } else if (use_fused_windows && dense_b.cols == 32) {
      const dim3 block(32U, 2U);
      const size_t residual_count = split_fused_windows
                                        ? fused_layout.residual_window_count
                                        : fused_layout.windows.size();
      if (use_contiguous_fused_n32 && use_fused_packed_columns) {
        hybrid_fused_window_n32_kernel<true, true, true><<<
            static_cast<unsigned>(residual_count), block, 0, benchmark_stream>>>(
            nullptr, static_cast<int>(residual_count), d_fused_block_ranges,
            output_rows, d_sp_task_ids, d_sp_ptx_values, d_sp_ptx_metadata,
            d_sp_ptx_k_columns_packed16, d_dense_b_half, d_col_idx, d_values,
            d_fused_row_offsets, d_dense_b_float, d_output);
      } else if (use_contiguous_fused_n32) {
        hybrid_fused_window_n32_kernel<false, true, true><<<
            static_cast<unsigned>(residual_count), block, 0, benchmark_stream>>>(
            nullptr, static_cast<int>(residual_count), d_fused_block_ranges,
            output_rows, d_sp_task_ids, d_sp_ptx_values, d_sp_ptx_metadata,
            d_sp_ptx_k_columns, d_dense_b_half, d_col_idx, d_values,
            d_fused_row_offsets, d_dense_b_float, d_output);
      } else if (use_fused_packed_columns) {
        hybrid_fused_window_n32_kernel<true, true><<<
            static_cast<unsigned>(residual_count), block, 0, benchmark_stream>>>(
            d_fused_windows, static_cast<int>(fused_layout.windows.size()),
            nullptr, output_rows, d_sp_task_ids, d_sp_ptx_values, d_sp_ptx_metadata,
            d_sp_ptx_k_columns_packed16, d_dense_b_half, d_col_idx, d_values,
            d_fused_row_offsets, d_dense_b_float, d_output);
      } else {
        hybrid_fused_window_n32_kernel<false, true><<<
            static_cast<unsigned>(residual_count), block, 0, benchmark_stream>>>(
            d_fused_windows, static_cast<int>(fused_layout.windows.size()),
            nullptr, output_rows, d_sp_task_ids, d_sp_ptx_values, d_sp_ptx_metadata,
            d_sp_ptx_k_columns, d_dense_b_half, d_col_idx, d_values,
            d_fused_row_offsets, d_dense_b_float, d_output);
      }
      if (split_fused_windows && residual_count < fused_layout.windows.size()) {
        const size_t clean_count = fused_layout.windows.size() - residual_count;
        if (use_fused_packed_columns) {
          hybrid_fused_window_n32_kernel<true, false><<<
              static_cast<unsigned>(clean_count), block, 0, benchmark_stream>>>(
              d_fused_windows + residual_count, static_cast<int>(clean_count),
              nullptr, output_rows, d_sp_task_ids, d_sp_ptx_values, d_sp_ptx_metadata,
              d_sp_ptx_k_columns_packed16, d_dense_b_half, d_col_idx, d_values,
              d_fused_row_offsets, d_dense_b_float, d_output);
        } else {
          hybrid_fused_window_n32_kernel<false, false><<<
              static_cast<unsigned>(clean_count), block, 0, benchmark_stream>>>(
              d_fused_windows + residual_count, static_cast<int>(clean_count),
              nullptr, output_rows, d_sp_task_ids, d_sp_ptx_values, d_sp_ptx_metadata,
              d_sp_ptx_k_columns, d_dense_b_half, d_col_idx, d_values,
              d_fused_row_offsets, d_dense_b_float, d_output);
        }
      }
    } else if (use_two_kernel_n128) {
      const dim3 sp_block(32U, 4U);
      sptc_mma_ptx_grouped_n128_kernel<<<
          static_cast<unsigned>(sp_group_count), sp_block, 0,
          benchmark_stream>>>(
          d_tasks, d_sp_task_ids, d_sp_group_offsets,
          static_cast<int>(sp_group_count), d_sp_ptx_values,
          d_sp_ptx_metadata, d_sp_ptx_k_columns, d_dense_b_half,
          dense_b.cols, d_output);
      if (fused_layout.residual_window_count > 0U) {
        const dim3 residual_block(32U, 16U);
        hybrid_residual_epilogue_n128_kernel<<<
            static_cast<unsigned>(fused_layout.residual_window_count),
            residual_block, 0, benchmark_stream>>>(
            d_fused_windows, static_cast<int>(fused_layout.residual_window_count),
            d_col_idx, d_values, d_fused_row_offsets, d_dense_b_float, d_output);
      }
    } else if (use_fused_windows && dense_b.cols == 128) {
      const dim3 block(32U, 4U);
      const size_t residual_count = split_fused_windows
                                        ? fused_layout.residual_window_count
                                        : fused_layout.windows.size();
      hybrid_fused_window_n128_kernel<true><<<
          static_cast<unsigned>(residual_count), block, 0, benchmark_stream>>>(
          d_fused_windows, static_cast<int>(fused_layout.windows.size()),
          d_sp_task_ids, d_sp_ptx_values, d_sp_ptx_metadata,
          d_sp_ptx_k_columns, d_dense_b_half, d_col_idx, d_values,
          d_fused_row_offsets, d_dense_b_float, d_output);
      if (split_fused_windows && residual_count < fused_layout.windows.size()) {
        const size_t clean_count = fused_layout.windows.size() - residual_count;
        hybrid_fused_window_n128_kernel<false><<<
            static_cast<unsigned>(clean_count), block, 0, benchmark_stream>>>(
            d_fused_windows + residual_count, static_cast<int>(clean_count),
            d_sp_task_ids, d_sp_ptx_values, d_sp_ptx_metadata,
            d_sp_ptx_k_columns, d_dense_b_half, d_col_idx, d_values,
            d_fused_row_offsets, d_dense_b_float, d_output);
      }
    } else if (dense_b.cols == 32) {
      const dim3 grid(static_cast<unsigned>(sp_group_count));
      const dim3 block(32U, 2U);
      if (output_rows % 16 == 0) {
        sptc_mma_ptx_grouped_n32_full_kernel<<<grid, block, 0, benchmark_stream>>>(
            d_tasks, d_sp_task_ids, d_sp_group_offsets,
            static_cast<int>(sp_group_count), d_sp_ptx_values,
            d_sp_ptx_metadata, d_sp_ptx_k_columns, d_dense_b_half, dense_b.cols, d_output);
      } else {
        sptc_mma_ptx_grouped_n32_kernel<<<grid, block, 0, benchmark_stream>>>(
            d_tasks, d_sp_task_ids, d_sp_group_offsets,
            static_cast<int>(sp_group_count), d_sp_ptx_values,
            d_sp_ptx_metadata, d_sp_ptx_k_columns, d_dense_b_half, dense_b.cols, d_output);
      }
    } else if (dense_b.cols == 128) {
      const dim3 grid(static_cast<unsigned>(sp_group_count));
      const dim3 block(32U, 4U);
      sptc_mma_ptx_grouped_n128_kernel<<<grid, block, 0, benchmark_stream>>>(
          d_tasks, d_sp_task_ids, d_sp_group_offsets,
          static_cast<int>(sp_group_count), d_sp_ptx_values,
          d_sp_ptx_metadata, d_sp_ptx_k_columns, d_dense_b_half, dense_b.cols, d_output);
    } else {
      const dim3 grid(static_cast<unsigned>(sp_group_count),
                      static_cast<unsigned>(dense_b.cols / 8));
      sptc_mma_ptx_grouped_kernel<<<grid, 32, 0, benchmark_stream>>>(
          d_tasks, d_sp_task_ids, d_sp_group_offsets,
          static_cast<int>(sp_group_count), d_sp_ptx_values,
          d_sp_ptx_metadata, d_sp_ptx_k_columns, d_dense_b_half, dense_b.cols, d_output);
    }
    cudaError_t launch_error = cudaGetLastError();
    if (launch_error != cudaSuccess) return launch_error;

    if (use_fused_windows) {
      return cudaSuccess;
    }

    // SpTC's optimized N=32/N=128 stores overwrite their output tiles. Launch
    // them first, then atomically add CUDA residuals for K-split rows.
    if (!format.cuda_task_ids.empty()) {
      constexpr int warp_threads = 256;
      constexpr int warps_per_block = warp_threads / 32;
      const unsigned task_blocks = static_cast<unsigned>(
          (format.cuda_task_ids.size() + warps_per_block - 1) /
          warps_per_block);
      if (use_rowsorted_cuda && dense_b.cols == 32) {
        cuda_selected_rowsorted_n32_kernel<<<task_blocks, warp_threads, 0, benchmark_stream>>>(
            d_tasks, d_cuda_task_ids,
            static_cast<int>(format.cuda_task_ids.size()), d_col_idx,
            d_values, d_row_id_local, d_dense_b_float, d_output);
      } else if (use_rowsorted_cuda && dense_b.cols == 128) {
        cuda_selected_rowsorted_n128_kernel<<<task_blocks, warp_threads, 0, benchmark_stream>>>(
            d_tasks, d_cuda_task_ids,
            static_cast<int>(format.cuda_task_ids.size()), d_col_idx,
            d_values, d_row_id_local, d_dense_b_float, d_output);
      } else {
        const dim3 cuda_grid(
            task_blocks, static_cast<unsigned>((dense_b.cols + 31) / 32));
        cuda_selected_warp_spmm_kernel<<<cuda_grid, warp_threads, 0, benchmark_stream>>>(
            d_tasks, d_cuda_task_ids,
            static_cast<int>(format.cuda_task_ids.size()), d_col_idx,
            d_values, d_row_id_local, d_dense_b_float, dense_b.cols, d_output);
      }
      launch_error = cudaGetLastError();
      if (launch_error != cudaSuccess) return launch_error;
    }
    return cudaSuccess;
  };

  for (int i = 0; i < warmup; ++i) {
    if (!use_fused_windows) {
      error = cudaMemsetAsync(d_output, 0, output_bytes, benchmark_stream);
      if (error != cudaSuccess) return fail(error, "cudaMemset hybrid warmup output");
    }
    error = launch_paths();
    if (error != cudaSuccess) return fail(error, "hybrid warmup launch");
  }
  error = cudaStreamSynchronize(benchmark_stream);
  if (error != cudaSuccess) return fail(error, "cudaStreamSynchronize hybrid warmup");

  error = cudaStreamBeginCapture(benchmark_stream, cudaStreamCaptureModeThreadLocal);
  if (error != cudaSuccess) return fail(error, "cudaStreamBeginCapture hybrid graph");
  if (!use_fused_windows) {
    error = cudaMemsetAsync(d_output, 0, output_bytes, benchmark_stream);
    if (error != cudaSuccess) return fail(error, "cudaMemset hybrid graph output");
  }
  error = launch_paths();
  if (error != cudaSuccess) return fail(error, "hybrid graph capture launch");
  error = cudaStreamEndCapture(benchmark_stream, &benchmark_graph);
  if (error != cudaSuccess) return fail(error, "cudaStreamEndCapture hybrid graph");
  error = cudaGraphInstantiate(&benchmark_graph_exec, benchmark_graph, nullptr, nullptr, 0);
  if (error != cudaSuccess) return fail(error, "cudaGraphInstantiate hybrid graph");

  error = cudaEventRecord(start, benchmark_stream);
  if (error != cudaSuccess) return fail(error, "cudaEventRecord start");
  for (int i = 0; i < repeat; ++i) {
    error = cudaGraphLaunch(benchmark_graph_exec, benchmark_stream);
    if (error != cudaSuccess) return fail(error, "hybrid measured launch");
  }

  error = cudaEventRecord(stop, benchmark_stream);
  if (error != cudaSuccess) return fail(error, "cudaEventRecord stop");
  error = cudaEventSynchronize(stop);
  if (error != cudaSuccess) return fail(error, "cudaEventSynchronize stop");
  error = cudaEventElapsedTime(&result.elapsed_ms, start, stop);
  if (error != cudaSuccess) return fail(error, "cudaEventElapsedTime");
  result.elapsed_ms /= static_cast<float>(repeat);
  error = cudaMemcpy(output->data(), d_output, output_bytes, cudaMemcpyDeviceToHost);
  if (error != cudaSuccess) return fail(error, "cudaMemcpy output");

  cudaFree(d_tasks);
  cudaFree(d_cuda_task_ids);
  cudaFree(d_sp_task_ids);
  cudaFree(d_sp_group_offsets);
  cudaFree(d_fused_windows);
  cudaFree(d_fused_block_ranges);
  cudaFree(d_fused_row_offsets);
  cudaFree(d_col_idx);
  cudaFree(d_values);
  cudaFree(d_row_id_local);
  cudaFree(d_dense_b_float);
  cudaFree(d_dense_b_half);
  cudaFree(d_sp_ptx_values);
  cudaFree(d_sp_ptx_metadata);
  cudaFree(d_sp_ptx_k_columns);
  cudaFree(d_sp_ptx_k_columns_packed16);
  cudaFree(d_output);
  cudaGraphExecDestroy(benchmark_graph_exec);
  cudaGraphDestroy(benchmark_graph);
  cudaStreamDestroy(benchmark_stream);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  result.ok = true;
  result.message = use_fused_windows
                       ? "ok: fused hybrid window SpTC + CUDA residual"
                   : use_rowsorted_cuda
                       ? "ok: hybrid mma.sp.sync PTX + row-sorted CUDA residual"
                       : "ok: hybrid mma.sp.sync PTX + CUDA fallback";
  return result;
}

CudaRunResult run_cusparse_baseline(const CSRMatrix& csr,
                                    const DenseMatrix& dense_b,
                                    std::vector<float>* output,
                                    bool measure_fair_end_to_end,
                                    int repeat) {
  CudaRunResult result;
  result.available = true;
  if (output == nullptr) {
    result.message = "output pointer is null";
    return result;
  }
  if (csr.cols != dense_b.rows) {
    result.message = "CSR columns must match dense B rows";
    return result;
  }
  if (repeat < 1) {
    repeat = 1;
  }

  // AC-5 fairness: start the host wall-clock BEFORE any device work so the
  // fair end-to-end scope matches what STCC is charged (alloc + descriptor
  // setup + transfers + compute + output clear + cleanup). The kernel-only
  // cudaEvent timing below is preserved unchanged for back-compat.
  const auto fair_start = std::chrono::steady_clock::now();

  output->assign(static_cast<size_t>(csr.rows) * dense_b.cols, 0.0F);
  int* d_row_ptr = nullptr;
  int* d_col_idx = nullptr;
  float* d_values = nullptr;
  float* d_dense_b = nullptr;
  float* d_output = nullptr;
  void* d_buffer = nullptr;
  cusparseHandle_t handle = nullptr;
  cusparseSpMatDescr_t mat_a = nullptr;
  cusparseDnMatDescr_t mat_b = nullptr;
  cusparseDnMatDescr_t mat_c = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;

  const size_t row_ptr_bytes = csr.row_ptr.size() * sizeof(int);
  const size_t col_idx_bytes = csr.col_idx.size() * sizeof(int);
  const size_t value_bytes = csr.values.size() * sizeof(float);
  const size_t dense_bytes = dense_b.values.size() * sizeof(float);
  const size_t output_bytes = output->size() * sizeof(float);

  auto fail_cuda = [&](cudaError_t error, const char* action) {
    result.message = cuda_error_message(error, action);
    cudaFree(d_row_ptr);
    cudaFree(d_col_idx);
    cudaFree(d_values);
    cudaFree(d_dense_b);
    cudaFree(d_output);
    cudaFree(d_buffer);
    if (mat_a != nullptr) cusparseDestroySpMat(mat_a);
    if (mat_b != nullptr) cusparseDestroyDnMat(mat_b);
    if (mat_c != nullptr) cusparseDestroyDnMat(mat_c);
    if (handle != nullptr) cusparseDestroy(handle);
    if (start != nullptr) cudaEventDestroy(start);
    if (stop != nullptr) cudaEventDestroy(stop);
    return result;
  };
  auto fail_cusparse = [&](cusparseStatus_t status, const char* action) {
    result.message = cusparse_error_message(status, action);
    cudaFree(d_row_ptr);
    cudaFree(d_col_idx);
    cudaFree(d_values);
    cudaFree(d_dense_b);
    cudaFree(d_output);
    cudaFree(d_buffer);
    if (mat_a != nullptr) cusparseDestroySpMat(mat_a);
    if (mat_b != nullptr) cusparseDestroyDnMat(mat_b);
    if (mat_c != nullptr) cusparseDestroyDnMat(mat_c);
    if (handle != nullptr) cusparseDestroy(handle);
    if (start != nullptr) cudaEventDestroy(start);
    if (stop != nullptr) cudaEventDestroy(stop);
    return result;
  };

  cudaError_t cuda_error = cudaMalloc(&d_row_ptr, row_ptr_bytes);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaMalloc row ptr");
  cuda_error = cudaMalloc(&d_col_idx, col_idx_bytes);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaMalloc col idx");
  cuda_error = cudaMalloc(&d_values, value_bytes);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaMalloc values");
  cuda_error = cudaMalloc(&d_dense_b, dense_bytes);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaMalloc dense B");
  cuda_error = cudaMalloc(&d_output, output_bytes);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaMalloc output");

  cuda_error = cudaMemcpy(d_row_ptr, csr.row_ptr.data(), row_ptr_bytes, cudaMemcpyHostToDevice);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaMemcpy row ptr");
  cuda_error = cudaMemcpy(d_col_idx, csr.col_idx.data(), col_idx_bytes, cudaMemcpyHostToDevice);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaMemcpy col idx");
  cuda_error = cudaMemcpy(d_values, csr.values.data(), value_bytes, cudaMemcpyHostToDevice);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaMemcpy values");
  cuda_error = cudaMemcpy(d_dense_b, dense_b.values.data(), dense_bytes, cudaMemcpyHostToDevice);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaMemcpy dense B");
  cuda_error = cudaMemset(d_output, 0, output_bytes);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaMemset output");

  cusparseStatus_t sp_status = cusparseCreate(&handle);
  if (sp_status != CUSPARSE_STATUS_SUCCESS) return fail_cusparse(sp_status, "cusparseCreate");
  sp_status = cusparseCreateCsr(&mat_a, csr.rows, csr.cols, csr.nnz, d_row_ptr, d_col_idx,
                                d_values, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
  if (sp_status != CUSPARSE_STATUS_SUCCESS) return fail_cusparse(sp_status, "cusparseCreateCsr");
  sp_status = cusparseCreateDnMat(&mat_b, dense_b.rows, dense_b.cols, dense_b.cols, d_dense_b,
                                  CUDA_R_32F, CUSPARSE_ORDER_ROW);
  if (sp_status != CUSPARSE_STATUS_SUCCESS) return fail_cusparse(sp_status, "cusparseCreateDnMat B");
  sp_status = cusparseCreateDnMat(&mat_c, csr.rows, dense_b.cols, dense_b.cols, d_output,
                                  CUDA_R_32F, CUSPARSE_ORDER_ROW);
  if (sp_status != CUSPARSE_STATUS_SUCCESS) return fail_cusparse(sp_status, "cusparseCreateDnMat C");

  float alpha = 1.0F;
  float beta = 0.0F;
  size_t buffer_size = 0;
  sp_status = cusparseSpMM_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                      CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_a, mat_b,
                                      &beta, mat_c, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT,
                                      &buffer_size);
  if (sp_status != CUSPARSE_STATUS_SUCCESS) {
    return fail_cusparse(sp_status, "cusparseSpMM_bufferSize");
  }
  if (buffer_size > 0) {
    cuda_error = cudaMalloc(&d_buffer, buffer_size);
    if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaMalloc cuSPARSE buffer");
  }

  cuda_error = cudaEventCreate(&start);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaEventCreate start");
  cuda_error = cudaEventCreate(&stop);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaEventCreate stop");
  cuda_error = cudaEventRecord(start);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaEventRecord start");
  sp_status = cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                           CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_a, mat_b, &beta, mat_c,
                           CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, d_buffer);
  if (sp_status != CUSPARSE_STATUS_SUCCESS) return fail_cusparse(sp_status, "cusparseSpMM");
  cuda_error = cudaEventRecord(stop);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaEventRecord stop");
  cuda_error = cudaEventSynchronize(stop);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaEventSynchronize stop");
  cuda_error = cudaEventElapsedTime(&result.elapsed_ms, start, stop);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaEventElapsedTime");

  // AC-1 reuse: when repeat>1, charge the SpMM call R times under the fair
  // scope so the amortization harness can measure (setup once + kernel x R).
  // The kernel-only elapsed_ms above already captured the first call.
  for (int r = 1; r < repeat; ++r) {
    sp_status = cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                             CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_a, mat_b, &beta, mat_c,
                             CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, d_buffer);
    if (sp_status != CUSPARSE_STATUS_SUCCESS) return fail_cusparse(sp_status, "cusparseSpMM repeat");
  }
  if (repeat > 1) {
    cuda_error = cudaDeviceSynchronize();
    if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaDeviceSynchronize repeat");
  }

  cuda_error = cudaMemcpy(output->data(), d_output, output_bytes, cudaMemcpyDeviceToHost);
  if (cuda_error != cudaSuccess) return fail_cuda(cuda_error, "cudaMemcpy output");

  cudaFree(d_row_ptr);
  cudaFree(d_col_idx);
  cudaFree(d_values);
  cudaFree(d_dense_b);
  cudaFree(d_output);
  cudaFree(d_buffer);
  cusparseDestroySpMat(mat_a);
  cusparseDestroyDnMat(mat_b);
  cusparseDestroyDnMat(mat_c);
  cusparseDestroy(handle);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  // AC-5 fairness: close the host wall-clock after ALL device work + cleanup.
  if (measure_fair_end_to_end) {
    const auto fair_stop = std::chrono::steady_clock::now();
    result.fair_end_to_end_ms =
        std::chrono::duration<double, std::milli>(fair_stop - fair_start).count();
  }

  result.ok = true;
  result.message = "ok: cuSPARSE SpMM";
  return result;
}

}  // namespace STCC
