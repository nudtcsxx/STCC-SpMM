#include "STCC/sptc_kernel.hpp"

namespace STCC {

uint32_t encode_sptc_group_metadata(uint8_t row_local, uint8_t group_id, uint8_t pos0,
                                    uint8_t pos1, uint8_t real_mask) {
  if (pos1 < pos0) {
    const uint8_t tmp = pos0;
    pos0 = pos1;
    pos1 = tmp;
  }
  return (static_cast<uint32_t>(row_local & 0x0F) << 13U) |
         (static_cast<uint32_t>(group_id & 0x03) << 11U) |
         (static_cast<uint32_t>(pos0 & 0x03) << 9U) |
         (static_cast<uint32_t>(pos1 & 0x03) << 7U) |
         (static_cast<uint32_t>(real_mask & 0x0F) << 3U) | 0x1U;
}

SpTCGroupMeta decode_sptc_group_metadata(uint32_t metadata) {
  SpTCGroupMeta decoded;
  decoded.valid = (metadata & 0x1U) != 0;
  decoded.real_mask = static_cast<uint8_t>((metadata >> 3U) & 0x0F);
  decoded.pos1 = static_cast<uint8_t>((metadata >> 7U) & 0x03);
  decoded.pos0 = static_cast<uint8_t>((metadata >> 9U) & 0x03);
  decoded.group_id = static_cast<uint8_t>((metadata >> 11U) & 0x03);
  decoded.row_local = static_cast<uint8_t>((metadata >> 13U) & 0x0F);
  return decoded;
}

uint32_t encode_sptc_ptx_metadata_word(const uint8_t pair_positions[16]) {
  uint32_t encoded = 0;
  for (uint32_t i = 0; i < 16; ++i) {
    encoded |= (static_cast<uint32_t>(pair_positions[i] & 0x03U) << (i * 2U));
  }
  return encoded;
}

void decode_sptc_ptx_metadata_word(uint32_t metadata, uint8_t pair_positions[16]) {
  for (uint32_t i = 0; i < 16; ++i) {
    pair_positions[i] = static_cast<uint8_t>((metadata >> (i * 2U)) & 0x03U);
  }
}

uint32_t sptc_group_count_for_task(const TaskDesc& task) {
  return static_cast<uint32_t>(task.row_span) * 4U;
}

uint32_t sptc_value_count_for_task(const TaskDesc& task) {
  return sptc_group_count_for_task(task) * 2U;
}

bool validate_sptc_task_layout(const DualBitTCF& format, const TaskDesc& task,
                               std::string* message) {
  const uint32_t group_count = sptc_group_count_for_task(task);
  const uint32_t value_count = sptc_value_count_for_task(task);
  const uint64_t meta_end = static_cast<uint64_t>(task.meta_offset) + group_count;
  const uint64_t value_end = static_cast<uint64_t>(task.value_offset) + value_count;
  if (meta_end > format.sp_metadata.size()) {
    if (message != nullptr) {
      *message = "SpTC metadata range exceeds sp_metadata storage";
    }
    return false;
  }
  if (value_end > format.sp_values.size()) {
    if (message != nullptr) {
      *message = "SpTC value range exceeds sp_values storage";
    }
    return false;
  }

  for (uint32_t i = 0; i < group_count; ++i) {
    const SpTCGroupMeta decoded =
        decode_sptc_group_metadata(format.sp_metadata[task.meta_offset + i]);
    if (!decoded.valid) {
      if (message != nullptr) {
        *message = "SpTC metadata entry is not marked valid";
      }
      return false;
    }
    if (decoded.row_local >= task.row_span || decoded.group_id >= 4 || decoded.pos0 > 3 ||
        decoded.pos1 > 3 || decoded.pos0 == decoded.pos1) {
      if (message != nullptr) {
        *message = "SpTC metadata entry has an invalid row/group/position field";
      }
      return false;
    }
    const uint8_t selected_mask =
        static_cast<uint8_t>((1U << decoded.pos0) | (1U << decoded.pos1));
    if ((decoded.real_mask & static_cast<uint8_t>(~selected_mask & 0x0F)) != 0) {
      if (message != nullptr) {
        *message = "SpTC real mask contains a position not selected by metadata";
      }
      return false;
    }
  }

  if (message != nullptr) {
    *message = "ok";
  }
  return true;
}

SpTCKernelStatus query_sptc_kernel_status() {
  return {true, "mma.sp.sync m16n8k16 PTX tiled path is available for 16x16 2:4 candidate tasks"};
}

void mark_sptc_tasks_for_cuda_fallback(DualBitTCF* format) {
  if (format == nullptr) {
    return;
  }
  for (TaskDesc& task : format->tasks) {
    if (task.path_type == static_cast<uint8_t>(PathType::SpTC)) {
      task.flags |= kTaskFlagSptcFallback;
    }
  }
}

}  // namespace STCC
