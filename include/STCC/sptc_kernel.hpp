#pragma once

#include <cstdint>
#include <string>

#include "STCC/dual_bittcf.hpp"

namespace STCC {

struct SpTCKernelStatus {
  bool available = false;
  std::string message;
};

struct SpTCGroupMeta {
  uint8_t row_local = 0;
  uint8_t group_id = 0;
  uint8_t pos0 = 0;
  uint8_t pos1 = 0;
  uint8_t real_mask = 0;
  bool valid = false;
};

uint32_t encode_sptc_group_metadata(uint8_t row_local, uint8_t group_id, uint8_t pos0,
                                    uint8_t pos1, uint8_t real_mask);
SpTCGroupMeta decode_sptc_group_metadata(uint32_t metadata);
uint32_t encode_sptc_ptx_metadata_word(const uint8_t pair_positions[16]);
void decode_sptc_ptx_metadata_word(uint32_t metadata, uint8_t pair_positions[16]);
uint32_t sptc_group_count_for_task(const TaskDesc& task);
uint32_t sptc_value_count_for_task(const TaskDesc& task);
bool validate_sptc_task_layout(const DualBitTCF& format, const TaskDesc& task,
                               std::string* message);
SpTCKernelStatus query_sptc_kernel_status();
void mark_sptc_tasks_for_cuda_fallback(DualBitTCF* format);

}  // namespace STCC
