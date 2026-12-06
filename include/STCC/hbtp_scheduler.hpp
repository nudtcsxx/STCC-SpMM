#pragma once

#include <cstdint>
#include <vector>

#include "STCC/dual_bittcf.hpp"

namespace STCC {

enum class QueueKind : uint8_t {
  SpTC = 0,
  CudaShort = 1,
  CudaHeavy = 2,
  Hybrid = 3,
  Reduce = 4,
};

struct ScheduledTask {
  uint32_t task_id = 0;
  QueueKind queue = QueueKind::CudaShort;
  uint8_t balance_group_id = 0;
  float cost = 0.0F;
};

struct ImbalanceStats {
  float max_over_avg = 0.0F;
  float cv = 0.0F;
  float max_cost = 0.0F;
  float avg_cost = 0.0F;
  float stddev_cost = 0.0F;
};

struct HbtpSchedule {
  std::vector<ScheduledTask> tasks;
  ImbalanceStats original;
  ImbalanceStats scheduled;
  uint32_t group_count = 0;
  uint32_t q_sptc = 0;
  uint32_t q_cuda_short = 0;
  uint32_t q_cuda_heavy = 0;
  uint32_t q_hybrid = 0;
  uint32_t q_reduce = 0;
};

HbtpSchedule schedule_hbtp_static(const DualBitTCF& format, uint32_t group_count);
const char* queue_kind_name(QueueKind kind);

}  // namespace STCC
