#include "STCC/hbtp_scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace STCC {
namespace {

constexpr uint8_t kTaskFlagHeavy = 1U << 0U;

ImbalanceStats compute_imbalance(const std::vector<float>& group_costs) {
  ImbalanceStats stats;
  if (group_costs.empty()) {
    return stats;
  }
  stats.max_cost = *std::max_element(group_costs.begin(), group_costs.end());
  const float sum = std::accumulate(group_costs.begin(), group_costs.end(), 0.0F);
  stats.avg_cost = sum / static_cast<float>(group_costs.size());
  float var = 0.0F;
  for (float cost : group_costs) {
    const float delta = cost - stats.avg_cost;
    var += delta * delta;
  }
  var /= static_cast<float>(group_costs.size());
  stats.stddev_cost = std::sqrt(var);
  stats.max_over_avg = stats.avg_cost == 0.0F ? 0.0F : stats.max_cost / stats.avg_cost;
  stats.cv = stats.avg_cost == 0.0F ? 0.0F : stats.stddev_cost / stats.avg_cost;
  return stats;
}

QueueKind classify_task(const TaskDesc& task) {
  if (task.path_type == static_cast<uint8_t>(PathType::SpTC)) {
    return QueueKind::SpTC;
  }
  if (task.path_type == static_cast<uint8_t>(PathType::Hybrid)) {
    return QueueKind::Hybrid;
  }
  if ((task.flags & kTaskFlagHeavy) != 0) {
    return QueueKind::CudaHeavy;
  }
  return QueueKind::CudaShort;
}

}  // namespace

const char* queue_kind_name(QueueKind kind) {
  switch (kind) {
    case QueueKind::SpTC:
      return "Q_spTC";
    case QueueKind::CudaShort:
      return "Q_cuda_short";
    case QueueKind::CudaHeavy:
      return "Q_cuda_heavy";
    case QueueKind::Hybrid:
      return "Q_hybrid";
    case QueueKind::Reduce:
      return "Q_reduce";
  }
  return "Q_unknown";
}

HbtpSchedule schedule_hbtp_static(const DualBitTCF& format, uint32_t group_count) {
  HbtpSchedule schedule;
  schedule.group_count = std::max<uint32_t>(1, group_count);

  std::vector<float> original_group_costs(schedule.group_count, 0.0F);
  for (size_t i = 0; i < format.tasks.size(); ++i) {
    original_group_costs[i % schedule.group_count] += format.tasks[i].estimated_cost;
  }
  schedule.original = compute_imbalance(original_group_costs);

  schedule.tasks.reserve(format.tasks.size());
  for (const TaskDesc& task : format.tasks) {
    ScheduledTask scheduled;
    scheduled.task_id = task.task_id;
    scheduled.queue = classify_task(task);
    scheduled.cost = task.estimated_cost;
    switch (scheduled.queue) {
      case QueueKind::SpTC:
        ++schedule.q_sptc;
        break;
      case QueueKind::CudaShort:
        ++schedule.q_cuda_short;
        break;
      case QueueKind::CudaHeavy:
        ++schedule.q_cuda_heavy;
        break;
      case QueueKind::Hybrid:
        ++schedule.q_hybrid;
        break;
      case QueueKind::Reduce:
        ++schedule.q_reduce;
        break;
    }
    schedule.tasks.push_back(scheduled);
  }

  std::vector<ScheduledTask*> assignment_order;
  assignment_order.reserve(schedule.tasks.size());
  for (ScheduledTask& task : schedule.tasks) {
    assignment_order.push_back(&task);
  }
  std::sort(assignment_order.begin(), assignment_order.end(),
            [&format](const ScheduledTask* lhs, const ScheduledTask* rhs) {
              if (lhs->cost != rhs->cost) {
                return lhs->cost > rhs->cost;
              }
              const TaskDesc& lhs_task = format.tasks[lhs->task_id];
              const TaskDesc& rhs_task = format.tasks[rhs->task_id];
              if (lhs_task.rhs_tile_id != rhs_task.rhs_tile_id) {
                return lhs_task.rhs_tile_id < rhs_task.rhs_tile_id;
              }
              return lhs_task.row_base < rhs_task.row_base;
            });

  std::vector<float> scheduled_group_costs(schedule.group_count, 0.0F);
  for (ScheduledTask* task : assignment_order) {
    const auto min_it =
        std::min_element(scheduled_group_costs.begin(), scheduled_group_costs.end());
    const auto group = static_cast<uint8_t>(std::distance(scheduled_group_costs.begin(), min_it));
    task->balance_group_id = group;
    scheduled_group_costs[group] += task->cost;
  }
  schedule.scheduled = compute_imbalance(scheduled_group_costs);

  std::sort(schedule.tasks.begin(), schedule.tasks.end(),
            [&format](const ScheduledTask& lhs, const ScheduledTask& rhs) {
              const TaskDesc& lhs_task = format.tasks[lhs.task_id];
              const TaskDesc& rhs_task = format.tasks[rhs.task_id];
              if (lhs.queue != rhs.queue) {
                return static_cast<uint8_t>(lhs.queue) < static_cast<uint8_t>(rhs.queue);
              }
              if (lhs.queue == QueueKind::CudaHeavy && lhs.cost != rhs.cost) {
                return lhs.cost > rhs.cost;
              }
              if (lhs_task.rhs_tile_id != rhs_task.rhs_tile_id) {
                return lhs_task.rhs_tile_id < rhs_task.rhs_tile_id;
              }
              if (lhs_task.row_base != rhs_task.row_base) {
                return lhs_task.row_base < rhs_task.row_base;
              }
              return lhs.cost > rhs.cost;
            });
  return schedule;
}

}  // namespace STCC
