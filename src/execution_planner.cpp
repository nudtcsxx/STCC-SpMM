#include "STCC/hybrid_selector.hpp"

#include <stdexcept>

namespace STCC {
namespace {

ExecutionPlan pure_cuda_plan(const std::string& reason) {
  ExecutionPlan plan;
  plan.path = ExecutionPath::PureCuda;
  plan.confidence = 1.0F;
  plan.decision_reason = reason;
  return plan;
}

}  // namespace

ExecutionPlan choose_execution_plan(const MatrixProfile& profile,
                                    const TaskPlan& task_plan,
                                    const SelectorParams& params) {
  if (profile.rows < 0 || profile.cols < 0 || profile.nnz < 0 ||
      profile.n <= 0) {
    throw std::invalid_argument("selector received an invalid matrix profile");
  }
  if (params.mode != ExecutionMode::PanelHybrid) {
    throw std::invalid_argument("unknown execution mode");
  }
  if (profile.nnz == 0 || profile.rows == 0 || profile.cols == 0) {
    return pure_cuda_plan("empty_matrix");
  }
  const PlanValidationResult validation = validate_task_plan(task_plan);
  if (!validation.ok || task_plan.matrix.rows != profile.rows ||
      task_plan.matrix.cols != profile.cols ||
      task_plan.matrix.nnz != profile.nnz ||
      task_plan.matrix.n != profile.n) {
    throw std::invalid_argument("selector received an incompatible task plan");
  }
  if (task_plan.tasks.empty()) {
    return pure_cuda_plan("empty_task_plan");
  }

  ExecutionPlan plan;
  uint64_t total_source_nnz = 0;
  uint64_t cuda_source_nnz = 0;
  for (const TaskEstimate& task : task_plan.tasks) {
    total_source_nnz += task.source_nnz;
    plan.predicted_cuda_ms += task.cuda_cost;
    plan.predicted_sptc_ms += task.sptc_cost;
    if (task.route == TaskRoute::SpTC) {
      plan.sptc_task_ids.push_back(task.task_id);
      plan.predicted_mixed_ms += task.sptc_cost;
    } else {
      plan.cuda_task_ids.push_back(task.task_id);
      cuda_source_nnz += task.source_nnz;
      plan.predicted_mixed_ms += task.cuda_cost;
    }
  }
  if (!plan.sptc_task_ids.empty() && !profile.sptc_available) {
    throw std::runtime_error(
        "panel plan requires SpTC, but hardware or FP16 values are unsupported");
  }
  if (!plan.sptc_task_ids.empty() && !plan.cuda_task_ids.empty() &&
      profile.tc_value_scale != 1.0F) {
    throw std::runtime_error(
        "panel plan requires mixed execution, but scaled SpTC is unsupported");
  }
  const float cuda_nnz_ratio =
      total_source_nnz == 0U
          ? 0.0F
          : static_cast<float>(cuda_source_nnz) /
                static_cast<float>(total_source_nnz);
  const bool reroute_to_cuda =
      task_plan.panel_policy == PanelRoutePolicy::Hybrid &&
      params.enable_cuda_reroute && !plan.sptc_task_ids.empty() &&
      !plan.cuda_task_ids.empty() &&
      (cuda_nnz_ratio >= params.max_hybrid_cuda_nnz_ratio ||
       static_cast<uint32_t>(profile.rows) >=
           params.large_mixed_row_threshold);
  if (reroute_to_cuda) {
    plan.sptc_task_ids.clear();
    plan.cuda_task_ids.clear();
    plan.cuda_task_ids.reserve(task_plan.tasks.size());
    for (const TaskEstimate& task : task_plan.tasks) {
      plan.cuda_task_ids.push_back(task.task_id);
    }
    plan.predicted_mixed_ms = plan.predicted_cuda_ms;
  }
  if (task_plan.panel_policy == PanelRoutePolicy::AllSpTC) {
    if (!plan.cuda_task_ids.empty() || plan.sptc_task_ids.empty()) {
      throw std::logic_error("all-sptc planner produced incompatible routes");
    }
    plan.path = ExecutionPath::PureSpTC;
    plan.decision_reason = "panel_forced_all_sptc";
  } else if (task_plan.panel_policy == PanelRoutePolicy::AllCuda) {
    if (!plan.sptc_task_ids.empty() || plan.cuda_task_ids.empty()) {
      throw std::logic_error("all-cuda planner produced incompatible routes");
    }
    plan.path = ExecutionPath::PureCuda;
    plan.decision_reason = "panel_forced_all_cuda";
  } else if (!plan.sptc_task_ids.empty() && !plan.cuda_task_ids.empty()) {
    plan.path = ExecutionPath::Mixed;
    plan.decision_reason = "panel_hybrid_fused";
  } else if (!plan.sptc_task_ids.empty()) {
    plan.path = ExecutionPath::PureSpTC;
    plan.decision_reason = "panel_hybrid_pure_sptc";
  } else {
    plan.path = ExecutionPath::PureCuda;
    plan.decision_reason = reroute_to_cuda
                               ? "panel_hybrid_adaptive_cuda"
                               : "panel_hybrid_pure_cuda";
  }
  plan.confidence = 1.0F;
  return plan;
}

}  // namespace STCC
