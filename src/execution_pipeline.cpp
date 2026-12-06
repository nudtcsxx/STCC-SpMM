#include "STCC/execution_pipeline.hpp"

#include <chrono>
#include <stdexcept>

#include "STCC/format_io.hpp"
#include "STCC/layout_generator.hpp"
#include "STCC/task_planner.hpp"
#include "panel_pipeline_internal.hpp"

namespace STCC {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

PlannerParams padded_planner_params(const ConversionParams& conversion,
                                    PanelRoutePolicy panel_policy) {
  PlannerParams params;
  params.n_tile = conversion.n_tile;
  params.panel_policy = panel_policy;
  params.enable_sptc_candidates = true;
  return params;
}

PlannerParams cuda_planner_params(const ConversionParams& conversion) {
  PlannerParams params;
  params.n_tile = conversion.n_tile;
  params.short_row_threshold = conversion.short_row_threshold;
  params.short_rows_per_task = conversion.short_rows_per_task;
  params.heavy_row_threshold = conversion.heavy_row_threshold;
  params.heavy_segment_nnz = conversion.heavy_segment_nnz;
  return params;
}

void validate_pipeline_output(const CSRMatrix& csr, const TaskPlan& task_plan,
                              const ExecutionPlan& execution,
                              const DualBitTCF& format) {
  if (format.planner_fingerprint != task_plan.planner_fingerprint) {
    throw std::logic_error("pipeline format and task plan fingerprints differ");
  }
  const FormatValidationResult format_validation =
      validate_dual_bittcf(format, &csr, false);
  if (!format_validation.ok) {
    throw std::logic_error("pipeline produced an invalid format: " +
                           format_validation.message());
  }
  if (execution.path == ExecutionPath::PureCuda &&
      (!format.sp_task_ids.empty() || format.cuda_task_ids.size() !=
                                         format.tasks.size())) {
    throw std::logic_error("Pure CUDA output violates path ownership");
  }
  if (execution.path == ExecutionPath::PureSpTC &&
      (!format.cuda_task_ids.empty() || format.sp_task_ids.size() !=
                                           format.tasks.size())) {
    throw std::logic_error("Pure SpTC output violates path ownership");
  }
  if (execution.path == ExecutionPath::Mixed &&
      (format.sp_task_ids.empty() || format.cuda_task_ids.empty() ||
       format.sp_task_ids.size() + format.cuda_task_ids.size() !=
           format.tasks.size())) {
    throw std::logic_error("Mixed output violates path ownership");
  }
}

void validate_pipeline_output_timed(const CSRMatrix& csr,
                                    ExecutionPipelineResult* result) {
  const auto validation_start = Clock::now();
  validate_pipeline_output(csr, result->task_plan, result->execution_plan,
                           result->format);
  result->validation_ms += elapsed_ms(validation_start);
}

}  // namespace

ExecutionPipelineResult build_execution_pipeline(
    const CSRMatrix& csr, const ExecutionPipelineParams& params) {
  const auto pipeline_start = Clock::now();
  if (params.conversion.n_tile <= 0) {
    throw std::invalid_argument("pipeline N must be positive");
  }
  if (params.panel_policy != PanelRoutePolicy::Hybrid &&
      params.panel_policy != PanelRoutePolicy::AllSpTC &&
      params.panel_policy != PanelRoutePolicy::AllCuda) {
    throw std::invalid_argument("pipeline panel route policy is invalid");
  }
  HardwareCapabilities capabilities = params.hardware;
  capabilities.allow_sptc_value_scaling = params.conversion.allow_scaled_tc;
  ExecutionPipelineResult result;
  detail::PaddedLayoutWorkspace workspace;
  const auto profile_start = Clock::now();
  result.profile = detail::analyze_csr_with_workspace(
      csr, params.conversion.n_tile, capabilities, params.panel_policy,
      &workspace);
  result.profile_ms = elapsed_ms(profile_start);

  const auto task_plan_start = Clock::now();
  result.task_plan = detail::build_task_plan_with_workspace(
      csr, result.profile,
      padded_planner_params(params.conversion, params.panel_policy), workspace);
  result.task_plan_ms = elapsed_ms(task_plan_start);
  const auto selector_start = Clock::now();
  result.execution_plan = choose_execution_plan(
      result.profile, result.task_plan, params.selector);
  result.selector_ms = elapsed_ms(selector_start);

  ConversionParams conversion = params.conversion;
  if (result.execution_plan.path == ExecutionPath::PureCuda &&
      params.panel_policy == PanelRoutePolicy::Hybrid) {
    const auto cuda_plan_start = Clock::now();
    result.task_plan = build_task_plan(
        csr, result.profile, cuda_planner_params(params.conversion));
    result.task_plan_ms += elapsed_ms(cuda_plan_start);
    result.execution_plan.cuda_task_ids.clear();
    result.execution_plan.cuda_task_ids.reserve(result.task_plan.tasks.size());
    for (const TaskEstimate& task : result.task_plan.tasks) {
      result.execution_plan.cuda_task_ids.push_back(task.task_id);
    }
    conversion.enable_sptc_candidates = false;
    conversion.build_hybrid = false;
    conversion.build_vector_row_tc = false;
    conversion.build_tf32_window_tc = false;
    conversion.collect_diagnostics = false;
    const auto layout_start = Clock::now();
    result.format = generate_cuda_data_layout(
        csr, result.task_plan, result.execution_plan, conversion);
    result.data_layout_generation_ms = elapsed_ms(layout_start);
    validate_pipeline_output_timed(csr, &result);
    result.preprocess_total_ms = elapsed_ms(pipeline_start);
    return result;
  }
  conversion.enable_sptc_candidates = true;
  conversion.build_hybrid = result.execution_plan.path == ExecutionPath::Mixed;
  conversion.build_vector_row_tc = false;
  conversion.build_tf32_window_tc = false;
  conversion.collect_diagnostics = false;
  const auto layout_start = Clock::now();
  result.format = detail::generate_panel_hybrid_data_layout_with_workspace(
      csr, result.task_plan, result.execution_plan, conversion, workspace);
  result.data_layout_generation_ms = elapsed_ms(layout_start);
  validate_pipeline_output_timed(csr, &result);
  result.preprocess_total_ms = elapsed_ms(pipeline_start);
  return result;
}

}  // namespace STCC
