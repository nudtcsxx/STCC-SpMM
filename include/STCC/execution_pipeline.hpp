#pragma once

#include <string>

#include "STCC/converter.hpp"
#include "STCC/dual_bittcf.hpp"
#include "STCC/execution_plan.hpp"
#include "STCC/hybrid_selector.hpp"

namespace STCC {

struct ExecutionPipelineParams {
  ConversionParams conversion;
  SelectorParams selector;
  HardwareCapabilities hardware;
  PanelRoutePolicy panel_policy = PanelRoutePolicy::Hybrid;
};

struct ExecutionPipelineResult {
  MatrixProfile profile;
  TaskPlan task_plan;
  ExecutionPlan execution_plan;
  DualBitTCF format;
  double profile_ms = 0.0;
  double task_plan_ms = 0.0;
  double selector_ms = 0.0;
  double data_layout_generation_ms = 0.0;
  double validation_ms = 0.0;
  double preprocess_total_ms = 0.0;
};

ExecutionPipelineResult build_execution_pipeline(
    const CSRMatrix& csr, const ExecutionPipelineParams& params);

}  // namespace STCC
