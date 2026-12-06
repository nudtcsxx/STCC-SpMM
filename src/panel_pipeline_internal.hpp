#pragma once

#include "STCC/execution_pipeline.hpp"
#include "padded_layout_builder.hpp"

namespace STCC::detail {

MatrixProfile analyze_csr_with_workspace(
    const CSRMatrix& csr, int n, const HardwareCapabilities& capabilities,
    PanelRoutePolicy panel_policy, PaddedLayoutWorkspace* workspace);

TaskPlan build_task_plan_with_workspace(
    const CSRMatrix& csr, const MatrixProfile& profile,
    const PlannerParams& params, const PaddedLayoutWorkspace& workspace);

PlanValidationResult validate_task_plan_with_workspace(
    const TaskPlan& plan, const CSRMatrix* csr, bool exact_coverage,
    const PaddedLayoutWorkspace& workspace);

DualBitTCF generate_panel_hybrid_data_layout_with_workspace(
    const CSRMatrix& csr, const TaskPlan& task_plan,
    const ExecutionPlan& execution_plan, const ConversionParams& params,
    const PaddedLayoutWorkspace& workspace);

}  // namespace STCC::detail
