#pragma once

#include <string>

#include "STCC/csr.hpp"
#include "STCC/execution_plan.hpp"

namespace STCC {

struct HardwareCapabilities {
  bool sparse_tensor_cores = true;
  bool allow_sptc_value_scaling = false;
};

struct PlannerParams {
  int n_tile = 32;
  PanelRoutePolicy panel_policy = PanelRoutePolicy::Hybrid;
  int short_row_threshold = 8;
  int short_rows_per_task = 4;
  int heavy_row_threshold = 128;
  int heavy_segment_nnz = 128;
  bool enable_sptc_candidates = false;
  bool collect_diagnostics = false;
  float tc_value_scale = 1.0F;
};

struct PlanValidationResult {
  bool ok = true;
  std::string error;

  explicit operator bool() const { return ok; }
};

MatrixProfile analyze_csr(const CSRMatrix& csr, int n,
                          const HardwareCapabilities& capabilities = {});

TaskPlan build_task_plan(const CSRMatrix& csr, const MatrixProfile& profile,
                         const PlannerParams& params);

PlanValidationResult validate_task_plan(const TaskPlan& plan,
                                        const CSRMatrix* csr = nullptr,
                                        bool exact_coverage = false);

}  // namespace STCC
