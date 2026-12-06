#pragma once

#include <cstdint>

#include "STCC/converter.hpp"
#include "STCC/dual_bittcf.hpp"
#include "STCC/execution_plan.hpp"
#include "STCC/task_planner.hpp"

namespace STCC {

enum class ExecutionMode : uint8_t {
  PanelHybrid = 0,
};

struct SelectorParams {
  ExecutionMode mode = ExecutionMode::PanelHybrid;
  bool enable_cuda_reroute = true;
  float max_hybrid_cuda_nnz_ratio = 0.10F;
  uint32_t large_mixed_row_threshold = 100000U;
};

ExecutionPlan choose_execution_plan(const MatrixProfile& profile,
                                    const TaskPlan& task_plan,
                                    const SelectorParams& params);

DualBitTCF apply_hybrid_selector(DualBitTCF format, const SelectorParams& params, int n);
const char* execution_mode_name(ExecutionMode mode);

}  // namespace STCC
