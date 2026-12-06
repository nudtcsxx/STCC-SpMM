#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace STCC {

struct MatrixProfile {
  int rows = 0;
  int cols = 0;
  int64_t nnz = 0;
  int n = 0;
  uint32_t nonempty_rows = 0;
  uint32_t max_row_nnz = 0;
  uint32_t max_block_unique_columns = 0;
  uint64_t estimated_panel_task_count = 0;
  double row_nnz_mean = 0.0;
  double row_nnz_variance = 0.0;
  float short_row_ratio = 0.0F;
  float heavy_row_ratio = 0.0F;
  float tc_value_scale = 0.0F;
  bool sptc_available = false;
};

enum class TaskSourceKind : uint8_t {
  Contiguous = 0,
  PanelRowWindow = 1,
};

enum class TaskRoute : uint8_t {
  SpTC = 0,
  CUDA = 1,
};

enum class PanelRoutePolicy : uint8_t {
  Hybrid = 0,
  AllSpTC = 1,
  AllCuda = 2,
};

inline const char* panel_route_policy_name(PanelRoutePolicy policy) {
  switch (policy) {
    case PanelRoutePolicy::Hybrid:
      return "hybrid";
    case PanelRoutePolicy::AllSpTC:
      return "all-sptc";
    case PanelRoutePolicy::AllCuda:
      return "all-cuda";
  }
  return "unknown";
}

struct TaskEstimate {
  uint32_t task_id = 0;
  uint32_t row_begin = 0;
  uint32_t row_end = 0;
  uint64_t source_begin = 0;
  uint64_t source_end = 0;
  uint32_t source_nnz = 0;
  uint32_t real_nnz = 0;
  uint32_t false_zero_count = 0;
  float cuda_cost = 0.0F;
  float sptc_cost = 0.0F;
  uint8_t flags = 0;
  TaskSourceKind source_kind = TaskSourceKind::Contiguous;
  TaskRoute route = TaskRoute::CUDA;
  uint32_t panel_index = 0;
  bool sptc_eligible = false;
  bool requires_accumulation = false;
};

struct TaskPlan {
  MatrixProfile matrix;
  std::vector<TaskEstimate> tasks;
  PanelRoutePolicy panel_policy = PanelRoutePolicy::Hybrid;
  uint64_t planner_fingerprint = 0;
  bool exact_coverage_proven = false;
};

enum class ExecutionPath : uint8_t {
  PureCuda = 0,
  PureSpTC = 1,
  Mixed = 2,
};

struct ExecutionPlan {
  ExecutionPath path = ExecutionPath::PureCuda;
  std::vector<uint32_t> sptc_task_ids;
  std::vector<uint32_t> cuda_task_ids;
  float predicted_cuda_ms = 0.0F;
  float predicted_sptc_ms = 0.0F;
  float predicted_mixed_ms = 0.0F;
  float confidence = 0.0F;
  std::string decision_reason;
};

inline const char* execution_path_name(ExecutionPath path) {
  switch (path) {
    case ExecutionPath::PureCuda:
      return "pure_cuda";
    case ExecutionPath::PureSpTC:
      return "pure_sptc";
    case ExecutionPath::Mixed:
      return "mixed";
  }
  return "unknown";
}

}  // namespace STCC
