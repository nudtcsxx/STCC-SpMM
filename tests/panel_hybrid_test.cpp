#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "STCC/execution_pipeline.hpp"
#include "STCC/hybrid_selector.hpp"
#include "STCC/spmm_cpu.hpp"
#include "STCC/task_planner.hpp"

namespace {

STCC::CSRMatrix make_group_matrix(int groups, bool odd_tail = false,
                                  int rows = 16, int row_offset = 0) {
  STCC::CSRMatrix csr;
  csr.rows = rows;
  csr.cols = groups * 4 + (odd_tail ? 1 : 0);
  csr.name = "groups_" + std::to_string(groups);
  std::vector<std::vector<std::pair<int, float>>> by_row(
      static_cast<size_t>(rows));
  for (int unit = 0; unit < groups * 2; ++unit) {
    const int row = row_offset + unit % 2;
    by_row[static_cast<size_t>(row)].push_back({unit * 2, 1.0F});
    by_row[static_cast<size_t>(row)].push_back({unit * 2 + 1, -0.5F});
  }
  if (odd_tail) {
    by_row[static_cast<size_t>(row_offset)].push_back({groups * 4, 0.25F});
  }
  csr.row_ptr.push_back(0);
  for (const auto& row : by_row) {
    for (const auto& entry : row) {
      csr.col_idx.push_back(entry.first);
      csr.values.push_back(entry.second);
    }
    csr.row_ptr.push_back(static_cast<int>(csr.col_idx.size()));
  }
  csr.nnz = static_cast<int64_t>(csr.col_idx.size());
  return csr;
}

STCC::TaskPlan make_plan(const STCC::CSRMatrix& csr,
                         const STCC::MatrixProfile& profile,
                         STCC::PanelRoutePolicy policy =
                             STCC::PanelRoutePolicy::Hybrid) {
  STCC::PlannerParams params;
  params.n_tile = profile.n;
  params.enable_sptc_candidates = true;
  params.panel_policy = policy;
  return STCC::build_task_plan(csr, profile, params);
}

bool expect_routes(const STCC::CSRMatrix& csr, size_t expected_sp,
                   size_t expected_cuda) {
  const STCC::MatrixProfile profile = STCC::analyze_csr(csr, 32);
  const STCC::TaskPlan plan = make_plan(csr, profile);
  const STCC::PlanValidationResult validation =
      STCC::validate_task_plan(plan, &csr, true);
  if (!validation.ok || plan.planner_fingerprint == 0U) {
    std::cerr << csr.name << ": invalid plan: " << validation.error << "\n";
    return false;
  }
  size_t sp = 0;
  size_t cuda = 0;
  for (size_t index = 0; index < plan.tasks.size(); ++index) {
    const STCC::TaskEstimate& task = plan.tasks[index];
    if (task.task_id != index ||
        task.source_kind != STCC::TaskSourceKind::PanelRowWindow ||
        !task.requires_accumulation) {
      std::cerr << csr.name << ": invalid panel task metadata\n";
      return false;
    }
    if (task.route == STCC::TaskRoute::SpTC) {
      ++sp;
    } else {
      ++cuda;
    }
  }
  if (sp != expected_sp || cuda != expected_cuda) {
    std::cerr << csr.name << ": routes differ, SpTC=" << sp
              << " CUDA=" << cuda << "\n";
    return false;
  }
  const STCC::TaskPlan repeated = make_plan(csr, profile);
  return repeated.planner_fingerprint == plan.planner_fingerprint;
}

bool run_numeric_case(const STCC::CSRMatrix& csr,
                      STCC::ExecutionPath expected_path,
                      STCC::PanelRoutePolicy policy =
                          STCC::PanelRoutePolicy::Hybrid) {
  STCC::ExecutionPipelineParams params;
  params.conversion.n_tile = 32;
  params.selector.enable_cuda_reroute = false;
  params.panel_policy = policy;
  const STCC::ExecutionPipelineResult result =
      STCC::build_execution_pipeline(csr, params);
  if (result.execution_plan.path != expected_path ||
      result.format.execution_path != expected_path ||
      result.format.planner_fingerprint != result.task_plan.planner_fingerprint ||
      result.format.tasks.size() != result.task_plan.tasks.size()) {
    std::cerr << csr.name << ": pipeline metadata mismatch\n";
    return false;
  }
  if (!result.format.sp_task_ids.empty()) {
    const size_t block_count =
        static_cast<size_t>((csr.rows + 15) / 16);
    if (result.format.padded_tc_block_starts.size() != block_count ||
        result.format.padded_tc_block_ends.size() != block_count ||
        result.format.padded_tc_block_ranges.size() != block_count * 2U) {
      std::cerr << csr.name << ": missing per-window SpTC ranges\n";
      return false;
    }
  }
  for (size_t index = 0; index < result.task_plan.tasks.size(); ++index) {
    const bool planned_sp =
        result.task_plan.tasks[index].route == STCC::TaskRoute::SpTC;
    const bool layout_sp = result.format.tasks[index].path_type ==
                           static_cast<uint8_t>(STCC::PathType::SpTC);
    if (planned_sp != layout_sp) {
      std::cerr << csr.name << ": layout route differs from plan\n";
      return false;
    }
  }
  for (const uint32_t task_id : result.format.cuda_task_ids) {
    if (result.format.cuda_row_id_local.empty()) {
      break;
    }
    if (task_id >= result.format.tasks.size()) {
      std::cerr << csr.name << ": CUDA task id is out of range\n";
      return false;
    }
    const STCC::TaskDesc& task = result.format.tasks[task_id];
    uint16_t previous_row = 0U;
    int previous_col = 0;
    for (uint32_t local = 0; local < task.nnz_count; ++local) {
      const size_t row_offset = task.row_id_offset + local;
      const size_t value_offset = task.index_offset + local;
      if (row_offset >= result.format.cuda_row_id_local.size() ||
          value_offset >= STCC::cuda_storage_count(result.format)) {
        std::cerr << csr.name << ": CUDA payload range is invalid\n";
        return false;
      }
      const uint16_t row = result.format.cuda_row_id_local[row_offset];
      const int col = STCC::cuda_col_idx_data(result.format)[value_offset];
      if (row >= task.row_span ||
          (local != 0U && (row < previous_row ||
                          (row == previous_row && col < previous_col)))) {
        std::cerr << csr.name << ": CUDA payload is not row-major\n";
        return false;
      }
      previous_row = row;
      previous_col = col;
    }
  }
  const STCC::DenseMatrix dense =
      STCC::make_deterministic_dense(csr.cols, 32);
  const std::vector<float> expected = STCC::reference_spmm(csr, dense);
  const std::vector<float> actual =
      STCC::reference_hybrid_spmm(result.format, dense, csr.rows);
  const STCC::ErrorStats error =
      expected_path == STCC::ExecutionPath::PureCuda
          ? STCC::compare_outputs(actual, expected, csr, dense)
          : STCC::compare_outputs_half_quantized(actual, expected, csr, dense);
  if (!error.within_tolerance) {
    std::cerr << csr.name << ": numerical mismatch " << error.max_abs
              << " (allowed " << error.max_allowed_abs << ")\n";
    return false;
  }
  return true;
}

bool test_forced_policies() {
  const STCC::CSRMatrix csr = make_group_matrix(5);
  const STCC::MatrixProfile profile = STCC::analyze_csr(csr, 32);
  const STCC::TaskPlan hybrid = make_plan(
      csr, profile, STCC::PanelRoutePolicy::Hybrid);
  const STCC::TaskPlan all_sptc = make_plan(
      csr, profile, STCC::PanelRoutePolicy::AllSpTC);
  const STCC::TaskPlan all_cuda = make_plan(
      csr, profile, STCC::PanelRoutePolicy::AllCuda);
  const STCC::TaskPlan repeated_all_sptc = make_plan(
      csr, profile, STCC::PanelRoutePolicy::AllSpTC);
  const STCC::TaskPlan repeated_all_cuda = make_plan(
      csr, profile, STCC::PanelRoutePolicy::AllCuda);
  STCC::PlannerParams policy_only_params;
  policy_only_params.n_tile = profile.n;
  policy_only_params.panel_policy = STCC::PanelRoutePolicy::AllCuda;
  const STCC::TaskPlan policy_only_all_cuda =
      STCC::build_task_plan(csr, profile, policy_only_params);
  if (hybrid.panel_policy != STCC::PanelRoutePolicy::Hybrid ||
      all_sptc.panel_policy != STCC::PanelRoutePolicy::AllSpTC ||
      all_cuda.panel_policy != STCC::PanelRoutePolicy::AllCuda ||
      hybrid.planner_fingerprint == all_sptc.planner_fingerprint ||
      hybrid.planner_fingerprint == all_cuda.planner_fingerprint ||
      all_sptc.planner_fingerprint == all_cuda.planner_fingerprint ||
      repeated_all_sptc.planner_fingerprint !=
          all_sptc.planner_fingerprint ||
      repeated_all_cuda.planner_fingerprint != all_cuda.planner_fingerprint ||
      policy_only_all_cuda.planner_fingerprint !=
          all_cuda.planner_fingerprint) {
    std::cerr << "forced policies were not recorded in the plan fingerprint\n";
    return false;
  }
  const auto all_route = [](const STCC::TaskPlan& plan,
                            STCC::TaskRoute route) {
    return !plan.tasks.empty() &&
           std::all_of(plan.tasks.begin(), plan.tasks.end(),
                       [route](const STCC::TaskEstimate& task) {
                         return task.route == route &&
                                task.source_kind ==
                                    STCC::TaskSourceKind::PanelRowWindow;
                       });
  };
  if (!all_route(all_sptc, STCC::TaskRoute::SpTC) ||
      !all_route(all_cuda, STCC::TaskRoute::CUDA) ||
      !STCC::validate_task_plan(all_sptc, &csr, true).ok ||
      !STCC::validate_task_plan(all_cuda, &csr, true).ok) {
    std::cerr << "forced policy routes or coverage are invalid\n";
    return false;
  }

  STCC::ExecutionPipelineParams sp_params;
  sp_params.conversion.n_tile = 32;
  sp_params.panel_policy = STCC::PanelRoutePolicy::AllSpTC;
  sp_params.selector.enable_cuda_reroute = true;
  const STCC::ExecutionPipelineResult sp =
      STCC::build_execution_pipeline(csr, sp_params);
  if (sp.execution_plan.path != STCC::ExecutionPath::PureSpTC ||
      sp.execution_plan.decision_reason != "panel_forced_all_sptc" ||
      !sp.execution_plan.cuda_task_ids.empty() || sp.task_plan.tasks.size() != 2U) {
    std::cerr << "all-sptc did not produce the forced padded route\n";
    return false;
  }

  STCC::ExecutionPipelineParams cuda_params;
  cuda_params.conversion.n_tile = 32;
  cuda_params.panel_policy = STCC::PanelRoutePolicy::AllCuda;
  cuda_params.selector.enable_cuda_reroute = false;
  const STCC::ExecutionPipelineResult cuda =
      STCC::build_execution_pipeline(csr, cuda_params);
  if (cuda.execution_plan.path != STCC::ExecutionPath::PureCuda ||
      cuda.execution_plan.decision_reason != "panel_forced_all_cuda" ||
      !cuda.execution_plan.sptc_task_ids.empty() ||
      cuda.task_plan.tasks.size() != 1U ||
      cuda.task_plan.tasks.front().source_kind !=
          STCC::TaskSourceKind::PanelRowWindow ||
      cuda.format.cuda_row_id_local.size() != static_cast<size_t>(csr.nnz)) {
    std::cerr << "all-cuda did not preserve the panel-local layout\n";
    return false;
  }
  return run_numeric_case(csr, STCC::ExecutionPath::Mixed) &&
         run_numeric_case(csr, STCC::ExecutionPath::PureSpTC,
                          STCC::PanelRoutePolicy::AllSpTC) &&
         run_numeric_case(csr, STCC::ExecutionPath::PureCuda,
                          STCC::PanelRoutePolicy::AllCuda);
}

bool test_empty_forced_policy() {
  STCC::CSRMatrix csr;
  csr.rows = 0;
  csr.cols = 0;
  csr.nnz = 0;
  csr.row_ptr = {0};
  csr.name = "empty_forced";
  STCC::ExecutionPipelineParams params;
  params.conversion.n_tile = 32;
  params.panel_policy = STCC::PanelRoutePolicy::AllSpTC;
  const STCC::ExecutionPipelineResult result =
      STCC::build_execution_pipeline(csr, params);
  return result.execution_plan.path == STCC::ExecutionPath::PureCuda &&
         result.execution_plan.decision_reason == "empty_matrix" &&
         result.task_plan.panel_policy == STCC::PanelRoutePolicy::AllSpTC &&
         result.task_plan.tasks.empty();
}

bool test_all_sptc_rejects_unsafe_value() {
  STCC::CSRMatrix csr = make_group_matrix(1);
  csr.name = "unsafe_all_sptc";
  csr.values.front() = 70000.0F;
  STCC::ExecutionPipelineParams params;
  params.conversion.n_tile = 32;
  params.panel_policy = STCC::PanelRoutePolicy::AllSpTC;
  try {
    static_cast<void>(STCC::build_execution_pipeline(csr, params));
  } catch (const std::runtime_error&) {
    return true;
  }
  std::cerr << "all-sptc accepted an unsafe FP16 value\n";
  return false;
}

STCC::CSRMatrix make_dense_unmatchable() {
  STCC::CSRMatrix csr;
  csr.rows = 16;
  csr.cols = 32;
  csr.name = "dense_unmatchable";
  csr.row_ptr.push_back(0);
  for (int row = 0; row < csr.rows; ++row) {
    for (int col = 0; col < csr.cols; ++col) {
      csr.col_idx.push_back(col);
      csr.values.push_back(0.01F * static_cast<float>(col + 1));
    }
    csr.row_ptr.push_back(static_cast<int>(csr.col_idx.size()));
  }
  csr.nnz = static_cast<int64_t>(csr.col_idx.size());
  return csr;
}

STCC::CSRMatrix make_panel_boundary() {
  STCC::CSRMatrix csr;
  csr.rows = 16;
  csr.cols = 66;
  csr.name = "panel_boundary";
  csr.row_ptr = {0};
  for (int row = 0; row < csr.rows; ++row) {
    if (row == 0) {
      for (int col = 0; col < 64; ++col) {
        csr.col_idx.push_back(col);
        csr.values.push_back(1.0F);
      }
    } else if (row == 1) {
      csr.col_idx.push_back(64);
      csr.col_idx.push_back(65);
      csr.values.push_back(1.0F);
      csr.values.push_back(1.0F);
    }
    csr.row_ptr.push_back(static_cast<int>(csr.col_idx.size()));
  }
  csr.nnz = static_cast<int64_t>(csr.col_idx.size());
  return csr;
}

bool test_panel_boundary() {
  const STCC::CSRMatrix csr = make_panel_boundary();
  const STCC::TaskPlan plan = make_plan(csr, STCC::analyze_csr(csr, 32));
  const bool has_sptc_owner = std::any_of(
      plan.tasks.begin(), plan.tasks.end(), [](const STCC::TaskEstimate& task) {
        return task.route == STCC::TaskRoute::SpTC;
      });
  const bool crosses_panel_boundary = std::any_of(
      plan.tasks.begin(), plan.tasks.end(), [](const STCC::TaskEstimate& task) {
        return task.panel_index == 1U;
      });
  if (!has_sptc_owner || !crosses_panel_boundary ||
      !STCC::validate_task_plan(plan, &csr, true).ok) {
    std::cerr << "panel boundary ownership is invalid\n";
    return false;
  }
  return true;
}

bool test_cuda_sharding() {
  STCC::CSRMatrix csr;
  csr.rows = 1;
  csr.cols = 1;
  csr.nnz = 65536;
  csr.name = "cuda_residual_sharding";
  csr.row_ptr = {0, 65536};
  csr.col_idx.assign(65536U, 0);
  csr.values.assign(65536U, 1.0F);
  const STCC::TaskPlan forced = make_plan(
      csr, STCC::analyze_csr(csr, 32), STCC::PanelRoutePolicy::AllCuda);
  return forced.tasks.size() == 2U &&
         forced.tasks[0].source_nnz == 65535U &&
         forced.tasks[1].source_nnz == 1U;
}

bool test_tail_window_and_duplicates() {
  STCC::CSRMatrix csr = make_group_matrix(4, true, 21, 16);
  csr.name = "tail_and_duplicates";
  const int insert_at = csr.row_ptr[17];
  csr.col_idx.insert(csr.col_idx.begin() + insert_at, 0);
  csr.values.insert(csr.values.begin() + insert_at, -1.0F);
  for (size_t row = 17; row < csr.row_ptr.size(); ++row) {
    csr.row_ptr[row] += 1;
  }
  csr.nnz = static_cast<int64_t>(csr.col_idx.size());
  const STCC::TaskPlan plan = make_plan(csr, STCC::analyze_csr(csr, 32));
  if (plan.tasks.empty() || plan.tasks.front().row_begin != 16U ||
      plan.tasks.back().row_end != 21U) {
    std::cerr << "empty window or tail window alignment changed\n";
    return false;
  }
  return expect_routes(csr, 1, 1) &&
         run_numeric_case(csr, STCC::ExecutionPath::Mixed);
}

bool test_unavailable_constraints() {
  STCC::HardwareCapabilities unavailable;
  unavailable.sparse_tensor_cores = false;
  const STCC::CSRMatrix four = make_group_matrix(4);
  const STCC::MatrixProfile four_profile =
      STCC::analyze_csr(four, 32, unavailable);
  const STCC::TaskPlan four_plan = make_plan(four, four_profile);
  const STCC::ExecutionPlan unavailable_hybrid = STCC::choose_execution_plan(
      four_profile, four_plan, STCC::SelectorParams{});
  if (unavailable_hybrid.path != STCC::ExecutionPath::PureCuda ||
      !unavailable_hybrid.sptc_task_ids.empty()) {
    std::cerr << "hybrid did not use CUDA when SpTC was unavailable\n";
    return false;
  }
  try {
    STCC::ExecutionPipelineParams params;
    params.conversion.n_tile = 32;
    params.hardware.sparse_tensor_cores = false;
    params.panel_policy = STCC::PanelRoutePolicy::AllSpTC;
    static_cast<void>(STCC::build_execution_pipeline(four, params));
    std::cerr << "pipeline silently rerouted an unavailable SpTC block\n";
    return false;
  } catch (const std::runtime_error&) {
  }

  const STCC::CSRMatrix three = make_group_matrix(3);
  const STCC::MatrixProfile three_profile =
      STCC::analyze_csr(three, 32, unavailable);
  const STCC::TaskPlan three_plan = make_plan(three, three_profile);
  const STCC::ExecutionPlan cuda = STCC::choose_execution_plan(
      three_profile, three_plan, STCC::SelectorParams{});
  if (cuda.path != STCC::ExecutionPath::PureCuda) {
    return false;
  }
  STCC::ExecutionPipelineParams cuda_params;
  cuda_params.conversion.n_tile = 32;
  cuda_params.hardware.sparse_tensor_cores = false;
  if (STCC::build_execution_pipeline(three, cuda_params).execution_plan.path !=
      STCC::ExecutionPath::PureCuda) {
    return false;
  }

  STCC::CSRMatrix scaled = make_group_matrix(5);
  scaled.values.front() = 70000.0F;
  STCC::HardwareCapabilities scaling;
  scaling.allow_sptc_value_scaling = true;
  const STCC::MatrixProfile scaled_profile =
      STCC::analyze_csr(scaled, 32, scaling);
  const STCC::TaskPlan scaled_plan = make_plan(scaled, scaled_profile);
  try {
    static_cast<void>(STCC::choose_execution_plan(
        scaled_profile, scaled_plan, STCC::SelectorParams{}));
    std::cerr << "scaled mixed plan was accepted\n";
    return false;
  } catch (const std::runtime_error&) {
  }
  return true;
}

bool test_adaptive_cuda_reroute() {
  const STCC::CSRMatrix csr = make_group_matrix(5);
  const STCC::MatrixProfile profile = STCC::analyze_csr(csr, 32);
  const STCC::TaskPlan plan = make_plan(csr, profile);
  const STCC::ExecutionPlan adaptive = STCC::choose_execution_plan(
      profile, plan, STCC::SelectorParams{});
  if (adaptive.path != STCC::ExecutionPath::PureCuda ||
      adaptive.decision_reason != "panel_hybrid_adaptive_cuda") {
    std::cerr << "adaptive selector did not reroute a high-residual panel\n";
    return false;
  }
  STCC::SelectorParams disabled;
  disabled.enable_cuda_reroute = false;
  const STCC::ExecutionPlan mixed =
      STCC::choose_execution_plan(profile, plan, disabled);
  return mixed.path == STCC::ExecutionPath::Mixed &&
         mixed.decision_reason == "panel_hybrid_fused";
}

}  // namespace

int main() {
  if (!expect_routes(make_group_matrix(3), 1, 0) ||
      !expect_routes(make_group_matrix(4), 1, 0) ||
      !expect_routes(make_group_matrix(5), 1, 1) ||
      !expect_routes(make_group_matrix(7), 1, 1) ||
      !expect_routes(make_group_matrix(8), 1, 1) ||
      !expect_routes(make_dense_unmatchable(), 3, 1) ||
      !test_panel_boundary() ||
      !test_cuda_sharding() ||
      !expect_routes(make_group_matrix(4, true), 1, 1) ||
      !test_tail_window_and_duplicates() ||
      !test_forced_policies() ||
      !test_empty_forced_policy() ||
      !test_all_sptc_rejects_unsafe_value() ||
      !test_unavailable_constraints() ||
      !test_adaptive_cuda_reroute() ||
      !run_numeric_case(make_group_matrix(3), STCC::ExecutionPath::PureSpTC) ||
      !run_numeric_case(make_group_matrix(4), STCC::ExecutionPath::PureSpTC) ||
      !run_numeric_case(make_group_matrix(5), STCC::ExecutionPath::Mixed)) {
    return 1;
  }
  return 0;
}
