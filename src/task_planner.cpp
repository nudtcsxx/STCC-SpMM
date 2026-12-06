#include "STCC/task_planner.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "STCC/dual_bittcf.hpp"
#include "panel_pipeline_internal.hpp"
#include "padded_layout_builder.hpp"

namespace STCC {
namespace {

struct Block24Estimate {
  bool feasible = true;
  uint32_t real_nnz = 0;
  uint32_t false_zero = 0;
};

void validate_csr(const CSRMatrix& csr) {
  if (csr.rows < 0 || csr.cols < 0 || csr.nnz < 0 ||
      static_cast<int>(csr.row_ptr.size()) != csr.rows + 1 ||
      csr.col_idx.size() != csr.values.size() ||
      static_cast<uint64_t>(csr.nnz) != csr.col_idx.size()) {
    throw std::invalid_argument("invalid CSR matrix");
  }
  if (csr.row_ptr.empty() || csr.row_ptr.front() != 0 ||
      csr.row_ptr.back() != static_cast<int>(csr.nnz)) {
    throw std::invalid_argument("invalid CSR row offsets");
  }
  for (int row = 0; row < csr.rows; ++row) {
    if (csr.row_ptr[row] > csr.row_ptr[row + 1]) {
      throw std::invalid_argument("CSR row offsets are not monotonic");
    }
  }
  for (const int col : csr.col_idx) {
    if (col < 0 || col >= csr.cols) {
      throw std::invalid_argument("CSR column index is out of range");
    }
  }
}

Block24Estimate estimate_16x8_2to4(const CSRMatrix& csr, int row_base,
                                   int row_span, int col_base) {
  Block24Estimate estimate;
  const int max_row = std::min(csr.rows, row_base + row_span);
  const int max_col = std::min(csr.cols, col_base + 8);
  for (int row = row_base; row < max_row; ++row) {
    int group_counts[2] = {0, 0};
    for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
      const int col = csr.col_idx[ptr];
      if (col < col_base || col >= max_col) {
        continue;
      }
      const int group = (col - col_base) / 4;
      ++group_counts[group];
      ++estimate.real_nnz;
    }
    for (const int count : group_counts) {
      if (count > 2) {
        estimate.feasible = false;
      } else {
        estimate.false_zero += static_cast<uint32_t>(std::max(0, 2 - count));
      }
    }
  }
  return estimate;
}

float estimate_cuda_cost(uint32_t nnz_count, uint32_t false_zero_count,
                         uint32_t row_span, int n_tile, bool reduction) {
  const float rhs_load_bytes =
      static_cast<float>(nnz_count) * static_cast<float>(n_tile) * sizeof(float);
  return static_cast<float>(nnz_count) +
         1.5F * static_cast<float>(false_zero_count) +
         0.002F * rhs_load_bytes + 2.0F * static_cast<float>(row_span) +
         (reduction ? 16.0F : 0.0F);
}

float estimate_sptc_cost(uint32_t nnz_count, uint32_t false_zero_count,
                         uint32_t row_span, int n_tile) {
  const float padded = static_cast<float>(nnz_count + false_zero_count);
  const float n_scale = static_cast<float>(n_tile) / 32.0F;
  return padded * n_scale + 2.0F * static_cast<float>(row_span) + 8.0F;
}

float tensor_core_value_scale(const CSRMatrix& csr, bool allow_scaled_values) {
  constexpr float kMaxHalfFinite = 65504.0F;
  constexpr float kScaleTarget = 60000.0F;
  float max_abs = 0.0F;
  for (const float value : csr.values) {
    if (!std::isfinite(value) || std::abs(value) > kMaxHalfFinite) {
      if (!std::isfinite(value)) {
        return 0.0F;
      }
    }
    max_abs = std::max(max_abs, std::abs(value));
  }
  if (max_abs == 0.0F || max_abs <= kMaxHalfFinite) {
    return 1.0F;
  }
  return allow_scaled_values ? kScaleTarget / max_abs : 0.0F;
}

void hash_bytes(uint64_t* hash, const void* data, size_t size) {
  constexpr uint64_t kFnvPrime = 1099511628211ULL;
  const auto* bytes = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < size; ++i) {
    *hash ^= bytes[i];
    *hash *= kFnvPrime;
  }
}

template <typename T>
void hash_value(uint64_t* hash, const T& value) {
  hash_bytes(hash, &value, sizeof(value));
}

uint64_t fingerprint_plan(const TaskPlan& plan) {
  uint64_t hash = 1469598103934665603ULL;
  constexpr uint32_t kFingerprintVersion = 6;
  hash_value(&hash, kFingerprintVersion);
  hash_value(&hash, plan.panel_policy);
  hash_value(&hash, plan.matrix.rows);
  hash_value(&hash, plan.matrix.cols);
  hash_value(&hash, plan.matrix.nnz);
  hash_value(&hash, plan.matrix.n);
  hash_value(&hash, plan.matrix.nonempty_rows);
  hash_value(&hash, plan.matrix.max_row_nnz);
  hash_value(&hash, plan.matrix.max_block_unique_columns);
  hash_value(&hash, plan.matrix.estimated_panel_task_count);
  hash_value(&hash, plan.matrix.row_nnz_mean);
  hash_value(&hash, plan.matrix.row_nnz_variance);
  hash_value(&hash, plan.matrix.short_row_ratio);
  hash_value(&hash, plan.matrix.heavy_row_ratio);
  hash_value(&hash, plan.matrix.tc_value_scale);
  hash_value(&hash, plan.matrix.sptc_available);
  const uint64_t task_count = plan.tasks.size();
  hash_value(&hash, task_count);
  for (const TaskEstimate& task : plan.tasks) {
    hash_value(&hash, task.task_id);
    hash_value(&hash, task.row_begin);
    hash_value(&hash, task.row_end);
    hash_value(&hash, task.source_begin);
    hash_value(&hash, task.source_end);
    hash_value(&hash, task.source_nnz);
    hash_value(&hash, task.real_nnz);
    hash_value(&hash, task.false_zero_count);
    hash_value(&hash, task.cuda_cost);
    hash_value(&hash, task.sptc_cost);
    hash_value(&hash, task.flags);
    hash_value(&hash, task.source_kind);
    hash_value(&hash, task.route);
    hash_value(&hash, task.panel_index);
    hash_value(&hash, task.sptc_eligible);
    hash_value(&hash, task.requires_accumulation);
  }
  hash_value(&hash, plan.exact_coverage_proven);
  return hash;
}

TaskEstimate make_task_estimate(const CSRMatrix& csr, const PlannerParams& params,
                                uint32_t task_id, uint32_t row_begin,
                                uint32_t row_end, uint64_t source_begin,
                                uint64_t source_end, uint8_t flags) {
  TaskEstimate task;
  task.task_id = task_id;
  task.row_begin = row_begin;
  task.row_end = row_end;
  task.source_begin = source_begin;
  task.source_end = source_end;
  task.source_nnz = static_cast<uint32_t>(source_end - source_begin);
  task.real_nnz = static_cast<uint32_t>(source_end - source_begin);
  task.flags = flags;
  task.requires_accumulation =
      (flags & (kTaskFlagHeavy | kTaskFlagAccumulate)) != 0U;

  Block24Estimate estimate;
  Block24Estimate estimate_hi;
  if (params.enable_sptc_candidates || params.collect_diagnostics) {
    const int row_span = static_cast<int>(row_end - row_begin);
    estimate = estimate_16x8_2to4(csr, static_cast<int>(row_begin), row_span, 0);
    if (row_span == 16) {
      estimate_hi =
          estimate_16x8_2to4(csr, static_cast<int>(row_begin), row_span, 8);
    }
    task.false_zero_count = estimate.false_zero + estimate_hi.false_zero;
    task.sptc_eligible = estimate.feasible && estimate_hi.feasible &&
                         estimate.real_nnz + estimate_hi.real_nnz > 0;
  }
  const uint32_t serialized_nnz = std::min<uint32_t>(
      task.real_nnz, std::numeric_limits<uint16_t>::max());
  const uint32_t serialized_false_zero = std::min<uint32_t>(
      task.false_zero_count, std::numeric_limits<uint16_t>::max());
  task.cuda_cost = estimate_cuda_cost(serialized_nnz, serialized_false_zero,
                                      row_end - row_begin, params.n_tile,
                                      (flags & kTaskFlagHeavy) != 0U);
  task.sptc_cost = estimate_sptc_cost(task.real_nnz, task.false_zero_count,
                                      row_end - row_begin, params.n_tile);
  return task;
}

}  // namespace

namespace {

MatrixProfile analyze_csr_impl(const CSRMatrix& csr, int n,
                               const HardwareCapabilities& capabilities,
                               PanelRoutePolicy panel_policy,
                               detail::PaddedLayoutWorkspace* workspace) {
  validate_csr(csr);
  if (n <= 0) {
    throw std::invalid_argument("N must be positive");
  }

  MatrixProfile profile;
  profile.rows = csr.rows;
  profile.cols = csr.cols;
  profile.nnz = csr.nnz;
  profile.n = n;

  double sum_squares = 0.0;
  uint32_t short_rows = 0;
  uint32_t heavy_rows = 0;
  for (int row = 0; row < csr.rows; ++row) {
    const uint32_t row_nnz =
        static_cast<uint32_t>(csr.row_ptr[row + 1] - csr.row_ptr[row]);
    if (row_nnz != 0U) {
      ++profile.nonempty_rows;
    }
    profile.max_row_nnz = std::max(profile.max_row_nnz, row_nnz);
    sum_squares += static_cast<double>(row_nnz) * static_cast<double>(row_nnz);
    short_rows += row_nnz > 0U && row_nnz <= 8U ? 1U : 0U;
    heavy_rows += row_nnz > 128U ? 1U : 0U;
  }
  if (csr.rows > 0) {
    profile.row_nnz_mean = static_cast<double>(csr.nnz) / csr.rows;
    profile.row_nnz_variance =
        std::max(0.0, sum_squares / csr.rows -
                          profile.row_nnz_mean * profile.row_nnz_mean);
    profile.short_row_ratio = static_cast<float>(short_rows) / csr.rows;
    profile.heavy_row_ratio = static_cast<float>(heavy_rows) / csr.rows;
  }
  if (capabilities.sparse_tensor_cores && csr.rows > 0 && csr.cols > 0) {
    profile.tc_value_scale = tensor_core_value_scale(
        csr, capabilities.allow_sptc_value_scaling);
  }
  profile.sptc_available = profile.tc_value_scale > 0.0F;

  if (workspace != nullptr) {
    const float value_scale = profile.tc_value_scale > 0.0F
                                  ? profile.tc_value_scale
                                  : 1.0F;
    *workspace = detail::build_padded_layout_workspace(
        csr, value_scale, n, panel_policy, profile.sptc_available);
    for (const detail::PaddedBlockLayout& block : workspace->blocks) {
      profile.max_block_unique_columns = std::max(
          profile.max_block_unique_columns, block.unique_column_count);
      profile.estimated_panel_task_count += block.tasks.size();
    }
  } else {
    std::vector<int> block_columns;
    for (int row_base = 0; row_base < csr.rows; row_base += 16) {
      block_columns.clear();
      const int row_end = std::min(csr.rows, row_base + 16);
      for (int row = row_base; row < row_end; ++row) {
        for (int ptr = csr.row_ptr[row]; ptr < csr.row_ptr[row + 1]; ++ptr) {
          block_columns.push_back(csr.col_idx[static_cast<size_t>(ptr)]);
        }
      }
      std::sort(block_columns.begin(), block_columns.end());
      const size_t unique_columns = static_cast<size_t>(std::distance(
          block_columns.begin(),
          std::unique(block_columns.begin(), block_columns.end())));
      profile.max_block_unique_columns = std::max<uint32_t>(
          profile.max_block_unique_columns,
          static_cast<uint32_t>(std::min<size_t>(
              unique_columns, std::numeric_limits<uint32_t>::max())));
      const detail::PaddedBlockLayout block =
          detail::build_padded_block_layout(
              csr, row_base, 1.0F, n, PanelRoutePolicy::Hybrid);
      profile.estimated_panel_task_count += block.tasks.size();
    }
  }
  return profile;
}

TaskPlan build_task_plan_impl(
    const CSRMatrix& csr, const MatrixProfile& profile,
    const PlannerParams& params,
    const detail::PaddedLayoutWorkspace* workspace) {
  validate_csr(csr);
  if (profile.rows != csr.rows || profile.cols != csr.cols ||
      profile.nnz != csr.nnz || profile.n != params.n_tile) {
    throw std::invalid_argument("matrix profile does not match planner input");
  }
  if (params.n_tile <= 0 || params.short_rows_per_task <= 0 ||
      params.heavy_segment_nnz <= 0 || params.short_row_threshold < 0 ||
      params.heavy_row_threshold < 0) {
    throw std::invalid_argument("invalid planner parameters");
  }

  TaskPlan plan;
  plan.matrix = profile;
  plan.panel_policy = params.panel_policy;
  plan.tasks.reserve(static_cast<size_t>(csr.rows));
  PlannerParams effective_params = params;
  effective_params.enable_sptc_candidates =
      params.enable_sptc_candidates ||
      params.panel_policy != PanelRoutePolicy::Hybrid;
  effective_params.tc_value_scale =
      profile.tc_value_scale > 0.0F ? profile.tc_value_scale : 1.0F;

  if (effective_params.enable_sptc_candidates) {
    const auto append_block = [&](const detail::PaddedBlockLayout& block) {
      const int row_base = block.row_base;
      for (const detail::PanelTaskLayout& layout : block.tasks) {
        if (layout.source_entries.empty()) {
          throw std::logic_error("panel planner produced an empty task");
        }
        TaskEstimate task;
        task.task_id = static_cast<uint32_t>(plan.tasks.size());
        task.row_begin = static_cast<uint32_t>(row_base);
        task.row_end = static_cast<uint32_t>(row_base + block.row_span);
        task.source_begin = layout.source_entries.front().source_index;
        task.source_end = task.source_begin + 1U;
        for (const detail::PaddedSourceEntry& entry : layout.source_entries) {
          task.source_begin = std::min(task.source_begin, entry.source_index);
          task.source_end = std::max(task.source_end, entry.source_index + 1U);
        }
        task.source_nnz = static_cast<uint32_t>(layout.source_entries.size());
        task.source_kind = TaskSourceKind::PanelRowWindow;
        task.panel_index = layout.panel_index;
        task.requires_accumulation = true;
        task.flags = kTaskFlagAccumulate;
        task.route = layout.route == detail::PanelTaskRoute::SpTC
                         ? TaskRoute::SpTC
                         : TaskRoute::CUDA;
        if (task.route == TaskRoute::SpTC) {
          task.flags |= kTaskFlagSptcCandidate | kTaskFlagSptcLayout |
                        kTaskFlagPaddedTc;
          task.sptc_eligible = true;
          for (const detail::PaddedGroupLayout& group : layout.groups) {
            task.real_nnz += group.real_nnz;
            task.false_zero_count += group.false_zero_count;
          }
        } else {
          task.real_nnz = task.source_nnz;
        }
        task.cuda_cost = estimate_cuda_cost(
            task.source_nnz, 0U, static_cast<uint32_t>(block.row_span),
            params.n_tile, false);
        task.sptc_cost = estimate_sptc_cost(
            task.real_nnz, task.false_zero_count,
            static_cast<uint32_t>(block.row_span), params.n_tile);
        plan.tasks.push_back(task);
      }
    };
    if (workspace != nullptr) {
      const size_t expected_blocks = static_cast<size_t>((csr.rows + 15) / 16);
      if (workspace->blocks.size() != expected_blocks ||
          workspace->value_scale != effective_params.tc_value_scale ||
          workspace->n_tile != effective_params.n_tile ||
          workspace->panel_policy != plan.panel_policy) {
        throw std::invalid_argument(
            "panel workspace does not match planner input");
      }
      for (const detail::PaddedBlockLayout& block : workspace->blocks) {
        append_block(block);
      }
    } else {
      const detail::PaddedLayoutWorkspace rebuilt =
          detail::build_padded_layout_workspace(
              csr, effective_params.tc_value_scale, effective_params.n_tile,
              plan.panel_policy, profile.sptc_available);
      for (const detail::PaddedBlockLayout& block : rebuilt.blocks) {
        append_block(block);
      }
    }
    plan.exact_coverage_proven = true;
    plan.planner_fingerprint = fingerprint_plan(plan);
    const PlanValidationResult validation =
        workspace == nullptr
            ? validate_task_plan(plan, &csr, false)
            : detail::validate_task_plan_with_workspace(
                  plan, &csr, false, *workspace);
    if (!validation.ok) {
      throw std::runtime_error("task planner produced an invalid plan: " +
                               validation.error);
    }
    return plan;
  }

  int row = 0;
  while (row < csr.rows) {
    const int row_nnz = csr.row_ptr[row + 1] - csr.row_ptr[row];
    if (row_nnz == 0) {
      ++row;
      continue;
    }

    if (row_nnz > effective_params.heavy_row_threshold) {
      int start = csr.row_ptr[row];
      const int row_end = csr.row_ptr[row + 1];
      while (start < row_end) {
        const int end =
            std::min(start + effective_params.heavy_segment_nnz, row_end);
        plan.tasks.push_back(make_task_estimate(
            csr, effective_params, static_cast<uint32_t>(plan.tasks.size()),
            static_cast<uint32_t>(row), static_cast<uint32_t>(row + 1),
            static_cast<uint64_t>(start), static_cast<uint64_t>(end),
            kTaskFlagHeavy));
        start = end;
      }
      ++row;
      continue;
    }

    if ((effective_params.enable_sptc_candidates ||
         effective_params.collect_diagnostics) &&
        row_nnz <= effective_params.short_row_threshold) {
      const int row_base = row;
      int row_span = 0;
      while (row + row_span < csr.rows &&
             row_span < effective_params.short_rows_per_task) {
        const int current_nnz =
            csr.row_ptr[row + row_span + 1] - csr.row_ptr[row + row_span];
        if (current_nnz == 0 ||
            current_nnz > effective_params.short_row_threshold) {
          break;
        }
        ++row_span;
      }
      if (row_span > 0) {
        plan.tasks.push_back(make_task_estimate(
            csr, effective_params, static_cast<uint32_t>(plan.tasks.size()),
            static_cast<uint32_t>(row_base),
            static_cast<uint32_t>(row_base + row_span),
            static_cast<uint64_t>(csr.row_ptr[row_base]),
            static_cast<uint64_t>(csr.row_ptr[row_base + row_span]),
            kTaskFlagShortPack));
        row += row_span;
        continue;
      }
    }

    plan.tasks.push_back(make_task_estimate(
        csr, effective_params, static_cast<uint32_t>(plan.tasks.size()),
        static_cast<uint32_t>(row), static_cast<uint32_t>(row + 1),
        static_cast<uint64_t>(csr.row_ptr[row]),
        static_cast<uint64_t>(csr.row_ptr[row + 1]), 0U));
    ++row;
  }

  plan.exact_coverage_proven = true;
  plan.planner_fingerprint = fingerprint_plan(plan);
  const PlanValidationResult validation = validate_task_plan(plan, &csr, false);
  if (!validation.ok) {
    throw std::runtime_error("task planner produced an invalid plan: " +
                             validation.error);
  }
  return plan;
}

PlanValidationResult validate_task_plan_impl(
    const TaskPlan& plan, const CSRMatrix* csr, bool exact_coverage,
    const detail::PaddedLayoutWorkspace* workspace) {
  auto failure = [](const std::string& error) {
    PlanValidationResult result;
    result.ok = false;
    result.error = error;
    return result;
  };

  if (plan.matrix.rows < 0 || plan.matrix.cols < 0 || plan.matrix.nnz < 0 ||
      plan.matrix.n <= 0) {
    return failure("invalid matrix profile dimensions");
  }
  if (plan.panel_policy != PanelRoutePolicy::Hybrid &&
      plan.panel_policy != PanelRoutePolicy::AllSpTC &&
      plan.panel_policy != PanelRoutePolicy::AllCuda) {
    return failure("invalid panel route policy");
  }
  for (size_t index = 0; index < plan.tasks.size(); ++index) {
    const TaskEstimate& task = plan.tasks[index];
    if (task.task_id != index) {
      return failure("task ids are not contiguous");
    }
    if (task.row_begin >= task.row_end ||
        task.row_end > static_cast<uint32_t>(plan.matrix.rows)) {
      return failure("task row range is invalid");
    }
    if (task.source_begin >= task.source_end ||
        task.source_end > static_cast<uint64_t>(plan.matrix.nnz) ||
        task.source_nnz == 0U) {
      return failure("task source range is invalid");
    }
    if (task.route != TaskRoute::SpTC && task.route != TaskRoute::CUDA) {
      return failure("task route is invalid");
    }
    if (task.source_kind == TaskSourceKind::Contiguous &&
        (task.source_nnz != task.source_end - task.source_begin ||
         task.real_nnz != task.source_nnz)) {
      return failure("contiguous task source count is invalid");
    }
    if (task.source_kind != TaskSourceKind::Contiguous &&
        task.source_kind != TaskSourceKind::PanelRowWindow) {
      return failure("task source kind is invalid");
    }
    if (task.source_kind == TaskSourceKind::PanelRowWindow) {
      if (!task.requires_accumulation ||
          task.sptc_eligible != (task.route == TaskRoute::SpTC) ||
          (task.route == TaskRoute::CUDA && task.false_zero_count != 0U)) {
        return failure("panel task route metadata is inconsistent");
      }
      if ((plan.panel_policy == PanelRoutePolicy::AllSpTC &&
           task.route != TaskRoute::SpTC) ||
          (plan.panel_policy == PanelRoutePolicy::AllCuda &&
           task.route != TaskRoute::CUDA)) {
        return failure("panel task route violates the forced policy");
      }
    }
  }
  if (fingerprint_plan(plan) != plan.planner_fingerprint) {
    return failure("planner fingerprint mismatch");
  }
  if (csr == nullptr) {
    return {};
  }
  if (csr->rows < 0 || csr->cols < 0 || csr->nnz < 0 ||
      static_cast<int>(csr->row_ptr.size()) != csr->rows + 1 ||
      csr->col_idx.size() != csr->values.size() ||
      static_cast<uint64_t>(csr->nnz) != csr->col_idx.size() ||
      csr->row_ptr.empty() || csr->row_ptr.front() != 0 ||
      csr->row_ptr.back() != static_cast<int>(csr->nnz)) {
    return failure("CSR structure is invalid");
  }
  for (int row = 0; row < csr->rows; ++row) {
    if (csr->row_ptr[row] > csr->row_ptr[row + 1]) {
      return failure("CSR row offsets are not monotonic");
    }
  }
  if (plan.matrix.rows != csr->rows || plan.matrix.cols != csr->cols ||
      plan.matrix.nnz != csr->nnz) {
    return failure("plan and CSR dimensions differ");
  }
  if (!exact_coverage) {
    return {};
  }

  const bool all_contiguous = std::all_of(
      plan.tasks.begin(), plan.tasks.end(), [](const TaskEstimate& task) {
        return task.source_kind == TaskSourceKind::Contiguous;
      });
  uint64_t next_source = 0;
  uint64_t covered_source_nnz = 0;
  for (const TaskEstimate& task : plan.tasks) {
    if (all_contiguous && task.source_begin != next_source) {
      return failure(task.source_begin > next_source
                         ? "source nonzero is not covered"
                         : "source nonzero is covered more than once");
    }
    if (task.source_begin < static_cast<uint64_t>(csr->row_ptr[task.row_begin]) ||
        task.source_end > static_cast<uint64_t>(csr->row_ptr[task.row_end])) {
      return failure("task source range is outside its row range");
    }
    if (all_contiguous) {
      next_source = task.source_end;
    }
    covered_source_nnz += task.source_nnz;
  }
  if (all_contiguous && next_source != static_cast<uint64_t>(csr->nnz)) {
    return failure("source nonzero is not covered");
  }
  if (!all_contiguous) {
    if (!plan.exact_coverage_proven ||
        covered_source_nnz != static_cast<uint64_t>(csr->nnz)) {
      return failure("panel task ownership does not exactly cover source nonzeros");
    }
    std::vector<uint32_t> source_owners(static_cast<size_t>(csr->nnz), 0U);
    size_t planned_index = 0;
    const float value_scale = plan.matrix.tc_value_scale > 0.0F
                                  ? plan.matrix.tc_value_scale
                                  : 1.0F;
    const auto validate_block = [&](const detail::PaddedBlockLayout& block)
        -> PlanValidationResult {
      const int row_base = block.row_base;
      for (const detail::PanelTaskLayout& layout : block.tasks) {
        if (planned_index >= plan.tasks.size()) {
          return failure("panel reconstruction produced extra tasks");
        }
        const TaskEstimate& task = plan.tasks[planned_index++];
        const TaskRoute route = layout.route == detail::PanelTaskRoute::SpTC
                                    ? TaskRoute::SpTC
                                    : TaskRoute::CUDA;
        if (task.row_begin != static_cast<uint32_t>(row_base) ||
            task.panel_index != layout.panel_index || task.route != route ||
            task.source_nnz != layout.source_entries.size()) {
          return failure("panel reconstruction differs from task plan");
        }
        for (const detail::PaddedSourceEntry& entry : layout.source_entries) {
          if (entry.source_index >= source_owners.size() ||
              ++source_owners[entry.source_index] != 1U) {
            return failure("source nonzero is covered more than once");
          }
        }
      }
      return {};
    };
    if (workspace != nullptr) {
      if (workspace->blocks.size() !=
              static_cast<size_t>((csr->rows + 15) / 16) ||
          workspace->value_scale != value_scale ||
          workspace->n_tile != plan.matrix.n) {
        return failure("panel workspace does not match validation input");
      }
      if (workspace->panel_policy != plan.panel_policy) {
        return failure("panel workspace does not match validation input");
      }
      for (const detail::PaddedBlockLayout& block : workspace->blocks) {
        const PlanValidationResult block_result = validate_block(block);
        if (!block_result.ok) {
          return block_result;
        }
      }
    } else {
      const detail::PaddedLayoutWorkspace rebuilt =
          detail::build_padded_layout_workspace(
              *csr, value_scale, plan.matrix.n, plan.panel_policy,
              plan.matrix.sptc_available);
      for (const detail::PaddedBlockLayout& block : rebuilt.blocks) {
        const PlanValidationResult block_result = validate_block(block);
        if (!block_result.ok) {
          return block_result;
        }
      }
    }
    if (planned_index != plan.tasks.size() ||
        std::find(source_owners.begin(), source_owners.end(), 0U) !=
            source_owners.end()) {
      return failure("source nonzero is not covered");
    }
  }
  return {};
}

}  // namespace

MatrixProfile analyze_csr(const CSRMatrix& csr, int n,
                          const HardwareCapabilities& capabilities) {
  return analyze_csr_impl(csr, n, capabilities, PanelRoutePolicy::Hybrid,
                          nullptr);
}

TaskPlan build_task_plan(const CSRMatrix& csr, const MatrixProfile& profile,
                         const PlannerParams& params) {
  return build_task_plan_impl(csr, profile, params, nullptr);
}

PlanValidationResult validate_task_plan(const TaskPlan& plan,
                                        const CSRMatrix* csr,
                                        bool exact_coverage) {
  return validate_task_plan_impl(plan, csr, exact_coverage, nullptr);
}

namespace detail {

MatrixProfile analyze_csr_with_workspace(
    const CSRMatrix& csr, int n, const HardwareCapabilities& capabilities,
    PanelRoutePolicy panel_policy, PaddedLayoutWorkspace* workspace) {
  if (workspace == nullptr) {
    throw std::invalid_argument("panel workspace output is null");
  }
  return analyze_csr_impl(csr, n, capabilities, panel_policy, workspace);
}

TaskPlan build_task_plan_with_workspace(
    const CSRMatrix& csr, const MatrixProfile& profile,
    const PlannerParams& params, const PaddedLayoutWorkspace& workspace) {
  return build_task_plan_impl(csr, profile, params, &workspace);
}

PlanValidationResult validate_task_plan_with_workspace(
    const TaskPlan& plan, const CSRMatrix* csr, bool exact_coverage,
    const PaddedLayoutWorkspace& workspace) {
  return validate_task_plan_impl(plan, csr, exact_coverage, &workspace);
}

}  // namespace detail

}  // namespace STCC
