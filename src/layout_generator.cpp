#include "STCC/layout_generator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "STCC/format_io.hpp"
#include "STCC/sptc_kernel.hpp"
#include "STCC/task_planner.hpp"
#include "panel_pipeline_internal.hpp"
#include "padded_layout_builder.hpp"

namespace STCC {
namespace {

void finalize_cuda_stats(DualBitTCF* format) {
  format->stats.task_count = static_cast<uint32_t>(format->tasks.size());
  format->stats.sp_task_count = 0;
  format->stats.cuda_task_count =
      static_cast<uint32_t>(format->cuda_task_ids.size());
  format->stats.hybrid_task_count = 0;
  format->stats.metadata_bytes =
      format->tasks.size() * sizeof(TaskDesc) +
      cuda_storage_count(*format) * (sizeof(int) + sizeof(float)) +
      format->cuda_row_id_local.size() * sizeof(uint16_t) +
      format->row_masks.size() * sizeof(uint64_t) +
      format->raw_masks_16x8.size() * sizeof(RawMask128) +
      format->task_cost.size() * sizeof(float);
  const float real = static_cast<float>(format->stats.real_nnz_in_tasks);
  const float false_zero = static_cast<float>(format->stats.false_zero_count);
  format->stats.false_zero_ratio =
      real + false_zero == 0.0F ? 0.0F : false_zero / (real + false_zero);
  format->stats.padding_ratio =
      real == 0.0F ? 0.0F : false_zero / real;
}

uint32_t pack_u16_pair(uint32_t lo, uint32_t hi) {
  return (lo & 0xffffU) | ((hi & 0xffffU) << 16U);
}

void finalize_selected_stats(DualBitTCF* format) {
  format->stats.task_count = static_cast<uint32_t>(format->tasks.size());
  format->stats.sp_task_count =
      static_cast<uint32_t>(format->sp_task_ids.size());
  format->stats.cuda_task_count =
      static_cast<uint32_t>(format->cuda_task_ids.size());
  format->stats.hybrid_task_count = 0;
  format->stats.metadata_bytes =
      format->tasks.size() * sizeof(TaskDesc) +
      format->sp_ptx_values.size() * sizeof(float) +
      format->sp_ptx_metadata.size() * sizeof(uint32_t) +
      format->sp_ptx_k_columns.size() * sizeof(uint32_t) +
      format->sp_ptx_k_columns_packed16.size() * sizeof(uint32_t) +
      format->padded_tc_block_ranges.size() * sizeof(uint32_t) +
      format->cuda_col_idx.size() * sizeof(int) +
      format->cuda_values.size() * sizeof(float) +
      format->cuda_row_id_local.size() * sizeof(uint16_t);
  const float real = static_cast<float>(format->stats.real_nnz_in_tasks);
  const float false_zero = static_cast<float>(format->stats.false_zero_count);
  format->stats.false_zero_ratio =
      real + false_zero == 0.0F ? 0.0F : false_zero / (real + false_zero);
  format->stats.padding_ratio =
      real == 0.0F ? 0.0F : false_zero / real;
}

std::vector<uint8_t> validate_padded_selection(
    const TaskPlan& task_plan, const ExecutionPlan& execution_plan) {
  std::vector<uint8_t> selection(task_plan.tasks.size(), 0U);
  auto mark = [&](const std::vector<uint32_t>& ids, uint8_t value) {
    for (const uint32_t id : ids) {
      if (id >= selection.size() || selection[id] != 0U) {
        throw std::invalid_argument(
            "execution plan task ids are out of range or overlap");
      }
      selection[id] = value;
    }
  };
  mark(execution_plan.sptc_task_ids, 1U);
  mark(execution_plan.cuda_task_ids, 2U);
  if (std::find(selection.begin(), selection.end(), 0U) != selection.end()) {
    throw std::invalid_argument("execution plan does not own every task");
  }
  for (const TaskEstimate& task : task_plan.tasks) {
    constexpr uint8_t kRequiredFlags = kTaskFlagSptcCandidate |
                                       kTaskFlagSptcLayout |
                                       kTaskFlagPaddedTc |
                                       kTaskFlagAccumulate;
    const uint8_t selected = selection[task.task_id];
    const bool route_matches =
        (task.route == TaskRoute::SpTC && selected == 1U) ||
        (task.route == TaskRoute::CUDA && selected == 2U);
    const bool adaptive_cuda_reroute =
        execution_plan.decision_reason == "panel_hybrid_adaptive_cuda" &&
        task.route == TaskRoute::SpTC && selected == 2U;
    if (task.source_kind != TaskSourceKind::PanelRowWindow ||
        !task.requires_accumulation ||
        (!route_matches && !adaptive_cuda_reroute) ||
        task.row_begin % 16U != 0U) {
      std::ostringstream message;
      message << "selected panel layout differs from planned task routes"
              << " task_id=" << task.task_id
              << " source_kind=" << static_cast<int>(task.source_kind)
              << " route=" << static_cast<int>(task.route)
              << " selected=" << static_cast<int>(selected)
              << " requires_accumulation=" << task.requires_accumulation
              << " row_begin=" << task.row_begin
              << " sptc_eligible=" << task.sptc_eligible
              << " flags=" << static_cast<int>(task.flags);
      throw std::invalid_argument(message.str());
    }
    if (task.route == TaskRoute::SpTC &&
        (!task.sptc_eligible || (task.flags & kRequiredFlags) != kRequiredFlags)) {
      throw std::invalid_argument("planned SpTC task is missing layout metadata");
    }
  }
  return selection;
}

void append_selected_sptc_task(
    DualBitTCF* format, const TaskEstimate& planned,
    const std::array<detail::PaddedGroupLayout, 4>& groups,
    const ConversionParams& params, bool pack_columns) {
  TaskDesc task;
  task.task_id = planned.task_id;
  task.row_base = planned.row_begin;
  task.value_offset = static_cast<uint32_t>(format->sp_ptx_values.size());
  task.meta_offset = static_cast<uint32_t>(format->sp_ptx_metadata.size());
  task.output_offset = planned.row_begin * static_cast<uint32_t>(params.n_tile);
  task.nnz_count = static_cast<uint16_t>(planned.real_nnz);
  task.false_zero_count = static_cast<uint16_t>(planned.false_zero_count);
  task.mma_count = 1U;
  task.row_span = static_cast<uint16_t>(planned.row_end - planned.row_begin);
  task.expected_mma = 1U;
  task.expected_fma = static_cast<uint16_t>(std::min<uint64_t>(
      static_cast<uint64_t>(planned.real_nnz) * params.n_tile,
      std::numeric_limits<uint16_t>::max()));
  task.n_tile_id = static_cast<uint8_t>(params.n_tile / 32);
  task.path_type = static_cast<uint8_t>(PathType::SpTC);
  task.flags = planned.flags & static_cast<uint8_t>(~kTaskFlagSptcFallback);
  task.estimated_cost = planned.sptc_cost;
  task.balance_group_id = static_cast<uint8_t>(std::min<int>(
      static_cast<int>(task.estimated_cost / 256.0F),
      std::numeric_limits<uint8_t>::max()));

  int first_real_col = std::numeric_limits<int>::max();
  for (const detail::PaddedGroupLayout& group : groups) {
    for (uint8_t position = 0; position < 4U; ++position) {
      if ((group.real_column_mask & static_cast<uint8_t>(1U << position)) !=
          0U) {
        first_real_col = std::min(first_real_col, group.columns[position]);
      }
    }
  }
  task.rhs_tile_id = static_cast<uint16_t>(std::min<int>(
      (first_real_col == std::numeric_limits<int>::max() ? 0 : first_real_col) /
          std::max(1, params.rhs_tile_width),
      std::numeric_limits<uint16_t>::max()));

  for (uint32_t half_row = 0; half_row < 16U; half_row += 8U) {
    for (uint32_t row = 0; row < 8U; ++row) {
      const uint32_t local_row = half_row + row;
      for (const detail::PaddedGroupLayout& group : groups) {
        format->sp_ptx_values.push_back(
            group.values[local_row][group.selected_positions[local_row][0]]);
        format->sp_ptx_values.push_back(
            group.values[local_row][group.selected_positions[local_row][1]]);
      }
    }
  }
  for (uint32_t row_pair = 0; row_pair < 8U; ++row_pair) {
    uint8_t positions[16] = {};
    for (uint32_t group = 0; group < 4U; ++group) {
      positions[group * 2U] = groups[group].selected_positions[row_pair][0];
      positions[group * 2U + 1U] =
          groups[group].selected_positions[row_pair][1];
      positions[8U + group * 2U] =
          groups[group].selected_positions[row_pair + 8U][0];
      positions[8U + group * 2U + 1U] =
          groups[group].selected_positions[row_pair + 8U][1];
    }
    format->sp_ptx_metadata.push_back(
        encode_sptc_ptx_metadata_word(positions));
  }
  for (const detail::PaddedGroupLayout& group : groups) {
    for (const int col : group.columns) {
      format->sp_ptx_k_columns.push_back(static_cast<uint32_t>(col));
    }
    if (pack_columns) {
      format->sp_ptx_k_columns_packed16.push_back(pack_u16_pair(
          static_cast<uint32_t>(group.columns[0]),
          static_cast<uint32_t>(group.columns[1])));
      format->sp_ptx_k_columns_packed16.push_back(pack_u16_pair(
          static_cast<uint32_t>(group.columns[2]),
          static_cast<uint32_t>(group.columns[3])));
    }
  }
  format->sp_task_ids.push_back(task.task_id);
  format->stats.real_nnz_in_tasks += task.nnz_count;
  format->stats.false_zero_count += task.false_zero_count;
  format->tasks.push_back(task);
}

void append_selected_cuda_task(
    DualBitTCF* format, const TaskEstimate& planned,
    const std::vector<detail::PaddedSourceEntry>& entries,
    const ConversionParams& params) {
  if (entries.size() > std::numeric_limits<uint16_t>::max()) {
    throw std::overflow_error("selected CUDA task exceeds serialized nnz range");
  }
  TaskDesc task;
  task.task_id = planned.task_id;
  task.row_base = planned.row_begin;
  task.index_offset = static_cast<uint32_t>(format->cuda_col_idx.size());
  task.row_id_offset = static_cast<uint32_t>(format->cuda_row_id_local.size());
  task.output_offset = planned.row_begin * static_cast<uint32_t>(params.n_tile);
  task.nnz_count = static_cast<uint16_t>(entries.size());
  task.row_span = static_cast<uint16_t>(planned.row_end - planned.row_begin);
  task.expected_fma = static_cast<uint16_t>(std::min<uint64_t>(
      static_cast<uint64_t>(entries.size()) * params.n_tile,
      std::numeric_limits<uint16_t>::max()));
  task.n_tile_id = static_cast<uint8_t>(params.n_tile / 32);
  task.path_type = static_cast<uint8_t>(PathType::CUDA);
  task.flags = kTaskFlagAccumulate;
  task.estimated_cost = planned.cuda_cost;
  task.balance_group_id = static_cast<uint8_t>(std::min<int>(
      static_cast<int>(task.estimated_cost / 256.0F),
      std::numeric_limits<uint8_t>::max()));
  int first_col = std::numeric_limits<int>::max();
  for (const detail::PaddedSourceEntry& entry : entries) {
    first_col = std::min(first_col, entry.col);
    format->cuda_col_idx.push_back(entry.col);
    format->cuda_values.push_back(entry.value);
    format->cuda_row_id_local.push_back(entry.local_row);
  }
  task.rhs_tile_id = static_cast<uint16_t>(std::min<int>(
      (first_col == std::numeric_limits<int>::max() ? 0 : first_col) /
          std::max(1, params.rhs_tile_width),
      std::numeric_limits<uint16_t>::max()));
  format->cuda_task_ids.push_back(task.task_id);
  format->stats.real_nnz_in_tasks += task.nnz_count;
  format->tasks.push_back(task);
}

DualBitTCF generate_selected_padded_layout(
    const CSRMatrix& csr, const TaskPlan& task_plan,
    const ExecutionPlan& execution_plan, const ConversionParams& params,
    const detail::PaddedLayoutWorkspace* workspace) {
  const PlanValidationResult validation =
      workspace == nullptr
          ? validate_task_plan(task_plan, &csr, true)
          : detail::validate_task_plan_with_workspace(
                task_plan, &csr, true, *workspace);
  if (!validation.ok) {
    throw std::invalid_argument("invalid padded task plan: " + validation.error);
  }
  const std::vector<uint8_t> selection =
      validate_padded_selection(task_plan, execution_plan);
  if (!execution_plan.sptc_task_ids.empty() &&
      !execution_plan.cuda_task_ids.empty() &&
      task_plan.matrix.tc_value_scale != 1.0F) {
    throw std::invalid_argument(
        "Mixed data layout does not support scaled SpTC values");
  }

  DualBitTCF format;
  format.source_name = csr.name;
  format.n_tile = params.n_tile;
  format.execution_path = ExecutionPath::PureCuda;
  format.planner_fingerprint = task_plan.planner_fingerprint;
  format.decision_reason = "pure_cuda_data_layout";
  format.stats.rows = csr.rows;
  format.stats.cols = csr.cols;
  format.stats.nnz = csr.nnz;
  format.tc_value_scale = task_plan.matrix.tc_value_scale > 0.0F
                              ? task_plan.matrix.tc_value_scale
                              : 1.0F;
  format.tc_output_scale = 1.0F / format.tc_value_scale;
  format.tasks.reserve(task_plan.tasks.size());
  format.sp_task_ids.reserve(execution_plan.sptc_task_ids.size());
  format.cuda_task_ids.reserve(execution_plan.cuda_task_ids.size());
  format.sp_ptx_values.reserve(execution_plan.sptc_task_ids.size() * 128U);
  format.sp_ptx_metadata.reserve(execution_plan.sptc_task_ids.size() * 8U);
  format.sp_ptx_k_columns.reserve(execution_plan.sptc_task_ids.size() * 16U);
  const bool pack_columns = params.n_tile == 32 && csr.cols <= 65536;
  if (pack_columns) {
    format.sp_ptx_k_columns_packed16.reserve(
        execution_plan.sptc_task_ids.size() * 8U);
  }
  const size_t block_count = static_cast<size_t>((csr.rows + 15) / 16);
  if (!execution_plan.sptc_task_ids.empty()) {
    format.padded_tc_block_starts.resize(block_count, 0U);
    format.padded_tc_block_ends.resize(block_count, 0U);
    format.padded_tc_block_ranges.resize(block_count * 2U, 0U);
  }

  size_t planned_index = 0;
  const float layout_value_scale = task_plan.matrix.tc_value_scale > 0.0F
                                       ? task_plan.matrix.tc_value_scale
                                       : 1.0F;
  const auto append_block = [&](const detail::PaddedBlockLayout& block) {
    const int row_base = block.row_base;
    const uint32_t sp_begin = static_cast<uint32_t>(format.sp_task_ids.size());
    for (const detail::PanelTaskLayout& layout : block.tasks) {
      if (planned_index >= task_plan.tasks.size()) {
        throw std::logic_error("panel layout produced extra tasks");
      }
      const TaskEstimate& planned = task_plan.tasks[planned_index];
      if (planned.task_id != planned_index ||
          planned.row_begin != static_cast<uint32_t>(row_base) ||
          planned.panel_index != layout.panel_index ||
          planned.source_nnz != layout.source_entries.size()) {
        throw std::logic_error("panel layout task order differs from plan");
      }
      if (selection[planned_index] == 1U) {
        if (layout.route != detail::PanelTaskRoute::SpTC) {
          throw std::logic_error("panel SpTC route differs from plan");
        }
        uint32_t real_nnz = 0;
        uint32_t false_zero = 0;
        for (const detail::PaddedGroupLayout& group : layout.groups) {
          real_nnz += group.real_nnz;
          false_zero += group.false_zero_count;
        }
        if (real_nnz != planned.real_nnz ||
            false_zero != planned.false_zero_count) {
          throw std::logic_error("panel SpTC statistics differ from plan");
        }
        append_selected_sptc_task(&format, planned, layout.groups, params,
                                  pack_columns);
      } else {
        const bool adaptive_cuda_reroute =
            execution_plan.decision_reason == "panel_hybrid_adaptive_cuda";
        const bool cuda_source_available =
            layout.route == detail::PanelTaskRoute::CUDA ||
            adaptive_cuda_reroute;
        if (!cuda_source_available ||
            planned.real_nnz != layout.source_entries.size() ||
            (!adaptive_cuda_reroute && planned.false_zero_count != 0U)) {
          std::ostringstream message;
          message << "panel CUDA statistics differ from plan"
                  << " task_id=" << planned.task_id
                  << " route=" << static_cast<int>(layout.route)
                  << " planned_real_nnz=" << planned.real_nnz
                  << " layout_entries=" << layout.source_entries.size()
                  << " planned_false_zero=" << planned.false_zero_count
                  << " reason=" << execution_plan.decision_reason;
          throw std::logic_error(message.str());
        }
        append_selected_cuda_task(&format, planned, layout.source_entries,
                                  params);
      }
      ++planned_index;
    }
    if (!execution_plan.sptc_task_ids.empty()) {
      const size_t block_id = static_cast<size_t>(row_base / 16);
      const uint32_t sp_end = static_cast<uint32_t>(format.sp_task_ids.size());
      format.padded_tc_block_starts[block_id] = sp_begin;
      format.padded_tc_block_ends[block_id] = sp_end;
      format.padded_tc_block_ranges[block_id * 2U] = sp_begin;
      format.padded_tc_block_ranges[block_id * 2U + 1U] = sp_end;
    }
  };
  if (workspace != nullptr) {
    if (workspace->blocks.size() != block_count ||
        workspace->value_scale != layout_value_scale ||
        workspace->n_tile != params.n_tile ||
        workspace->panel_policy != task_plan.panel_policy) {
      throw std::invalid_argument(
          "panel workspace does not match layout input");
    }
    for (const detail::PaddedBlockLayout& block : workspace->blocks) {
      append_block(block);
    }
  } else {
    const detail::PaddedLayoutWorkspace rebuilt =
        detail::build_padded_layout_workspace(
            csr, layout_value_scale, params.n_tile, task_plan.panel_policy,
            task_plan.matrix.sptc_available);
    for (const detail::PaddedBlockLayout& block : rebuilt.blocks) {
      append_block(block);
    }
  }
  if (planned_index != task_plan.tasks.size()) {
    throw std::logic_error("padded layout did not generate every planned task");
  }
  finalize_selected_stats(&format);
  return format;
}

}  // namespace

DualBitTCF generate_cuda_data_layout(const CSRMatrix& csr,
                                     const TaskPlan& task_plan,
                                     const ConversionParams& params) {
  if (params.enable_sptc_candidates || params.build_vector_row_tc ||
      params.build_tf32_window_tc) {
    throw std::invalid_argument(
        "Pure CUDA data layout generation received non-CUDA parameters");
  }
  const PlanValidationResult validation =
      validate_task_plan(task_plan, &csr, true);
  if (!validation.ok) {
    throw std::invalid_argument("invalid Pure CUDA task plan: " +
                                validation.error);
  }
  for (const TaskEstimate& task : task_plan.tasks) {
    if (task.source_kind != TaskSourceKind::Contiguous) {
      throw std::invalid_argument(
          "Pure CUDA data layout generation requires contiguous tasks");
    }
  }

  DualBitTCF format;
  format.source_name = csr.name;
  format.n_tile = params.n_tile;
  format.stats.rows = csr.rows;
  format.stats.cols = csr.cols;
  format.stats.nnz = csr.nnz;
  format.tc_value_scale = task_plan.matrix.tc_value_scale > 0.0F
                              ? task_plan.matrix.tc_value_scale
                              : 1.0F;
  format.tc_output_scale = 1.0F / format.tc_value_scale;
  format.tasks.reserve(task_plan.tasks.size());
  format.cuda_task_ids.reserve(task_plan.tasks.size());
  if (params.collect_diagnostics) {
    format.cuda_col_idx.reserve(static_cast<size_t>(csr.nnz));
    format.cuda_values.reserve(static_cast<size_t>(csr.nnz));
    format.cuda_row_id_local.reserve(static_cast<size_t>(csr.nnz));
    format.row_masks.reserve(task_plan.tasks.size());
    format.raw_masks_16x8.reserve(task_plan.tasks.size());
    format.task_cost.reserve(task_plan.tasks.size());
  } else {
    format.external_cuda_col_idx = csr.col_idx.data();
    format.external_cuda_values = csr.values.data();
    format.external_cuda_nnz = static_cast<size_t>(csr.nnz);
  }

  for (const TaskEstimate& planned : task_plan.tasks) {
    TaskDesc task;
    task.task_id = static_cast<uint32_t>(format.tasks.size());
    task.row_base = planned.row_begin;
    task.index_offset = params.collect_diagnostics
                            ? static_cast<uint32_t>(format.cuda_col_idx.size())
                            : static_cast<uint32_t>(planned.source_begin);
    task.row_id_offset =
        static_cast<uint32_t>(format.cuda_row_id_local.size());
    task.output_offset = planned.row_begin * static_cast<uint32_t>(params.n_tile);
    task.nnz_count = static_cast<uint16_t>(std::min<uint32_t>(
        planned.real_nnz, std::numeric_limits<uint16_t>::max()));
    task.false_zero_count = static_cast<uint16_t>(std::min<uint32_t>(
        planned.false_zero_count, std::numeric_limits<uint16_t>::max()));
    task.row_span = static_cast<uint16_t>(planned.row_end - planned.row_begin);
    task.expected_fma = static_cast<uint16_t>(std::min<uint64_t>(
        static_cast<uint64_t>(planned.real_nnz) *
            static_cast<uint64_t>(params.n_tile),
        std::numeric_limits<uint16_t>::max()));
    task.n_tile_id = static_cast<uint8_t>(params.n_tile / 32);
    task.path_type = static_cast<uint8_t>(PathType::CUDA);
    task.flags = planned.flags;
    task.estimated_cost = planned.cuda_cost;
    task.balance_group_id = static_cast<uint8_t>(std::min<int>(
        static_cast<int>(task.estimated_cost / 256.0F),
        std::numeric_limits<uint8_t>::max()));

    int min_col = csr.cols;
    for (uint32_t row = planned.row_begin; row < planned.row_end; ++row) {
      const int row_start = std::max<int>(
          static_cast<int>(planned.source_begin), csr.row_ptr[row]);
      const int row_end = std::min<int>(
          static_cast<int>(planned.source_end), csr.row_ptr[row + 1]);
      for (int ptr = row_start; ptr < row_end; ++ptr) {
        min_col = std::min(min_col, csr.col_idx[static_cast<size_t>(ptr)]);
        if (params.collect_diagnostics) {
          format.cuda_col_idx.push_back(
              csr.col_idx[static_cast<size_t>(ptr)]);
          format.cuda_values.push_back(csr.values[static_cast<size_t>(ptr)]);
          format.cuda_row_id_local.push_back(
              static_cast<uint16_t>(row - planned.row_begin));
        }
      }
    }
    const int rhs_tile_width = std::max(1, params.rhs_tile_width);
    task.rhs_tile_id = static_cast<uint16_t>(std::min<int>(
        min_col == csr.cols ? 0 : min_col / rhs_tile_width,
        std::numeric_limits<uint16_t>::max()));

    if (params.collect_diagnostics) {
      format.row_masks.push_back(build_row_mask_for_rows(
          static_cast<int>(planned.row_begin), static_cast<int>(task.row_span)));
      format.raw_masks_16x8.push_back(build_raw_mask_16x8(
          csr, static_cast<int>(planned.row_begin), 0));
      format.task_cost.push_back(task.estimated_cost);
    }
    format.cuda_task_ids.push_back(task.task_id);
    format.stats.false_zero_count += task.false_zero_count;
    format.stats.real_nnz_in_tasks += task.nnz_count;
    format.tasks.push_back(task);
  }

  finalize_cuda_stats(&format);
  return format;
}

DualBitTCF generate_cuda_data_layout(const CSRMatrix& csr,
                                     const TaskPlan& task_plan,
                                     const ExecutionPlan& execution_plan,
                                     const ConversionParams& params) {
  if (execution_plan.path != ExecutionPath::PureCuda ||
      !execution_plan.sptc_task_ids.empty()) {
    throw std::invalid_argument(
        "Pure CUDA data layout generation received a non-CUDA execution plan");
  }
  DualBitTCF format = generate_cuda_data_layout(csr, task_plan, params);
  format.execution_path = execution_plan.path;
  format.planner_fingerprint = task_plan.planner_fingerprint;
  format.decision_reason = execution_plan.decision_reason;
  return format;
}

DualBitTCF generate_sptc_data_layout(const CSRMatrix& csr,
                                     const TaskPlan& task_plan,
                                     const ConversionParams& params) {
  if (!params.enable_sptc_candidates || params.build_hybrid ||
      params.build_vector_row_tc || params.build_tf32_window_tc ||
      params.collect_diagnostics) {
    throw std::invalid_argument(
        "Pure SpTC data layout generation received incompatible parameters");
  }
  if (!task_plan.matrix.sptc_available ||
      task_plan.matrix.tc_value_scale <= 0.0F) {
    throw std::invalid_argument(
        "Pure SpTC data layout generation requires an SpTC-capable plan");
  }
  ExecutionPlan execution_plan;
  execution_plan.path = ExecutionPath::PureSpTC;
  execution_plan.sptc_task_ids.reserve(task_plan.tasks.size());
  for (const TaskEstimate& task : task_plan.tasks) {
    execution_plan.sptc_task_ids.push_back(task.task_id);
  }
  return generate_sptc_data_layout(csr, task_plan, execution_plan, params);
}

DualBitTCF generate_sptc_data_layout(const CSRMatrix& csr,
                                     const TaskPlan& task_plan,
                                     const ExecutionPlan& execution_plan,
                                     const ConversionParams& params) {
  if (execution_plan.path != ExecutionPath::PureSpTC ||
      !execution_plan.cuda_task_ids.empty()) {
    throw std::invalid_argument(
        "Pure SpTC data layout generation received a non-SpTC execution plan");
  }
  DualBitTCF format =
      generate_selected_padded_layout(csr, task_plan, execution_plan, params,
                                      nullptr);
  format.execution_path = execution_plan.path;
  format.planner_fingerprint = task_plan.planner_fingerprint;
  format.decision_reason = execution_plan.decision_reason;

  if (!format.cuda_task_ids.empty() || !format.hybrid_task_ids.empty() ||
      !format.cuda_col_idx.empty() || !format.cuda_values.empty() ||
      !format.cuda_row_id_local.empty() ||
      format.external_cuda_col_idx != nullptr ||
      format.external_cuda_values != nullptr || format.external_cuda_nnz != 0U) {
    throw std::logic_error("Pure SpTC data layout generated CUDA mirror data");
  }
  for (const TaskDesc& task : format.tasks) {
    if ((task.flags & kTaskFlagSptcFallback) != 0U) {
      throw std::logic_error(
          "Pure SpTC data layout generated a fallback task");
    }
  }
  const FormatValidationResult format_validation =
      validate_dual_bittcf(format, &csr, false);
  if (!format_validation.ok) {
    throw std::logic_error("invalid Pure SpTC data layout: " +
                           format_validation.message());
  }
  return format;
}

DualBitTCF generate_mixed_data_layout(const CSRMatrix& csr,
                                      const TaskPlan& task_plan,
                                      const ExecutionPlan& execution_plan,
                                      const ConversionParams& params) {
  if (execution_plan.path != ExecutionPath::Mixed ||
      execution_plan.sptc_task_ids.empty() ||
      execution_plan.cuda_task_ids.empty()) {
    throw std::invalid_argument(
        "Mixed data layout generation requires both execution task sets");
  }
  if (!params.enable_sptc_candidates || !params.build_hybrid ||
      params.build_vector_row_tc || params.build_tf32_window_tc ||
      params.collect_diagnostics) {
    throw std::invalid_argument(
        "Mixed data layout generation received incompatible parameters");
  }
  DualBitTCF format =
      generate_selected_padded_layout(csr, task_plan, execution_plan, params,
                                      nullptr);
  format.execution_path = execution_plan.path;
  format.planner_fingerprint = task_plan.planner_fingerprint;
  format.decision_reason = execution_plan.decision_reason;
  const FormatValidationResult validation =
      validate_dual_bittcf(format, &csr, false);
  if (!validation.ok) {
    throw std::logic_error("invalid Mixed data layout: " +
                           validation.message());
  }
  return format;
}

namespace {

DualBitTCF generate_panel_hybrid_data_layout_impl(
    const CSRMatrix& csr, const TaskPlan& task_plan,
    const ExecutionPlan& execution_plan, const ConversionParams& params,
    const detail::PaddedLayoutWorkspace* workspace) {
  if (!params.enable_sptc_candidates || params.build_vector_row_tc ||
      params.build_tf32_window_tc || params.collect_diagnostics) {
    throw std::invalid_argument(
        "PanelHybrid data layout generation received incompatible parameters");
  }
  if (execution_plan.path == ExecutionPath::PureSpTC &&
      !execution_plan.cuda_task_ids.empty()) {
    throw std::invalid_argument("Pure SpTC plan contains CUDA tasks");
  }
  if (execution_plan.path == ExecutionPath::PureCuda &&
      !execution_plan.sptc_task_ids.empty()) {
    throw std::invalid_argument("Pure CUDA plan contains SpTC tasks");
  }
  if (execution_plan.path == ExecutionPath::Mixed &&
      (execution_plan.sptc_task_ids.empty() ||
       execution_plan.cuda_task_ids.empty())) {
    throw std::invalid_argument("Mixed panel plan requires both task routes");
  }
  DualBitTCF format =
      generate_selected_padded_layout(csr, task_plan, execution_plan, params,
                                      workspace);
  format.execution_path = execution_plan.path;
  format.planner_fingerprint = task_plan.planner_fingerprint;
  format.decision_reason = execution_plan.decision_reason;
  const FormatValidationResult validation =
      validate_dual_bittcf(format, &csr, false);
  if (!validation.ok) {
    throw std::logic_error("invalid PanelHybrid data layout: " +
                           validation.message());
  }
  return format;
}

}  // namespace

DualBitTCF generate_panel_hybrid_data_layout(
    const CSRMatrix& csr, const TaskPlan& task_plan,
    const ExecutionPlan& execution_plan, const ConversionParams& params) {
  return generate_panel_hybrid_data_layout_impl(
      csr, task_plan, execution_plan, params, nullptr);
}

namespace detail {

DualBitTCF generate_panel_hybrid_data_layout_with_workspace(
    const CSRMatrix& csr, const TaskPlan& task_plan,
    const ExecutionPlan& execution_plan, const ConversionParams& params,
    const PaddedLayoutWorkspace& workspace) {
  return generate_panel_hybrid_data_layout_impl(
      csr, task_plan, execution_plan, params, &workspace);
}

}  // namespace detail

}  // namespace STCC
