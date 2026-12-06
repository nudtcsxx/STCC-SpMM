#pragma once

#include "STCC/converter.hpp"
#include "STCC/csr.hpp"
#include "STCC/dual_bittcf.hpp"
#include "STCC/execution_plan.hpp"

namespace STCC {

DualBitTCF generate_cuda_data_layout(const CSRMatrix& csr,
                                     const TaskPlan& task_plan,
                                     const ConversionParams& params);

DualBitTCF generate_cuda_data_layout(const CSRMatrix& csr,
                                     const TaskPlan& task_plan,
                                     const ExecutionPlan& execution_plan,
                                     const ConversionParams& params);

DualBitTCF generate_sptc_data_layout(const CSRMatrix& csr,
                                     const TaskPlan& task_plan,
                                     const ConversionParams& params);

DualBitTCF generate_sptc_data_layout(const CSRMatrix& csr,
                                     const TaskPlan& task_plan,
                                     const ExecutionPlan& execution_plan,
                                     const ConversionParams& params);

DualBitTCF generate_mixed_data_layout(const CSRMatrix& csr,
                                      const TaskPlan& task_plan,
                                      const ExecutionPlan& execution_plan,
                                      const ConversionParams& params);

DualBitTCF generate_panel_hybrid_data_layout(
    const CSRMatrix& csr, const TaskPlan& task_plan,
    const ExecutionPlan& execution_plan, const ConversionParams& params);

}  // namespace STCC
