cmake_minimum_required(VERSION 3.20)

project(STCCSpMM VERSION 0.1.0 LANGUAGES CXX)

option(STCC_ENABLE_CUDA "Build the CUDA fallback path when nvcc is available" ON)
option(STCC_BUILD_TESTS "Build STCC-SpMM smoke tests" ON)
set(STCC_SSPMM_ROOT "" CACHE PATH "Optional path to an SSpMM source root containing src/sspmm.cu and include/sspmm.cuh")

include("${CMAKE_CURRENT_LIST_DIR}/cmake/CudaGpuProfiles.cmake")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)
if(STCC_ENABLE_CUDA)
  find_package(CUDAToolkit QUIET)
endif()
if(STCC_ENABLE_CUDA AND CUDAToolkit_FOUND)
  spmm_configure_cuda_architectures()
  enable_language(CUDA)
  spmm_warn_for_cuda_architecture()
  set(STCC_CUDA_SOURCE src/cuda_fallback.cu)
  set(STCC_HAS_CUDA 1)
  set(STCC_SSPMM_SOURCE "")
  set(STCC_HAS_VECTOR_ROW_TC 0)
  if(NOT STCC_SSPMM_ROOT STREQUAL "")
    set(STCC_SSPMM_SOURCE "${STCC_SSPMM_ROOT}/src/sspmm.cu")
    set(STCC_SSPMM_INCLUDE_DIR "${STCC_SSPMM_ROOT}/include")
    if(NOT EXISTS "${STCC_SSPMM_SOURCE}" OR NOT EXISTS "${STCC_SSPMM_INCLUDE_DIR}/sspmm.cuh")
      message(FATAL_ERROR "STCC_SSPMM_ROOT must contain src/sspmm.cu and include/sspmm.cuh: ${STCC_SSPMM_ROOT}")
    endif()
    list(APPEND STCC_CUDA_SOURCE "${STCC_SSPMM_SOURCE}")
    set(STCC_HAS_VECTOR_ROW_TC 1)
  endif()
else()
  set(STCC_CUDA_SOURCE src/cuda_fallback_stub.cpp)
  set(STCC_HAS_CUDA 0)
  set(STCC_HAS_VECTOR_ROW_TC 0)
endif()

add_library(STCC_core
  src/converter.cpp
  src/execution_pipeline.cpp
  src/execution_planner.cpp
  src/format_io.cpp
  src/hbtp_scheduler.cpp
  src/hybrid_selector.cpp
  src/layout_generator.cpp
  src/STCC_preprocess.cpp
  src/mmio.cpp
  src/padded_layout_builder.cpp
  src/sptc_kernel.cpp
  src/spmm_cpu.cpp
  src/task_planner.cpp
  ${STCC_CUDA_SOURCE}
)

target_include_directories(STCC_core PUBLIC include)
target_link_libraries(STCC_core PUBLIC Threads::Threads)
if(STCC_HAS_VECTOR_ROW_TC)
  target_include_directories(STCC_core PRIVATE "${STCC_SSPMM_INCLUDE_DIR}")
endif()
target_compile_options(STCC_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
)

if(STCC_HAS_CUDA)
  target_compile_definitions(STCC_core PUBLIC STCC_HAS_CUDA=1)
  target_compile_definitions(STCC_core PUBLIC STCC_HAS_VECTOR_ROW_TC=${STCC_HAS_VECTOR_ROW_TC})
  set_source_files_properties(src/cuda_fallback.cu PROPERTIES CUDA_STANDARD 17)
  if(STCC_HAS_VECTOR_ROW_TC)
    set_source_files_properties("${STCC_SSPMM_SOURCE}" PROPERTIES CUDA_STANDARD 17)
  endif()
  target_link_libraries(STCC_core PUBLIC CUDA::cusparse)
else()
  target_compile_definitions(STCC_core PUBLIC STCC_HAS_CUDA=0)
  target_compile_definitions(STCC_core PUBLIC STCC_HAS_VECTOR_ROW_TC=0)
endif()

add_executable(format_debug_dump tools/format_debug_dump.cpp)
target_link_libraries(format_debug_dump PRIVATE STCC_core)

add_executable(STCC_benchmark tools/STCC_benchmark.cpp)
target_link_libraries(STCC_benchmark PRIVATE STCC_core)

add_executable(STCC_preprocess_report tools/STCC_preprocess_report.cpp)
target_link_libraries(STCC_preprocess_report PRIVATE STCC_core)

add_executable(STCC_preprocess tools/STCC_preprocess.cpp)
target_link_libraries(STCC_preprocess PRIVATE STCC_core)

add_executable(STCC_run tools/STCC_run.cpp)
target_link_libraries(STCC_run PRIVATE STCC_core)

add_executable(STCC_batch_run tools/STCC_batch_run.cpp)
target_link_libraries(STCC_batch_run PRIVATE STCC_core)

add_executable(hbtp_report tools/hbtp_report.cpp)
target_link_libraries(hbtp_report PRIVATE STCC_core)

add_executable(hybrid_selector_report tools/hybrid_selector_report.cpp)
target_link_libraries(hybrid_selector_report PRIVATE STCC_core)

add_executable(experiment_report tools/experiment_report.cpp)
target_link_libraries(experiment_report PRIVATE STCC_core)

add_executable(pipeline_oracle tools/pipeline_oracle.cpp)
target_link_libraries(pipeline_oracle PRIVATE STCC_core)

if(STCC_BUILD_TESTS)
  enable_testing()
  find_package(Python3 COMPONENTS Interpreter)
  add_executable(correctness_smoke tests/correctness_smoke.cpp)
  target_link_libraries(correctness_smoke PRIVATE STCC_core)
  add_test(NAME correctness_smoke COMMAND correctness_smoke)

  add_executable(sptc_layout_smoke tests/sptc_layout_smoke.cpp)
  target_link_libraries(sptc_layout_smoke PRIVATE STCC_core)
  add_test(NAME sptc_layout_smoke COMMAND sptc_layout_smoke)

  add_executable(mmio_fast_smoke tests/mmio_fast_smoke.cpp)
  target_link_libraries(mmio_fast_smoke PRIVATE STCC_core)
  add_test(NAME mmio_fast_smoke COMMAND mmio_fast_smoke)

  add_executable(panel_hybrid_test tests/panel_hybrid_test.cpp)
  target_link_libraries(panel_hybrid_test PRIVATE STCC_core)
  add_test(NAME panel_hybrid_test COMMAND panel_hybrid_test)

  add_executable(pipeline_regression_smoke tests/pipeline_regression_smoke.cpp)
  target_link_libraries(pipeline_regression_smoke PRIVATE STCC_core)
  add_test(NAME pipeline_regression_smoke COMMAND pipeline_regression_smoke)

  if(Python3_Interpreter_FOUND)
    add_test(NAME selector_only_smoke
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_selector_only_smoke.py
              $<TARGET_FILE:STCC_benchmark>)
    set_tests_properties(selector_only_smoke PROPERTIES SKIP_RETURN_CODE 77)
    if(STCC_HAS_CUDA)
      add_test(NAME cli_roundtrip_smoke
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_cli_roundtrip_smoke.py
                $<TARGET_FILE:STCC_preprocess>
                $<TARGET_FILE:STCC_run>)
    endif()
    add_test(NAME n128_probe_summary_smoke
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_n128_probe_summary_smoke.py
              ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME pipeline_oracle_runner_smoke
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_pipeline_oracle_runner.py
              ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_pipeline_oracle.py)
    add_test(NAME pipeline_oracle_warmup_smoke
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_pipeline_oracle_warmup.py
              $<TARGET_FILE:pipeline_oracle>)
    add_test(NAME random_5080_smoke_runner_test
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_5080_random_smoke.py
              ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_5080_random_smoke.py)
    add_test(NAME random_5080_smoke_analysis_test
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_analyze_5080_random_smoke.py
              ${CMAKE_CURRENT_SOURCE_DIR}/scripts/analyze_5080_random_smoke.py)
    add_test(NAME panel_policy_ablation_test
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_panel_policy_ablation.py)
    add_test(NAME external_baseline_evidence_smoke
      COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_external_baseline_evidence.sh)
  endif()
endif()
