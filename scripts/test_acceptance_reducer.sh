#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TMP_ROOT="${TMPDIR:-/tmp}/STCC_acceptance_reducer_test.$$"
trap 'rm -rf "$TMP_ROOT"' EXIT

mkdir -p "$TMP_ROOT/pass" "$TMP_ROOT/fail"

cat > "$TMP_ROOT/pass/input.csv" <<'CSV'
matrix,M,K,N,nnz,method,kernel_time_ms,end_to_end_time_ms,preprocess_time_ms,correctness_status,source
m1,10,10,32,20,dual_bittcf_cuda_two_stage,1.0,1.4,0.4,pass,STCC
m1,10,10,32,20,accspmm_tf32,1.2,1.2,NA,pass,acc
m1,10,10,32,20,libra_tf32_cuda_v2,1.1,1.5,0.3,pass,libra
m1,10,10,32,20,mp_spmm_iterative_2_4,1.4,2.4,1.0,pass,mp
m1,10,10,32,20,sspmm,1.3,1.3,NA,pass,sspmm
m2,10,10,128,20,dual_bittcf_cuda_two_stage,2.0,2.5,0.5,pass,STCC
m2,10,10,128,20,accspmm_tf32,2.4,2.4,NA,pass,acc
m2,10,10,128,20,mp_spmm_iterative_2_4,2.3,3.5,1.3,pass,mp
m2,10,10,128,20,sspmm,2.2,2.2,NA,pass,sspmm
CSV

cat > "$TMP_ROOT/fail/input.csv" <<'CSV'
matrix,M,K,N,nnz,method,kernel_time_ms,end_to_end_time_ms,preprocess_time_ms,correctness_status,source
m1,10,10,32,20,dual_bittcf_cuda_two_stage,1.0,2.2,1.2,pass,STCC
m1,10,10,32,20,accspmm_tf32,1.01,1.01,NA,pass,acc
m1,10,10,32,20,mp_spmm_iterative_2_4,1.02,1.5,0.3,pass,mp
m2,10,10,128,20,dual_bittcf_cuda_two_stage,2.0,2.5,0.5,pass,STCC
m2,10,10,128,20,accspmm_tf32,2.4,2.4,NA,pass,acc
m2,10,10,128,20,mp_spmm_iterative_2_4,2.3,3.5,1.3,pass,mp
CSV

cat > "$TMP_ROOT/fail/input_baseline_failed.csv" <<'CSV'
matrix,M,K,N,nnz,method,kernel_time_ms,end_to_end_time_ms,preprocess_time_ms,correctness_status,source
m1,10,10,32,20,STCC_selected,1.0,1.2,0.2,pass,STCC
m1,10,10,32,20,accspmm_tf32,0.5,0.5,NA,fail,acc
m1,10,10,32,20,libra_tf32_cuda_v2,0.6,0.6,NA,fail,libra
m1,10,10,32,20,mp_spmm_iterative_2_4,1.2,2.2,1.0,pass,mp
CSV

COMMON_ARGS=(
  --strict-correctness
  --acceptance-best-of accspmm_tf32,libra_tf32_cuda_v2,mp_spmm_iterative_2_4,sspmm
  --acceptance-min-speedup 1.05
  --acceptance-by-n 32,128
  --preprocess-baseline mp_spmm_iterative_2_4
)

"$PYTHON_BIN" "$ROOT/scripts/sota_kernel_benchmark.py" \
  --result-dir "$TMP_ROOT/pass" \
  --input-csv input.csv \
  --output-prefix accept \
  "${COMMON_ARGS[@]}" >/tmp/STCC_acceptance_pass.log

grep -q '^32,1,1,1.1,1.1,1.05,pass,' "$TMP_ROOT/pass/accept_acceptance_by_n.csv"
grep -q '^128,1,1,1.1,1.1,1.05,pass,' "$TMP_ROOT/pass/accept_acceptance_by_n.csv"
grep -q '^32,1,1,0.4,1,2.5,mp_spmm_iterative_2_4,pass,' "$TMP_ROOT/pass/accept_preprocess_acceptance.csv"
grep -q '^128,1,1,0.5,1.3,2.6,mp_spmm_iterative_2_4,pass,' "$TMP_ROOT/pass/accept_preprocess_acceptance.csv"
grep -qF '## Configured Acceptance Gates' "$TMP_ROOT/pass/accept_run_report.md"
grep -qF 'Kernel best-of baseline filters' "$TMP_ROOT/pass/accept_run_report.md"
grep -qF '| 32 | 1 | `1.1` | `1.05` | pass |  |' "$TMP_ROOT/pass/accept_run_report.md"
grep -qF '| 128 | 1 | `1.1` | `1.05` | pass |  |' "$TMP_ROOT/pass/accept_run_report.md"
grep -qF '## Configured Baseline Coverage' "$TMP_ROOT/pass/accept_run_report.md"
grep -qF '## Optional / Not Configured Baselines' "$TMP_ROOT/pass/accept_run_report.md"

set +e
"$PYTHON_BIN" "$ROOT/scripts/sota_kernel_benchmark.py" \
  --result-dir "$TMP_ROOT/fail" \
  --input-csv input.csv \
  --output-prefix accept \
  "${COMMON_ARGS[@]}" >"$TMP_ROOT/fail/run.log" 2>&1
status=$?
set -e

if [[ "$status" -eq 0 ]]; then
  echo "expected failing acceptance scenario to exit nonzero" >&2
  exit 1
fi

grep -q 'ACCEPTANCE_FAIL: N=32 kernel acceptance failed: gmean_below_1.05' "$TMP_ROOT/fail/run.log"
grep -q 'ACCEPTANCE_FAIL: N=32 preprocess acceptance failed: STCC_gmean_not_less_than_baseline' "$TMP_ROOT/fail/run.log"
grep -q '^32,1,1,1.01,1.01,1.05,fail,gmean_below_1.05' "$TMP_ROOT/fail/accept_acceptance_by_n.csv"
grep -q '^32,1,1,1.2,0.3,0.25,mp_spmm_iterative_2_4,fail,STCC_gmean_not_less_than_baseline' \
  "$TMP_ROOT/fail/accept_preprocess_acceptance.csv"

"$PYTHON_BIN" "$ROOT/scripts/sota_kernel_benchmark.py" \
  --result-dir "$TMP_ROOT/fail" \
  --input-csv input_baseline_failed.csv \
  --output-prefix failed_baseline_report \
  --strict-correctness \
  --acceptance-best-of accspmm_tf32,libra_tf32_cuda_v2,mp_spmm_iterative_2_4 \
  --acceptance-min-speedup 1.05 \
  --acceptance-by-n 32 \
  --preprocess-baseline mp_spmm_iterative_2_4 >/tmp/STCC_acceptance_failed_baseline.log

grep -q '^Acc-SpMM / 2025,present_but_correctness_failed,RTX 4090 SOTA comparison,matched_methods=accspmm_tf32; correctness_statuses=accspmm_tf32:fail' \
  "$TMP_ROOT/fail/failed_baseline_report_missing_baselines.csv"
grep -q '^libra,present_but_correctness_failed,local baseline already requested,matched_methods=libra_tf32_cuda_v2; correctness_statuses=libra_tf32_cuda_v2:fail' \
  "$TMP_ROOT/fail/failed_baseline_report_missing_baselines.csv"
grep -q '^m1,32,10,10,20,unknown,best_external::mp_spmm_iterative_2_4' \
  "$TMP_ROOT/fail/failed_baseline_report_best_external.csv"

echo "acceptance reducer smoke: PASS"
