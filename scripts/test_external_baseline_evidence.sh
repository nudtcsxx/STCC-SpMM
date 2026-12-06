#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TMP_ROOT="${TMPDIR:-/tmp}/STCC_external_baseline_evidence_test.$$"
trap 'rm -rf "$TMP_ROOT"' EXIT

mkdir -p "$TMP_ROOT/reducer" "$TMP_ROOT/out"

cat > "$TMP_ROOT/reducer/suitesparse1000_kernel_comparison_results.csv" <<'CSV'
matrix,matrix_raw,N,M,K,nnz,method,family,source_file,source,kernel_time_ms,end_to_end_time_ms,preprocess_time_ms,correctness_status,notes
sq1,sq1.mtx,32,10,10,20,accspmm_tf32,baseline,unit,unit,1,1,NA,pass,
sq1,sq1.mtx,128,10,10,20,accspmm_tf32,baseline,unit,unit,1,1,NA,pass,
sq2,sq2.mtx,32,12,12,24,libra_tf32_cuda_v2,baseline,unit,unit,1,1,NA,pass,
sq2,sq2.mtx,128,12,12,24,libra_tf32_cuda_v2,baseline,unit,unit,1,1,NA,pass,
rect1,rect1.mtx,32,10,20,30,mp_spmm_iterative_2_4,baseline,unit,unit,1,1,NA,pass,
rect1,rect1.mtx,128,10,20,30,mp_spmm_iterative_2_4,baseline,unit,unit,1,1,NA,pass,
rect2,rect2.mtx,32,20,10,30,sspmm,baseline,unit,unit,1,1,NA,pass,
rect2,rect2.mtx,128,20,10,30,sspmm,baseline,unit,unit,1,1,NA,pass,
CSV

cat > "$TMP_ROOT/reducer/suitesparse1000_kernel_comparison_paired.csv" <<'CSV'
matrix,N,M,K,nnz,bucket_label,baseline_method,baseline_source,baseline_name,baseline_kernel_time_ms,baseline_correctness_status,STCC_method,STCC_source,STCC_kernel_time_ms,STCC_speedup_over_baseline_kernel,baseline_speedup_over_STCC_kernel,winner
sq1,32,10,10,20,unknown,accspmm_tf32,unit,accspmm_tf32,1,pass,STCC_selected,unit,0.5,2,0.5,STCC
sq1,128,10,10,20,unknown,accspmm_tf32,unit,accspmm_tf32,1,pass,STCC_selected,unit,0.5,2,0.5,STCC
sq2,32,12,12,24,unknown,libra_tf32_cuda_v2,unit,libra_tf32_cuda_v2,1,pass,STCC_selected,unit,0.5,2,0.5,STCC
sq2,128,12,12,24,unknown,libra_tf32_cuda_v2,unit,libra_tf32_cuda_v2,1,pass,STCC_selected,unit,0.5,2,0.5,STCC
rect1,32,10,20,30,unknown,mp_spmm_iterative_2_4,unit,mp_spmm_iterative_2_4,1,pass,STCC_selected,unit,2,0.5,2,baseline
rect1,128,10,20,30,unknown,mp_spmm_iterative_2_4,unit,mp_spmm_iterative_2_4,1,pass,STCC_selected,unit,2,0.5,2,baseline
rect2,32,20,10,30,unknown,sspmm,unit,sspmm,1,pass,STCC_selected,unit,1,1,1,tie
rect2,128,20,10,30,unknown,sspmm,unit,sspmm,1,pass,STCC_selected,unit,1,1,1,tie
CSV

cat > "$TMP_ROOT/reducer/suitesparse1000_kernel_comparison_missing_baselines.csv" <<'CSV'
baseline,status,required_for,notes
FlashSparse / PPoPP 2025,missing_adapter_or_results,2025 SOTA kernel claim,no numeric correctness row
cuTeSpMM / 2025,missing_adapter_or_results,2025 tensor-core SOTA comparison,upstream unit values only
CSV

"$PYTHON_BIN" "$ROOT/scripts/summarize_external_baseline_evidence.py" \
  --reducer-dir "$TMP_ROOT/reducer" \
  --output-dir "$TMP_ROOT/out" >/tmp/STCC_external_baseline_evidence.log

grep -q 'EXTERNAL_BASELINE_EVIDENCE_PASS' /tmp/STCC_external_baseline_evidence.log

"$PYTHON_BIN" - <<'PY' "$TMP_ROOT/out/baseline_evidence_coverage.csv" "$TMP_ROOT/out/baseline_restricted_claims.csv"
import csv
import sys
from pathlib import Path
coverage = {row['baseline_name']: row for row in csv.DictReader(Path(sys.argv[1]).open())}
restricted = {row['baseline']: row for row in csv.DictReader(Path(sys.argv[2]).open())}
if coverage['accspmm_tf32']['paired_nonsquare_matrices'] != '0':
    raise SystemExit('AccSpMM should remain square-only in smoke')
if coverage['libra_tf32_cuda_v2']['coverage_note'] != 'square_only_current_claim; non-square rows excluded from paper-grade claim':
    raise SystemExit(f"unexpected libra note: {coverage['libra_tf32_cuda_v2']['coverage_note']}")
if coverage['mp_spmm_iterative_2_4']['paired_nonsquare_matrices'] != '1':
    raise SystemExit('MP-SpMM should include non-square coverage')
if restricted['FlashSparse / PPoPP 2025']['final_claim_policy'] != 'exclude_until_numeric_correctness_pass':
    raise SystemExit('FlashSparse policy not enforced')
if restricted['cuTeSpMM / 2025']['final_claim_policy'] != 'exclude_until_numeric_values_and_correctness_pass':
    raise SystemExit('cuTeSpMM policy not enforced')
if restricted['Voltrix / 2025']['final_claim_policy'] != 'exclude_on_rtx4090_sm89_without_sm90a_hardware':
    raise SystemExit('Voltrix policy not enforced')
PY

cp -r "$TMP_ROOT/reducer" "$TMP_ROOT/fail-reducer"
"$PYTHON_BIN" - <<'PY' "$TMP_ROOT/fail-reducer/suitesparse1000_kernel_comparison_paired.csv"
from pathlib import Path
p = Path(__import__('sys').argv[1])
text = p.read_text()
text = text.replace('sq1,32,10,10,20,unknown,accspmm_tf32,unit,accspmm_tf32,1,pass,',
                    'sq1,32,10,10,20,unknown,accspmm_tf32,unit,accspmm_tf32,1,fail,')
p.write_text(text)
PY
set +e
"$PYTHON_BIN" "$ROOT/scripts/summarize_external_baseline_evidence.py" \
  --reducer-dir "$TMP_ROOT/fail-reducer" \
  --output-dir "$TMP_ROOT/fail-out" >"$TMP_ROOT/fail.log" 2>&1
status=$?
set -e
if [[ "$status" -eq 0 ]]; then
  echo 'expected evidence audit to fail on non-pass paired baseline correctness' >&2
  exit 1
fi
grep -q 'EXTERNAL_BASELINE_EVIDENCE_FAIL: 1 violations' "$TMP_ROOT/fail.log"

echo 'external baseline evidence smoke: PASS'
