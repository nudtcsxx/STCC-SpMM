#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

MATRIX="$TMPDIR/toy.mtx"
ACC_CSV="$TMPDIR/acc_result.csv"
MP_LOG="$TMPDIR/mpspmm.log"
MP_PRE="$TMPDIR/time_iter-2-4-cuda.csv"
LIBRA_LOG="$TMPDIR/libra.log"
SSPMM_LOG="$TMPDIR/sspmm.log"
OUT="$TMPDIR/external.csv"
STCC="$TMPDIR/STCC.csv"

cat > "$MATRIX" <<'MTX'
%%MatrixMarket matrix coordinate real general
16 16 4
1 1 1
2 3 2
8 5 3
16 16 4
MTX

cat > "$ACC_CSV" <<'CSV'
toy,32,0.900,10.0
CSV

cat > "$TMPDIR/accspmm.log" <<'LOG'
AccSpMM correctness_status=pass max_abs_error=0 max_allowed_abs=0.001 mismatches=0
LOG

cat > "$MP_LOG" <<'LOG'
matrix=/tmp/toy.mtx
# pack_columns_into_units 	[1.000 ms]
# match_units 			[0.250 ms]
# padding 			[0.050 ms]
# unwrap_metadata 		[1.500 ms]
MPSpMM result format: padded_M,K,nnz,elapsed_ms,gflops
16,16,4,0.70000ms,123.456
MP-SpMM correctness_status=pass max_abs_error=0 mismatches=0
LOG

cat > "$MP_PRE" <<'CSV'
dataSet,match_time(ms),padding_time(ms),total_time(ms)
toy,0.250,0.050,0.300
CSV

cat > "$LIBRA_LOG" <<'LOG'
matrix=toy.mtx rows=16 nnz=4 feature_dim=32
elapsed_ms=0.800000 max_abs_error=0.000000 max_allowed_abs=0.001000 mismatches=0
PASS
LOG

cat > "$SSPMM_LOG" <<'LOG'
SSpMM values_source=matrix_market
M = 16, K = 16, N = 32, NNZ = 4, Sparsity = 98.000000%
WMMA on TC Avager Performance = 0.128000 GFlops
Results verified: they agree.
LOG

"$SCRIPT_DIR/normalize_external_baseline_once.py" \
  --matrix "$MATRIX" \
  --feature-dim 32 \
  --output "$OUT" \
  --source normalizer_test \
  --accspmm-csv "$ACC_CSV" \
  --accspmm-log "$TMPDIR/accspmm.log" \
  --mpspmm-log "$MP_LOG" \
  --mpspmm-preprocess-csv "$MP_PRE" \
  --libra-log "$LIBRA_LOG" \
  --sspmm-log "$SSPMM_LOG" >/tmp/STCC_external_normalizer.log

python3 - "$OUT" <<'PY'
import csv
import sys
from pathlib import Path

rows = list(csv.DictReader(Path(sys.argv[1]).open()))
methods = {row["method"]: row for row in rows}
expected = {"accspmm_tf32", "libra_tf32_cuda_v2", "mp_spmm_iterative_2_4", "sspmm"}
missing = expected - set(methods)
if missing:
    raise SystemExit(f"missing normalized methods: {sorted(missing)}")
if methods["accspmm_tf32"]["correctness_status"] != "pass":
    raise SystemExit("AccSpMM correctness was not parsed as pass")
if methods["mp_spmm_iterative_2_4"]["preprocess_time_ms"] != "2.8":
    raise SystemExit("MP full preprocessing time was not parsed from Iterative-cuda log")
if "csv_match_padding_ms=0.3" not in methods["mp_spmm_iterative_2_4"]["notes"]:
    raise SystemExit("MP match+padding preprocessing CSV time was not retained in notes")
if methods["mp_spmm_iterative_2_4"]["correctness_status"] != "pass":
    raise SystemExit("MP correctness was not parsed as pass")
if methods["libra_tf32_cuda_v2"]["correctness_status"] != "pass":
    raise SystemExit("Libra correctness was not parsed as pass")
if methods["sspmm"]["correctness_status"] != "pass":
    raise SystemExit("SSpMM correctness was not parsed as pass")
if "values_source=matrix_market" not in methods["sspmm"]["notes"]:
    raise SystemExit("SSpMM value source was not retained in notes")
if abs(float(methods["sspmm"]["kernel_time_ms"]) - 0.002) > 1e-9:
    raise SystemExit("SSpMM kernel time was not derived from GFlops")
PY

cat > "$SSPMM_LOG" <<'LOG'
matrix=/tmp/other.mtx
feature_dim=32
SSpMM values_source=matrix_market
M = 16, K = 16, N = 32, NNZ = 4, Sparsity = 98.000000%
WMMA on TC Avager Performance = 0.128000 GFlops
Results verified: they agree.
LOG

"$SCRIPT_DIR/normalize_external_baseline_once.py" \
  --matrix "$MATRIX" \
  --feature-dim 32 \
  --output "$OUT.stale_sspmm" \
  --source normalizer_test \
  --sspmm-log "$SSPMM_LOG" >/tmp/STCC_external_normalizer_stale_sspmm.log

python3 - "$OUT.stale_sspmm" <<'PY'
import csv
import sys
from pathlib import Path

rows = list(csv.DictReader(Path(sys.argv[1]).open()))
if rows:
    raise SystemExit("stale SSpMM log for another matrix should not be normalized")
PY

cat > "$SSPMM_LOG" <<'LOG'
SSpMM values_source=random_fallback
M = 16, K = 16, N = 32, NNZ = 4, Sparsity = 98.000000%
WMMA on TC Avager Performance = 0.128000 GFlops
Results verified: they agree.
LOG

"$SCRIPT_DIR/normalize_external_baseline_once.py" \
  --matrix "$MATRIX" \
  --feature-dim 32 \
  --output "$OUT.random_sspmm" \
  --source normalizer_test \
  --sspmm-log "$SSPMM_LOG" >/tmp/STCC_external_normalizer_random_sspmm.log

python3 - "$OUT.random_sspmm" <<'PY'
import csv
import sys
from pathlib import Path

rows = list(csv.DictReader(Path(sys.argv[1]).open()))
if len(rows) != 1 or rows[0]["method"] != "sspmm":
    raise SystemExit("expected one SSpMM row")
if rows[0]["correctness_status"] != "unknown":
    raise SystemExit("random-value SSpMM should not be correctness-pass")
PY

cat > "$SSPMM_LOG" <<'LOG'
SSpMM values_source=matrix_market correctness_status=fail reason=value_not_representable_as_fp16
LOG

"$SCRIPT_DIR/normalize_external_baseline_once.py" \
  --matrix "$MATRIX" \
  --feature-dim 32 \
  --output "$OUT.sspmm_fail" \
  --source normalizer_test \
  --sspmm-log "$SSPMM_LOG" >/tmp/STCC_external_normalizer_sspmm_fail.log

python3 - "$OUT.sspmm_fail" <<'PY'
import csv
import sys
from pathlib import Path

rows = list(csv.DictReader(Path(sys.argv[1]).open()))
if len(rows) != 1 or rows[0]["method"] != "sspmm":
    raise SystemExit("expected one SSpMM fail row")
if rows[0]["correctness_status"] != "fail":
    raise SystemExit("explicit SSpMM value conversion failure should be fail")
PY

cat > "$STCC" <<'CSV'
matrix,M,K,N,nnz,method,kernel_time_ms,end_to_end_time_ms,preprocess_time_ms,correctness_status
toy.mtx,16,16,32,4,dual_bittcf_cuda_fallback,0.600,0.650,0.050,pass
CSV

python3 "$SCRIPT_DIR/sota_kernel_benchmark.py" \
  --result-dir "$TMPDIR" \
  --input-csv "$STCC" \
  --extra-csv "$OUT" \
  --output-prefix normalizer_acceptance \
  --strict-correctness \
  --acceptance-best-of accspmm_tf32,libra_tf32_cuda_v2,mp_spmm_iterative_2_4,sspmm \
  --acceptance-min-speedup 0.001 \
  --acceptance-by-n 32 \
  --preprocess-baseline mp_iterative_cuda >/tmp/STCC_external_reducer.log

grep -q 'mp_spmm_iterative_2_4' "$TMPDIR/normalizer_acceptance_preprocess_acceptance.csv"
grep -q '^32,1,1,' "$TMPDIR/normalizer_acceptance_acceptance_by_n.csv"

echo "external baseline normalizer smoke: PASS"
