#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

MANIFEST="$TMPDIR/manifest.csv"
MATRIX="$TMPDIR/a.mtx"
BUILD_DIR="$TMPDIR/build"
RESULT_DIR="$TMPDIR/results"
COUNTER="$TMPDIR/counter"
SKIP_CSV="$TMPDIR/skip.csv"

mkdir -p "$BUILD_DIR"

cat > "$MATRIX" <<'MTX'
%%MatrixMarket matrix coordinate real general
4 4 2
1 1 1
4 4 1
MTX

cat > "$MANIFEST" <<CSV
matrix,path,M,K,nnz,symmetric,pattern,density,avg_row_nnz,size_bucket
a,$MATRIX,4,4,2,false,false,0.125,0.5,tiny
CSV

cat > "$BUILD_DIR/STCC_benchmark" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
csv=""
n=""
matrix=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --csv)
      csv="$2"; shift 2 ;;
    --n)
      n="$2"; shift 2 ;;
    --matrix)
      matrix="$2"; shift 2 ;;
    *)
      shift ;;
  esac
done
count_file="${COUNT_FILE:?COUNT_FILE is required}"
current=0
if [[ -f "$count_file" ]]; then
  current="$(cat "$count_file")"
fi
echo $((current + 1)) > "$count_file"
cat > "$csv" <<CSV
matrix,N,method,time_ms,correctness_within_tolerance,preprocess_ms,path
$(basename "$matrix" .mtx),$n,cpu_reference,2.0,1,0.0,$matrix
$(basename "$matrix" .mtx),$n,STCC_selected,1.0,1,0.1,$matrix
CSV
SH
chmod +x "$BUILD_DIR/STCC_benchmark"

COUNT_FILE="$COUNTER" python3 "$SCRIPT_DIR/run_suitesparse_smoke.py" \
  --manifest "$MANIFEST" \
  --build-dir "$BUILD_DIR" \
  --result-dir "$RESULT_DIR" \
  --output-prefix resume \
  --limit 1 \
  --n 32 \
  --expected-methods cpu_reference,STCC_selected \
  >/tmp/STCC_suitesparse_smoke_resume_1.log

first_count="$(cat "$COUNTER")"
if [[ "$first_count" != "1" ]]; then
  echo "expected first run count 1, got $first_count" >&2
  exit 1
fi

COUNT_FILE="$COUNTER" python3 "$SCRIPT_DIR/run_suitesparse_smoke.py" \
  --manifest "$MANIFEST" \
  --build-dir "$BUILD_DIR" \
  --result-dir "$RESULT_DIR" \
  --output-prefix resume \
  --limit 1 \
  --n 32 \
  --expected-methods cpu_reference,STCC_selected \
  --resume \
  >/tmp/STCC_suitesparse_smoke_resume_2.log

second_count="$(cat "$COUNTER")"
if [[ "$second_count" != "1" ]]; then
  echo "resume reran completed case: count $second_count" >&2
  exit 1
fi

python3 - "$RESULT_DIR/resume_results.csv" "$RESULT_DIR/resume_status.csv" <<'PY'
import csv
import sys
from pathlib import Path

results = list(csv.DictReader(Path(sys.argv[1]).open()))
status = list(csv.DictReader(Path(sys.argv[2]).open()))
if len(results) != 2:
    raise SystemExit(f"expected two aggregate rows after resume, got {len(results)}")
if len(status) != 1 or status[0]["status"] != "ok":
    raise SystemExit(f"unexpected resume status rows: {status}")
if "_single/" not in status[0]["artifact"]:
    raise SystemExit(f"resume status should point at per-case artifact: {status[0]}")
PY

cat > "$BUILD_DIR/STCC_benchmark" <<'SH'
#!/usr/bin/env bash
echo "CUDA error: out of memory" >&2
exit 1
SH
chmod +x "$BUILD_DIR/STCC_benchmark"

python3 "$SCRIPT_DIR/run_suitesparse_smoke.py" \
  --manifest "$MANIFEST" \
  --build-dir "$BUILD_DIR" \
  --result-dir "$RESULT_DIR" \
  --output-prefix oom \
  --limit 1 \
  --n 32 \
  --expected-methods cpu_reference,STCC_selected \
  >/tmp/STCC_suitesparse_smoke_oom.log

cat > "$BUILD_DIR/STCC_benchmark" <<'SH'
#!/usr/bin/env bash
sleep 5
SH
chmod +x "$BUILD_DIR/STCC_benchmark"

python3 "$SCRIPT_DIR/run_suitesparse_smoke.py" \
  --manifest "$MANIFEST" \
  --build-dir "$BUILD_DIR" \
  --result-dir "$RESULT_DIR" \
  --output-prefix timeout \
  --limit 1 \
  --n 32 \
  --expected-methods cpu_reference,STCC_selected \
  --timeout 1 \
  >/tmp/STCC_suitesparse_smoke_timeout.log

python3 - "$RESULT_DIR/oom_status.csv" "$RESULT_DIR/timeout_status.csv" <<'PY'
import csv
import sys
from pathlib import Path

oom = list(csv.DictReader(Path(sys.argv[1]).open()))
timeout = list(csv.DictReader(Path(sys.argv[2]).open()))
if len(oom) != 1 or oom[0]["status"] != "oom":
    raise SystemExit(f"unexpected oom status: {oom}")
if len(timeout) != 1 or timeout[0]["status"] != "timeout":
    raise SystemExit(f"unexpected timeout status: {timeout}")
PY

cat > "$BUILD_DIR/STCC_benchmark" <<'SH'
#!/usr/bin/env bash
echo "skip policy failed to prevent execution" >&2
exit 99
SH
chmod +x "$BUILD_DIR/STCC_benchmark"

cat > "$SKIP_CSV" <<CSV
scope,matrix,N,status,reason
STCC,a,32,oom,test known failure
CSV

python3 "$SCRIPT_DIR/run_suitesparse_smoke.py" \
  --manifest "$MANIFEST" \
  --build-dir "$BUILD_DIR" \
  --result-dir "$RESULT_DIR" \
  --output-prefix skip \
  --limit 1 \
  --n 32 \
  --expected-methods cpu_reference,STCC_selected \
  --skip-cases "$SKIP_CSV" \
  --skip-scope STCC \
  >/tmp/STCC_suitesparse_smoke_skip.log

python3 - "$RESULT_DIR/skip_status.csv" "$RESULT_DIR/skip_results.csv" <<'PY'
import csv
import sys
from pathlib import Path

status = list(csv.DictReader(Path(sys.argv[1]).open()))
results = Path(sys.argv[2])
if len(status) != 1 or status[0]["status"] != "skipped_known_failure":
    raise SystemExit(f"unexpected skip status: {status}")
if results.exists() and results.read_text().strip():
    raise SystemExit("known-failure skip should not append aggregate rows")
if "test known failure" not in status[0]["notes"]:
    raise SystemExit(f"skip reason missing from notes: {status[0]}")
PY

echo "SuiteSparse smoke resume: PASS"
