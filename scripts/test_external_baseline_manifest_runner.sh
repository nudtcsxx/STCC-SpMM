#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

MANIFEST="$TMPDIR/manifest.csv"
MATRIX_A="$TMPDIR/a.mtx"
MATRIX_B="$TMPDIR/b.mtx"
MATRIX_C="$TMPDIR/c.mtx"
RESULT_DIR="$TMPDIR/results"
RUN_SCRIPT="$TMPDIR/mock_run.sh"
OOM_SCRIPT="$TMPDIR/mock_oom.sh"
SLEEP_SCRIPT="$TMPDIR/mock_sleep.sh"
COUNTER="$TMPDIR/counter"
SCRATCH_COUNTER="$TMPDIR/scratch_counter"
METHOD_COUNTER="$TMPDIR/method_counter"
SKIP_CSV="$TMPDIR/skip.csv"
SCRATCH_REPO="$TMPDIR/scratch_repo"

cat > "$MATRIX_A" <<'MTX'
%%MatrixMarket matrix coordinate real general
4 4 2
1 1 1
4 4 1
MTX

cat > "$MATRIX_B" <<'MTX'
%%MatrixMarket matrix coordinate real general
8 8 6
1 1 1
2 2 1
3 3 1
4 4 1
5 5 1
6 6 1
MTX

cat > "$MATRIX_C" <<'MTX'
%%MatrixMarket matrix coordinate real general
4 8 3
1 1 1
2 3 1
4 8 1
MTX

cat > "$MANIFEST" <<CSV
matrix,path,M,K,nnz,size_bucket,shape_bucket,density_bucket
a,$MATRIX_A,4,4,2,tiny,square,dense
c,$MATRIX_C,4,8,3,tiny,wide,dense
b,$MATRIX_B,8,8,6,tiny,square,dense
CSV

cat > "$RUN_SCRIPT" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
count_file="${COUNT_FILE:?COUNT_FILE is required}"
current=0
if [[ -f "$count_file" ]]; then
  current="$(cat "$count_file")"
fi
echo $((current + 1)) > "$count_file"
cat > "${CANONICAL_CSV:?CANONICAL_CSV is required}" <<CSV
matrix,N,method,time_ms,correctness_within_tolerance,preprocess_ms
$(basename "$SAMPLE_MATRIX" .mtx),$FEATURE_DIM,accspmm_tf32,1.0,1,0.1
CSV
SH
chmod +x "$RUN_SCRIPT"

cat > "$OOM_SCRIPT" <<'SH'
#!/usr/bin/env bash
echo "CUDA error: out of memory" >&2
exit 1
SH
chmod +x "$OOM_SCRIPT"

cat > "$SLEEP_SCRIPT" <<'SH'
#!/usr/bin/env bash
sleep 5
SH
chmod +x "$SLEEP_SCRIPT"

python3 "$SCRIPT_DIR/run_external_baselines_manifest.py" \
  --repo-root "$ROOT" \
  --manifest "$MANIFEST" \
  --result-dir "$RESULT_DIR" \
  --output-prefix dryrun \
  --n 32 128 \
  --limit 1 \
  --require-existing \
  --dry-run >/tmp/STCC_external_manifest_runner.log

python3 - "$RESULT_DIR/dryrun_selection.csv" "$RESULT_DIR/dryrun_status.csv" <<'PY'
import csv
import sys
from pathlib import Path

selection = list(csv.DictReader(Path(sys.argv[1]).open()))
status = list(csv.DictReader(Path(sys.argv[2]).open()))
if [row["matrix"] for row in selection] != ["a"]:
    raise SystemExit(f"unexpected selection: {selection}")
if len(status) != 2:
    raise SystemExit(f"expected two N statuses, got {len(status)}")
if {row["N"] for row in status} != {"32", "128"}:
    raise SystemExit(f"unexpected N status rows: {status}")
if any(row["status"] != "no_rows" for row in status):
    raise SystemExit(f"dry-run should produce no_rows statuses: {status}")
PY

COUNT_FILE="$COUNTER" python3 "$SCRIPT_DIR/run_external_baselines_manifest.py" \
  --repo-root "$ROOT" \
  --manifest "$MANIFEST" \
  --result-dir "$RESULT_DIR" \
  --output-prefix resume \
  --n 32 \
  --limit 1 \
  --require-existing \
  --run-script "$RUN_SCRIPT" >/tmp/STCC_external_manifest_runner_resume_1.log

first_count="$(cat "$COUNTER")"
if [[ "$first_count" != "1" ]]; then
  echo "expected first run count 1, got $first_count" >&2
  exit 1
fi

COUNT_FILE="$COUNTER" python3 "$SCRIPT_DIR/run_external_baselines_manifest.py" \
  --repo-root "$ROOT" \
  --manifest "$MANIFEST" \
  --result-dir "$RESULT_DIR" \
  --output-prefix resume \
  --n 32 \
  --limit 1 \
  --require-existing \
  --run-script "$RUN_SCRIPT" \
  --resume >/tmp/STCC_external_manifest_runner_resume_2.log

second_count="$(cat "$COUNTER")"
if [[ "$second_count" != "1" ]]; then
  echo "resume reran completed case: count $second_count" >&2
  exit 1
fi

COUNT_FILE="$METHOD_COUNTER" python3 "$SCRIPT_DIR/run_external_baselines_manifest.py" \
  --repo-root "$ROOT" \
  --manifest "$MANIFEST" \
  --result-dir "$RESULT_DIR" \
  --output-prefix methods \
  --n 32 128 \
  --limit 1 \
  --require-existing \
  --run-script "$RUN_SCRIPT" \
  --run-methods AccSpMM,SSpMM,MPSpMM,libra >/tmp/STCC_external_manifest_runner_methods.log

grep -q 'start matrix=a N=32 methods=AccSpMM,SSpMM,MPSpMM' /tmp/STCC_external_manifest_runner_methods.log
grep -q 'start matrix=a N=128 methods=AccSpMM,SSpMM,MPSpMM,libra' /tmp/STCC_external_manifest_runner_methods.log

COUNT_FILE="$METHOD_COUNTER" python3 "$SCRIPT_DIR/run_external_baselines_manifest.py" \
  --repo-root "$ROOT" \
  --manifest "$MANIFEST" \
  --result-dir "$RESULT_DIR" \
  --output-prefix methods_nonsquare \
  --n 32 128 \
  --offset 1 \
  --limit 1 \
  --require-existing \
  --run-script "$RUN_SCRIPT" \
  --run-methods AccSpMM,SSpMM,MPSpMM,libra >/tmp/STCC_external_manifest_runner_methods_nonsquare.log

grep -q 'start matrix=c N=32 methods=SSpMM,MPSpMM' /tmp/STCC_external_manifest_runner_methods_nonsquare.log
grep -q 'start matrix=c N=128 methods=SSpMM,MPSpMM' /tmp/STCC_external_manifest_runner_methods_nonsquare.log

python3 - "$RESULT_DIR/resume.csv" "$RESULT_DIR/resume_status.csv" <<'PY'
import csv
import sys
from pathlib import Path

results = list(csv.DictReader(Path(sys.argv[1]).open()))
status = list(csv.DictReader(Path(sys.argv[2]).open()))
if len(results) != 1:
    raise SystemExit(f"expected one aggregate row after resume, got {len(results)}")
if len(status) != 1 or status[0]["status"] != "ok":
    raise SystemExit(f"unexpected resume status rows: {status}")
if "_single/" not in status[0]["artifact"]:
    raise SystemExit(f"resume status should point at per-case artifact: {status[0]}")
PY

mkdir -p \
  "$SCRATCH_REPO/baseline/MP-SpMM/.run_spmm_once/data_root/dataset_mp_processed/stale" \
  "$SCRATCH_REPO/baseline/SSpMM/.run_spmm_once/benchmark/dlmc-v8/minimal/stale"
touch \
  "$SCRATCH_REPO/baseline/MP-SpMM/.run_spmm_once/data_root/dataset_mp_processed/stale/cache.bin" \
  "$SCRATCH_REPO/baseline/SSpMM/.run_spmm_once/benchmark/dlmc-v8/minimal/stale/cache.smtx"

COUNT_FILE="$SCRATCH_COUNTER" python3 "$SCRIPT_DIR/run_external_baselines_manifest.py" \
  --repo-root "$SCRATCH_REPO" \
  --manifest "$MANIFEST" \
  --result-dir "$RESULT_DIR" \
  --output-prefix scratch \
  --n 32 \
  --limit 1 \
  --require-existing \
  --run-script "$RUN_SCRIPT" \
  --clean-scratch-after-case >/tmp/STCC_external_manifest_runner_scratch.log

if find "$SCRATCH_REPO/baseline/MP-SpMM/.run_spmm_once/data_root/dataset_mp_processed" -type f | grep -q .; then
  echo "MP-SpMM scratch cache was not cleaned" >&2
  exit 1
fi
if find "$SCRATCH_REPO/baseline/SSpMM/.run_spmm_once/benchmark/dlmc-v8/minimal" -type f | grep -q .; then
  echo "SSpMM scratch cache was not cleaned" >&2
  exit 1
fi

python3 "$SCRIPT_DIR/run_external_baselines_manifest.py" \
  --repo-root "$ROOT" \
  --manifest "$MANIFEST" \
  --result-dir "$RESULT_DIR" \
  --output-prefix oom \
  --n 32 \
  --limit 1 \
  --require-existing \
  --run-script "$OOM_SCRIPT" >/tmp/STCC_external_manifest_runner_oom.log

python3 "$SCRIPT_DIR/run_external_baselines_manifest.py" \
  --repo-root "$ROOT" \
  --manifest "$MANIFEST" \
  --result-dir "$RESULT_DIR" \
  --output-prefix timeout \
  --n 32 \
  --limit 1 \
  --require-existing \
  --timeout 1 \
  --run-script "$SLEEP_SCRIPT" >/tmp/STCC_external_manifest_runner_timeout.log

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

cat > "$SKIP_CSV" <<CSV
scope,matrix,N,status,reason
external,a,32,timeout,test known failure
CSV

COUNT_FILE="$COUNTER" python3 "$SCRIPT_DIR/run_external_baselines_manifest.py" \
  --repo-root "$ROOT" \
  --manifest "$MANIFEST" \
  --result-dir "$RESULT_DIR" \
  --output-prefix skip \
  --n 32 \
  --limit 1 \
  --require-existing \
  --run-script "$RUN_SCRIPT" \
  --skip-cases "$SKIP_CSV" \
  --skip-scope external >/tmp/STCC_external_manifest_runner_skip.log

third_count="$(cat "$COUNTER")"
if [[ "$third_count" != "1" ]]; then
  echo "known-failure skip executed runner: count $third_count" >&2
  exit 1
fi

python3 - "$RESULT_DIR/skip_status.csv" "$RESULT_DIR/skip.csv" <<'PY'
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

echo "external baseline manifest runner dry-run smoke: PASS"
