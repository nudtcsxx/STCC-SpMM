#!/usr/bin/env python3
import argparse
import csv
import os
import signal
import shlex
import subprocess
import time
from pathlib import Path


OOM_MARKERS = (
    'out of memory',
    'cuda_error_out_of_memory',
    'cublas_status_alloc_failed',
    'cusparse_status_alloc_failed',
    'std::bad_alloc',
    'bad allocation',
    'killed',
)


def tail_text(path, limit=500):
    if not path.exists():
        return ''
    return path.read_text(encoding='utf-8', errors='replace')[-limit:].replace('\n', ' | ')


def looks_like_oom(returncode, notes):
    lowered = notes.lower()
    if any(marker in lowered for marker in OOM_MARKERS):
        return True
    return returncode in {137, -signal.SIGKILL}


def run(cmd, log_path, timeout):
    start = time.perf_counter()
    timed_out = False
    with log_path.open('w') as log:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=timeout if timeout > 0 else None)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            log.write(f'\nTIMEOUT after {timeout}s\n')
    elapsed = time.perf_counter() - start
    return proc.returncode if proc.returncode is not None else 124, elapsed, timed_out


def read_manifest(path):
    rows=[]
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            try:
                row['nnz_int']=int(row['nnz'])
                row['M_int']=int(row['M'])
            except Exception:
                continue
            rows.append(row)
    return rows


def choose(rows, limit, max_nnz, max_rows, max_cols, max_output_elems, n_values):
    max_n = max(n_values) if n_values else 0
    filtered = []
    for r in rows:
        if max_nnz and r['nnz_int'] > max_nnz:
            continue
        if max_rows and r['M_int'] > max_rows:
            continue
        try:
            k_int = int(r['K'])
        except Exception:
            continue
        if max_cols and k_int > max_cols:
            continue
        if max_output_elems and r['M_int'] * max_n > max_output_elems:
            continue
        filtered.append(r)
    rows=sorted(filtered, key=lambda r:(r['nnz_int'], r['M_int'], r['matrix']))
    if not limit:
        return rows
    if len(rows) <= limit:
        return rows
    # Deterministic spread over the feasible range, biased toward smaller cases
    # while still honoring --limit. The first few catch very small feasible cases;
    # the remaining indices are evenly spaced across the filtered population.
    idxs=list(range(min(5, len(rows))))
    if limit > len(idxs):
        span = len(rows) - 1
        slots = limit - len(idxs)
        for j in range(slots):
            frac = (j + 1) / slots
            idxs.append(int(round(span * frac)))
    out=[]; seen=set()
    for i in idxs:
        if 0 <= i < len(rows) and rows[i]['matrix'] not in seen:
            seen.add(rows[i]['matrix']); out.append(rows[i])
        if len(out) >= limit:
            break
    if len(out) < limit:
        for row in rows:
            if row['matrix'] in seen:
                continue
            seen.add(row['matrix']); out.append(row)
            if len(out) >= limit:
                break
    return out


def choose_sequential(rows, limit, offset, max_nnz, max_rows, max_cols, max_output_elems, n_values):
    max_n = max(n_values) if n_values else 0
    filtered = []
    for r in rows:
        if max_nnz and r['nnz_int'] > max_nnz:
            continue
        if max_rows and r['M_int'] > max_rows:
            continue
        try:
            k_int = int(r['K'])
        except Exception:
            continue
        if max_cols and k_int > max_cols:
            continue
        if max_output_elems and r['M_int'] * max_n > max_output_elems:
            continue
        filtered.append(r)
    rows = sorted(filtered, key=lambda r: (r['nnz_int'], r['M_int'], r['matrix']))
    if offset:
        rows = rows[offset:]
    return rows[:limit] if limit else rows


def append_rows(out_csv, tmp_csv):
    with tmp_csv.open(newline='') as f:
        reader=csv.DictReader(f)
        rows=list(reader)
        fields=reader.fieldnames
    exists=out_csv.exists()
    with out_csv.open('a', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def read_status_rows(path):
    rows = {}
    if not path.exists():
        return rows
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            try:
                n = int(row.get('N', ''))
            except ValueError:
                continue
            matrix = row.get('matrix', '')
            if matrix:
                rows[(matrix, n)] = row
    return rows


def read_skip_cases(path, scope):
    skips = {}
    if not path:
        return skips
    if not path.exists():
        raise FileNotFoundError(path)
    scope = scope.strip().lower()
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            row_scope = (row.get('scope') or 'all').strip().lower()
            if row_scope not in ('all', scope):
                continue
            matrix = (row.get('matrix') or '').strip()
            if not matrix:
                continue
            status = (row.get('status') or '').strip()
            reason = (row.get('reason') or row.get('notes') or '').strip()
            evidence = (row.get('evidence') or '').strip()
            note = '; '.join(part for part in (status, reason, evidence) if part) or 'known failure'
            n_text = (row.get('N') or row.get('n') or '').strip().lower()
            if n_text in ('', '*', 'all'):
                skips[(matrix, None)] = note
                continue
            try:
                n_value = int(n_text)
            except ValueError as exc:
                raise ValueError(f'invalid skip-case N for {matrix}: {n_text}') from exc
            skips[(matrix, n_value)] = note
    return skips


FULL_METHODS = {
    'cpu_reference',
    'dual_bittcf_cpu_fallback',
    'cusparse_spmm',
    'dual_bittcf_cuda_fallback',
    'dual_bittcf_cuda_two_stage',
}


def parse_method_set(value):
    return {method.strip() for method in value.split(',') if method.strip()}


def correctness_status(tmp_csv, expected_methods, expected_any_methods):
    with tmp_csv.open(newline='') as f:
        reader=csv.DictReader(f)
        rows=list(reader)
        fields=reader.fieldnames or []
    methods = {row.get('method','') for row in rows}
    missing_methods = sorted(expected_methods - methods)
    present_any_methods = methods & expected_any_methods
    missing_any = bool(expected_any_methods and not present_any_methods)
    checked_methods = set(expected_methods)
    checked_methods.update(present_any_methods)
    if 'correctness_within_tolerance' not in fields:
        missing_notes = []
        if missing_methods:
            missing_notes.append('missing_methods=' + ';'.join(missing_methods))
        if missing_any:
            missing_notes.append('missing_any_method=' + ';'.join(sorted(expected_any_methods)))
        if missing_notes:
            return 'partial_methods', '; '.join(missing_notes)
        return 'ok', ''
    failed=[]
    for row in rows:
        if row.get('method','') not in checked_methods:
            continue
        value=str(row.get('correctness_within_tolerance','')).strip().lower()
        if value in ('0', 'false', 'no'):
            failed.append(
                f"{row.get('method','unknown')}:max_abs={row.get('correctness_max_abs','NA')}"
                f":allowed={row.get('correctness_max_allowed_abs','NA')}"
            )
    if failed:
        return 'correctness_failed', '; '.join(failed[:8])
    missing_notes = []
    if missing_methods:
        missing_notes.append('missing_methods=' + ';'.join(missing_methods))
    if missing_any:
        missing_notes.append('missing_any_method=' + ';'.join(sorted(expected_any_methods)))
    if missing_notes:
        return 'partial_methods', '; '.join(missing_notes)
    return 'ok', ''


def main():
    ap=argparse.ArgumentParser()
    root=Path(__file__).resolve().parents[1]
    ap.add_argument('--manifest', default=str(root / 'results' / 'suitesparse_1000_manifest.csv'))
    ap.add_argument('--build-dir', default=str(Path(os.environ.get('STCC_BUILD_DIR', root / 'build'))))
    ap.add_argument('--result-dir', default=str(Path(os.environ.get('STCC_RESULT_ROOT', root / 'results'))))
    ap.add_argument('--limit', type=int, default=8)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--sequential-selection', action='store_true',
                    help='Select the filtered manifest slice [offset:offset+limit] instead of spread sampling.')
    ap.add_argument('--max-nnz', type=int, default=1_250_000)
    ap.add_argument('--max-rows', type=int, default=0)
    ap.add_argument('--max-cols', type=int, default=0)
    ap.add_argument('--max-output-elems', type=int, default=0,
                    help='Skip matrices whose M * max(N) exceeds this dense output element cap; 0 disables.')
    ap.add_argument('--n', nargs='+', type=int, default=[32,128])
    ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('--output-prefix', default='suitesparse_smoke',
                    help='Prefix for status/results/selection CSVs under --result-dir.')
    ap.add_argument('--benchmark-extra-args', default='',
                    help='Extra arguments forwarded to STCC_benchmark, parsed with shell-like quoting.')
    ap.add_argument('--expected-methods',
                    default=','.join(sorted(FULL_METHODS)),
                    help='Comma-separated methods expected in each produced benchmark CSV.')
    ap.add_argument('--expected-any-methods', default='',
                    help='Comma-separated alternatives where at least one method must be present.')
    ap.add_argument('--timeout', type=int, default=900,
                    help='Per matrix/N run timeout in seconds; 0 disables.')
    ap.add_argument('--resume', action='store_true',
                    help='Reuse prior ok per-case CSV artifacts and rebuild aggregate/status outputs.')
    ap.add_argument('--skip-cases', default='',
                    help='CSV of known failures with scope,matrix,N,status,reason,evidence columns.')
    ap.add_argument('--skip-scope', default='STCC',
                    help='Scope name used when matching --skip-cases rows.')
    ap.add_argument('--progress-total', type=int, default=0)
    ap.add_argument('--progress-offset', type=int, default=0)
    args=ap.parse_args()

    manifest=Path(args.manifest)
    if not manifest.is_absolute():
        manifest = root / manifest
    build=Path(args.build_dir)
    if not build.is_absolute():
        build = root / build
    result=Path(args.result_dir)
    if not result.is_absolute():
        result = root / result
    result.mkdir(parents=True, exist_ok=True)
    log_dir=result/f'{args.output_prefix}_logs'
    log_dir.mkdir(exist_ok=True)
    single_dir=result/f'{args.output_prefix}_single'
    single_dir.mkdir(exist_ok=True)
    out_csv=result/f'{args.output_prefix}_results.csv'
    status_csv=result/f'{args.output_prefix}_status.csv'
    selection_csv=result/f'{args.output_prefix}_selection.csv'
    previous_status = read_status_rows(status_csv) if args.resume else {}
    out_csv.unlink(missing_ok=True)
    status_csv.unlink(missing_ok=True)
    benchmark_extra_args=shlex.split(args.benchmark_extra_args)
    expected_methods = parse_method_set(args.expected_methods)
    expected_any_methods = parse_method_set(args.expected_any_methods)
    if not expected_methods and not expected_any_methods:
        raise ValueError('--expected-methods or --expected-any-methods must name at least one method')
    skip_cases = read_skip_cases(Path(args.skip_cases) if args.skip_cases else None, args.skip_scope)

    manifest_rows = read_manifest(manifest)
    if args.sequential_selection:
        selected = choose_sequential(
            manifest_rows, args.limit, args.offset, args.max_nnz,
            args.max_rows, args.max_cols, args.max_output_elems, args.n)
    else:
        selected=choose(
            manifest_rows, args.limit, args.max_nnz,
            args.max_rows, args.max_cols, args.max_output_elems, args.n)
    fields=['matrix','path','M','K','nnz','symmetric','pattern','density','avg_row_nnz','size_bucket']
    with selection_csv.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader(); w.writerows([{k:r.get(k,'') for k in fields} for r in selected])

    with status_csv.open('w', newline='') as f:
        csv.writer(f, lineterminator='\n').writerow(['matrix','N','status','seconds','artifact','log','notes'])

    progress_total = args.progress_total or (len(selected) * len(args.n))
    progress_current = args.progress_offset
    status_fields = ['matrix','N','status','seconds','artifact','log','notes']
    for row in selected:
        for n in args.n:
            progress_current += 1
            tmp=single_dir/f'{row["matrix"]}_n{n}.csv'
            log=log_dir/f'{row["matrix"]}_n{n}.log'
            skip_reason = skip_cases.get((row['matrix'], n)) or skip_cases.get((row['matrix'], None))
            if skip_reason:
                with status_csv.open('a', newline='') as f:
                    writer=csv.DictWriter(f, fieldnames=status_fields, lineterminator='\n')
                    writer.writerow({
                        'matrix': row['matrix'],
                        'N': n,
                        'status': 'skipped_known_failure',
                        'seconds': '0.000',
                        'artifact': str(tmp),
                        'log': str(log),
                        'notes': skip_reason,
                    })
                print(
                    f"[progress {progress_current}/{progress_total}] skip "
                    f"matrix={row['matrix']} N={n} status=skipped_known_failure notes={skip_reason}",
                    flush=True,
                )
                continue
            previous = previous_status.get((row['matrix'], n))
            if args.resume and previous and previous.get('status') == 'ok' and tmp.exists():
                try:
                    correctness, notes = correctness_status(tmp, expected_methods, expected_any_methods)
                    if correctness == 'ok':
                        append_rows(out_csv, tmp)
                        with status_csv.open('a', newline='') as f:
                            writer=csv.DictWriter(f, fieldnames=status_fields, lineterminator='\n')
                            writer.writerow({
                                'matrix': row['matrix'],
                                'N': n,
                                'status': 'ok',
                                'seconds': previous.get('seconds', ''),
                                'artifact': str(tmp),
                                'log': previous.get('log', str(log)),
                                'notes': previous.get('notes', ''),
                            })
                        print(
                            f"[progress {progress_current}/{progress_total}] resume "
                            f"matrix={row['matrix']} N={n} status=ok artifact={tmp}",
                            flush=True,
                        )
                        continue
                    print(
                        f"[progress {progress_current}/{progress_total}] resume artifact invalid; rerun "
                        f"matrix={row['matrix']} N={n} status={correctness} notes={notes}",
                        flush=True,
                    )
                except Exception as exc:
                    print(
                        f"[progress {progress_current}/{progress_total}] resume artifact unreadable; rerun "
                        f"matrix={row['matrix']} N={n} error={exc}",
                        flush=True,
                    )
            tmp.unlink(missing_ok=True)
            cmd=[str(build/'STCC_benchmark'), '--matrix', row['path'], '--n', str(n),
                 '--repeat', str(args.repeat), '--csv', str(tmp), *benchmark_extra_args]
            print(
                f"[progress {progress_current}/{progress_total}] start "
                f"matrix={row['matrix']} N={n}",
                flush=True,
            )
            code, elapsed, timed_out=run(cmd, log, args.timeout)
            notes=''
            if timed_out:
                status='timeout'
            elif code == 0 and tmp.exists():
                status='ok'
            elif code == 0:
                status='no_rows'
            else:
                notes=tail_text(log)
                status='oom' if looks_like_oom(code, notes) else f'failed:{code}'
            artifact=str(tmp)
            if status == 'ok':
                status, notes = correctness_status(tmp, expected_methods, expected_any_methods)
                if status == 'ok':
                    append_rows(out_csv, tmp)
                else:
                    log_notes = tail_text(log)
                    if looks_like_oom(code, log_notes):
                        status = 'oom'
                        notes = '; '.join(part for part in [notes, log_notes] if part)
            elif not notes:
                notes=tail_text(log)
            with status_csv.open('a', newline='') as f:
                csv.writer(f, lineterminator='\n').writerow(
                    [row['matrix'], n, status, f'{elapsed:.3f}', artifact, str(log), notes])
            print(
                f"[progress {progress_current}/{progress_total}] done "
                f"matrix={row['matrix']} N={n} status={status} seconds={elapsed:.3f}",
                flush=True,
            )
    print('selection', selection_csv)
    print('status', status_csv)
    print('results', out_csv)

if __name__ == '__main__':
    main()
