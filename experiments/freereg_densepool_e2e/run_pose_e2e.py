"""End-to-end pose inference runner for E2E-DensePool-Mdual.

Each pair is processed inside one worker from inference inputs to one original
pose T_i2c; no GT is read. Results are written atomically per pair for resume;
the merged pose JSON is the only model output consumed by eval_e2e.py.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, hashlib, json, platform, queue as pyqueue, resource, sys, time, traceback
from pathlib import Path
import multiprocessing as mp
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.freereg_densepool_e2e.e2e_common import (
    DATASETS, FILE_PREFIX, OUT, E2E_VERSION, SELECTOR_ORDER, SELECTOR_WEIGHTS,
    FORMULA, ZSCORE_STD_EPS, DEDUP_ATOL, StageError, code_fingerprint,
    load_inference_manifest, sha256_file, sha256_json, read_json, to_builtin,
    atomic_write_json, ensure_output_path, valid_T, infer_pair,
    pair_fingerprints, pair_fingerprints_cached, validate_selection_fields,
    ALLOWED_SOURCES,
)


def pose_sha256(T):
    a = np.ascontiguousarray(np.asarray(T, dtype=np.float64))
    if a.shape != (4, 4) or not np.isfinite(a).all():
        raise ValueError('invalid pose for sha256')
    return hashlib.sha256(a.tobytes()).hexdigest()


def _safe_error_record(dataset, row, stage, message, tb, fp=None, wall_s=0.0):
    return dict(
        pair_id=row.get('pair_id') if isinstance(row, dict) else None,
        scene=row.get('scene') if isinstance(row, dict) else None,
        status='error', T=None, error_stage=str(stage),
        error=str(message)[:1000],
        traceback=str(tb)[-3000:] if tb else '',
        fingerprint=fp or {},
        stage_timing_s={}, wall_s=float(wall_s),
    )


def _worker(task):
    dataset, row, manifest_sha, debug, code_fp = task
    t0 = time.perf_counter()
    fp = None
    try:
        fp = pair_fingerprints(dataset, row, manifest_sha)
        rec = infer_pair(dataset, row, debug=bool(debug))
        rec['fingerprint'] = fp
        rec['wall_s'] = float(time.perf_counter() - t0)
        return rec
    except StageError as e:
        return _safe_error_record(dataset, row, e.stage, e.message, e.tb, fp,
                                  float(time.perf_counter() - t0))
    except Exception as e:
        return _safe_error_record(dataset, row, 'unknown', repr(e), traceback.format_exc(), fp,
                                  float(time.perf_counter() - t0))


def _spawn_worker_main(dataset, row, manifest_sha, debug, code_fp, result_path):
    """One-task child process: compute pair and atomically write complete result file.

    No large payload is sent over IPC; the parent only observes exit codes and
    result files, so a worker killed at any point cannot block a pipe reader.
    """
    rec = _worker((dataset, row, manifest_sha, bool(debug), code_fp))
    atomic_write_json(Path(result_path), rec)


def _run_task_pool(dataset, rows, manifest_sha, debug, jobs, rdir, worker_target=None):
    """Sliding window of one-task spawn processes; returns (pool_error, n_done)."""
    worker_target = worker_target or _spawn_worker_main
    n = len(rows)
    ctx = mp.get_context('spawn')
    code_fp = code_fingerprint()[0]
    pending_idx = 0
    running = {}
    completed = set()
    pool_error = None
    t0 = time.perf_counter()
    try:
        while pending_idx < n or running:
            while pool_error is None and pending_idx < n and len(running) < max(1, int(jobs)):
                idx = pending_idx; row = rows[idx]; pending_idx += 1
                result_path = Path(rdir) / f"{row['pair_id']}.json"
                p = ctx.Process(target=worker_target,
                                args=(dataset, row, manifest_sha, bool(debug), code_fp,
                                      str(result_path)))
                p.start()
                running[p] = (idx, row, result_path)
            if not running:
                break
            progressed = False
            for p, (idx, row, result_path) in list(running.items()):
                if p.is_alive():
                    continue
                p.join()
                rc = p.exitcode
                del running[p]
                progressed = True
                if rc != 0:
                    pool_error = RuntimeError(
                        f"worker died pid={p.pid} exitcode={rc} pair={row['pair_id']} "
                        f"completed={len(completed)}/{n}")
                    print(f'POOL ERROR {dataset}: {pool_error}', flush=True)
                    break
                if not result_path.is_file():
                    pool_error = RuntimeError(
                        f"worker exited 0 without result file pair={row['pair_id']}")
                    print(f'POOL ERROR {dataset}: {pool_error}', flush=True)
                    break
                rec = read_json(result_path)
                if not isinstance(rec, dict) or rec.get('pair_id') != row['pair_id']:
                    pool_error = RuntimeError(
                        f"worker wrote bad result file pair={row['pair_id']}")
                    print(f'POOL ERROR {dataset}: {pool_error}', flush=True)
                    break
                completed.add(idx)
                if rec.get('status') != 'ok' or len(completed) % 10 == 0 or len(completed) == n:
                    print(f"{dataset} {len(completed)}/{n} {row['pair_id']} "
                          f"status={rec.get('status')} stage={rec.get('error_stage')} "
                          f"wall={time.perf_counter()-t0:.1f}s", flush=True)
            if pool_error is not None:
                break
            if not progressed and running:
                time.sleep(0.2)
        return pool_error, len(completed)
    except Exception as e:
        print(f'POOL ERROR {dataset}: {repr(e)}', flush=True)
        return e, len(completed)
    finally:
        # Terminate any still-running children immediately; completed result
        # files are already atomic on disk, unreturned tasks stay missing.
        for p in list(running):
            try:
                if p.is_alive():
                    p.terminate()
            except Exception:
                pass
        for p in list(running):
            try:
                p.join(timeout=2.0)
                if p.is_alive():
                    p.kill()
            except Exception:
                pass


def _validate_success_payload(rec, row, expected_fp, need_debug=False):
    if not isinstance(rec, dict) or rec.get('status') != 'ok':
        return False, 'not_ok'
    if rec.get('pair_id') != row['pair_id'] or rec.get('scene') != row.get('scene'):
        return False, 'pair_or_scene_mismatch'
    fp = rec.get('fingerprint')
    if not isinstance(fp, dict):
        return False, 'missing_fingerprint'
    # full current content/K/code/manifest/row binding check
    for k in ('code_fingerprint', 'manifest_sha256', 'row_sha256', 'K_sha256',
              'content_sha256', 'input_fingerprint', 'stat_fingerprint'):
        if fp.get(k) != expected_fp.get(k):
            return False, f'fingerprint_mismatch_{k}'
    T = np.asarray(rec.get('T'), dtype=np.float64)
    if not valid_T(T):
        return False, 'invalid_T'
    if rec.get('T_sha256') != pose_sha256(T):
        return False, 'T_sha_mismatch'
    try:
        validate_selection_fields(rec, row['pair_id'])
    except ValueError as e:
        return False, f'bad_selection_fields:{e}'
    if need_debug and not isinstance(rec.get('debug'), dict):
        return False, 'missing_debug'
    return True, 'ok'


def merge_poses(dataset, rows_manifest, out_dir, manifest_path, manifest_sha,
                limit=0, wall_s=0.0, debug=False, allow_complete=True,
                n_reused=0, jobs=0, peak_rss_kb=None):
    """Validate per-pair results (current content fingerprints) and write poses JSON."""
    prefix = FILE_PREFIX[dataset]
    rdir = Path(out_dir) / 'pair_results' / dataset
    selected = rows_manifest[:int(limit)] if int(limit) > 0 else rows_manifest
    selected_ids = [r['pair_id'] for r in selected]
    expected_set = set(selected_ids)
    extra_files = []
    if rdir.is_dir():
        for p in sorted(rdir.iterdir()):
            if p.name.startswith('.'):
                continue
            # ignore this program's atomic-write temp files (name.json.tmp<pid>)
            if '.json.tmp' in p.name or p.suffix == '.tmp':
                continue
            if p.suffix != '.json':
                extra_files.append(p.name); continue
            if p.stem not in expected_set:
                extra_files.append(p.name)
    if extra_files:
        raise ValueError(f'{dataset}: extra pair result files: {extra_files[:10]}')
    rows_out = []
    n_success = n_errors = n_missing = 0
    hash_cache = {}
    base_fields = ['pair_id', 'scene', 'status', 'T', 'selected_candidate_id',
                   'selected_source', 'selected_rank', 'selected_index',
                   'selected_score', 'pool_size_raw', 'pool_size_unique',
                   'stream_counts', 'wall_s', 'stage_timing_s']
    fp_pairs = []
    for r in selected:
        pid = r['pair_id']
        p = rdir / f'{pid}.json'
        if not p.is_file():
            n_missing += 1
            rows_out.append(dict(pair_id=pid, scene=r.get('scene'), status='missing',
                                 T=None, error_stage='missing',
                                 error='no pair result file'))
            continue
        rec = read_json(p)
        if not isinstance(rec, dict) or rec.get('pair_id') != pid:
            raise ValueError(f'{dataset}: corrupt/mismatched result {p}')
        if rec.get('status') == 'ok':
            expected_fp = pair_fingerprints_cached(dataset, r, manifest_sha, hash_cache)
            ok, why = _validate_success_payload(rec, r, expected_fp, need_debug=bool(debug))
            if not ok:
                raise ValueError(f'{dataset}: stale/invalid result {p}: {why}')
            n_success += 1
            row = {k: rec.get(k) for k in base_fields}
            row['input_fingerprint'] = expected_fp['input_fingerprint']
            row['code_fingerprint'] = expected_fp['code_fingerprint']
            if debug and 'debug' in rec:
                row['debug'] = rec['debug']
            fp_pairs.append([pid, expected_fp['input_fingerprint']])
            rows_out.append(row)
        elif rec.get('status') == 'error':
            n_errors += 1
            rows_out.append(dict(
                pair_id=pid, scene=rec.get('scene', r.get('scene')), status='error',
                T=None, error_stage=rec.get('error_stage'), error=rec.get('error'),
                wall_s=rec.get('wall_s')))
        else:
            raise ValueError(f'{dataset}: unknown status in {p}: {rec.get("status")!r}')
    n_manifest = len(rows_manifest)
    n_processed = n_success + n_errors
    full_mode = int(limit) == 0
    complete = bool(allow_complete and full_mode and n_processed == n_manifest and
                    n_success == n_manifest and n_errors == 0 and n_missing == 0)
    subset = not full_mode
    code_fp, env_fp = code_fingerprint()
    meta = dict(
        architecture='E2E-DensePool-Mdual', architecture_version=E2E_VERSION,
        dataset=dataset, manifest=str(Path(manifest_path).resolve()),
        manifest_sha256=manifest_sha, n_manifest=n_manifest,
        n_selected=len(selected), n_processed=n_processed, n_success=n_success,
        n_errors=n_errors, n_missing=n_missing, complete=complete, subset=subset,
        allow_complete=bool(allow_complete), n_reused=int(n_reused), jobs=int(jobs),
        peak_rss_kb=peak_rss_kb,
        rss_scope='self ru_maxrss + max single completed child ru_maxrss (not sum over parallel children)',
        selector_order=list(SELECTOR_ORDER), selector_weights=list(SELECTOR_WEIGHTS),
        formula=FORMULA, zscore_std_eps=ZSCORE_STD_EPS, dedup_atol=DEDUP_ATOL,
        code_fingerprint=code_fp, env=env_fp,
        row_fingerprints_sha256=sha256_json(fp_pairs),
        wall_s=float(wall_s), inference_only=True, gt_read=False,
        note='one pose T_i2c per pair; no GT; evaluation is separate eval_e2e.py',
    )
    doc = dict(meta=meta, rows=rows_out)
    outp = Path(out_dir) / f'{prefix}_poses.json'
    atomic_write_json(outp, doc, indent=1)
    return outp, doc


def _peak_rss_kb():
    try:
        s = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        c = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        return {'self_kb': s, 'children_kb': c}
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(DATASETS))
    ap.add_argument('--out-dir', default=str(OUT))
    ap.add_argument('--jobs', type=int, default=48)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--debug', action='store_true')
    ap.add_argument('--manifest', default=None)
    a = ap.parse_args()
    out_dir = ensure_output_path(a.out_dir)
    if a.limit > 0 and out_dir == OUT.resolve():
        raise ValueError('--limit smoke must write to an explicit non-formal out-dir (e.g. output/freereg_densepool_e2e/smoke)')
    dataset = a.dataset
    manifest_path, rows = load_inference_manifest(dataset, a.manifest)
    manifest_sha = sha256_file(manifest_path)
    selected = rows[:a.limit] if a.limit > 0 else rows
    rdir = out_dir / 'pair_results' / dataset
    rdir.mkdir(parents=True, exist_ok=True)
    # --force removes old selected results up front so failed recompute can never
    # fall through to a stale complete file.
    if a.force:
        for row in selected:
            p = rdir / f'{row["pair_id"]}.json'
            if p.exists():
                p.unlink()
    to_run = []
    reused = 0
    hash_cache = {}
    for row in selected:
        pid = row['pair_id']
        p = rdir / f'{pid}.json'
        if p.is_file() and not a.force:
            try:
                old = read_json(p)
            except Exception as e:
                raise ValueError(f'{dataset}: corrupt existing result {p}: {e}')
            expected_fp = pair_fingerprints_cached(dataset, row, manifest_sha, hash_cache)
            if isinstance(old, dict) and old.get('status') == 'ok':
                ok, why = _validate_success_payload(old, row, expected_fp, need_debug=bool(a.debug))
                if ok:
                    reused += 1
                    continue
                if why == 'missing_debug' and old.get('fingerprint', {}).get('input_fingerprint') == expected_fp['input_fingerprint']:
                    # same inputs/code; recompute to produce debug audit fields
                    to_run.append(row)
                    continue
                raise ValueError(f'{dataset}: stale/fingerprint-mismatched result {p}: {why}; use --force to overwrite')
            elif isinstance(old, dict) and old.get('status') == 'error':
                to_run.append(row)
                continue
            else:
                raise ValueError(f'{dataset}: unexpected existing result schema {p}')
        to_run.append(row)
    print(f'START {dataset} n_manifest={len(rows)} selected={len(selected)} reuse={reused} to_run={len(to_run)} jobs={a.jobs} force={a.force}', flush=True)
    t0 = time.perf_counter()
    pool_error = None
    pending_ids = [r['pair_id'] for r in to_run]
    if to_run:
        pool_error, _ = _run_task_pool(dataset, to_run, manifest_sha, bool(a.debug),
                                       a.jobs, rdir)
    wall = time.perf_counter() - t0
    # Verify completed task count; any unreturned tasks -> incomplete, no complete pose file.
    completed_ok = (pool_error is None and all((rdir / f'{pid}.json').is_file() for pid in pending_ids))
    allow_complete = bool(completed_ok)
    try:
        outp, doc = merge_poses(dataset, rows, out_dir, manifest_path, manifest_sha,
                                limit=a.limit, wall_s=wall, debug=a.debug,
                                allow_complete=allow_complete, n_reused=reused,
                                jobs=a.jobs, peak_rss_kb=_peak_rss_kb())
        m = doc['meta']
        print(f'MERGED {dataset} complete={m["complete"]} subset={m["subset"]} '
              f'success={m["n_success"]} errors={m["n_errors"]} missing={m["n_missing"]} '
              f'reuse={reused} wall={wall:.1f}s out={outp}', flush=True)
    except Exception as e:
        print(f'MERGE ERROR {dataset}: {repr(e)}', flush=True)
        raise
    if pool_error is not None:
        raise RuntimeError(f'{dataset}: worker pool failed: {repr(pool_error)}')
    if a.limit == 0 and not doc['meta']['complete']:
        raise RuntimeError(f'{dataset}: full run incomplete: {doc["meta"]}')


if __name__ == '__main__':
    main()
