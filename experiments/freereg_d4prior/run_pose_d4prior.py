"""End-to-end single-pose runner for D4-PriorFusion.

Each pair produces one original T_i2c from the two original structural caches
using D4 search/refinement and D5 sole final selection. No GT is read.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, hashlib, json, resource, sys, time, traceback
from pathlib import Path
import multiprocessing as mp
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.freereg_d4prior.d4prior_common import (
    DATASETS, FILE_PREFIX, OUT, D4PRIOR_VERSION, ARMS, DEFAULT_ARM,
    INIT_PRIOR_SLOTS, D4_SEEDS_EXPANDED, D4_SIGMAS, D4_MAXITER, D4_POPSIZE,
    D4_TRANS_BOUND, D4_REFINE_ITERS, D4_STAGE2_TOP, D4_STAGE2_MAXITER,
    D4_STAGE2_POPSIZE, DEDUP_ATOL, StageError, code_fingerprint,
    load_inference_manifest, parse_inputs, pair_fingerprints,
    pair_fingerprints_cached, read_json, to_builtin, atomic_write_json, sha256_json,
    ensure_output_path, valid_T, infer_pair,
    D5_OBJ_SEL, D5_OBJ_SEARCH, D5_SEARCH_WEIGHT, D5_SG, D5_ST,
)


def _result_path(rdir, pid):
    rdir = Path(rdir).resolve()
    p = (rdir / f'{pid}.json').resolve()
    try:
        p.relative_to(rdir)
    except ValueError:
        raise ValueError(f'result path escapes rdir for pair_id {pid!r}')
    return p



def pose_sha256(T):
    a = np.ascontiguousarray(np.asarray(T, dtype=np.float64))
    if a.shape != (4, 4) or not np.isfinite(a).all():
        raise ValueError('invalid pose for sha256')
    return hashlib.sha256(a.tobytes()).hexdigest()


def _safe_error_record(row, stage, message, tb, fp=None, wall_s=0.0, arm=None):
    return dict(pair_id=row.get('pair_id'), scene=row.get('scene'), status='error',
                T=None, arm=arm, error_stage=str(stage), error=str(message)[:1000],
                traceback=str(tb)[-3000:] if tb else '', fingerprint=fp or {},
                stage_timing_s={}, wall_s=float(wall_s))


def _worker(dataset, row, manifest_sha, arm, debug, code_fp):
    t0 = time.perf_counter()
    fp = None
    try:
        fp = pair_fingerprints(dataset, row, manifest_sha)
        rec = infer_pair(dataset, row, arm=arm, debug=bool(debug))
        rec['T_sha256'] = pose_sha256(rec['T'])
        rec['fingerprint'] = fp
        rec['wall_s'] = float(time.perf_counter() - t0)
        return rec
    except StageError as e:
        return _safe_error_record(row, e.stage, e.message, e.tb, fp,
                                  float(time.perf_counter() - t0), arm)
    except Exception as e:
        return _safe_error_record(row, 'unknown', repr(e), traceback.format_exc(),
                                  fp, float(time.perf_counter() - t0), arm)


def _spawn_worker_main(dataset, row, manifest_sha, arm, debug, code_fp, result_path):
    rec = _worker(dataset, row, manifest_sha, arm, bool(debug), code_fp)
    atomic_write_json(Path(result_path), rec)


def _run_task_pool(dataset, rows, manifest_sha, arm, debug, jobs, rdir):
    n = len(rows)
    ctx = mp.get_context('spawn')
    code_fp = code_fingerprint()[0]
    pending_idx = 0; running = {}; completed = set(); pool_error = None
    t0 = time.perf_counter()
    try:
        while pending_idx < n or running:
            while pool_error is None and pending_idx < n and len(running) < max(1, int(jobs)):
                idx = pending_idx; row = rows[idx]; pending_idx += 1
                rp = _result_path(rdir, row['pair_id'])
                p = ctx.Process(target=_spawn_worker_main,
                                args=(dataset, row, manifest_sha, arm, bool(debug),
                                      code_fp, str(rp)))
                p.start(); running[p] = (idx, row, rp)
            if not running:
                break
            progressed = False
            for p, (idx, row, rp) in list(running.items()):
                if p.is_alive():
                    continue
                p.join(); rc = p.exitcode; del running[p]; progressed = True
                if rc != 0:
                    pool_error = RuntimeError(
                        f"worker died pid={p.pid} exitcode={rc} pair={row['pair_id']} "
                        f"completed={len(completed)}/{n}")
                    print(f'POOL ERROR {dataset} {arm}: {pool_error}', flush=True)
                    break
                if not rp.is_file():
                    pool_error = RuntimeError(
                        f"worker exited 0 without result file pair={row['pair_id']}")
                    print(f'POOL ERROR {dataset} {arm}: {pool_error}', flush=True)
                    break
                rec = read_json(rp)
                if not isinstance(rec, dict) or rec.get('pair_id') != row['pair_id']:
                    pool_error = RuntimeError(
                        f"worker wrote bad result file pair={row['pair_id']}")
                    print(f'POOL ERROR {dataset} {arm}: {pool_error}', flush=True)
                    break
                completed.add(idx)
                if rec.get('status') != 'ok' or len(completed) % 10 == 0 or len(completed) == n:
                    print(f"{dataset} {arm} {len(completed)}/{n} {row['pair_id']} "
                          f"status={rec.get('status')} stage={rec.get('error_stage')} "
                          f"wall={time.perf_counter()-t0:.1f}s", flush=True)
            if pool_error is not None:
                break
            if not progressed and running:
                time.sleep(0.2)
        return pool_error, len(completed)
    except Exception as e:
        print(f'POOL ERROR {dataset} {arm}: {repr(e)}', flush=True)
        return e, len(completed)
    finally:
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


def _validate_success_payload(rec, row, expected_fp, expected_arm, need_debug=False):
    if not isinstance(rec, dict) or rec.get('status') != 'ok':
        return False, 'not_ok'
    if rec.get('pair_id') != row['pair_id'] or rec.get('scene') != row.get('scene'):
        return False, 'pair_or_scene_mismatch'
    if rec.get('arm') != expected_arm:
        return False, 'arm_mismatch'
    fp = rec.get('fingerprint')
    if not isinstance(fp, dict):
        return False, 'missing_fingerprint'
    for k in ('code_fingerprint', 'manifest_sha256', 'row_sha256', 'K_sha256',
              'cache_sha256', 'input_fingerprint', 'stat_fingerprint'):
        if fp.get(k) != expected_fp.get(k):
            return False, f'fingerprint_mismatch_{k}'
    T = np.asarray(rec.get('T'), dtype=np.float64)
    if not valid_T(T):
        return False, 'invalid_T'
    if rec.get('T_sha256') is not None and rec.get('T_sha256') != pose_sha256(T):
        return False, 'T_sha_mismatch'
    for k in ('selected_index', 'selected_score', 'n_candidates'):
        if k not in rec:
            return False, f'missing_{k}'
    si = rec.get('selected_index')
    if isinstance(si, bool) or not isinstance(si, int) or si < 0 or si >= int(rec['n_candidates']):
        return False, 'bad_selected_index'
    sc = rec.get('selected_score')
    if isinstance(sc, bool) or not isinstance(sc, (int, float)) or not np.isfinite(float(sc)):
        return False, 'bad_selected_score'
    if isinstance(rec.get('n_candidates'), bool) or not isinstance(rec.get('n_candidates'), int) or rec['n_candidates'] <= 0:
        return False, 'bad_n_candidates'
    if need_debug and not isinstance(rec.get('debug'), dict):
        return False, 'missing_debug'
    return True, 'ok'


def merge_poses(dataset, rows_manifest, out_dir, manifest_path, manifest_sha, arm,
                limit=0, wall_s=0.0, debug=False, allow_complete=True,
                n_reused=0, n_new=0, jobs=0, peak_rss_kb=None):
    prefix = FILE_PREFIX[dataset]
    rdir = Path(out_dir) / 'pair_results' / dataset / arm
    selected = rows_manifest[:int(limit)] if int(limit) > 0 else rows_manifest
    selected_ids = [r['pair_id'] for r in selected]; expected_set = set(selected_ids)
    extra_files = []
    if rdir.is_dir():
        for p in sorted(rdir.iterdir()):
            if p.name.startswith('.'):
                continue
            if '.json.tmp' in p.name or p.suffix == '.tmp':
                continue
            if p.suffix != '.json':
                extra_files.append(p.name); continue
            if p.stem not in expected_set:
                extra_files.append(p.name)
    if extra_files:
        raise ValueError(f'{dataset}: extra pair result files: {extra_files[:10]}')
    rows_out = []; n_success = n_errors = n_missing = 0
    hash_cache = {}; fp_pairs = []
    base_fields = ['pair_id', 'scene', 'status', 'T', 'arm', 'selected_index',
                   'selected_score', 'n_candidates', 'prior_meta',
                   'n_prior_hypotheses', 'wall_s', 'stage_timing_s']
    for r in selected:
        pid = r['pair_id']; p = _result_path(rdir, pid)
        if not p.is_file():
            n_missing += 1
            rows_out.append(dict(pair_id=pid, scene=r.get('scene'), status='missing',
                                 T=None, error_stage='missing', error='no pair result file'))
            continue
        rec = read_json(p)
        if not isinstance(rec, dict) or rec.get('pair_id') != pid:
            raise ValueError(f'{dataset}: corrupt/mismatched result {p}')
        if rec.get('status') == 'ok':
            expected_fp = pair_fingerprints_cached(dataset, r, manifest_sha, hash_cache)
            ok, why = _validate_success_payload(rec, r, expected_fp, arm, need_debug=bool(debug))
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
            rows_out.append(dict(pair_id=pid, scene=rec.get('scene', r.get('scene')),
                                 status='error', T=None, arm=arm,
                                 error_stage=rec.get('error_stage'),
                                 error=rec.get('error'), wall_s=rec.get('wall_s')))
        else:
            raise ValueError(f'{dataset}: unknown status in {p}: {rec.get("status")!r}')
    n_manifest = len(rows_manifest); n_processed = n_success + n_errors
    full_mode = int(limit) == 0
    complete = bool(allow_complete and full_mode and n_processed == n_manifest and
                    n_success == n_manifest and n_errors == 0 and n_missing == 0)
    subset = not full_mode
    code_fp, env_fp = code_fingerprint()
    meta = dict(
        architecture='D4-PriorFusion', architecture_version=D4PRIOR_VERSION,
        arm=arm, dataset=dataset, manifest=str(Path(manifest_path).resolve()),
        manifest_sha256=manifest_sha, n_manifest=n_manifest,
        n_selected=len(selected), n_processed=n_processed, n_success=n_success,
        n_errors=n_errors, n_missing=n_missing, complete=complete, subset=subset,
        allow_complete=bool(allow_complete), n_reused=int(n_reused), n_new=int(n_new), jobs=int(jobs),
        peak_rss_kb=peak_rss_kb,
        rss_scope='self ru_maxrss + max single completed child ru_maxrss (not sum over parallel children)',
        d4_config=dict(init_prior_slots=INIT_PRIOR_SLOTS,
                       seeds_expanded=list(D4_SEEDS_EXPANDED), sigmas=list(D4_SIGMAS),
                       maxiter=D4_MAXITER, popsize=D4_POPSIZE,
                       trans_bound=D4_TRANS_BOUND, refine_iters=D4_REFINE_ITERS,
                       stage2_top=D4_STAGE2_TOP, stage2_maxiter=D4_STAGE2_MAXITER,
                       stage2_popsize=D4_STAGE2_POPSIZE, dedup_atol=DEDUP_ATOL),
        d5_config=dict(obj_sel=dict(D5_OBJ_SEL), obj_search=dict(D5_OBJ_SEARCH),
                       search_weight=D5_SEARCH_WEIGHT, sg=D5_SG, st=D5_ST),
        code_fingerprint=code_fp, env=env_fp,
        row_fingerprints_sha256=sha256_json(fp_pairs),
        wall_s=float(wall_s), inference_only=True, gt_read=False,
        note='one pose T_i2c per pair; only two original structural caches; no GT; evaluation is separate eval_d4prior.py',
    )
    doc = dict(meta=meta, rows=rows_out)
    outp = Path(out_dir) / f'{prefix}_{arm}_poses.json'
    atomic_write_json(outp, doc, indent=1)
    return outp, doc


def _peak_rss_kb():
    try:
        return dict(self_kb=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                    children_kb=int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(DATASETS))
    ap.add_argument('--arm', default=DEFAULT_ARM, choices=list(ARMS))
    ap.add_argument('--out-dir', default=str(OUT))
    ap.add_argument('--jobs', type=int, default=32)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--debug', action='store_true')
    ap.add_argument('--manifest', default=None)
    a = ap.parse_args()
    out_dir = ensure_output_path(a.out_dir)
    if a.limit > 0 and out_dir == OUT.resolve():
        raise ValueError('--limit smoke must write to an explicit non-formal out-dir (e.g. output/freereg_d4prior/smoke)')
    dataset = a.dataset; arm = a.arm
    manifest_path, rows = load_inference_manifest(dataset, a.manifest)
    from experiments.freereg_d4prior.d4prior_common import sha256_file
    manifest_sha = sha256_file(manifest_path)
    selected = rows[:a.limit] if a.limit > 0 else rows
    rdir = out_dir / 'pair_results' / dataset / arm
    rdir.mkdir(parents=True, exist_ok=True)
    if a.force:
        for row in selected:
            p = _result_path(rdir, row['pair_id'])
            if p.exists():
                p.unlink()
    to_run = []; reused = 0; hash_cache = {}
    for row in selected:
        pid = row['pair_id']; p = _result_path(rdir, pid)
        if p.is_file() and not a.force:
            try:
                old = read_json(p)
            except Exception as e:
                raise ValueError(f'{dataset}: corrupt existing result {p}: {e}')
            expected_fp = pair_fingerprints_cached(dataset, row, manifest_sha, hash_cache)
            if isinstance(old, dict) and old.get('status') == 'ok':
                ok, why = _validate_success_payload(old, row, expected_fp, arm, need_debug=bool(a.debug))
                if ok:
                    reused += 1; continue
                if why == 'missing_debug' and old.get('fingerprint', {}).get('input_fingerprint') == expected_fp['input_fingerprint']:
                    to_run.append(row); continue
                raise ValueError(f'{dataset}: stale/fingerprint-mismatched result {p}: {why}; use --force to overwrite')
            elif isinstance(old, dict) and old.get('status') == 'error':
                to_run.append(row); continue
            else:
                raise ValueError(f'{dataset}: unexpected existing result schema {p}')
        to_run.append(row)
    print(f'START {dataset} arm={arm} n_manifest={len(rows)} selected={len(selected)} reuse={reused} to_run={len(to_run)} jobs={a.jobs} force={a.force}', flush=True)
    t0 = time.perf_counter(); pool_error = None
    pending_ids = [r['pair_id'] for r in to_run]
    if to_run:
        pool_error, _ = _run_task_pool(dataset, to_run, manifest_sha, arm, bool(a.debug), a.jobs, rdir)
    wall = time.perf_counter() - t0
    completed_ok = (pool_error is None and all(_result_path(rdir, pid).is_file() for pid in pending_ids))
    allow_complete = bool(completed_ok)
    outp, doc = merge_poses(dataset, rows, out_dir, manifest_path, manifest_sha, arm,
                            limit=a.limit, wall_s=wall, debug=a.debug,
                            allow_complete=allow_complete, n_reused=reused,
                            n_new=len(to_run), jobs=a.jobs, peak_rss_kb=_peak_rss_kb())
    m = doc['meta']
    print(f'MERGED {dataset} arm={arm} complete={m["complete"]} subset={m["subset"]} '
          f'success={m["n_success"]} errors={m["n_errors"]} missing={m["n_missing"]} '
          f'reuse={reused} wall={wall:.1f}s out={outp}', flush=True)
    if pool_error is not None:
        raise RuntimeError(f'{dataset}: worker pool failed: {repr(pool_error)}')
    if a.limit == 0 and not doc['meta']['complete']:
        raise RuntimeError(f'{dataset}: full run incomplete: {doc["meta"]}')



if __name__ == '__main__':
    main()
