"""Evaluate D4-independent global proposal pools under fixed selector / budget controls.

Offline only: GT poses are read exclusively here by eval_ours_pair for v2 protocol
metrics. Proposal generation files are read as-is; no GT enters them.

Pools:
  d4              archived D4 seeds=(0,1) candidates (13 slots)
  global          fixed-field global proposal candidates (13 slots)
  d4_merged       d4 + d4_block2 (seeds=(2,3) separate complete block; <=26 slots)
  d4_plus_global  d4 + global (<=26 slots)
Selectors: d5, f1_fixed (mean/std fixed to original d4 pool), f1_own, source,
fixed_field (global-only). Failure/error pairs stay in the fixed manifest
denominator with RR=0, bad_pose=True; they are never silently dropped.
"""
from __future__ import annotations
import argparse, json, os, sys, time, multiprocessing as mp, traceback
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import (
    load_manifest, paths, get_K, T_gt_s2t, native_source_field, source_view_score,
)
from experiments.freereg_coarsepose.continuous_global import ContinuousObjective
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair


def _load_rows(path):
    if not path:
        return None, None
    p = ROOT / path
    if not p.is_file():
        return None, dict(path=path, missing_file=True)
    d = json.load(open(p))
    rows = d.get('rows', [])
    m = {r['pair_id']: r for r in rows}
    meta = dict(d.get('meta') or {})
    for k in ('dataset', 'seeds', 'stage2_top', 'n_cand_top', 'wall_s', 'mode', 'control'):
        if k in d and k not in meta:
            meta[k] = d[k]
    return m, dict(path=path, meta=meta, n_rows=len(rows), n_unique=len(m))


def _cand_records(row, group):
    out = []
    if not row:
        return out
    for c in row.get('candidates', []):
        out.append(dict(group=group, src_rank=int(c.get('rank', -1)),
                        src_score=c.get('score', None),
                        T=np.asarray(c['T'], float)))
    return out


def _build_d5_objs(row, ds):
    base = paths(ds, row)['base']
    sp = base / 'structural_cache/src' / row['image_file'].replace('.png', '.npz')
    tp = base / 'structural_cache/tgt_conf_adap_v2' / row['cloud_file'].replace('.npy', '.npz')
    z = np.load(sp); P, NP, wP = z['P'].astype(float), z['NP'].astype(float), z['wP'].astype(float)
    z = np.load(tp); Q, NQ, wQ = z['P'].astype(float), z['NP'].astype(float), z['wP'].astype(float)
    obj_search = ContinuousObjective(P, NP, wP, Q, NQ, wQ, n_eval=350,
                                     w_exp=1.0, w_floor=0.3)
    obj_sel = ContinuousObjective(P, NP, wP, Q, NQ, wQ, n_eval=400,
                                  w_exp=2.0, w_floor=0.0)
    return obj_sel, obj_search


def _d5(T, obj_sel, obj_search):
    x = obj_sel.to_x(T)
    return float(obj_sel.score(x) + 0.05 * obj_search.score(x))


def _pick(pool, score_fn):
    return max(range(len(pool)), key=lambda i: score_fn(pool[i]))


def evaluate_one(args):
    pid, row, ds, maps = args
    t0 = time.time()
    try:
        K = get_K(ds, row); pp = paths(ds, row)
        Ds = np.load(pp['source_da3']).astype(np.float32)
        Q = np.load(pp['target_cloud']).astype(np.float64)
        H, W = Ds.shape
        Tgt_s2t = T_gt_s2t(row); Tgt_c2i = np.linalg.inv(Tgt_s2t)
        E_s, info_s = native_source_field(Ds, K, stride=4)
        obj_sel, obj_search = _build_d5_objs(row, ds)
        pools = {}
        pools['d4'] = _cand_records(maps['d4'].get(pid), 'd4')
        pools['global'] = _cand_records(maps['global'].get(pid), 'global')
        b2 = _cand_records(maps['block2'].get(pid), 'd4_block2') if maps['block2'] is not None else None
        if b2 is not None:
            pools['d4_block2'] = b2
            pools['d4_merged'] = pools['d4'] + b2
        pools['d4_plus_global'] = pools['d4'] + pools['global']
        cache = {}
        def enrich(c):
            key = c['T'].astype(np.float64).tobytes()
            if key in cache:
                e = dict(cache[key])
                e.update(dict(group=c['group'], src_rank=c['src_rank'],
                              src_score=c.get('src_score')))
                return e
            T = c['T']
            # 1) no-GT selector scores computed independently of GT metrics
            d5 = None; src = None; score_err = None
            try:
                d5 = _d5(T, obj_sel, obj_search)
                src = float(source_view_score(T, Q, E_s, info_s, K, H, W,
                                              stride=4, radius=2, sigma=2.0)['source_centered_dice'])
            except Exception:
                score_err = traceback.format_exc()
            # 2) GT metrics computed in a separate try; failure never clears scores
            met = None; metric_err = None
            try:
                met = eval_ours_pair(T, Tgt_c2i, Q)
            except Exception:
                metric_err = traceback.format_exc()
                met = dict(num_corr=None, IR=None, FMR=None, RR=0,
                           pose_valid=False, RRE=None, RTE=None,
                           bad_pose=True, rmse=None)
            rec = dict(T=T.tolist(), metrics=met, d5_score=d5,
                       source_score=src, src_rank=c['src_rank'],
                       src_score=c.get('src_score'), group=c['group'],
                       metric_error=metric_err is not None,
                       score_error=score_err is not None)
            cache[key] = {k: rec[k] for k in ('T', 'metrics', 'd5_score', 'source_score',
                                               'metric_error', 'score_error')}
            return rec
        pools = {nm: [enrich(c) for c in cs] for nm, cs in pools.items()}
        d4pool = pools['d4']
        d5_ref = np.array([c['d5_score'] for c in d4pool if c['d5_score'] is not None], float)
        src_ref = np.array([c['source_score'] for c in d4pool if c['source_score'] is not None], float)
        md5 = float(d5_ref.mean()) if len(d5_ref) else float('nan')
        sd5 = float(d5_ref.std()) if len(d5_ref) else float('nan')
        msrc = float(src_ref.mean()) if len(src_ref) else float('nan')
        ssrc = float(src_ref.std()) if len(src_ref) else float('nan')

        def f1_fixed(c):
            if c['d5_score'] is None or c['source_score'] is None or not np.isfinite(sd5) or not np.isfinite(ssrc):
                return float('-inf')
            zd = (c['d5_score'] - md5) / (sd5 + 1e-12)
            zs = (c['source_score'] - msrc) / (ssrc + 1e-12)
            return float(zs + 3.0 * zd)

        selections = {}
        for nm, pool in pools.items():
            if not pool:
                selections[nm] = {}
                continue
            sel = {}
            sel['d5'] = _pick(pool, lambda c: -1e30 if c['d5_score'] is None else c['d5_score'])
            sel['f1_fixed'] = _pick(pool, f1_fixed)
            # own-pool F1 (descriptive)
            d5 = np.array([(-1e30 if c['d5_score'] is None else c['d5_score']) for c in pool], float)
            src = np.array([(-1e30 if c['source_score'] is None else c['source_score']) for c in pool], float)
            fo = (src - src.mean()) / (src.std() + 1e-12) + 3.0 * ((d5 - d5.mean()) / (d5.std() + 1e-12))
            sel['f1_own'] = int(np.argmax(fo))
            sel['source'] = _pick(pool, lambda c: -1e30 if c['source_score'] is None else c['source_score'])
            if nm == 'global' and all(c.get('src_score') is not None for c in pool):
                sel['fixed_field'] = _pick(pool, lambda c: c['src_score'])
            selections[nm] = {}
            for sn, idx in sel.items():
                c = pool[idx]
                selections[nm][sn] = dict(index=int(idx), group=c['group'],
                                          src_rank=c.get('src_rank'),
                                          d5_score=c['d5_score'],
                                          source_score=c['source_score'],
                                          metrics=c['metrics'],
                                          metric_error=bool(c.get('metric_error')),
                                          score_error=bool(c.get('score_error')))
        pool_diag = {}
        for nm, pool in pools.items():
            if not pool:
                pool_diag[nm] = dict(n_slots=0, n_unique_exact=0, pool_has_RR1=0,
                                     pool_has_near_offline=0, best_rmse=None,
                                     best_rre=None, best_rte=None,
                                     max_d5=None, max_source=None)
                continue
            uniq = len({np.asarray(c['T'], float).tobytes() for c in pool})
            rr = [int(c['metrics']['RR']) for c in pool]
            rres = [float(c['metrics']['RRE']) for c in pool
                    if c['metrics'].get('RRE') is not None and np.isfinite(c['metrics']['RRE'])]
            rtes = [float(c['metrics']['RTE']) for c in pool
                    if c['metrics'].get('RTE') is not None and np.isfinite(c['metrics']['RTE'])]
            rmses = [float(c['metrics']['rmse']) for c in pool
                     if c['metrics'].get('rmse') is not None and np.isfinite(c['metrics']['rmse'])]
            d5s = [c['d5_score'] for c in pool if c['d5_score'] is not None]
            srcs = [c['source_score'] for c in pool if c['source_score'] is not None]
            pool_diag[nm] = dict(
                n_slots=len(pool), n_unique_exact=int(uniq),
                pool_has_RR1=int(any(x == 1 for x in rr)),
                pool_has_near_offline=int(any(r < 10 and t < 0.2 for r, t in zip(rres, rtes))),
                best_rmse=float(min(rmses)) if rmses else None,
                best_rre=float(min(rres)) if rres else None,
                best_rte=float(min(rtes)) if rtes else None,
                max_d5=float(max(d5s)) if d5s else None,
                max_source=float(max(srcs)) if srcs else None,
            )
        # fixed-reference F1 old-candidate order invariance check
        old_diff = 0.0
        if d4pool and len(pools['d4_plus_global']) >= len(d4pool):
            a = np.array([f1_fixed(c) for c in d4pool], float)
            b = np.array([f1_fixed(c) for c in pools['d4_plus_global'][:len(d4pool)]], float)
            old_diff = float(np.nanmax(np.abs(a - b))) if len(a) else 0.0
        return dict(pair_id=pid, scene=row['scene'], error=None,
                    selections=selections, pool_diag=pool_diag,
                    d4_ref_stats=dict(d5_mean=md5, d5_std=sd5, src_mean=msrc, src_std=ssrc),
                    f1_old_order_invariance_maxdiff=old_diff,
                    sec=time.time() - t0)
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), error=traceback.format_exc(),
                    selections={}, pool_diag={}, sec=time.time() - t0)


def macro_summary(rows, pool, selector):
    """All rows in the sample are in the denominator. Missing/error selections count
    RR=0, bad_pose=True; RRE/RTE use only finite pose-valid metrics."""
    per = []
    for r in rows:
        sel = None if r.get('error') else r.get('selections', {}).get(pool, {}).get(selector)
        if sel is None:
            per.append(dict(scene=r['scene'], RR=0, bad=True, pose_valid=False,
                            RRE=None, RTE=None))
        else:
            m = sel['metrics']
            rre = m.get('RRE'); rte = m.get('RTE'); valid = bool(m.get('pose_valid')) and rre is not None and rte is not None and np.isfinite(rre) and np.isfinite(rte)
            per.append(dict(scene=r['scene'], RR=int(m.get('RR', 0)),
                            bad=bool(m.get('bad_pose', True)), pose_valid=valid,
                            RRE=float(rre) if valid else None,
                            RTE=float(rte) if valid else None))
    rows = per
    scenes = sorted({r['scene'] for r in rows})
    def scene_vals(sc, key):
        return [r[key] for r in rows if r['scene'] == sc and r[key] is not None]
    def macro_arr(vals):
        vv = [float(np.mean(x)) if x else None for x in vals]
        vv = [x for x in vv if x is not None]
        return float(np.mean(vv)) if vv else None
    def macro_med(vals):
        vv = [float(np.median(x)) if x else None for x in vals]
        vv = [x for x in vv if x is not None]
        return float(np.mean(vv)) if vv else None
    rr_s = [[float(r['RR']) for r in rows if r['scene'] == sc] for sc in scenes]
    bad_s = [[float(r['bad']) for r in rows if r['scene'] == sc] for sc in scenes]
    rre_s = [[r['RRE'] for r in rows if r['scene'] == sc and r['RRE'] is not None] for sc in scenes]
    rte_s = [[r['RTE'] for r in rows if r['scene'] == sc and r['RTE'] is not None] for sc in scenes]
    return dict(n=len(rows), n_scenes=len(scenes),
                n_pose_valid=int(sum(r['pose_valid'] for r in rows)),
                RR_macro=macro_arr(rr_s), bad_macro=macro_arr(bad_s),
                bad_total=int(sum(r['bad'] for r in rows)),
                RRE_mean_macro=macro_arr(rre_s), RRE_med_macro=macro_med(rre_s),
                RTE_mean_macro=macro_arr(rte_s), RTE_med_macro=macro_med(rte_s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='7scenes', choices=['7scenes', 'scannet'])
    ap.add_argument('--pairs-file', default='output/freereg_swapview/independent_pairs.json')
    ap.add_argument('--d4-candidates', default='output/freereg_swapview/tf_candidates_ind56.json')
    ap.add_argument('--d4-block2-candidates', default=None)
    ap.add_argument('--global-candidates', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    man = load_manifest(a.dataset)
    ids = [r['pair_id'] for r in json.load(open(ROOT / a.pairs_file))['pairs']]
    missing_ids = [p for p in ids if p not in man]
    if missing_ids:
        raise SystemExit('pair ids not in manifest: ' + str(missing_ids[:5]))
    d4_map, d4_info = _load_rows(a.d4_candidates)
    if d4_map is None:
        raise SystemExit('missing d4 candidates file: ' + a.d4_candidates)
    g_map, g_info = _load_rows(a.global_candidates)
    if g_map is None:
        raise SystemExit('missing global candidates file: ' + a.global_candidates)
    b2_map, b2_info = _load_rows(a.d4_block2_candidates) if a.d4_block2_candidates else (None, None)
    if b2_map is None:
        raise SystemExit('block2 candidates required for primary d4_merged comparison: '
                         + str(a.d4_block2_candidates))
    # integrity: every pair present in every candidate file; metadata consistency
    issues = []
    for nm, mp_map, info in (('d4', d4_map, d4_info), ('global', g_map, g_info), ('block2', b2_map, b2_info)):
        miss = [p for p in ids if p not in mp_map]
        if miss:
            issues.append(f'{nm} missing pairs: {miss[:5]} (n={len(miss)})')
    if d4_info['meta'].get('dataset') not in (None, a.dataset):
        issues.append('d4 dataset metadata mismatch')
    if g_info['meta'].get('dataset') not in (None, a.dataset):
        issues.append('global dataset metadata mismatch')
    if b2_info['meta'].get('dataset') not in (None, a.dataset):
        issues.append('block2 dataset metadata mismatch')
    if list(b2_info['meta'].get('seeds', [])) != [2, 3]:
        issues.append(f"block2 meta seeds != [2,3]: {b2_info['meta'].get('seeds')}")
    if issues:
        raise SystemExit('INCOMPLETE/INVALID inputs: ' + '; '.join(issues))
    maps = {'d4': d4_map, 'block2': b2_map, 'global': g_map}
    tasks = [(pid, man[pid], a.dataset, maps) for pid in ids]
    rows = []
    with mp.get_context('spawn').Pool(min(a.jobs, max(len(tasks), 1))) as pool:
        for rec in pool.imap_unordered(evaluate_one, tasks):
            rows.append(rec)
            if len(rows) % 4 == 0 or len(rows) == len(tasks):
                print(len(rows), '/', len(tasks), 'err', sum(r.get('error') is not None for r in rows),
                      'last', rec['pair_id'], 'sec', round(rec.get('sec', 0), 2), flush=True)
    rows.sort(key=lambda r: ids.index(r['pair_id']))
    infra_errors = [r for r in rows if r.get('error')]
    summary = {}
    for pool in ['d4', 'global', 'd4_merged', 'd4_plus_global']:
        summary[pool] = {}
        sels = ['d5', 'f1_fixed', 'f1_own', 'source']
        if pool == 'global':
            sels.append('fixed_field')
        for sel in sels:
            summary[pool][sel] = macro_summary(rows, pool, sel)
        diag = []
        for r in rows:
            if r.get('error'):
                diag.append(dict(pool_has_RR1=0, pool_has_near_offline=0, n_slots=0,
                                 n_unique_exact=0, best_rmse=None))
            else:
                diag.append(r['pool_diag'].get(pool, dict(pool_has_RR1=0, pool_has_near_offline=0,
                                                           n_slots=0, n_unique_exact=0, best_rmse=None)))
        scenes = sorted({r['scene'] for r in rows})
        def scene_avg(fn):
            vals = []
            for sc in scenes:
                vv = [fn(d, r) for d, r in zip(diag, rows) if r['scene'] == sc]
                if vv:
                    vals.append(float(np.mean(vv)))
            return float(np.mean(vals)) if vals else None
        rms = [d['best_rmse'] for d in diag if d.get('best_rmse') is not None]
        summary[pool]['pool_diag'] = dict(
            n=len(rows),
            has_RR1_total=int(sum(int(d.get('pool_has_RR1', 0)) for d in diag)),
            has_RR1_macro=scene_avg(lambda d, r: int(d.get('pool_has_RR1', 0))),
            has_near_total=int(sum(int(d.get('pool_has_near_offline', 0)) for d in diag)),
            has_near_macro=scene_avg(lambda d, r: int(d.get('pool_has_near_offline', 0))),
            n_slots_mean=float(np.mean([d.get('n_slots', 0) for d in diag])),
            n_unique_mean=float(np.mean([d.get('n_unique_exact', 0) for d in diag])),
            best_rmse_median=float(np.median(rms)) if rms else None,
        )
    old_diff = [r.get('f1_old_order_invariance_maxdiff') for r in rows if not r.get('error')]
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(meta=dict(dataset=a.dataset, n=len(rows), pairs_file=a.pairs_file,
                             d4_candidates=a.d4_candidates,
                             d4_block2_candidates=a.d4_block2_candidates,
                             global_candidates=a.global_candidates,
                             d4_meta=d4_info['meta'], block2_meta=b2_info['meta'],
                             global_meta=g_info['meta'],
                             infra_errors=len(infra_errors),
                             infra_error_ids=[r['pair_id'] for r in infra_errors],
                             metric_errors=int(sum(1 for r in rows if not r.get('error')
                                 for pool in r.get('selections', {}).values()
                                 for s in pool.values() if s.get('metric_error'))),
                             score_error_pairs=int(sum(1 for r in rows if not r.get('error')
                                 for pool in r.get('selections', {}).values()
                                 for s in pool.values() if s.get('score_error'))),
                             f1_old_order_invariance_maxdiff=float(max(old_diff)) if old_diff else None,
                             note='offline v2 evaluation; all manifest sample pairs in denominator; GT never in proposal/selection'),
                   summary=summary, rows=rows), open(outp, 'w'), indent=1)
    print(json.dumps(summary, indent=1)[:5000])
    print('saved', outp)


if __name__ == '__main__':
    main()
