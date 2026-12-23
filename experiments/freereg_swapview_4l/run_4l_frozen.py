"""Evaluate all four likelihoods on frozen dev56/dev candidate pools and compare
all 2^4-1 likelihood subsets under equal-weight log composites.

No method/default change. GT is used only for offline metrics after frozen scores
are computed; subset selection uses only likelihood scores.
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback, multiprocessing as mp
from pathlib import Path
from itertools import combinations
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
from experiments.freereg_swapview_4l import swap4l_common as S4
from experiments.freereg_swapview_3l.summarize_pilot import summarize_rows, invalid_metrics

SUBSETS = []
for k in range(1, 5):
    for c in combinations(S4.VIEWS, k):
        SUBSETS.append(c)


def _invalid():
    return dict(num_corr=None, IR=None, FMR=None, RR=0, pose_valid=False,
                RRE=None, RTE=None, bad_pose=True, rmse=None)


def unique_candidates(row):
    arr = []
    for tags in ('initial', 'probes', 'checkpoints', 'refined'):
        arr.extend(row.get(tags, []))
    by = {}; order = []
    for x in arr:
        if 'T' not in x:
            continue
        key = np.asarray(x['T'], float).tobytes()
        if key not in by:
            by[key] = x; order.append(key)
        elif 'metrics_offline' in x and 'metrics_offline' not in by[key]:
            by[key] = x
    return [by[k] for k in order]


def _prepare_dataset(D, dataset, limit=0):
    """Freeze expected ids and per-id scene mapping before running.

    Prefer pre-registered meta.ids; resolve missing-row scenes from rows/meta/manifest.
    Missing or error pairs stay in the fixed denominator with their original scene.
    """
    meta = D.get('meta') or {}
    rows = list(D.get('rows') or [])
    rows_by_id = {r['pair_id']: r for r in rows if r.get('pair_id') is not None}
    ids_meta = meta.get('ids')
    if ids_meta is not None:
        expected_ids = list(ids_meta)
    else:
        expected_ids = [r['pair_id'] for r in rows if r.get('pair_id') is not None]
    if limit and limit > 0:
        expected_ids = expected_ids[:int(limit)]
    scene_by_id = {}
    for pid, sc in (meta.get('scene_by_id') or {}).items():
        if sc:
            scene_by_id[pid] = sc
    for pid, r in rows_by_id.items():
        if r.get('scene'):
            scene_by_id[pid] = r['scene']
    missing_scene = [pid for pid in expected_ids if pid not in scene_by_id]
    if missing_scene:
        try:
            man = load_manifest(dataset)
        except Exception:
            man = {}
        for pid in missing_scene:
            m = man.get(pid) if isinstance(man, dict) else None
            sc = m.get('scene') if isinstance(m, dict) else None
            if sc:
                scene_by_id[pid] = sc
    for pid in expected_ids:
        scene_by_id.setdefault(pid, '__missing__')
    return expected_ids, scene_by_id, rows_by_id


def run_one(task):
    pid, row, opt = task
    t0 = time.time()
    try:
        man = load_manifest(opt['dataset'])
        mrow = man[pid]
        eng = S4.FourLLEngine(mrow, opt['dataset'],
                              cross_n_source=int(opt['cross_n_source']),
                              cross_n_target=int(opt['cross_n_target']),
                              cross_seed=int(opt.get('cross_seed', 0)))
        # offline metric cache
        Rs = np.asarray(mrow['source_pose'], float); Rt = np.asarray(mrow['target_pose'], float)
        Tgt = np.linalg.inv(Rs) @ Rt
        pcd = np.load(mrow['target_cloud']).astype(np.float64)
        def metric(T):
            try:
                return eval_ours_pair(np.asarray(T, float), Tgt, pcd)
            except Exception:
                return _invalid()
        cands = unique_candidates(row)
        out_c = []
        for ci, x in enumerate(cands):
            T = np.asarray(x['T'], float)
            try:
                res = eng.evaluate(T, regimes=('sel', 'search'))
                regs = {}
                for a, d in res['regimes'].items():
                    regs[a] = dict(log_native=float(d['log_native']),
                                   log_srcview=float(d['log_srcview']),
                                   log_tgtview=float(d['log_tgtview']),
                                   log_crossswap=float(d['log_crossswap']))
                rec = dict(cand_id=int(ci), origin=x.get('origin'),
                           T=T.tolist(), regimes=regs,
                           cross_meta=dict(
                               cross_L=res['meta'].get('cross_L'),
                               cross_logL=res['meta'].get('cross_logL'),
                               mean_logk_visible=res['meta'].get(
                                   'cross_mean_logk_visible'),
                               vis_t=res['meta'].get('cross_vis_target'),
                               vis_s=res['meta'].get('cross_vis_source'),
                               vis_t_total=res['meta'].get('cross_vis_target_total'),
                               vis_s_total=res['meta'].get('cross_vis_source_total'),
                               view_errors=res['meta'].get('view_errors', {})),
                           metrics_offline=metric(T), error=None)
            except Exception:
                rec = dict(cand_id=int(ci), origin=x.get('origin'), T=T.tolist(),
                           regimes={}, cross_meta={}, metrics_offline=metric(T),
                           error=traceback.format_exc())
            out_c.append(rec)
        return dict(pair_id=pid, scene=mrow['scene'], error=None,
                    candidates=out_c, meta=dict(
                        engine=eng.meta(), wall_s=time.time() - t0,
                        n_eval=int(eng.n_eval), n_render=int(eng.n_render),
                        n_d1d3=int(getattr(eng, 'n_d1d3', 0)),
                        eval_seconds=float(eng.eval_seconds),
                        cross_seconds=float(getattr(eng, 'cross_seconds', 0.0)),
                        camera=getattr(eng, 'meta', lambda: {})().get('camera'),
                        cross_contract=getattr(eng, 'meta', lambda: {})().get('cross_contract')))
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), error=traceback.format_exc(),
                    candidates=[], meta=dict(wall_s=time.time() - t0))


def summarise_subset(pair_rows, subset, expected_ids=None, scene_by_id=None):
    """Fixed denominator: every expected pair (incl. missing/error) stays in denominator."""
    if expected_ids is None:
        expected_ids = [r['pair_id'] for r in pair_rows]
    if len(expected_ids) == 0:
        raise ValueError('empty expected_ids (empty evaluation set)')
    scene_by_id = dict(scene_by_id or {})
    for r in pair_rows:
        if r.get('pair_id') is not None and r.get('scene'):
            scene_by_id.setdefault(r['pair_id'], r['scene'])
    by_id = {r['pair_id']: r for r in pair_rows}
    newrows = []
    selected = {}
    for pid in expected_ids:
        r = by_id.get(pid)
        scene = str(scene_by_id.get(pid, '__missing__') or '__missing__')
        if r is None:
            newrows.append(dict(pair_id=pid, scene=scene,
                                error='missing_pair', selected_metrics={}))
            selected[pid] = None
            continue
        if r.get('error') is not None:
            newrows.append(dict(pair_id=pid, scene=scene,
                                error='pair_error', selected_metrics={}))
            selected[pid] = None
            continue
        best = None; best_t = -np.inf
        for c in r.get('candidates', []):
            regs = c.get('regimes')
            if not isinstance(regs, dict) or not regs:
                continue
            res = dict(regimes={a: dict(regs[a])
                                for a in ('sel', 'search') if a in regs})
            sc = S4.subset_score_from_result(res, subset)
            if np.isfinite(sc) and sc > best_t:
                best_t = sc; best = c
        if best is None:
            newrows.append(dict(pair_id=pid, scene=scene,
                                error='no_finite_candidate', selected_metrics={}))
            selected[pid] = None
        else:
            newrows.append(dict(pair_id=pid, scene=scene,
                                error=None,
                                selected_metrics={'subset': best['metrics_offline']}))
            selected[pid] = dict(
                cand_id=best.get('cand_id'), origin=best.get('origin'),
                score=float(best_t), metrics=best.get('metrics_offline'),
                cross_meta=best.get('cross_meta'))
    summary = summarize_rows(newrows, expected_ids=expected_ids,
                             scene_by_id=scene_by_id, baseline='subset')
    m = summary['methods'].get('subset', {})
    return ({k: m.get(k) for k in ('RR', 'RRE_mean', 'RRE_median',
                                  'RTE_mean', 'RTE_median', 'bad_pose')},
            selected, newrows)


def paired_vs_orig(selected_a, selected_b, expected_ids):
    """Paired RR W/L/T and error deltas, fixed denominator."""
    w = l = t = 0
    for pid in expected_ids:
        a = (selected_a.get(pid) or {}).get('metrics') or _invalid()
        b = (selected_b.get(pid) or {}).get('metrics') or _invalid()
        ra = int(float(a.get('RR', 0))); rb = int(float(b.get('RR', 0)))
        if ra > rb: w += 1
        elif ra < rb: l += 1
        else: t += 1
    return dict(W=w, L=l, T=t)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='7scenes')
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=24)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--cross-n-source', type=int, default=400)
    ap.add_argument('--cross-n-target', type=int, default=400)
    ap.add_argument('--cross-seed', type=int, default=0)
    a = ap.parse_args()
    D = json.load(open(ROOT / a.input))
    expected_ids, scene_by_id, rows_by_id = _prepare_dataset(
        D, a.dataset, limit=a.limit)
    if len(expected_ids) == 0:
        raise ValueError('empty evaluation set: meta.ids/rows contain no pair_id')
    opt = dict(dataset=a.dataset, cross_n_source=a.cross_n_source,
               cross_n_target=a.cross_n_target, cross_seed=a.cross_seed)
    # Input error/missing rows are retained as fixed-denominator failures in their scene.
    pre_rows = []
    tasks = []
    for pid in expected_ids:
        r = rows_by_id.get(pid)
        if r is None:
            pre_rows.append(dict(pair_id=pid, scene=scene_by_id[pid],
                                 error='missing_input_row', candidates=[], meta={}))
        elif r.get('error') is not None:
            pre_rows.append(dict(pair_id=pid, scene=scene_by_id[pid],
                                 error=r.get('error'), candidates=[], meta={}))
        else:
            r2 = dict(r); r2['scene'] = scene_by_id[pid]
            tasks.append((pid, r2, opt))
    out_rows = list(pre_rows)
    t0 = time.time()
    if tasks:
        with mp.get_context('spawn').Pool(min(a.jobs, max(1, len(tasks)))) as pool:
            for rec in pool.imap_unordered(run_one, tasks):
                rec['scene'] = scene_by_id.get(rec['pair_id'],
                                               rec.get('scene') or '__missing__')
                out_rows.append(rec)
                if len(out_rows) % 5 == 0 or len(out_rows) == len(expected_ids):
                    print(len(out_rows), '/', len(expected_ids), rec['pair_id'],
                          'err', rec.get('error') is not None,
                          'wall', round(rec.get('meta', {}).get('wall_s', 0), 1),
                          flush=True)
    order = {pid: i for i, pid in enumerate(expected_ids)}
    out_rows.sort(key=lambda r: order.get(r['pair_id'], 10**9))
    # subset summaries; every subset evaluated on identical fixed denominator
    subset_results = {}; selections = {}; base_selected = None
    for subset in SUBSETS:
        key = '+'.join(subset)
        s, sel, _ = summarise_subset(out_rows, subset, expected_ids=expected_ids,
                                     scene_by_id=scene_by_id)
        subset_results[key] = s
        selections[key] = sel
        if tuple(subset) == ('orig',):
            base_selected = sel
    for key in subset_results:
        if base_selected is not None:
            subset_results[key]['vs_orig'] = paired_vs_orig(
                selections[key], base_selected, expected_ids)
        else:
            subset_results[key]['vs_orig'] = None
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(meta=dict(dataset=a.dataset, input=a.input, opt=opt,
                             n=len(expected_ids), n_expected=len(expected_ids),
                             ids=list(expected_ids),
                             scene_by_id={pid: str(scene_by_id[pid])
                                          for pid in expected_ids},
                             wall_s=time.time() - t0,
                             note='frozen pool; fixed denominator incl error rows; '
                                  'offline GT metrics only; no selection GT'),
                   subset_results=subset_results, selections=selections,
                   rows=out_rows),
              open(outp, 'w'), indent=1)
    print('saved', outp, 'wall', round(time.time() - t0, 1))
    def _fmt(x, nd):
        return 'NA' if x is None else str(round(float(x), nd))
    for k in sorted(subset_results, key=lambda x: -subset_results[x]['RR'])[:10]:
        v = subset_results[k]
        print(k, 'RR', _fmt(v['RR'], 4), 'RRE', _fmt(v['RRE_mean'], 3),
              'RTE', _fmt(v['RTE_mean'], 4), 'bad', v['bad_pose'])


if __name__ == '__main__':
    main()
