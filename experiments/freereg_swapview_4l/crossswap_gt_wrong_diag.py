"""Offline local-discrimination diagnostic: crossswap logL at GT vs near-wrong T.

Pure diagnostic; GT pose is used only as an offline reference, never by any
inference/selection path and never to choose between method variants. No training,
no thresholds. Reports paired W/L/T (GT > wrong) by perturbation family.
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback, multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest
from experiments.freereg_swapview_4l import swap4l_common as S4
from experiments.freereg_swapview_4l import run_4l_frozen as R4


def make_wrongs(Tgt):
    out = []
    for ax in range(3):
        for deg in (5.0, -5.0, 10.0, -10.0):
            e = np.zeros(3); e[ax] = np.deg2rad(deg)
            Tw = Tgt.copy(); Tw[:3, :3] = Tgt[:3, :3] @ Rot.from_euler('xyz', e).as_matrix()
            out.append((f'rot{int(deg):+d}', ax, e, np.zeros(3), Tw))
    for ax in range(3):
        for m in (0.05, -0.05, 0.15, -0.15):
            d = np.zeros(3); d[ax] = m
            Tw = Tgt.copy(); Tw[:3, 3] = Tgt[:3, 3] + d
            out.append((f'trans{int(m*100):+d}cm', ax, np.zeros(3), d, Tw))
    return out


def _one_pair(task):
    pid, ds, cfg = task
    try:
        man = load_manifest(ds); mrow = man[pid]
        eng = S4.FourLLEngine(
            mrow, ds, cross_n_source=int(cfg['cross_n_source']),
            cross_n_target=int(cfg['cross_n_target']),
            cross_knn=int(cfg['cross_knn']), cross_seed=int(cfg['cross_seed']),
            cross_normal_mode=cfg['cross_normal_mode'],
            cross_weight_mode=cfg['cross_weight_mode'])
        Rs = np.asarray(mrow['source_pose'], float)
        Rt = np.asarray(mrow['target_pose'], float)
        Tgt = np.linalg.inv(Rs) @ Rt
        rg = eng.evaluate_crossswap_only(Tgt)
        base = float(rg['log_crossswap'])
        base_meta = rg['meta']
        recs = []
        for cat, ax, e, d, Tw in make_wrongs(Tgt):
            rw = eng.evaluate_crossswap_only(Tw)
            w = float(rw['log_crossswap'])
            recs.append(dict(cat=cat, axis=int(ax),
                             rot_deg=float(np.rad2deg(np.linalg.norm(e))),
                             trans_m=float(np.linalg.norm(d)),
                             log_gt=base, log_wrong=w,
                             delta=float(base - w) if (
                                 np.isfinite(base) and np.isfinite(w)) else None,
                             vis_t_wrong=rw['meta'].get('cross_vis_target'),
                             vis_s_wrong=rw['meta'].get('cross_vis_source'),
                             status_wrong=rw['meta'].get('cross_status'),
                             errors_wrong=rw['meta'].get('view_errors')))
        return dict(pair_id=pid, scene=mrow['scene'], error=None,
                    log_gt=base, meta_gt=base_meta, wrongs=recs,
                    wall_s=0.0)
    except Exception:
        return dict(pair_id=pid, scene=None, error=traceback.format_exc(),
                    wrongs=[], meta_gt={})


def _summarize(rows):
    cats = []
    for r in rows:
        for w in r.get('wrongs', []):
            if w['cat'] not in cats:
                cats.append(w['cat'])
    summary = {}
    for c in cats:
        vals = [w['delta'] for r in rows for w in r.get('wrongs', [])
                if w['cat'] == c and w['delta'] is not None]
        if not vals:
            continue
        vals = np.asarray(vals, float)
        # one wrong per pair per cat => W/L/T pair count
        summary[c] = dict(n=len(vals), W=int(np.sum(vals > 0)),
                          L=int(np.sum(vals < 0)), T=int(np.sum(vals == 0)),
                          gt_win_rate=float(np.mean(vals > 0)),
                          mean_delta=float(np.mean(vals)),
                          median_delta=float(np.median(vals)),
                          min_delta=float(np.min(vals)),
                          max_delta=float(np.max(vals)))
    allvals = [w['delta'] for r in rows for w in r.get('wrongs', [])
               if w['delta'] is not None]
    if allvals:
        av = np.asarray(allvals, float)
        summary['_all_wrong'] = dict(n=len(av), W=int(np.sum(av > 0)),
                                     L=int(np.sum(av < 0)), T=int(np.sum(av == 0)),
                                     gt_win_rate=float(np.mean(av > 0)),
                                     mean_delta=float(np.mean(av)),
                                     median_delta=float(np.median(av)))
    # count pairs where GT beats all wrong perturbations
    peak = 0; total = 0
    for r in rows:
        ds = [w['delta'] for w in r.get('wrongs', []) if w['delta'] is not None]
        if ds:
            total += 1
            if all(x > 0 for x in ds):
                peak += 1
    summary['_pairs_gt_beats_all_wrong'] = dict(n=total, count=peak)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='7scenes')
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=48)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--cross-n-source', type=int, default=400)
    ap.add_argument('--cross-n-target', type=int, default=400)
    ap.add_argument('--cross-knn', type=int, default=24)
    ap.add_argument('--cross-seed', type=int, default=0)
    ap.add_argument('--cross-normal-mode', default='undirected',
                    choices=['undirected', 'directed'])
    ap.add_argument('--cross-weight-mode', default='uniform',
                    choices=['uniform', 'planarity'])
    a = ap.parse_args()
    D = json.load(open(ROOT / a.input))
    expected_ids, scene_by_id, _ = R4._prepare_dataset(D, a.dataset, limit=a.limit)
    if not expected_ids:
        raise ValueError('empty ids')
    cfg = dict(cross_n_source=a.cross_n_source,
               cross_n_target=a.cross_n_target, cross_knn=a.cross_knn,
               cross_seed=a.cross_seed,
               cross_normal_mode=a.cross_normal_mode,
               cross_weight_mode=a.cross_weight_mode)
    tasks = [(pid, a.dataset, cfg) for pid in expected_ids]
    rows = []
    t0 = time.time()
    with mp.get_context('spawn').Pool(min(a.jobs, len(tasks))) as pool:
        for rec in pool.imap_unordered(_one_pair, tasks):
            rows.append(rec)
            if len(rows) % 10 == 0 or len(rows) == len(tasks):
                print(len(rows), '/', len(tasks), rec['pair_id'], flush=True)
    order = {pid: i for i, pid in enumerate(expected_ids)}
    rows.sort(key=lambda r: order.get(r['pair_id'], 10**9))
    summ = _summarize(rows)
    outp = ROOT / a.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(meta=dict(dataset=a.dataset, input=a.input, cfg=cfg,
                             n=len(rows), wall_s=time.time() - t0,
                             note='offline GT-vs-near-wrong local discrimination '
                                  'diagnostic; GT pose never used for selection'),
                   summary=summ, rows=rows), open(outp, 'w'), indent=1)
    print('saved', outp, 'wall', round(time.time() - t0, 1))
    for k in ['_pairs_gt_beats_all_wrong', 'rot+5', 'rot-5', 'rot+10', 'rot-10',
              'trans+5cm', 'trans-5cm', 'trans+15cm', 'trans-15cm',
              '_all_wrong']:
        if k in summ:
            print(k, summ[k])


if __name__ == '__main__':
    main()
