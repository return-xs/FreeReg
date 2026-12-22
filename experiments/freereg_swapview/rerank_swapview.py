"""Score TF-Global v2 D4/D5 candidate pools with SwapView-TF and select candidates.

Diagnostic only: GT used exclusively for offline v2 evaluation of selected poses.
"""
from __future__ import annotations
import argparse, json, sys, time, multiprocessing as mp, traceback, os
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import (
    load_manifest, paths, get_K, T_gt_s2t, source_cloud_from_depth,
    native_source_field, rendered_field, swapview_scores,
)
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair


def worker(args):
    pid, row, cands, stride, radius, sigma, dataset = args
    try:
        t0 = time.time()
        K = get_K(dataset, row); pp = paths(dataset, row)
        Ds = np.load(pp['source_da3']).astype(np.float32)
        Q = np.load(pp['target_cloud']).astype(np.float64)
        H, W = Ds.shape
        P_src = source_cloud_from_depth(Ds, K, stride=1)
        E_s, info_s = native_source_field(Ds, K, stride=stride)
        E_t, info_t = rendered_field(Q, K, H, W, stride=stride, radius=radius)
        T_gt_c2i = np.linalg.inv(T_gt_s2t(row))
        pcd = Q
        out_c = []
        for c in cands:
            T = np.asarray(c['T'], float)
            t1 = time.time()
            sc = swapview_scores(T, P_src, Q, E_s, info_s, E_t, info_t, K, K, H, W,
                                 stride=stride, radius=radius, sigma=sigma, seed=c['rank'])
            met = eval_ours_pair(T, T_gt_c2i, pcd)
            out_c.append(dict(rank=c['rank'], d5_score=c['score'], T=T.tolist(),
                              swap=sc, metrics=met, sec=time.time() - t1))
            print(pid, 'rank', c['rank'], 'd5', round(c['score'], 4),
                  'sym_cd', round(sc['sym_cd'], 4), 'src/ tgt', round(sc['source']['centered_dice'], 4),
                  round(sc['target']['centered_dice'], 4), 'RR', met['RR'], 'RRE', round(met['RRE'], 2),
                  'RTE', round(met['RTE'], 3), flush=True)
        return dict(pair_id=pid, scene=row['scene'], error=None, candidates=out_c,
                    native=dict(source_support=info_s['support_frac'], target_support=info_t['support_frac']),
                    sec=time.time() - t0)
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), error=traceback.format_exc(), candidates=[])


def select_records(rows, key):
    recs = []
    for r in rows:
        if r.get('error'):
            continue
        cands = r['candidates']
        b = max(cands, key=lambda c: c['swap'][key] if key != 'd5' else c['d5_score'])
        recs.append(dict(pair_id=r['pair_id'], scene=r['scene'], selected_rank=b['rank'],
                         metrics=b['metrics'], score=(b['d5_score'] if key == 'd5' else b['swap'][key])))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--candidates', default='output/freereg_swapview/tf_candidates_named.json')
    ap.add_argument('--out', default='output/freereg_swapview/swapview_rerank_named.json')
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--radius', type=int, default=2)
    ap.add_argument('--sigma', type=float, default=2.0)
    ap.add_argument('--dataset', default='7scenes', choices=['7scenes','scannet'])
    a = ap.parse_args()
    man = load_manifest(a.dataset)
    cj = json.load(open(ROOT / a.candidates))
    tasks = [(r['pair_id'], man[r['pair_id']], r['candidates'], a.stride, a.radius, a.sigma, a.dataset)
             for r in cj['rows'] if not r.get('error')]
    t0 = time.time(); rows = []
    with mp.get_context('spawn').Pool(min(a.jobs, len(tasks))) as pool:
        for rec in pool.imap_unordered(worker, tasks):
            rows.append(rec)
    rows.sort(key=lambda r: r['pair_id'])
    keys = ['d5', 'sym_cd', 'min_cd', 'source', 'target', 'support_cd', 'spatial_shuffle_cd', 'spatial_shift_cd']
    summary = {}
    for k in keys:
        def val(c):
            if k == 'd5': return c['d5_score']
            if k == 'sym_cd': return c['swap']['sym_cd']
            if k == 'min_cd': return c['swap']['min_cd']
            if k == 'support_cd': return c['swap']['support_cd']
            if k in ('spatial_shuffle_cd', 'spatial_shift_cd'): return c['swap'][k]
            return c['swap'][k]['centered_dice']
        sel = []
        for r in rows:
            if r.get('error'): continue
            b = max(r['candidates'], key=val)
            sel.append(dict(pair_id=r['pair_id'], scene=r['scene'], selected_rank=b['rank'], metrics=b['metrics'], score=val(b)))
        n_total = len([r for r in rows if not r.get('error')])
        n = len(sel)
        scenes = sorted({s['scene'] for s in sel})
        def scene_macro(fn):
            vals = []
            for sc in scenes:
                q = [fn(s) for s in sel if s['scene'] == sc]
                if q: vals.append(float(np.mean(q)))
            return float(np.mean(vals)) if vals else None
        # include failed/error pairs as RR=0,bad=True in denominator if any
        rr = scene_macro(lambda s: s['metrics']['RR']) if n == n_total and n else (sum(s['metrics']['RR'] for s in sel)/n_total if n_total else None)
        rre = scene_macro(lambda s: s['metrics']['RRE'] if s['metrics'].get('pose_valid') else None) if n == n_total else None
        rte = scene_macro(lambda s: s['metrics']['RTE'] if s['metrics'].get('pose_valid') else None) if n == n_total else None
        bad = sum(bool(s['metrics']['bad_pose']) for s in sel) + (n_total - n)
        summary[k] = dict(n=n_total, n_scored=n, RR=float(rr) if rr is not None else None,
                          RRE_mean=float(rre) if rre is not None else None,
                          RTE_mean=float(rte) if rte is not None else None,
                          bad_total=int(bad), scenes=scenes, selections=sel)
        print('SELECT', k, summary[k])
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(meta=dict(dataset=a.dataset, stride=a.stride, radius=a.radius, sigma=a.sigma,
                             note='fixed sample; GT only offline eval; D5 pool from archived config'),
                   rows=rows, summary=summary, wall_s=time.time() - t0), open(outp, 'w'), indent=1)
    print('saved', outp, 'wall', round(time.time() - t0, 1))


if __name__ == '__main__':
    main()
