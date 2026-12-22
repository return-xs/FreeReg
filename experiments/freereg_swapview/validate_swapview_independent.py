"""Pre-registered independent validation: continuous source-view swap consistency
scores for GT vs saved TF_GLOBAL pose on a fixed 56-pair 7Scenes sample.

GT poses are used only for offline diagnostic evaluation of score ranking; never
as an input to score computation. No training, no thresholds, no RoMa.
"""
from __future__ import annotations
import argparse, json, os, sys, time, multiprocessing as mp, traceback
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import (
    load_manifest, paths, get_K, T_gt_s2t, source_cloud_from_depth,
    native_source_field, rendered_field, edge_score_pair, support_score,
    spatial_control_scores, render_raw_depth, edge_field,
)


def fields_for_pose(T_s2t, P_src, Q, K, H, W, stride, radius):
    T = np.asarray(T_s2t, float); T_c2i = np.linalg.inv(T)
    Qs = Q @ T_c2i[:3, :3].T + T_c2i[:3, 3]
    E_ts, info_ts = rendered_field(Qs, K, H, W, stride=stride, radius=radius)
    Pt = P_src @ T[:3, :3].T + T[:3, 3]
    E_st, info_st = rendered_field(Pt, K, H, W, stride=stride, radius=radius)
    return E_ts, info_ts, E_st, info_st


def support_preserving_shuffle(E_native, E_swap, valid_swap, sigma=2.0, seeds=(0, 1, 2, 3, 4)):
    """Control: preserve swap map support shape and smoothed histogram/energy;
    shuffle only the smoothed edge values inside valid_swap support."""
    from experiments.freereg_swapview.swapview_common import _blur, centered_dice_from_maps
    a = _blur(E_native, sigma)
    b = _blur(E_swap, sigma)
    mask = np.asarray(valid_swap, bool) & np.isfinite(b)
    if mask.sum() < 2:
        return 0.0
    vals = b[mask].copy()
    cds = []
    for sd in seeds:
        rng = np.random.RandomState(int(sd) * 101 + 17)
        vv = vals.copy(); rng.shuffle(vv)
        bs = np.zeros_like(b); bs[mask] = vv
        cd, _ = centered_dice_from_maps(a, bs)
        cds.append(float(cd))
    return float(np.mean(cds))


def score_all_sigmas(E_s, info_s, E_t, info_t, E_ts, info_ts, E_st, info_st, sigmas):
    out = {}
    for sg in sigmas:
        ss = edge_score_pair(E_s, E_ts, sigma=sg)
        st = edge_score_pair(E_t, E_st, sigma=sg)
        sup_s = support_score(info_s, info_ts, sigma=sg)
        sup_t = support_score(info_t, info_st, sigma=sg)
        sh_s = spatial_control_scores(E_s, E_ts, sigma=sg, seed=0)
        sh_t = spatial_control_scores(E_t, E_st, sigma=sg, seed=0)
        sps_s = support_preserving_shuffle(E_s, E_ts, info_ts['valid'], sigma=sg)
        sps_t = support_preserving_shuffle(E_t, E_st, info_st['valid'], sigma=sg)
        out[str(sg)] = dict(
            source=ss['centered_dice'], target=st['centered_dice'],
            sym=0.5 * (ss['centered_dice'] + st['centered_dice']),
            source_cos=ss['cosine'], target_cos=st['cosine'],
            support=0.5 * (sup_s['centered_dice'] + sup_t['centered_dice']),
            source_support=sup_s['centered_dice'], target_support=sup_t['centered_dice'],
            shuffle=0.5 * (sh_s['shuffle_cd'] + sh_t['shuffle_cd']),
            source_shuffle=sh_s['shuffle_cd'], target_shuffle=sh_t['shuffle_cd'],
            shift=0.5 * (sh_s['shift_mean_cd'] + sh_t['shift_mean_cd']),
            source_shift=sh_s['shift_mean_cd'], target_shift=sh_t['shift_mean_cd'],
            support_preserving_shuffle=0.5 * (sps_s + sps_t),
            source_support_preserving_shuffle=sps_s, target_support_preserving_shuffle=sps_t,
            source_energy_ratio=ss['energy_ratio'], target_energy_ratio=st['energy_ratio'],
            source_aa=ss['aa'], target_aa=st['aa'],
        )
    return out


def one(args):
    idx, rec, ours_T, stride, radius, sigmas, dataset = args
    pid = rec['pair_id']
    try:
        man = load_manifest(dataset); row = man[pid]; K = get_K(dataset, row); pp = paths(dataset, row)
        Ds = np.load(pp['source_da3']).astype(np.float32)
        Q = np.load(pp['target_cloud']).astype(np.float64)
        H, W = Ds.shape
        P = source_cloud_from_depth(Ds, K, stride=1)
        E_s, info_s = native_source_field(Ds, K, stride=stride)
        E_t, info_t = rendered_field(Q, K, H, W, stride=stride, radius=radius)
        T_gt = T_gt_s2t(row); T_ours = np.asarray(ours_T, float)
        poses = {}
        for name, T in (('GT', T_gt), ('ours', T_ours)):
            t0 = time.time()
            ets, its, est, ist = fields_for_pose(T, P, Q, K, H, W, stride, radius)
            poses[name] = dict(scores=score_all_sigmas(E_s, info_s, E_t, info_t, ets, its, est, ist, sigmas),
                               sec_score=time.time() - t0,
                               support_ts=float(its['support_frac']), support_st=float(ist['support_frac']))
        return dict(pair_id=pid, scene=rec['scene'], error=None,
                    overlap=float(row.get('overlap', rec.get('overlap', np.nan))),
                    native_source_support=float(info_s['support_frac']),
                    native_target_support=float(info_t['support_frac']), poses=poses)
    except Exception:
        return dict(pair_id=pid, scene=rec.get('scene'), error=traceback.format_exc(), poses={})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default='output/freereg_swapview/independent_pairs.json')
    ap.add_argument('--dataset', default='7scenes', choices=['7scenes','scannet'])
    ap.add_argument('--out', default='output/freereg_swapview/independent_scores.json')
    ap.add_argument('--jobs', type=int, default=16)
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--radius', type=int, default=2)
    ap.add_argument('--sigmas', default='0,1,2,4')
    a = ap.parse_args()
    recs = json.load(open(ROOT / a.pairs))['pairs']
    pred_path = ROOT / ('output/freereg_coarsepose/7scenes/TF_GLOBAL_CONF_ADAP_V2.json' if a.dataset=='7scenes' else 'output/freereg_coarsepose/scannet_2d3d/TF_GLOBAL_CONF_ADAP_V2.json')
    pred = {r['pair_id']: r for r in json.load(open(pred_path))['records']}
    sigmas = tuple(float(x) for x in a.sigmas.split(','))
    tasks = [(i, r, pred[r['pair_id']]['T'], a.stride, a.radius, sigmas, a.dataset) for i, r in enumerate(recs)]
    t0 = time.time(); rows = []
    with mp.get_context('spawn').Pool(min(a.jobs, len(tasks))) as pool:
        for out in pool.imap_unordered(one, tasks):
            rows.append(out)
            if len(rows) % 8 == 0 or len(rows) == len(tasks):
                print(len(rows), '/', len(tasks), 'err', sum(x.get('error') is not None for x in rows),
                      f'{time.time()-t0:.1f}s', flush=True)
    order = {r['pair_id']: i for i, r in enumerate(recs)}
    rows.sort(key=lambda r: order[r['pair_id']])
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    import sys as _sys, scipy as _scipy, cv2 as _cv2
    json.dump(dict(meta=dict(dataset=a.dataset, rule='fixed ScanNet/7Scenes sample; GT only offline ranking diagnostic',
                             sigmas=list(sigmas), stride=a.stride, radius=a.radius, n=len(recs),
                             env=dict(python_version=_sys.version, numpy=np.__version__, scipy=_scipy.__version__, cv2=_cv2.__version__)),
                   rows=rows, wall_s=time.time() - t0), open(outp, 'w'), indent=1)
    print('saved', outp, 'wall', round(time.time() - t0, 1), 'errs', sum(r.get('error') is not None for r in rows))


if __name__ == '__main__':
    main()
