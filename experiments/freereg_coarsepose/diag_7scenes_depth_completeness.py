"""Offline 7Scenes diagnostics: source DA3 vs GT depth error + target cloud completeness.

GT depth is used ONLY for offline attribution; never enters any method inference.
Outputs:
  output/freereg_coarsepose/7scenes/diag_da3_vs_gtdepth_pairs.json
  output/freereg_coarsepose/7scenes/da3_vs_gtdepth_stats.json
  output/freereg_coarsepose/7scenes/cloud_completeness_stats.json
"""
from __future__ import annotations
import json, cv2, numpy as np, multiprocessing as mp
from pathlib import Path
ROOT = Path('/home/data/return/paper_exam/FreeReg')
BASE = ROOT / 'output/freereg_coarsepose/7scenes'

def one_pair(args):
    p, cat, ours = args
    Ds = np.load(BASE / 'da3' / p['image_file'].replace('.png', '.npy')).astype(float)
    Dg = cv2.imread(p['source_depth_gt'], -1)
    if Dg.ndim == 3:
        Dg = Dg[:, :, 0]
    Dg = Dg.astype(float) / 1000.0
    m = np.isfinite(Ds) & (Ds > 0) & np.isfinite(Dg) & (Dg > 0) & (Dg < 60.0)  # GT sentinel 65535 ignored
    n = int(m.sum())
    if n == 0:
        return None
    x = Ds[m]; y = Dg[m]
    ratio = x / y
    lr = np.log(ratio)
    A = np.stack([y, np.ones_like(y)], 1)
    (s, b), *_ = np.linalg.lstsq(A, x, rcond=None)
    fit = s * y + b
    row = dict(pair_id=p['pair_id'], scene=p['scene'], cat=cat,
               overlap=float(p.get('overlap', np.nan)),
               ours_RRE=ours.get('RRE'), ours_RTE=ours.get('RTE'), ours_rmse=ours.get('rmse'),
               raw_RRE=ours.get('raw_RRE'), raw_RTE=ours.get('raw_RTE'),
               n=n, valid_frac=float(n / Ds.size),
               ratio_med=float(np.median(ratio)),
               logratio_med=float(np.median(lr)),
               logratio_iqr=float(np.quantile(lr, .75) - np.quantile(lr, .25)),
               mae=float(np.median(np.abs(x - y))),          # MedAE (pixel absolute error median)
               mean_ae=float(np.mean(np.abs(x - y))),
               mae_rel=float(np.median(np.abs(x - y) / np.maximum(y, 1e-9))),
               affine_s=float(s), affine_t=float(b),
               affine_mae=float(np.median(np.abs(fit - y))),  # legacy field: fitted curve deviation from GT
               affine_res_med=float(np.median(np.abs(fit - x))),  # residual of affine fit
               corr=float(np.corrcoef(x, y)[0, 1]),
               da3_med=float(np.median(x)), gt_med=float(np.median(y)))
    return row

def cloud_one(args):
    pid, scene, cat, path = args
    x = np.load(path).astype(float)
    n = len(x)
    bbox = float(np.linalg.norm(x.max(0) - x.min(0))) if n else 0.0
    return dict(pair_id=pid, scene=scene, cat=cat, n=int(n), bbox=bbox,
                density=float(n / max(bbox ** 3, 1e-9)))

if __name__ == '__main__':
    man = json.load(open(ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'))['pairs']
    cmp = {r['pair_id']: r for r in json.load(open(BASE / 'compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json'))['pairs']}
    jobs = []; cloud_jobs = []
    for p in man:
        c = cmp[p['pair_id']]['raw']['RR'], cmp[p['pair_id']]['ours']['RR']
        cat = 'rawonly' if c == (1, 0) else 'both' if c == (1, 1) else 'oursonly' if c == (0, 1) else 'neither'
        o = dict(cmp[p['pair_id']]['ours'])
        o['raw_RRE'] = cmp[p['pair_id']]['raw'].get('RRE')
        o['raw_RTE'] = cmp[p['pair_id']]['raw'].get('RTE')
        jobs.append((p, cat, o))
        cloud_jobs.append((p['pair_id'], p['scene'], cat, p['target_cloud']))
    with mp.Pool(24) as pool:
        rows = [r for r in pool.imap_unordered(one_pair, jobs, chunksize=16) if r]
        crows = pool.map(cloud_one, cloud_jobs, chunksize=16)
    rows.sort(key=lambda r: r['pair_id']); crows.sort(key=lambda r: r['pair_id'])
    json.dump(rows, open(BASE / 'diag_da3_vs_gtdepth_pairs.json', 'w'))
    json.dump(crows, open(BASE / 'cloud_completeness_stats.json', 'w'))
    import numpy as np
    summary = {}
    for cat in ['rawonly', 'both', 'oursonly', 'neither', 'all']:
        sub = rows if cat == 'all' else [r for r in rows if r['cat'] == cat]
        summary[cat] = {k: float(np.median([r[k] for r in sub])) for k in ['ratio_med', 'mae', 'mean_ae', 'mae_rel', 'affine_s', 'affine_res_med', 'corr', 'valid_frac']}
        summary[cat]['n'] = len(sub)
    summary['per_scene_medians'] = {}
    for sc in sorted({r['scene'] for r in rows}):
        sub = [r for r in rows if r['scene'] == sc]
        summary['per_scene_medians'][sc] = {k: float(np.median([r[k] for r in sub])) for k in ['ratio_med', 'mae', 'mae_rel', 'affine_s', 'n']}
        summary['per_scene_medians'][sc]['count'] = len(sub)
    json.dump(summary, open(BASE / 'da3_vs_gtdepth_stats.json', 'w'), indent=1)
    print('saved', len(rows), 'pairs', len(crows), 'cloud rows')
    for k, v in summary.items():
        if k != 'per_scene_medians': print(k, v)
