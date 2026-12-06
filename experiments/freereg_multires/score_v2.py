"""修正版评分：top-1 用真值位姿变换到共同坐标；orig/randres 用各自特征；
union 没有唯一 top-1，标为 N/A。只读保存的边集/位姿/档位选择，不重跑推理。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

if 'wandb' not in sys.modules:
    import types
    import importlib.machinery
    _w = types.ModuleType('wandb')
    for _n in ('init', 'log', 'finish', 'watch', 'config'):
        setattr(_w, _n, lambda *a, **k: None)
    _w.__spec__ = importlib.machinery.ModuleSpec('wandb', None)
    sys.modules['wandb'] = _w

from config import gen_config
from experiments.freereg_anchor import benchmark
from experiments.freereg_da3.pose_fix import valid_pose
from experiments.freereg_multires.pipeline.gen_eval import pipeline_eval
from experiments.freereg_multires.pipeline.gen_match import pipeline_match
from experiments.freereg_multires.multires_feat import extract_frame
from experiments.freereg_multires.multires_match import _features
from experiments.freereg_multires.pilot import (DEPTH, RGB, ZETAS, feature_path, pairs_from_keys,
                                    select_pairs, stage_for)
from utils.r_eval import compute_T_err
from utils.utils import nn_match

ARMS = ['orig', 'fix100', 'fix080', 'fix125', 'multi', 'randres', 'union']
THRESH = {'3dmatch': dict(r=20, t=0.5), 'scannet': dict(r=20, t=0.5),
          'kitti': dict(r=10, t=4.0)}
_NN = nn_match(nn_max_n=500)


def _eval_depths(pair, cfg, s, t):
    suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
    for item, frame, key, label in ((s, pair.query, 'rgb_gtd', '.color.gtd.png'),
                                    (t, pair.target, 'dpt_gtd', '.depth.gtd.png')):
        fn = pair.path(frame, label)
        item[key] = benchmark.read_depth(
            fn if fn.is_file() else pair.path(frame, suffix), cfg.meta.dpt_scale)


def _top1_arm(base, sf, tf, s, t, desc, pick, arm):
    if arm == 'union':
        return None
    tmask = base.match_mask('dpt', t)
    if arm == 'orig':
        sf_m = base.feature_merge_on_kpts(list(sf), s, 'rgb')
        tf_m = base.feature_merge_on_kpts(list(tf), t, 'dpt')
        D = _NN.pdist(sf_m.cuda(), tf_m[tmask].cuda(), dist_type='SquareL2')
        return tmask[D.argmin(1).cpu().numpy()]
    F1, Fs = _features(base, sf, tf, s, t, desc)
    F1m = F1[tmask].cuda()
    if arm == 'randres':
        N = Fs[0].shape[0]
        F0 = torch.stack([Fs[int(pick[i])][i] for i in range(N)], 0).cuda()
        return tmask[_NN.pdist(F0, F1m, dist_type='SquareL2').argmin(1).cpu().numpy()]
    if arm == 'multi':
        D = None
        for k, F0 in enumerate(Fs):
            d = _NN.pdist(F0.cuda(), F1m, dist_type='SquareL2')
            D = d if D is None else torch.minimum(D, d)
        return tmask[D.argmin(1).cpu().numpy()]
    k = {'fix100': 0, 'fix080': 1, 'fix125': 2}[arm]
    return tmask[_NN.pdist(Fs[k].cuda(), F1m, dist_type='SquareL2').argmin(1).cpu().numpy()]


def _rate(sc, s, t, top1, gt, cfg):
    if top1 is None:
        return None, None
    gts, smask = sc.eval_mask('rgb', s)
    gtt, tmask = sc.eval_mask('dpt', t)
    valid = np.where(smask)[0]
    if len(valid) == 0:
        return 0.0, 0
    j = np.asarray(top1, np.int64)[valid]
    pred = gts[valid] @ gt[:3, :3].T + gt[:3, 3]
    ok = np.zeros(len(valid), bool)
    have = tmask[j]
    idx = np.where(have)[0]
    if len(idx):
        dist = np.linalg.norm(pred[idx] - gtt[j[idx]], axis=1)
        ok[idx] = dist < cfg.eval.ir.thres
    return float(ok.mean()), int(ok.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', default='24')
    ap.add_argument('--datasets', nargs='+', default=['3dmatch', 'scannet'])
    ap.add_argument('--saved', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--solver', default='3d3d', choices=['3d3d', 'pnp'])
    ap.add_argument('--desc-cache', type=Path,
                    default=Path(__file__).resolve().parents[2] / 'output/freereg_multires/desc')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    keys24 = []
    if args.split == '24':
        d = json.load(open(root / 'output/freereg_utonia/pilot_24_corrected.json'))
        keys24 = [r['key'] for r in d['rows']]
    rows = []
    for ds in args.datasets:
        cfg = gen_config(str(root / 'config' / (ds + '.yaml')))
        stage = root / stage_for(ds, args.split)
        sc = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
        th = THRESH[ds]
        if args.split == '24':
            pairs = pairs_from_keys(cfg, [k for k in keys24 if k.startswith(ds + '|')])
        else:
            pairs = select_pairs(cfg, args.split)
        for idx, pair in enumerate(pairs):
            fn = args.saved / args.split / f'{ds}-{idx:02d}.npz'
            if not fn.is_file():
                continue
            d = np.load(fn, allow_pickle=True)
            s, t = (torch.load(feature_path(stage, pair, f), map_location='cpu')
                    for f in (pair.query, pair.target))
            _eval_depths(pair, cfg, s, t)
            gt = np.asarray(benchmark.ground_truth(pair, cfg), np.float64)
            base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
            sf, tf = base.feature_pca_and_aggregate(s, t, pair.query, pair.target)
            _, desc = extract_frame(cfg, np.load(s['zoe_fn']), s['rgb_kpts_xyz'],
                                    cache_dir=args.desc_cache, scene=pair.scene.name,
                                    frame=pair.query, zetas=ZETAS)
            pick = d['pick_randres'] if 'pick_randres' in d else None
            row = dict(dataset=ds, idx=idx, pair=list(pair.key))
            for arm in ARMS:
                key = 'kept_orig' if arm == 'orig' else 'kept_' + arm
                if key not in d:
                    continue
                e = d[key].astype(np.int64)
                a, b = sc.eval_pair('rgb', 'dpt', s, t, e)
                if len(a):
                    true = int(np.count_nonzero(
                        np.linalg.norm(a @ gt[:3, :3].T + gt[:3, 3] - b, axis=1)
                        < cfg.eval.ir.thres))
                    ir = true / len(a)
                else:
                    true, ir = 0, 0.0
                top = _top1_arm(base, sf, tf, s, t, desc, pick, arm)
                rate, rate_n = _rate(sc, s, t, top, gt, cfg)
                Ts = d[f'T_{arm}_{args.solver}']
                runs = []
                for T in Ts:
                    if T.shape != (4, 4) or not np.isfinite(T).all() or not valid_pose(T):
                        runs.append(dict(ok=False, rre=float('nan'), rte=float('nan')))
                        continue
                    rre, rte = map(float, compute_T_err(gt, T))
                    runs.append(dict(ok=bool(rre < th['r'] and rte < th['t']),
                                     rre=rre, rte=rte))
                votes = sum(r['ok'] for r in runs)
                uv = np.asarray(s['rgb_kpts_uv'])[e[:, 0]] if len(e) else np.zeros((0, 2))
                W, H = cfg.meta.rgb_size
                cover = (float(np.ptp(uv[:, 0]) * np.ptp(uv[:, 1]) / (W * H))
                         if len(uv) > 1 else 0.0)
                row[arm] = dict(rr=bool(votes >= len(runs) // 2 + 1), votes=votes,
                                top1=(None if rate is None else rate),
                                top1_n=rate_n, ir=float(ir), n_eval=int(len(a)),
                                n_true=true, n_edges=int(len(e)),
                                n_unique=int(len(np.unique(e[:, 1]))) if len(e) else 0,
                                coverage=cover,
                                rre=float(np.nanmedian([r['rre'] for r in runs])),
                                rte=float(np.nanmedian([r['rte'] for r in runs])))
            rows.append(row)
    summary = {}
    for ds in args.datasets:
        sub = [r for r in rows if r['dataset'] == ds]
        if sub:
            summary[ds] = {}
            for arm in ARMS:
                x = [r[arm] for r in sub if arm in r]
                if not x:
                    continue
                tops = [y['top1'] for y in x if y['top1'] is not None]
                summary[ds][arm] = dict(
                    rr=int(sum(y['rr'] for y in x)), n=len(x),
                    top1=(float(np.mean(tops)) if tops else None),
                    n_unique_ratio=float(np.mean([y['n_unique'] / max(y['n_edges'], 1) for y in x])),
                    coverage=float(np.mean([y['coverage'] for y in x])),
                    fmr=float(np.mean([y['ir'] > 0.05 for y in x])),
                    ir=float(np.mean([y['ir'] for y in x])),
                    n_true=int(sum(y['n_true'] for y in x)),
                    n_edges=int(sum(y['n_edges'] for y in x)),
                    rre=float(np.nanmean([y['rre'] for y in x])),
                    rte=float(np.nanmean([y['rte'] for y in x])))
    (args.out / f'metrics_v2_{args.solver}.json').write_text(json.dumps(
        dict(summary=summary, rows=rows), indent=1) + '\n')
    lines = ['# 修正版评分（top-1 用真值位姿；orig/randres 各自特征；union N/A）', '',
             f'split: {args.split}  solver: {args.solver}', '',
             '| 数据 | 臂 | 成功 | top1正确率 | IR | 真对应数 | 边数 | RRE | RTE |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for ds, arms in summary.items():
        for arm, x in arms.items():
            t1 = 'N/A' if x['top1'] is None else '%.4f' % x['top1']
            lines.append('| %s | %s | %d/%d | %s | %.3f | %d | %d | %.2f | %.3f |'
                         % (ds, arm, x['rr'], x['n'], t1, x['ir'], x['n_true'],
                            x['n_edges'], x['rre'], x['rte']))
    (args.out / f'metrics_v2_{args.solver}.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
