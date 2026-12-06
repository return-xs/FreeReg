"""多分辨率小试的独立评分：只读 pilot 保存的边集、top-1 索引与位姿。

主指标（困难集）：固定有效源点集合上，top-1 目标为正确对应的逐帧比例。
辅助：IR、IN、FMR、唯一目标率、空间覆盖、RR、RRE、RTE。
真值只在评分进程读取；空集合显式记 0，不借用原 ``ir_cal`` 的零距离回退。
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
from experiments.freereg_multires.pilot import (DEPTH, RGB, feature_path, pairs_from_keys,
                                    select_pairs, stage_for)
from utils.r_eval import compute_T_err

ARMS = ['orig', 'fix100', 'fix080', 'fix125', 'multi', 'randres', 'union']
THRESH = {'3dmatch': dict(r=20, t=0.5), 'scannet': dict(r=20, t=0.5),
          'kitti': dict(r=10, t=4.0)}


def _edges(d, arm):
    return d[('kept_orig' if arm == 'orig' else 'kept_' + arm)].astype(np.int64)


def _eval_depths(pair, cfg, s, t):
    suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
    for item, frame, key, label in ((s, pair.query, 'rgb_gtd', '.color.gtd.png'),
                                    (t, pair.target, 'dpt_gtd', '.depth.gtd.png')):
        fn = pair.path(frame, label)
        item[key] = benchmark.read_depth(
            fn if fn.is_file() else pair.path(frame, suffix), cfg.meta.dpt_scale)


def _top1_rate(sc, s, t, top1, cfg):
    """固定有效源点集合上，top-1 目标为正确对应的比例。"""
    gts, smask = sc.eval_mask('rgb', s)
    gtt, tmask = sc.eval_mask('dpt', t)
    valid = np.where(smask)[0]
    if len(valid) == 0:
        return 0.0, 0
    j = np.asarray(top1, np.int64)[valid]
    ok = np.zeros(len(valid), bool)
    have = tmask[j]
    idx = np.where(have)[0]
    if len(idx):
        dist = np.linalg.norm(gts[valid[idx]] - gtt[j[idx]], axis=1)
        ok[idx] = dist < cfg.eval.ir.thres
    return float(ok.mean()), int(ok.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', default='24')
    ap.add_argument('--datasets', nargs='+', default=['3dmatch', 'scannet'])
    ap.add_argument('--saved', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--solver', default='3d3d', choices=['3d3d', 'pnp'])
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
            row = dict(dataset=ds, idx=idx, pair=list(pair.key), missing=False)
            if not fn.is_file():
                row['missing'] = True
                for arm in ARMS:
                    row[arm] = dict(rr=False, votes=0, top1=0.0, top1_n=0,
                                    ir=0.0, n_eval=0, n_true=0, n_edges=0,
                                    n_unique=0, coverage=0.0, rre=float('nan'),
                                    rte=float('nan'))
                rows.append(row)
                continue
            d = np.load(fn, allow_pickle=True)
            s, t = (torch.load(feature_path(stage, pair, f), map_location='cpu')
                    for f in (pair.query, pair.target))
            _eval_depths(pair, cfg, s, t)
            gt = np.asarray(benchmark.ground_truth(pair, cfg), np.float64)
            row.update(n_edges=int(len(d['pps'])), n_keypoints=int(d['n_keypoints'][0]))
            for arm in ARMS:
                if ('kept_orig' if arm == 'orig' else 'kept_' + arm) not in d:
                    continue
                e = _edges(d, arm)
                a, b = sc.eval_pair('rgb', 'dpt', s, t, e)
                if len(a):
                    pred = a @ gt[:3, :3].T + gt[:3, 3]
                    true = int(np.count_nonzero(
                        np.linalg.norm(pred - b, axis=1) < cfg.eval.ir.thres))
                    ir = true / len(a)
                else:
                    true, ir = 0, 0.0
                uv = np.asarray(s['rgb_kpts_uv'])[e[:, 0]] if len(e) else np.zeros((0, 2))
                W, H = cfg.meta.rgb_size
                cover = (float(np.ptp(uv[:, 0]) * np.ptp(uv[:, 1]) / (W * H))
                         if len(uv) > 1 else 0.0)
                top1_key = {'orig': 'top1_k0', 'fix100': 'top1_k0',
                            'fix080': 'top1_k1', 'fix125': 'top1_k2',
                            'multi': 'top1_min', 'randres': 'top1_min',
                            'union': 'top1_min'}[arm]
                tr, trn = _top1_rate(sc, s, t, d[top1_key], cfg)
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
                row[arm] = dict(
                    rr=bool(votes >= len(runs) // 2 + 1), votes=votes,
                    top1=tr, top1_n=trn, ir=float(ir), n_eval=int(len(a)),
                    n_true=true, n_edges=int(len(e)),
                    n_unique=int(len(np.unique(e[:, 1]))) if len(e) else 0,
                    coverage=cover,
                    rre=float(np.nanmedian([r['rre'] for r in runs])),
                    rte=float(np.nanmedian([r['rte'] for r in runs])))
            rows.append(row)

    summary = {}
    for ds in args.datasets:
        sub = [r for r in rows if r['dataset'] == ds]
        if not sub:
            continue
        summary[ds] = {}
        for arm in ARMS:
            x = [r[arm] for r in sub if arm in r]
            if not x:
                continue
            summary[ds][arm] = dict(
                rr=int(sum(y['rr'] for y in x)), n=len(x),
                top1=float(np.mean([y['top1'] for y in x])),
                fmr=float(np.mean([y['ir'] > 0.05 for y in x])),
                ir=float(np.mean([y['ir'] for y in x])),
                n_true=int(sum(y['n_true'] for y in x)),
                n_edges=int(sum(y['n_edges'] for y in x)),
                n_unique_ratio=float(np.mean([y['n_unique'] / max(y['n_edges'], 1) for y in x])),
                coverage=float(np.mean([y['coverage'] for y in x])),
                rre=float(np.nanmean([y['rre'] for y in x])),
                rte=float(np.nanmean([y['rte'] for y in x])))
    (args.out / f'metrics_{args.solver}.json').write_text(json.dumps(
        dict(summary=summary, rows=rows), indent=1) + '\n')
    lines = ['# 多分辨率源侧几何描述子（独立评分）', '',
             f'split: {args.split}  solver: {args.solver}', '',
             '| 数据 | 臂 | 成功 | top1正确率 | FMR | IR | 真对应数 | 边数 | 唯一率 | 覆盖 | RRE | RTE |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for ds, arms in summary.items():
        for arm, x in arms.items():
            lines.append('| %s | %s | %d/%d | %.3f | %.3f | %.3f | %d | %d | %.3f | %.3f | %.2f | %.3f |'
                         % (ds, arm, x['rr'], x['n'], x['top1'], x['fmr'], x['ir'],
                            x['n_true'], x['n_edges'], x['n_unique_ratio'],
                            x['coverage'], x['rre'], x['rte']))
    (args.out / f'metrics_{args.solver}.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
