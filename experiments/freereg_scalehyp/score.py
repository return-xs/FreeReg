"""独立评分进程：只读 pilot 保存的位姿/边集，用数据集真值与评测深度评分。

真值只在本进程读取；pilot 进程没有读真值。指标口径与 pnp_pilot 一致：
室内 RR 20°/0.5 m、KITTI 10°/4 m；IR 用评测深度口径；三库各报成功数、IR、
RRE、RTE、每对互换与耗时。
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
from experiments.freereg_scalehyp.pipeline.gen_eval import pipeline_eval
from experiments.freereg_scalehyp.pilot import (DEPTH, RGB, ROOT, feature_path, select_pairs)
from utils.r_eval import compute_T_err

ARMS = ['orig3d', 'pnp', 'exsim3', 'exsim3_pnp', 'shuffle', 'random']
THRESH = {'3dmatch': dict(r=20, t=0.5), 'scannet': dict(r=20, t=0.5),
          'kitti': dict(r=10, t=4.0)}


def _load_items(pair, stage):
    s, t = (torch.load(feature_path(stage, pair, f), map_location='cpu')
            for f in (pair.query, pair.target))
    return s, t


def _eval_depths(pair, cfg, s, t):
    suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
    for item, frame, key, label in ((s, pair.query, 'rgb_gtd', '.color.gtd.png'),
                                    (t, pair.target, 'dpt_gtd', '.depth.gtd.png')):
        fn = pair.path(frame, label)
        item[key] = benchmark.read_depth(
            fn if fn.is_file() else pair.path(frame, suffix), cfg.meta.dpt_scale)


def _arm_edges(d, arm):
    if arm in ('orig3d', 'pnp'):
        return d['kept'].astype(np.int64)
    if arm == 'shuffle' and 'shuffle_inliers' in d:
        return d['shuffle_inliers'].astype(np.int64)
    if arm == 'random':
        return d['random_inliers'].astype(np.int64) if 'random_inliers' in d else d['kept'].astype(np.int64)
    return d['exsim_inliers'].astype(np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', default='development')
    ap.add_argument('--saved', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stage = ROOT / f'output/freereg_da3/{"dev" if args.split == "development" else "confirmation"}-{ds}'
        sc = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
        th = THRESH[ds]
        for idx, pair in enumerate(select_pairs(cfg, args.split)):
            fn = args.saved / args.split / f'{ds}-{idx:02d}.npz'
            if not fn.is_file():
                continue
            d = np.load(fn, allow_pickle=True)
            s, t = _load_items(pair, stage)
            _eval_depths(pair, cfg, s, t)
            gt = np.asarray(benchmark.ground_truth(pair, cfg), np.float64)
            row = dict(dataset=ds, idx=idx, pair=list(pair.key),
                       n_edges=int(len(d['pps'])), n_kept=int(len(d['kept'])),
                       s0=json.loads(str(d['cand'])).get('s0') if 'cand' in d else None)
            for arm in ARMS:
                edges = _arm_edges(d, arm)
                a, b = sc.eval_pair('rgb', 'dpt', s, t, edges)
                if len(a):
                    pred = a @ gt[:3, :3].T + gt[:3, 3]
                    true = int(np.count_nonzero(
                        np.linalg.norm(pred - b, axis=1) < cfg.eval.ir.thres))
                    ir = true / len(a)
                else:
                    true, ir = 0, 0.0
                Ts = d['T_' + arm]
                runs = []
                for T in Ts:
                    if not valid_pose(T):
                        runs.append(dict(ok=False, rre=float('nan'), rte=float('nan')))
                        continue
                    rre, rte = map(float, compute_T_err(gt, T))
                    runs.append(dict(ok=bool(rre < th['r'] and rte < th['t']),
                                     rre=rre, rte=rte))
                votes = sum(r['ok'] for r in runs)
                row[arm] = dict(
                    votes=votes, repeat=len(runs),
                    rr=bool(votes >= len(runs) // 2 + 1),
                    ir=float(ir), n_eval=int(len(a)), n_true=true,
                    rre=float(np.nanmedian([r['rre'] for r in runs])),
                    rte=float(np.nanmedian([r['rte'] for r in runs])),
                    valid=int(any(np.isfinite(r['rre']) for r in runs)))
            times = json.loads(str(d['times'])) if 'times' in d else {}
            row['times'] = times
            all_rows.append(row)

    summary = {}
    for ds in ('3dmatch', 'kitti', 'scannet'):
        rows = [r for r in all_rows if r['dataset'] == ds]
        if not rows:
            continue
        summary[ds] = {}
        for arm in ARMS:
            sub = [r[arm] for r in rows]
            summary[ds][arm] = dict(
                rr=int(sum(x['rr'] for x in sub)), n=len(sub),
                ir=float(np.mean([x['ir'] for x in sub])),
                rre=float(np.nanmean([x['rre'] for x in sub])),
                rte=float(np.nanmean([x['rte'] for x in sub])),
                valid=int(sum(x['valid'] for x in sub)),
                time=float(np.median([r['times'].get(arm, r['times'].get('select', 0.0))
                                      for r in rows])))
    # 全体与互换
    summary['all'] = {}
    for arm in ARMS:
        sub = [r[arm] for r in all_rows]
        summary['all'][arm] = dict(
            rr=int(sum(x['rr'] for x in sub)), n=len(sub),
            ir=float(np.mean([x['ir'] for x in sub])),
            rre=float(np.nanmean([x['rre'] for x in sub])),
            rte=float(np.nanmean([x['rte'] for x in sub])),
            valid=int(sum(x['valid'] for x in sub)))
    swaps = {}
    for arm in ARMS[1:]:
        swaps[arm] = dict(
            rescued=[list(r['pair']) for r in all_rows
                     if r[arm]['rr'] and not r['orig3d']['rr']],
            lost=[list(r['pair']) for r in all_rows
                  if not r[arm]['rr'] and r['orig3d']['rr']])
    (args.out / 'metrics.json').write_text(json.dumps(
        dict(summary=summary, swaps=swaps, rows=all_rows), indent=1) + '\n')
    lines = ['# Ex-Sim(3)-Reg 迁移小试（独立评分）', '',
             f'split: {args.split}', '',
             '| 数据 | 臂 | 成功 | 内点率 | RRE | RTE | 合法 | 耗时(s) |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for ds in ('3dmatch', 'kitti', 'scannet', 'all'):
        for arm in ARMS:
            if arm not in summary.get(ds, {}):
                continue
            x = summary[ds][arm]
            lines.append('| %s | %s | %d/%d | %.3f | %.2f | %.3f | %d | %.3f |'
                         % (ds, arm, x['rr'], x['n'], x['ir'], x['rre'], x['rte'],
                            x['valid'], x.get('time', 0.0)))
    lines += ['', '## 逐对互换（相对 orig3d）', '']
    for arm, sw in swaps.items():
        lines.append('- %s：救回 %s；弄丢 %s' % (
            arm, ', '.join('/'.join(p) for p in sw['rescued']) or '无',
            ', '.join('/'.join(p) for p in sw['lost']) or '无'))
    (args.out / 'metrics.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
