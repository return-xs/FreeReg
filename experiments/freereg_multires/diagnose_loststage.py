"""逐阶段诊断：正确目标在池/排名/互选/剪枝的哪一步消失。

真值只用于给每个源点标“哪些目标算正确”；不进入匹配、互选或求解。
只读缓存特征与评测深度，不训练、不改默认。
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
from experiments.freereg_multires.pipeline.gen_eval import pipeline_eval
from experiments.freereg_multires.pipeline.gen_match import pipeline_match
from experiments.freereg_multires.multires_feat import extract_frame
from experiments.freereg_multires.multires_match import _features
from experiments.freereg_multires.pilot import (DEPTH, RGB, ZETAS, feature_path, pairs_from_keys,
                                    select_pairs, stage_for)
from experiments.freereg_multires.scale_prune_ref import prune_edges
from utils.utils import nn_match

_NN = nn_match(nn_max_n=500)
TAU = 0.3


def _eval_depths(pair, cfg, s, t):
    suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
    for item, frame, key, label in ((s, pair.query, 'rgb_gtd', '.color.gtd.png'),
                                    (t, pair.target, 'dpt_gtd', '.depth.gtd.png')):
        fn = pair.path(frame, label)
        item[key] = benchmark.read_depth(
            fn if fn.is_file() else pair.path(frame, suffix), cfg.meta.dpt_scale)


def _dist_orig(base, sf, tf, s, t):
    sf_m = base.feature_merge_on_kpts(list(sf), s, 'rgb')
    tf_m = base.feature_merge_on_kpts(list(tf), t, 'dpt')
    tmask = base.match_mask('dpt', t)
    return _NN.pdist(sf_m.cuda(), tf_m[tmask].cuda(), dist_type='SquareL2').cpu().numpy(), tmask


def _dist_multi(base, sf, tf, s, t, desc):
    F1, Fs = _features(base, sf, tf, s, t, desc)
    tmask = base.match_mask('dpt', t)
    F1m = F1[tmask].cuda()
    D = None
    for F0 in Fs:
        d = _NN.pdist(F0.cuda(), F1m, dist_type='SquareL2')
        D = d if D is None else torch.minimum(D, d)
    return D.cpu().numpy(), tmask


def _stage_flags(D, corr, tmask, src_xyz, tgt_xyz):
    """对每个源点返回池/排名/互选/剪枝标记。D 已在 tmask 列上。"""
    N, M = D.shape
    corr_v = corr[:, tmask]
    if M == 0:
        z = np.zeros(N, bool)
        return dict(has=z, ncorr=np.zeros(N, np.int32), rank=np.full(N, -1, np.int32),
                    top1c=z, mutualc=z, prunec=z, near_m=z, near_k=z,
                    fwd=np.full(N, -1, np.int32), pps=np.zeros((0, 2), np.int32),
                    kept=np.zeros((0, 2), np.int32), n_mutual=0, n_kept=0)
    fwd = D.argmin(1)
    rev = D.argmin(0)
    mutual = rev[fwd] == np.arange(N)
    # 互选边 -> 原边集，供 τ=0.3 剪枝
    pps = np.array([[i, int(tmask[fwd[i]])]
                    for i in range(N) if mutual[i]], dtype=np.int32).reshape(-1, 2)
    kept, _, _ = prune_edges(pps, src_xyz, tgt_xyz, tau=TAU, seed=0)
    kept_set = set(map(tuple, kept.tolist())) if len(kept) else set()

    has = np.zeros(N, bool)
    ncorr = np.zeros(N, np.int32)
    rank = np.full(N, -1, np.int32)
    top1c = np.zeros(N, bool)
    mutualc = np.zeros(N, bool)
    prunec = np.zeros(N, bool)
    near_m = np.zeros(N, bool)
    near_k = np.zeros(N, bool)
    for i in range(N):
        c = corr_v[i]
        n = int(c.sum())
        ncorr[i] = n
        if n == 0:
            continue
        has[i] = True
        d = D[i]
        jstar = int(np.flatnonzero(c)[np.argmin(d[c])])
        dstar = d[jstar]
        rank[i] = 1 + int((d < dstar).sum())
        top1 = int(fwd[i])
        top1c[i] = bool(c[top1])
        mutualc[i] = bool(mutual[i] and c[top1])
        if mutual[i] and c[top1]:
            prunec[i] = (i, int(tmask[top1])) in kept_set
        near_m[i] = bool(mutual[i] and top1 == jstar)
        near_k[i] = (i, int(tmask[jstar])) in kept_set
    return dict(has=has, ncorr=ncorr, rank=rank, top1c=top1c,
                mutualc=mutualc, prunec=prunec, near_m=near_m, near_k=near_k,
                fwd=tmask[fwd].astype(np.int32), pps=pps, kept=kept,
                n_mutual=len(pps), n_kept=len(kept))


def _rates(f, valid):
    v = valid
    out = dict(n_valid=int(len(v)))
    if len(v) == 0:
        return out
    has = f['has'][v]
    out.update(
        pool=float(has.mean()), n_pool=int(has.sum()),
        top1=float(f['top1c'][v].mean()), n_top1=int(f['top1c'][v].sum()),
        mutual=float(f['mutualc'][v].mean()), n_mutual_correct=int(f['mutualc'][v].sum()),
        prune=float(f['prunec'][v].mean()), n_prune_correct=int(f['prunec'][v].sum()),
        near_mutual=float(f['near_m'][v].mean()),
        near_kept=float(f['near_k'][v].mean()),
        n_correct_mean=float(f['ncorr'][v].mean()),
        n_correct_sum=int(f['ncorr'][v].sum()))
    r = f['rank'][v]
    h = int(has.sum())
    for k in (1, 5, 10, 16):
        out['rank%d' % k] = float(((r > 0) & (r <= k)).mean())
        out['n_rank%d' % k] = int(((r > 0) & (r <= k)).sum())
        out['rank%d_cond' % k] = (float((r[r > 0] <= k).mean()) if h else None)
    return out


def run_pair(cfg, stage, pair, arm, desc_cache):
    s, t = (torch.load(feature_path(stage, pair, f), map_location='cpu')
            for f in (pair.query, pair.target))
    for item, frame in ((s, pair.query), (t, pair.target)):
        item['to_fn'] = str(feature_path(stage, pair, frame))
    _eval_depths(pair, cfg, s, t)
    gt = np.asarray(benchmark.ground_truth(pair, cfg), np.float64)
    base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    sc = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
    sf, tf = base.feature_pca_and_aggregate(s, t, pair.query, pair.target)

    gts, smask = sc.eval_mask('rgb', s)
    gtt, tmask_eval = sc.eval_mask('dpt', t)
    pred = gts @ gt[:3, :3].T + gt[:3, 3]
    dist3 = np.linalg.norm(pred[:, None, :] - gtt[None, :, :], axis=-1)
    # 正确标签要求目标评测深度有效；目标池用管线自己的 match_mask
    corr = (dist3 < cfg.eval.ir.thres) & tmask_eval[None, :]

    if arm == 'orig':
        D, tmask = _dist_orig(base, sf, tf, s, t)
    else:
        _, desc = extract_frame(cfg, np.load(s['zoe_fn']), s['rgb_kpts_xyz'],
                                cache_dir=desc_cache, scene=pair.scene.name,
                                frame=pair.query, zetas=ZETAS)
        D, tmask = _dist_multi(base, sf, tf, s, t, desc)
    f = _stage_flags(D, corr, tmask, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'])
    valid = np.where(smask)[0]
    return f, valid, dict(pair=list(pair.key), arm=arm)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', default='24', choices=['24', 'development', 'confirmation'])
    ap.add_argument('--datasets', nargs='+', default=['3dmatch', 'scannet'])
    ap.add_argument('--arms', nargs='+', default=['orig', 'multi'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--desc-cache', type=Path,
                    default=Path(__file__).resolve().parents[2] / 'output/freereg_multires/desc')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    keys24 = []
    if args.split == '24':
        d = json.load(open(root / 'output/freereg_utonia/pilot_24_corrected.json'))
        keys24 = [r['key'] for r in d['rows']]
    summary = {}
    rows = []
    for ds in args.datasets:
        cfg = gen_config(str(root / 'config' / (ds + '.yaml')))
        stage = root / stage_for(ds, args.split)
        pairs = (pairs_from_keys(cfg, [k for k in keys24 if k.startswith(ds + '|')])
                 if args.split == '24' else select_pairs(cfg, args.split))
        for idx, pair in enumerate(pairs):
            for arm in args.arms:
                f, valid, meta = run_pair(cfg, stage, pair, arm, args.desc_cache)
                rate = _rates(f, valid)
                rows.append(dict(meta, dataset=ds, idx=idx, **rate))
                save = args.out / f'{arm}_{ds}-{idx:02d}.npz'
                np.savez_compressed(save, valid=valid,
                                    **{k: v for k, v in f.items()})
                print('%-6s %-8s %-38s pool %.3f top1 %.3f mutual %.3f prune %.3f'
                      % (arm, ds, '/'.join(pair.key[1:]), rate.get('pool', 0),
                         rate.get('top1', 0), rate.get('mutual', 0),
                         rate.get('prune', 0)), flush=True)
    for ds in args.datasets:
        summary[ds] = {}
        for arm in args.arms:
            x = [r for r in rows if r['dataset'] == ds and r['arm'] == arm]
            if not x:
                continue
            summary[ds][arm] = {k: float(np.mean([r[k] for r in x]))
                                for k in ('pool', 'top1', 'mutual', 'prune',
                                          'near_mutual', 'near_kept',
                                          'rank1', 'rank5', 'rank10', 'rank16')
                                if k in x[0]}
            for k in ('rank1_cond', 'rank5_cond', 'rank10_cond', 'rank16_cond'):
                vals = [r[k] for r in x if r.get(k) is not None]
                summary[ds][arm][k] = float(np.mean(vals)) if vals else None
            nv = int(sum(r['n_valid'] for r in x))
            summary[ds][arm]['n_valid'] = nv
            summary[ds][arm]['n_pairs'] = len(x)
            for k in ('n_pool', 'n_top1', 'n_mutual_correct', 'n_prune_correct',
                      'n_rank1', 'n_rank5', 'n_rank10', 'n_rank16', 'n_correct_sum'):
                summary[ds][arm][k] = int(sum(r[k] for r in x))
            # 微平均：总正确点数 / 总有效点数
            for src, dst in (('n_pool', 'pool'), ('n_top1', 'top1'),
                             ('n_mutual_correct', 'mutual'),
                             ('n_prune_correct', 'prune')):
                summary[ds][arm][dst + '_micro'] = (summary[ds][arm][src] / nv) if nv else 0.0
    (args.out / 'summary.json').write_text(json.dumps(
        dict(summary=summary, rows=rows), indent=1) + '\n')
    lines = ['# 逐阶段诊断：真对应在哪一步消失', '',
             f'split: {args.split}', '',
             '宏平均 = 先按帧对求比例再平均；微平均 = 总正确点数 / 总有效点数。',
             '',
             '| 数据 | 臂 | 有效源点 | 池(宏) | 池(微) | top1(宏) | top1(微) | 互选(宏) | 剪枝(宏) | rank≤1 | rank≤5 | rank≤10 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for ds, arms in summary.items():
        for arm, x in arms.items():
            lines.append('| %s | %s | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |'
                         % (ds, arm, x['n_valid'], x['pool'], x['pool_micro'],
                            x['top1'], x['top1_micro'], x['mutual'], x['prune'],
                            x['rank1'], x['rank5'], x['rank10']))
    (args.out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
