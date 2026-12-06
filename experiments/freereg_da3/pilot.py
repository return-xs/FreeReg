"""DA3 depth replacement pilot: precompute DA3 depth, extract original features, match/pose.

Inference and scoring are separate processes. The primary arm is the original
FreeReg matcher on DA3 depth; the scale-prune arm is optional and reported
separately. Ground truth is used only by score().
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from config import gen_config
from experiments.freereg_anchor import benchmark
from experiments.freereg_geometry_fusion.pilot import RGB, DEPTH, feature_path, prediction_path, select_pairs
from .gen_eval import pipeline_eval
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
DA3_PY = '/mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python'
MODES = ('da3', 'da3_prune')


def metadata(cfg, chosen, out, strict_target=False):
    metas = {}
    for p in chosen:
        scene = metas.setdefault(p.scene.name, {'frames': {}, 'pairs': []})
        for frame in (p.query, p.target):
            if frame in scene['frames']:
                continue
            dpt = p.path(frame, '.dense.depth.png' if cfg.meta.densify else '.depth.png')
            if not dpt.is_file():
                raise FileNotFoundError(dpt)
            stage = out / p.scene.name
            feature = stage / 'feat' / (frame + '.feat.pth')
            zoe = stage / 'zoe' / (frame + '.depth.gen.npy')
            feature.parent.mkdir(parents=True, exist_ok=True)
            zoe.parent.mkdir(parents=True, exist_ok=True)
            item = dict(q_id=frame, dpt_fn=str(dpt), dpt_scale=cfg.meta.dpt_scale,
                        to_fn=str(feature))
            # Strict I2P: a frame that is only ever a target must not read its RGB.
            scene_queries = {q.query for q in chosen if q.scene == p.scene}
            target_only = strict_target and frame not in scene_queries
            if not target_only:
                item['rgb_fn'] = str(p.path(frame, '.color.png'))
                item['zoe_fn'] = str(zoe)
            scene['frames'][frame] = item
        scene['pairs'].append(p)
    return metas


def build_jobs(metas, cfg):
    jobs = []
    for scene in metas.values():
        for frame in scene['frames'].values():
            if 'zoe_fn' not in frame or Path(frame['zoe_fn']).is_file():
                continue
            jobs.append(dict(rgb=frame['rgb_fn'],
                             intrinsics=np.asarray(cfg.meta.rgb_intrinsic, dtype=float).tolist(),
                             out=frame['zoe_fn']))
    return jobs


def precompute(jobs, work, python, env):
    if not jobs:
        return 0.
    manifest = work / 'da3_jobs.json'
    manifest.write_text(json.dumps(jobs, indent=1) + '\n')
    start = perf_counter()
    subprocess.run([python, str(ROOT / 'experiments' / 'freereg_da3' / 'precompute_da3.py'),
                    '--manifest', str(manifest)], check=True, env=env)
    return perf_counter() - start


@torch.no_grad()
def infer(args, cfg, pairs):
    from pipeline.gen_match import pipeline_match as Original
    from experiments.freereg_scale_prune.gen_match import pipeline_match as Pruned

    out = args.out
    if out.exists() and not args.resume:
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=args.resume)
    metas = metadata(cfg, pairs, out, strict_target=getattr(args, 'strict_target', False))
    jobs = build_jobs(metas, cfg)
    env = dict(os.environ, HF_HOME='/home/data/gt/hf_cache', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES', '1'))
    depth_seconds = precompute(jobs, out, args.da3_python, env)

    from .gen_feat import pipeline_feat
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    start = perf_counter()
    pipeline_feat(cfg).run(metas)
    feature_seconds = perf_counter() - start

    runners = [Original(cfg, RGB, DEPTH, 'se3', [1, 1])]
    modes = ['da3']
    if args.prune:
        runners.append(Pruned(cfg, RGB, DEPTH, 'se3', [1, 1], scale_prune=True,
                              prune_tau=args.prune_tau, prune_seed=args.seed))
        modes.append('da3_prune')
    records = []
    for index, pair in enumerate(pairs):
        s, t = (torch.load(feature_path(out, None, pair, frame), map_location='cpu')
                for frame in (pair.query, pair.target))
        for item, frame in ((s, pair.query), (t, pair.target)):
            item['to_fn'] = str(feature_path(out, None, pair, frame))
        torch.manual_seed(args.seed)
        base = runners[0]
        sf, tf = base.feature_pca_and_aggregate(s, t, pair.query, pair.target)
        fused = [base.feature_merge_on_kpts(sf, s, 'rgb'),
                 base.feature_merge_on_kpts(tf, t, 'dpt')]
        timing, stats, solved = {}, {}, []
        for mode, runner in zip(modes, runners):
            torch.cuda.synchronize()
            start = perf_counter()
            pps = runner.feature_match(s, t, *fused)
            torch.cuda.synchronize()
            timing[mode] = perf_counter() - start
            stats[mode] = getattr(runner, 'prune_stats', None)
            scale = getattr(runner, 'last_scale', 1.0)
            transform = next((pose for old, pose in solved if np.array_equal(pps, old)), None)
            if transform is None:
                np.random.seed(args.seed + index)
                transform = solve(base, s, t, pps, scale)
                solved.append((pps, transform))
            fn = prediction_path(out, mode, pair)
            fn.parent.mkdir(parents=True, exist_ok=True)
            np.savez(fn, pps=pps, Tpre=transform, source_type='rgb', target_type='dpt')
        records.append(dict(pair=pair.key, seconds=timing, prune=stats))
        print(pair.key, timing, flush=True)
    manifest = dict(dataset=args.dataset, split=args.split, seed=args.seed,
                    modes=modes, pairs=[p.key for p in pairs],
                    depth_seconds=depth_seconds, feature_seconds=feature_seconds,
                    da3_jobs=len(jobs), records=records)
    (out / 'run.json').write_text(json.dumps(manifest, indent=2) + '\n')


def solve(base, s, t, pps, scale=1.0):
    if pps.shape[0] < 5:
        from utils.utils import random_se3
        return random_se3()
    sitem = dict(s) if scale != 1.0 else s
    if scale != 1.0:
        sitem['rgb_kpts_xyz'] = sitem['rgb_kpts_xyz'] * scale
    tkpts = t['dpt_kpts_xyz'] if base.target_input == 'dpt' else t['rgb_kpts_xyz']
    skpts = sitem['rgb_kpts_xyz'] if base.source_input == 'rgb' else sitem['dpt_kpts_xyz']
    _, T = base.processor.run(skpts, tkpts, pps, base.scaling)
    return T


def score(args, cfg, pairs):
    out = args.out
    manifest = json.loads((out / 'run.json').read_text())
    if manifest['dataset'] != args.dataset:
        raise ValueError('dataset does not match the inference run')
    all_pairs = {tuple(p.key): p for p in select_pairs(cfg, manifest['split'])}
    pairs = [all_pairs[tuple(k)] for k in manifest['pairs']]
    if [list(p.key) for p in pairs] != manifest['pairs']:
        raise ValueError('inference and scoring pair lists differ')
    modes = manifest['modes']
    evaluator = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
    result = {mode: [] for mode in modes}
    for pair in pairs:
        s, t = (torch.load(feature_path(out, None, pair, frame), map_location='cpu')
                for frame in (pair.query, pair.target))
        suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
        for item, frame, side, label in ((s, pair.query, 'rgb', '.color.gtd.png'),
                                         (t, pair.target, 'dpt', '.depth.gtd.png')):
            fn = pair.path(frame, label)
            item[side + '_gtd'] = benchmark.read_depth(
                fn if fn.is_file() else pair.path(frame, suffix), cfg.meta.dpt_scale)
        gt = benchmark.ground_truth(pair, cfg)
        for mode in modes:
            with np.load(prediction_path(out, mode, pair), allow_pickle=False) as saved:
                pps, pose = saved['pps'], saved['Tpre']
            if pps.ndim != 2 or pps.shape[1] != 2 or not np.issubdtype(pps.dtype, np.integer):
                raise ValueError('unexpected match array shape')
            for i, size in enumerate((len(s['rgb_kpts_uv']), len(t['dpt_kpts_uv']))):
                if np.any((pps[:, i] < 0) | (pps[:, i] >= size)) or len(np.unique(pps[:, i])) != len(pps):
                    raise ValueError('invalid saved correspondence')
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError('invalid saved transform')
            a, b = evaluator.eval_pair('rgb', 'dpt', s, t, pps)
            distances = np.linalg.norm(a @ gt[:3, :3].T + gt[:3, 3] - b, axis=1)
            true = int(np.count_nonzero(distances < cfg.eval.ir.thres))
            ir = true / len(a) if len(a) else 0.
            rre, rte = map(float, compute_T_err(gt, pose))
            result[mode].append(dict(pair=pair.key, matches=len(pps), evaluable=len(a), correct=true,
                                     ir=ir, fmr=ir > 0.05,
                                     rr=rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres,
                                     rre_deg=rre, rte_m=rte))
        print(pair.key, flush=True)
    summary = {mode: dict(benchmark.aggregate(rows),
                          correct=sum(r['correct'] for r in rows),
                          matches=sum(r['matches'] for r in rows)) for mode, rows in result.items()}
    with (out / 'metrics.json').open('x') as f:
        json.dump(dict(summary=summary, samples=result, timing=dict(
            depth_seconds=manifest['depth_seconds'], feature_seconds=manifest['feature_seconds'],
            da3_jobs=manifest['da3_jobs'])), f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['infer', 'score'])
    ap.add_argument('--dataset', required=True, choices=['3dmatch', 'kitti', 'scannet', 'kitti_odom00', 'kitti_odom05', 'kitti_odom07'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--split', choices=['smoke', 'development', 'confirmation', 'novel',
                                        'tune', 'holdout', 'full'], default='smoke')
    ap.add_argument('--limit-pairs', type=int, default=0,
                    help='sanity: only the first N pairs of the split')
    ap.add_argument('--seed', type=int, default=2929)
    ap.add_argument('--strict-target', action='store_true',
                    help='do not read RGB of frames that are only ever targets')
    ap.add_argument('--resume', action='store_true', help='reuse an existing out dir, skip finished frames')
    ap.add_argument('--prune', action='store_true')
    ap.add_argument('--prune-tau', type=float, default=0.20)
    ap.add_argument('--da3-python', default=DA3_PY)
    args = ap.parse_args()
    args.out = args.out.resolve()
    cfg = gen_config(str(ROOT / 'config' / (args.dataset + '.yaml')))
    pairs = select_pairs(cfg, args.split)
    if getattr(args, 'limit_pairs', 0):
        pairs = pairs[:args.limit_pairs]
    (infer if args.command == 'infer' else score)(args, cfg, pairs)


if __name__ == '__main__':
    main()
