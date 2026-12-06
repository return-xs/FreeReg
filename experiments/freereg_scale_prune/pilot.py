"""Paired pilot: original matching+pose vs scale-consistent pruning+original pose.

Inference and scoring are separate processes. Scoring uses dataset depth/pose
only; predictions are saved first and read back.
"""
import argparse
import json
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
MODES = ('original', 'scale_prune')


def metadata(cfg, chosen, out):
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
            scene['frames'][frame] = dict(q_id=frame, rgb_fn=str(p.path(frame, '.color.png')),
                                          dpt_fn=str(dpt), dpt_scale=cfg.meta.dpt_scale,
                                          to_fn=str(feature), zoe_fn=str(zoe))
        scene['pairs'].append(p)
    return metas


def solve(base, s, t, pps, scale=1.0):
    sitem = dict(s) if scale != 1.0 else s
    if scale != 1.0:
        sitem['rgb_kpts_xyz'] = sitem['rgb_kpts_xyz'] * scale
        sitem['dpt_kpts_xyz'] = sitem['dpt_kpts_xyz'] * scale
    if pps.shape[0] < 5:
        from utils.utils import random_se3
        return random_se3()
    _, T = base.processor.run(sitem['rgb_kpts_xyz'], titem_xyz(t, base), pps, base.scaling)
    return T


def titem_xyz(t, base):
    return t['dpt_kpts_xyz'] if base.target_input == 'dpt' else t['rgb_kpts_xyz']


@torch.no_grad()
def infer(args, cfg, pairs, cache):
    from pipeline.gen_match import pipeline_match as Original
    from .gen_match import pipeline_match as Pruned

    args.out.mkdir(parents=True, exist_ok=False)
    if cache is None:
        from .gen_feat import pipeline_feat
        from .gen_zoe import pipeline_zoe

        metas = metadata(cfg, pairs, args.out)
        pipeline_zoe(cfg).run(metas)
        pipeline_feat(cfg).run(metas)

    runners = [Original(cfg, RGB, DEPTH, 'se3', [1, 1]),
               Pruned(cfg, RGB, DEPTH, 'se3', [1, 1], scale_prune=True,
                      prune_tau=args.prune_tau, prune_seed=args.seed)]
    records = []
    for index, pair in enumerate(pairs):
        s, t = (torch.load(feature_path(args.out, cache, pair, frame), map_location='cpu')
                for frame in (pair.query, pair.target))
        for item, frame in ((s, pair.query), (t, pair.target)):
            item['to_fn'] = str(feature_path(args.out, cache, pair, frame))
        torch.manual_seed(args.seed)
        base = runners[0]
        sf, tf = base.feature_pca_and_aggregate(s, t, pair.query, pair.target)
        fused = [base.feature_merge_on_kpts(sf, s, 'rgb'),
                 base.feature_merge_on_kpts(tf, t, 'dpt')]
        timing, stats, solved = {}, {}, []
        for mode, runner in zip(MODES, runners):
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
            fn = prediction_path(args.out, mode, pair)
            fn.parent.mkdir(parents=True, exist_ok=True)
            np.savez(fn, pps=pps, Tpre=transform, source_type='rgb', target_type='dpt')
        records.append(dict(pair=pair.key, seconds=timing, prune=stats, scale=runners[1].last_scale))
        print(pair.key, timing, stats.get('scale_prune'), flush=True)
    manifest = dict(dataset=args.dataset, cache=str(cache) if cache else None,
                    split=args.split, seed=args.seed, prune_tau=args.prune_tau,
                    pairs=[p.key for p in pairs], records=records)
    (args.out / 'run.json').write_text(json.dumps(manifest, indent=2) + '\n')


def score(args, cfg, pairs, cache):
    manifest = json.loads((args.out / 'run.json').read_text())
    if manifest['dataset'] != args.dataset:
        raise ValueError('dataset does not match the inference run')
    cache = Path(manifest['cache']) if manifest['cache'] else None
    pairs = select_pairs(cfg, manifest['split'])
    if [list(p.key) for p in pairs] != manifest['pairs']:
        raise ValueError('inference and scoring pair lists differ')
    evaluator = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
    result = {mode: [] for mode in MODES}
    for pair in pairs:
        s, t = (torch.load(feature_path(args.out, cache, pair, frame), map_location='cpu')
                for frame in (pair.query, pair.target))
        suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
        for item, frame, side, label in ((s, pair.query, 'rgb', '.color.gtd.png'),
                                         (t, pair.target, 'dpt', '.depth.gtd.png')):
            fn = pair.path(frame, label)
            item[side + '_gtd'] = benchmark.read_depth(
                fn if fn.is_file() else pair.path(frame, suffix), cfg.meta.dpt_scale)
        gt = benchmark.ground_truth(pair, cfg)
        for mode in MODES:
            with np.load(prediction_path(args.out, mode, pair), allow_pickle=False) as saved:
                pps, pose = saved['pps'], saved['Tpre']
                if (saved['source_type'].item(), saved['target_type'].item()) != ('rgb', 'dpt'):
                    raise ValueError('unexpected predicted pose direction')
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
    with (args.out / 'metrics.json').open('x') as f:
        json.dump(dict(summary=summary, samples=result, prune=manifest['records']), f,
                  indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['infer', 'score'])
    ap.add_argument('--dataset', required=True, choices=['3dmatch', 'kitti', 'scannet'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cache', type=Path)
    ap.add_argument('--split', choices=['smoke', 'development'], default='smoke')
    ap.add_argument('--prune-tau', type=float, default=0.20)
    ap.add_argument('--seed', type=int, default=2929)
    args = ap.parse_args()
    args.out = args.out.resolve()
    if args.cache:
        args.cache = args.cache.resolve(strict=True)
    cfg = gen_config(str(ROOT / 'config' / (args.dataset + '.yaml')))
    pairs = select_pairs(cfg, args.split)
    (infer if args.command == 'infer' else score)(args, cfg, pairs, args.cache)


if __name__ == '__main__':
    main()
