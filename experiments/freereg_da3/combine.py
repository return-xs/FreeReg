"""Replay combination arms on saved DA3 features and score independently.

Arms share the same DA3 features, keypoints and original matcher; only the
post-matching handling differs:
  da3          original matches + original pose
  prune_scale  scale-consistent subset (tau 0.2), source rescaled
  prune_only   scale-consistent subset (tau 0.2), no rescale
  prune03      scale-consistent subset (tau 0.3), no rescale
  union        fit on [kept, all edges] (kept duplicated), evaluate on all edges
No training; ground truth is used only by score().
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
from experiments.freereg_scale_prune.scale_prune import prune_edges
from .gen_eval import pipeline_eval
from .pose_fix import enable as enable_pose_fix, valid_pose
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
MODES = ('da3', 'prune_scale', 'prune_only', 'prune03', 'union')


def fresh_matcher(cfg):
    from pipeline.gen_match import pipeline_match
    return pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])


def solve(cfg, s, t, pps, scale=1.0):
    if len(pps) < 5:
        from utils.utils import random_se3
        return random_se3()
    base = fresh_matcher(cfg)
    q = s['rgb_kpts_xyz'] * scale if scale != 1.0 else s['rgb_kpts_xyz']
    _, T = base.processor.run(q, t['dpt_kpts_xyz'], np.ascontiguousarray(pps, dtype=np.int32),
                              base.scaling)
    if not valid_pose(T):
        raise RuntimeError('solver returned an improper or non-rigid pose')
    return T


def infer(args, cfg, pairs):
    from pipeline.gen_match import pipeline_match
    enable_pose_fix()
    out = args.out
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    records = []
    for index, pair in enumerate(pairs):
        s, t = (torch.load(feature_path(out, args.cache, pair, frame), map_location='cpu')
                for frame in (pair.query, pair.target))
        for item, frame in ((s, pair.query), (t, pair.target)):
            item['to_fn'] = str(feature_path(out, args.cache, pair, frame))
        torch.manual_seed(args.seed)
        sf, tf = base.feature_pca_and_aggregate(s, t, pair.query, pair.target)
        fused = [base.feature_merge_on_kpts(sf, s, 'rgb'),
                 base.feature_merge_on_kpts(tf, t, 'dpt')]
        t0 = perf_counter()
        pps0 = base.feature_match(s, t, *fused)
        match_seconds = perf_counter() - t0
        t0 = perf_counter()
        kept, scale, stats = prune_edges(pps0, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                                         tau=0.2, seed=args.seed)
        prune_seconds = perf_counter() - t0
        t0 = perf_counter()
        kept3, scale3, stats3 = prune_edges(pps0, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                                            tau=0.3, seed=args.seed)
        prune3_seconds = perf_counter() - t0
        arms = {
            'da3': (pps0, 1.0, pps0),
            'prune_scale': (kept, scale, kept),
            'prune_only': (kept, 1.0, kept),
            'prune03': (kept3, 1.0, kept3),
            'union': (np.concatenate([kept, pps0]), 1.0, pps0),
        }
        solve_seconds = {}
        for mode in MODES:
            pps_fit, scl, pps_eval = arms[mode]
            np.random.seed(args.seed + index)
            t0 = perf_counter()
            T = solve(cfg, s, t, pps_fit, scl)
            solve_seconds[mode] = perf_counter() - t0
            fn = prediction_path(out, mode, pair)
            fn.parent.mkdir(parents=True, exist_ok=True)
            np.savez(fn, pps=pps_eval, Tpre=T, source_type='rgb', target_type='dpt')
        records.append(dict(pair=pair.key, kept=len(kept), kept03=len(kept3),
                            scale=scale, scale03=scale3, n=len(pps0),
                            seconds=dict(match=match_seconds, prune=prune_seconds,
                                         prune03=prune3_seconds, solve=solve_seconds)))
        print(pair.key, records[-1], flush=True)
    (out / 'run.json').write_text(json.dumps(dict(
        dataset=args.dataset, split=args.split, cache=str(args.cache),
        seed=args.seed, modes=list(MODES), pairs=[p.key for p in pairs],
        records=records), indent=2) + '\n')


def score(args, cfg, pairs):
    out = args.out
    manifest = json.loads((out / 'run.json').read_text())
    if manifest['dataset'] != args.dataset:
        raise ValueError('dataset mismatch')
    cache = Path(manifest['cache'])
    pairs = select_pairs(cfg, manifest['split'])
    if [list(p.key) for p in pairs] != manifest['pairs']:
        raise ValueError('pair list mismatch')
    evaluator = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
    result = {mode: [] for mode in manifest['modes']}
    for pair in pairs:
        s, t = (torch.load(feature_path(out, cache, pair, frame), map_location='cpu')
                for frame in (pair.query, pair.target))
        suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
        for item, frame, side, label in ((s, pair.query, 'rgb', '.color.gtd.png'),
                                         (t, pair.target, 'dpt', '.depth.gtd.png')):
            fn = pair.path(frame, label)
            item[side + '_gtd'] = benchmark.read_depth(
                fn if fn.is_file() else pair.path(frame, suffix), cfg.meta.dpt_scale)
        gt = benchmark.ground_truth(pair, cfg)
        for mode in manifest['modes']:
            with np.load(prediction_path(out, mode, pair), allow_pickle=False) as saved:
                pps, pose = saved['pps'], saved['Tpre']
            ok_pose = valid_pose(pose)
            a, b = evaluator.eval_pair('rgb', 'dpt', s, t, pps)
            true = int(np.count_nonzero(
                np.linalg.norm(a @ gt[:3, :3].T + gt[:3, 3] - b, axis=1) < cfg.eval.ir.thres))
            ir = true / len(a) if len(a) else 0.
            rre, rte = map(float, compute_T_err(gt, pose))
            result[mode].append(dict(pair=pair.key, matches=len(pps), evaluable=len(a),
                                     correct=true, ir=ir, fmr=ir > 0.05,
                                     valid_pose=bool(ok_pose), invalid_pose=not bool(ok_pose),
                                     rr=bool(ok_pose and rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                                     rre_deg=rre, rte_m=rte))
    summary = {m: dict(benchmark.aggregate(rows), correct=sum(r['correct'] for r in rows),
                       matches=sum(r['matches'] for r in rows)) for m, rows in result.items()}
    with (out / 'metrics.json').open('x') as f:
        json.dump(dict(summary=summary, samples=result, records=manifest['records']), f,
                  indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['infer', 'score'])
    ap.add_argument('--dataset', required=True, choices=['3dmatch', 'kitti', 'scannet'])
    ap.add_argument('--cache', type=Path, required=True,
                    help='DA3 feature run directory, e.g. output/freereg_da3/dev-scannet')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--split', choices=['smoke', 'development', 'confirmation'], default='development')
    ap.add_argument('--seed', type=int, default=2929)
    args = ap.parse_args()
    args.cache = args.cache.resolve(strict=True)
    args.out = args.out.resolve()
    cfg = gen_config(str(ROOT / 'config' / (args.dataset + '.yaml')))
    pairs = select_pairs(cfg, args.split)
    (infer if args.command == 'infer' else score)(args, cfg, pairs)


if __name__ == '__main__':
    main()
