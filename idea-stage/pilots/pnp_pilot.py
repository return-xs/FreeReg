"""Fixed-edge 2D-3D PnP vs 3D-3D pose solve on the accepted prune03 matches.

Both arms use exactly the same pruned correspondence set; only the pose solver
differs. The pilot reports IR (must be identical by construction), RR via 3
repeated runs, RRE/RTE and per-pair success swaps.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from freereg_anchor import benchmark
from freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from freereg_geometry_fusion.pilot import RGB, DEPTH, feature_path, select_pairs
from freereg_pnp.pnp_solve import solve_pnp
from freereg_scale_prune.scale_prune import prune_edges
from pipeline.gen_eval import pipeline_eval
from pipeline.gen_match import pipeline_match
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
STAGES = {
    ('3dmatch', 'development'): 'output/freereg_da3/dev-3dmatch',
    ('kitti', 'development'): 'output/freereg_da3/dev-kitti',
    ('scannet', 'development'): 'output/freereg_da3/dev-scannet',
    ('3dmatch', 'confirmation'): 'output/freereg_da3/confirmation-3dmatch',
    ('kitti', 'confirmation'): 'output/freereg_da3/confirmation-kitti',
    ('scannet', 'confirmation'): 'output/freereg_da3/confirmation-scannet',
}
REPEATS = 3


def solve_3d3d(cfg, s, t, pps, seed):
    base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    np.random.seed(seed)
    _, T = base.processor.run(s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                              np.ascontiguousarray(pps, dtype=np.int32), base.scaling)
    return T


def run_arm(cfg, s, t, pps, gt, arm, repeats=REPEATS, thresh=20.0, Ts=None):
    runs = []
    times = []
    for seed in range(repeats):
        t0 = time.perf_counter()
        if arm == '3d3d':
            T = solve_3d3d(cfg, s, t, pps, seed)
            info = dict(inliers=int(len(pps)))
        else:
            T, info = solve_pnp(pps, s, t, cfg, seed=seed, thresh=thresh)
        times.append(time.perf_counter() - t0)
        if Ts is not None:
            Ts.append(T if (T is not None and valid_pose(T)) else None)
        if T is None or not valid_pose(T):
            runs.append(dict(ok=False, valid=False, rre=float('nan'), rte=float('nan')))
            continue
        rre, rte = map(float, compute_T_err(gt, T))
        runs.append(dict(ok=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                         valid=True, rre=rre, rte=rte, inliers=info.get('inliers')))
    return dict(runs=runs, votes=sum(r['ok'] for r in runs),
                rr=sum(r['ok'] for r in runs) >= (repeats // 2 + 1),
                rre=float(np.nanmedian([r['rre'] for r in runs])),
                rte=float(np.nanmedian([r['rte'] for r in runs])),
                valid=any(r['valid'] for r in runs),
                time=float(np.median(times)))


def stack_Ts(Ts):
    out = np.full((len(Ts), 4, 4), np.nan)
    for i, T in enumerate(Ts):
        if T is not None:
            out[i] = T
    return out


def run_pair(cfg, stage, pair, sc, repeats, thresh, save_path=None):
    s, t = (torch.load(feature_path(stage, None, pair, f), map_location='cpu')
            for f in (pair.query, pair.target))
    for item, frame in ((s, pair.query), (t, pair.target)):
        item['to_fn'] = str(feature_path(stage, None, pair, frame))
    suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
    for item, frame, side, label in ((s, pair.query, 'rgb', '.color.gtd.png'),
                                     (t, pair.target, 'dpt', '.depth.gtd.png')):
        fn = pair.path(frame, label)
        item[side + '_gtd'] = benchmark.read_depth(
            fn if fn.is_file() else pair.path(frame, suffix), cfg.meta.dpt_scale)
    base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    sf, tf = base.feature_pca_and_aggregate(s, t, pair.query, pair.target)
    fused = [base.feature_merge_on_kpts(sf, s, 'rgb'),
             base.feature_merge_on_kpts(tf, t, 'dpt')]
    pps = base.feature_match(s, t, *fused)
    kept, scale, stats = prune_edges(pps, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                                     tau=0.3, seed=2929)
    gt = benchmark.ground_truth(pair, cfg)
    a, b = sc.eval_pair('rgb', 'dpt', s, t, kept)
    true = int(np.count_nonzero(
        np.linalg.norm(a @ gt[:3, :3].T + gt[:3, 3] - b, axis=1) < cfg.eval.ir.thres))
    Ts3, Tsp = [], []
    arms = dict(three=run_arm(cfg, s, t, kept, gt, '3d3d', repeats, Ts=Ts3),
                pnp=run_arm(cfg, s, t, kept, gt, 'pnp', repeats, thresh, Ts=Tsp))
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_path, kept=kept, T_three=stack_Ts(Ts3),
                            T_pnp=stack_Ts(Tsp), pair=np.array(pair.key, dtype='<U128'),
                            thresh=np.array([thresh]), repeats=np.array([repeats]),
                            ir=np.array([true / len(a) if len(a) else 0.0]),
                            eval_matches=np.array([len(a)]))
    return dict(pair=pair.key, kept=int(len(kept)), total=int(len(pps)),
                true=true, eval_matches=int(len(a)),
                ir=true / len(a) if len(a) else 0.0, arms=arms)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['development', 'confirmation'], default='development')
    ap.add_argument('--repeats', type=int, default=REPEATS)
    ap.add_argument('--thresh', type=float, default=20.0)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--save-dir', type=Path, default=None,
                    help='save per-pair kept edges and pose matrices for independent scoring')
    args = ap.parse_args()
    enable_pose_fix()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = {}
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stage = ROOT / STAGES[(ds, args.split)]
        sc = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
        rows = []
        for idx, pair in enumerate(select_pairs(cfg, args.split)):
            save_path = None
            if args.save_dir:
                save_path = args.save_dir / args.split / f'{ds}-{idx:02d}.npz'
            rows.append(run_pair(cfg, stage, pair, sc, args.repeats, args.thresh, save_path))
        all_rows[ds] = rows
        for arm in ('three', 'pnp'):
            sub = [r['arms'][arm] for r in rows]
            print('%-8s %-4s RR %2d/%2d IR %.3f RRE %6.2f RTE %6.3f valid %d time %.3fs'
                  % (ds, arm, sum(x['rr'] for x in sub), len(sub),
                     np.mean([r['ir'] for r in rows]),
                     np.nanmean([x['rre'] for x in sub]),
                     np.nanmean([x['rte'] for x in sub]),
                     sum(x['valid'] for x in sub),
                     np.median([x['time'] for x in sub])))
        for r in rows:
            if r['arms']['three']['rr'] != r['arms']['pnp']['rr']:
                print('  swap', tuple(r['pair']), '3d3d', r['arms']['three']['rr'],
                      '-> pnp', r['arms']['pnp']['rr'],
                      'votes %d vs %d' % (r['arms']['three']['votes'], r['arms']['pnp']['votes']),
                      'RRE %.2f->%.2f' % (r['arms']['three']['rre'], r['arms']['pnp']['rre']))
    (args.out / 'pnp_pilot.json').write_text(json.dumps(all_rows, indent=1) + '\n')
    (args.out / 'run.json').write_text(json.dumps(dict(
        split=args.split, repeats=args.repeats, thresh=args.thresh,
        datasets=['3dmatch', 'kitti', 'scannet']), indent=1) + '\n')


if __name__ == '__main__':
    main()
