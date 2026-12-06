"""Pilot: local-affine refinement of the accepted prune03 matches.

Arms: prune03 (reference), prune03 -> local affine (k=4, radius 30 px).
Each arm is scored with the original evaluation (standard IR) and two solvers:
2D-3D PnP at 20 px and the original 3D-3D RANSAC (3 repeated runs, majority).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from freereg_anchor import benchmark
from freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from freereg_geometry_fusion.pilot import RGB, DEPTH, feature_path, select_pairs
from freereg_localaffine.local_affine import refine_matches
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
SEEDS = (0, 1, 2)


def score(cfg, sc, pair, s, t, pps):
    gt = benchmark.ground_truth(pair, cfg)
    a, b = sc.eval_pair('rgb', 'dpt', s, t, pps)
    true = int(np.count_nonzero(
        np.linalg.norm(a @ gt[:3, :3].T + gt[:3, 3] - b, axis=1) < cfg.eval.ir.thres))
    three, pnp = [], []
    for seed in SEEDS:
        base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
        np.random.seed(seed)
        _, T3 = base.processor.run(s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                                   np.ascontiguousarray(pps, dtype=np.int32), base.scaling)
        Tp, _ = solve_pnp(pps, s, t, cfg, seed=seed, thresh=20)
        for T, out in ((T3, three), (Tp, pnp)):
            if T is None or not valid_pose(T):
                out.append(dict(ok=False, valid=False, rre=float('nan'), rte=float('nan')))
                continue
            rre, rte = map(float, compute_T_err(gt, T))
            out.append(dict(ok=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                            valid=True, rre=rre, rte=rte))
    def agg(runs):
        return dict(votes=sum(r['ok'] for r in runs), rr=sum(r['ok'] for r in runs) >= 2,
                    rre=float(np.nanmedian([r['rre'] for r in runs])),
                    rte=float(np.nanmedian([r['rte'] for r in runs])),
                    valid=any(r['valid'] for r in runs))
    return dict(matches=len(pps), eval_matches=len(a), true=true,
                ir=true / len(a) if len(a) else 0.0,
                three=agg(three), pnp=agg(pnp))


def run_pair(cfg, stage, pair, sc, k, radius):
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
    la, lstats = refine_matches(kept, s['rgb_kpts_uv'], t['dpt_kpts_uv'],
                                k=k, radius=radius, return_stats=True)
    return dict(pair=pair.key, total=int(len(pps)), kept=int(len(kept)),
                moved=int(lstats['moved']), scale=float(scale),
                arms=dict(base=score(cfg, sc, pair, s, t, kept),
                          la=score(cfg, sc, pair, s, t, la)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['development', 'confirmation'], default='development')
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--radius', type=float, default=30.0)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = {}
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stage = ROOT / STAGES[(ds, args.split)]
        sc = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
        rows = [run_pair(cfg, stage, pair, sc, args.k, args.radius)
                for pair in select_pairs(cfg, args.split)]
        all_rows[ds] = rows
        for arm in ('base', 'la'):
            sub = [r['arms'][arm] for r in rows]
            print('%-8s %-4s matches %4d IR %.3f  PnP %2d/%2d 3D3D %2d/%2d  PnP RRE %.2f RTE %.3f'
                  % (ds, arm, sum(x['matches'] for x in sub),
                     np.mean([x['ir'] for x in sub]),
                     sum(x['pnp']['rr'] for x in sub), len(sub),
                     sum(x['three']['rr'] for x in sub), len(sub),
                     np.nanmean([x['pnp']['rre'] for x in sub]),
                     np.nanmean([x['pnp']['rte'] for x in sub])))
        for r in rows:
            b, l = r['arms']['base'], r['arms']['la']
            for solver in ('pnp', 'three'):
                if b[solver]['rr'] != l[solver]['rr']:
                    print('  swap', tuple(r['pair']), solver,
                          'base', b[solver]['rr'], '-> la', l[solver]['rr'],
                          'IR %.3f->%.3f' % (b['ir'], l['ir']))
    (args.out / 'local_affine.json').write_text(json.dumps(all_rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
