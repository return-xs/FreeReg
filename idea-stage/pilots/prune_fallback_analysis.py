"""Prune reliability and fallback analysis.

For every development / confirmation pair:
  - original DA3 matches -> pose (3 seeds, majority)
  - tau=0.3 scale-consistency prune -> pose (3 seeds, majority)
  - record kept fraction, scale, rotation angle between the two solutions,
    IR of each arm, vote counts
Then evaluate offline fallback gates: when the gate fires, use the original
matches instead of the pruned ones. Ground truth is only used for scoring.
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
TAU = 0.3


def load(cfg, stage, pair):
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
    return s, t


def solve(cfg, s, t, pps, seed):
    base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    if len(pps) < 5:
        return None
    np.random.seed(seed)
    _, T = base.processor.run(s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                              np.ascontiguousarray(pps, dtype=np.int32), base.scaling)
    return T


def eval_arm(cfg, sc, pair, s, t, pps):
    gt = benchmark.ground_truth(pair, cfg)
    a, b = sc.eval_pair('rgb', 'dpt', s, t, pps)
    true = int(np.count_nonzero(
        np.linalg.norm(a @ gt[:3, :3].T + gt[:3, 3] - b, axis=1) < cfg.eval.ir.thres))
    runs = []
    for seed in SEEDS:
        T = solve(cfg, s, t, pps, seed)
        if T is None or not valid_pose(T):
            runs.append(dict(ok=False, rre=float('nan'), rte=float('nan')))
            continue
        rre, rte = map(float, compute_T_err(gt, T))
        runs.append(dict(ok=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                         rre=rre, rte=rte))
    return dict(matches=len(pps), eval_matches=len(a), true=true,
                ir=true / len(a) if len(a) else 0.0,
                votes=sum(r['ok'] for r in runs),
                rr=sum(r['ok'] for r in runs) >= 2,
                rre=float(np.nanmedian([r['rre'] for r in runs])),
                rte=float(np.nanmedian([r['rte'] for r in runs])))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ('development', 'confirmation'):
        for ds in ('3dmatch', 'kitti', 'scannet'):
            cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
            stage = ROOT / STAGES[(ds, split)]
            sc = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
            for pair in select_pairs(cfg, split):
                s, t = load(cfg, stage, pair)
                base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
                sf, tf = base.feature_pca_and_aggregate(s, t, pair.query, pair.target)
                fused = [base.feature_merge_on_kpts(sf, s, 'rgb'),
                         base.feature_merge_on_kpts(tf, t, 'dpt')]
                pps = base.feature_match(s, t, *fused)
                kept, scale, stats = prune_edges(
                    pps, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'], tau=TAU, seed=2929)
                to = solve(cfg, s, t, pps, 0)
                tp = solve(cfg, s, t, kept, 0)
                angle = float('nan')
                if to is not None and tp is not None and valid_pose(to) and valid_pose(tp):
                    c = (np.trace(to[:3, :3].T @ tp[:3, :3]) - 1) / 2
                    angle = float(np.degrees(np.arccos(np.clip(c, -1, 1))))
                rows.append(dict(split=split, dataset=ds, pair=pair.key,
                                 kept=int(len(kept)), total=int(len(pps)),
                                 frac=len(kept) / len(pps) if len(pps) else 0.0,
                                 scale=float(scale),
                                 fallback=stats.get('fallback'),
                                 angle_deg=angle,
                                 base=eval_arm(cfg, sc, pair, s, t, pps),
                                 prune=eval_arm(cfg, sc, pair, s, t, kept)))
                r = rows[-1]
                print('%-13s %-8s %-28s kept %3d/%3d frac %.2f angle %5.1f IR %.3f->%.3f RR %s->%s'
                      % (split, ds, str(r['pair']), r['kept'], r['total'], r['frac'],
                         r['angle_deg'], r['base']['ir'], r['prune']['ir'],
                         r['base']['rr'], r['prune']['rr']), flush=True)
    (args.out / 'prune_fallback.json').write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
