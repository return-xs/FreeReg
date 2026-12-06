"""Does branch consensus stack with the accepted tau=0.3 prune?

Arms on development pairs (3 seeds, majority, pose_fix):
  prune03     - accepted candidate: fuse -> prune tau=0.3
  cons_first  - fuse -> keep edges supported by at least one branch NN -> prune
  prune_first - fuse -> prune -> keep edges supported by at least one branch NN
  cons_one    - fuse -> keep edges supported by at least one branch NN (single filter)
Ground truth is only used for scoring.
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
}
SEEDS = (0, 1, 2)


def sqdist(a, b, chunk=64):
    return torch.cat([((a[i:i + chunk, None] - b[None]) ** 2).sum(-1)
                      for i in range(0, len(a), chunk)])


def score(cfg, sc, pair, s, t, pps):
    gt = benchmark.ground_truth(pair, cfg)
    a, b = sc.eval_pair('rgb', 'dpt', s, t, pps)
    true = int(np.count_nonzero(
        np.linalg.norm(a @ gt[:3, :3].T + gt[:3, 3] - b, axis=1) < cfg.eval.ir.thres))
    runs = []
    for seed in SEEDS:
        base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
        if len(pps) < 5:
            runs.append(False)
            continue
        np.random.seed(seed)
        _, T = base.processor.run(s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                                  np.ascontiguousarray(pps, dtype=np.int32), base.scaling)
        if not valid_pose(T):
            runs.append(False)
            continue
        rre, rte = compute_T_err(gt, T)
        runs.append(bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres))
    return dict(matches=len(pps), eval_matches=len(a), true=true,
                ir=true / len(a) if len(a) else 0.0,
                votes=sum(runs), rr=sum(runs) >= 2)


def run_pair(cfg, stage, pair, sc):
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
    Afull = base.feature_merge_on_kpts(sf, s, 'rgb')
    Bfull = base.feature_merge_on_kpts(tf, t, 'dpt')
    sm, tm = base.match_mask('rgb', s), base.match_mask('dpt', t)
    A, B = Afull[sm], Bfull[tm]
    pps_std = base.feature_match(s, t, Afull, Bfull)
    gf = s['rgb_gf_f'].shape[1]
    cut = A.shape[1] - gf
    DA = sqdist(A[:, :cut] / 0.5, B[:, :cut] / 0.5)
    DB = sqdist(A[:, cut:] / 0.5, B[:, cut:] / 0.5)
    # branch-NN support for an edge between kept-local indices
    S = sqdist(A, B)
    t_of = S.argmin(1)
    s_of = S.argmin(0)
    row = torch.arange(len(S))
    keep = s_of[t_of] == row
    pps = np.stack([sm[row[keep].numpy()], tm[t_of[keep].numpy()]], 1)
    if len(pps) != len(pps_std):
        raise RuntimeError('manual matcher disagrees with feature_match on %s: %d vs %d'
                           % (pair.key, len(pps), len(pps_std)))
    ia, ib = DA.argmin(1), DB.argmin(1)
    support = ((ia == t_of) | (ib == t_of))
    support_local = np.zeros(len(S), bool)
    support_local[row[keep].numpy()] = support[keep].numpy()
    # edges are in original index space; reconstruct local rows for pps
    local_row = {int(v): int(k) for k, v in enumerate(sm)}
    row_of = np.array([local_row[int(i)] for i in pps[:, 0]])
    keep_edge = support_local[row_of]
    assert len(pps) == len(keep_edge)

    pruned, scale, stats = prune_edges(pps, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                                       tau=0.3, seed=2929)
    pruned_set = set(map(tuple, pruned.tolist()))
    cons = pps[keep_edge]
    cons_set = set(map(tuple, cons.tolist()))
    cons_then_prune = np.array([e for e in prune_edges(
        cons, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'], tau=0.3, seed=2929)[0].tolist()], int)
    prune_then_cons = np.array([e for e in pruned if tuple(e) in cons_set], int)
    arms = dict(prune03=pruned, cons_one=cons,
                cons_first=cons_then_prune, prune_first=prune_then_cons)
    out = dict(pair=pair.key, kept=int(len(pruned)), total=int(len(pps)),
               frac=len(pruned) / len(pps), scale=float(scale), arms={})
    for name, p in arms.items():
        out['arms'][name] = score(cfg, sc, pair, s, t, p)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = {}
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stage = ROOT / STAGES[(ds, 'development')]
        sc = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
        rows = [run_pair(cfg, stage, pair, sc) for pair in select_pairs(cfg, 'development')]
        all_rows[ds] = rows
        for name in ('prune03', 'cons_one', 'cons_first', 'prune_first'):
            sub = [r['arms'][name] for r in rows]
            print('%-8s %-12s RR %2d/%2d IR %.3f matches %d true %d'
                  % (ds, name, sum(x['rr'] for x in sub), len(sub),
                     np.mean([x['ir'] for x in sub]),
                     sum(x['matches'] for x in sub), sum(x['true'] for x in sub)))
    (args.out / 'branch_consensus_stack.json').write_text(json.dumps(all_rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
