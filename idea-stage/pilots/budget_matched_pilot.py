"""Budget-matched diagnostic: is the IR gain of a filter just a smaller denominator?

For each development pair and each filter (tau=0.3 prune, branch consensus):
  N = number of edges the filter keeps
  orig_top = the N original mutual edges with the smallest fused distance
  score both at the same edge count N (IR precision on N edges, RR 3-seed majority)
If the filter's edges are not more precise than the best N original edges, its IR
gain is a denominator effect rather than better correspondence selection.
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
                votes=int(sum(runs)), rr=sum(runs) >= 2)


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
    A = base.feature_merge_on_kpts(sf, s, 'rgb')
    B = base.feature_merge_on_kpts(tf, t, 'dpt')
    sm, tm = base.match_mask('rgb', s), base.match_mask('dpt', t)
    Am, Bm = A[sm], B[tm]
    pps = base.feature_match(s, t, A, B)
    S = sqdist(Am, Bm)
    gf = s['rgb_gf_f'].shape[1]
    cut = Am.shape[1] - gf
    DA = sqdist(Am[:, :cut] / 0.5, Bm[:, :cut] / 0.5)
    DB = sqdist(Am[:, cut:] / 0.5, Bm[:, cut:] / 0.5)
    tinv = {int(v): k for k, v in enumerate(tm)}
    local_row = {int(v): k for k, v in enumerate(sm)}
    edge_dist = np.array([float(S[local_row[int(i)], tinv[int(j)]]) for i, j in pps])
    order = np.argsort(edge_dist)

    t_of = S.argmin(1)
    s_of = S.argmin(0)
    row = torch.arange(len(S))
    keep = s_of[t_of] == row
    ia, ib = DA.argmin(1), DB.argmin(1)
    support = (ia == t_of) | (ib == t_of)
    support_local = np.zeros(len(S), bool)
    support_local[row[keep].numpy()] = support[keep].numpy()
    keep_edge = np.array([support_local[local_row[int(i)]] for i, _ in pps])

    pruned = prune_edges(pps, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'], tau=0.3, seed=2929)[0]
    cons = pps[keep_edge]
    out = dict(pair=pair.key, n_orig=len(pps), arms={})
    for name, filt in (('prune03', pruned), ('cons_one', cons)):
        n = len(filt)
        if n < 5:
            out['arms'][name] = dict(n=n, skipped=True)
            continue
        orig_top = pps[order[:n]]
        out['arms'][name] = dict(
            n=n,
            filt=score(cfg, sc, pair, s, t, filt),
            orig_top=score(cfg, sc, pair, s, t, orig_top))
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
        for name in ('prune03', 'cons_one'):
            got = [r['arms'][name] for r in rows if not r['arms'][name].get('skipped')]
            if not got:
                continue
            dir_ = np.mean([a['filt']['ir'] - a['orig_top']['ir'] for a in got])
            wins = sum(a['filt']['ir'] > a['orig_top']['ir'] for a in got)
            rr_f = sum(a['filt']['rr'] for a in got)
            rr_o = sum(a['orig_top']['rr'] for a in got)
            print('%-8s %-9s n_pairs %d  dIR %+0.3f  IR-wins %d/%d  RR filt %d vs top %d'
                  % (ds, name, len(got), dir_, wins, len(got), rr_f, rr_o))
    (args.out / 'budget_matched.json').write_text(json.dumps(all_rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
