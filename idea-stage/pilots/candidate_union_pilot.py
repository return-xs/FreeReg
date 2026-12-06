"""Candidate-expansion pilot: branch top-k union / intersection, fused re-ranking.

For each source query, the fused mutual-NN matcher only considers its global
fused nearest neighbour. Here we extend the candidate set with each branch's
top-k neighbours, then re-rank by the fused distance and keep mutual edges.
Arms: original; union of branch top-k (k=5/10/20); intersection of branch top-k.
All arms use the original solver, masks and pose fix; 3-seed majority.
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


def mutual_from(S):
    t = S.argmin(1)
    s = S.argmin(0)
    row = torch.arange(S.shape[0])
    keep = s[t] == row
    return row[keep], t[keep]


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
    S = sqdist(A, B)
    pps_std = base.feature_match(s, t, Afull, Bfull)
    rows, cols = mutual_from(S)
    pps_manual = np.stack([sm[rows.numpy()], tm[cols.numpy()]], 1)
    if len(pps_manual) != len(pps_std):
        raise RuntimeError('manual matcher disagrees on %s' % (pair.key,))
    gf = s['rgb_gf_f'].shape[1]
    cut = A.shape[1] - gf
    DA = sqdist(A[:, :cut] / 0.5, B[:, :cut] / 0.5)
    DB = sqdist(A[:, cut:] / 0.5, B[:, cut:] / 0.5)
    out = dict(pair=pair.key, n_orig=len(pps_manual), arms={})

    def edges_from_mask(cand):
        Su = S.masked_fill(~cand, float('inf'))
        rr, cc = mutual_from(Su)
        return np.stack([sm[rr.numpy()], tm[cc.numpy()]], 1) if len(rr) else np.zeros((0, 2), int)

    out['arms']['orig'] = score(cfg, sc, pair, s, t, pps_manual)
    for k in (5, 10, 20):
        ta = torch.topk(DA, k, dim=1, largest=False).indices
        tb = torch.topk(DB, k, dim=1, largest=False).indices
        union = torch.zeros_like(S, dtype=torch.bool)
        union.scatter_(1, ta, True)
        union.scatter_(1, tb, True)
        out['arms']['union%d' % k] = score(
            cfg, sc, pair, s, t, edges_from_mask(union))
    for k in (5, 10):
        ta = torch.topk(DA, k, dim=1, largest=False).indices
        tb = torch.topk(DB, k, dim=1, largest=False).indices
        # intersection: target is in both branches' top-k for this source
        hits = torch.zeros_like(S, dtype=torch.int8)
        hits.scatter_add_(1, ta, torch.ones_like(ta, dtype=torch.int8))
        hits.scatter_add_(1, tb, torch.ones_like(tb, dtype=torch.int8))
        out['arms']['inter%d' % k] = score(
            cfg, sc, pair, s, t, edges_from_mask(hits == 2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['development', 'confirmation'], default='development')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = {}
    names = ['orig', 'union5', 'union10', 'union20', 'inter5', 'inter10']
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stage = ROOT / STAGES[(ds, args.split)]
        sc = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
        rows = [run_pair(cfg, stage, pair, sc) for pair in select_pairs(cfg, args.split)]
        all_rows[ds] = rows
        for name in names:
            sub = [r['arms'][name] for r in rows]
            print('%-8s %-8s RR %2d/%2d IR %.3f matches %d true %d'
                  % (ds, name, sum(x['rr'] for x in sub), len(sub),
                     np.mean([x['ir'] for x in sub]),
                     sum(x['matches'] for x in sub), sum(x['true'] for x in sub)))
        for r in rows:
            b = r['arms']['orig']
            for name in names[1:]:
                n = r['arms'][name]
                if n['rr'] != b['rr']:
                    print('  swap', tuple(r['pair']), name, 'orig', b['rr'], '->', n['rr'],
                          'IR %.3f->%.3f' % (b['ir'], n['ir']))
    (args.out / 'candidate_union.json').write_text(json.dumps(all_rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
