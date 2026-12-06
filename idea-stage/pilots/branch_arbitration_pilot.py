"""Per-query branch arbitration pilot.

Arms (all use the original solver, original masks, and pose_fix):
  orig_std    - pipeline_match.match() verbatim (sanity reference)
  orig_manual - same descriptors via an explicit mutual-NN on the full fused distance
  margin      - per-query weighted branch distance, weight from branch margins
  min / max   - per-query min / max of the two branch distances
Ground truth is used only for scoring.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from freereg_anchor import benchmark
from freereg_da3.pose_fix import enable as enable_pose_fix
from freereg_geometry_fusion.pilot import RGB, DEPTH, feature_path, select_pairs
from pipeline.gen_eval import pipeline_eval
from pipeline.gen_match import pipeline_match
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
STAGES = {
    ('3dmatch', 'development'): 'output/freereg_da3/dev-3dmatch',
    ('kitti', 'development'): 'output/freereg_da3/dev-kitti',
    ('scannet', 'development'): 'output/freereg_da3/dev-scannet',
}


def sqdist(a, b, chunk=64):
    out = []
    for i in range(0, len(a), chunk):
        out.append(((a[i:i + chunk, None] - b[None]) ** 2).sum(-1))
    return torch.cat(out)


def mutual(S):
    t = S.argmin(1)
    s = S.argmin(0)
    row = torch.arange(S.shape[0])
    keep = s[t] == row
    return row[keep], t[keep]


def load_pair(stage, pair):
    s, t = (torch.load(feature_path(stage, None, pair, f), map_location='cpu')
            for f in (pair.query, pair.target))
    for item, frame in ((s, pair.query), (t, pair.target)):
        item['to_fn'] = str(feature_path(stage, None, pair, frame))
    return s, t


def add_gt(cfg, pair, s, t):
    suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
    for item, frame, side, label in ((s, pair.query, 'rgb', '.color.gtd.png'),
                                     (t, pair.target, 'dpt', '.depth.gtd.png')):
        fn = pair.path(frame, label)
        item[side + '_gtd'] = benchmark.read_depth(
            fn if fn.is_file() else pair.path(frame, suffix), cfg.meta.dpt_scale)


def score(cfg, sc, pair, s, t, pps, T):
    gt = benchmark.ground_truth(pair, cfg)
    a, b = sc.eval_pair('rgb', 'dpt', s, t, pps)
    true = int(np.count_nonzero(
        np.linalg.norm(a @ gt[:3, :3].T + gt[:3, 3] - b, axis=1) < cfg.eval.ir.thres))
    ir = true / len(a) if len(a) else 0.0
    if T is None:
        return dict(true=true, matches=len(pps), ir=ir, rr=False, rre=float('nan'),
                    rte=float('nan'), valid=False)
    det = np.linalg.det(T[:3, :3])
    valid = bool(np.isfinite(T).all() and abs(det - 1) < 1e-3
                 and np.allclose(T[3], [0, 0, 0, 1]))
    rre, rte = map(float, compute_T_err(gt, T))
    rr = bool(valid and rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres)
    return dict(true=true, matches=len(pps), ir=ir, rr=rr, rre=rre, rte=rte, valid=valid)


def solve(cfg, s, t, pps, seed=0):
    base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    if len(pps) < 5:
        return None
    np.random.seed(seed)
    _, T = base.processor.run(s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                              np.ascontiguousarray(pps, dtype=np.int32), base.scaling)
    return T


def run_pair(cfg, stage, pair, sc):
    s, t = load_pair(stage, pair)
    add_gt(cfg, pair, s, t)
    base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    pps_std, T_std = base.match(s, t, pair.query, pair.target)

    sf, tf = base.feature_pca_and_aggregate(s, t, pair.query, pair.target)
    A = base.feature_merge_on_kpts(sf, s, 'rgb')
    B = base.feature_merge_on_kpts(tf, t, 'dpt')
    sm = base.match_mask('rgb', s)
    tm = base.match_mask('dpt', t)
    A, B = A[sm], B[tm]
    gf = s['rgb_gf_f'].shape[1]
    cut = A.shape[1] - gf
    DA = sqdist(A[:, :cut] / 0.5, B[:, :cut] / 0.5)
    DB = sqdist(A[:, cut:] / 0.5, B[:, cut:] / 0.5)
    va, _ = torch.topk(DA, 2, dim=1, largest=False)
    vb, _ = torch.topk(DB, 2, dim=1, largest=False)
    ma = (va[:, 1] - va[:, 0]) / (va[:, 0] + 1e-6)
    mb = (vb[:, 1] - vb[:, 0]) / (vb[:, 0] + 1e-6)
    wa = (ma / (ma + mb + 1e-9))[:, None]

    out = dict(pair=pair.key, arms={})
    out['arms']['orig_std'] = score(cfg, sc, pair, s, t, pps_std, T_std)

    # fused mutual edges, used as the base for consensus gates
    rows0, cols0 = mutual(sqdist(A, B))
    pps_fused = np.stack([sm[rows0.numpy()], tm[cols0.numpy()]], 1) if len(rows0) else np.zeros((0, 2), int)
    ia, ib = DA.argmin(1), DB.argmin(1)
    agree_a = ia[rows0] == cols0
    agree_b = ib[rows0] == cols0

    arms = {
        'orig_manual': sqdist(A, B),
        'margin': 2.0 * (wa * DA + (1 - wa) * DB),
        'min': torch.minimum(DA, DB),
        'max': torch.maximum(DA, DB),
    }
    pps_manual = None
    for name, S in arms.items():
        rows, cols = mutual(S)
        pps = np.stack([sm[rows.numpy()], tm[cols.numpy()]], 1) if len(rows) else np.zeros((0, 2), int)
        if name == 'orig_manual':
            pps_manual = pps
        out['arms'][name] = score(cfg, sc, pair, s, t, pps, solve(cfg, s, t, pps))
    for name, keep in (('consensus_one', agree_a | agree_b),
                       ('consensus_both', agree_a & agree_b)):
        pps = pps_fused[keep.numpy()]
        out['arms'][name] = score(cfg, sc, pair, s, t, pps, solve(cfg, s, t, pps))
    out['manual_vs_std_overlap'] = len(
        set(map(tuple, pps_std.tolist())) & set(map(tuple, pps_manual.tolist())))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', nargs='+', default=['3dmatch', 'kitti', 'scannet'])
    ap.add_argument('--split', default='development')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = {}
    names = ['orig_std', 'orig_manual', 'margin', 'min', 'max',
             'consensus_one', 'consensus_both']
    for ds in args.datasets:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        sc = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
        rows = []
        for pair in select_pairs(cfg, args.split):
            rows.append(run_pair(cfg, ROOT / STAGES[(ds, args.split)], pair, sc))
        all_rows[ds] = rows
        for name in names:
            sub = [r['arms'][name] for r in rows]
            print('%-8s %-12s RR %2d/%2d IR %.3f RRE %6.2f RTE %6.3f invalid %d'
                  % (ds, name, sum(x['rr'] for x in sub), len(sub),
                     np.mean([x['ir'] for x in sub]),
                     np.nanmean([x['rre'] for x in sub]),
                     np.nanmean([x['rte'] for x in sub]),
                     sum(not x['valid'] for x in sub)))
        print('  manual overlap with std:',
              sum(r['manual_vs_std_overlap'] for r in rows),
              'of', sum(r['arms']['orig_std']['matches'] for r in rows))
        for r in rows:
            b = r['arms']['orig_std']
            for name in names[1:]:
                n = r['arms'][name]
                if n['rr'] != b['rr']:
                    print('  swap', tuple(r['pair']), name, 'std', b['rr'], '->', n['rr'],
                          'IR %.3f->%.3f' % (b['ir'], n['ir']))
    (args.out / 'branch_arbitration.json').write_text(json.dumps(all_rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
