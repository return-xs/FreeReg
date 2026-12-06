"""Summarize the frozen v1 / v2 A / v2 B comparison after independent scoring."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from config import gen_config
from freereg_anchor import benchmark as b
from freereg_anchor.features import backproject


def load(path):
    return json.loads(path.read_text())


def reprojection(path, cached):
    target_xyz, K, T = cached
    with np.load(path, allow_pickle=False) as arc:
        p = target_xyz[arc['point_ids']] @ T[:3, :3].T + T[:3, 3]
        uv = arc['uv']
    ok = p[:, 2] > 1e-6
    q = p[ok] @ K.T
    err = np.linalg.norm(q[:, :2] / q[:, 2:] - uv[ok], axis=1)
    return int((err <= 12).sum())


def scoring_inputs(cfg, row, pairs):
    pair = pairs[tuple(row['pair'])]
    d = b.read_depth(pair.path(pair.target, '.depth.png'), cfg.meta.dpt_scale)
    v, u = np.where(np.isfinite(d) & (d > 0))
    target_xyz = backproject(np.column_stack((u, v)), d[v, u], np.asarray(cfg.meta.dpt_intrinsic))
    return target_xyz, np.asarray(cfg.meta.rgb_intrinsic), np.linalg.inv(b.ground_truth(pair, cfg))


def brief(rows, summary):
    return {**{k: summary[k] for k in ('pairs', 'ir', 'fmr', 'rr', 'rre_deg', 'rte_m',
                                       'rre_deg_n', 'rre_deg_success', 'rte_m_success', 'failed_to_output',
                                       'total_median_s', 'total_p90_s', 'matching_median_s')},
            'accepted': len(rows) - summary['failed_to_output'], 'registration_successes': sum(bool(r['rr']) for r in rows),
            'correspondences': sum(r['matches'] for r in rows),
            'within_12px': sum(r['gt_reprojection_le12'] for r in rows),
            'pairs_at_least_8_within_12px': sum(r['gt_reprojection_le12'] >= 8 for r in rows),
            'new_image_pixels': sum(r['diagnostics'].get('matching', {}).get('new_image_pixels', 0) for r in rows),
            'new_observed_points': sum(r['diagnostics'].get('matching', {}).get('new_observed_points', 0) for r in rows),
            'pose_status': dict(Counter(r['diagnostics']['reason'] for r in rows))}


def main():
    base = ROOT/'output/freereg_anchor/fine-v2-nov29'
    result = {}
    for dataset in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT/f'config/{dataset}.yaml'))
        pairs = {p.key: p for p in b.pairs(cfg)}
        runs = {'smoke_v1': base.parent/f'm0-{dataset}-try2', 'smoke_B': base/f'smoke-{dataset}'}
        runs.update({name: base/f'heldout-{name}-{dataset}' for name in ('v1','A','B')})
        data = {name: load(run/'metrics.json') for name, run in runs.items()}
        ids = {k: [tuple(r['pair']) for r in v['pairs']] for k,v in data.items()}
        assert ids['v1'] == ids['A'] == ids['B'] and len(ids['v1']) == 12
        assert ids['smoke_v1'] == ids['smoke_B'] and len(ids['smoke_v1']) == 2
        assert not {p[0] for p in ids['v1']} & {p[0] for p in ids['smoke_v1']}
        cached = {}
        for name in ('smoke_v1','v1'):
            for row in data[name]['pairs']:
                cached[tuple(row['pair'])] = scoring_inputs(cfg, row, pairs)
        result[dataset] = {}
        for name, run in runs.items():
            x = data[name]
            for row in x['pairs']:
                n = reprojection(run/row['file'], cached[tuple(row['pair'])])
                assert 'gt_reprojection_le12' not in row or row['gt_reprojection_le12'] == n
                row['gt_reprojection_le12'] = n
            result[dataset][name] = brief(x['pairs'], x['summary'])
    dst = base/'comparison.json'
    with dst.open('x') as f:
        f.write(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
