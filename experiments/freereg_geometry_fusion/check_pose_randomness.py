"""Re-run the unmodified pose solver on saved pairs with divergent outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from experiments.freereg_anchor import benchmark
from tools.pose import ransacor
from utils.r_eval import compute_T_err
from .pilot import feature_path, prediction_path, select_pairs


def replay(out, repeats):
    manifest = json.loads((out / 'run.json').read_text())
    metrics = json.loads((out / 'metrics.json').read_text())
    cfg = gen_config(f'config/{manifest["dataset"]}.yaml')
    pairs = select_pairs(cfg, manifest['split'])
    if [list(p.key) for p in pairs] != manifest['pairs']:
        raise ValueError('pair list differs from saved manifest')
    cache = Path(manifest['cache']) if manifest['cache'] else None
    a, b = metrics['samples']['original'], metrics['samples']['masked']
    solver = ransacor(cfg.reg.ransac.zoe_ird, iters=cfg.reg.ransac.iters)
    rows = []
    for p, x, y in zip(pairs, a, b):
        if x['rr'] == y['rr']:
            continue
        row = {'pair': list(p.key)}
        source = torch.load(feature_path(out, cache, p, p.query), map_location='cpu')['rgb_kpts_xyz']
        target = torch.load(feature_path(out, cache, p, p.target), map_location='cpu')['dpt_kpts_xyz']
        truth = benchmark.ground_truth(p, cfg)
        for mode in ('original', 'masked'):
            with np.load(prediction_path(out, mode, p), allow_pickle=False) as saved:
                matches = saved['pps']
            results = []
            if len(matches) >= 5:
                for _ in range(repeats):
                    _, pose = solver.run(source, target, matches, True)
                    re, te = map(float, compute_T_err(truth, pose))
                    results.append({'rre_deg': re, 'rte_m': te,
                                    'rr': re < cfg.eval.rr.r_thres and te < cfg.eval.rr.t_thres})
            row[mode] = {'matches': len(matches), 'repeats': results}
        rows.append(row)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', type=Path)
    ap.add_argument('--repeats', type=int, default=5)
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error('repeats must be positive')
    with (args.run / 'pose_replay.json').open('x') as f:
        json.dump(replay(args.run, args.repeats), f, indent=2, allow_nan=False)
        f.write('\n')
