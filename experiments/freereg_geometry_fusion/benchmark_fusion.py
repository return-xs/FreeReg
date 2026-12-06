"""Validate and time a behavior-preserving cost kernel on saved development inputs."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from config import gen_config
from pipeline.gen_match import pipeline_match
from .depth_support import rgb_geometry_valid
from .geometry_fusion import GeometryAwareFusion
from .pilot import RGB, DEPTH, feature_path, prediction_path, select_pairs


class SeparateSquareFusion(GeometryAwareFusion):
    @staticmethod
    def branch_costs(a, b, diffusion_dim):
        full = (a[:, None] - b[None, :]).square().sum(dim=2)
        diffusion = (a[:, None, :diffusion_dim] - b[None, :, :diffusion_dim]).square().sum(dim=2)
        return full, diffusion


@torch.no_grad()
def benchmark(args):
    cfg = gen_config('config/' + args.dataset + '.yaml')
    run = json.loads((args.run / 'run.json').read_text())
    pairs = select_pairs(cfg, run['split'])
    if run['dataset'] != args.dataset or run['pairs'] != [list(p.key) for p in pairs]:
        raise ValueError('expected the exact saved split for this dataset')
    cache = Path(run['cache']) if run['cache'] else None
    pipe = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    prior, faster = SeparateSquareFusion(), GeometryAwareFusion()
    records = []
    for p in pairs:
        s, t = [torch.load(feature_path(args.run, cache, p, f), map_location='cpu') for f in (p.query, p.target)]
        for item in (s, t):
            # Joint PCA for this exact development run, never write the original feature cache.
            item['to_fn'] = str(args.run / p.scene.name / 'feat' / (item['q_id'] + '.feat.pth'))
        sf, tf = pipe.feature_pca_and_aggregate(s, t, p.query, p.target)
        sf = pipe.feature_merge_on_kpts(sf, s, 'rgb')
        tf = pipe.feature_merge_on_kpts(tf, t, 'dpt')
        i, j = pipe.match_mask('rgb', s), pipe.match_mask('dpt', t)
        dim = sf.shape[1] - s['rgb_gf_f'].shape[1]
        sf, tf = sf[i].cuda(), tf[j].cuda()
        rules = ('distance', 'edge', 'soft_edge') if run['split'] == 'development' else (run['support_rule'],)
        for rule in rules:
            inputs = sf, tf, rgb_geometry_valid(s, cfg.proj, rule)[i].cuda(), t['dpt_gf_valid'][j].cuda(), dim
            expected, actual = prior(*inputs), faster(*inputs)
            if not all(np.array_equal(a, b) for a, b in zip(expected, actual)):
                raise AssertionError(f'kernel changes predictions for {p.key} {rule}')
            if rule == run['support_rule']:
                with np.load(prediction_path(args.run, 'masked', p), allow_pickle=False) as saved:
                    if not np.array_equal(np.column_stack((i[actual[0]], j[actual[1]])), saved['pps']):
                        raise AssertionError(f'cached prediction mismatch for {p.key} {rule}')
            if rule != 'edge':
                continue
            time = [[], []]
            for step in range(5):
                for k in ((0, 1) if step % 2 == 0 else (1, 0)):
                    torch.cuda.synchronize()
                    tick = perf_counter()
                    (prior, faster)[k](*inputs)
                    torch.cuda.synchronize()
                    time[k].append(1000 * (perf_counter() - tick))
            records.append(dict(pair=p.key, prior_ms=median(time[0]), shared_ms=median(time[1])))
    return records


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', choices=('3dmatch', 'kitti', 'scannet'), required=True)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    records = benchmark(args)
    with args.out.open('x') as f:
        json.dump(records, f, indent=2)
        f.write('\n')
    print(args.dataset, len(records), median(x['prior_ms'] for x in records), median(x['shared_ms'] for x in records))
