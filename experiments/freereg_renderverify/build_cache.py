"""Build the per-pair correspondence cache for a split (including `full`).

For every pair, FreeReg edges (tau=0.3) are recomputed from the cached strict
features and combined with the matcher edges stored in the match directory.
The result matches what idea-stage/pilots/tune_fusion.py caches, but can be
built in parallel by scene and limited for a sanity run.
"""
import argparse
import pickle
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from config import gen_config
from experiments.freereg_anchor import benchmark
from experiments.freereg_geometry_fusion.pilot import select_pairs
from experiments.freereg_matchanything.edges import build_fused

ROOT = Path(__file__).resolve().parents[2]
STAGES = {
    ('scannet', 'full'): 'output/freereg_da3/strict-full-scannet',
    ('kitti', 'full'): 'output/freereg_da3/strict-full-kitti',
    ('3dmatch', 'full'): 'output/freereg_da3/strict-full-3dmatch',
    ('kitti_odom00', 'full'): 'output/freereg_da3/strict-full-kitti_odom00',
    ('kitti_odom05', 'full'): 'output/freereg_da3/strict-full-kitti_odom05',
    ('kitti_odom07', 'full'): 'output/freereg_da3/strict-full-kitti_odom07',
}

_CFG = None
_STAGE = None
_MATCHES = None
_DS = None


def _init(ds, stage, matches):
    global _CFG, _STAGE, _MATCHES, _DS
    _CFG = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
    _STAGE = ROOT / stage
    _MATCHES = ROOT / matches
    _DS = ds


def _work(task):
    pairs = task
    rows = []
    for idx, pair in task:
        e = build_fused(_CFG, _STAGE, pair, idx, _MATCHES, _DS, cap=500,
                        conf_th=0.0, geometry='measured', extra_tau=0.2)
        gt = benchmark.ground_truth(pair, _CFG)
        rows.append(dict(_idx=idx, pair=list(pair.key), su=e['su'], tu=e['tu'], tx=e['tx'],
                         su02=e.get('su02'), tu02=e.get('tu02'), tx02=e.get('tx02'),
                         u0=e['u0'], u1=e['u1'], Xma=e['Xma'], conf=e['conf'],
                         gt=gt, K=np.asarray(_CFG.meta.rgb_intrinsic, np.float64),
                         rr=(_CFG.eval.rr.r_thres, _CFG.eval.rr.t_thres)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', default='full')
    ap.add_argument('--datasets', default='scannet,kitti')
    ap.add_argument('--dataset', default='', help='single dataset shortcut')
    ap.add_argument('--matcher', choices=['roma', 'eloftr'], required=True)
    ap.add_argument('--matches', required=True, help='directory with <ds>-<idx>.npz')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--limit', type=int, default=0, help='sanity: first N pairs per dataset')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    dss = args.datasets.split(',') if not args.dataset else [args.dataset]
    data = {}
    for ds in dss:
        if (ds, args.split) not in STAGES:
            continue
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        pairs = list(enumerate(select_pairs(cfg, args.split)))
        if args.limit:
            pairs = pairs[:args.limit]
        # one task per scene keeps worker startup cheap and preserves order
        tasks, order = {}, []
        for idx, p in pairs:
            if p.scene.name not in tasks:
                tasks[p.scene.name] = []
                order.append(p.scene.name)
            tasks[p.scene.name].append((idx, p))
        ctx = get_context('spawn')
        with ctx.Pool(args.workers, initializer=_init,
                      initargs=(ds, STAGES[(ds, args.split)], args.matches)) as pool:
            out = pool.map(_work, [tasks[n] for n in order])
        rows = [r for chunk in out for r in chunk]
        rows.sort(key=lambda r: r.pop('_idx'))
        data[ds] = rows
        print(ds, 'rows', len(rows), flush=True)
    with args.out.open('wb') as f:
        pickle.dump(data, f)


if __name__ == '__main__':
    main()
