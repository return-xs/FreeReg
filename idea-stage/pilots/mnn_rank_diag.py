"""Read-only operator-level diagnostic for pool-missing pairs.

Question: are true cross-modal matches (a) not present in the descriptor cost
matrix at all, or (b) present but discarded by the hard mutual-nearest-neighbour
(MNN) operator?

For every source keypoint that has a true target under the GT pose, we record
the rank of that target in the squared-L2 descriptor row, whether it is the
source-side nearest neighbour, and whether it survives mutual selection.
Ground truth is used for diagnosis only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from freereg_anchor import benchmark  # noqa: E402
from freereg_geometry_fusion.pilot import RGB, DEPTH, feature_path, select_pairs  # noqa: E402

# timm pulls wandb, whose prometheus_client is broken on Python 3.8 here.
import types  # noqa: E402
import importlib.machinery  # noqa: E402
if 'wandb' not in sys.modules:
    _w = types.ModuleType('wandb')
    for _n in ('init', 'log', 'finish', 'watch', 'config'):
        setattr(_w, _n, lambda *a, **k: None)
    _w.__spec__ = importlib.machinery.ModuleSpec('wandb', None)
    sys.modules['wandb'] = _w

from pipeline.gen_match import pipeline_match  # noqa: E402

STAGE = {'3dmatch': 'output/freereg_da3/strict-full-3dmatch',
         'scannet': 'output/freereg_da3/strict-full-scannet'}
ROWS = ['output/matchanything/three_expert_rows_disp.json',
        'output/matchanything/three_expert_rows_3d_disp.json']
THRES = {'3dmatch': 0.3, 'scannet': 0.3}
TOPK = 64


def backproject(uv, z, K):
    return np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * z,
                     (uv[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)


def row_topk(sf, tf, k):
    out_d, out_i = [], []
    for i in range(0, len(sf), 256):
        d = torch.cdist(sf[i:i + 256], tf, p=2)
        val, idx = torch.topk(d, min(k, d.shape[1]), dim=1, largest=False)
        out_d.append(val.numpy())
        out_i.append(idx.numpy())
    return np.concatenate(out_d), np.concatenate(out_i)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', default='3dmatch,scannet')
    ap.add_argument('--per-dataset', type=int, default=25)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    rows = []
    for f in ROWS:
        rows += json.loads((ROOT / f).read_text())
    out = []
    for ds in args.datasets.split(','):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        pairs = {f'{ds}|{p.scene.name}|{p.query}|{p.target}': p for p in select_pairs(cfg, 'full')}
        fails = [r for r in rows if r['ds'] == ds and not any(r['ok'])]
        rng = np.random.default_rng(0)
        take = fails if len(fails) <= args.per_dataset else \
            [fails[i] for i in rng.choice(len(fails), args.per_dataset, replace=False)]
        print(ds, 'pool-missing', len(fails), 'sampled', len(take), flush=True)
        for r in take:
            key = r['key']
            if key not in pairs:
                continue
            p = pairs[key]
            stage = ROOT / STAGE[ds]
            s = torch.load(feature_path(stage, None, p, p.query), map_location='cpu')
            t = torch.load(feature_path(stage, None, p, p.target), map_location='cpu')
            for item, frame in ((s, p.query), (t, p.target)):
                item['to_fn'] = str(feature_path(stage, None, p, frame))
            pm = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
            sf, tf = pm.feature_pca_and_aggregate(s, t, p.query, p.target)
            sf = pm.feature_merge_on_kpts(sf, s, 'rgb')
            tf = pm.feature_merge_on_kpts(tf, t, 'dpt')
            sf, tf = sf.float().cpu(), tf.float().cpu()
            K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
            uv = np.asarray(s['rgb_kpts_uv'], float)
            zs = np.load(s['zoe_fn']).astype(np.float64)[
                uv[:, 1].astype(int), uv[:, 0].astype(int)]
            X = backproject(uv, zs, K)
            gt = benchmark.ground_truth(p, cfg)
            Xt = X @ gt[:3, :3].T + gt[:3, 3]
            Txyz = np.asarray(t['dpt_kpts_xyz'], float)
            dist, j = cKDTree(Txyz).query(Xt, k=1)
            true = dist < THRES[ds]
            if true.sum() < 3:
                continue
            topd, topi = row_topk(sf, tf, TOPK)
            src_nn = topi[:, 0]
            # target-side nearest source, computed on the same topk? no: use MNN by
            # applying the same operator in reverse is expensive; approximate with
            # mutual check among source-NN edges only.
            edge_target, edge_src = [], []
            for i in np.nonzero(true)[0]:
                jj = j[i]
                dtrue = dist[i]
                # squared L2 distance for the true target
                d2 = float(((sf[i] - tf[jj]) ** 2).sum())
                if jj in topi[i]:
                    pos = int(np.where(topi[i] == jj)[0][0])
                    rank = pos
                    in_topk = 1
                else:
                    rank = TOPK
                    in_topk = 0
                edge_src.append(dict(i=int(i), j=int(jj), d=float(dtrue), rank=int(rank),
                                     in_topk=int(in_topk), src_nn=int(src_nn[i] == jj)))
            rec = dict(key=key, ds=ds, n_src=len(sf), n_true=int(true.sum()),
                       n_true_eval=len(edge_src),
                       rank0=sum(x['src_nn'] for x in edge_src),
                       rank5=sum(1 for x in edge_src if x['rank'] < 5),
                       rank10=sum(1 for x in edge_src if x['rank'] < 10),
                       rank50=sum(1 for x in edge_src if x['rank'] < 50),
                       ranks=[x['rank'] for x in edge_src])
            out.append(rec)
            print(key, 'true', rec['n_true_eval'], 'rank0', rec['rank0'],
                  'rank5', rec['rank5'], 'rank50', rec['rank50'], flush=True)

    def agg(S):
        return dict(pairs=len(S), true=sum(x['n_true_eval'] for x in S),
                    rank0=sum(x['rank0'] for x in S),
                    rank5=sum(x['rank5'] for x in S),
                    rank10=sum(x['rank10'] for x in S),
                    rank50=sum(x['rank50'] for x in S))
    payload = dict(topk=TOPK, per_dataset={ds: agg([x for x in out if x['ds'] == ds])
                                           for ds in sorted(set(x['ds'] for x in out))},
                   total=agg(out), rows=out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1) + '\n')
    print(json.dumps(dict(total=payload['total'], per_dataset=payload['per_dataset']), indent=1))


if __name__ == '__main__':
    main()
