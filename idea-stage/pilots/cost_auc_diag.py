"""Read-only cost-separability diagnostic for the partial-OT plan.

For each pool-missing pair:
  - build the same masked descriptors as the pipeline;
  - label top-k candidate edges true/false with the GT pose;
  - report AUC of true-vs-false by cost, median cost gap, top-1 precision;
  - report top-k recall of the geometric true target for k=8/16/32/64.
No solver, no GT in any deployable path.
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
KMAX = 64


def topk(sf, tf, k):
    ds, ii = [], []
    for i in range(0, len(sf), 256):
        d = torch.cdist(sf[i:i + 256], tf, p=2)
        val, idx = torch.topk(d, min(k, d.shape[1]), dim=1, largest=False)
        ds.append(val.numpy())
        ii.append(idx.numpy())
    return np.concatenate(ds), np.concatenate(ii)


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind='mergesort')
    ranks = np.empty(len(allv), float)
    ranks[order] = np.arange(len(allv))
    # average ranks for ties
    s = allv[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    rp = ranks[:len(pos)].sum()
    # P(cost_pos < cost_neg): higher is better
    return float(1.0 - (rp - len(pos) * (len(pos) - 1) / 2.0) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', default='3dmatch,scannet')
    ap.add_argument('--per-dataset', type=int, default=12)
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
        print(ds, 'sampled', len(take), flush=True)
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
            smask = pm.match_mask('rgb', s)
            tmask = pm.match_mask('dpt', t)
            sf_m, tf_m = sf[smask].float().cpu(), tf[tmask].float().cpu()

            s_xyz = np.asarray(s['rgb_kpts_xyz'], float)[smask]
            t_xyz = np.asarray(t['dpt_kpts_xyz'], float)[tmask]
            gt = benchmark.ground_truth(p, cfg)
            s_xyz_t = s_xyz @ gt[:3, :3].T + gt[:3, 3]
            dist, j_gt = cKDTree(t_xyz).query(s_xyz_t, k=1)
            true_src = dist < THRES[ds]

            d, idx = topk(sf_m, tf_m, KMAX)
            # label top-1 edge and all top-k edges
            # edge true: source i xyz transformed vs target idx[i,k] xyz
            a = s_xyz_t[:, None, :]
            b = t_xyz[idx]
            d3 = np.linalg.norm(a - b, axis=2)
            labels = d3 < THRES[ds]
            pos = d[labels]
            neg = d[~labels]
            top1_true = int(labels[:, 0].sum())
            rec = dict(key=key, ds=ds, n_src=len(sf_m), true_src=int(true_src.sum()),
                       top1_true=top1_true, top1_prec=float(top1_true / len(sf_m)),
                       n_edges=int(labels.size), n_true_edges=int(labels.sum()),
                       auc=auc(pos, neg),
                       pos_med=float(np.median(pos)) if len(pos) else None,
                       neg_med=float(np.median(neg)) if len(neg) else None,
                       recall={k: float(np.mean([j_gt[i] in idx[i, :k] for i in np.nonzero(true_src)[0]]))
                               if true_src.any() else 0.0 for k in (8, 16, 32, 64)})
            out.append(rec)
            print(key, 'top1prec', round(rec['top1_prec'], 4), 'AUC', round(rec['auc'], 4),
                  'recall', {k: round(v, 3) for k, v in rec['recall'].items()}, flush=True)

    def agg(S):
        return dict(pairs=len(S), n_src=sum(x['n_src'] for x in S),
                    top1_true=sum(x['top1_true'] for x in S),
                    top1_prec=float(np.mean([x['top1_prec'] for x in S])),
                    auc_mean=float(np.nanmean([x['auc'] for x in S])),
                    auc_med=float(np.nanmedian([x['auc'] for x in S])),
                    recall={k: float(np.mean([x['recall'][k] for x in S])) for k in (8, 16, 32, 64)},
                    pos_med=float(np.nanmedian([x['pos_med'] for x in S if x['pos_med'] is not None])),
                    neg_med=float(np.nanmedian([x['neg_med'] for x in S if x['neg_med'] is not None])))
    payload = dict(per_dataset={ds: agg([x for x in out if x['ds'] == ds])
                                for ds in sorted(set(x['ds'] for x in out))},
                   total=agg(out), rows=out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1) + '\n')
    print(json.dumps(dict(total=payload['total'], per_dataset=payload['per_dataset']), indent=1))


if __name__ == '__main__':
    main()
