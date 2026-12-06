"""Cache-only diagnostic: is the FCGF geometric branch the bottleneck?

On 24 pool-missing pairs, using existing features (no Utonia, no training):
  IMG   image diffusion features only
  GEO   FCGF geometric features only
  FUSE  current 0.5/0.5 concatenation
  IDEA  image + ideal geometry cost (GT labels, diagnostic only)
  IGEO  ideal geometry only (diagnostic upper bound)

Each arm: mutual NN -> tau=0.3 prune -> same RANSAC/PnP. GT only for scoring
and for the ideal-geometry diagnostic.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from experiments.freereg_anchor import benchmark  # noqa: E402
from experiments.freereg_geometry_fusion.pilot import RGB, DEPTH, feature_path, select_pairs  # noqa: E402
from experiments.freereg_scale_prune.scale_prune import prune_edges  # noqa: E402
from tools.pose import ransacor  # noqa: E402
from utils.r_eval import compute_T_err  # noqa: E402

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


def mutual(cost):
    nn1 = cost.argmin(1)
    nn0 = cost.argmin(0)
    idx = np.arange(len(nn1))
    keep = nn0[nn1] == idx
    return np.stack([idx[keep], nn1[keep]], 1)


def solve(cfg, s_xyz, t_xyz, edges):
    edges = np.asarray(edges, np.int64)
    if len(edges) < 5:
        return dict(n=len(edges), ok=False)
    kept, scale, _ = prune_edges(edges, s_xyz, t_xyz, tau=0.3, seed=2929)
    s2 = s_xyz * (scale if scale != 1.0 else 1.0)
    try:
        _, T = ransacor(cfg.reg.ransac.zoe_ird, iters=cfg.reg.ransac.iters).run(
            s2, t_xyz, kept, scaling=True)
    except Exception as e:
        return dict(n=len(kept), ok=False, err=repr(e)[:80])
    return dict(n=len(kept), ok=False, T=T)


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind='mergesort')
    ranks = np.empty(len(allv), float)
    ranks[order] = np.arange(len(allv))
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
        print(ds, 'pool-missing', len(fails), 'sampled', len(take), flush=True)
        for r in take:
            key = r['key']
            if key not in pairs:
                continue
            t0 = time.time()
            p = pairs[key]
            stage = ROOT / STAGE[ds]
            s = torch.load(feature_path(stage, None, p, p.query), map_location='cpu')
            t = torch.load(feature_path(stage, None, p, p.target), map_location='cpu')
            for item, frame in ((s, p.query), (t, p.target)):
                item['to_fn'] = str(feature_path(stage, None, p, frame))
            pm = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
            sf, tf = pm.feature_pca_and_aggregate(s, t, p.query, p.target)
            smask = pm.match_mask('rgb', s)
            tmask = pm.match_mask('dpt', t)
            if len(smask) < 5 or len(tmask) < 5:
                continue
            # image-only and geometry-only feature blocks
            def feat_block(ls, item, kind, mask):
                if kind == 'img':
                    w, h = (cfg.meta.rgb_size if item is s else cfg.meta.dpt_size)
                    uv = item['rgb_kpts_uv'] if item is s else item['dpt_kpts_uv']
                    fmap = torch.nn.functional.interpolate(
                        ls[0][None], (h, w), mode='bilinear', align_corners=True)[0]
                    f = fmap[:, uv[:, 1], uv[:, 0]].T
                else:
                    f = ls[1]
                f = f.float()
                f = f / (torch.norm(f, dim=-1, keepdim=True) + 1e-5)
                return f[mask]

            x_img, y_img = feat_block(sf, s, 'img', smask), feat_block(tf, t, 'img', tmask)
            x_geo, y_geo = feat_block(sf, s, 'geo', smask), feat_block(tf, t, 'geo', tmask)
            x_fus = pm.feature_merge_on_kpts(sf, s, 'rgb')[smask].float()
            y_fus = pm.feature_merge_on_kpts(tf, t, 'dpt')[tmask].float()
            s_xyz = np.asarray(s['rgb_kpts_xyz'], float)
            t_xyz = np.asarray(t['dpt_kpts_xyz'], float)
            gt = benchmark.ground_truth(p, cfg)
            s_xyz_t = s_xyz @ gt[:3, :3].T + gt[:3, 3]
            d3 = np.linalg.norm(s_xyz_t[:, None, :] - t_xyz[None, :, :], axis=2) if len(s_xyz) * len(t_xyz) < 4e7 else None
            if d3 is None:
                # chunked true flag for very large pairs
                true = np.zeros((len(s_xyz), len(t_xyz)), bool)
                for i0 in range(0, len(s_xyz), 512):
                    true[i0:i0 + 512] = np.linalg.norm(
                        s_xyz_t[i0:i0 + 512, None, :] - t_xyz[None, :, :], axis=2) < THRES[ds]
            else:
                true = d3 < THRES[ds]
            true = true[np.asarray(smask)][:, np.asarray(tmask)]

            def norm(C):
                return (C - C.mean()) / (C.std() + 1e-9)

            def evaluate(C, name):
                edges = mutual(C)
                g_src = np.asarray(smask)[edges[:, 0]]
                g_tgt = np.asarray(tmask)[edges[:, 1]]
                r2 = solve(cfg, s_xyz, t_xyz, np.stack([g_src, g_tgt], 1))
                ok = False
                if r2.get('T') is not None:
                    try:
                        rre, rte = compute_T_err(gt, r2['T'])
                        ok = bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres)
                        r2.update(rre=float(rre), rte=float(rte))
                    except Exception:
                        pass
                r2.pop('T', None)
                r2['ok'] = bool(ok)
                r2['n_edges'] = int(len(edges))
                # AUC on all source-target pairs is too large; use mutual edges' labels
                lab = true[edges[:, 0], edges[:, 1]] if len(edges) else np.zeros(0, bool)
                r2['true_mutual'] = int(lab.sum())
                return r2

            C_img = torch.cdist(x_img, y_img, p=2).numpy()
            C_geo = torch.cdist(x_geo, y_geo, p=2).numpy()
            C_fus = torch.cdist(x_fus, y_fus, p=2).numpy()
            # ideal geometry: 0 for GT-true, 1 for false, tiny descriptor tie-break
            C_ideal = (~true).astype(np.float32) + 1e-3 * norm(C_fus).astype(np.float32)
            C_iimg = 0.5 * norm(C_img) + 0.5 * C_ideal
            rec = dict(key=key, ds=ds, n_src=int(len(smask)), n_tgt=int(len(tmask)),
                       true_pairs=int(true.sum()), arms={})
            for name, C in (('IMG', C_img), ('GEO', C_geo), ('FUSE', C_fus),
                            ('IGEO', C_ideal), ('IIMG', C_iimg)):
                rec['arms'][name] = evaluate(C, name)
            rec['seconds'] = round(time.time() - t0, 2)
            out.append(rec)
            print(key, {k: int(v['ok']) for k, v in rec['arms'].items()}, flush=True)

    def agg(S):
        names = ['IMG', 'GEO', 'FUSE', 'IGEO', 'IIMG']
        return dict(pairs=len(S), ok={n: sum(x['arms'][n]['ok'] for x in S) for n in names},
                    n_edges={n: int(np.mean([x['arms'][n]['n_edges'] for x in S])) for n in names})
    payload = dict(per_dataset={ds: agg([x for x in out if x['ds'] == ds])
                                for ds in sorted(set(x['ds'] for x in out))},
                   total=agg(out), rows=out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1) + '\n')
    print(json.dumps(dict(total=payload['total'], per_dataset=payload['per_dataset']), indent=1))


if __name__ == '__main__':
    main()
