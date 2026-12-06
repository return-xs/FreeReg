"""Evaluate Utonia vs FCGF geometry on the 24 pilot pairs (review-corrected).

- independent source / target valid masks (no elementwise intersection)
- 4-level Utonia features (486 dims), official quantitative protocol
- A_fuse reproduces the original image+FCGF merge; no per-side PCA fusion
- per-repetition success counts, paired recover/lose, separate error count
Arms: A FCGF, C Utonia, R random-init Utonia, D FCGF->486 random projection,
N Utonia with zero color/normal, C32/C128 joint PCA, A_fuse baseline fusion.
"""
import argparse
import json
import random
import sys
import types
import importlib.machinery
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

if 'wandb' not in sys.modules:
    _w = types.ModuleType('wandb')
    for _n in ('init', 'log', 'finish', 'watch', 'config'):
        setattr(_w, _n, lambda *a, **k: None)
    _w.__spec__ = importlib.machinery.ModuleSpec('wandb', None)
    sys.modules['wandb'] = _w

from pipeline.gen_match import pipeline_match  # noqa: E402

STAGE = {'3dmatch': 'output/freereg_da3/strict-full-3dmatch',
         'scannet': 'output/freereg_da3/strict-full-scannet'}
THRES = {'3dmatch': 0.3, 'scannet': 0.3}
REPS = [2929, 1234, 5678]


def norm(x):
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def pca_joint(x, y, k):
    z = np.concatenate([norm(x), norm(y)], 0)
    z = z - z.mean(0, keepdims=True)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    p = z @ vt[:k].T
    return norm(p[:len(x)]), norm(p[len(x):])


def mutual(cost):
    nn1 = cost.argmin(1)
    nn0 = cost.argmin(0)
    idx = np.arange(len(nn1))
    keep = nn0[nn1] == idx
    return np.stack([idx[keep], nn1[keep]], 1)


def solve(cfg, s_xyz, t_xyz, edges, gt, seed):
    edges = np.asarray(edges, np.int64)
    if len(edges) < 5:
        return dict(ok=False, n=len(edges), err=False)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        kept, scale, _ = prune_edges(edges, s_xyz, t_xyz, tau=0.3, seed=seed)
        if len(kept) < 5:
            return dict(ok=False, n=len(kept), err=False)
        s2 = s_xyz * (scale if scale != 1.0 else 1.0)
        _, T = ransacor(cfg.reg.ransac.zoe_ird, iters=cfg.reg.ransac.iters).run(
            s2, t_xyz, kept, scaling=True)
        rre, rte = compute_T_err(gt, T)
        ok = bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres)
        return dict(ok=ok, n=len(kept), err=False, rre=float(rre), rte=float(rte))
    except Exception as e:
        return dict(ok=False, n=len(edges), err=True, msg=repr(e)[:80])


def auc_cost(C, true, seed=0):
    pos = C[true]
    neg = C[~true]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    rng = np.random.default_rng(seed)
    if len(neg) > 200000:
        neg = neg[rng.choice(len(neg), 200000, replace=False)]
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


def rank_metrics(C, true, k=16):
    nn = C.argmin(1)
    top1 = float(true[np.arange(len(nn)), nn].mean())
    kk = min(k, C.shape[1])
    topk = np.argpartition(C, kk - 1, axis=1)[:, :kk]
    hit = true[np.arange(len(C))[:, None], topk].any(1)
    return top1, float(hit.mean())


def uniq(x):
    return len(np.unique(np.round(norm(x), 4), axis=0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pairs-dir', default='output/freereg_utonia/pairs')
    ap.add_argument('--utonia-dir', default='output/freereg_utonia/utonia_tiny')
    ap.add_argument('--random-dir', default='output/freereg_utonia/utonia_tiny_random')
    ap.add_argument('--nocolor-dir', default='output/freereg_utonia/utonia_tiny_nocolor')
    ap.add_argument('--out', default='output/freereg_utonia/pilot_24_corrected.json')
    args = ap.parse_args()

    cfgs, pairs_by_ds = {}, {}
    rows = []
    for fn in sorted(Path(args.pairs_dir).glob('*.npz')):
        ds = fn.name.split('-')[0]
        if ds not in cfgs:
            cfgs[ds] = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
            pairs_by_ds[ds] = {f'{ds}|{p.scene.name}|{p.query}|{p.target}': p
                               for p in select_pairs(cfgs[ds], 'full')}
        cfg = cfgs[ds]
        d = np.load(fn, allow_pickle=True)
        key = str(d['key'])
        gt = d['gt']
        u = np.load(Path(args.utonia_dir) / fn.name, allow_pickle=True)
        r = np.load(Path(args.random_dir) / fn.name, allow_pickle=True)
        nc = np.load(Path(args.nocolor_dir) / fn.name, allow_pickle=True)
        p = pairs_by_ds[ds][key]
        stage = ROOT / STAGE[ds]
        s = torch.load(feature_path(stage, None, p, p.query), map_location='cpu')
        t = torch.load(feature_path(stage, None, p, p.target), map_location='cpu')
        for item, frame in ((s, p.query), (t, p.target)):
            item['to_fn'] = str(feature_path(stage, None, p, frame))

        s_xyz = np.asarray(s['rgb_kpts_xyz'], float)
        t_xyz = np.asarray(t['dpt_kpts_xyz'], float)
        pm = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
        smask = np.asarray(pm.match_mask('rgb', s))
        tmask = np.asarray(pm.match_mask('dpt', t))
        svalid = np.zeros(len(s_xyz), bool)
        tvalid = np.zeros(len(t_xyz), bool)
        svalid[smask] = True
        tvalid[tmask] = True
        # independent masks; target also obeys the baseline depth-range filter
        ms = np.asarray(u['valid_s']) & np.isfinite(s_xyz).all(1) & svalid
        mt = np.asarray(u['valid_t']) & np.isfinite(t_xyz).all(1) & tvalid
        if ms.sum() < 20 or mt.sum() < 20:
            print('skip', fn.name, int(ms.sum()), int(mt.sum()))
            continue

        x_a = norm(s['rgb_gf_f'].numpy())
        y_a = norm(t['dpt_gf_f'].numpy())
        x_c = norm(u['fs'])
        y_c = norm(u['ft'])
        x_r = norm(r['fs'])
        y_r = norm(r['ft'])
        x_n = norm(nc['fs'])
        y_n = norm(nc['ft'])
        # random projection to the same 486 dims
        rng = np.random.default_rng(2026)
        proj = rng.normal(0, 1 / np.sqrt(x_a.shape[1]),
                          (x_a.shape[1], x_c.shape[1])).astype(np.float32)
        x_d = norm(x_a @ proj)
        y_d = norm(y_a @ proj)

        sf, tf = pm.feature_pca_and_aggregate(s, t, p.query, p.target)

        def img_at(fmap, item, kind):
            w, h = cfg.meta.rgb_size if kind == 'rgb' else cfg.meta.dpt_size
            uv = item['rgb_kpts_uv'] if kind == 'rgb' else item['dpt_kpts_uv']
            f = torch.nn.functional.interpolate(
                fmap[None], (h, w), mode='bilinear', align_corners=True)[0]
            f = f[:, uv[:, 1], uv[:, 0]].T.float().numpy()
            return norm(f)

        x_img = img_at(sf[0], s, 'rgb')
        y_img = img_at(tf[0], t, 'dpt')
        # original fusion rule: normalize each block, weight 0.5/0.5, concat
        x_af = np.concatenate([0.5 * x_img, 0.5 * x_a], 1)
        y_af = np.concatenate([0.5 * y_img, 0.5 * y_a], 1)
        x_cf = np.concatenate([0.5 * x_img, 0.5 * x_c], 1)
        y_cf = np.concatenate([0.5 * y_img, 0.5 * y_c], 1)

        s2, t2 = s_xyz[ms], t_xyz[mt]
        R, tt = gt[:3, :3], gt[:3, 3]
        st = s2 @ R.T + tt
        true = np.linalg.norm(st[:, None, :] - t2[None, :, :], axis=2) < THRES[ds]

        arms = {}
        for name, xg, yg in (('A', x_a[ms], y_a[mt]), ('C', x_c[ms], y_c[mt]),
                             ('R', x_r[ms], y_r[mt]), ('D', x_d[ms], y_d[mt]),
                             ('N', x_n[ms], y_n[mt]), ('IMG', x_img[ms], y_img[mt]),
                             ('A_fuse', x_af[ms], y_af[mt]), ('C_fuse', x_cf[ms], y_cf[mt])):
            arms[name] = dict(cost=torch.cdist(torch.from_numpy(xg), torch.from_numpy(yg)).numpy())
        for k in (32, 128):
            xp, yp = pca_joint(x_c[ms], y_c[mt], k)
            arms[f'C{k}'] = dict(cost=torch.cdist(torch.from_numpy(xp), torch.from_numpy(yp)).numpy())

        rec = dict(key=key, ds=ds, n_src=int(ms.sum()), n_tgt=int(mt.sum()),
                   true_pairs=int(true.sum()), arms={})
        for name, a in arms.items():
            C = a['cost']
            edges = mutual(C)
            auc = auc_cost(C, true)
            top1, topk = rank_metrics(C, true)
            reps = [solve(cfg, s2, t2, edges, gt, seed) for seed in REPS]
            rec['arms'][name] = dict(
                auc=auc, top1=top1, top16=topk,
                ok_reps=[bool(x['ok']) for x in reps],
                ok_any=bool(any(x['ok'] for x in reps)),
                ok_all=bool(all(x['ok'] for x in reps)),
                err_reps=sum(bool(x['err']) for x in reps),
                n_edges=int(len(edges)),
                n_pruned=float(np.mean([x['n'] for x in reps])))
        rec['uniq'] = dict(A=uniq(x_a[ms]) + uniq(y_a[mt]),
                           C=uniq(x_c[ms]) + uniq(y_c[mt]))
        rows.append(rec)
        print(key, rec['n_src'], rec['n_tgt'], 'uniq', rec['uniq'],
              {k: [v['ok_any'], [int(z) for z in v['ok_reps']], round(v['auc'], 3),
                   round(v['top1'], 3), v['n_edges']] for k, v in rec['arms'].items()},
              flush=True)

    def agg(S):
        names = ['A', 'C', 'R', 'D', 'N', 'C32', 'C128', 'IMG', 'A_fuse', 'C_fuse']
        return dict(
            pairs=len(S),
            ok_any={n: sum(x['arms'][n]['ok_any'] for x in S) for n in names},
            ok_all={n: sum(x['arms'][n]['ok_all'] for x in S) for n in names},
            ok_reps={n: [sum(x['arms'][n]['ok_reps'][i] for x in S) for i in range(len(REPS))]
                     for n in names},
            err={n: sum(x['arms'][n]['err_reps'] for x in S) for n in names},
            auc={n: float(np.nanmean([x['arms'][n]['auc'] for x in S])) for n in names},
            top1={n: float(np.nanmean([x['arms'][n]['top1'] for x in S])) for n in names},
            uniq={k: float(np.mean([x['uniq'][k] for x in S])) for k in ('A', 'C')})

    payload = dict(rows=rows,
                   per_dataset={ds: agg([x for x in rows if x['ds'] == ds])
                                for ds in sorted(set(x['ds'] for x in rows))},
                   total=agg(rows))
    groups = [(ds, [x for x in rows if x['ds'] == ds])
              for ds in sorted(set(x['ds'] for x in rows))] + [('total', rows)]
    for ds, S in groups:
        payload.setdefault('contrast', {})[ds] = {}
        for n in ('C', 'R', 'D', 'N', 'C32', 'C128', 'IMG', 'A_fuse', 'C_fuse'):
            payload['contrast'][ds][n] = dict(
                recover=sum(1 for x in S if x['arms'][n]['ok_any'] and not x['arms']['A']['ok_any']),
                lose=sum(1 for x in S if not x['arms'][n]['ok_any'] and x['arms']['A']['ok_any']),
                recover_reps=[sum(1 for x in S if x['arms'][n]['ok_reps'][i] and
                                  not x['arms']['A']['ok_reps'][i]) for i in range(len(REPS))],
                lose_reps=[sum(1 for x in S if not x['arms'][n]['ok_reps'][i] and
                                x['arms']['A']['ok_reps'][i]) for i in range(len(REPS))])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1) + '\n')
    print(json.dumps(dict(total=payload['total'], per_dataset=payload['per_dataset'],
                          contrast=payload['contrast']), indent=1))


if __name__ == '__main__':
    main()
