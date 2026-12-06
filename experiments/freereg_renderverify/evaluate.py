"""Evaluate pose-hypothesis selectors on saved candidates.

Selectors compared on exactly the same candidates:
  sparse    - weighted inlier mass saved with each candidate (higher is better)
  sparse_fair - inlier count of each pose on ONE common union edge set
  naive     - full-grid median relative depth error (pilot score)
  improved  - coarse grid, tile-equal log-depth error + free-space violation
  oracle    - best candidate by ground truth (diagnostic only, never a method)

Ground truth is used only for scoring and the oracle diagnostic.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from experiments.freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from experiments.freereg_renderverify.render_score import (improved_score, load_cloud,
                                               naive_score)
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'output/freereg_da3/strict-{split}-{ds}'


def score_pose(T, gt, rr):
    if not np.isfinite(T).all() or not valid_pose(T):
        return dict(rr=False, rre=float('nan'), rte=float('nan'))
    rre, rte = compute_T_err(gt, T)
    return dict(rr=bool(rre < rr[0] and rte < rr[1]), rre=float(rre), rte=float(rte))


def fair_sparse(T, uv, X, K, th=5.0):
    """Inlier count of one pose on a common edge set (higher is better)."""
    Ti = np.linalg.inv(T)
    Xs = X @ Ti[:3, :3].T + Ti[:3, 3]
    z = Xs[:, 2]
    ok = z > 1e-3
    u = np.stack([Xs[:, 0] / np.maximum(z, 1e-9) * K[0, 0] + K[0, 2],
                  Xs[:, 1] / np.maximum(z, 1e-9) * K[1, 1] + K[1, 2]], 1)
    err = np.linalg.norm(u - uv, axis=1)
    return int(np.sum((err < th) & ok))


def common_edges(roma_cache, elo_cache, ds, pair):
    """Union of FreeReg and matcher correspondences, deduplicated."""
    from experiments.freereg_roma_fuse.pipeline import CONFIG as TUNED
    from experiments.freereg_renderverify.candidates import matcher_edges
    a = [r for r in roma_cache[ds] if tuple(r['pair']) == tuple(pair)][0]
    b = [r for r in elo_cache[ds] if tuple(r['pair']) == tuple(pair)][0]
    us, Xs = [np.asarray(a['su'], float)], [np.asarray(a['tx'], float)]
    for name, rr in (('roma', a), ('eloftr', b)):
        p = TUNED[name]
        u0, _, Xma, _ = matcher_edges(rr, name, p['conf'], p['cap'])
        if len(u0):
            us.append(u0)
            Xs.append(Xma)
    uv, XX = np.vstack(us), np.vstack(Xs)
    key = np.stack([np.round(uv[:, 0], 1), np.round(uv[:, 1], 1),
                    np.round(XX[:, 0], 3), np.round(XX[:, 1], 3),
                    np.round(XX[:, 2], 3)], 1)
    _, keep = np.unique(key, axis=0, return_index=True)
    return uv[keep], XX[keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['tune', 'holdout', 'novel', 'full'], required=True)
    ap.add_argument('--candidates', type=Path, required=True)
    ap.add_argument('--grid', type=int, default=2)
    ap.add_argument('--tiles', type=int, default=4)
    ap.add_argument('--margin', type=float, default=0.10)
    ap.add_argument('--viol-w', type=float, default=0.0)
    ap.add_argument('--min-tiles', type=int, default=4)
    ap.add_argument('--reject', type=float, default=None,
                    help='reject if best improved score above this')
    ap.add_argument('--visible-only', action='store_true')
    ap.add_argument('--agg', default='trim08')
    ap.add_argument('--use-dense', action='store_true')
    ap.add_argument('--datasets', default='scannet,kitti',
                    help='datasets in the frozen full-pair denominator')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    cand = json.loads(args.candidates.read_text())
    from experiments.freereg_renderverify import pairset
    if args.split == 'full' and pairset.MANIFEST.is_file():
        m = pairset.load()
        keep = set(args.datasets.split(','))
        cand = {k: v for k, v in cand.items() if v['dataset'] in keep}
        cand = pairset.fill_missing(cand, m, [ds for ds in keep if ds in m])
    import pickle
    caches = {}
    for name in ('roma', 'eloftr'):
        path = ROOT / f'output/matchanything/strict_{args.split}_cache_{name}.pkl'
        with open(path, 'rb') as f:
            caches[name] = pickle.load(f)
    from experiments.freereg_anchor import benchmark
    from experiments.freereg_geometry_fusion.pilot import select_pairs
    pairs = {}
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        for p in select_pairs(cfg, args.split):
            pairs[(ds, p.scene.name, p.key[1], p.key[2])] = (p, cfg)
    results = {}
    for key, rec in cand.items():
        ds = rec['dataset']
        if not rec['candidates']:
            results[key] = dict(pair=rec['pair'], dataset=ds, n=0,
                                methods={}, any_ok=False)
            continue
        p, cfg = pairs[(ds, rec['pair'][0], rec['pair'][1], rec['pair'][2])]
        gt = benchmark.ground_truth(p, cfg)
        row_rr = (cfg.eval.rr.r_thres, cfg.eval.rr.t_thres)
        stage = ROOT / STAGE.format(split=args.split, ds=ds)
        q = torch.load(stage / p.scene.name / 'feat' / (p.query + '.feat.pth'),
                       map_location='cpu')
        t = torch.load(stage / p.scene.name / 'feat' / (p.target + '.feat.pth'),
                       map_location='cpu')
        zs = np.load(q['zoe_fn']).astype(np.float64)
        K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
        Kt = np.asarray(cfg.meta.dpt_intrinsic, np.float64)
        dpt_fn = t['dpt_fn']
        if not args.use_dense:
            dpt_fn = dpt_fn.replace('.dense.depth.png', '.depth.png')
        cloud = load_cloud(dpt_fn, Kt, cfg.meta.dpt_scale)
        import os
        if os.environ.get('RV_DEBUG') == ':'.join([p.scene.name, p.query, p.target]):
            print('DBG meta', 'zs', zs.shape, 'zs00', float(zs[0, 0]), 'cloud', cloud.shape, 'K', K.tolist(), 'dpt', dpt_fn, flush=True)
        union_uv, union_X = common_edges(caches['roma'], caches['eloftr'], ds, rec['pair'])
        scored = []
        for c in rec['candidates']:
            T = np.asarray(c['T'])
            if not valid_pose(T):
                continue
            nv = naive_score(T, cloud, K, zs)
            iv = improved_score(T, cloud, K, zs, grid=args.grid, tiles=args.tiles,
                                margin=args.margin, min_tiles=args.min_tiles,
                                viol_w=args.viol_w,
                                visible_only=args.visible_only, agg=args.agg)
            out = dict(arm=c['arm'], seed=c['seed'], sparse=c['sparse'],
                       n_inl=c['n_inl'], naive=nv['score'], improved=iv['score'],
                       support=iv['tiles_ok'], viol=iv['viol'], occ=iv['occ'],
                       sparse_fair=fair_sparse(T, union_uv, union_X, K))
            out.update(score_pose(T, gt, row_rr))
            scored.append(out)
            import os
            if os.environ.get('RV_DEBUG') == ':'.join([p.scene.name, p.query, p.target]):
                print('DBG', c['arm'], c['seed'], 'improved', round(iv['score'], 5),
                      'tiles', iv['tiles_ok'], 'naive', round(nv['score'], 5),
                      'T00', round(float(T[0, 0]), 5), 'T03', round(float(T[0, 3]), 4), flush=True)
        if not scored:
            results[key] = dict(pair=rec['pair'], dataset=ds, n=0,
                                methods={}, any_ok=False)
            continue
        methods = {}
        for name, keyname, pick_max in (('sparse', 'sparse', True),
                                        ('sparse_fair', 'sparse_fair', True),
                                        ('naive', 'naive', False),
                                        ('improved', 'improved', False)):
            best = (max if pick_max else min)(scored, key=lambda x: x[keyname])
            if name == 'improved' and args.reject is not None and best['improved'] > args.reject:
                methods[name] = dict(arm=best['arm'], seed=best['seed'],
                                     score=best['improved'], rr=False,
                                     rre=float('nan'), rte=float('nan'), rejected=True)
            else:
                methods[name] = dict(arm=best['arm'], seed=best['seed'],
                                     score=best[keyname], rr=best['rr'],
                                     rre=best['rre'], rte=best['rte'], rejected=False)
        # fixed single-candidate baselines
        for arm, seed in (('fr', 0), ('fuse_roma', 0), ('fuse_eloftr', 0)):
            got = [x for x in scored if x['arm'] == arm and x['seed'] == seed]
            if got:
                methods[f'{arm}_s{seed}'] = dict(arm=arm, seed=seed,
                                                 score=got[0]['sparse'],
                                                 rr=got[0]['rr'], rre=got[0]['rre'],
                                                 rte=got[0]['rte'])
        oks = [x for x in scored if x['rr']]
        oracle = min(oks, key=lambda x: x['improved']) if oks else None
        methods['oracle'] = dict(arm=oracle['arm'], seed=oracle['seed'],
                                 rr=True, rre=oracle['rre'], rte=oracle['rte']) if oracle else dict(rr=False)
        results[key] = dict(pair=rec['pair'], dataset=ds, n=len(scored),
                            methods=methods, any_ok=bool(oracle))
        print(ds, rec['pair'], {k: v['rr'] for k, v in methods.items()}, flush=True)
    summary = {}
    n_all = len(results)
    for name in ('fr_s0', 'fuse_roma_s0', 'fuse_eloftr_s0', 'sparse',
                 'sparse_fair', 'naive', 'improved', 'oracle'):
        present = [r['methods'][name] for r in results.values() if name in r['methods']]
        ok = [x for x in present if x['rr']]
        # missing candidate arm counts as a failure, so denominators are comparable
        summary[name] = dict(rr=sum(x['rr'] for x in present), n=n_all,
                             n_present=len(present),
                             rre=float(np.mean([x['rre'] for x in ok])) if ok else 0.0,
                             rte=float(np.mean([x['rte'] for x in ok])) if ok else 0.0)
    out = dict(summary=summary, rows=results, params=dict(
        grid=args.grid, tiles=args.tiles, margin=args.margin,
        viol_w=args.viol_w, min_tiles=args.min_tiles, reject=args.reject,
        use_dense=args.use_dense))
    args.out.write_text(json.dumps(out, indent=1) + '\n')
    for k, v in summary.items():
        print(k, v)


if __name__ == '__main__':
    main()
