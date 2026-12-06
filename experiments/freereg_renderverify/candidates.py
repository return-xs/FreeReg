"""Generate and persist pose hypotheses for render-consistency evaluation.

Candidates come from FreeReg edges, each matcher's edges, and the tuned fused
edge sets, each with K fixed RANSAC seeds. Every candidate is stored with its
full 4x4 matrix, source/seed, edge count and a sparse inlier-mass score, so all
selectors can later be compared on exactly the same candidates.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from experiments.freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from experiments.freereg_fuse2match.fuse import (build_weights, cross_source_support,
                                     pose_matrix, weighted_ransac)
from experiments.freereg_pnp_hier.solve import reproj_errors, refine_stages, refine_stages_weighted
from experiments.freereg_roma_fuse.pipeline import CONFIG as TUNED
from experiments.freereg_geometry_fusion.pilot import RGB, DEPTH
from experiments.freereg_scale_prune.scale_prune import prune_edges
from pipeline.gen_match import pipeline_match

ROOT = Path(__file__).resolve().parents[2]
CACHES = {
    'roma': 'output/matchanything/strict_{split}_cache_roma.pkl',
    'eloftr': 'output/matchanything/strict_{split}_cache_eloftr.pkl',
}


def sparse_score(T, uv, X, K, w, th=5.0):
    Tts = np.linalg.inv(T)
    import cv2
    rv, _ = cv2.Rodrigues(Tts[:3, :3])
    err = reproj_errors(uv, X, K, rv, Tts[:3, 3])
    keep = err < th
    return float(w[keep].sum()), int(keep.sum())


def solve(uv, X, K, w, seed, iters, weighted_refine):
    raw, _ = weighted_ransac(uv, X, K, w, thresh=20.0, iters=iters, seed=seed)
    if raw is None:
        return None
    if weighted_refine:
        rv, tv, _ = refine_stages_weighted(uv, X, K, raw[0], raw[1], w, stages=(10.0, 5.0))
    else:
        rv, tv, _ = refine_stages(uv, X, K, raw[0], raw[1], stages=(10.0, 5.0))
    return pose_matrix(rv, tv)


def matcher_edges(r, cfg_name, conf, cap):
    m = r['conf'] >= conf
    u0, u1, Xma, cc = r['u0'][m], r['u1'][m], r['Xma'][m], r['conf'][m]
    if len(cc) > cap:
        keep = np.argsort(-cc)[:cap]
        u0, u1, Xma, cc = u0[keep], u1[keep], Xma[keep], cc[keep]
    return u0, u1, Xma, cc


def pair_candidates(r, roma, eloftr, seeds, iters):
    K = r['K']
    out = []
    # FreeReg edges
    wfr = np.ones(len(r['su']))
    for sd in seeds:
        T = solve(r['su'], r['tx'], K, wfr, sd, iters, False)
        if T is not None:
            sc, ninl = sparse_score(T, r['su'], r['tx'], K, wfr)
            out.append(dict(arm='fr', seed=sd, T=T, sparse=sc, n_inl=ninl, src='fr',
                            fallback=False))
    # Matcher-only and fused arms
    for name, cfgname, rr in (('roma', 'roma', roma), ('eloftr', 'eloftr', eloftr)):
        p = TUNED[cfgname]
        u0, u1, Xma, cc = matcher_edges(rr, cfgname, p['conf'], p['cap'])
        # A matcher-only solve needs enough edges, but the fused arm still has a
        # defined FreeReg fallback when the matcher contributes nothing.
        if len(u0) >= 6:
            wma = np.ones(len(u0))
            for sd in seeds:
                T = solve(u0, Xma, K, wma, sd, iters, False)
                if T is not None:
                    sc, ninl = sparse_score(T, u0, Xma, K, wma)
                    out.append(dict(arm=name, seed=sd, T=T, sparse=sc, n_inl=ninl,
                                    src=name, fallback=False))
        support = cross_source_support(r['su'], r['tu'], u0, u1,
                                       r_src=p['r_src'], r_tgt=p['r_tgt'])
        uv, tu, w, src = build_weights(r['su'], r['tu'], u0, u1, cc, support,
                                       bonus=p['bonus'], penalty=p['penalty'],
                                       budget=p['budget'],
                                       support_gamma=p['support_gamma'])
        X = np.vstack([r['tx'], Xma])
        # zero-support fallback: drop the matcher edges entirely. The solve then
        # reuses the FreeReg edge set, so its evidence source is FreeReg, not the
        # matcher (otherwise the same solve would vote twice).
        fallback = bool(w[len(r['su']):].sum() <= 0)
        if fallback:
            uv, w = np.asarray(r['su'], float), np.ones(len(r['su']))
            X = np.asarray(r['tx'], float)
        for sd in seeds:
            T = solve(uv, X, K, w, sd, iters, p['weighted_refine'])
            if T is not None:
                sc, ninl = sparse_score(T, uv, X, K, w)
                out.append(dict(arm=f'fuse_{name}', seed=sd, T=T, sparse=sc,
                                n_inl=ninl, src=('fr' if fallback else f'fuse_{name}'),
                                fallback=fallback))
    return out


def cfg_ds(ds):
    return gen_config(str(ROOT / 'config' / (ds + '.yaml')))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['tune', 'holdout', 'novel', 'full'], required=True)
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--iters', type=int, default=2000)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--extra-tau', type=float, default=0.0,
                    help='additional prune tau arm, e.g. 0.2')
    ap.add_argument('--datasets', default='3dmatch,kitti,scannet')
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cache-roma', type=Path, default=None,
                    help='override the correspondence cache for the roma arm')
    ap.add_argument('--cache-eloftr', type=Path, default=None,
                    help='override the correspondence cache for the eloftr arm')
    args = ap.parse_args()
    enable_pose_fix()
    roma_path = args.cache_roma or (ROOT / CACHES['roma'].format(split=args.split))
    elo_path = args.cache_eloftr or (ROOT / CACHES['eloftr'].format(split=args.split))
    with open(roma_path, 'rb') as f:
        roma = pickle.load(f)
    with open(elo_path, 'rb') as f:
        eloftr = pickle.load(f)
    # align by (dataset, pair)
    elo = {(ds, tuple(r['pair'])): r for ds, rows in eloftr.items() for r in rows}
    seeds = list(range(args.seeds))
    payload = {}
    keep = set(args.datasets.split(','))
    flat = [(ds, r) for ds, rows in roma.items() if ds in keep for r in rows]
    flat = [x for i, x in enumerate(flat) if i % args.num_shards == args.shard]
    for ds, r in flat:
        if True:
            key = (ds, tuple(r['pair']))
            rr = elo[key]
            cands = pair_candidates(r, r, rr, seeds, args.iters)
            if args.extra_tau > 0 and r.get('su02') is not None:
                K = r['K']
                su, tu, tx = (np.asarray(r[k], float) for k in ('su02', 'tu02', 'tx02'))
                for sd in seeds:
                    T = solve(su, tx, K, np.ones(len(su)), sd, args.iters, False)
                    if T is not None:
                        sc, ninl = sparse_score(T, su, tx, K, np.ones(len(su)))
                        cands.append(dict(arm=f'fr_tau{args.extra_tau}', seed=sd, T=T,
                                          sparse=sc, n_inl=ninl,
                                          src=f'fr_tau{args.extra_tau}', fallback=False))
            elif args.extra_tau > 0:
                stage = ROOT / f'output/freereg_da3/strict-{args.split}-{ds}'
                sfeat = torch.load(stage / r['pair'][0] / 'feat' / (r['pair'][1] + '.feat.pth'),
                                   map_location='cpu')
                tfeat = torch.load(stage / r['pair'][0] / 'feat' / (r['pair'][2] + '.feat.pth'),
                                   map_location='cpu')
                for it, fr in ((sfeat, r['pair'][1]), (tfeat, r['pair'][2])):
                    it['to_fn'] = str(stage / r['pair'][0] / 'feat' / (fr + '.feat.pth'))
                pm = pipeline_match(cfg_ds(ds), RGB, DEPTH, 'se3', [1, 1])
                sf, tf = pm.feature_pca_and_aggregate(sfeat, tfeat, r['pair'][1], r['pair'][2])
                fused = [pm.feature_merge_on_kpts(sf, sfeat, 'rgb'),
                         pm.feature_merge_on_kpts(tf, tfeat, 'dpt')]
                pps = pm.feature_match(sfeat, tfeat, *fused)
                kept, _, _ = prune_edges(pps, sfeat['rgb_kpts_xyz'], tfeat['dpt_kpts_xyz'],
                                         tau=args.extra_tau, seed=2929)
                su = np.asarray(sfeat['rgb_kpts_uv'])[kept[:, 0]].astype(float)
                tx = np.asarray(tfeat['dpt_kpts_xyz'])[kept[:, 1]].astype(float)
                K = r['K']
                for sd in seeds:
                    T = solve(su, tx, K, np.ones(len(su)), sd, args.iters, False)
                    if T is not None:
                        sc, ninl = sparse_score(T, su, tx, K, np.ones(len(su)))
                        cands.append(dict(arm=f'fr_tau{args.extra_tau}', seed=sd, T=T,
                                      sparse=sc, n_inl=ninl,
                                      src=f'fr_tau{args.extra_tau}', fallback=False))
            rows_out = []
            for c in cands:
                if not valid_pose(c['T']):
                    continue
                rows_out.append(dict(arm=c['arm'], seed=c['seed'],
                                     T=c['T'].tolist(), sparse=c['sparse'],
                                     n_inl=c['n_inl'],
                                     src=c.get('src', c['arm']),
                                     fallback=bool(c.get('fallback', False))))
            payload[f'{ds}|{r["pair"][0]}|{r["pair"][1]}|{r["pair"][2]}'] = dict(
                pair=r['pair'], dataset=ds, candidates=rows_out)
            print(ds, r['pair'], 'cands', len(rows_out), flush=True)
            if args.limit and len(payload) >= args.limit:
                args.out.write_text(json.dumps(payload) + '\n')
                return
    args.out.write_text(json.dumps(payload) + '\n')


if __name__ == '__main__':
    main()
