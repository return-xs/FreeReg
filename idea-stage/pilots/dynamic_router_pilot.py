"""Pilot: can a training-free per-pair gate choose the right selector/expert?

Existing evidence on the full datasets is domain-split: ScanNet wants the render
score, KITTI-DC wants sparse inlier mass. This pilot asks whether a gate built
from cues available *before* ground truth can route each pair to the right
expert, and whether it can also decide when the dense matcher is needed.

For every sampled pair it recomputes, from the saved candidates only:
  - per-candidate render score, sparse mass, cross-source support
  - each expert's pick and whether it is correct (GT is label/evaluation only)
  - cues: depth statistics, edge counts, score margins, support

Pairs are processed in parallel by scene; ScanNet is strided to a sample while
KITTI-DC (342 pairs) is used in full.
"""
import argparse
import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from freereg_anchor import benchmark
from freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from freereg_geometry_fusion.pilot import select_pairs
from freereg_renderverify.render_score import improved_score, load_cloud
from freereg_renderverify.candidates import matcher_edges
from freereg_dynamic.scene_profile import fair_sparse_scores
from freereg_roma_fuse.pipeline import CONFIG as TUNED
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
CAND = None
PAIRS = None
CFG = {}
CACHE = None
INDEX = {}


def pose_dist(Ta, Tb):
    D = np.linalg.inv(Ta) @ Tb
    ang = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
    return ang, float(np.linalg.norm(D[:3, 3]))


def init(cand_path, split, ds_list):
    global CAND, PAIRS, CFG
    enable_pose_fix()
    CAND = json.loads(Path(cand_path).read_text())
    global CACHE, INDEX
    with open(ROOT / 'output/matchanything/strict_full_cache_roma.pkl', 'rb') as f:
        CACHE = pickle.load(f)
    INDEX = {(ds, tuple(r['pair'])): r for ds, rows in CACHE.items() for r in rows}
    PAIRS = {}
    for ds in ds_list:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        CFG[ds] = cfg
        for p in select_pairs(cfg, split):
            PAIRS[f'{ds}|{p.scene.name}|{p.query}|{p.target}'] = p


def work(key):
    rec = CAND[key]
    if not rec['candidates']:
        return None
    ds, scene, q, t = key.split('|')
    p, cfg = PAIRS[key], CFG[ds]
    gt = benchmark.ground_truth(p, cfg)
    rr = (cfg.eval.rr.r_thres, cfg.eval.rr.t_thres)
    stage = ROOT / f'output/freereg_da3/strict-full-{ds}'
    s = torch.load(stage / scene / 'feat' / (q + '.feat.pth'), map_location='cpu')
    tt = torch.load(stage / scene / 'feat' / (t + '.feat.pth'), map_location='cpu')
    zs = np.load(s['zoe_fn']).astype(np.float64)
    K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
    Kt = np.asarray(cfg.meta.dpt_intrinsic, np.float64)
    dpath = tt['dpt_fn'].replace('.dense.depth.png', '.depth.png')
    cloud = load_cloud(dpath, Kt, cfg.meta.dpt_scale)
    from PIL import Image
    raw = np.array(Image.open(dpath)).astype(np.float64)
    cs = []
    for c in rec['candidates']:
        T = np.asarray(c['T'], np.float64)
        if not valid_pose(T):
            continue
        sc = improved_score(T, cloud, K, zs, grid=2, tiles=4, margin=0.10,
                            viol_w=0.0)['score']
        rre, rte = compute_T_err(gt, T)
        cs.append(dict(T=T, arm=c['arm'], src=c.get('src', c['arm']),
                       seed=int(c['seed']), sparse=0.0,
                       n_inl=int(c['n_inl']), render=sc, rre=float(rre),
                       rte=float(rte), ok=bool(rre < rr[0] and rte < rr[1])))
    if not cs:
        return None
    edge = INDEX.get((ds, (scene, q, t)))
    if edge is not None:
        par = TUNED['roma']
        u0, u1, Xma, _ = matcher_edges(edge, 'roma', par['conf'], par['cap'])
        fair = fair_sparse_scores([c['T'] for c in cs], edge['su'], edge['tu'],
                                  u0, u1, edge['tx'], Xma, K)
        for c, f in zip(cs, fair):
            c['sparse'] = float(f)
    n = len(cs)
    sup = np.zeros(n, int)
    for i in range(n):
        srcs = set()
        for j in range(n):
            if i == j:
                continue
            a, d = pose_dist(cs[i]['T'], cs[j]['T'])
            if a < 5.0 and d < 0.10:
                srcs.add(cs[j]['src'])
        srcs.discard(cs[i]['src'])
        sup[i] = 1 + len(srcs)
    rend = [c['render'] for c in cs]
    sparse = [c['sparse'] for c in cs]
    pick = dict(sparse=int(np.argmax(sparse)), render=int(np.argmin(rend)),
                consensus=int(min([i for i in range(n) if sup[i] == sup.max()],
                                  key=lambda i: rend[i])))
    combo = [rend[i] - 0.02 * np.log1p(sup[i]) for i in range(n)]
    pick['combo'] = int(np.argmin(combo))

    def margin(scores, best, larger):
        vals = []
        for i, c in enumerate(cs):
            if i == best:
                continue
            a, d = pose_dist(cs[best]['T'], c['T'])
            if a < 5.0 and d < 0.10:
                continue
            vals.append(scores[i])
        if not vals:
            return 0.0
        return float(scores[best] - max(vals) if larger else min(vals) - scores[best])

    fr_idx = [i for i, c in enumerate(cs) if c['src'] in ('fr', 'fr_tau0.2')]
    fr_pool = dict(sparse_ok=False, render_ok=False, combo_ok=False)
    if fr_idx:
        fr_sparse = max(fr_idx, key=lambda i: sparse[i])
        fr_render = min(fr_idx, key=lambda i: rend[i])
        cand_combo = [rend[i] - 0.02 * np.log1p(sup[i]) for i in fr_idx]
        fr_combo = fr_idx[int(np.argmin(cand_combo))]
        fr_pool = dict(sparse_ok=cs[fr_sparse]['ok'], render_ok=cs[fr_render]['ok'],
                       combo_ok=cs[fr_combo]['ok'],
                       best_render=float(rend[fr_render]))
    row = dict(key=key, ds=ds, scene=scene, n=n,
               log_depth=float(np.log(np.median(zs[zs > 0]) + 1e-6)),
               depth_p95=float(np.percentile(zs[zs > 0], 95)),
               target_valid=float((raw > 0).mean()),
               edge_max=float(max(c['n_inl'] for c in cs)),
               arm_frac=float(np.mean([c['arm'].startswith('fuse_') for c in cs])),
               render_best=float(rend[pick['render']]),
               render_margin=margin(rend, pick['render'], larger=False),
               sparse_best=float(sparse[pick['sparse']]),
               sparse_margin=margin(sparse, pick['sparse'], larger=True),
               sup_best=int(sup.max()),
               experts={k: dict(arm=cs[i]['arm'], ok=cs[i]['ok'],
                                rre=cs[i]['rre'], rte=cs[i]['rte'])
                        for k, i in pick.items()},
               fr_pool=fr_pool,
               picks={k: int(v) for k, v in pick.items()},
               cands=[[float(c['render']), float(c['sparse']), int(sup[i]),
                       int(c['ok']), c['src']] for i, c in enumerate(cs)],
               oracle_fr=bool(any(cs[i]['ok'] for i in fr_idx)),
               oracle_full=bool(any(c['ok'] for c in cs)))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', default='full')
    ap.add_argument('--candidates', required=True)
    ap.add_argument('--scannet-limit', type=int, default=1200)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    keys = list(json.loads(Path(args.candidates).read_text()))
    sc = [k for k in keys if k.startswith('scannet|')]
    ki = [k for k in keys if k.startswith('kitti|')]
    stride = max(1, len(sc) // max(1, args.scannet_limit))
    sc = sc[::stride][:args.scannet_limit]
    keys = sc + ki
    print('sample pairs', len(keys), flush=True)
    with Pool(args.workers, initializer=init,
              initargs=(args.candidates, args.split, ['scannet', 'kitti'])) as pool:
        rows = [r for r in pool.map(work, keys, chunksize=4) if r]
    Path(args.out).write_text(json.dumps(rows) + '\n')
    print('rows', len(rows))
    for k in ('sparse', 'render', 'consensus', 'combo'):
        print(k, sum(r['experts'][k]['ok'] for r in rows))
    print('oracle fr', sum(r['oracle_fr'] for r in rows),
          'full', sum(r['oracle_full'] for r in rows))


if __name__ == '__main__':
    main()
