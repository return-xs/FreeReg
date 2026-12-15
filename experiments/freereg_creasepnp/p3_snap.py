"""P3: source-pixel structural snap (safe correspondence-level test).

For each MatchAnything source pixel u0, move it to the nearest source plane
boundary within r px (half-resolution plane segmentation, then back to full
resolution).  The target 3D point and confidence stay fixed; re-run the frozen
A-arm weighted PnP.  No line identity, no pose refinement, no re-association.

This is the last bounded test of the E12 hypothesis: the dense match is on the
right edge but 1-4 px off; snapping should remove that offset.

Output: output/freereg_creasepnp/p3_snap.json
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage as ndi

sys.path.insert(0, '.')
from experiments.freereg_creasepnp import common as C  # noqa: E402
from experiments.freereg_fuse2match.fuse import fuse_solve  # noqa: E402

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'
CFG = json.loads((ROOT / 'experiments/freereg_roma_fuse/tuned_config.json').read_text())


def source_edge_tree(scene, src, scale=2):
    base = ROOT / 'data/scannet' / scene
    zoe = np.load(base / 'eval/query' / f'{src}.depth.gen.npy').astype(np.float32)
    zoe[~np.isfinite(zoe) | (zoe <= 0)] = 0
    K = C.K_S.copy()
    if scale > 1:
        zoe = zoe[::scale, ::scale]
        K[:2, :] /= float(scale); K[2, 2] = 1.0
    mask, Ls, Ns, planes = C.source_edge_mask(zoe, K, min_angle=20.0)
    ys, xs = np.nonzero(mask)
    tree = cKDTree(np.stack([xs, ys], 1))
    return tree, scale


def snap_pixels(u0, tree, scale, r=6.0):
    if len(u0) == 0:
        return u0
    q = np.asarray(u0, float) / float(scale)
    d, idx = tree.query(q, k=1)
    out = np.asarray(u0, float).copy()
    ok = d <= (r / float(scale))
    if tree.data is None or len(tree.data) == 0:
        return out
    out[ok] = tree.data[idx[ok]] * float(scale)
    return out


def run_pair(e, scale, r):
    scene, src, tgt = e['pair']
    tree, s = source_edge_tree(scene, src, scale)
    u0 = np.asarray(e['u0'], float)
    u0s = snap_pixels(u0, tree, s, r=r)
    moved = float(np.mean(np.linalg.norm(u0s - u0, axis=1) > 1e-6))
    p = dict(CFG['roma'])
    T_st, info = fuse_solve(e['su'], e['tu'], e['tx'], u0s, e['u1'], e['Xma'],
                            e['conf'], e['K'], thresh=20.0, iters=p['iters'],
                            seed=p['seed'], weighted=True, stages=(10.0, 5.0),
                            bonus=p['bonus'], penalty=p['penalty'], budget=p['budget'],
                            r_src=p['r_src'], r_tgt=p['r_tgt'],
                            support_gamma=p['support_gamma'],
                            weighted_refine=p['weighted_refine'])
    out = dict(pair=[scene, src, tgt], moved=round(moved, 3), n_ma=len(u0),
               n_support=int(info.get('n_support', -1)))
    if T_st is None:
        out['snap'] = None
    else:
        rre, rte = C.pose_err(e['gt'], T_st)
        out['snap'] = dict(rre=float(rre), rte=float(rte),
                           rr=bool(rre < e['rr'][0] and rte < e['rr'][1]))
    # baseline A on the same cache
    T0, _ = fuse_solve(e['su'], e['tu'], e['tx'], u0, e['u1'], e['Xma'],
                       e['conf'], e['K'], thresh=20.0, iters=p['iters'],
                       seed=p['seed'], weighted=True, stages=(10.0, 5.0),
                       bonus=p['bonus'], penalty=p['penalty'], budget=p['budget'],
                       r_src=p['r_src'], r_tgt=p['r_tgt'],
                       support_gamma=p['support_gamma'],
                       weighted_refine=p['weighted_refine'])
    if T0 is None:
        out['base'] = None
    else:
        rre, rte = C.pose_err(e['gt'], T0)
        out['base'] = dict(rre=float(rre), rte=float(rte),
                           rr=bool(rre < e['rr'][0] and rte < e['rr'][1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--src-scale', type=int, default=2)
    ap.add_argument('--radius', type=float, default=6.0)
    ap.add_argument('--out', default='p3_snap.json')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    if args.limit:
        data = data[:args.limit]
    rows = []
    for e in data:
        try:
            r = run_pair(e, args.src_scale, args.radius)
        except Exception as ex:  # noqa: BLE001
            print('ERR', e['pair'], repr(ex), flush=True)
            r = dict(pair=e['pair'], error=repr(ex))
        rows.append(r)
        print(json.dumps(r), flush=True)
    json.dump(rows, open(OUT / args.out, 'w'), indent=1)
    okb = [r for r in rows if r.get('base')]
    oks = [r for r in rows if r.get('snap')]
    print('base %d/%d  snap %d/%d' % (sum(x['base']['rr'] for x in okb), len(okb),
                                      sum(x['snap']['rr'] for x in oks), len(oks)))
    print('saved', OUT / args.out)


if __name__ == '__main__':
    main()
