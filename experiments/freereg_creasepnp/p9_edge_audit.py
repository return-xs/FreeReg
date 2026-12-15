"""P9 edge audit: are the finite creases real 3D contacts with independent support?

Review requirements:
  - 3D contact gap between the two planes (not just 2D label adjacency)
  - line-fit residual
  - support restricted to the finite segment range
  - support points must exclude the boundary band used to fit the line
This prints a per-crease table and saves JSON.  No GT.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '.')
from experiments.freereg_creasepnp import common as C  # noqa: E402
from experiments.freereg_creasepnp.p0_connected_creases import (  # noqa: E402
    segment_components, adjacent_pairs)
from experiments.freereg_creasepnp.common import K_T  # noqa: E402


def backproject(D, K):
    H, W = D.shape
    v, u = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    return np.stack([(u - K[0, 2]) / K[0, 0] * D,
                     (v - K[1, 2]) / K[1, 1] * D, D], -1)

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'


def main():
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    rows = []
    for idx in (23, 0):
        e = data[idx]; scene, src, tgt = e['pair']
        A = C.load_assets(scene, src, tgt)
        D = A['Dt']; K = C.K_T
        Cmap, comps, planes = segment_components(D, K)
        X = backproject(D, K)
        pairs = adjacent_pairs(Cmap)
        for (ia, ib), pix in pairs.items():
            if len(pix) < 25:
                continue
            a, b = comps[ia], comps[ib]
            ang = np.degrees(np.arccos(np.clip(abs(a['n'] @ b['n']), -1, 1)))
            if ang < 20:
                continue
            pts = []
            bmask = np.zeros(D.shape, bool)
            for y0, x0, y1, x1 in pix:
                bmask[y0, x0] = True; bmask[y1, x1] = True
                for y, x in ((y0, x0), (y1, x1)):
                    if np.isfinite(X[y, x]).all():
                        pts.append(X[y, x])
            P = np.asarray(pts)
            if len(P) < 25:
                continue
            c0 = P.mean(0)
            _, _, vt = np.linalg.svd(P - c0, full_matrices=False)
            d = vt[0]
            t = (P - c0) @ d
            resid = np.linalg.norm((P - c0) - np.outer(t, d), axis=1)
            t5, t95 = np.percentile(t, [5, 95])
            length = float(t95 - t5)
            if length < 0.30:
                continue
            # 3D contact gap: each boundary point should lie on both planes
            ea = np.abs(P @ a['n'] - a['d'])
            eb = np.abs(P @ b['n'] - b['d'])
            gap = float(np.median(np.maximum(ea, eb)))
            # support: exclude a 2px band around the boundary used for fitting
            band = bmask.copy()
            from scipy import ndimage as ndi
            band = ndi.binary_dilation(band, np.ones((5, 5), bool))
            ys, xs = np.nonzero((a['mask'] | b['mask']) & ~band)
            Q = X[ys, xs]
            Q = Q[np.isfinite(Q).all(1)]
            tq = (Q - c0) @ d
            inrange = (tq >= t5 - 0.05) & (tq <= t95 + 0.05)
            perp = np.linalg.norm((Q - c0) - np.outer(tq, d), axis=1)
            da = np.abs(Q @ a['n'] - a['d']); db = np.abs(Q @ b['n'] - b['d'])
            na = int((inrange & (perp < 0.02) & (da < 0.03) & (da < db)).sum())
            nb = int((inrange & (perp < 0.02) & (db < 0.03) & (db <= da)).sum())
            if min(na, nb) < 20:
                continue
            row = dict(pair=idx, ang=round(float(ang), 1), length=round(length, 3),
                       med_resid=round(float(np.median(resid)), 4),
                       rmse=round(float(np.sqrt(np.mean(resid ** 2))), 4),
                       p90_resid=round(float(np.percentile(resid, 90)), 4),
                       gap=round(gap, 4), side_a=na, side_b=nb,
                       boundary_px=int(bmask.sum()))
            rows.append(row)
            print(json.dumps(row), flush=True)
    json.dump(rows, open(OUT / 'p9_edge_audit.json', 'w'), indent=1)
    print('saved', OUT / 'p9_edge_audit.json')


if __name__ == '__main__':
    main()
