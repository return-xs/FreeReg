"""E58: element-level registration from the two structural SEGMENTATIONS.

The element is now a *planar patch* (a plane label), not a hand-designed bin:

  image : proto_planes labels  -> horizontal patches (|n.n_floor| > 0.8) whose
          offset puts them 0.3-1.2 m above the floor -> minAreaRect corners
  cloud : RANSAC planes        -> same test in the world frame -> minAreaRect
          corners in the plane basis

Two patches per side give 8 2D-3D point pairs -> SQPNP (scale-free: the image
side is in pixels, so the monocular depth scale never enters).  Pairs are
enumerated and selected by reprojection + the angle between the projected cloud
patch normal and the image plane normal.  GT is used only for scoring.
"""
import itertools
import json
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')

from experiments.freereg_elemgraph.detect_elements import floor_plane  # noqa: E402
from experiments.freereg_elemgraph.e50_detect_pipeline import pose_err  # noqa: E402
from experiments.freereg_multiedge.common import load_pair  # noqa: E402
from experiments.freereg_multiedge.planeworld import (  # noqa: E402
    cloud_planes, image_planes)


def rect_corners_3d(pts, n):
    """Oriented min-area rectangle of a planar patch -> 4 corners (3D)."""
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    e1, e2 = vt[0], vt[1]
    uv = np.stack([(pts - c) @ e1, (pts - c) @ e2], 1).astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(uv)
    box = cv2.boxPoints(((cx, cy), (w, h), ang))
    P = c[None, :] + box[:, 0:1] * e1[None, :] + box[:, 1:2] * e2[None, :]
    return P.astype(np.float64), float(w * h), (e1, e2)


def rect_corners_2d(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 40:
        return None
    pts = np.stack([xs, ys], 1).astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    if w < 8 or h < 8:
        return None
    return cv2.boxPoints(((cx, cy), (w, h), ang)).astype(np.float64), float(w * h)


def image_patch_elements(P, IP, Limg, h_lo=0.25, h_hi=1.35):
    """Horizontal image planes 0.25-1.35 m above the floor -> corner quads."""
    fl = [j for j, p in enumerate(IP) if p['floor']]
    if not fl:
        return []
    j0 = fl[0]
    n0, d0 = IP[j0]['n_c'], IP[j0]['d_c']
    out = []
    for j, p in enumerate(IP):
        if j == j0:
            continue
        if abs(float(p['n_c'] @ n0)) < 0.8:
            continue
        # distance between two parallel planes with the same normal
        dh = abs(abs(p['d_c']) - abs(d0))
        if not (h_lo < dh < h_hi):
            continue
        m = (Limg == j).astype(np.uint8)
        if m.sum() < 300:
            continue
        nc_, cc = cv2.connectedComponents(m, connectivity=8)
        for c in range(1, nc_):
            mc = cc == c
            if mc.sum() < 300:
                continue
            r = rect_corners_2d(mc)
            if r is None:
                continue
            out.append(dict(j=j, comp=c, corners=r[0], area=r[1], n=p['n_c'],
                            d=p['d_c'], h=dh, npx=int(mc.sum())))
    return out


def cloud_patch_elements(CP, h_lo=0.25, h_hi=1.35):
    fl = [j for j, p in enumerate(CP) if p['floor']]
    if not fl:
        return []
    j0 = fl[0]
    n0, d0 = CP[j0]['n_w'], CP[j0]['d_w']
    out = []
    for j, p in enumerate(CP):
        if j == j0:
            continue
        if abs(float(p['n_w'] @ n0)) < 0.8:
            continue
        dh = abs(abs(p['d_w']) - abs(d0))
        if not (h_lo < dh < h_hi):
            continue
        if len(p['pts']) < 120:
            continue
        c0 = p['pts'].mean(0)
        _, _, vt = np.linalg.svd(p['pts'] - c0, full_matrices=False)
        uv = np.stack([(p['pts'] - c0) @ vt[0], (p['pts'] - c0) @ vt[1]], 1)
        cell = 0.05
        ij = np.floor((uv - uv.min(0)) / cell).astype(int)
        grid = np.zeros((ij[:, 0].max() + 1, ij[:, 1].max() + 1), np.uint8)
        grid[ij[:, 0], ij[:, 1]] = 1
        nc_, cc = cv2.connectedComponents(grid, connectivity=8)
        for c in range(1, nc_):
            sel_g = cc[ij[:, 0], ij[:, 1]] == c
            if sel_g.sum() < 120:
                continue
            pts = p['pts'][sel_g]
            C, area, basis = rect_corners_3d(pts, p['n_w'])
            if area < 0.02 or area > 3.0:
                continue
            out.append(dict(j=j, comp=c, corners=C, area=area, n=p['n_w'],
                            d=p['d_w'], h=dh, npx=int(sel_g.sum())))
    return out


def main(pairs=None):
    pairs = pairs or list(range(7))
    rows = []
    for pi in pairs:
        P = load_pair(pi)
        H, W = P['image'].shape[:2]
        t0 = time.time()
        IP, Limg = image_planes(P)
        CP = cloud_planes(P['cloud'])
        IE = image_patch_elements(P, IP, Limg)
        CE = cloud_patch_elements(CP)
        best = None
        n_cand = 0
        for (i1, i2) in itertools.combinations(range(len(IE)), 2):
            # scale-free size compatibility between the two patches
            ratio_i = IE[i1]['area'] / max(IE[i2]['area'], 1e-9)
            for (c1, c2) in itertools.combinations(range(len(CE)), 2):
                ratio_c = CE[c1]['area'] / max(CE[c2]['area'], 1e-9)
                if not (1 / 3.0 < ratio_i / max(ratio_c, 1e-9) < 3.0):
                    continue
                for assign in ([(i1, c1), (i2, c2)], [(i1, c2), (i2, c1)]):
                    uv1, uv2 = IE[assign[0][0]]['corners'], IE[assign[1][0]]['corners']
                    X1, X2 = CE[assign[0][1]]['corners'], CE[assign[1][1]]['corners']
                    for s1 in range(4):
                        for d1 in (1, -1):
                            O1 = np.array([X1[(s1 + d1 * k) % 4] for k in range(4)])
                            for s2 in range(4):
                                for d2 in (1, -1):
                                    O2 = np.array([X2[(s2 + d2 * k) % 4] for k in range(4)])
                                    obj = np.vstack([O1, O2]); imp = np.vstack([uv1, uv2])
                                    n_cand += 1
                                    try:
                                        ok, rv, tv = cv2.solvePnP(
                                            obj, imp, P['K'], None, flags=cv2.SOLVEPNP_SQPNP)
                                    except cv2.error:
                                        continue
                                    if not ok:
                                        continue
                                    pr, _ = cv2.projectPoints(obj, rv, tv, P['K'], None)
                                    repj = float(np.mean(np.linalg.norm(pr[:, 0] - imp, axis=1)))
                                    if repj > 25:
                                        continue
                                    R, _ = cv2.Rodrigues(rv)
                                    Y = obj @ R.T + tv.ravel()
                                    if (Y[:, 2] <= 0.1).any():
                                        continue
                                    # independent check: projected cloud normal vs image normal
                                    nerr = []
                                    for (ii, cc) in assign:
                                        nc = R @ CE[cc]['n']
                                        nerr.append(np.degrees(np.arccos(np.clip(
                                            abs(nc @ IE[ii]['n']), -1, 1))))
                                    nerr = float(np.mean(nerr))
                                    score = repj + 0.5 * nerr
                                    if best is None or score < best[0]:
                                        Th = np.eye(4); Th[:3, :3] = R; Th[:3, 3] = tv.ravel()
                                        best = (score, Th, repj, nerr, assign,
                                                (s1, d1, s2, d2), len(IE), len(CE))
        if best is None:
            rows.append(dict(pair=pi, ok=False, why='no candidate', n_img=len(IE),
                             n_cld=len(CE), cands=n_cand))
            print(rows[-1], flush=True); continue
        score, Th, repj, nerr, assign, shifts, ni, nc = best
        rre, rte, rce = pose_err(P['T'], Th)
        row = dict(pair=pi, ok=True, n_img=ni, n_cld=nc, cands=n_cand,
                   repj=round(repj, 2), nerr=round(nerr, 2),
                   rre=round(rre, 2), rte=round(rte, 3), rce=round(rce, 3),
                   pass_=bool(rre <= 5 and rte <= 0.2),
                   assign=[[int(a), int(b)] for a, b in assign],
                   t=round(time.time() - t0, 1))
        rows.append(row)
        print(row, flush=True)
    ok = [r for r in rows if r.get('ok')]
    npass = sum(bool(r.get('pass_')) for r in ok)
    print('\ncoverage %d/%d  success %d/%d (of solved)' % (len(ok), len(rows), npass, len(ok)))
    if ok:
        print('RRE med %.2f  RTE med %.3f' % (np.median([r['rre'] for r in ok]),
                                              np.median([r['rte'] for r in ok])))
    json.dump(rows, open('experiments/freereg_multiedge/e58_plane_elements.json', 'w'), indent=1)


if __name__ == '__main__':
    main([int(x) for x in sys.argv[1:]] or None)
