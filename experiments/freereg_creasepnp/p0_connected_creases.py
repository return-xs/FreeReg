"""P0: connected-patch finite creases + source-scale contract.

1. Target: proto_planes global labels -> split each label into 4-connected
   components -> refit each component -> adjacent component pairs -> fit a
   finite 3D line on the SHARED boundary pixels -> two-side support.
   This avoids the 'infinite plane intersection' false creases and separates
   disconnected coplanar surfaces that share a global RANSAC label.
2. Source: run plane_labels on D and c*D (c=0.5, 2.0) and check that the
   plane/boundary structure is invariant (proto_planes uses a relative
   threshold; the absolute-threshold edge path is reported separately).

No GT, no annotations. Output: output/freereg_creasepnp/p0_connected_creases.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import proto_planes as PP  # noqa: E402
from experiments.freereg_multiedge.common import backproject  # noqa: E402

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
OUT.mkdir(parents=True, exist_ok=True)


def segment_components(D, K, min_comp_px=400):
    planes, fl = PP.segment_planes(D, K, iters=1200, min_frac=0.006, max_planes=12)
    H, W = D.shape
    L = np.full((H, W), -1, np.int32)
    valid = (D > 0) & np.isfinite(D)
    pix = np.argwhere(valid)
    for j, p in enumerate(planes):
        sel = pix[p['inl']]
        L[sel[:, 0], sel[:, 1]] = j
    comps = []          # (id, label, mask, plane n,d)
    C = np.full((H, W), -1, np.int32)
    cid = 0
    for j, p in enumerate(planes):
        m = L == j
        lab, n = ndi.label(m, np.ones((3, 3)))
        for c in range(1, n + 1):
            mc = lab == c
            if mc.sum() < min_comp_px:
                continue
            ys, xs = np.nonzero(mc)
            P = backproject(D, K)[ys, xs]
            P = P[np.isfinite(P).all(1)]
            if len(P) < 50:
                continue
            cen = P.mean(0)
            _, _, vt = np.linalg.svd(P - cen, full_matrices=False)
            nrm = vt[-1]
            comps.append(dict(id=cid, label=int(j), mask=mc, n=nrm,
                              d=float(nrm @ cen), npx=int(mc.sum())))
            C[ys, xs] = cid
            cid += 1
    return C, comps, planes


def adjacent_pairs(C):
    H, W = C.shape
    pairs = {}
    for dy, dx in ((0, 1), (1, 0)):
        a = C[:H - dy, :W - dx]
        b = C[dy:, dx:]
        sel = (a >= 0) & (b >= 0) & (a != b)
        ys, xs = np.nonzero(sel)
        for y, x in zip(ys, xs):
            ia, ib = int(a[y, x]), int(b[y, x])
            if ia > ib:
                ia, ib = ib, ia
            key = (ia, ib)
            pairs.setdefault(key, []).append((y, x, y + dy, x + dx))
    return pairs


def fit_line(P):
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    d = vt[0]
    t = (P - c) @ d
    resid = np.linalg.norm((P - c) - np.outer(t, d), axis=1)
    return c, d, t, resid


def creases_from_components(D, K):
    C, comps, planes = segment_components(D, K)
    X = backproject(D, K)
    pairs = adjacent_pairs(C)
    out = []
    for (ia, ib), pix in pairs.items():
        if len(pix) < 25:
            continue
        a, b = comps[ia], comps[ib]
        ang = np.degrees(np.arccos(np.clip(abs(a['n'] @ b['n']), -1, 1)))
        if ang < 20:
            continue
        # shared boundary 3D points (both sides of the 4-neighbour pairs)
        pts = []
        for y0, x0, y1, x1 in pix:
            for y, x in ((y0, x0), (y1, x1)):
                if np.isfinite(X[y, x]).all():
                    pts.append(X[y, x])
        P = np.asarray(pts)
        if len(P) < 25:
            continue
        c0, d, t, resid = fit_line(P)
        t5, t95 = np.percentile(t, [5, 95])
        length = float(t95 - t5)
        if length < 0.30:
            continue
        # two-side support: points in each component within 2 cm of line and 3 cm of plane
        ys, xs = np.nonzero(a['mask'] | b['mask'])
        Q = X[ys, xs]
        Q = Q[np.isfinite(Q).all(1)]
        tq = (Q - c0) @ d
        perp = np.linalg.norm((Q - c0) - np.outer(tq, d), axis=1)
        near = perp < 0.02
        side_a = near & (np.abs(Q @ a['n'] - a['d']) < 0.03) & \
                 (np.abs(Q @ a['n'] - a['d']) < np.abs(Q @ b['n'] - b['d']))
        side_b = near & (np.abs(Q @ b['n'] - b['d']) < 0.03) & \
                 (np.abs(Q @ b['n'] - b['d']) <= np.abs(Q @ a['n'] - a['d']))
        na, nb = int(side_a.sum()), int(side_b.sum())
        if min(na, nb) < 20:
            continue
        out.append(dict(comp_a=int(ia), comp_b=int(ib), labels=[a['label'], b['label']],
                        ang=round(float(ang), 1), length=round(length, 2),
                        rms=round(float(np.median(resid)), 3),
                        side_a=na, side_b=nb, dir=np.round(d, 3).tolist()))
    return out, comps, C


def source_scale_contract(zoe_path, K, cs=(0.5, 2.0)):
    D = np.load(zoe_path).astype(np.float32)
    D[~np.isfinite(D) | (D <= 0)] = 0
    H, W = D.shape
    # keep the operator resolution fixed; only the depth values are scaled
    out = {}
    for c in (1.0, *cs):
        Dc = D * c
        L, planes, _ = PP.segment_planes(Dc, K, iters=600, min_frac=0.008, max_planes=10)
        Hc, Wc = Dc.shape
        lab = np.full((Hc, Wc), -1, np.int32)
        valid = (Dc > 0) & np.isfinite(Dc)
        pix = np.argwhere(valid)
        for j, p in enumerate(planes):
            sel = pix[p['inl']]
            lab[sel[:, 0], sel[:, 1]] = j
        bd = 0
        for dy, dx in ((0, 1), (1, 0)):
            a = lab[:Hc - dy, :Wc - dx]
            b = lab[dy:, dx:]
            bd += int(((a >= 0) & (b >= 0) & (a != b)).sum())
        out[str(c)] = dict(n_planes=len(planes), boundary_px=bd)
    return out


def main():
    K3 = np.array([[585, 0, 320], [0, 585, 240], [0, 0, 1]], float)
    Kk = np.array([[721.5377, 0, 609.5593], [0, 721.5377, 22.8540], [0, 0, 1]], float)
    Ks = np.array([[574.541, 0, 322.522], [0, 577.584, 238.559], [0, 0, 1]], float)
    jobs = [
        ('data/scannet', 'scene0578_01', '5', Ks, 1000.0),
        ('data/scannet', 'scene0578_01', '11', Ks, 1000.0),
        ('data/scannet', 'scene0588_02', '5', Ks, 1000.0),
        ('data/scannet', 'scene0642_02', '5', Ks, 1000.0),
        ('data/3dmatch', '7-scenes-redkitchen', '1', K3, 1000.0),
        ('data/3dmatch', 'sun3d-hotel_umd-maryland_hotel1', '1', K3, 1000.0),
        ('data/kitti_dc', '2011_09_26_drive_0005_sync', '1', Kk, 256.0),
        ('data/kitti_dc', '2011_09_26_drive_0020_sync', '1', Kk, 256.0),
    ]
    rows = []
    for root, scene, ti, K, scale in jobs:
        dp = ROOT / root / scene / 'query' / f'{ti}.dense.depth.png'
        if not dp.exists():
            dp = ROOT / root / scene / 'query' / f'{ti}.depth.png'
        D = np.array(Image.open(dp)).astype(np.float32) / scale
        D[D < 0.05] = 0
        D[D > 80] = 0
        try:
            cr, comps, C = creases_from_components(D, K)
        except Exception as e:  # noqa: BLE001
            print('ERR', scene, ti, repr(e), flush=True)
            continue
        axes = len({tuple(np.round(np.abs(c['dir']), 1)) for c in cr})
        row = dict(ds=root.split('/')[-1], scene=scene, tgt=ti,
                   n_components=len(comps), finite_creases=len(cr), axes=axes,
                   length=round(float(sum(c['length'] for c in cr)), 2),
                   both_side_ok=sum(1 for c in cr if min(c['side_a'], c['side_b']) >= 20),
                   applicable=bool(axes >= 4 and sum(c['length'] for c in cr) >= 3.0),
                   med_rms=round(float(np.median([c['rms'] for c in cr])) if cr else -1, 3))
        # source scale contract on the matching source frame
        si = '0'
        zp = ROOT / root / scene / 'eval/query' / f'{si}.depth.gen.npy'
        if zp.exists():
            try:
                row['src_scale_contract'] = source_scale_contract(str(zp), K3 if root.endswith('3dmatch') else (Kk if 'kitti' in root else Ks))
            except Exception as e:  # noqa: BLE001
                row['src_scale_contract'] = dict(error=repr(e))
        rows.append(row)
        print(json.dumps(row), flush=True)
    json.dump(rows, open(OUT / 'p0_connected_creases.json', 'w'), indent=1)
    print('saved', OUT / 'p0_connected_creases.json')


if __name__ == '__main__':
    main()
