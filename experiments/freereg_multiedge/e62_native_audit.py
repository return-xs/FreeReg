"""E62: density / depth / edge audit of the cloud's OWN view.

The cloud is already in its frame's camera coordinates, so its own view is the
identity projection with the dataset K.  This script asks whether that view is
good enough to be a *primary* structural input, using the sensor depth of the
**same frame** (`depth_<cloud_idx>.png`) as a dense, evaluation-only reference
(median |dz| between the cloud and that depth is 8 mm on pair 0).

Arms (same 7 pairs / 5 scenes):
  A  sparse z-buffer, 1 px per point  (640x480 and 160x120)
  B  E22b global linear interpolation (griddata) at 160x120
  C  160x120 + depth-gated 1 px splat (no fill across a jump > max(5 cm, 4 % z))
  D  3-D cldn / cld2 projected to the native plane (reference for the 3-D route)

Metrics: valid-depth coverage, median/p90 |z - z_ref|, median z/z_ref, exact
1 %-budget edge recall (sil @1 px, crease @2 px at 160x120), precision, timing.

Outputs `e62_native_audit.json`.
"""
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')

from experiments.freereg_multiedge.channels import cloud_channels  # noqa: E402
from experiments.freereg_multiedge.common import pair_meta  # noqa: E402
from experiments.freereg_multiedge.reference import build_reference, reference_points  # noqa: E402

I4 = np.eye(4)


def native_depth(cloud, K, H, W, splat=1):
    z = cloud[:, 2]
    u = np.round(K[0, 0] * cloud[:, 0] / np.maximum(z, 1e-6) + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * cloud[:, 1] / np.maximum(z, 1e-6) + K[1, 2]).astype(int)
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    dmin = np.full((H, W), np.inf, np.float32)
    for du in range(-splat, splat + 1):
        for dv in range(-splat, splat + 1):
            uu = np.clip(u[ok] + du, 0, W - 1); vv = np.clip(v[ok] + dv, 0, H - 1)
            np.minimum.at(dmin, (vv, uu), z[ok])
    dmin[~np.isfinite(dmin)] = 0.0
    return dmin


def gated_fill(d, z_floor=0.05, rel=0.04, iters=2):
    """Fill 1-px holes only where the neighbour depth agrees within max(5 cm, 4 % z)."""
    out = d.copy()
    H, W = d.shape
    for _ in range(iters):
        start = out.copy()
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                if du == 0 and dv == 0:
                    continue
                src = np.zeros_like(start)
                y0, y1 = max(0, -dv), H - max(0, dv)
                x0, x1 = max(0, -du), W - max(0, du)
                src[y0:y1, x0:x1] = start[y0 + dv:y1 + dv, x0 + du:x1 + du]
                valid = src > 0
                empty = out <= 0
                ref = np.where(out > 0, out, src)
                gate = np.abs(src - ref) <= np.maximum(z_floor, rel * np.minimum(src, ref))
                take = valid & (empty | (gate & (src < out)))
                out[take] = src[take]
    return out


def gated_fill_once(d, z_floor=0.05, rel=0.04):
    """One round, 4-neighbourhood, original observations only.

    An empty pixel is filled only if >= 2 original neighbours agree within
    max(5 cm, 4 % z) (the min of the agreeing pair).  No filled pixel is ever
    used as a source, so foreground cannot creep outward.
    """
    H, W = d.shape
    S = []
    for du, dv in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        s = np.zeros_like(d)
        y0, y1 = max(0, -dv), H - max(0, dv)
        x0, x1 = max(0, -du), W - max(0, du)
        s[y0:y1, x0:x1] = d[y0 + dv:y1 + dv, x0 + du:x1 + du]
        S.append(s)
    S = np.stack(S)
    V = S > 0
    cnt = V.sum(0)
    mn = np.where(V, S, np.inf).min(0)
    mx = np.where(V, S, -np.inf).max(0)
    agree = (cnt >= 2) & ((mx - mn) <= np.maximum(z_floor, rel * mn))
    out = d.copy()
    take = (out <= 0) & agree
    out[take] = mn[take]
    return out


def griddata_fill(d, cap=20.0):
    H, W = d.shape
    ys, xs = np.nonzero(d > 0)
    if len(ys) < 8:
        return d.copy()
    gy, gx = np.mgrid[0:H, 0:W]
    g = griddata((xs, ys), d[ys, xs], (gx, gy), method='linear')
    g = np.where(np.isfinite(g) & (g > 0.05) & (g < cap), g, 0.0)
    out = d.copy()
    m = (out <= 0) & (g > 0)
    out[m] = g[m]
    return out


def d3d_map(d):
    g = np.log(np.maximum(d, 1e-6))
    gx = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    s = np.hypot(gx, gy)
    s[d <= 0] = 0
    return s


def top_coords(score, valid, frac=0.01):
    cand = np.nonzero(valid.ravel())[0]
    n = max(1, int(round(frac * score.size)))
    n = min(n, len(cand))
    vals = score.ravel()[cand]
    k = np.argpartition(vals, -n)[-n:]
    ys, xs = np.unravel_index(cand[k], score.shape)
    return np.stack([xs, ys], 1).astype(np.float32)


def recall_at(ref_xy, top_xy, tol):
    if len(ref_xy) == 0 or len(top_xy) == 0:
        return 0.0
    dd, _ = cKDTree(top_xy).query(ref_xy, k=1)
    return float((dd <= tol).mean())


def depth_stats(d, dref):
    valid = dref > 0
    both = valid & (d > 0)
    if both.sum() < 10:
        return dict(cov=0.0, med=np.nan, p90=np.nan, ratio=np.nan)
    e = np.abs(d[both] - dref[both])
    return dict(cov=float((d[valid] > 0).mean()), med=float(np.median(e)),
                p90=float(np.percentile(e, 90)),
                ratio=float(np.median(d[both] / dref[both])))


def main():
    rows = []
    for pi in range(7):
        p, base, T = pair_meta(pi)
        cloud = np.load(base / p['cloud'])
        K = np.loadtxt(base / 'camera-intrinsics.txt')
        H, W = 480, 640
        ci = p['cloud'].split('_')[-1].split('.')[0]
        dref = np.array(Image.open(base / f'depth_{ci}.png')).astype(np.float32) / 1000.0
        dref[dref < 0.05] = 0

        Pnat = dict(cloud=cloud, K=K, T=I4, depth=dref,
                    image=np.zeros((H, W, 3), np.uint8))
        t0 = time.time()
        ref = build_reference(Pnat)
        uvr, nnr, typer, _ = reference_points(ref)
        t_ref = time.time() - t0

        t0 = time.time()
        dA640 = native_depth(cloud, K, H, W, 1)
        t_render = time.time() - t0

        S = int(os.environ.get('E62_SCALE', '4'))
        Hs, Ws = H // S, W // S
        K4 = K.copy(); K4[0, 0] /= S; K4[1, 1] /= S; K4[0, 2] = Ws / 2; K4[1, 2] = Hs / 2
        dref4 = dref[S // 2::S, S // 2::S][:Hs, :Ws]
        arms = {}
        arms['A_sparse'] = native_depth(cloud, K4, Hs, Ws, 1)
        arms['B_griddata'] = griddata_fill(arms['A_sparse'])
        arms['C_gated'] = gated_fill(arms['A_sparse'])
        arms['C1_gated_once'] = gated_fill_once(arms['A_sparse'])

        # arm D: 3-D channels in the native plane, max-pooled to 160x120
        t0 = time.time()
        ch = cloud_channels(Pnat)
        t_cld = time.time() - t0
        arms['D_cldn'] = ch['cldn'][S // 2::S, S // 2::S][:Hs, :Ws].copy()

        # reference edges in the low-resolution grid
        ref4 = uvr / S
        sel_sil = typer == 'sil'
        sel_cr = (typer == 'crease') | (typer == 'contact')

        rec = dict(pair=pi, n_pts=int(len(cloud)), t_ref=t_ref, t_render=t_render,
                   t_cld=t_cld, n_ref_sil=int(sel_sil.sum()), n_ref_crease=int(sel_cr.sum()))
        for name, d in arms.items():
            if name.startswith('D_'):
                top = top_coords(d, np.ones_like(d, bool), 0.01)
                rec[name] = dict(sil=recall_at(ref4[sel_sil], top, 1.5),
                                 crease=recall_at(ref4[sel_cr], top, 2.0),
                                 prec=float(recall_at(ref4, top, 2.0)))
                continue
            rec[name] = depth_stats(d, dref4)
            # keep the 1 % budget away from the image border / hole boundary:
            # a jump to "no depth" is not an edge and would steal the budget
            interior = cv2.erode((d > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            top = top_coords(d3d_map(d), interior, 0.01)
            rec[name].update(sil=recall_at(ref4[sel_sil], top, 1.0),
                             crease=recall_at(ref4[sel_cr], top, 2.0),
                             prec=float(recall_at(ref4, top, 2.0)))
        rec['A_full640'] = depth_stats(dA640, dref)
        rows.append(rec)
        print(f"pair{pi}: covA={rec['A_sparse']['cov']*100:5.1f}% "
              f"covC={rec['C_gated']['cov']*100:5.1f}% "
              f"medA={rec['A_sparse']['med']*100:4.1f}cm medC={rec['C_gated']['med']*100:4.1f}cm "
              f"silA={rec['A_sparse']['sil']:.2f} silC={rec['C_gated']['sil']:.2f} "
              f"crA={rec['A_sparse']['crease']:.2f} crC={rec['C_gated']['crease']:.2f} "
              f"crD={rec['D_cldn']['crease']:.2f}", flush=True)

    out = 'experiments/freereg_multiedge/e62_native_audit.json'
    if int(os.environ.get('E62_SCALE', '4')) != 4:
        out = out.replace('.json', '_s%d.json' % int(os.environ['E62_SCALE']))
    json.dump(rows, open(out, 'w'), indent=1)
    keys = ['A_sparse', 'B_griddata', 'C_gated', 'C1_gated_once', 'D_cldn']
    print('\narm        cov%   med_cm  p90_cm  ratio  sil    crease  prec')
    for k in keys:
        if k.startswith('D_'):
            r = [x[k] for x in rows]
            print(f"{k:10s}   -      -       -      -      "
                  f"{np.mean([x['sil'] for x in r]):.3f}  {np.mean([x['crease'] for x in r]):.3f}  "
                  f"{np.mean([x['prec'] for x in r]):.3f}")
        else:
            r = [x[k] for x in rows]
            print(f"{k:10s} {np.mean([x['cov'] for x in r])*100:6.1f} "
                  f"{np.mean([x['med'] for x in r])*100:6.2f} {np.mean([x['p90'] for x in r])*100:6.2f} "
                  f"{np.mean([x['ratio'] for x in r]):6.3f} "
                  f"{np.mean([x['sil'] for x in r]):.3f}  {np.mean([x['crease'] for x in r]):.3f}  "
                  f"{np.mean([x['prec'] for x in r]):.3f}")


if __name__ == '__main__':
    main()
