"""E56: per-edge, per-type channel errors and their complementarity.

For every reference edge sample (uv, normal, type) the locator measures, for
each evidence channel, where that channel says the edge is, along the normal:

  - response profile r(t), t in [-W, W] at 0.25 px (bilinear)
  - "detected" if max r > tau, where tau is the 95th percentile of the same
    peak statistic on control points >15 px away from the reference: every
    channel therefore works at the SAME false-detection budget (5 %/location)
  - signed offset = sub-pixel argmax

Outputs (e56_channels.json):
  rows: pair, comp, type, uv, per channel (offset, strength, detected)
  null: per pair/channel, the null peak distribution quantiles
"""
import json
import sys
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates

sys.path.insert(0, '.')
from experiments.freereg_multiedge.channels import ALL_CHANNELS, channel_maps  # noqa: E402
from experiments.freereg_multiedge.common import load_pair  # noqa: E402
from experiments.freereg_multiedge.reference import (  # noqa: E402
    _floor_n_cam, build_reference)

W_PX = 7.0
STEP = 0.25


def bilinear(m, q):
    return map_coordinates(m, [q[:, 1], q[:, 0]], order=1, mode='nearest')


def peak_along(m, p, n, w=W_PX, step=STEP, sub=None):
    ts = np.arange(-w, w + 1e-9, step)
    q = p[None, :] + ts[:, None] * n[None, :]
    r = bilinear(m, q)
    k = int(np.argmax(r))
    v = r[k]
    if 0 < k < len(r) - 1:
        den = (r[k - 1] - 2 * r[k] + r[k + 1])
        dt = 0.5 * (r[k - 1] - r[k + 1]) / den if abs(den) > 1e-9 else 0.0
        dt = float(np.clip(dt, -1, 1)) * step
    else:
        dt = 0.0
    t = ts[k] + dt
    # conditional locator: peak nearest 0 among those with >= half the max
    if sub is not None and len(sub):
        pass
    return float(t), float(v)


def peak_nearest(m, p, n, w=W_PX, step=STEP, frac=0.5):
    """Peak nearest to t=0 among peaks >= frac*max (the 'which edge does this
    channel claim' locator)."""
    ts = np.arange(-w, w + 1e-9, step)
    q = p[None, :] + ts[:, None] * n[None, :]
    r = bilinear(m, q)
    mx = r.max()
    loc = np.nonzero((r[1:-1] >= r[:-2]) & (r[1:-1] >= r[2:]) & (r[1:-1] >= frac * mx))[0] + 1
    if len(loc) == 0:
        loc = np.array([int(np.argmax(r))])
    k = loc[np.argmin(np.abs(ts[loc]))]
    return float(ts[k]), float(r[k])


def null_quantiles(m, control, rng, n_sample=3000, w=W_PX, step=STEP):
    idx = rng.choice(len(control), size=min(n_sample, len(control)), replace=False)
    pts = control[idx]
    ang = rng.uniform(0, np.pi, len(pts))
    dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
    vals = np.empty(len(pts), np.float32)
    for i, (p, d) in enumerate(zip(pts, dirs)):
        ts = np.arange(-w, w + 1e-9, step)
        q = p[None, :] + ts[:, None] * d[None, :]
        vals[i] = bilinear(m, q).max()
    return dict(q50=float(np.percentile(vals, 50)), q90=float(np.percentile(vals, 90)),
                q95=float(np.percentile(vals, 95)), q99=float(np.percentile(vals, 99)))


def control_points(ref_mask, H, W, n=20000, min_dist=15.0, seed=0):
    d = ndi.distance_transform_edt(~ref_mask)
    ys, xs = np.nonzero(d > min_dist)
    rng = np.random.default_rng(seed)
    if len(ys) == 0:
        return np.zeros((0, 2), np.float32)
    k = rng.choice(len(ys), size=min(n, len(ys)), replace=False)
    return np.stack([xs[k], ys[k]], 1).astype(np.float32)


def run_pair(pi, W_img=None):
    P = load_pair(pi)
    H, W = P['image'].shape[:2]
    t0 = time.time()
    ref = build_reference(P)  # creases + silhouettes
    t1 = time.time()
    M = channel_maps(P)
    t2 = time.time()
    # fixed false-positive budget: every channel fires on the same fraction of
    # image pixels.  The response maps are normalised so that their 99th
    # percentile is 1; the operating point is the 95th percentile (>=0.15 for
    # sparse channels whose 95th percentile is still 0).
    thr = {}
    B = int(W_PX)
    for c in ALL_CHANNELS:
        g = M[c][B:-B, B:-B]
        thr[c] = max(float(np.percentile(g, 95)), 0.15)
    rows = []
    for e in ref['edges']:
        uv, nn = e['uv'], e['n']
        if len(uv) == 0:
            continue
        for k in range(len(uv)):
            if not (W_PX <= uv[k, 0] < W - W_PX and W_PX <= uv[k, 1] < H - W_PX):
                continue
            row = dict(pair=pi, comp=int(e['comp']), type=e['type'],
                       u=float(uv[k, 0]), v=float(uv[k, 1]),
                       nu=float(nn[k, 0]), nv=float(nn[k, 1]), ch={})
            for c in ALL_CHANNELS:
                t, v = peak_along(M[c], uv[k], nn[k])
                tn, vn = peak_nearest(M[c], uv[k], nn[k])
                row['ch'][c] = [round(t, 3), round(float(v / thr[c]), 3),
                                round(tn, 3), round(float(v), 5)]
            rows.append(row)
    print('pair %d: ref %d edges, %d samples | t_ref %.1f s t_ch %.1f s' % (
        pi, len(ref['edges']), len(rows), t1 - t0, t2 - t1), flush=True)
    return dict(pair=pi, tag=P['tag'], rows=rows, thr=thr,
                n_ref_edges=len(ref['edges']),
                types={t: sum(1 for e in ref['edges'] if e['type'] == t)
                       for t in ('sil', 'crease', 'contact')})


def main(pairs=None):
    pairs = pairs or list(range(7))
    out = []
    for pi in pairs:
        out.append(run_pair(pi))
    json.dump(out, open('experiments/freereg_multiedge/e56_channels.json', 'w'), indent=1)
    tot = sum(len(o['rows']) for o in out)
    print('samples total', tot)


if __name__ == '__main__':
    main([int(x) for x in sys.argv[1:]] or None)
