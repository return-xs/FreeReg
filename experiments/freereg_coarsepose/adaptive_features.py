"""Adaptive / uncertainty-normalized features for threshold-reduction experiments.

All features are training-free and use only observed depth/geometry statistics.
"""
from __future__ import annotations
import numpy as np


def local_depth_noise_scale(X, Nc, vc, floor=1e-3):
    """Per-pixel local tangent-plane depth noise scale (meters).

    Uses radial residual |(X_q - X_p) . N_p| to the local tangent plane over
    4-neighbours, robustly aggregated with the median.  Large values indicate
    noisy / non-planar / grazing-surface regions.
    """
    H, W = vc.shape
    res_maps = []
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        y0, y1 = max(0, -dy), min(H, H - dy)
        x0, x1 = max(0, -dx), min(W, W - dx)
        p = X[y0:y1, x0:x1]
        q = X[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        n = Nc[y0:y1, x0:x1]
        v = vc[y0:y1, x0:x1] & vc[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        r = np.abs(np.sum((q - p) * n, axis=-1))
        arr = np.full((H, W), np.nan, np.float32)
        arr[y0:y1, x0:x1] = np.where(v, r, np.nan)
        res_maps.append(arr)
    stack = np.stack(res_maps, 0)
    with np.errstate(all='ignore'):
        sig = np.nanmedian(stack, axis=0)
    finite = np.isfinite(sig) & vc
    if not finite.any():
        return np.full((H, W), floor, np.float32)
    med = float(np.median(sig[finite]))
    sig = np.where(np.isfinite(sig), sig, med)
    # do not allow zero variance (quantization / flat synthetic planes)
    sig = np.maximum(sig, max(floor, 0.15 * med))
    return sig.astype(np.float32)


def normal_uncertainty(Nc, vc, region_members, region_normal):
    """Median angular deviation (degrees) of member local normals to a region normal."""
    n = np.asarray(region_normal, float)
    n = n / max(np.linalg.norm(n), 1e-9)
    vals = []
    for y, x in region_members[::max(1, len(region_members) // 300)]:
        if not vc[y, x]:
            continue
        nn = Nc[y, x]; l = float(np.linalg.norm(nn))
        if l < 0.5:
            continue
        vals.append(np.degrees(np.arccos(np.clip(abs(float(nn @ n) / l), 0, 1))))
    if not vals:
        return 10.0
    return float(np.median(vals))


def boundary_soft_scores(labels, regs, Dc, X, K, sig, Nc, vc,
                         occ_z0=2.5, crease_z0=2.0):
    """Boundary pixels with continuous depth-occlusion / crease features.

    Returns per-pixel object maps s_occ (z-score), s_crease (z-score),
    and arrays of boundary pixel tuples for analysis.
    """
    H, W = labels.shape
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    # local same-side depth gradient magnitude (per coarse pixel), robust to
    # crossing the boundary: take the smaller finite neighbour difference.
    grad = np.zeros((H, W), np.float32)
    for dy, dx in ((0, 1), (1, 0)):
        a = Dc[:H-dy, :W-dx]; b = Dc[dy:, dx:]
        la_ = labels[:H-dy, :W-dx]; lb_ = labels[dy:, dx:]
        va = vc[:H-dy, :W-dx]; vb = vc[dy:, dx:]
        d = np.abs(a - b)
        y0, y1 = max(0, -dy), min(H, H - dy)
        x0, x1 = max(0, -dx), min(W, W - dx)
        # use only same-label sides so an occlusion jump does not inflate the
        # local surface slope estimate.
        m = va & vb & (la_ == lb_)
        sub = grad[y0:y1, x0:x1]
        grad[y0:y1, x0:x1] = np.where(m, np.maximum(sub, np.where(m, d, 0)), sub)
    regs_n = {r: (np.asarray(A['normal'], float), float(np.asarray(A['normal'], float) @ np.asarray(A['centroid'], float)))
              for r, A in regs.items()}
    regs_unc = {}
    for r, A in regs.items():
        regs_unc[r] = max(normal_uncertainty(Nc, vc, A['members'], A['normal']), 2.0)
    rows = []
    for dy, dx in ((0, 1), (1, 0)):
        a = labels[:H - dy, :W - dx]; b = labels[dy:, dx:]
        va = vc[:H - dy, :W - dx]; vb = vc[dy:, dx:]
        da = Dc[:H - dy, :W - dx]; db = Dc[dy:, dx:]
        ys, xs = np.nonzero(va & vb)
        for y, x in zip(ys, xs):
            la, lb = int(a[y, x]), int(b[y, x])
            if la == lb or (la < 0 and lb < 0):
                continue
            yq, xq = y + dy, x + dx
            if la >= 0 and lb >= 0:
                n1, d1 = regs_n[la]; n2, d2 = regs_n[lb]
                # predicted depth of pixel q from plane A and pixel p from plane B
                def _pred(npl, dpl, uu, vv):
                    rdir = np.array([(uu - cx) / fx, (vv - cy) / fy, 1.0], float)
                    denom = float(npl @ rdir)
                    if abs(denom) < 1e-9:
                        return None
                    t = dpl / denom
                    if not np.isfinite(t) or t <= 0.05:
                        return None
                    return t
                sa = float(sig[y, x]); sb = float(sig[yq, xq])
                noise = max(0.5 * (sa + sb), 1e-3)
                jump = abs(float(da[y, x] - db[y, x]))
                # nonlinear relative discontinuity: raw jump divided by
                # local surface slope + local noise scale (dimensionless)
                slope = max(float(grad[y, x]), float(grad[yq, xq]), 0.5 * (sa + sb))
                occ = jump / max(slope, noise, 1e-3)
                ang = np.degrees(np.arccos(np.clip(abs(float(n1 @ n2)), 0, 1)))
                unc = (regs_unc[la] + regs_unc[lb]) / 2.0
                crease_z = ang / max(unc, 2.0)
                # softmax over [occ_score, crease_z] (dimensionless evidence)
                ev_b = float(occ); ev_c = float(crease_z)
                ex = np.exp(np.array([ev_b, ev_c, 0.0]) - max(ev_b, ev_c, 0.0))
                pr = ex / ex.sum()
                rows.append(dict(y=int(y), x=int(x), la=la, lb=lb,
                                 occ_z=ev_b, crease_z=ev_c,
                                 ang=float(ang), jump=float(jump),
                                 p_B=float(pr[0]), p_C=float(pr[1])))
            else:
                l = la if la >= 0 else lb
                if l not in regs_n:
                    continue
                # region vs unlabeled: use depth jump normalized by local noise
                jump = abs(float(da[y, x] - db[y, x]))
                nz = max(0.5 * (float(sig[y, x]) + float(sig[yq, xq])), 1e-3)
                sl = max(float(grad[y, x]), float(grad[yq, xq]), nz)
                z = jump / max(sl, nz, 1e-3)
                px = float(1.0 / (1.0 + np.exp(-max(-30.0, min(30.0, 2.0 * (z - 1.5))))))
                rows.append(dict(y=int(y), x=int(x), la=la, lb=lb,
                                 occ_z=float(z), crease_z=0.0, ang=0.0, jump=float(jump),
                                 p_B=px, p_C=0.0))
    return rows
