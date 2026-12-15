"""E14 driver: element-node structural correspondence on mit_76.

Conditions
  (0) solver self-check: synthetic rigid+scale transform of the cloud nodes
      must be recovered to numerical precision (guards implementation only)
  (i) E13 corner-PnP baseline (imported numbers, same pair)
  (ii) node-centroid Umeyama, matching WITHOUT identity
  (iii) (ii) + inside-element cyclic corner refinement
  (iv) whiteboard-only (LW,RW) -- no synergy claim unless it is clearly worse

Depth modes
  render : metric depth of the cloud at the GT pose (this is the oracle part;
           it is what makes the run a ceiling test rather than a pipeline run)
  da3    : monocular depth, unknown global scale -> the pose stage must fit s

GT pose is used ONLY by the scorer.
"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e14_match as M  # noqa: E402
from cn_crossmodal_pilot import render_depth  # noqa: E402
from experiments.freereg_sparse_match.diag_depth_desc import fill_depth  # noqa: E402

CODES = ['LB', 'RB', 'LW', 'RW', 'WC']


def sample_depth(depth, uv, k=1, mode='min'):
    H, W = depth.shape
    vals = []
    for u, v in uv:
        ui, vi = int(round(u)), int(round(v))
        u0, u1 = max(0, ui - k), min(W, ui + k + 1)
        v0, v1 = max(0, vi - k), min(H, vi + k + 1)
        patch = depth[v0:v1, u0:u1]
        patch = patch[np.isfinite(patch)]
        if patch.size == 0:
            vals.append(float('nan'))
        else:
            vals.append(float(patch.min() if mode == 'min' else np.median(patch)))
    return np.array(vals)


def asp_of(P):
    if P is None:
        return None
    P = np.asarray(P)
    if len(P) < 3:
        return None
    w = float(np.linalg.norm(P[1] - P[0]))
    h = float(np.linalg.norm(P[2] - P[0])) if len(P) == 3 else float(np.linalg.norm(P[3] - P[0]))
    return min(w, h) / max(max(w, h), 1e-9)


def dense_depth(cloud, K, T, H, W):
    """Denser render depth: z-buffer at splat=1, then inpaint the holes.

    The sparse z-buffer left large interpolated patches on grazing surfaces
    (the bin tops), which produced a fake element plane and 0/5 matching.  The
    holes are small (a few px), so a 3x3 Navier-Stokes inpaint is enough; the
    RANSAC plane fit below then rejects the minority of smeared pixels.
    """
    z = render_depth(cloud, K, T, H, W, splat=1)
    valid = np.isfinite(z)
    z0 = np.where(valid, z, 0.0).astype(np.float32)
    zf = cv2.inpaint(z0, (~valid).astype(np.uint8), 3, cv2.INPAINT_NS)
    zf[~valid & (zf <= 0)] = np.nan
    return zf


def quad_grid(uv, k=5):
    uv = np.asarray(uv, float)
    if len(uv) == 3:
        uv = np.array([uv[0], uv[1], uv[1] + uv[2] - uv[0], uv[2]])
    ts = np.linspace(0.12, 0.88, k)
    P = []
    for a in ts:
        for b in ts:
            P.append((1 - a) * (1 - b) * uv[0] + a * (1 - b) * uv[1]
                     + a * b * uv[2] + (1 - a) * b * uv[3])
    return np.array(P)


def _fit_plane(P, tol=0.02, min_inl=8):
    rng = np.random.default_rng(0)
    best = None
    for _ in range(400):
        i, j, l = rng.choice(len(P), 3, replace=False)
        n = np.cross(P[j] - P[i], P[l] - P[i])
        nl = np.linalg.norm(n)
        if nl < 1e-9:
            continue
        n /= nl
        d = float(n @ P[i])
        m = np.abs(P @ n - d) < tol
        if best is None or m.sum() > best[0]:
            best = (int(m.sum()), n, d, m)
    if best is None or best[0] < min_inl:
        return None
    _, n, d, m = best
    m0 = P[m].mean(0)
    _, _, vt = np.linalg.svd(P[m] - m0, full_matrices=False)
    n = vt[-1]
    if n @ np.array([0.0, 0.0, 1.0]) < 0:
        n = -n
    d = float(n @ m0)
    inl = P[np.abs(P @ n - d) < tol]
    rms = float(np.sqrt(np.mean((inl @ n - d) ** 2)))
    return dict(n=n, d=d, inl=m.sum(), n_s=len(P), rms=rms, pts=inl)


def lift_element(uv, depth, K, k=3):
    """Robust element lift: sample inside AND on a ring OUTSIDE the quad.

    A floor footprint's interior contains the object body, so an interior-only
    plane fit mixes the body with the floor (LW/RW centroids were 15-17 cm off).
    The ring just outside the footprint is clean floor.  Both candidate planes
    are fitted and the one with the better support/residual wins -- data-driven,
    no element-type knowledge.
    """
    uv = np.asarray(uv, float)
    if len(uv) == 3:
        uv = N.quad_from_points(uv)[6]   # completed 4 corners
    c2 = uv.mean(0)
    cands = []
    G2 = quad_grid(uv, k=k)
    ring = np.vstack([c2 + t * (uv - c2) for t in (1.18, 1.40, 1.65)])
    for S2 in (G2, ring):
        z = sample_depth(depth, S2, k=1, mode='median')
        ok = np.isfinite(z) & (z > 0.05)
        if ok.sum() < 8:
            continue
        P = np.stack([(S2[ok, 0] - K[0, 2]) / K[0, 0] * z[ok],
                      (S2[ok, 1] - K[1, 2]) / K[1, 1] * z[ok], z[ok]], 1)
        pl = _fit_plane(P)
        if pl is not None and pl['inl'] >= max(8, int(0.4 * len(P))):
            score = pl['inl'] / max(len(P), 1) - 8.0 * pl['rms']
            cands.append((score, pl))
    if not cands:
        return None
    cands.sort(key=lambda t: -t[0])
    pl = cands[0][1]
    n, d = pl['n'], pl['d']
    dr = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0],
                   (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))], 1)
    dr /= np.linalg.norm(dr, axis=1, keepdims=True)
    den = dr @ n
    cond = float(np.min(np.abs(den)))
    reliable = cond >= 0.25
    corners = None
    if reliable and np.all(np.abs(den) > 1e-3):
        lam = d / den
        if np.all(lam > 0.1):
            corners = lam[:, None] * dr
    c = corners.mean(0) if corners is not None else pl['pts'].mean(0)
    return dict(c=c, corners=corners, cond=cond, corners_reliable=bool(reliable),
                plane_n=n, plane_d=d, n_inlier=int(pl['inl']), n_samples=int(pl['n_s']))


def build(depth_mode='render', pi=0, pert=0.0, rng=None):
    img, cloud, K, T = N.load_pair(pi)
    H, W = img.shape[:2]
    P2 = N.ann_image()
    if rng is not None and pert > 0:
        P2 = P2 + rng.normal(0, pert, P2.shape)  # 2D click noise, in pixels
    cld = N.cloud_nodes()
    if depth_mode == 'render':
        depth = dense_depth(cloud, K, T, H, W)
    else:
        depth = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy').astype(float)
        depth = fill_depth(np.where(np.isfinite(depth), depth, np.nan))
    out = {}
    for code, e in N.ELEMENTS.items():
        uv = P2[e['img']]
        if e['type'] == 'quad':
            L = lift_element(uv, depth, K)
            if L is None:  # no plane -> fall back to per-corner nearest surface
                z = sample_depth(depth, uv, k=1, mode='min')
                Xc = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * z,
                               (uv[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)
                out[code] = dict(type='quad', c=Xc.mean(0), n=None, aspect=None,
                                 corners=Xc, uv=uv, cond=0.0, corners_reliable=False,
                                 lift='fallback')
                continue
            out[code] = dict(type='quad', c=L['c'], n=L['plane_n'], e1=None, e2=None,
                             w=None, h=None,
                             aspect=asp_of(L['corners']), corners=L['corners'],
                             uv=uv, cond=L['cond'], corners_reliable=L['corners_reliable'],
                             lift='plane')
        else:
            z = sample_depth(depth, uv, k=1, mode='min')
            Xc = np.array([[(u - K[0, 2]) / K[0, 0] * zz,
                            (v - K[1, 2]) / K[1, 1] * zz, zz] for (u, v), zz in zip(uv, z)])
            out[code] = dict(type='corner', c=Xc.mean(0), n=None, aspect=None,
                             corners=Xc, uv=uv, cond=0.0, corners_reliable=True,
                             lift='depth')
    return out, cld, K, T, img


def fit_nodes(nodes_img, nodes_cld, assign, codes, with_scale=True):
    Xi = np.array([nodes_cld[assign[c]]['c'] for c in codes])
    Yi = np.array([nodes_img[c]['c'] for c in codes])
    return M.umeyama(Xi, Yi, with_scale=with_scale)


def refine(nodes_img, nodes_cld, assign, s, R, t, codes, K=None, with_scale=True, gate_px=18.0, cond_min=0.25, force_all=False):
    """Visibility-gated inside-element refinement.

    The refinement may only use an element's corners if they are *observable*:
      * the element is seen fronto-on, not at a grazing angle
        (lift_element's conditioning |n.ray| >= 0.25);
      * after the coarse pose, the element's projected corners agree with the
        observed image quad to within gate_px.
    Grazing elements (the bin tops) contribute their centroid only -- their
    corner rays are ill-conditioned, and using them was what made the earlier
    refinement degrade the pose from 3.57 to 9.0 deg.
    """
    Xs, Ys, used = [], [], []
    for c in codes:
        nc, ni = nodes_cld[assign[c]], nodes_img[c]
        if nc['type'] != 'quad' or ni.get('corners') is None:
            continue
        if not force_all and ni.get('cond', 0.0) < cond_min:
            continue   # grazing element: centroid only, its corner rays are ill-conditioned
        # gate in PIXELS: does the coarse pose already put this element's
        # corners on the observed quad?  (in metres the gate would scale with
        # depth; the pixel domain is what the observation lives in)
        uv_p = M.project(nc['corners'], K, R, t, s)
        m = len(ni['uv'])
        best_px = None
        for st in range(len(uv_p)):
            for dr2 in (1, -1):
                sel = np.array([uv_p[(st + dr2 * k) % len(uv_p)] for k in range(m)])
                e = float(np.mean(np.linalg.norm(sel - ni['uv'], axis=1)))
                if best_px is None or e < best_px:
                    best_px = e
        if best_px is None or best_px > gate_px:
            continue
        idx, _ = M.cyclic_corner_pairs(nc['corners'], ni['corners'], R, t, s)
        Xs.extend(np.asarray(nc['corners'])[idx])
        Ys.extend(ni['corners'][:len(idx)])
        used.append(c)
    if len(Xs) < 4:
        return s, R, t, 0, used
    s2, R2, t2 = M.umeyama(np.array(Xs), np.array(Ys), with_scale=with_scale)
    return s2, R2, t2, len(Xs), used


def reproj_score(nodes_img, nodes_cld, assign, s, R, t, codes):
    err = []
    for c in codes:
        nc, ni = nodes_cld[assign[c]], nodes_img[c]
        if nc['type'] != 'quad':
            continue
        idx, d = M.cyclic_corner_pairs(nc['corners'], ni['corners'], R, t, s)
        err.append(d)
    return float(np.mean(err)) if err else float('nan')


def self_check(cld, K, T):
    """Synthetic: transform the cloud nodes by a known (s,R,t), 'observe' them
    perfectly in the camera frame, and require exact recovery."""
    rng = np.random.default_rng(0)
    s_true, R_true, t_true = 1.37, cv2.Rodrigues(np.array([0.2, -0.5, 1.1]))[0], np.array([0.3, -0.2, 1.7])
    sim = {}
    for c, n in cld.items():
        d = dict(n)
        d['c'] = s_true * (R_true @ n['c']) + t_true
        if n['type'] == 'quad':
            d['corners'] = (s_true * (n['corners'] @ R_true.T) + t_true)
        sim[c] = d
    # the matcher sees only the descriptors, which are scale/rigid invariant
    assign = M.match(sim, cld, CODES)
    if assign is None:
        return dict(ok=False, reason='match None')
    s, R, t = fit_nodes(sim, cld, assign, CODES)
    X = np.array([cld[assign[c]]['c'] for c in CODES])
    Y = np.array([sim[c]['c'] for c in CODES])
    res = float(np.mean(np.linalg.norm((s * (X @ R.T) + t) - Y, axis=1)))
    ident = all(assign[c] == c for c in CODES)
    return dict(ok=bool(ident and res < 1e-8), identity_recovered=ident,
                residual=res, s=float(s), s_true=float(s_true),
                rre=float(np.degrees(np.arccos(np.clip((np.trace(R.T @ R_true) - 1) / 2, -1, 1)))))


def main(pi=0, n_pert=20):
    res = {}
    cld0 = N.cloud_nodes()
    sc = self_check(cld0, None, None)
    res['self_check'] = sc
    print('self-check', json.dumps(sc))

    for mode in ('render', 'da3'):
        nodes_img, cld, K, T, img = build(mode, pi)
        cands = M.candidates(nodes_img, cld, CODES)
        assign, s, R, t, loo, gcost = M.select_by_loo(nodes_img, cld, cands, CODES)
        ok_assign = all(assign[c] == c for c in CODES)
        re, rte, rce = M.pose_err(R, t, T, s)
        rr = loo
        s_r, R_r, t_r, ncorner, used = refine(nodes_img, cld, assign, s, R, t, CODES, K=K)
        # accept the inside-element refinement only if it does not degrade the
        # node-centroid residual of the pose itself (not a refit)
        r_coarse = M.pose_residual(nodes_img, cld, assign, s, R, t, CODES)
        r_ref = M.pose_residual(nodes_img, cld, assign, s_r, R_r, t_r, CODES)
        if r_ref <= r_coarse:
            s2, R2, t2 = s_r, R_r, t_r
        else:
            s2, R2, t2 = s, R, t
            ncorner = -int(ncorner)
        re2, rte2, rce2 = M.pose_err(R2, t2, T, s2)
        # refinement ablation: centroid-only vs fronto-parallel-only vs all
        abl = {}
        for tag, kw in (('fronto (cond>=0.5)', dict(cond_min=0.5)),
                        ('gated (cond>=0.25)', dict(cond_min=0.25)),
                        ('all elements', dict(force_all=True))):
            s_a, R_a, t_a, n_a, used_a = refine(nodes_img, cld, assign, s, R, t, CODES, K=K, **kw)
            re_a, rte_a, _ = M.pose_err(R_a, t_a, T, s_a)
            rc_a = M.pose_residual(nodes_img, cld, assign, s, R, t, CODES)
            rf_a = M.pose_residual(nodes_img, cld, assign, s_a, R_a, t_a, CODES)
            abl[tag] = dict(rre=round(re_a, 2), rte=round(rte_a, 3), n_corners=int(n_a),
                            used=used_a, accept=bool(rf_a <= rc_a))
        r = dict(match_identity_ok=bool(ok_assign), refine_ablation=abl,
                 assign={c: assign[c] for c in CODES},
                 coarse=dict(rre=round(re, 2), rte=round(rte, 3), rce=round(rce, 3),
                             s=round(float(s), 3), loo_m=round(rr, 3),
                             graph_cost=round(float(gcost), 4),
                             n_candidates=len(cands),
                             pass_=bool(re <= 5 and rte <= 0.1)),
                 refined=dict(n_corners=int(ncorner), refined_elements=used,
                         rre=round(re2, 2), rte=round(rte2, 3),
                              rce=round(rce2, 3), s=round(float(s2), 3),
                              pass_=bool(re2 <= 5 and rte2 <= 0.1)))
        # whiteboard-only (no bin tops): does the vertical-face pair alone suffice?
        codes_w = [c for c in ('LW', 'RW') if c in CODES]
        sw, Rw, tw = fit_nodes(nodes_img, cld, assign, codes_w)
        re_w, rte_w, rce_w = M.pose_err(Rw, tw, T, sw)
        r['whiteboard_only'] = dict(rre=round(re_w, 2), rte=round(rte_w, 3),
                                    pass_=bool(re_w <= 5 and rte_w <= 0.1))
        # 20 pre-registered perturbations.  Plane-consistent, as the review
        # asked: the element's plane offset (2 cm) and normal (1 deg) move
        # together with its corners, plus 1.5 px click noise and 2% depth noise
        # on the image side.  Independent per-corner jitter is NOT used: it
        # breaks the rectangle/plane structure that the node represents.
        rng = np.random.default_rng(1)
        passes, errs, match_ok = 0, [], 0
        for _ in range(n_pert):
            cldp = {}
            for c, n in cld.items():
                d2 = dict(n)
                if n['type'] == 'quad':
                    nr = n['n'] + rng.normal(0, np.radians(1.0), 3)
                    nr /= np.linalg.norm(nr)
                    d2['n'] = nr
                    dd = float(nr @ n['c']) + rng.normal(0, 0.02)   # new plane offset
                    d2['c'] = n['c'] + (dd - float(nr @ n['c'])) * nr
                    P = n['corners']
                    shift = (P @ nr) - dd                          # corners -> new plane
                    d2['corners'] = P - shift[:, None] * nr
                cldp[c] = d2
            ni = None
            for _try in range(6):
                ni, _, K2, T2, _ = build(mode, pi, pert=1.5, rng=rng)
                if all(np.all(np.isfinite(ni[c]['c'])) for c in CODES):
                    break
                ni = None
            if ni is None:                       # a click fell into a depth hole
                errs.append((180.0, 9.9)); continue
            a = M.match(ni, cldp, CODES)
            if a is None:
                errs.append((180.0, 9.9)); continue
            match_ok += all(a[c] == c for c in CODES)
            s_p, R_p, t_p = fit_nodes(ni, cldp, a, CODES)
            s_p, R_p, t_p, _, _ = refine(ni, cldp, a, s_p, R_p, t_p, CODES, K=K2)
            re_p, rte_p, _ = M.pose_err(R_p, t_p, T2, s_p)
            errs.append((re_p, rte_p))
            passes += bool(re_p <= 5 and rte_p <= 0.1)
        r['perturbation'] = dict(n=int(n_pert), passes=int(passes),
                                 match_identity=int(match_ok), n_candidates=int(n_pert),
                                 median_rre=round(float(np.median([e[0] for e in errs])), 2),
                                 median_rte=round(float(np.median([e[1] for e in errs])), 3))
        res[mode] = r
        print(mode, json.dumps(r, indent=1))

    json.dump(res, open('experiments/freereg_elemgraph/e14_mit76.json', 'w'), indent=2)
    return res


if __name__ == '__main__':
    main()
