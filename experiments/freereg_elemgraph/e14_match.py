"""E14: structural node matching + pose.

Matching uses ONLY modality-invariant node descriptors:
  * type (quad / corner)
  * aspect w/h (scale-free, rigid-free)
  * pairwise relation matrix: |cos(n_i, n_j)| and log(d_ij / median d)

No element identity is supplied.  For n <= 8 we search every type-preserving
permutation (exact); larger graphs fall back to greedy relation-RANSAC.

Pose: the matched node CENTROIDS are 3D-3D correspondences (one point per
element -- the "can rim is one point" rule).  umeyama() fits (s, R, t); RANSAC
over node triples is scored by the reprojection of the element corners with the
cyclic-optimal inside-element assignment.  Refinement repeats the cyclic corner
assignment and refits over all corners.
"""
import itertools

import numpy as np


def _types_ok(ni, nc):
    if ni['type'] != nc['type']:
        return False
    if ni['type'] == 'quad':
        # the image-side aspect is unavailable when the element is seen at a
        # grazing angle (its 3D corners are not observable), and a quad's aspect
        # is only approximately preserved under perspective: keep the gate very
        # weak and let the relation matrix decide
        if ni.get('aspect') is None or nc.get('aspect') is None:
            return True
        return abs(np.log(max(ni['aspect'], 1e-6) / max(nc['aspect'], 1e-6))) < 0.8
    return True


def match(nodes_img, nodes_cld, codes):
    """Return {image_code: cloud_code} minimising relation inconsistency."""
    cand = [(i, c) for i in codes for c in codes if _types_ok(nodes_img[i], nodes_cld[c])]
    Ri = _rel(nodes_img, codes)
    Rc = _rel(nodes_cld, codes)
    idx = {c: k for k, c in enumerate(codes)}

    best = None
    # enumerate assignments image->cloud restricted to compatible pairs
    by_img = {i: [c for (ii, c) in cand if ii == i] for i in codes}
    if any(not by_img[i] for i in codes):
        return None
    for perm in itertools.product(*[by_img[i] for i in codes]):
        if len(set(perm)) != len(codes):
            continue
        cost = 0.0
        for a in range(len(codes)):
            for b in range(a + 1, len(codes)):
                ia, ib = idx[codes[a]], idx[codes[b]]
                ca, cb = idx[perm[a]], idx[perm[b]]
                cost += 2.0 * (Ri[ia, ib, 0] - Rc[ca, cb, 0]) ** 2
                cost += (Ri[ia, ib, 1] - Rc[ca, cb, 1]) ** 2
        for a, c in enumerate(codes):
            ni, nc = nodes_img[c], nodes_cld[perm[a]]
            if ni['type'] == 'quad' and ni.get('aspect') and nc.get('aspect'):
                cost += 0.5 * float(np.log(max(ni['aspect'], 1e-6) / max(nc['aspect'], 1e-6))) ** 2
        if best is None or cost < best[0]:
            best = (cost, dict(zip(codes, perm)))
    return None if best is None else best[1]


def candidates(nodes_img, nodes_cld, codes, topk=256):
    """All type-preserving assignments sorted by relation cost (top-k returned)."""
    Ri = _rel(nodes_img, codes)
    Rc = _rel(nodes_cld, codes)
    idx = {c: k for k, c in enumerate(codes)}
    by_img = {i: [c for c in codes if _types_ok(nodes_img[i], nodes_cld[c])] for i in codes}
    if any(not by_img[i] for i in codes):
        return []
    rows = []
    for perm in itertools.product(*[by_img[i] for i in codes]):
        if len(set(perm)) != len(codes):
            continue
        cost = 0.0
        for a in range(len(codes)):
            for b in range(a + 1, len(codes)):
                ia, ib = idx[codes[a]], idx[codes[b]]
                ca, cb = idx[perm[a]], idx[perm[b]]
                cost += 2.0 * (Ri[ia, ib, 0] - Rc[ca, cb, 0]) ** 2
                cost += (Ri[ia, ib, 1] - Rc[ca, cb, 1]) ** 2
        for a, c in enumerate(codes):
            ni, nc = nodes_img[c], nodes_cld[perm[a]]
            if ni['type'] == 'quad' and ni.get('aspect') and nc.get('aspect'):
                cost += 0.5 * float(np.log(max(ni['aspect'], 1e-6) / max(nc['aspect'], 1e-6))) ** 2
        rows.append((cost, dict(zip(codes, perm))))
    rows.sort(key=lambda r: r[0])
    return rows[:topk]


def loo_residual(nodes_img, nodes_cld, perm, codes):
    """Leave-one-out residual of the node-centroid fit, in metric units.

    Requires no corners: image CORNERS sit on silhouettes and are the least
    reliable quantity under a depth lift (they were the reason the pixel-space
    reprojection score mis-ranked assignments).  Centroid residuals use only the
    good quantity, and LOO makes the score independent of the fit.
    """
    Xi = np.array([nodes_cld[perm[c]]['c'] for c in codes])
    Yi = np.array([nodes_img[c]['c'] for c in codes])
    if np.any(~np.isfinite(Xi)) or np.any(~np.isfinite(Yi)):
        return float('inf')
    errs = []
    for k in range(len(codes)):
        m = np.ones(len(codes), bool); m[k] = False
        if m.sum() < 3:
            continue
        s, R, t = umeyama(Xi[m], Yi[m], with_scale=True)
        pred = s * (R @ Xi[k]) + t
        errs.append(float(np.linalg.norm(pred - Yi[k]) / max(s, 1e-9)))
    return float(np.mean(errs)) if errs else float('inf')


def select_by_loo(nodes_img, nodes_cld, cands, codes):
    best = None
    for cost, perm in cands:
        e = loo_residual(nodes_img, nodes_cld, perm, codes)
        if best is None or e < best[0]:
            best = (e, perm, cost)
    if best is None:
        return None
    e, perm, cost = best
    Xi = np.array([nodes_cld[perm[c]]['c'] for c in codes])
    Yi = np.array([nodes_img[c]['c'] for c in codes])
    s, R, t = umeyama(Xi, Yi, with_scale=True)
    return perm, s, R, t, e, cost


def _rel(nodes, codes):
    C = np.array([nodes[c]['c'] for c in codes])
    D = np.linalg.norm(C[:, None] - C[None], axis=2)
    off = D[~np.eye(len(codes), dtype=bool)]
    med = float(np.median(off)) if off.size else 1.0
    R = np.zeros((len(codes), len(codes), 2))
    for i, a in enumerate(codes):
        for j, b in enumerate(codes):
            ni, nj = nodes[a]['n'], nodes[b]['n']
            R[i, j, 0] = 0.0 if (ni is None or nj is None) else abs(float(ni @ nj))
            R[i, j, 1] = float(np.log(D[i, j] / med + 1e-9)) if i != j else 0.0
    return R


def umeyama(X, Y, with_scale=True):
    """Y ~ s R X + t.  X = cloud (world), Y = image (camera) -> (s,R,t) is the pose."""
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    n = len(X)
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    C = Yc.T @ Xc / n
    U, S, Vt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, 1.0, d])
    R = U @ D @ Vt
    var = (Xc ** 2).sum() / n
    s = float((S * np.array([1, 1, d])).sum() / max(var, 1e-12)) if with_scale else 1.0
    t = my - s * (R @ mx)
    return s, R, t


def pose_err(R, t, T, s=1.0):
    """Errors against the GT pose.

    With a free scale the correspondence maps the metric cloud to a *scaled*
    image frame: X_lift = s * X_true_camera, so the estimated transform is
    (s R, s t) and the physical pose is (R, t/s).  Comparing t directly to t_gt
    is then wrong by 1/s (this is what made the free-scale RTE read 0.31 m).
    """
    Rg, tg = T[:3, :3], T[:3, 3]
    t = np.asarray(t, float) / max(s, 1e-9)
    re = float(np.degrees(np.arccos(np.clip((np.trace(R.T @ Rg) - 1) / 2, -1, 1))))
    rte = float(np.linalg.norm(t - tg))
    rce = float(np.linalg.norm(-R.T @ t + Rg.T @ tg))
    return re, rte, rce


def project(P, K, R, t, s=1.0):
    Y = s * (np.asarray(P, float) @ R.T) + np.asarray(t, float)
    z = np.maximum(Y[:, 2], 1e-6)
    return np.stack([K[0, 0] * Y[:, 0] / z + K[0, 2],
                     K[1, 1] * Y[:, 1] / z + K[1, 2]], 1)


def cyclic_corner_pairs(cloud_corners, img_corners, Rt, tt, s=1.0):
    """Correspond the corners of one element under a given pose.

    Both sets are cyclic, so the freedom is the start index and the direction.
    An element observed with only m<n corners (a 4th corner hidden in the RGB)
    constrains just those m projections.  Returns the selected cloud indices and
    the mean distance (in the camera frame, metres).
    """
    Pc = s * (np.asarray(cloud_corners, float) @ Rt.T) + tt
    n = len(Pc)
    m = len(img_corners)
    if m > n:
        return list(range(n)), float('inf')
    best = None
    for st in range(n):
        for dr in (1, -1):
            idx = [(st + dr * k) % n for k in range(m)]
            d = float(np.mean(np.linalg.norm(Pc[idx] - img_corners, axis=1)))
            if best is None or d < best[0]:
                best = (d, idx)
    return best[1], best[0]


def pose_residual(nodes_img, nodes_cld, perm, s, R, t, codes):
    """Centroid residual of a GIVEN pose (no refit) -- used to accept/reject a
    refinement: the corner lift must not make the node-centroid agreement worse."""
    Xi = np.array([nodes_cld[perm[c]]['c'] for c in codes])
    Yi = np.array([nodes_img[c]['c'] for c in codes])
    if np.any(~np.isfinite(Xi)) or np.any(~np.isfinite(Yi)):
        return float('inf')
    pred = s * (Xi @ R.T) + t
    return float(np.mean(np.linalg.norm(pred - Yi, axis=1)) / max(s, 1e-9))
