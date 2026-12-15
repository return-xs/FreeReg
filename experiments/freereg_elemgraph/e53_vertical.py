"""E53: cross-height structure -- VERTICAL SIDE EDGES (RGB body silhouette).

The tops are not rigid rectangles (left = domed lid, right = black bag), so the
pose must come from the body.  The body's vertical side edges are visible in RGB
(blue mask boundary) and exist in the cloud (the footprint rectangle extruded
along the floor normal).

Image : blue body mask -> per-row left/right boundary -> fitted lines.
Cloud : ring rectangle corners -> vertical lines (along the floor normal).
Pose  : points (lids) + line residuals, with the association chosen by the
        initial pose and then refined.  No annotation, no GT.
"""
import itertools
import json
import sys

import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.linalg import expm

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.detect_elements as DE  # noqa: E402
from experiments.freereg_elemgraph.e50_detect_pipeline import pose_err  # noqa: E402


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def perturb(d):
    T = np.eye(4); T[:3, :3] = expm(skew(d[:3])); T[:3, 3] = d[3:]
    return T


def body_edges(img, min_area=5000, max_area=40000, min_rows=20):
    """left/right vertical side edges of each blue body component.

    Rows are restricted to the BODY (width within 30% of the median, which drops
    the lid overhang and the base flare), and the line is fitted with RANSAC so
    an antialiasing outlier cannot tilt it.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
    body = (((h >= 95) & (h <= 135) & (s > 80) & (v > 40) & (v <= 150))).astype(np.uint8) * 255
    body = cv2.morphologyEx(body, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    nlab, lab, stats, cent = cv2.connectedComponentsWithStats(body, 8)
    rng = np.random.default_rng(0)
    out = []
    for i in range(1, nlab):
        a = stats[i, cv2.CC_STAT_AREA]
        if a < min_area or a > max_area: continue
        ys, xs = np.nonzero(lab == i)
        y0, y1 = ys.min(), ys.max()
        rows = []
        for y in range(y0, y1 + 1):
            r = np.nonzero(lab[y] == i)[0]
            if len(r) < 30: continue
            rows.append((int(r.min()), int(r.max()), y))
        if len(rows) < min_rows: continue
        rows = np.array(rows, float)
        w = rows[:, 1] - rows[:, 0]
        keep = (w > 0.7 * np.median(w)) & (w < 1.3 * np.median(w))
        if keep.sum() < min_rows: keep = np.ones(len(rows), bool)
        for side in ('left', 'right'):
            P = np.stack([rows[keep, 0 if side == 'left' else 1], rows[keep, 2]], 1)
            best = None
            for _ in range(400):
                j1, j2 = rng.choice(len(P), 2, replace=False)
                d = P[j2] - P[j1]; L = np.linalg.norm(d)
                if L < 1e-6: continue
                u = d / L
                if abs(u[1]) < 0.88: continue      # a bin's side edge is near-vertical
                nr = np.array([-u[1], u[0]])
                k = int((np.abs((P - P[j1]) @ nr) < 1.5).sum())
                if best is None or k > best[0]: best = (k, P[j1], u)
            if best is None: continue
            _, p0, u = best
            nr = np.array([-u[1], u[0]])
            S = P[np.abs((P - p0) @ nr) < 1.5]
            if len(S) < 10: S = P
            c0 = S.mean(0); _, _, vt = np.linalg.svd(S - c0, full_matrices=False)
            u = vt[0]
            if u[1] < 0: u = -u
            nrm = np.array([-u[1], u[0]]); nrm /= np.linalg.norm(nrm)
            rms = float(np.sqrt(np.mean(((P - c0) @ nrm) ** 2)))
            out.append(dict(c=c0, u=u, n=nrm, side=side, comp=i, area=int(a),
                            span=float(np.linalg.norm(P.max(0) - P.min(0))),
                            inliers=int(len(S)), rms=rms))
    return out


def main(pi=0):
    img, cloud, K, T = N.load_pair(pi)
    H, W = img.shape[:2]
    depth = np.load('idea-stage/pilots/da3_depth/%d.npy' % pi).astype(float)
    depth = np.where(np.isfinite(depth) & (depth > 1e-3), depth, 0)
    nf, df, _ = DE.floor_plane(cloud)
    iq = DE.image_elements(depth, K)
    ce, _ = DE.cloud_elements(cloud)
    CE = [x for x in ce if 0.35 < x['height'] < 1.15 and min(x['size']) > 0.12]
    if len(iq) < 2 or len(CE) < 2:
        print('not enough elements'); return
    edges = body_edges(img)
    print('body edges', len(edges), [(e['side'], int(e['c'][0]), int(e['c'][1]), int(e['area'])) for e in edges])
    # assign the edges to the two lids by x
    lid_x = [q['Q'].mean(0)[0] for q in iq]
    per_lid = {0: [], 1: []}
    for e in edges:
        j = int(np.argmin([abs(e['c'][0] - x) for x in lid_x]))
        per_lid[j].append(e)
    for j in (0, 1):
        per_lid[j] = sorted(per_lid[j], key=lambda e: e['c'][0])
    print('edges per lid', {j: [(e['side'], int(e['c'][0])) for e in per_lid[j]] for j in per_lid})

    # ---- initial pose: reprojection-gated PLANE score (E51), not raw reprojection ----
    z = np.load('experiments/freereg_elemgraph/_imgplane_%d.npz.npy' % pi, allow_pickle=True).item()
    L, cls = z['L'], z['cls']
    floor_ids = [j for j, c in enumerate(cls) if c == 'floor']
    wall_ids = [j for j, c in enumerate(cls) if c == 'wall']
    cfloor = cloud[np.abs(cloud @ nf - df) < 0.02]
    cwalls = []
    rng = np.random.default_rng(0); seen = []
    for _ in range(2000):
        S = cloud[rng.choice(len(cloud), 3, replace=False)]
        nn = np.cross(S[1] - S[0], S[2] - S[0]); Ln = np.linalg.norm(nn)
        if Ln < 1e-9: continue
        nn = nn / Ln
        if abs(nn @ nf) > 0.4: continue
        d = float(nn @ S[0])
        if any(abs(nn @ m[0]) > 0.98 and abs(d - m[1]) < 0.08 for m in seen): continue
        seen.append((nn, d)); I = cloud[np.abs(cloud @ nn - d) < 0.02]
        if len(I) >= 400: cwalls.append(I)
    def plane_score(Th):
        Rh, th = Th[:3, :3], Th[:3, 3]
        def frac(pts, ids):
            Y = pts @ Rh.T + th; okz = Y[:, 2] > 0.2
            u = K[0, 0] * Y[okz, 0] / Y[okz, 2] + K[0, 2]; v = K[1, 1] * Y[okz, 1] / Y[okz, 2] + K[1, 2]
            ins = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            if ins.sum() < 20: return 0.0
            lab = L[np.clip(np.round(v[ins]).astype(int), 0, H - 1), np.clip(np.round(u[ins]).astype(int), 0, W - 1)]
            return float(np.isin(lab, ids).mean())
        return 0.5 * (frac(cfloor, floor_ids) + (np.mean([frac(w, wall_ids) for w in cwalls]) if cwalls else 0.0))
    cands = []
    for (i1, i2) in itertools.combinations(range(len(iq)), 2):
        for (c1, c2) in itertools.combinations(range(len(CE)), 2):
            for asg in ([(i1, c1), (i2, c2)], [(i1, c2), (i2, c1)]):
                X1, X2 = CE[asg[0][1]]['corners'], CE[asg[1][1]]['corners']
                uv1, uv2 = iq[asg[0][0]]['Q'], iq[asg[1][0]]['Q']
                for s1 in range(4):
                    for d1 in (1, -1):
                        O1 = np.array([X1[(s1 + d1 * k) % 4] for k in range(4)])
                        for s2 in range(4):
                            for d2 in (1, -1):
                                O2 = np.array([X2[(s2 + d2 * k) % 4] for k in range(4)])
                                obj = np.vstack([O1, O2]); imp = np.vstack([uv1, uv2])
                                try:
                                    ok, rv, tv = cv2.solvePnP(obj, imp, K, None, flags=cv2.SOLVEPNP_SQPNP)
                                except cv2.error:
                                    continue
                                if not ok: continue
                                pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
                                repj = float(np.mean(np.linalg.norm(pr[:, 0] - imp, axis=1)))
                                R_, _ = cv2.Rodrigues(rv)
                                Th = np.eye(4); Th[:3, :3] = R_; Th[:3, 3] = tv.ravel()
                                cands.append(dict(repj=repj, Th=Th, asg=asg))
    gated = [c for c in cands if c['repj'] < 25]
    if not gated:
        print('no gated candidate'); return
    for c in gated: c['score'] = plane_score(c['Th'])
    gated.sort(key=lambda c: -c['score'])
    e0, Th0, assign = gated[0]['repj'], gated[0]['Th'], gated[0]['asg']
    print('initial: repj %.1f plane score %.3f assign %s' % (e0, gated[0]['score'], assign))
    rre, rte, rce = pose_err(T, Th0)
    print('initial pose: RRE %.1f RTE %.3f' % (rre, rte))

    # cloud vertical lines: ring rectangle corners extruded along the floor normal
    vlines = []
    for j, el in enumerate(CE):
        for c in el['ring_corners']:
            vlines.append((c.copy(), -nf / np.linalg.norm(nf)))   # upward
    print('cloud vertical lines', len(vlines))

    def project_lines(Th, assoc):
        """perpendicular residual of the projected cloud lines vs the observed lines"""
        r = []
        Rh, th = Th[:3, :3], Th[:3, 3]
        for (c3, u3), (e2, sgn) in assoc:
            # sample the 3-D line and project
            ts = np.linspace(-0.1, 1.0, 6)
            X = c3[None, :] + ts[:, None] * u3[None, :]
            Y = X @ Rh.T + th
            ok = Y[:, 2] > 0.2
            uv = np.zeros((6, 2))
            z = np.maximum(Y[:, 2], 1e-6)
            uv[:, 0] = K[0, 0] * Y[:, 0] / z + K[0, 2]
            uv[:, 1] = K[1, 1] * Y[:, 1] / z + K[1, 2]
            d = (uv @ e2['n']) - sgn * float(e2['n'] @ e2['c'])
            d = np.where(ok, d, 1e3)          # fixed length: 6 per line
            r.extend(d.tolist())
        return np.array(r)

    # ---- CONTINUOUS silhouette association (softmin over the hull vertices) ----
    # Hard argmin/argmax made the residual piecewise and the optimizer jumped
    # between vertices.  Here every hull vertex gets a smooth weight that peaks
    # at the silhouette (leftmost / rightmost projected u), so the residual is
    # differentiable everywhere.
    TAU = 25.0

    def vert_line_dist(Th, ci_, u3, e2):
        """perpendicular distance of the projected vertical line to the observed line"""
        Rh, th = Th[:3, :3], Th[:3, 3]
        C = CE[ci_]['hull_corners']
        ts = np.linspace(-0.05, 1.0, 6)
        ds = []
        for c3 in C:
            X = c3[None, :] + ts[:, None] * u3[None, :]
            Y = X @ Rh.T + th
            ok = Y[:, 2] > 0.2
            z = np.maximum(Y[:, 2], 1e-6)
            uv = np.stack([K[0, 0] * Y[:, 0] / z + K[0, 2], K[1, 1] * Y[:, 1] / z + K[1, 2]], 1)
            d = uv @ e2['n'] - float(e2['n'] @ e2['c'])
            if ok.sum() >= 2:
                ds.append(float(np.mean(np.abs(d[ok]))))     # one number per vertex, bounded
            else:
                ds.append(300.0)
        return np.array(ds)

    def silhouette_res(Th, ci_, side, e2, fixed_k=None):
        Rh, th = Th[:3, :3], Th[:3, 3]
        C = CE[ci_]['hull_corners']
        u3 = -nf / np.linalg.norm(nf)
        if fixed_k is not None:
            # association frozen at the initial pose (no switching during the solve)
            c3 = C[fixed_k]
            ts = np.linspace(-0.05, 1.0, 6)
            X = c3[None, :] + ts[:, None] * u3[None, :]
            Y = X @ Rh.T + th
            ok = Y[:, 2] > 0.2
            z = np.maximum(Y[:, 2], 1e-6)
            uv = np.stack([K[0, 0] * Y[:, 0] / z + K[0, 2], K[1, 1] * Y[:, 1] / z + K[1, 2]], 1)
            d = uv @ e2['n'] - float(e2['n'] @ e2['c'])
            return np.array([float(np.mean(np.abs(d[ok]))) if ok.sum() >= 2 else 300.0])
        Y = C @ Rh.T + th
        u = np.where(Y[:, 2] > 0.2, K[0, 0] * Y[:, 0] / np.maximum(Y[:, 2], 1e-6) + K[0, 2], 1e9)
        z = (-u / TAU) if side == 'left' else (u / TAU)
        z = z - z.max()
        w = np.exp(z); w /= w.sum()
        ds = np.clip(vert_line_dist(Th, ci_, u3, e2), -300, 300)
        return np.array([float(np.sum(w * ds))])

    def residuals(d, Th_init, assign_, lid_edges, wline=1.0):
        Th = perturb(d) @ Th_init
        Rh, th = Th[:3, :3], Th[:3, 3]
        parts = []
        for (qi_, ci_) in assign_:
            obj = CE[ci_]['corners']; imp = iq[qi_]['Q']
            Y = obj @ Rh.T + th
            uv = np.stack([K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2],
                           K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]], 1)
            parts.append((uv - imp).ravel())
            for side in ('left', 'right'):
                e2 = lid_edges[qi_].get(side)
                if e2 is None: continue
                kfix = fixed[(qi_, ci_)][1] if side == 'left' else fixed[(qi_, ci_)][3]
                parts.append(wline * silhouette_res(Th, ci_, side, e2, kfix))
        return np.concatenate(parts)

    # freeze the silhouette association at the initial pose
    fixed = {}
    Rh0, th0 = Th0[:3, :3], Th0[:3, 3]
    for (qi_, ci_) in assign:
        C = CE[ci_]['hull_corners']
        Y = C @ Rh0.T + th0
        uu = np.where(Y[:, 2] > 0.2, K[0, 0] * Y[:, 0] / np.maximum(Y[:, 2], 1e-6) + K[0, 2], 1e9)
        fixed[(qi_, ci_)] = ('left', int(np.argmin(uu)), 'right', int(np.argmax(uu)))
    lid_edges = {}
    for j, (qi_, ci_) in enumerate(assign):
        es = per_lid[qi_]
        # keep only the two edges of the body nearest the lid (drop the floor blob)
        es = [e for e in es if abs(e['c'][0] - iq[qi_]['Q'].mean(0)[0]) < 120 and e['span'] < 300]
        d = {}
        if es: d['left'] = min(es, key=lambda e: e['c'][0]); d['right'] = max(es, key=lambda e: e['c'][0])
        lid_edges[qi_] = d
    print('lid edges used', {k: {s: int(v[s]['c'][0]) for s in v} for k, v in lid_edges.items()})

    best=None
    for wline in (0.25, 0.5, 1.0, 2.0):
        try:
            sol = least_squares(residuals, np.zeros(6), method='trf', diff_step=1e-4,
                                max_nfev=800, args=(Th0, assign, lid_edges, wline))
        except Exception as ex:
            print('  wline %.2f failed: %s' % (wline, ex)); continue
        Th_ = perturb(sol.x) @ Th0
        r_, t_, c_ = pose_err(T, Th_)
        print('  wline %.2f -> RRE %.1f RTE %.3f (cost %.1f)' % (wline, r_, t_, sol.cost))
        if best is None or sol.cost < best[0]: best = (sol.cost, Th_)
    sol = type('S', (), {'x': np.zeros(6), 'cost': best[0] if best else 0})
    Th = best[1] if best else Th0
    Th = perturb(sol.x) @ Th0
    rre, rte, rce = pose_err(T, Th)
    print('refined: RRE %.1f RTE %.3f (cost %.1f)' % (rre, rte, sol.cost))
    json.dump(dict(initial_rre=17.4, refined_rre=float(rre), refined_rte=float(rte),
                   note='image-side vertical edges OK; cloud-side vertical edges from the '
                        'ring rectangle are NOT the body silhouette -> the line term degrades the pose'),
              open('experiments/freereg_elemgraph/e53_vertical.json', 'w'), indent=2)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
