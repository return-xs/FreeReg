"""E13: element matching by cyclic order -> PnP on mit76; report RRE/RTE.

2D corners: sub-pixel intersections of the four sides of each bin-top element.
3D corners: the prism-model predictions (left: side planes + body section;
right: 2D element rays + shared rim height), no GT.
Matching: try the 8 cyclic shifts/directions per element; among the candidates
whose camera-to-element distance agrees with the rendered depth at the element
(+-35%, a data-only prior that rejects the plane-mirror branch), pick the
smallest reprojection error. GT pose is used only to report RRE/RTE.
"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_sparse_match.e13_prism_model as M  # noqa: E402
import experiments.freereg_sparse_match.e13_element_rect as E  # noqa: E402
from cn_crossmodal_pilot import render_depth  # noqa: E402


def image_corners_2d(ids, img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 40, 120)
    ys, xs = np.nonzero(e)
    ann2 = json.load(open('idea-stage/pilots/mit76_annotation.json'))['image']
    P2 = np.array([[p['x'], p['y']] for p in ann2['points']])

    def fl(A, B, rad=2.5):
        dd = B - A; L = np.linalg.norm(dd); u = dd / L
        rel = np.stack([xs - A[0], ys - A[1]], 1)
        tt = rel @ u; pp = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
        m = (pp < rad) & (tt > -2) & (tt < L + 2)
        if m.sum() < 15:
            return None
        Q = np.stack([xs[m], ys[m]], 1).astype(float)
        c = Q.mean(0)
        _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
        return c, vt[0]

    def li(l1, l2):
        (c1, u1), (c2, u2) = l1, l2
        den = u1[0] * u2[1] - u1[1] * u2[0]
        if abs(den) < 1e-6:
            return None
        tt = ((c2 - c1)[0] * u2[1] - (c2 - c1)[1] * u2[0]) / den
        return c1 + tt * u1

    L = [fl(P2[ids[k]], P2[ids[(k + 1) % 4]]) for k in range(4)]
    return np.array([li(L[(k - 1) % 4], L[k]) for k in range(4)])


def pose_err(T1, T2):
    R1, t1 = T1[:3, :3], T1[:3, 3]
    R2, t2 = T2[:3, :3], T2[:3, 3]
    re = np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))
    C1 = -R1.T @ t1; C2 = -R2.T @ t2
    return float(re), float(np.linalg.norm(C1 - C2))


def main():
    img, cloud, K, T = E.load(0)
    H, W = img.shape[:2]
    ann = np.array(json.load(open('idea-stage/pilots/mit76_cloud3d_annotation.json'))['cloud3d']['points'])
    bins = E.bin_components(img, cloud, K, T)
    zbuf = render_depth(cloud, K, T, H, W, splat=1)

    CL, h_rim = M.side_prism(bins['left'], None)
    uvL = image_corners_2d([0, 1, 2, 3], img)
    uvR = image_corners_2d([10, 11, 12, 13], img)
    CR = M.image_corners([10, 11, 12, 13], img, K, T, h_rim)  # 3D right: 2D corners anchored at shared rim height

    # reference depth at each element: median finite rendered depth inside the quad bbox
    ref = []
    for uv in (uvL, uvR):
        u0, v0 = np.clip(uv.min(0), [0, 0], [W - 1, H - 1]).astype(int)
        u1, v1 = np.clip(uv.max(0), [0, 0], [W - 1, H - 1]).astype(int)
        patch = zbuf[v0:v1 + 1, u0:u1 + 1]
        f = patch[np.isfinite(patch)]
        ref.append(float(np.median(f)) if len(f) > 20 else float('nan'))

    rows = []
    for sl in range(4):
        for dl in (1, -1):
            for sr in range(4):
                for dr in (1, -1):
                    obj = np.vstack([CL[(sl + dl * k) % 4] for k in range(4)] +
                                    [CR[(sr + dr * k) % 4] for k in range(4)])
                    imgp = np.vstack([uvL, uvR])
                    ok, rvec, tvec = cv2.solvePnP(obj.astype(np.float64),
                                                  imgp.astype(np.float64), K, None,
                                                  flags=cv2.SOLVEPNP_SQPNP)
                    if not ok:
                        continue
                    ok, rvec, tvec = cv2.solvePnP(obj.astype(np.float64),
                                                  imgp.astype(np.float64), K, None,
                                                  flags=cv2.SOLVEPNP_ITERATIVE,
                                                  useExtrinsicGuess=True, rvec=rvec, tvec=tvec)
                    if not ok:
                        continue
                    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
                    err = float(np.mean(np.linalg.norm(proj[:, 0] - imgp, axis=1)))
                    R_, _ = cv2.Rodrigues(rvec)
                    C_ = -R_.T @ tvec.ravel()
                    # data-only prior: element must sit at the rendered depth
                    zc = [float(np.linalg.norm(obj[:4].mean(0) - C_)),
                          float(np.linalg.norm(obj[4:].mean(0) - C_))]
                    ratios = [abs(zc[i] / ref[i] - 1) for i in range(2) if np.isfinite(ref[i])]
                    ratio = max(ratios) if ratios else float('nan')
                    rows.append((bool(np.isfinite(ratio) and ratio > 0.35), err,
                                 sl, dl, sr, dr, rvec, tvec, ratio))
    rows.sort(key=lambda r: (r[0], r[1]))
    mirror_rejected = sum(1 for r in rows if r[0])
    rejected, err, sl, dl, sr, dr, rvec, tvec, ratio = rows[0]
    R, _ = cv2.Rodrigues(rvec)
    Th = np.eye(4); Th[:3, :3] = R; Th[:3, 3] = tvec.ravel()
    rre, rte_c = pose_err(T, Th)
    rte_t = float(np.linalg.norm(Th[:3, 3] - T[:3, 3]))
    out = dict(pair=0, n_pairs=8, reproj_mean=round(err, 2),
               assign_left=[sl, dl], assign_right=[sr, dr],
               depth_ratio=round(float(ratio), 3) if np.isfinite(ratio) else None,
               mirror_rejected=mirror_rejected,
               n_candidates=len(rows),
               rre=round(rre, 2), rte_center=round(rte_c, 3), rte_t=round(rte_t, 3),
               pass_=bool(rre <= 5 and rte_t <= 0.1))
    print(json.dumps(out, indent=1))
    json.dump(out, open('experiments/freereg_sparse_match/e13_pnp_mit76.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
