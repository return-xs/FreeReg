"""E50: annotation-free feed-forward registration on BOTH sides.

image : LSD quads (detect_elements.image_quads)
cloud : base ring -> oriented column -> top-face quads (detect_elements.cloud_elements)
match : enumerate pairs of image quads x pairs of cloud elements x assignments x
        cyclic orders, SQPNP, keep the smallest reprojection.
GT is used ONLY for scoring.
"""
import itertools
import json
import sys
import time

import numpy as np
import cv2

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.detect_elements as DE  # noqa: E402


def pose_err(T1, T2):
    """RRE in degrees, RTE = ||t_hat - t|| -- the SAME definition as E14's
    M.pose_err, so the two are comparable.  The camera-centre error is a
    different quantity (||C_hat - C||) and is reported separately."""
    R1, t1 = T1[:3, :3], T1[:3, 3]; R2, t2 = T2[:3, :3], T2[:3, 3]
    re = np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))
    rte = float(np.linalg.norm(t1 - t2))
    rce = float(np.linalg.norm((-R1.T @ t1) - (-R2.T @ t2)))
    return float(re), rte, rce


def solve(img_quads, cloud_els, K, nf, fd, max_img=6, max_cld=6):
    # an element part here is a lid-like thin quad; a prism candidate is a
    # column of a bin-like height.  Both rules are structural, not per-scene.
    # image side is now the depth-driven structural detector: every returned
    # quad is an up-facing lid, so no shape filter is needed.
    IQ = img_quads
    CE = [e for e in cloud_els if 0.35 < e['height'] < 1.15 and min(e['size']) > 0.12]
    IQ = IQ[:max_img]; CE = CE[:max_cld]
    if len(IQ) < 2 or len(CE) < 2:
        return None, 0
    best = None
    cands = 0
    for (i1, i2) in itertools.combinations(range(len(IQ)), 2):
        for (c1, c2) in itertools.combinations(range(len(CE)), 2):
            for assign in ([(i1, c1), (i2, c2)], [(i1, c2), (i2, c1)]):
                uv1 = IQ[assign[0][0]]['Q']; uv2 = IQ[assign[1][0]]['Q']
                X1 = CE[assign[0][1]]['corners']; X2 = CE[assign[1][1]]['corners']
                for s1 in range(4):
                    for d1 in (1, -1):
                        O1 = np.array([X1[(s1 + d1 * k) % 4] for k in range(4)])
                        for s2 in range(4):
                            for d2 in (1, -1):
                                O2 = np.array([X2[(s2 + d2 * k) % 4] for k in range(4)])
                                obj = np.vstack([O1, O2]); imp = np.vstack([uv1, uv2])
                                cands += 1
                                try:
                                    ok, rv, tv = cv2.solvePnP(obj, imp, K, None,
                                                              flags=cv2.SOLVEPNP_SQPNP)
                                except cv2.error:
                                    continue
                                if not ok: continue
                                ok, rv, tv = cv2.solvePnP(obj, imp, K, None,
                                                          flags=cv2.SOLVEPNP_ITERATIVE,
                                                          useExtrinsicGuess=True,
                                                          rvec=rv, tvec=tv)
                                if not ok: continue
                                pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
                                e = float(np.mean(np.linalg.norm(pr[:, 0] - imp, axis=1)))
                                R_, _ = cv2.Rodrigues(rv)
                                Y = obj @ R_.T + tv.ravel()
                                if (Y[:, 2] <= 0.1).any(): continue
                                # ---- data-only priors (indoor, upright camera) ----
                                # NB: camera y is DOWN and the camera is pitched, so a
                                # raw y-range is NOT a height.  Height is measured
                                # against the floor plane: h = n_f . Y, in metres.
                                nc_ = R_ @ nf                        # floor normal, camera frame
                                pc_ = fd + float(nc_ @ tv.ravel())   # floor offset, camera frame
                                if abs(nc_[1]) < 0.70:               # not upside down / rolled
                                    continue
                                hgt = Y @ nc_ - pc_                  # signed height above the floor
                                if not (0.15 < abs(hgt.mean()) < 1.40):  # lids sit ~0.7 m above the floor (sign of the normal is arbitrary)
                                    continue
                                if not (0.3 < Y[:, 2].mean() < 7.0):
                                    continue
                                if best is None or e < best[0]:
                                    R_, _ = cv2.Rodrigues(rv)
                                    Th = np.eye(4); Th[:3, :3] = R_; Th[:3, 3] = tv.ravel()
                                    best = (e, Th, assign, (s1, d1, s2, d2))
    return best, cands


def main(n_pairs=7):
    rows = []
    for pi in range(n_pairs):
        img, cloud, K, T = N.load_pair(pi)
        t0 = time.time()
        dep = np.load('idea-stage/pilots/da3_depth/%d.npy' % pi)
        tq = time.time(); iq = DE.image_elements(dep, K); t_q = time.time() - tq
        tc = time.time(); ce, _ = DE.cloud_elements(cloud); t_c = time.time() - tc
        nf_, fd_, _ = DE.floor_plane(cloud)
        r, cands = solve(iq, ce, K, nf_, fd_)
        t_all = time.time() - t0
        if r is None:
            rows.append(dict(pair=pi, ok=False, n_img=len(iq), n_cld=len(ce),
                             t_img=round(t_q, 2), t_cld=round(t_c, 2), t=round(t_all, 2)))
            print(rows[-1]); continue
        e, Th, assign, shifts = r
        rre, rte, rce = pose_err(T, Th)
        row = dict(pair=pi, ok=True, n_img=len(iq), n_cld=len(ce), cands=cands,
                   reproj=round(e, 2), rre=round(rre, 2), rte=round(rte, 3), rce=round(rce, 3),
                   t_img=round(t_q, 2), t_cld=round(t_c, 2), t=round(t_all, 2),
                   pass_=bool(rre <= 5 and rte <= 0.2),
                   assign=[[int(assign[0][0]), int(assign[0][1])],
                           [int(assign[1][0]), int(assign[1][1])]])
        rows.append(row); print(row)
    ok = [r for r in rows if r.get('ok')]
    n_pass = sum(bool(r.get('pass_')) for r in ok)
    print('\ncoverage %d/%d  success %d/%d (of solved)  **end-to-end RR %d/%d = %.3f**' % (
        len(ok), len(rows), n_pass, len(ok), n_pass, len(rows), n_pass / max(len(rows), 1)))
    if ok:
        print('  RRE med %.2f  RTE med %.3f  time med %.1f s' % (
            np.median([r['rre'] for r in ok]), np.median([r['rte'] for r in ok]),
            np.median([r['t'] for r in rows])))
    json.dump(rows, open('experiments/freereg_elemgraph/e50_detect_pipeline.json', 'w'), indent=2)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
