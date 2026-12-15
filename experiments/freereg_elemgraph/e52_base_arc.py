"""E52: cross-height structure -- the visible BASE CONTACT ARC.

Lids alone are coplanar and the two bins are similar, so the correspondence set
admits a swap (E50) and even the best candidate is 17.4 deg (E51).
Add the floor contact: both sides observe the SAME visible base edge.
  cloud : base-ring points -> principal axis -> the arc's two endpoints
  image : the object mask's bottom contour -> its two endpoints
No annotation, no GT.
"""
import itertools
import json
import sys

import numpy as np
import cv2

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.detect_elements as DE  # noqa: E402
from experiments.freereg_elemgraph.e50_detect_pipeline import pose_err  # noqa: E402


def ring_endpoints(cloud, e, n):
    """the two ends of the visible base arc, in 3D"""
    idx = e['ring_idx']
    P = cloud[idx]
    # principal direction of the ring in the floor plane
    Pc = P - P.mean(0)
    _, _, vt = np.linalg.svd(Pc, full_matrices=False)
    u = vt[0] - (vt[0] @ n) * n
    u /= np.linalg.norm(u)
    t = Pc @ u
    lo, hi = np.percentile(t, 3), np.percentile(t, 97)
    return P[t <= lo].mean(0), P[t >= hi].mean(0)


def main(pi=0):
    img, cloud, K, T = N.load_pair(pi)
    H, W = img.shape[:2]
    depth = np.load('idea-stage/pilots/da3_depth/%d.npy' % pi).astype(float)
    depth = np.where(np.isfinite(depth) & (depth > 1e-3), depth, 0)
    nf, df, _ = DE.floor_plane(cloud)
    iq = DE.image_elements(depth, K)
    ce, _ = DE.cloud_elements(cloud)
    CE = [x for x in ce if 0.35 < x['height'] < 1.15 and min(x['size']) > 0.12]
    print('img %d  cloud %d' % (len(iq), len(CE)))
    if len(iq) < 2 or len(CE) < 2:
        print('not enough elements'); return
    # image base endpoints per element
    base = []
    for q in iq:
        r = DE.image_base_corners(depth, K, q['Q'])
        base.append(r)
    for j, r in enumerate(base):
        print('img elem %d base %s' % (j, 'fail' if r is None else
              (np.round(r['left'], 0).tolist(), np.round(r['right'], 0).tolist())))
    for j, e in enumerate(CE):
        a, b = ring_endpoints(cloud, e, nf)
        e['base_ends'] = (a, b)
        print('cloud elem %d base ends %s %s' % (j, np.round(a, 2).tolist(), np.round(b, 2).tolist()))

    rows = []
    # correct element pairing: nearest in the annotation-free sense = try both
    for asg in (((0, 0), (1, 1)), ((0, 1), (1, 0))):
        (i1, c1), (i2, c2) = asg
        if base[i1] is None or base[i2] is None: continue
        uv1, uv2 = iq[i1]['Q'], iq[i2]['Q']
        X1, X2 = CE[c1]['corners'], CE[c2]['corners']
        b1 = [base[i1]['left'], base[i1]['right'], base[i1]['mid']]
        b2 = [base[i2]['left'], base[i2]['right'], base[i2]['mid']]
        A1 = [CE[c1]['base_ends'][0], CE[c1]['base_ends'][1]]
        A2 = [CE[c2]['base_ends'][0], CE[c2]['base_ends'][1]]
        for s1 in range(4):
            for d1 in (1, -1):
                O1 = np.array([X1[(s1 + d1 * k) % 4] for k in range(4)])
                for s2 in range(4):
                    for d2 in (1, -1):
                        O2 = np.array([X2[(s2 + d2 * k) % 4] for k in range(4)])
                        # base: image left/right <-> cloud ends, both orders
                        for o1 in (0, 1):
                            for o2 in (0, 1):
                                obj = np.vstack([O1, O2, [A1[o1], A1[1 - o1]], [A2[o2], A2[1 - o2]]])
                                imp = np.vstack([uv1, uv2, [b1[0], b1[1]], [b2[0], b2[1]]])
                                try:
                                    ok, rv, tv = cv2.solvePnP(obj, imp, K, None, flags=cv2.SOLVEPNP_SQPNP)
                                except cv2.error:
                                    continue
                                if not ok: continue
                                pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
                                repj = float(np.mean(np.linalg.norm(pr[:, 0] - imp, axis=1)))
                                R_, _ = cv2.Rodrigues(rv)
                                Th = np.eye(4); Th[:3, :3] = R_; Th[:3, 3] = tv.ravel()
                                rre, rte, rce = pose_err(T, Th)
                                rows.append(dict(repj=repj, rre=rre, rte=rte, asg=asg,
                                                 shifts=(s1, d1, s2, d2), ends=(o1, o2)))
    rows.sort(key=lambda r: r['repj'])
    print('\ntop 6 by reprojection (lids + base arc):')
    for r in rows[:6]:
        print('  repj %.1f  RRE %.1f RTE %.3f  asg %s ends %s' % (
            r['repj'], r['rre'], r['rte'], r['asg'], r['ends']))
    best = min(rows, key=lambda r: r['rre'])
    print('\nbest possible: RRE %.1f RTE %.3f repj %.1f asg %s' % (
        best['rre'], best['rte'], best['repj'], best['asg']))
    json.dump(dict(rows=[{k: v for k, v in r.items()} for r in rows[:40]],
                   best=best), open('experiments/freereg_elemgraph/e52_base_arc.json', 'w'),
              indent=2, default=str)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
