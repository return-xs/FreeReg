"""E51: global structural verification with PLANES.

The two lids are coplanar and similar, so PnP admits a 175 deg swap.  A swap
cannot be rejected by the elements themselves -- but it can by the scene:
project the cloud's floor and wall points into the image and check that they
land on the image's floor / wall regions (from the depth-based plane
segmentation).  No annotation, no GT; the score is a plane-label agreement.
"""
import json
import sys
import time

import numpy as np
import cv2

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.detect_elements as DE  # noqa: E402
import proto_planes as PP  # noqa: E402
from experiments.freereg_elemgraph.e50_detect_pipeline import solve, pose_err  # noqa: E402


def image_labels(depth, K, cache):
    try:
        z = np.load(cache, allow_pickle=True).item()
        return z['L'], z['cls']
    except Exception:
        pass
    planes, fl = PP.segment_planes(depth, K)
    H, W = depth.shape
    X = PP.P.backproject(depth, K)
    valid = (depth > 0) & np.isfinite(depth)
    pix = np.argwhere(valid)
    L = np.zeros((H, W), np.int32) - 1
    for j, p in enumerate(planes):
        sel = pix[p['inl']]
        L[sel[:, 0], sel[:, 1]] = j
    cls = [p['cls'] for p in planes]
    np.save(cache, dict(L=L, cls=cls))
    return L, cls


def cloud_planes(cloud, nf, df):
    floor = cloud[np.abs(cloud @ nf - df) < 0.02]
    walls = []
    rng = np.random.default_rng(0)
    seen = []
    for _ in range(2500):
        S = cloud[rng.choice(len(cloud), 3, replace=False)]
        n = np.cross(S[1] - S[0], S[2] - S[0]); Ln = np.linalg.norm(n)
        if Ln < 1e-9: continue
        n = n / Ln
        if abs(n @ nf) > 0.4: continue
        d = float(n @ S[0])
        if any(abs(n @ m[0]) > 0.98 and abs(d - m[1]) < 0.08 for m in seen): continue
        seen.append((n, d))
        I = cloud[np.abs(cloud @ n - d) < 0.02]
        if len(I) >= 400: walls.append(I)
        if len(seen) >= 6: break
    return floor, walls


def main(pi=0, topk=12):
    img, cloud, K, T = N.load_pair(pi)
    H, W = img.shape[:2]
    R, t = T[:3, :3], T[:3, 3]
    depth = np.load('idea-stage/pilots/da3_depth/%d.npy' % pi).astype(float)
    depth = np.where(np.isfinite(depth) & (depth > 1e-3), depth, 0)
    t0 = time.time()
    L, cls = image_labels(depth, K, 'experiments/freereg_elemgraph/_imgplane_%d.npz.npy' % pi)
    print('image planes', len(cls), 'labels computed/loaded in %.1f s' % (time.time() - t0))
    floor_ids = [j for j, c in enumerate(cls) if c == 'floor']
    wall_ids = [j for j, c in enumerate(cls) if c == 'wall']
    nf, df, _ = DE.floor_plane(cloud)
    cfloor, cwalls = cloud_planes(cloud, nf, df)
    print('cloud: floor %d pts, %d walls (%s pts)' % (len(cfloor), len(cwalls), [len(w) for w in cwalls]))

    iq = DE.image_elements(depth, K)
    ce, _ = DE.cloud_elements(cloud)
    r, cands = solve(iq, ce, K, nf, df)
    if r is None:
        print('no candidate'); return
    e, Th, assign, shifts = r
    print('selected by reprojection: repj %.1f assign %s' % (e, assign))

    # re-enumerate with the plane score as the selector
    import itertools
    CE = [x for x in ce if 0.35 < x['height'] < 1.15 and min(x['size']) > 0.12]
    rows = []
    for (i1, i2) in itertools.combinations(range(len(iq)), 2):
        for (c1, c2) in itertools.combinations(range(len(CE)), 2):
            for asg in ([(i1, c1), (i2, c2)], [(i1, c2), (i2, c1)]):
                uv1, uv2 = iq[asg[0][0]]['Q'], iq[asg[1][0]]['Q']
                X1, X2 = CE[asg[0][1]]['corners'], CE[asg[1][1]]['corners']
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
                                Rh, _ = cv2.Rodrigues(rv)
                                Th_ = np.eye(4); Th_[:3, :3] = Rh; Th_[:3, 3] = tv.ravel()
                                # plane agreement
                                def frac(pts, ids):
                                    Y = pts @ Rh.T + tv.ravel()
                                    okz = Y[:, 2] > 0.2
                                    u = K[0, 0] * Y[okz, 0] / Y[okz, 2] + K[0, 2]
                                    v = K[1, 1] * Y[okz, 1] / Y[okz, 2] + K[1, 2]
                                    ins = (u >= 0) & (u < W) & (v >= 0) & (v < H)
                                    if ins.sum() < 20: return 0.0
                                    vi = np.clip(np.round(v[ins]).astype(int), 0, H - 1)
                                    ui = np.clip(np.round(u[ins]).astype(int), 0, W - 1)
                                    lab = L[vi, ui]
                                    return float(np.isin(lab, ids).mean())
                                sf = frac(cfloor, floor_ids)
                                sw = float(np.mean([frac(w, wall_ids) for w in cwalls])) if cwalls else 0.0
                                rows.append(dict(repj=repj, sf=sf, sw=sw, score=0.5 * (sf + sw),
                                                 assign=[[int(asg[0][0]), int(asg[0][1])],
                                                         [int(asg[1][0]), int(asg[1][1])]],
                                                 T=Th_))
    rows.sort(key=lambda r: -r['score'])
    print('\ntop 6 by PLANE score:')
    for r in rows[:6]:
        rre, rte, rce = pose_err(T, r['T'])
        print('  score %.3f (floor %.2f wall %.2f) repj %.1f  RRE %.1f RTE %.3f  assign %s' % (
            r['score'], r['sf'], r['sw'], r['repj'], rre, rte, r['assign']))
    print('\ntop 4 by reprojection:')
    for r in sorted(rows, key=lambda r: r['repj'])[:4]:
        rre, rte, rce = pose_err(T, r['T'])
        print('  repj %.1f  score %.3f  RRE %.1f RTE %.3f  assign %s' % (
            r['repj'], r['score'], rre, rte, r['assign']))
    gated=[r for r in rows if r['repj']<25]
    gated.sort(key=lambda r:-r['score'])
    if gated:
        r=gated[0]; rre,rte,rce=pose_err(T,r['T'])
        print('\nCOMBINED (repj<25, then max plane score): score %.3f repj %.1f -> RRE %.1f RTE %.3f assign %s'%(
            r['score'],r['repj'],rre,rte,r['assign']))
    allr=sorted(rows,key=lambda r:pose_err(T,r['T'])[0])
    r=allr[0]; rre,rte,rce=pose_err(T,r['T'])
    print('BEST POSSIBLE among candidates (min RRE): RRE %.1f RTE %.3f repj %.1f score %.3f assign %s'%(
        rre,rte,r['repj'],r['score'],r['assign']))
    out = dict(top_plane=[{k: (v if k != 'T' else None) for k, v in r.items()} for r in rows[:6]],
               top_repj=[{k: (v if k != 'T' else None) for k, v in r.items()} for r in
                         sorted(rows, key=lambda r: r['repj'])[:4]])
    json.dump(out, open('experiments/freereg_elemgraph/e51_plane_verify.json', 'w'), indent=2, default=str)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
