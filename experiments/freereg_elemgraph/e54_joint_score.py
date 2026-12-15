"""E54: the vertical side edges select the pose among the CANDIDATES.

Gradient refinement from a 17 deg initial pose was unstable (the line term has a
switching association).  Instead, every candidate pose is scored by
  * point re-projection,
  * plane agreement  (E51),
  * vertical-edge agreement (softmin over the cloud footprint-hull vertices),
and the candidate is chosen by the combined score.  No gradient, no GT.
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
import experiments.freereg_elemgraph.e53_vertical as V  # noqa: E402
from experiments.freereg_elemgraph.e50_detect_pipeline import pose_err  # noqa: E402


def best_pose(pi=0):
    """returns (Th, info) with the reprojection-gated plane selection"""
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = _run(pi)
    return out


def main(pi=0):
    _run(pi)


def _run(pi=0):
    img, cloud, K, T = N.load_pair(pi)
    H, W = img.shape[:2]
    R, t = T[:3, :3], T[:3, 3]
    depth = np.load('idea-stage/pilots/da3_depth/%d.npy' % pi).astype(float)
    depth = np.where(np.isfinite(depth) & (depth > 1e-3), depth, 0)
    nf, df, _ = DE.floor_plane(cloud)
    iq = DE.image_elements(depth, K)
    ce, _ = DE.cloud_elements(cloud)
    CE = [x for x in ce if 0.35 < x['height'] < 1.15 and min(x['size']) > 0.12]
    edges = [e for e in V.body_edges(img) if e['span'] < 300]
    if len(iq) < 2 or len(CE) < 2:
        print('not enough elements'); return
    # image side edges per lid
    lid_x = [q['Q'].mean(0)[0] for q in iq]
    lid_edges = {}
    for j, x in enumerate(lid_x):
        es = [e for e in edges if abs(e['c'][0] - x) < 120]
        d = {}
        if es:
            d['left'] = min(es, key=lambda e: e['c'][0]); d['right'] = max(es, key=lambda e: e['c'][0])
        lid_edges[j] = d
    print('lid edges', {k: {s: int(v[s]['c'][0]) for s in v} for k, v in lid_edges.items()})
    # plane labels (cached)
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
    TAU = 25.0
    up = -nf / np.linalg.norm(nf)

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

    def line_score(Th, asg):
        Rh, th = Th[:3, :3], Th[:3, 3]
        tot, n = 0.0, 0
        for (qi_, ci_) in asg:
            C = CE[ci_]['hull_corners']
            Y = C @ Rh.T + th
            ok = Y[:, 2] > 0.2
            if ok.sum() < 2: return 1e3
            u = K[0, 0] * Y[:, 0] / np.maximum(Y[:, 2], 1e-6) + K[0, 2]
            u = np.where(ok, u, 1e9)
            for side, ids in (('left', np.argmin(u)), ('right', np.argmax(u))):
                e2 = lid_edges[qi_].get(side)
                if e2 is None: continue
                c3 = C[ids]
                ts = np.linspace(-0.05, 1.0, 6)
                X = c3[None, :] + ts[:, None] * up[None, :]
                Yl = X @ Rh.T + th
                ok2 = Yl[:, 2] > 0.2
                zz = np.maximum(Yl[:, 2], 1e-6)
                uv = np.stack([K[0, 0] * Yl[:, 0] / zz + K[0, 2], K[1, 1] * Yl[:, 1] / zz + K[1, 2]], 1)
                dd = uv @ e2['n'] - float(e2['n'] @ e2['c'])
                if ok2.sum() >= 2:
                    tot += float(np.mean(np.abs(dd[ok2]))); n += 1
        return tot / max(n, 1)

    rows = []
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
                                rows.append(dict(repj=repj, Th=Th, asg=asg))
    for r in rows:
        r['plane'] = plane_score(r['Th'])
        r['line'] = line_score(r['Th'], r['asg'])
    print('\ncandidates %d' % len(rows))
    gated = [r for r in rows if r['repj'] < 25]
    print('gated (repj<25): %d' % len(gated))
    for r in sorted(gated, key=lambda r: -r['plane'])[:5]:
        rre, rte, rce = pose_err(T, r['Th'])
        print('   gated: repj %.1f plane %.3f line %.1f -> RRE %.1f RTE %.3f asg %s'
              % (r['repj'], r['plane'], r['line'], rre, rte, r['asg']))
    for name, key in (('reproj', lambda r: r['repj']),
                      ('plane', lambda r: -r['plane']),
                      ('line', lambda r: r['line']),
                      ('plane+line', lambda r: -(0.5 * r['plane'] + 0.5 * (1 - min(r['line'], 200) / 200)))):
        r = min(rows, key=key)
        rre, rte, rce = pose_err(T, r['Th'])
        print('  %-11s repj %.1f plane %.3f line %.1f px -> RRE %.1f RTE %.3f asg %s'
              % (name, r['repj'], r['plane'], r['line'], rre, rte, r['asg']))
    if gated:
        g2 = sorted(gated, key=lambda r: -(0.6 * r['plane'] + 0.4 * (1 - min(r['line'], 120) / 120)))
        r = g2[0]; rre, rte, rce = pose_err(T, r['Th'])
        print('  gated+plane+line -> RRE %.1f RTE %.3f (plane %.3f line %.1f)' % (rre, rte, r['plane'], r['line']))
        # top plane-scored candidate is the output
        gp = sorted(gated, key=lambda r: -r['plane'])
        out_pose = gp[0]['Th']
        rr, tt, cc = pose_err(T, out_pose)
    else:
        out_pose = None; rr = tt = cc = float('nan')
    rows.sort(key=lambda r: -(0.5 * r['plane'] + 0.5 * (1 - min(r['line'], 200) / 200)))
    json.dump([{k: (v if k != 'Th' else None) for k, v in r.items()} for r in rows[:10]],
              open('experiments/freereg_elemgraph/e54_joint_score.json', 'w'), indent=2, default=str)
    return out_pose, dict(rre=rr, rte=tt, rce=cc, gated=len(gated),
                          plane=gp[0]['plane'] if gated else None,
                          line=gp[0]['line'] if gated else None,
                          asg=gp[0]['asg'] if gated else None)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
