"""E65h: does ICP refinement help more when started from the CORNER coarse pose?

Arms (same ICP, same DA3 surface, scale frozen per start pose):
  C0  centroid coarse (E14 Umeyama)            -> ICP
  C1  corner coarse (E65 detected-corner PnP)  -> ICP
  C2  corner coarse + centroid ICP solution as init?  (not used)
Each arm reports the coarse and refined RRE/RTE.
"""
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, '/home/data/return/paper_exam/MatchAnything')

from experiments.freereg_elemgraph import e14_mit76 as E14, e14_match as M  # noqa: E402
from experiments.freereg_multiedge.common import load_pair  # noqa: E402
from experiments.freereg_e65_corners.e65_corner_pnp import detect_box, room_frame  # noqa: E402
from experiments.freereg_e65_corners.e65g_fine_ablation import (  # noqa: E402
    render, icp_point_plane, pose_err)

CODES = ['LB', 'RB', 'LW', 'RW', 'WC']


def corner_pose(P, cloud, K, A, P2, E):
    """The corner PnP from pipeline_flow_1 (detected 2-D/3-D corners, cyclic enum)."""
    import cv2
    from experiments.freereg_multiedge.structedge import structural_edges
    S = structural_edges(P)
    img_corners = {}
    for code in ('LB', 'RB'):
        uv0 = P2[E[code]['img']]; cu, cv = uv0[:, 0].mean(), uv0[:, 1].mean()
        import scipy.ndimage as ndi
        n0 = S['N'][int(cv), int(cu)]; z0 = P['da3'][int(cv), int(cu)]
        m = (np.abs(S['N'] @ n0) > 0.92) & (np.abs(P['da3'] - z0) < 0.12) & (P['da3'] > 0)
        li, _ = ndi.label(m, structure=np.ones((3, 3)))
        reg = li == li[int(cv), int(cu)]
        er = ndi.binary_erosion(reg, np.ones((3, 3)))
        ys, xs = np.nonzero(reg & ~er)
        xy = np.stack([xs, ys], 1).astype(float)
        (cx, cy), (w, h), th = cv2.minAreaRect(xy.astype(np.float32))
        c_, s_ = np.cos(np.radians(th)), np.sin(np.radians(th))
        img_corners[code] = np.array([[cx + c_ * a - s_ * b, cy + s_ * a + c_ * b]
                                      for a, b in [(-w / 2, -h / 2), (w / 2, -h / 2),
                                                   (w / 2, h / 2), (-w / 2, h / 2)]])

    up, dfl, e1, e2 = room_frame(cloud)
    Xc = []
    for code, base in (('LB', 'LW'), ('RB', 'RW')):
        c0 = A[E[code]['cld']].mean(0)
        t3, b3, _, _, _ = detect_box(cloud, c0, up, dfl, e1, e2)
        Xc.append((code, base, t3, b3))
    best = None
    for s1 in range(4):
      for d1 in (1, -1):
        for s2 in range(4):
          for d2 in (1, -1):
            for miss in range(4):
              X3, uv2 = [], []
              for code, base, t3, b3 in Xc:
                  iu = P2[E[code]['img']]; bu = P2[E[base]['img']]
                  for i in range(4):
                      X3.append(t3[(s1 + d1 * i) % 4]); uv2.append(iu[i])
                  avail = [q for q in range(4) if q != miss]
                  for j in range(3):
                      X3.append(b3[avail[(s2 + d2 * j) % 3]]); uv2.append(bu[j])
              X3a = np.array(X3, np.float64); Ua = np.array(uv2, np.float64)
              okp, rv, tv = cv2.solvePnP(X3a, Ua, K, None, flags=cv2.SOLVEPNP_EPNP)
              if not okp:
                  continue
              rv, tv = cv2.solvePnPRefineLM(X3a, Ua, K, None, rv, tv)
              pr, _ = cv2.projectPoints(X3a, rv, tv, K, None)
              e = float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - Ua, axis=1)))
              if best is None or e < best[0]:
                  R, _ = cv2.Rodrigues(rv)
                  best = (e, R, tv.ravel())
    return best[1], best[2], best[0]


def main():
    P = load_pair(0); cloud = P['cloud']; K = P['K']; D = P['da3']; T = P['T']
    A = None
    from experiments.freereg_elemgraph import e14_nodes as N
    A = N.ann_cloud(); E = N.ELEMENTS
    P2 = N.ann_image()

    # C0: centroid
    ni, nc, _, _, _ = E14.build('render', 0)
    asg = M.match(ni, nc, CODES)
    s0, R0, t0 = E14.fit_nodes(ni, nc, asg, CODES)
    # C1: corner
    R1, t1, e1px = corner_pose(P, cloud, K, A, P2, E)

    from experiments.freereg_multiedge.structedge import da3_normals
    for name, s, R, t, s_known in (('centroid', s0, R0, t0, False),
                                   ('corner', 1.0, R1, t1, True)):
        Dc = render(cloud, s, R, t, K)
        ok = (Dc > 0) & (D > 0)
        s_fr = float(np.exp(np.median(np.log(D[ok]) - np.log(Dc[ok]))))
        Dm = D / s_fr
        Nm, _, _ = da3_normals(Dm, K, win=13)
        rr0, tt0 = pose_err(T, R, t, s)
        print('%s coarse: s=%.3f frozen=%.3f  RRE %.2f  RTE %.3f' % (name, s, s_fr, rr0, tt0))
        for wname in ('uniform', 'inv_unc'):
            w = None if wname == 'uniform' else 1.0 / np.maximum(cloud[:, 2], 0.3) ** 2
            Rr, tr = icp_point_plane(cloud, s, R, t, Dm, Nm, K, iters=5, weights=w)
            rr, tt = pose_err(T, Rr, tr, s)
            print('   ICP %-8s RRE %.2f  RTE %.3f' % (wname, rr, tt))


if __name__ == '__main__':
    main()
