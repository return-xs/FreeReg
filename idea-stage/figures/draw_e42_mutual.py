"""E42 figure: the mutual-help mechanism (left bin -> pose, shared floor -> depth,
right bin's own footprint -> position check) and its error budget."""
import itertools
import json
import sys

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
matplotlib.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'AR PL UMing CN', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

sys.path.insert(0, '.'); sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N
import experiments.freereg_elemgraph.e31_lines as L
from experiments.freereg_elemgraph.e38_floor import fit_plane
from experiments.freereg_elemgraph.e42_centroid import quad_complete, score_like_for_like
from experiments.freereg_elemgraph.e39_leftanchor import pose_err, rays


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    P2, A = N.ann_image(), N.ann_cloud()
    R, t = T[:3, :3], T[:3, 3]

    Lw = A[N.ELEMENTS['LW']['cld']]
    near = cloud[np.linalg.norm(cloud - Lw.mean(0), axis=1) < 0.9]
    n, p0, _ = fit_plane(near)
    n, p0, _ = fit_plane(cloud[np.abs(cloud @ n - p0) < 0.10])
    hL = float(np.mean(A[N.ELEMENTS['LB']['cld']] @ n) - p0)

    QL = L.fit_lines(P2, N.ELEMENTS['LB']['img'], img)[1][:4]
    QW = L.fit_lines(P2, N.ELEMENTS['LW']['img'], img)[1][:len(N.ELEMENTS['LW']['img'])]
    Qb = L.fit_lines(P2, N.ELEMENTS['RW']['img'], img)[1][:len(N.ELEMENTS['RW']['img'])]
    Qt = L.fit_lines(P2, N.ELEMENTS['RB']['img'], img)[1][:len(N.ELEMENTS['RB']['img'])]
    CL, CW = A[N.ELEMENTS['LB']['cld']], A[N.ELEMENTS['LW']['cld']]
    cb_img = quad_complete(Qb).mean(0)

    Rc = np.vstack([A[N.ELEMENTS['RB']['cld']], A[N.ELEMENTS['RW']['cld']]]).mean(0)
    reg = cloud[np.linalg.norm(cloud - Rc, axis=1) < 0.35]
    hh = (reg @ n - p0) * np.sign(hL)
    foot = reg[(hh > 0.03) & (hh < 0.12)]
    cb_cld = foot.mean(0)

    # pose: left 7 + right base centroid (weight 0.3)
    best = None
    for sl in range(4):
        for dl in (1, -1):
            OL = np.array([CL[(sl + dl * k) % 4] for k in range(4)])
            for sub in itertools.combinations(range(4), 3):
                for st in range(3):
                    for dr in (1, -1):
                        O = np.vstack([OL, CW[[sub[(st + dr * j) % 3] for j in range(3)]]])
                        obj = np.vstack([O, cb_cld]); imp = np.vstack([np.vstack([QL, QW]), cb_img])
                        try:
                            ok, rv, tv = cv2.solvePnP(obj, imp, K, None, flags=cv2.SOLVEPNP_SQPNP)
                        except cv2.error:
                            continue
                        if not ok: continue
                        ok, rv, tv = cv2.solvePnP(obj, imp, K, None, flags=cv2.SOLVEPNP_ITERATIVE,
                                                  useExtrinsicGuess=True, rvec=rv, tvec=tv)
                        if not ok: continue
                        pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
                        res = np.linalg.norm(pr[:, 0] - imp, axis=1)
                        w = np.r_[np.ones(7), 0.3]
                        e = float(np.average(res, weights=w))
                        if best is None or e < best[0]:
                            R_, _ = cv2.Rodrigues(rv)
                            Th = np.eye(4); Th[:3, :3] = R_; Th[:3, 3] = tv.ravel()
                            best = (e, Th, res)
    e, Th, res = best
    Rh, th = Th[:3, :3], Th[:3, 3]
    nc = Rh @ n; pc = p0 + float(nc @ th)
    Xb = rays(Qb, K) * (pc / (rays(Qb, K) @ nc))[:, None]
    Xt = rays(Qt, K) * ((pc + hL) / (rays(Qt, K) @ nc))[:, None]
    Yb = A[N.ELEMENTS['RW']['cld']] @ R.T + t
    Yt = A[N.ELEMENTS['RB']['cld']] @ R.T + t
    rre, rte = pose_err(T, Th)
    print('pose', round(rre, 2), round(rte, 3),
          'base LF %.3f' % score_like_for_like(Xb, Yb)[1], 'top LF %.3f' % score_like_for_like(Xt, Yt)[1],
          'cb_img', cb_img)

    # ---------- figure 1: three panels ----------
    fig = plt.figure(figsize=(18, 5.6))
    ax = fig.add_subplot(1, 3, 1)
    ax.imshow(img)
    for code, Q, col in (('LB', QL, '#22c55e'), ('LW', QW, '#0ea5e9'),
                         ('RB', Qt, '#f59e0b'), ('RW', Qb, '#ef4444')):
        c = np.vstack([Q, Q[0]])
        ax.plot(c[:, 0], c[:, 1], '-o', lw=2, ms=4, color=col, label=code)
    ax.plot(*cb_img, 'X', ms=9, color='#ef4444', mec='white')
    # rays to the right bin's base/top corners (image side)
    for Q in (Qb, Qt):
        for u, v in Q:
            ax.plot([u, u], [v, H - 1], ':', lw=.6, color='gray', alpha=.5)
    ax.set_title('image: fitted structural quads + the two right-bin centroids (X)', fontsize=10)
    ax.axis('off'); ax.legend(fontsize=8, loc='lower left')

    ax = fig.add_subplot(1, 3, 2, projection='3d')
    for code, ids, col in (('LB', N.ELEMENTS['LB']['cld'], '#22c55e'),
                           ('LW', N.ELEMENTS['LW']['cld'], '#0ea5e9'),
                           ('RB', N.ELEMENTS['RB']['cld'], '#f59e0b'),
                           ('RW', N.ELEMENTS['RW']['cld'], '#ef4444')):
        P = A[ids] @ R.T + t
        ax.scatter(P[:, 0], P[:, 2], -P[:, 1], c=col, s=34, label=code, edgecolors='white', linewidths=.5)
    # estimated right base/top (camera frame)
    for X, col, lab in ((Xt, '#b45309', 'predicted top'), (Xb, '#7f1d1d', 'predicted base')):
        C = np.vstack([X, X[0]])
        ax.plot(C[:, 0], C[:, 2], -C[:, 1], '-o', lw=2.4, ms=5, color=col, label=lab)
    # floor patch around the two bins
    allp = cloud[np.abs(cloud @ n - p0) < 0.03]
    allp = allp[np.linalg.norm(allp - Lw.mean(0), axis=1) < 1.6]
    Yf = allp @ R.T + t
    ax.scatter(Yf[::4, 0], Yf[::4, 2], -Yf[::4, 1], c='#cbd5e1', s=1, alpha=.5)
    ax.set_xlabel('x'); ax.set_ylabel('z (depth)'); ax.set_zlabel('-y (up)')
    ax.view_init(elev=18, azim=-105)
    ax.set_title('camera frame: cloud corners (dots) vs predicted right prism (lines)', fontsize=10)
    ax.legend(fontsize=7, loc='upper left', ncol=2)

    ax = fig.add_subplot(1, 3, 3)
    d42 = json.load(open('experiments/freereg_elemgraph/e42_centroid.json'))
    r49 = json.load(open('experiments/freereg_elemgraph/e49_principled_r.json'))['picked']
    keys = ['E37 尺寸比', 'E39 左桶7点', 'E42-B 位置校验', '上界 真T']
    base = [0.305, d42['A_left7']['base_cen'], r49['base'], d42['oracle']['base_cen']]
    top = [np.nan, d42['A_left7']['top_cen'], r49['top'], d42['oracle']['top_cen']]
    x = np.arange(len(keys)); w = .36
    ax.bar(x - w / 2, base, w, label='right base centroid', color='#ef4444')
    ax.bar(x + w / 2, top, w, label='right top centroid', color='#f59e0b')
    for k, v in enumerate(base):
        ax.text(k - w / 2, v + .006, f'{v*100:.1f}', ha='center', fontsize=8)
    for k, v in enumerate(top):
        if np.isfinite(v): ax.text(k + w / 2, v + .006, f'{v*100:.1f}', ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(keys, fontsize=8); ax.set_ylabel('error (m)')
    ax.set_title('right-bin keypoint 3D error (no GT in the estimate)', fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=.3, axis='y')
    plt.tight_layout()
    plt.savefig('idea-stage/figures/e42_mutual.png', dpi=140, bbox_inches='tight')
    plt.close()
    print('saved idea-stage/figures/e42_mutual.png')
    json.dump(dict(rre=round(rre, 2), rte=round(rte, 3),
                   base=round(score_like_for_like(Xb, Yb)[1], 3),
                   top=round(score_like_for_like(Xt, Yt)[1], 3),
                   reproj=round(float(np.mean(res)), 2)),
              open('idea-stage/figures/e42_mutual.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
