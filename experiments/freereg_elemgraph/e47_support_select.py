"""E47: use MUTUAL SUPPORT (both bins must be explained by the same pose) as
the selector, because re-projection selection is biased by the correspondence
inconsistency.

E46's prism candidates contain a pose with RRE 5.29 deg / top 6.7 cm whose
re-projection cost is WORSE than the selected 7.48 deg / 13.8 cm one: the
re-projection minimum sits where the two annotations' disagreement balances,
not at the truth.  So rank by how well the pose explains BOTH bins' 3-D points
(each bin's predicted prism from the image rays x shared floor/height must
contain its own cloud cluster).  No GT in the score.
"""
import json
import sys

import numpy as np
import cv2

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e31_lines as L  # noqa: E402
from experiments.freereg_elemgraph.e38_floor import fit_plane  # noqa: E402
from experiments.freereg_elemgraph.e42_centroid import (  # noqa: E402
    quad_complete, score_like_for_like)
from experiments.freereg_elemgraph.e46_prism import (  # noqa: E402
    solve_prism, vertical_pairing)
from experiments.freereg_elemgraph.e39_leftanchor import pose_err, rays  # noqa: E402
from experiments.freereg_elemgraph.e40_support import prism_support  # noqa: E402


def main():
    img, cloud, K, T = N.load_pair(0)
    P2, A = N.ann_image(), N.ann_cloud()
    R, t = T[:3, :3], T[:3, 3]
    Lw = A[N.ELEMENTS['LW']['cld']]
    n, p0, _ = fit_plane(cloud[np.linalg.norm(cloud - Lw.mean(0), axis=1) < 0.9])
    n, p0, _ = fit_plane(cloud[np.abs(cloud @ n - p0) < 0.10])
    hL = float(np.mean(A[N.ELEMENTS['LB']['cld']] @ n) - p0)
    QL = L.fit_lines(P2, N.ELEMENTS['LB']['img'], img)[1][:4]
    QW = L.fit_lines(P2, N.ELEMENTS['LW']['img'], img)[1][:len(N.ELEMENTS['LW']['img'])]
    Qb = L.fit_lines(P2, N.ELEMENTS['RW']['img'], img)[1][:len(N.ELEMENTS['RW']['img'])]
    Qt = L.fit_lines(P2, N.ELEMENTS['RB']['img'], img)[1][:len(N.ELEMENTS['RB']['img'])]
    CL, CW = A[N.ELEMENTS['LB']['cld']], A[N.ELEMENTS['LW']['cld']]
    pair, _ = vertical_pairing(CL, CW, n)

    Rc = np.vstack([A[N.ELEMENTS['RB']['cld']], A[N.ELEMENTS['RW']['cld']]]).mean(0)
    reg = cloud[np.linalg.norm(cloud - Rc, axis=1) < 0.55]
    reg = reg[np.abs(reg @ n - p0) > 0.04]
    Lc = A[N.ELEMENTS['LW']['cld']].mean(0)
    refl = cloud[np.linalg.norm(cloud - Lc, axis=1) < 0.55]
    refl = refl[np.abs(refl @ n - p0) > 0.04]
    rng = np.random.default_rng(0)
    right_pts = reg[rng.choice(len(reg), min(500, len(reg)), replace=False)]
    left_pts = refl[rng.choice(len(refl), min(500, len(refl)), replace=False)]
    print('clusters left %d right %d' % (len(left_pts), len(right_pts)))

    cb_cld = reg[np.linalg.norm((reg @ n - p0) * np.sign(hL) * 0 + 0, axis=0) * 0 >= 0].mean(0) if False else None
    # right base centroid (T-free, body ring) as in E42
    hh = (reg @ n - p0) * np.sign(hL)
    cb_cld = reg[(hh > 0.03) & (hh < 0.12)].mean(0)
    cb_img = quad_complete(Qb).mean(0)

    Yb = A[N.ELEMENTS['RW']['cld']] @ R.T + t
    Yt = A[N.ELEMENTS['RB']['cld']] @ R.T + t

    cands = solve_prism(CL, CW, QL, QW, K, pair, (cb_cld, cb_img), w_extra=0.3)

    def evaluate(Th):
        Rh, th = Th[:3, :3], Th[:3, 3]
        nc = Rh @ n; pc = p0 + float(nc @ th)
        Xt = rays(Qt, K) * ((pc + hL) / (rays(Qt, K) @ nc))[:, None]
        XLt = rays(QL, K) * ((pc + hL) / (rays(QL, K) @ nc))[:, None]
        sR = prism_support(right_pts @ Rh.T + th, Xt, nc, pc, hL)[0]
        sL = prism_support(left_pts @ Rh.T + th, XLt, nc, pc, hL)[0]
        rre, rte = pose_err(T, Th)
        return dict(rre=round(rre, 2), rte=round(rte, 3),
                    n_err=round(float(np.degrees(np.arccos(np.clip(nc @ (R @ n), -1, 1)))), 2),
                    top=round(score_like_for_like(Xt, Yt)[1], 3),
                    supL=round(float(sL), 3), supR=round(float(sR), 3),
                    supSum=round(float(sL + sR), 3))

    rows = []
    for cost, res, Th in cands:
        d = evaluate(Th)
        d['cost'] = round(float(cost), 2)
        rows.append(d)

    def show(tag, sel):
        r = dict(tag=tag, **{k: sel[k] for k in ('cost', 'rre', 'rte', 'n_err', 'top', 'supL', 'supR')})
        print(json.dumps(r))
        return r

    out = {}
    out['by_reproj'] = show('by_reproj', min(rows, key=lambda r: r['cost']))
    out['by_support'] = show('by_support', max(rows, key=lambda r: r['supSum']))
    out['by_right_support'] = show('by_right_support', max(rows, key=lambda r: r['supR']))
    # support with a reprojection tie-break at 10 px
    ok = [r for r in rows if r['cost'] < 30]
    if ok:
        out['support_within_30px'] = show('support_within_30px', max(ok, key=lambda r: r['supSum']))
    out['rows'] = rows
    print('\ncorrelation support->top error:',
          round(float(np.corrcoef([r['supSum'] for r in rows], [r['top'] for r in rows])[0, 1]), 3))
    print('top errors sorted by support:', [r['top'] for r in sorted(rows, key=lambda r: -r['supSum'])][:6])
    print('top errors sorted by cost   :', [r['top'] for r in sorted(rows, key=lambda r: r['cost'])][:6])
    json.dump(out, open('experiments/freereg_elemgraph/e47_support_select.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
