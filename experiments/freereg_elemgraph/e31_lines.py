"""E31: the structural representation -- 4 fitted side lines + 4 corners per element.

Image side : each side fitted by TLS on the Canny support near the annotated
             side, then adjacent lines intersected (E13's approach, 1.2-1.5 px).
Cloud side : the element's 4 sides in 3D (annotated rectangle on its plane),
             projected for display only.
No segment soup: 5 elements x 4 lines x 4 corners.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import cv2  # noqa: E402

CODES = ['LB', 'RB', 'LW', 'RW']


def fit_lines(P2, ids, img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 40, 120)
    ys, xs = np.nonzero(e)
    Q = P2[ids]
    n_obs = len(Q)          # partially visible elements stay OPEN (no completion)
    closed = (n_obs == 4)
    n_edges = 4 if closed else n_obs - 1
    lines = []
    for k in range(n_edges):
        A, B = Q[k], Q[(k + 1) % n_obs]
        dd = B - A; L = np.linalg.norm(dd); u = dd / max(L, 1e-6)
        rel = np.stack([xs - A[0], ys - A[1]], 1)
        t = rel @ u
        pp = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
        m = (pp < 2.5) & (t > -2) & (t < L + 2)
        if m.sum() < 15:
            lines.append((A, u)); continue
        S = np.stack([xs[m], ys[m]], 1).astype(float)
        c = S.mean(0)
        _, _, vt = np.linalg.svd(S - c, full_matrices=False)
        lines.append((c, vt[0]))

    def isect(l1, l2):
        (c1, u1), (c2, u2) = l1, l2
        den = u1[0] * u2[1] - u1[1] * u2[0]
        if abs(den) < 1e-9:
            return None
        return c1 + (((c2 - c1)[0] * u2[1] - (c2 - c1)[1] * u2[0]) / den) * u1

    corners = []
    if closed:
        for k in range(4):
            p = isect(lines[(k - 1) % 4], lines[k])
            corners.append(Q[k] if p is None else p)
    else:
        # OPEN chain: only interior corners are refined by two edges; the two
        # endpoints have a single edge and stay where they were annotated.
        # (The old code looped range(4) with Q[k % 3], which fitted the closing
        #  diagonal Q2->Q0 as a fourth edge and returned a wrong corner.)
        corners.append(Q[0])
        for k in range(1, n_obs - 1):
            p = isect(lines[k - 1], lines[k])
            corners.append(Q[k] if p is None else p)
        corners.append(Q[-1])
    return lines, np.array(corners), n_obs


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    P2 = N.ann_image()
    A = N.ann_cloud()
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.2))
    ax[0].imshow(img); ax[0].set_title('image: 4 fitted side lines + corners per element'); ax[0].axis('off')
    ax[1].imshow(img); ax[1].set_title('cloud: element sides/corners (projected, display only)'); ax[1].axis('off')
    out = {}
    for code in CODES:
        e = N.ELEMENTS[code]
        lines, corners, n_obs = fit_lines(P2, e['img'], img)
        # draw each fitted line ONLY between its two fitted corners (the lines
        # are infinite; drawing +/-400 px was what made the panel look like a mess)
        for k in range(n_obs):
            A_, B_ = corners[k], corners[(k + 1) % n_obs]
            ax[0].plot([A_[0], B_[0]], [A_[1], B_[1]], '-', lw=2.0, alpha=.9)
        xs_ = corners[:n_obs, 0]; ys_ = corners[:n_obs, 1]
        closed = (n_obs == 4)
        ax[0].plot(np.r_[xs_, xs_[0]] if closed else xs_, np.r_[ys_, ys_[0]] if closed else ys_,
                   '-o', lw=1.0, ms=5, label=code)
        # cloud: project the annotated rectangle
        P = A[e['cld']]
        n_c = len(P)            # cloud side: open chain too when partially annotated
        Y = P @ T[:3, :3].T + T[:3, 3]
        uv = np.stack([K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2], K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]], 1)
        if n_c == 4:
            ax[1].plot(np.r_[uv[:, 0], uv[0, 0]], np.r_[uv[:, 1], uv[0, 1]], '-o', lw=2, ms=5, label=code)
        else:
            ax[1].plot(uv[:, 0], uv[:, 1], '-o', lw=2, ms=5, label=code)
        # corner error image-vs-cloud (nearest, metres not comparable; report px)
        err = [float(np.min(np.linalg.norm(corners[k] - uv, axis=1))) for k in range(n_obs)]
        out[code] = dict(n_obs=n_obs, corner_px=[round(v, 1) for v in err],
                         mean_px=round(float(np.mean(err)), 1))
        print(code, out[code])
    ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig('idea-stage/figures/e31_lines.png', dpi=130, bbox_inches='tight')
    json.dump(out, open('experiments/freereg_elemgraph/e31_lines.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
