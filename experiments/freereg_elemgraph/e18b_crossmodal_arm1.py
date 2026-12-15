"""E18b: make arm1 CROSS-MODAL so it can be compared with the normal tokens.

E18's arm1 AUC of 1.0 was vacuous: arm1 was computed from the same 3D contour on
both sides, so a positive pair had distance 0 by construction.  Here arm1 is
computed from the plane's *image* contour (its projected polygon, perimeter
normalised) -- a genuinely cross-modal descriptor -- and evaluated on the same
same/different pairs.  No DINOv2, so this runs in seconds.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e16d_verify as V  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402


def poly_feat(uv):
    c = uv.mean(0)
    ang = np.arctan2(uv[:, 1] - c[1], uv[:, 0] - c[0])
    o = np.argsort(ang)
    P = uv[o]
    E = np.stack([P, np.roll(P, -1, 0)], 1)
    ln = np.linalg.norm(E[:, 1] - E[:, 0], axis=1)
    per = max(ln.sum(), 1e-9)
    v = E[:, 1] - E[:, 0]
    a = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 180
    return np.r_[np.histogram(ln / per, bins=4, range=(0, 0.6))[0],
                 np.histogram(a, bins=4, range=(0, 180))[0] / max(len(a), 1)]


def main():
    pos, neg, n = [], [], 0
    for pi in range(7):
        img, cloud, K, T = N.load_pair(pi)
        H, W = img.shape[:2]
        feats = []
        for nn_, d, cnt in dpd.ransac_planes(cloud, 0.02, 200, 600, 10):
            Pp = cloud[np.abs(cloud @ nn_ + d) < 0.02]
            if len(Pp) < 80:
                continue
            Y = Pp @ T[:3, :3].T + T[:3, 3]
            z = Y[:, 2]
            ok = z > 0.1
            if ok.sum() < 60:
                continue
            u = K[0, 0] * Y[ok, 0] / z[ok] + K[0, 2]
            v = K[1, 1] * Y[ok, 1] / z[ok] + K[1, 2]
            ins = (u > 1) & (u < W - 1) & (v > 1) & (v < H - 1)
            if ins.sum() < 40:
                continue
            uv = np.stack([u[ins], v[ins]], 1)
            from scipy.spatial import ConvexHull
            try:
                hv = ConvexHull(uv).vertices
            except Exception:
                continue
            if len(hv) < 3:
                continue
            feats.append(poly_feat(uv[hv]))
            if len(feats) >= 8:
                break
        for i in range(len(feats)):
            for j in range(len(feats)):
                d = float(np.linalg.norm(feats[i] - feats[j]))
                (pos if i == j else neg).append(d)
                n += 1
        print('pair', pi, 'planes', len(feats))
    a = V.auc(np.array(pos), np.array(neg))
    out = dict(n_pos=len(pos), n_neg=len(neg), auc_crossmodal_arm1=round(float(a), 4) if a else None,
               auc_normal_tokens=0.7471, note='same pairs; arm1 now image-side, cross-modal')
    print(json.dumps(out))
    json.dump(out, open('experiments/freereg_elemgraph/e18b_crossmodal_arm1.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
