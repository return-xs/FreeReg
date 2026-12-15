"""E24b: two-sided native-view contour descriptors -> oracle gap (5 elements, pair 0).

Image side  : E13 LSD edges inside the element mask.
Cloud side  : depth-jump silhouettes inside the same mask (the clean part of E24;
              the cloud LSD was too fragmented to use).
Descriptor  : radial + orientation histograms of the detected edge pixels.
Identity    : 5 annotated elements; report per-element top-1 and the oracle gap
              against the 3D-projected descriptor (E20's g) as the reference.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e24_native as E24  # noqa: E402
import experiments.freereg_elemgraph.e18b_crossmodal_arm1 as G  # noqa: E402
import cv2  # noqa: E402

CODES = ['LB', 'RB', 'LW', 'RW']


def desc_edges(e, mask):
    ys, xs = np.nonzero((e > 0) & mask)
    if len(xs) < 12:
        return None
    P = np.stack([xs, ys], 1).astype(float)
    c = P.mean(0)
    gx = cv2.Sobel(e.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(e.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    th = np.degrees(np.arctan2(gy[ys, xs], gx[ys, xs])) % 180
    d = np.linalg.norm(P - c, axis=1); per = max(d.max(), 1e-6)
    return np.r_[np.histogram(d / per, bins=4, range=(0, 1))[0] / len(P),
                 np.histogram(th, bins=4, range=(0, 180))[0] / len(th)]


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    _, _, _, e_sil, _ = E24.edges_cloud(cloud, K, H, W)
    import experiments.freereg_sparse_match.e13_elements as E13
    e_img = np.zeros((H, W), np.uint8)
    for s in E13.merge_segments(E13.lsd_multichannel(img)):
        cv2.line(e_img, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), 255, 1)
    P2 = N.ann_image()
    gi, gc, g3 = {}, {}, {}
    for code in CODES:
        Q = P2[N.ELEMENTS[code]['img']]
        if len(Q) == 3:
            Q = np.vstack([Q, Q[1] + Q[2] - Q[0]])
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [Q.astype(np.int32)], 1)
        gi[code] = desc_edges(e_img, m > 0)
        gc[code] = desc_edges(e_sil, m > 0)
        g3[code] = G.poly_feat(Q)
        print(code, 'image', None if gi[code] is None else np.round(gi[code], 2),
              'cloud', None if gc[code] is None else np.round(gc[code], 2))
    def acc(A, B):
        ok = 0
        for i, ci in enumerate(CODES):
            if A[ci] is None: continue
            d = [np.linalg.norm(A[ci] - B[cj]) if B[cj] is not None else 9 for cj in CODES]
            ok += int(CODES[int(np.argmin(d))] == ci)
        return ok / len(CODES)
    out = dict(acc_native=acc(gi, gc), acc_3dproj=acc(gi, g3),
               note='image LSD vs cloud silhouettes (native) / vs 3D-projected polygon')
    print(json.dumps(out))
    json.dump(out, open('experiments/freereg_elemgraph/e24b_native_gap.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
