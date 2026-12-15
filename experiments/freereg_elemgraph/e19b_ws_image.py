"""E19b: corrected surface weight from the IMAGE normal map (not point normals).

w_s = entropy of the image-side normal directions inside the element mask
(DA3 normals).  A single surface gives a peaked distribution; a multi-surface
object gives a spread one.  Checked for separation between objects (the 5
annotated elements) and planes (the RANSAC planes), on the same pair.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e17e_normal as NF  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402
import cv2  # noqa: E402


def normal_entropy(NM, mask):
    n = NM[mask].astype(float) / 127.5 - 1.0
    if len(n) < 30:
        return None
    th = np.arctan2(n[:, 1], n[:, 0])
    ph = np.arccos(np.clip(n[:, 2], -1, 1))
    h, _, _ = np.histogram2d(th, ph, bins=[8, 4], range=[[-np.pi, np.pi], [0, np.pi]])
    p = h.reshape(-1) / max(h.sum(), 1)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(32))     # normalised to [0,1]


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    da3 = np.load('idea-stage/pilots/da3_depth/0.npy').astype(float)
    NM = NF.normals_from_depth(da3)
    P2 = N.ann_image()
    out = {'objects': {}, 'planes': {}}
    for code, e in N.ELEMENTS.items():
        if e['type'] != 'quad':
            continue
        Q = P2[e['img']]
        if len(Q) == 3:
            Q = np.vstack([Q, Q[1] + Q[2] - Q[0]])
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [Q.astype(np.int32)], 1)
        out['objects'][code] = dict(w_s=round(normal_entropy(NM, m > 0), 3))
        print('object', code, out['objects'][code])
    for k, (n, d, c) in enumerate(dpd.ransac_planes(cloud, 0.02, 200, 600, 10)[:8]):
        Pp = cloud[np.abs(cloud @ n + d) < 0.02]
        if len(Pp) < 100:
            continue
        Y = Pp @ T[:3, :3].T + T[:3, 3]
        z = Y[:, 2]; ok = z > 0.1
        if ok.sum() < 60:
            continue
        u = K[0, 0] * Y[ok, 0] / z[ok] + K[0, 2]
        v = K[1, 1] * Y[ok, 1] / z[ok] + K[1, 2]
        ins = (u > 1) & (u < W - 1) & (v > 1) & (v < H - 1)
        if ins.sum() < 40:
            continue
        uv = np.stack([u[ins], v[ins]], 1)
        hull = cv2.convexHull(uv.astype(np.int32))
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [hull], 1)
        out['planes'][f'pl{k}'] = dict(w_s=round(normal_entropy(NM, m > 0), 3))
        print('plane', k, out['planes'][f'pl{k}'])
    ws_o = [v['w_s'] for v in out['objects'].values() if v['w_s'] is not None]
    ws_p = [v['w_s'] for v in out['planes'].values() if v['w_s'] is not None]
    out['summary'] = dict(objects_mean=round(float(np.mean(ws_o)), 3), objects=[round(v, 3) for v in ws_o],
                          planes_mean=round(float(np.mean(ws_p)), 3) if ws_p else None,
                          planes=[round(v, 3) for v in ws_p],
                          separation=round(float(np.mean(ws_o) - np.mean(ws_p)), 3) if ws_p else None)
    print(json.dumps(out['summary'], indent=1))
    json.dump(out, open('experiments/freereg_elemgraph/e19b_ws_image.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
