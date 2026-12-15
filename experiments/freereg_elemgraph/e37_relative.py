"""E37: mutual help done RELATIVELY -- the left bin anchors scale, the image gives
the two bins' relative arrangement (same-model assumption).

The absolute image-vs-cloud annotation consistency is ~11 px, which killed the
hard gate (E36).  But the RATIO between the two bins in the image is a relative
quantity: identical objects at different depths have image size inversely
proportional to depth.  So:
    z_right / z_left  ~=  size_left / size_right   (in pixels)
with z_left from the cloud (well determined) and the right bin's image ray.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e31_lines as L  # noqa: E402


def main():
    img, cloud, K, T = N.load_pair(0)
    A = N.ann_cloud(); P2 = N.ann_image()
    out = {}
    size, ctr2 = {}, {}
    for code in ('LB', 'RB'):
        corners, n_obs = L.fit_lines(P2, N.ELEMENTS[code]['img'], img)[1:]
        Q = corners[:n_obs]
        if n_obs == 4:
            sides = [np.linalg.norm(Q[(k + 1) % 4] - Q[k]) for k in range(4)]
        else:
            sides = [np.linalg.norm(Q[(k + 1) % n_obs] - Q[k]) for k in range(n_obs)]
        size[code] = float(np.mean(sides))
        ctr2[code] = Q.mean(0)
    r = size['LB'] / size['RB']          # ~ z_RB / z_LB
    # left bin top centroid in the camera frame (from the cloud annotation)
    Lc = A[N.ELEMENTS['LB']['cld']].mean(0)
    YL = T[:3, :3] @ Lc + T[:3, 3]
    zL = float(YL[2])
    zR = zL * r
    # right bin's image ray -> 3D at depth zR
    u, v = ctr2['RB']
    dR = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    XR = dR * zR
    # reference: the annotated right bin top centroid in the camera frame
    Rc = A[N.ELEMENTS['RB']['cld']].mean(0)
    YR = T[:3, :3] @ Rc + T[:3, 3]
    err = float(np.linalg.norm(XR - YR))
    out = dict(size_px={'LB': round(size['LB'], 1), 'RB': round(size['RB'], 1)},
               ratio=round(float(r), 3), z_left=round(zL, 3), z_right_est=round(zR, 3),
               z_right_true=round(float(YR[2]), 3),
               pos_err=round(err, 3), dist_err=round(abs(zR - float(YR[2])), 3))
    print(json.dumps(out, indent=1))
    json.dump(out, open('experiments/freereg_elemgraph/e37_relative.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
