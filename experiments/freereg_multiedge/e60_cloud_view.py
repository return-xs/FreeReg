"""E60 (corrected): the point cloud's own image plane EXISTS — it is native.

`cloud_XXX.npy` is stored in the camera frame of frame XXX (z is depth), and
`pose_XXX.txt` exists for every frame; the GT pair pose is exactly
`inv(pose_image) @ pose_cloud` (verified, max |diff| = 0).  So the cloud's own
image plane is simply the identity projection with the dataset's K — no GT pose
and no virtual camera are needed.  (An earlier version of this script invented a
virtual room camera and concluded "1-4 % coverage"; that conclusion is withdrawn:
it threw away the native camera frame and put the eye in the wrong place.)

What is measured here (no GT pose anywhere):

  in_frustum    fraction of cloud points inside the image
  occupancy     fraction of pixels hit by at least one point, at 640x480,
                320x240 and 160x120 (K scaled with the resolution)
  density       points per hit pixel (how many points a hole-filling step sees)

Outputs `e60_cloud_view.json` and `idea-stage/figures/e60_cloud_view.png`.
"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')

from experiments.freereg_multiedge.common import load_pair  # noqa: E402

RES = [(480, 640), (240, 320), (120, 160)]


def project_native(cloud, K, H, W):
    z = cloud[:, 2]
    u = K[0, 0] * cloud[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * cloud[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u, v, ok


def main():
    rows = []
    for pi in range(7):
        P = load_pair(pi)
        cloud = P['cloud']
        K0 = P['K']
        W0, H0 = P['image'].shape[1], P['image'].shape[0]
        rec = dict(pair=pi, n_pts=int(len(cloud)), W=W0, H=H0)
        for H, W in RES:
            s = W / W0
            K = K0.copy()
            K[0, 0] *= s; K[1, 1] *= s
            K[0, 2] = W / 2.0; K[1, 2] = H / 2.0
            u, v, ok = project_native(cloud, K, H, W)
            pix = np.round(v[ok]).astype(np.int64) * W + np.round(u[ok]).astype(np.int64)
            uniq = np.unique(pix)
            rec[f'{W}x{H}'] = dict(in_frustum=float(ok.mean()),
                                   occupancy=float(len(uniq) / (H * W)),
                                   pts_per_hit=float(ok.sum() / max(len(uniq), 1)))
        rows.append(rec)
        r = rec['640x480']
        print(f"pair{pi} n={len(cloud):6d}  in-frustum {r['in_frustum']*100:5.1f}%  "
              f"occupancy 640 {r['occupancy']*100:5.2f}%  320 {rec['320x240']['occupancy']*100:5.1f}%  "
              f"160 {rec['160x120']['occupancy']*100:5.1f}%")

    json.dump(dict(rows=rows), open('experiments/freereg_multiedge/e60_cloud_view.json', 'w'),
              indent=1)

    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    x = np.arange(7); w = 0.26
    for k, (key, lab) in enumerate([('640x480', '640x480'), ('320x240', '320x240'),
                                    ('160x120', '160x120')]):
        ax.bar(x + (k - 1) * w, [r[key]['occupancy'] * 100 for r in rows], w, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([f"pair{i}" for i in x])
    ax.set_ylabel('pixels hit by the cloud (%)')
    ax.set_title('cloud in its OWN camera plane (identity projection, no GT pose)')
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig('idea-stage/figures/e60_cloud_view.png', dpi=150, facecolor='white')
    print('saved idea-stage/figures/e60_cloud_view.png')


if __name__ == '__main__':
    main()
