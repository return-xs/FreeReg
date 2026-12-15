"""RoMa front-end test for sparse rendered targets.

MatchAnything's EfficientLoFTR coarse features rank the correct source worse
than random on scene0457_023; RoMa (DINOv2 dense matcher) may recover
correspondences on the same image/render pair.  This script measures match
count, precision@5px (GT only for scoring), PnP and the point-line refinement.
"""
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, 'experiments')
from experiments.freereg_matchanything.extract import MatchAnything, as_tensor  # noqa: E402
from e9_ablation import target_gray, assoc_3d, pnp  # noqa: E402
from e9_pointline import fit_pose  # noqa: E402


def render_edge_dt(dr):
    dn = np.where(np.isfinite(dr), dr, np.nanmedian(dr[np.isfinite(dr)])).astype(np.float32)
    gx = cv2.Sobel(dn, cv2.CV_32F, 1, 0, 3); gy = cv2.Sobel(dn, cv2.CV_32F, 0, 1, 3)
    rel = np.hypot(gx, gy) / np.maximum(dn, 1e-3)
    e = (rel > 0.02).astype(np.uint8)
    return cv2.distanceTransform(1 - e, cv2.DIST_L2, 5)


def eval_set(tag, pi, T, K, cloud, dr, uv0, uv1, mask, H, W):
    if mask.sum() < 6:
        print(f'roma pair{pi} {tag}: n={int(mask.sum())} too few'); return
    Xw = assoc_3d(uv1[mask, 0], uv1[mask, 1], cloud, K, T, dr, H, W)
    good = np.isfinite(Xw).all(1)
    Xw, uv = Xw[good], uv0[mask][good]
    r = pnp(Xw, uv, K, T) or dict(rre=float('nan'), rte_t=float('nan'))
    rr = fit_pose(K, Xw, uv) if len(Xw) >= 6 else None
    # precision under GT
    Y = Xw @ T[:3, :3].T + T[:3, 3]; z = np.maximum(Y[:, 2], 1e-6)
    u = K[0, 0] * Y[:, 0] / z + K[0, 2]; v = K[1, 1] * Y[:, 1] / z + K[1, 2]
    prec = float(np.mean(np.hypot(u - uv[:, 0], v - uv[:, 1]) <= 5)) if len(Xw) else float('nan')
    if rr is None:
        rl = 'None'
    else:
        Tn = rr[0]
        rl = f"{np.degrees(np.arccos(np.clip((np.trace(Tn[:3,:3] @ T[:3,:3].T)-1)/2,-1,1))):.2f}/" \
             f"{np.linalg.norm(Tn[:3,3]-T[:3,3]):.3f}"
    print(f'roma pair{pi} {tag}: n={len(Xw)} prec={prec:.3f} '
          f'PnP={r["rre"]:.2f}/{r["rte_t"]:.3f} A+L={rl}')


def run(pi, resize=832):
    model = MatchAnything(dict(model_name='matchanything_roma', img_resize=resize,
                               match_threshold=0.001))
    model.net.eval()
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    dr, tg = target_gray(cloud, K, T, H, W)
    with torch.no_grad():
        out = model({'image0': as_tensor(img), 'image1': as_tensor(np.stack([tg] * 3, -1))})
    uv0 = out['keypoints0'].numpy(); uv1 = out['keypoints1'].numpy()
    conf = out['mconf'].numpy()
    m = conf >= 0.2
    eval_set('all', pi, T, K, cloud, dr, uv0, uv1, m, H, W)
    dt = render_edge_dt(dr)
    yi = np.clip(np.round(uv1[m, 1]).astype(int), 0, H - 1)
    xi = np.clip(np.round(uv1[m, 0]).astype(int), 0, W - 1)
    sel = np.nonzero(m)[0][dt[yi, xi] <= 3]
    keep = np.zeros(len(uv0), bool); keep[sel] = True
    eval_set('render-edge<=3px', pi, T, K, cloud, dr, uv0, uv1, keep, H, W)
    sel = np.nonzero(m)[0][dt[yi, xi] <= 6]
    keep = np.zeros(len(uv0), bool); keep[sel] = True
    eval_set('render-edge<=6px', pi, T, K, cloud, dr, uv0, uv1, keep, H, W)


if __name__ == '__main__':
    for p in (int(x) for x in sys.argv[1:]) if len(sys.argv) > 1 else (6, 5, 0):
        run(p)
