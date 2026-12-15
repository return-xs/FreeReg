"""E3: true-correspondence upper bound for IVR-D (Codex's decisive test).

For every visible image token we take its *true* cloud correspondence from the
GT-pose render (no feature matching at all), lift the token with Zoe depth, and
solve the similarity (s, R, t) on a block-wise estimate split; we then evaluate
on held-out blocks. No M1-M3, no iteration: this is the most favourable case
for the "depth-lifted token" idea.

Pass bars (Codex):
  - >= 6/7 pairs: holdout median reprojection <= 15 px;
  - RRE <= 5 deg, RTE <= 0.25 m;
  - >= 18/20 spatial splits pass;
  - estimated scale varies <= 10% across splits.
"""
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, 'idea-stage/pilots')
import cn_crossmodal_pilot as P  # noqa: E402
from tools.zoe.gen_dpt import img2dpt  # noqa: E402


def umeyama(X, Y):
    """Find s, R, t with Y ~= s R X + t (X: camera tokens, Y: world points)."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    C = Yc.T @ Xc / len(X)
    U, D, Vt = np.linalg.svd(C)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_x = (Xc ** 2).sum() / len(X)
    s = np.trace(np.diag(D) @ S) / var_x
    t = my - s * R @ mx
    return s, R, t


def pixel_cloud_map(cloud, K, T, H, W):
    Y = cloud @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    ok = z > 0.1
    u = np.round(K[0, 0] * Y[:, 0] / z + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Y[:, 1] / z + K[1, 2]).astype(int)
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    depth = np.full((H, W), np.inf)
    idx = np.full((H, W), -1, int)
    for i in np.nonzero(ok)[0]:
        uu, vv = u[i], v[i]
        if z[i] < depth[vv, uu]:
            depth[vv, uu] = z[i]
            idx[vv, uu] = i
    return idx, depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--depth', default='zoe', choices=['zoe', 'da3'])
    args = ap.parse_args()
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    rows = []
    for pi, p in enumerate(pairs):
        img, K, cloud, T = P.load_pair(p)
        H, W = img.shape[:2]
        if args.depth == 'zoe':
            zoe = np.array(img2dpt(model_type='zoedepth',
                                   model_fn='./tools/zoe/models/ZoeD_M12_N.pt',
                                   intrinsic=K).run(img))
        else:
            zoe = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy')
        idx, depth = pixel_cloud_map(cloud, K, T, H, W)
        gx, gy = np.meshgrid(np.arange(0, W, 6), np.arange(0, H, 6))
        gx, gy = gx.ravel(), gy.ravel()
        valid = (idx[gy, gx] >= 0) & np.isfinite(zoe[gy, gx]) & (zoe[gy, gx] > 0.1)
        gx, gy = gx[valid], gy[valid]
        if len(gx) < 30:
            rows.append(dict(pair=pi, error='few tokens', n=len(gx)))
            print(rows[-1], flush=True)
            continue
        d = zoe[gy, gx]
        Xc = np.stack([(gx - K[0, 2]) / K[0, 0] * d,
                       (gy - K[1, 2]) / K[1, 1] * d, d], 1)
        Yw = cloud[idx[gy, gx]]
        # block split: 32x32 px blocks, 75/25
        blk = (gx // 32) * 1000 + (gy // 32)
        uniq = np.unique(blk)
        rng = np.random.default_rng(0)
        reps = []
        for rep in range(20):
            hold_blocks = rng.choice(uniq, max(1, len(uniq) // 4), replace=False)
            hold = np.isin(blk, hold_blocks)
            est = ~hold
            if est.sum() < 30 or hold.sum() < 10:
                continue
            s, R, t = umeyama(Xc[est], Yw[est])
            # holdout: map true world points back to camera and project
            Xc_est = ((Yw[hold] - t) @ R) / s
            uu = K[0, 0] * Xc_est[:, 0] / Xc_est[:, 2] + K[0, 2]
            vv = K[1, 1] * Xc_est[:, 1] / Xc_est[:, 2] + K[1, 2]
            err = np.hypot(uu - gx[hold], vv - gy[hold])
            # umeyama returns camera->world: R = T_R^T, t = camera centre
            re = np.rad2deg(np.arccos(np.clip(
                (np.trace(R.T @ T[:3, :3].T) - 1) / 2, -1, 1)))
            Cw = -T[:3, :3].T @ T[:3, 3]
            te = float(np.linalg.norm(t - Cw))
            reps.append(dict(med=float(np.median(err)), s=float(s),
                             rre=float(re), rte=te))
        if not reps:
            rows.append(dict(pair=pi, error='no split'))
            continue
        med = np.array([r['med'] for r in reps])
        rre = np.array([r['rre'] for r in reps])
        rte = np.array([r['rte'] for r in reps])
        ss = np.array([r['s'] for r in reps])
        ok = (med <= 15) & (rre <= 5) & (rte <= 0.25)
        rows.append(dict(pair=pi, n=int(len(gx)),
                         med_reproj=float(np.median(med)),
                         rre_med=float(np.median(rre)),
                         rte_med=float(np.median(rte)),
                         scale_med=float(np.median(ss)),
                         scale_var=float((ss.max() - ss.min()) / np.median(ss)),
                         pass_rate=float(ok.mean())))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(f'idea-stage/pilots/e3_true_corr_{args.depth}.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
