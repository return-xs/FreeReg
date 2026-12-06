"""Feasibility check for correspondence-free translation recovery.

Given the ground-truth *rotation* (to isolate the harder search dimension),
can a projective point-to-plane ICP against the source monocular depth recover
the translation? If yes, a gravity-aligned yaw sweep plus this ICP is a
plausible way to add pose hypotheses on pairs where correspondences fail.

This is a diagnostic. The rotation is only taken from ground truth here; a
deployable method would sweep yaw angles and keep the best-scoring hypotheses.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from freereg_anchor import benchmark  # noqa: E402
from freereg_geometry_fusion.pilot import select_pairs  # noqa: E402
from freereg_renderverify.render_score import load_cloud  # noqa: E402
from utils.r_eval import compute_T_err  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    'occl_diag', Path(__file__).with_name('occl_aware_diag.py'))
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)
score_variants = _m.score_variants

STAGE = {ds: f'output/freereg_da3/strict-full-{ds}'
         for ds in ('3dmatch', 'scannet', 'kitti')}


def backproject(z, K, stride=2):
    H, W = z.shape
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    d = z[::stride, ::stride]
    ok = d > 0
    X = np.stack([(u - K[0, 2]) / K[0, 0] * d,
                  (v - K[1, 2]) / K[1, 1] * d, d], -1)
    return X[ok], u[ok], v[ok]


def normals_from_depth(z, K, stride=2):
    H, W = z.shape
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    d = z[::stride, ::stride]
    X = np.stack([(u - K[0, 2]) / K[0, 0] * d,
                  (v - K[1, 2]) / K[1, 1] * d, d], -1)
    dx = np.zeros_like(X); dy = np.zeros_like(X)
    dx[:, :-1] = X[:, 1:] - X[:, :-1]; dx[:, -1] = dx[:, -2]
    dy[:-1] = X[1:] - X[:-1]; dy[-1] = dy[-2]
    n = np.cross(dx, dy)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(ln, 1e-9)
    return X, n, d > 0


def project(Y, K):
    z = Y[:, 2]
    u = Y[:, 0] / np.maximum(z, 1e-9) * K[0, 0] + K[0, 2]
    v = Y[:, 1] / np.maximum(z, 1e-9) * K[1, 1] + K[1, 2]
    return u, v, z


def icp_translation(R, cloud, z, K, t0, iters=15, max_pts=20000):
    P, N, valid = normals_from_depth(z, K, stride=2)
    H, W = z.shape
    Pg = P.reshape(-1, 3); Ng = N.reshape(-1, 3); vg = valid.reshape(-1)
    # grid coordinates of each valid pixel
    stride = 2
    vv, uu = np.mgrid[0:H:stride, 0:W:stride]
    img_uv = np.stack([uu.ravel(), vv.ravel()], 1)
    if len(cloud) > max_pts:
        idx = np.random.default_rng(0).choice(len(cloud), max_pts, replace=False)
        cloud = cloud[idx]
    Y0 = cloud @ R.T
    t = np.asarray(t0, float).copy()
    for _ in range(iters):
        Y = Y0 + t
        u, v, zz = project(Y, K)
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        inb = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H) & (zz > 1e-3)
        if inb.sum() < 30:
            return None, 0
        # nearest cached grid pixel
        gi = (vi // stride) * ((W + stride - 1) // stride) + (ui // stride)
        ok = inb & vg[np.clip(gi, 0, len(vg) - 1)]
        if ok.sum() < 30:
            return None, 0
        gi = gi[ok]
        Yk = Y[ok]
        pk, nk = Pg[gi], Ng[gi]
        r = np.sum((Yk - pk) * nk, axis=1)
        # Huber weights
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
        w = np.minimum(1.0, 2.0 * s / np.maximum(np.abs(r), 1e-9))
        # depth consistency gate
        gate = np.abs(Yk[:, 2] - pk[:, 2]) < np.maximum(0.3, 0.15 * pk[:, 2])
        w = w * gate
        # normal equations: sum w (n^T dt + r)^2
        Hm = nk.T @ (nk * w[:, None])
        rhs = -(nk * w[:, None]).T @ r
        try:
            dt = np.linalg.solve(Hm + 1e-6 * np.eye(3), rhs)
        except np.linalg.LinAlgError:
            return None, 0
        t = t + dt
        if np.linalg.norm(dt) < 1e-4:
            break
    return t, int(ok.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--diag', default='output/matchanything/gt_diag_fail.json')
    ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--init-noise', type=float, default=None,
                    help='also test an initialisation at GT translation plus Gaussian noise')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    prev = json.loads((ROOT / args.diag).read_text())
    prev = [r for r in prev if r['group'] == 'fail']
    rng = np.random.default_rng(1)
    sel = [prev[i] for i in rng.choice(len(prev), min(args.n, len(prev)), replace=False)]

    cfgs, stages, pairs = {}, {}, {}
    for ds in sorted(set(r['ds'] for r in sel)):
        cfgs[ds] = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stages[ds] = ROOT / STAGE[ds]
        for p in select_pairs(cfgs[ds], 'full'):
            pairs[f'{ds}|{p.scene.name}|{p.query}|{p.target}'] = p

    out = []
    for r in sel:
        ds, p, cfg = r['ds'], pairs[r['key']], cfgs[r['ds']]
        gt = benchmark.ground_truth(p, cfg)
        q = torch.load(stages[ds] / p.scene.name / 'feat' / (p.query + '.feat.pth'),
                       map_location='cpu')
        t = torch.load(stages[ds] / p.scene.name / 'feat' / (p.target + '.feat.pth'),
                       map_location='cpu')
        z = np.load(q['zoe_fn']).astype(np.float64)
        K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
        cloud = load_cloud(t['dpt_fn'].replace('.dense.depth.png', '.depth.png'),
                           np.asarray(cfg.meta.dpt_intrinsic, np.float64),
                           cfg.meta.dpt_scale)
        # gt maps source -> target. Rendering needs target -> source, so use its inverse.
        T_ts = np.linalg.inv(gt)
        R = T_ts[:3, :3]
        t_gt = T_ts[:3, 3]
        Y0 = cloud @ R.T
        # initialisations (all in the source camera frame)
        med_src = float(np.median(z[z > 0]))
        zz = Y0[:, 2]
        inb = zz > 0
        med_cloud = float(np.median(zz[inb])) if inb.any() else 0.0
        inits = {
            'zero': np.zeros(3),
            'zmed': np.array([0, 0, med_src - med_cloud]),
            'centroid': np.array([-np.mean(Y0[:, 0]), -np.mean(Y0[:, 1]),
                                  med_src - med_cloud]),
        }
        if args.init_noise is not None:
            inits['gt_noise'] = t_gt + np.random.default_rng(3).normal(0, args.init_noise, 3)
        res = {}
        for name, t0 in inits.items():
            th, ninl = icp_translation(R, cloud, z, K, t0)
            if th is None:
                res[name] = dict(ok=False)
                continue
            T_ts_est = np.eye(4); T_ts_est[:3, :3] = R; T_ts_est[:3, 3] = th
            T = np.linalg.inv(T_ts_est)  # source -> target, the evaluation convention
            rre, rte = compute_T_err(gt, T)
            sc = score_variants(T, cloud, K, z)
            res[name] = dict(ok=True, rre=float(rre), rte=float(rte),
                             robust=float(sc['robust']), npm=float(ninl),
                             t=[float(x) for x in th])
        out.append(dict(key=r['key'], ds=ds, gt_t=[float(x) for x in gt[:3, 3]], res=res))
        print(ds, r['key'], {k: (round(v.get('rre', -1), 1), round(v.get('rte', -1), 2)) if v.get('ok') else 'fail' for k, v in res.items()}, flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + '\n')
    print('wrote', args.out, len(out))


if __name__ == '__main__':
    main()
