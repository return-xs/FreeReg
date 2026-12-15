"""Diagnostic pilot: are cross-modal planes sufficient to recover translation
when rotation is known?

No training, no learned model. Planes are segmented with Open3D RANSAC from
(a) the target depth map (the point cloud) and (b) the source depth map
(monocular prediction or ground-truth depth oracle). Planes are associated by
normal direction under the ground-truth rotation; translation is solved from
the plane-offset equations. This is an oracle diagnostic, not a method.
"""
import argparse
import json
import os

import numpy as np
import open3d as o3d
from PIL import Image


def load_depth(path, scale):
    return np.array(Image.open(path)).astype(np.float64) / float(scale)


def backproject(depth, K):
    vv, uu = np.nonzero(depth > 0)
    z = depth[vv, uu]
    x = (uu - K[0, 2]) / K[0, 0] * z
    y = (vv - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], 1)


def segment_planes(points, max_planes=8, dist=0.02, min_pts=400):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(points)
    work = pc
    planes = []
    for _ in range(max_planes):
        if len(work.points) < min_pts:
            break
        model, inliers = work.segment_plane(
            distance_threshold=dist, ransac_n=3, num_iterations=300)
        if len(inliers) < min_pts:
            break
        a, b, c, d = model
        n = np.array([a, b, c], float)
        norm = np.linalg.norm(n)
        if norm < 1e-8:
            break
        n /= norm
        d /= norm
        planes.append(dict(n=n, d=float(d), npts=len(inliers)))
        work = work.select_by_index(inliers, invert=True)
    return planes


def match_planes(planes_t, planes_s, R, angle_deg=10.0):
    """Associate target planes to source planes using known rotation R."""
    rows, bs, matches = [], [], []
    cos_thr = np.cos(np.deg2rad(angle_deg))
    for i, pt in enumerate(planes_t):
        m = R @ pt['n']
        best = None
        for j, ps in enumerate(planes_s):
            dot = float(np.dot(m, ps['n']))
            if abs(dot) < cos_thr:
                continue
            s = 1.0 if dot > 0 else -1.0
            # m . t = d_t - s * d_s
            err = abs(pt['d'] - s * ps['d'])
            cand = (abs(1.0 - abs(dot)), err, j, s)
            if best is None or cand < best:
                best = cand
        if best is not None:
            _, _, j, s = best
            rows.append(m)
            bs.append(pt['d'] - s * planes_s[j]['d'])
            matches.append((i, j, s, abs(float(np.dot(m, planes_s[j]['n'])))))
    return rows, bs, matches


def solve_t(rows, bs):
    A = np.asarray(rows)
    b = np.asarray(bs)
    if len(A) < 3:
        return None
    t, *_ = np.linalg.lstsq(A, b, rcond=None)
    return t


def robust_solve(rows, bs, iters=3, thr=0.10):
    A = np.asarray(rows)
    b = np.asarray(bs)
    if len(A) < 3:
        return None, None
    keep = np.ones(len(A), bool)
    t = None
    for _ in range(iters):
        if keep.sum() < 3:
            break
        t, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
        res = np.abs(A @ t - b)
        keep = res < thr
    return t, keep


def evaluate_pair(ds, q, d, mono=True, max_planes=8):
    if ds == '3dmatch':
        base = f'data/3dmatch/{q}'
        # q is scene, d is pair string
        pass
    return None


def run_scene(ds, scene, q, d, K, scale, max_planes=8):
    base = f'data/{ds}/{scene}'
    gt = np.linalg.inv(np.loadtxt(f'{base}/query/{d}_pose.txt')) @ np.loadtxt(
        f'{base}/query/{q}_pose.txt')
    R, t_gt = gt[:3, :3], gt[:3, 3]
    K = np.asarray(K, float)
    tgt_depth = load_depth(f'{base}/query/{d}.depth.png', scale)
    tgt = backproject(tgt_depth, K)
    src_gt_depth = load_depth(f'{base}/query/{q}.depth.png', scale)
    src_mono_depth = np.load(f'{base}/eval/query/{q}.depth.gen.npy')
    out = {'dataset': ds, 'scene': scene, 'q': q, 'd': d}
    for name, sd in [('gt_depth', src_gt_depth), ('mono_depth', src_mono_depth)]:
        tgt_planes = segment_planes(tgt, max_planes=max_planes)
        src_planes = segment_planes(backproject(sd, K), max_planes=max_planes)
        rows, bs, matches = match_planes(tgt_planes, src_planes, R)
        t_ls = solve_t(rows, bs)
        t_rb, keep = robust_solve(rows, bs)
        rec = {
            'n_tgt_planes': len(tgt_planes),
            'n_src_planes': len(src_planes),
            'n_matches': len(matches),
            't_gt': t_gt.tolist(),
        }
        if t_ls is not None:
            rec['t_ls'] = t_ls.tolist()
            rec['t_ls_err'] = float(np.linalg.norm(t_ls - t_gt))
        if t_rb is not None:
            rec['t_robust'] = t_rb.tolist()
            rec['t_robust_err'] = float(np.linalg.norm(t_rb - t_gt))
            rec['n_robust_inliers'] = int(keep.sum())
        out[name] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True, help='json list of {ds,scene,q,d}')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-planes', type=int, default=8)
    args = ap.parse_args()
    pairs = json.load(open(args.pairs))
    Ks = {
        '3dmatch': [[585., 0, 320.], [0, 585., 240.], [0, 0, 1.]],
        'scannet': [[574.541, 0, 322.522], [0, 577.584, 238.559], [0, 0, 1.]],
    }
    scales = {'3dmatch': 1000.0, 'scannet': 1000.0}
    rows = []
    for p in pairs:
        try:
            r = run_scene(p['ds'], p['scene'], p['q'], p['d'],
                          Ks[p['ds']], scales[p['ds']], args.max_planes)
            rows.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
        except Exception as e:
            rows.append({'pair': p, 'error': repr(e)})
            print('ERR', p, repr(e), flush=True)
    with open(args.out, 'w') as f:
        json.dump(rows, f, indent=2)


if __name__ == '__main__':
    main()
