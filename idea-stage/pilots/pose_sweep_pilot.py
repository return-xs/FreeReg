"""Pilot: training-free pose-space sweep for image-to-point-cloud registration.

For each pair:
  1. yaw sweep around the gravity-aligned prior (GT pitch/roll in this oracle
     pilot), with translation initialised by depth-map scale + 2D correlation;
  2. keep top-k yaw candidates by a depth-inlier count score;
  3. derivative-free pattern search on the same score;
  4. report RRE/RTE (GT used only for evaluation and the pitch/roll oracle).

This is a diagnostic, not the final method. No training, no dense descriptors,
no correspondence pool.
"""
import argparse
import json
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, 'experiments/freereg_renderverify')
from render_score import load_cloud, project_render, zbuffer, improved_score  # noqa: E402


def setup(ds, scene, q, d):
    base = f'data/{ds}/{scene}'
    if ds == '3dmatch':
        K_src = np.array([[585., 0, 320.], [0, 585., 240.], [0, 0, 1.]])
        K_tgt = K_src
        cloud = load_cloud(f'{base}/query/{d}.depth.png', K_tgt, 1000.0)
    elif ds == 'scannet':
        K_src = np.array([[1163.45, 0, 635.626], [0, 1164.79, 481.600], [0, 0, 1.]])
        K_tgt = np.array([[574.541, 0, 322.522], [0, 577.584, 238.559], [0, 0, 1.]])
        cloud = load_cloud(f'{base}/query/{d}.dense.depth.png', K_tgt, 1000.0)
    else:
        raise ValueError(ds)
    gt = np.linalg.inv(np.loadtxt(f'{base}/query/{d}_pose.txt')) @ np.loadtxt(
        f'{base}/query/{q}_pose.txt')
    src = np.load(f'{base}/eval/query/{q}.depth.gen.npy')
    return K_src, K_tgt, gt, cloud, src


def estimate_gravity_prior(cloud, src, K_src, K_tgt=None):
    """Estimate relative rotation from ground-plane gravity directions.

    Target cloud is already in the target frame; src depth is in the source
    frame.  Normals are picked as the dominant planes closest to the image
    y axis (camera down).  The returned rotation aligns source gravity to
    target gravity and leaves the yaw about gravity free.
    """
    import open3d as o3d

    def backproject(depth, K):
        vv, uu = np.nonzero(depth > 0)
        z = depth[vv, uu]
        return np.stack([(uu - K[0, 2]) / K[0, 0] * z,
                         (vv - K[1, 2]) / K[1, 1] * z, z], 1)

    def ground(pts):
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pts)
        work, best = pc, None
        for _ in range(10):
            if len(work.points) < 300:
                break
            model, inl = work.segment_plane(0.02, 3, 500)
            if len(inl) < 300:
                break
            a, b, c, d = model
            n = np.array([a, b, c], float)
            nn = np.linalg.norm(n)
            if nn < 1e-8:
                break
            n /= nn
            if best is None or abs(n[1]) > best[0]:
                best = (abs(n[1]), n, len(inl))
            work = work.select_by_index(inl, invert=True)
        return best

    bt, bs = ground(cloud), ground(backproject(src, K_src))
    if bt is None or bs is None:
        return np.eye(3), np.array([0., 1., 0.])
    n_s, n_t = bs[1], bt[1]
    if np.dot(n_s, n_t) < 0:
        n_t = -n_t
    v = np.cross(n_s, n_t)
    c = float(np.dot(n_s, n_t))
    if np.linalg.norm(v) < 1e-8:
        return np.eye(3), n_t
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c), n_t


class Scorer:
    def __init__(self, cloud, src, K, g=2):
        self.cloud, self.src = cloud, src
        self.K = K
        self.g = g
        self.Ks = np.array([[K[0, 0] / g, 0, K[0, 2] / g],
                            [0, K[1, 1] / g, K[1, 2] / g], [0, 0, 1.]])
        self.ss = src[::g, ::g]

    def render(self, T):
        u, z = project_render(T, self.cloud, self.Ks)
        rend, _ = zbuffer(u, z, self.Ks, self.ss.shape)
        return rend

    def count(self, T, thr=0.10):
        rend = self.render(T)
        both = np.isfinite(rend) & (self.ss > 0)
        if both.sum() < 50:
            return -1
        lr = np.abs(np.log(np.maximum(rend[both], 1e-6) /
                           np.maximum(self.ss[both], 1e-6)))
        return int((lr < thr).sum())

    def depth_translation(self, R):
        T0 = np.eye(4)
        T0[:3, :3] = R
        rend = self.render(T0)
        both = np.isfinite(rend) & (self.ss > 0)
        if both.sum() < 100:
            return None
        s = np.median(self.ss[both]) / np.median(rend[both])
        tz = (s - 1.0) * np.median(rend[both])
        a = np.where(both, np.log(rend) - np.log(np.median(rend[both])), 0)
        b = np.where(both, np.log(self.ss) - np.log(np.median(self.ss[both])), 0)
        win = np.outer(np.hanning(self.ss.shape[0]), np.hanning(self.ss.shape[1]))
        cc = np.fft.irfft2(np.fft.rfft2(a * win) * np.conj(np.fft.rfft2(b * win)),
                           s=self.ss.shape)
        pk = np.unravel_index(np.argmax(cc), cc.shape)
        dy = pk[0] if pk[0] < self.ss.shape[0] // 2 else pk[0] - self.ss.shape[0]
        dx = pk[1] if pk[1] < self.ss.shape[1] // 2 else pk[1] - self.ss.shape[1]
        t_ts = np.array([dx * np.median(self.ss[both]) / self.Ks[0, 0],
                         dy * np.median(self.ss[both]) / self.Ks[1, 1], tz])
        return -R @ t_ts


def pattern_search(scorer, T0, iters=12):
    T = T0.copy()
    best = scorer.count(T)
    step_r, step_t = 5.0, 0.20
    for _ in range(iters):
        improved = False
        for axis in range(3):
            for sgn in (1, -1):
                dR = Rot.from_rotvec(np.deg2rad(step_r) * sgn * np.eye(3)[axis]).as_matrix()
                Tn = T.copy()
                Tn[:3, :3] = dR @ T[:3, :3]
                s = scorer.count(Tn)
                if s > best:
                    T, best, improved = Tn, s, True
        for axis in range(3):
            for sgn in (1, -1):
                Tn = T.copy()
                Tn[axis, 3] += sgn * step_t
                s = scorer.count(Tn)
                if s > best:
                    T, best, improved = Tn, s, True
        if not improved:
            step_r *= 0.5
            step_t *= 0.5
            if step_r < 0.5:
                break
    return T, best


def evaluate(T, gt):
    re = np.rad2deg(np.arccos(np.clip((np.trace(T[:3, :3].T @ gt[:3, :3]) - 1) / 2, -1, 1)))
    te = np.linalg.norm(T[:3, 3] - gt[:3, 3])
    return float(re), float(te)


def run_pair(p, topk=4, step=10, oracle='none'):
    K, K_tgt, gt, cloud, src = setup(p['ds'], p['scene'], p['q'], p['d'])
    scorer = Scorer(cloud, src, K)
    R_prior, gravity_axis = estimate_gravity_prior(cloud, src, K)  # gravity prior, yaw swept
    if oracle in ('gravity', 'both'):
        R_prior = gt[:3, :3].copy()
        # keep the estimated target gravity axis for the yaw sweep
    cands = []
    for deg in range(0, 360, step):
        Rz = Rot.from_rotvec(np.deg2rad(deg) * gravity_axis).as_matrix()
        R = Rz @ R_prior
        if oracle in ('translation', 'both'):
            t = gt[:3, 3].copy()
        else:
            t = scorer.depth_translation(R)
        if t is None:
            continue
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        cands.append((scorer.count(T), deg, T))
    cands.sort(key=lambda x: -x[0])
    # non-max suppression by yaw
    keep = []
    for c in cands:
        if all(min(abs(c[1] - k[1]), 360 - abs(c[1] - k[1])) > 15 for k in keep):
            keep.append(c)
        if len(keep) >= topk:
            break
    refined = []
    for score0, deg, T in keep:
        T2, s2 = pattern_search(scorer, T)
        r = improved_score(T2, cloud, K, src, grid=2, tiles=4)
        refined.append((r['score'], s2, deg, T2))
    refined.sort(key=lambda x: x[0])
    maxc = max(c[1] for c in refined)
    valid = [c for c in refined if c[1] >= 0.95 * maxc and c[0] < 10]
    best = min(valid, key=lambda x: x[0]) if valid else max(refined, key=lambda x: x[1])
    re, te = evaluate(best[3], gt)
    return dict(pair=p, best_deg=best[2], count=best[1],
                trim=best[0], rre=re, rte=te,
                ok=bool(re < 20 and te < 0.5),
                candidates=[dict(deg=c[2], count=c[1], trim=c[0],
                                 rre=evaluate(c[3], gt)[0],
                                 rte=evaluate(c[3], gt)[1]) for c in refined])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--topk', type=int, default=4)
    ap.add_argument('--step', type=int, default=10)
    ap.add_argument('--oracle', default='none', choices=['none','gravity','translation','both'])
    args = ap.parse_args()
    pairs = json.load(open(args.pairs))
    out = []
    t0 = time.time()
    for p in pairs:
        try:
            r = run_pair(p, args.topk, args.step, args.oracle)
            out.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
        except Exception as e:
            out.append({'pair': p, 'error': repr(e)})
            print('ERR', p, repr(e), flush=True)
    json.dump(out, open(args.out, 'w'), indent=2)
    print('elapsed', time.time() - t0, 'pairs', len(pairs), flush=True)


if __name__ == '__main__':
    main()
