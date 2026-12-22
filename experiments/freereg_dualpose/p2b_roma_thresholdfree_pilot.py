"""P2b pilot (threshold-free backend): frozen MatchAnything-RoMa dense main-peak
flow + original-cloud target point IDs + continuous robust SE(3) solver.

No confidence match threshold / no PnP RANSAC inlier threshold / no cert filtering.
Inputs: source RGB + target cloud (rendered depth/ID map using target K); GT only
for offline v2 evaluation after pose estimation.
"""
from __future__ import annotations
import argparse, contextlib, hashlib, json, sys, time, types
from pathlib import Path
import numpy as np, cv2, torch
from scipy import ndimage as ndi
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
BASE = ROOT / 'output/freereg_coarsepose/7scenes'
MAN = ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'
OUT = ROOT / 'output/freereg_dualpose'
K = np.array([[585.0, 0, 320.0], [0, 585.0, 240.0], [0, 0, 1.0]], np.float64)
NAMED = ['pair_c91d4984432b707a10e2ba56', 'pair_55d58e2b3d7148e951dbb0a9',
         'pair_698034788292ca6efe14467b', 'pair_be727188231b449cb025af91',
         'pair_cf3b829139d15150eaf92128', 'pair_0b88beee9b95a9b70944da30']

import pytorch_lightning as pl
if not hasattr(pl, 'profiler'):
    _m = types.ModuleType('pytorch_lightning.profiler')
    class SimpleProfiler:
        def start(self, *a, **k): pass
        def stop(self, *a, **k): pass
        def summary(self, *a, **k): return ''
    class PassThroughProfiler(SimpleProfiler):
        def profile(self, name): return contextlib.nullcontext()
    class PyTorchProfiler(PassThroughProfiler): pass
    _m.SimpleProfiler = SimpleProfiler; _m.PassThroughProfiler = PassThroughProfiler; _m.PyTorchProfiler = PyTorchProfiler
    sys.modules['pytorch_lightning.profiler'] = _m; pl.profiler = _m
_orig_load = torch.load
def _load(*a, **k):
    k.setdefault('weights_only', False); return _orig_load(*a, **k)
torch.load = _load

from imcui.hloc.matchers.matchanything import MatchAnything
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair, eval_freereg_pair, valid_T

def load_rgb(path): return np.array(Image.open(path).convert('RGB'))
def as_tensor(img): return torch.from_numpy(img).permute(2, 0, 1).float()[None] / 255.

def render_depth_ids(C, K, H=480, W=640, radius=2):
    """Deterministic z-buffer with original point IDs.

    Pass 1: compute min depth per pixel via np.minimum.at for all splat offsets.
    Pass 2: assign the winning original ID at min depth; ties choose smallest ID.
    Order-independent; support pixels without any splat are filled for image input
    only and are excluded from geometry anchors (idm=-1).
    """
    C = np.asarray(C, np.float64)
    ok = np.isfinite(C).all(1) & (C[:, 2] > 0.0)
    ids = np.where(ok)[0]
    C = C[ok]
    z = C[:, 2]
    u = np.round(K[0, 0] * C[:, 0] / z + K[0, 2]).astype(np.int64)
    v = np.round(K[1, 1] * C[:, 1] / z + K[1, 2]).astype(np.int64)
    offs = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
            if dy * dy + dx * dx <= radius * radius]
    zb = np.full((H * W,), np.inf, np.float64)
    for dy, dx in offs:
        vv = v + dy; uu = u + dx
        m = (vv >= 0) & (vv < H) & (uu >= 0) & (uu < W)
        if not m.any(): continue
        flat = vv[m] * W + uu[m]; zz = z[m]
        np.minimum.at(zb, flat, zz)
    zb = zb.reshape(H, W)
    idm = np.full((H * W,), np.iinfo(np.int64).max, np.int64)
    finite = np.isfinite(zb)
    # equality to min depth; tolerate fp noise using tight eps
    for dy, dx in offs:
        vv = v + dy; uu = u + dx
        m = (vv >= 0) & (vv < H) & (uu >= 0) & (uu < W)
        if not m.any(): continue
        vv2 = vv[m]; uu2 = uu[m]; zz = z[m]; ii = ids[m]
        flat = vv2 * W + uu2
        winner = zz <= zb[vv2, uu2] + 1e-9
        if winner.any():
            np.minimum.at(idm, flat[winner], ii[winner])
    idm = idm.reshape(H, W)
    idm[idm == np.iinfo(np.int64).max] = -1
    support = finite
    if support.any():
        inds = ndi.distance_transform_edt(~support, return_distances=False, return_indices=True)
        depth = zb[tuple(inds)].astype(np.float32)
    else:
        depth = np.zeros((H, W), np.float32)
    return depth, idm, support

def depth_image(depth):
    valid = depth[depth > 0]
    lo, hi = np.percentile(valid, [2, 98])
    dn = np.clip((depth - lo) / (hi - lo + 1e-6), 0, 1) * 255
    return np.stack([dn] * 3, -1).astype(np.uint8)

def skew(v):
    zero = torch.zeros_like(v[0])
    return torch.stack([
        torch.stack([zero, -v[2], v[1]]),
        torch.stack([v[2], zero, -v[0]]),
        torch.stack([-v[1], v[0], zero])])

def exp_so3(w):
    th = torch.linalg.norm(w) + 1e-8
    Kx = skew(w)
    I = torch.eye(3, device=w.device, dtype=w.dtype)
    return I + torch.sin(th) / th * Kx + (1 - torch.cos(th)) / (th * th) * (Kx @ Kx)

def torch_p3p_loss(T, X, u, w, Kt, sigma=16.0, eps_z=0.01, tau_z=0.05, pen_w=10.0):
    """Continuous robust reprojection loss on a FIXED observation set.

    No observation is deleted as a function of candidate pose and denominator is
    w.sum() (fixed). Behind-camera / near-plane points get an explicit smooth
    penalty; projection uses sqrt(z^2+eps_z^2) so all points contribute.
    """
    R = T[:3, :3]; t = T[:3, 3]
    Xc = X @ R.T + t
    z = Xc[:, 2]
    zs = torch.sqrt(z * z + eps_z * eps_z)
    up = Kt[0, 0] * Xc[:, 0] / zs + Kt[0, 2]
    vp = Kt[1, 1] * Xc[:, 1] / zs + Kt[1, 2]
    r2 = (up - u[:, 0]) ** 2 + (vp - u[:, 1]) ** 2
    loss = torch.log1p(r2 / (sigma * sigma))
    # smooth barrier for negative/zero depth (monotone, differentiable, no deletion)
    bar = torch.nn.functional.softplus(-z / tau_z)
    loss = loss + pen_w * bar * bar
    denom = w.sum().clamp(min=1e-12)
    return (w * loss).sum() / denom

def robust_pose_solver(u, X, weights, K, H, W, n_triplets=256, n_keep=8, refine_steps=250, sigma=16.0, seed=0):
    """Threshold-free multi-proposal robust reprojection solver (no inlier threshold)."""
    rng = np.random.RandomState(seed)
    n = len(u)
    if n < 4:
        return None, dict(n=n, n_prop=0, best_loss=float('nan'))
    K = np.asarray(K, np.float64)
    # fixed proposal budget: P3P on random triplets (uniform)
    props = []
    img_pts = u.reshape(-1, 1, 2).astype(np.float64)
    obj_pts = X.reshape(-1, 1, 3).astype(np.float64)
    for _ in range(n_triplets):
        idx = rng.choice(n, 3, replace=False)
        try:
            ret, rvecs, tvecs = cv2.solveP3P(obj_pts[idx], img_pts[idx], K, None, flags=cv2.SOLVEPNP_P3P)
        except Exception:
            continue
        if not ret: continue
        for rv, tv in zip(rvecs, tvecs):
            R, _ = cv2.Rodrigues(np.asarray(rv, np.float64))
            if not np.isfinite(R).all(): continue
            # cheirality sanity for triplet points (geometry domain only)
            xt = X[idx] @ R.T + tv.ravel()
            if np.any(xt[:, 2] <= 1e-4): continue
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tv.ravel()
            props.append(T)
    if not props:
        return None, dict(n=n, n_prop=0, best_loss=float('nan'))
    # score all proposals by continuous robust loss on fixed subset
    Xt = torch.tensor(X, dtype=torch.float64)
    ut = torch.tensor(u, dtype=torch.float64)
    wt = torch.tensor(weights, dtype=torch.float64)
    sub = np.linspace(0, n - 1, min(n, 768), dtype=int) if n > 768 else np.arange(n)
    scores = []
    for T in props:
        Tt = torch.tensor(T, dtype=torch.float64)
        s = torch_p3p_loss(Tt, Xt[sub], ut[sub], wt[sub], torch.tensor(K, dtype=torch.float64), sigma).item()
        scores.append(s)
    order = np.argsort(scores)[:n_keep]
    # refine each top proposal with fixed Adam steps, continuous Cauchy loss (no threshold)
    bestT = None; bestS = float('inf')
    for j in order:
        T0 = props[j]
        rv0, _ = cv2.Rodrigues(T0[:3, :3]); rv0 = rv0.ravel()
        p = torch.tensor(np.concatenate([rv0, T0[:3, 3]]), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([p], lr=0.01)
        for step in range(refine_steps):
            opt.zero_grad()
            R = exp_so3(p[:3])
            Tt = torch.eye(4, dtype=torch.float32)
            Tt[:3, :3] = R; Tt[:3, 3] = p[3:]
            loss = torch_p3p_loss(Tt, Xt[sub].float(), ut[sub].float(), wt[sub].float(), torch.tensor(K, dtype=torch.float32), sigma)
            loss.backward(); opt.step()
        with torch.no_grad():
            R = exp_so3(p[:3]).detach().cpu().numpy().astype(np.float64)
            t = p[3:].detach().cpu().numpy().astype(np.float64)
            T1 = np.eye(4); T1[:3, :3] = R; T1[:3, 3] = t
            # final continuous score on fixed subset
            s = torch_p3p_loss(torch.tensor(T1, dtype=torch.float64), Xt[sub], ut[sub], wt[sub], torch.tensor(K, dtype=torch.float64), sigma).item()
        if valid_T(T1) and s < bestS:
            bestS = s; bestT = T1
    return bestT, dict(n=n, n_prop=len(props), best_loss=float(bestS))

def sample_pairs(man):
    by_scene = {}
    for p in man: by_scene.setdefault(p['scene'], []).append(p['pair_id'])
    extra = []
    for sc in sorted(by_scene):
        cand = sorted([pid for pid in by_scene[sc] if pid not in NAMED], key=lambda x: hashlib.md5(x.encode()).hexdigest())
        extra.extend(cand[:2])
    return NAMED + extra

def self_test():
    # z-buffer order invariance and nearest selection
    C1 = np.array([[0., 0., 1.0], [0., 0., 2.0]])
    C2 = C1[::-1].copy()
    d1, i1, s1 = render_depth_ids(C1, K, 480, 640, 2)
    d2, i2, s2 = render_depth_ids(C2, K, 480, 640, 2)
    assert abs(float(d1[240, 320]) - 1.0) < 1e-6 and i1[240, 320] == 0
    assert abs(float(d2[240, 320]) - 1.0) < 1e-6 and i2[240, 320] == 1
    assert np.allclose(d1, d2) and np.array_equal(s1, s2)
    # loss counterexamples: all behind camera must have positive loss and nonzero grad; partial/front ordering sane
    X = torch.tensor([[0., 0., 2.0], [0.2, 0.1, 2.5]], dtype=torch.float64)
    u = torch.tensor([[320., 240.], [400., 300.]], dtype=torch.float64)
    w = torch.ones(2, dtype=torch.float64)
    Kt = torch.tensor(K, dtype=torch.float64)
    Tfront = torch.eye(4, dtype=torch.float64)
    Tback = torch.eye(4, dtype=torch.float64); Tback[2, 3] = -5.0
    Tcross = torch.eye(4, dtype=torch.float64); Tcross[2, 3] = -2.0
    lf = torch_p3p_loss(Tfront, X, u, w, Kt).item()
    lb = torch_p3p_loss(Tback, X, u, w, Kt).item()
    lc = torch_p3p_loss(Tcross, X, u, w, Kt).item()
    assert lb > 1.0 and np.isfinite(lb) and lc > lf, (lf, lc, lb)
    p = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    R = exp_so3(p[:3]); Tp = torch.eye(4, dtype=torch.float64); Tp[:3, :3] = R; Tp[:3, 3] = p[3:]
    lp = torch_p3p_loss(Tp, X, u, w, Kt); lp.backward()
    assert p.grad is not None and float(p.grad.abs().sum()) > 0
    print('self-test OK: z-buffer order invariant; front/partial/behind losses', { 'front': lf, 'cross': lc, 'behind': lb }, flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default=str(OUT / 'p2b_roma_tf_weighted.json'))
    ap.add_argument('--corr-out', default=str(OUT / 'p2b_roma_tf_weighted_corr.npz'))
    ap.add_argument('--stride', type=int, default=16)
    ap.add_argument('--sample-mode', choices=['weighted','stride'], default='weighted')
    ap.add_argument('--budget', type=int, default=5000)
    ap.add_argument('--sigma', type=float, default=16.0)
    ap.add_argument('--triplets', type=int, default=256)
    ap.add_argument('--steps', type=int, default=250)
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    if args.self_test:
        self_test(); return
    OUT.mkdir(exist_ok=True)
    man = {p['pair_id']: p for p in json.load(open(MAN))['pairs']}
    cmp = {r['pair_id']: r for r in json.load(open(BASE / 'compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json'))['pairs']}
    model = MatchAnything(dict(model_name='matchanything_roma', img_resize=832, match_threshold=0.001))
    mm = model.net; roma = model.net.model
    # use frozen model inference, but read dense prodigy directly (no wrapper sampling/match threshold)
    dev = next(roma.parameters()).device
    assert bool(roma.symmetric), 'P2b dense parser assumes RoMa symmetric=True'
    assert bool(mm.resize_by_stretch), 'P2b dense parser assumes resize_by_stretch=True'
    print('model loaded', dev, 'symmetric', roma.symmetric, 'resize_by_stretch', mm.resize_by_stretch, 'hres', roma.w_resized, 'ups', roma.upsample_res, flush=True)
    pids = sample_pairs(list(man.values()))
    if args.limit: pids = pids[:args.limit]
    out = []; corr_store = {}
    score_cache = {}
    for i, pid in enumerate(pids):
        p = man[pid]
        t0 = time.perf_counter()
        src = load_rgb(p['source_rgb'])
        pcd = np.load(p['target_cloud']).astype(np.float64)
        # target rendered depth+ID map (target K; target camera frame; no GT)
        if p['cloud_file'] not in score_cache:
            score_cache[p['cloud_file']] = render_depth_ids(pcd, K, H=480, W=640, radius=2)
        depth, idmap, support = score_cache[p['cloud_file']]
        tgt_img = depth_image(depth)
        x0 = as_tensor(src); x1 = as_tensor(tgt_img)
        t0f = time.perf_counter()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            warp, cert = roma.self_inference_time_match(x0[0].to(dev), x1[0].to(dev),
                                                        resize_by_stretch=mm.resize_by_stretch,
                                                        norm_img=mm.norm_image)
        torch.cuda.synchronize()
        dt_fwd = time.perf_counter() - t0f
        # parse symmetric dense output: first half of width = A->B query flow
        Hw, W2, _ = warp.shape
        Wg = W2 // 2
        wq = warp[:, :Wg, :].detach().float().cpu().numpy().astype(np.float64)
        cq = cert[:, :Wg].detach().float().cpu().numpy().astype(np.float64)
        Hs, Ws = src.shape[:2]; Ht, Wt = depth.shape
        if args.sample_mode == 'weighted':
            # fixed-budget probability sampling from dense model certainty (no threshold)
            flat_q = wq.reshape(-1, 4); flat_c = np.maximum(cq.reshape(-1), 0.0)
            fp = flat_c.astype(np.float64)
            ssum = fp.sum()
            if not np.isfinite(ssum) or ssum <= 0:
                # no positive-mass evidence: return empty correspondences (do not invent uniform mass over invalid flow)
                q = np.zeros((0, 4)); c = np.zeros(0); w = np.zeros(0)
                u0 = np.zeros((0, 2)); u1 = np.zeros((0, 2))
            else:
                fp = fp / ssum
                rng = np.random.RandomState(0)
                k = min(int(args.budget), len(fp))
                nz = int(np.count_nonzero(fp > 0))
                sel = rng.choice(len(fp), size=k, replace=(nz < k), p=fp)
                q = flat_q[sel]; c = flat_c[sel]
                w = np.ones(len(sel), np.float64)  # confidence-biased sampling with equal weights (approx; not exact importance correction)
                u0 = np.stack([(q[:, 0] + 1) * 0.5 * Ws, (q[:, 1] + 1) * 0.5 * Hs], -1)
                u1 = np.stack([(q[:, 2] + 1) * 0.5 * Wt, (q[:, 3] + 1) * 0.5 * Ht], -1)
        else:
            wy = np.arange(0, Hw, args.stride); wx = np.arange(0, Wg, args.stride)
            yy, xx = np.meshgrid(wy, wx, indexing='ij')
            q = wq[yy, xx]; c = cq[yy, xx]
            u0 = np.stack([(q[..., 0] + 1) * 0.5 * Ws, (q[..., 1] + 1) * 0.5 * Hs], -1).reshape(-1, 2)
            u1 = np.stack([(q[..., 2] + 1) * 0.5 * Wt, (q[..., 3] + 1) * 0.5 * Ht], -1).reshape(-1, 2)
            w = c.reshape(-1)
        # geometry domain validity: source/target image bounds + target support point ID
        inb = ((u0[:, 0] >= 0) & (u0[:, 0] < Ws) & (u0[:, 1] >= 0) & (u0[:, 1] < Hs) &
               (u1[:, 0] >= 0) & (u1[:, 0] < Wt) & (u1[:, 1] >= 0) & (u1[:, 1] < Ht))
        ui = np.round(u1).astype(int)
        for k in (0, 1):
            ui[:, k] = np.clip(ui[:, k], 0, [Wt - 1, Ht - 1][k])
        ids = idmap[ui[:, 1], ui[:, 0]]
        valid = inb & (ids >= 0) & np.isfinite(u0).all(1) & np.isfinite(u1).all(1)
        u0v = u0[valid]; u1v = u1[valid]; wv = w[valid]; Xv = pcd[ids[valid]]
        # continuous weights: raw certainty + small fixed floor to keep all valid queries
        weights = np.maximum(wv, 0.0) if args.sample_mode == 'stride' else np.ones_like(wv)
        if len(weights) == 0 or weights.sum() <= 0:
            u0v = np.zeros((0, 2)); Xv = np.zeros((0, 3)); weights = np.zeros(0)
        t0s = time.perf_counter()
        T_est, solver_info = robust_pose_solver(u0v, Xv, weights, K, Hs, Ws,
                                                n_triplets=args.triplets, n_keep=8,
                                                refine_steps=args.steps, sigma=args.sigma, seed=0)
        dt_sol = time.perf_counter() - t0s
        T_gt = np.linalg.inv(np.asarray(p['source_pose'], float)) @ np.asarray(p['target_pose'], float)
        if T_est is not None:
            metrics = eval_ours_pair(np.linalg.inv(T_est), T_gt, pcd)
            Dg = cv2.imread(p['source_depth_gt'], -1)
            if Dg.ndim == 3: Dg = Dg[:, :, 0]
            Dg = Dg.astype(np.float64) / 1000.0
            pps = np.stack([np.arange(len(u0v)), np.arange(len(u0v))], 1) if len(u0v) else np.zeros((0, 2), int)
            fm = eval_freereg_pair(pps, u0v, Xv, Dg, K, T_gt, pcd) if len(u0v) >= 4 else None
        else:
            metrics = dict(RR=0, pose_valid=False, RRE=None, RTE=None, bad_pose=True); fm = None
        row = dict(pair_id=pid, scene=p['scene'], index=i, n_grid=int(len(w)), n_valid=int(len(u0v)),
                   n_support=int(support.sum()), seconds_fwd=float(dt_fwd), seconds_solver=float(dt_sol),
                   seconds_total=float(time.perf_counter() - t0),
                   solver=solver_info, T_est_cloud2img=(T_est.tolist() if T_est is not None else None),
                   metrics_pose=metrics, metrics_corr=fm,
                   raw_RR=int(cmp[pid]['raw']['RR']), ours_RR=int(cmp[pid]['ours']['RR']))
        out.append(row)
        corr_store[pid] = np.stack([u0v[:, 0], u0v[:, 1], u1v[:, 0], u1v[:, 1], wv], 1).astype(np.float32) if len(u0v) else np.zeros((0, 5), np.float32)
        print(i, pid[:14], p['scene'], 'n', len(u0v), 'prop', solver_info['n_prop'], 'loss', round(solver_info['best_loss'],3),
              'RR', metrics.get('RR'), 'RRE', (round(metrics['RRE'],2) if metrics.get('RRE') is not None else None),
              'RTE', (round(metrics['RTE'],3) if metrics.get('RTE') is not None else None),
              'raw', row['raw_RR'], 'ours', row['ours_RR'], f"fwd={dt_fwd:.2f}s sol={dt_sol:.2f}s", flush=True)
        json.dump(out, open(args.out, 'w'), indent=1)
    np.savez_compressed(args.corr_out, **corr_store)
    print('saved', args.out, args.corr_out, flush=True)

if __name__ == '__main__':
    main()
