"""P4 integration pilot (diagnostic, fixed 20 pairs).

Tests concrete insertion points of Branch B/C correspondence/pose evidence into
the current TF_GLOBAL pipeline on saved data (no new model training):
  (1) candidate injection: A(TF_GLOBAL), B(RGB-depth RoMa), E(edge-map RoMa)
  (2) structural objective scores & existing refine_icp refinement from each pose
  (3) extra-correspondence union: solve pose from B+E fused 2D-3D correspondence set
  (4) candidate selection with existing D4/D5 vs match loss diagnostics

GT used only for offline v2 evaluation after poses are produced.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, cv2, torch
from scipy import ndimage as ndi
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
BASE = ROOT / 'output/freereg_coarsepose/7scenes'
OUT = ROOT / 'output/freereg_dualpose'
MAN = ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'
K = np.array([[585.0, 0, 320.0], [0, 585.0, 240.0], [0, 0, 1.0]], np.float64)
from experiments.freereg_coarsepose import continuous_global as CG
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair, valid_T

def render_depth_ids(C, H=480, W=640, radius=2):
    C = np.asarray(C, np.float64); ok = np.isfinite(C).all(1) & (C[:, 2] > 0.0)
    ids = np.where(ok)[0]; C = C[ok]; z = C[:, 2]
    u = np.round(K[0, 0] * C[:, 0] / z + K[0, 2]).astype(np.int64)
    v = np.round(K[1, 1] * C[:, 1] / z + K[1, 2]).astype(np.int64)
    offs = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1) if dy * dy + dx * dx <= radius * radius]
    zb = np.full(H * W, np.inf, np.float64)
    for dy, dx in offs:
        vv = v + dy; uu = u + dx; m = (vv >= 0) & (vv < H) & (uu >= 0) & (uu < W)
        if m.any(): np.minimum.at(zb, vv[m] * W + uu[m], z[m])
    zb = zb.reshape(H, W)
    idm = np.full(H * W, np.iinfo(np.int64).max, np.int64)
    for dy, dx in offs:
        vv = v + dy; uu = u + dx; m = (vv >= 0) & (vv < H) & (uu >= 0) & (uu < W)
        if not m.any(): continue
        vv2 = vv[m]; uu2 = uu[m]; zz = z[m]; ii = ids[m]
        win = zz <= zb[vv2, uu2] + 1e-9
        if win.any(): np.minimum.at(idm, vv2[win] * W + uu2[win], ii[win])
    idm = idm.reshape(H, W); idm[idm == np.iinfo(np.int64).max] = -1
    return idm

def skew(v):
    z = torch.zeros_like(v[0])
    return torch.stack([torch.stack([z, -v[2], v[1]]), torch.stack([v[2], z, -v[0]]), torch.stack([-v[1], v[0], z])])
def exp_so3(w):
    th = torch.linalg.norm(w) + 1e-8; Kx = skew(w); I = torch.eye(3, dtype=w.dtype, device=w.device)
    return I + torch.sin(th) / th * Kx + (1 - torch.cos(th)) / (th * th) * (Kx @ Kx)
def p3p_loss(T, X, u, w, Kt, sigma=16.0, eps_z=0.01, tau_z=0.05, pen_w=10.0):
    R = T[:3, :3]; t = T[:3, 3]; Xc = X @ R.T + t; z = Xc[:, 2]; zs = torch.sqrt(z * z + eps_z * eps_z)
    up = Kt[0, 0] * Xc[:, 0] / zs + Kt[0, 2]; vp = Kt[1, 1] * Xc[:, 1] / zs + Kt[1, 2]
    r2 = (up - u[:, 0]) ** 2 + (vp - u[:, 1]) ** 2
    bar = torch.nn.functional.softplus(-z / tau_z)
    loss = torch.log1p(r2 / (sigma * sigma)) + pen_w * bar * bar
    return (w * loss).sum() / w.sum().clamp(min=1e-12)
def robust_pose_solver(u, X, weights, n_triplets=256, n_keep=8, refine_steps=250, sigma=16.0, seed=0):
    if len(u) < 4: return None, dict(n=len(u), n_prop=0, best_loss=float('nan'))
    rng = np.random.RandomState(seed); n = len(u); props = []
    img_pts = u.reshape(-1, 1, 2).astype(np.float64); obj_pts = X.reshape(-1, 1, 3).astype(np.float64)
    for _ in range(n_triplets):
        idx = rng.choice(n, 3, replace=False)
        try: ret, rvecs, tvecs = cv2.solveP3P(obj_pts[idx], img_pts[idx], K, None, flags=cv2.SOLVEPNP_P3P)
        except Exception: continue
        if not ret: continue
        for rv, tv in zip(rvecs, tvecs):
            R, _ = cv2.Rodrigues(np.asarray(rv, np.float64))
            if not np.isfinite(R).all(): continue
            xt = X[idx] @ R.T + tv.ravel()
            if np.any(xt[:, 2] <= 1e-4): continue
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tv.ravel(); props.append(T)
    if not props: return None, dict(n=n, n_prop=0, best_loss=float('nan'))
    Xt = torch.tensor(X, dtype=torch.float64); ut = torch.tensor(u, dtype=torch.float64); wt = torch.tensor(weights, dtype=torch.float64)
    Kt = torch.tensor(K, dtype=torch.float64)
    sub = np.linspace(0, n - 1, min(n, 768), dtype=int) if n > 768 else np.arange(n)
    scores = []
    for T in props:
        scores.append(p3p_loss(torch.tensor(T, dtype=torch.float64), Xt[sub], ut[sub], wt[sub], Kt, sigma).item())
    order = np.argsort(scores)[:n_keep]; bestT = None; bestS = float('inf')
    for j in order:
        T0 = props[j]; rv0, _ = cv2.Rodrigues(T0[:3, :3]); rv0 = rv0.ravel()
        p = torch.tensor(np.concatenate([rv0, T0[:3, 3]]), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([p], lr=0.01)
        for _ in range(refine_steps):
            opt.zero_grad()
            Tt = torch.eye(4, dtype=torch.float32); Tt[:3, :3] = exp_so3(p[:3]); Tt[:3, 3] = p[3:]
            loss = p3p_loss(Tt, Xt[sub].float(), ut[sub].float(), wt[sub].float(), Kt.float(), sigma)
            loss.backward(); opt.step()
        with torch.no_grad():
            T1 = np.eye(4); T1[:3, :3] = exp_so3(p[:3]).detach().cpu().numpy(); T1[:3, 3] = p[3:].detach().cpu().numpy()
            s = p3p_loss(torch.tensor(T1, dtype=torch.float64), Xt[sub], ut[sub], wt[sub], Kt, sigma).item()
        if valid_T(T1) and s < bestS: bestS = s; bestT = T1
    return bestT, dict(n=n, n_prop=len(props), best_loss=float(bestS))

def match_loss(T_c2i, X, u, sigma=8.0):
    Xc = X @ T_c2i[:3, :3].T + T_c2i[:3, 3]; z = Xc[:, 2]
    zs = np.sqrt(z * z + 0.01 ** 2)
    up = K[0, 0] * Xc[:, 0] / zs + K[0, 2]; vp = K[1, 1] * Xc[:, 1] / zs + K[1, 2]
    r2 = (up - u[:, 0]) ** 2 + (vp - u[:, 1]) ** 2
    bar = np.log1p(np.exp(np.clip(-z / 0.05, -50, 50)))
    return float((np.log1p(r2 / sigma ** 2) + 10.0 * bar * bar).mean()) if len(X) else float('inf')

def main():
    man = {p['pair_id']: p for p in json.load(open(MAN))['pairs']}
    cmp = {r['pair_id']: r for r in json.load(open(BASE / 'compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json'))['pairs']}
    pred = {r['pair_id']: r for r in json.load(open(BASE / 'TF_GLOBAL_CONF_ADAP_V2.json'))['records']}
    B = {r['pair_id']: r for r in json.load(open(OUT / 'p2b_roma_tf_fixed.json'))}
    E = {r['pair_id']: r for r in json.load(open(OUT / 'p3_roma_edge_pilot.json'))}
    corrB = np.load(OUT / 'p2b_roma_tf_fixed_corr.npz')
    corrE = np.load(OUT / 'p3_roma_edge_corr.npz')
    pids = [r['pair_id'] for r in json.load(open(OUT / 'p2b_roma_tf_fixed.json'))]
    rows = []
    for pid in pids:
        p = man[pid]; pcd = np.load(p['target_cloud']).astype(np.float64)
        T_gt = np.linalg.inv(np.asarray(p['source_pose'], float)) @ np.asarray(p['target_pose'], float)
        zs = np.load(BASE / 'structural_cache/src' / p['image_file'].replace('.png', '.npz'))
        zt = np.load(BASE / 'structural_cache/tgt_conf_adap_v2' / p['cloud_file'].replace('.npy', '.npz'))
        P, NP, wP = zs['P'].astype(float), zs['NP'].astype(float), zs['wP'].astype(float)
        Q, NQ, wQ = zt['P'].astype(float), zt['NP'].astype(float), zt['wP'].astype(float)
        obj_sel = CG.ContinuousObjective(P, NP, wP, Q, NQ, wQ, n_eval=400, w_exp=2., w_floor=0.)
        obj_search = CG.ContinuousObjective(P, NP, wP, Q, NQ, wQ, n_eval=350, w_exp=1., w_floor=.3)
        def scores(T_s2t):
            x = CG.ContinuousObjective.to_x(T_s2t)
            return float(obj_sel.score(x)), float(obj_search.score(x))
        poses = {
            'A': np.asarray(pred[pid]['T'], float),  # image->cloud
            'B': np.linalg.inv(np.asarray(B[pid]['T_est_cloud2img'], float)),
            'E': np.linalg.inv(np.asarray(E[pid]['T_est_cloud2img'], float)),
        }
        cand = {}
        for name, Ts in poses.items():
            m0 = eval_ours_pair(Ts, T_gt, pcd)
            s0, r0 = scores(Ts)
            Tr = obj_search.refine_icp(CG.ContinuousObjective.to_x(Ts), iters=25, allow_scale=False)
            m1 = eval_ours_pair(Tr, T_gt, pcd)
            s1, r1 = scores(Tr)
            cand[name] = dict(orig=dict(RR=m0.get('RR'), RRE=m0.get('RRE'), RTE=m0.get('RTE'), rmse=m0.get('rmse'), bad=m0.get('bad_pose'), sel=s0, search=r0, comp=s0+.05*r0),
                              ref=dict(RR=m1.get('RR'), RRE=m1.get('RRE'), RTE=m1.get('RTE'), rmse=m1.get('rmse'), bad=m1.get('bad_pose'), sel=s1, search=r1, comp=s1+.05*r1))
        # fused correspondences from B + E with original target IDs
        idm = render_depth_ids(pcd)
        Xs = []; us = []
        for arr in (corrB[pid][:, :2], corrE[pid][:, :2]):
            pass
        def extract(c, k):
            u0 = c[:, :2].astype(float); u1 = c[:, 2:4].astype(float)
            ui = np.round(u1).astype(int); ui[:, 0] = np.clip(ui[:, 0], 0, 639); ui[:, 1] = np.clip(ui[:, 1], 0, 479)
            ids = idm[ui[:, 1], ui[:, 0]]
            m = (ids >= 0) & (u0[:, 0] >= 0) & (u0[:, 0] < 640) & (u0[:, 1] >= 0) & (u0[:, 1] < 480)
            return u0[m], pcd[ids[m]]
        uB, XB = extract(corrB[pid], 5); uE, XE = extract(corrE[pid], 4)
        uF = np.concatenate([uB, uE], 0); XF = np.concatenate([XB, XE], 0)
        wF = np.ones(len(uF), np.float64)
        # diagnostic fixed-budget cap 5000 if larger (deterministic)
        if len(uF) > 5000:
            sel = np.random.RandomState(0).choice(len(uF), 5000, replace=False); uF = uF[sel]; XF = XF[sel]; wF = wF[sel]
        t0 = time.perf_counter()
        TF, sinfo = robust_pose_solver(uF, XF, wF)
        dtF = time.perf_counter() - t0
        mF = eval_ours_pair(np.linalg.inv(TF), T_gt, pcd) if TF is not None else dict(RR=0, pose_valid=False, RRE=None, RTE=None, bad_pose=True)
        # common-evidence match losses on B-fixed and E-fixed correspondences for A/B/E (using T_est cloud2img)
        def ml(name, use):
            T_est = np.linalg.inv(poses[name]); u, X = (uB, XB) if use == 'B' else (uE, XE)
            return match_loss(T_est, X, u)
        mloss = {name: dict(B=ml(name, 'B'), E=ml(name, 'E')) for name in ['A', 'B', 'E']}
        rows.append(dict(pair_id=pid, scene=p['scene'], raw_RR=int(cmp[pid]['raw']['RR']), ours_RR=int(cmp[pid]['ours']['RR']),
                         nB=len(uB), nE=len(uE), nF=len(uF), cand=cand, fused=dict(RR=mF.get('RR'), RRE=mF.get('RRE'), RTE=mF.get('RTE'), rmse=mF.get('rmse'), bad=mF.get('bad_pose'), n=int(len(uF)), solver=sinfo, time_s=dtF),
                         match_loss=mloss))
        print(pid[:12], p['scene'], 'origRR', {k: (cand[k]['orig']['RR'], cand[k]['ref']['RR']) for k in cand}, 'fusedRR', mF.get('RR'), 'RRE', round(mF.get('RRE') or 0, 1), flush=True)
        json.dump(rows, open(OUT / 'p4_integration_pilot.json', 'w'), indent=1)
    # summaries
    pids_s = [r['pair_id'] for r in rows]
    print('saved', len(rows))

if __name__ == '__main__':
    main()
