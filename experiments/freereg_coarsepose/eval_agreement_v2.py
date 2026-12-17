"""Unified evaluation per AGENTS.md '## 评测协议' (2026-12-17 v2).

Datasets:
  7scenes: matchable_pair_7scenes_test.csv overlap>=0.5 (2629 pairs), datasets/7Scenes
  scannet: matchable_pair_scannet_test.csv overlap>=0.5 (551 pairs), datasets/scannet_gen

Protocol:
- Image-side GT depth: metadata['depth_file'] raw uint16 /1000 m; valid 0<d<=6.0m.
  Image-side 3D point: backproject at matched pixel using camera intrinsics.
- Point-cloud-side 3D points: for FreeReg raw/B, target feature dpt_kpts_xyz (target
  point-cloud rendered depth backprojection); for RR RMSE, cloud_*.npy points.
- IR: transform point-cloud-side 3D correspondence x_pcd by GT T_gt (cloud->image);
  compare with image-side GT 3D point x_img; 3D distance < 0.05m = inlier.
  IR = inliers / num_correspondences if num_correspondences>0 else 0.
  num_correspondences = matches whose source pixel has valid image GT depth (0<d<=6m).
- FMR: per-pair 1 if IR>=0.1 else 0.
- RR: if num_correspondences>=4, PnP-RANSAC (cv2.solvePnPRansac, SOLVEPNP_P3P,
  iterations=50000, reprojError=8.0px) from 2D image pixels + 3D target points gives
  T_est (cloud->image); RMSE on target cloud points pcd_points:
  sqrt(mean_i ||T_gt p_i - T_est p_i||^2) < 0.1m -> RR=1 else 0.
- RRE/RTE: all pose-valid pairs (num_corr>=4 and valid 4x4 T_est), including wrong
  poses: RRE=acos(clip(0.5*(trace(R_est^T R_gt)-1),-1,1))*180/pi; RTE=||t_gt-t_est||.
  <4 corr or invalid PnP excluded from RRE/RTE, counted in bad_pose.
- bad_pose: RRE>=5deg or RTE>=0.1m or num_corr<4 or invalid PnP.
- TF_GLOBAL (no correspondence output): IR/FMR = N/A; RR/RRE/RTE use direct predicted
  pose: T_ours (image->cloud) inverted to T_est cloud->image; RR by RMSE<0.1m on
  target cloud pcd_points; bad_pose = RRE>=5deg or RTE>=0.1m or invalid pose.
- Aggregation: per-scene mean/median then equal-weight macro across scenes for IR,
  FMR, RR, mean/median RRE, mean/median RTE; bad_pose total count + macro rate.
"""
from __future__ import annotations
import argparse, json, os, pickle, sys, time, traceback, multiprocessing as mp
from pathlib import Path
import numpy as np, cv2
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))

IR_RADIUS = 0.05
DEPTH_LIMIT = 6.0
IR_FMR_THR = 0.1
RMSE_THR = 0.1
RRE_BAD = 5.0
RTE_BAD = 0.1

def load_K(path):
    K = np.loadtxt(path, dtype=np.float64)
    return K.reshape(3, 3)

def backproject_uv(uv, d, K):
    x = (uv[:, 0] - K[0, 2]) / K[0, 0] * d
    y = (uv[:, 1] - K[1, 2]) / K[1, 1] * d
    return np.stack([x, y, d], 1)

def valid_T(T):
    try:
        T = np.asarray(T, float)
    except Exception:
        return False
    if T.shape != (4, 4) or not np.isfinite(T).all():
        return False
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
        return False
    R = T[:3, :3]
    if np.abs(R.T @ R - np.eye(3)).max() > 1e-3:
        return False
    if abs(np.linalg.det(R) - 1.0) > 1e-3:
        return False
    return True

def rmse_points(points, T_gt, T_est):
    a = points @ T_gt[:3, :3].T + T_gt[:3, 3]
    b = points @ T_est[:3, :3].T + T_est[:3, 3]
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))

def rre_rte(T_gt, T_est):
    R_gt = T_gt[:3, :3]; R_est = T_est[:3, :3]
    x = 0.5 * (np.trace(R_est.T @ R_gt) - 1.0)
    rre = float(np.degrees(np.arccos(np.clip(x, -1.0, 1.0))))
    rte = float(np.linalg.norm(T_gt[:3, 3] - T_est[:3, 3]))
    return rre, rte

def pnp_ransac(target_xyz, uv, K):
    if len(target_xyz) < 4:
        return None, None
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            objectPoints=target_xyz.astype(np.float64),
            imagePoints=uv.astype(np.float64),
            cameraMatrix=K.astype(np.float64),
            distCoeffs=np.zeros((4, 1), np.float64),
            iterationsCount=50000,
            reprojectionError=8.0,
            flags=cv2.SOLVEPNP_P3P)
    except Exception:
        return None, None
    if not ok or rvec is None or tvec is None or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
        return None, None
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = tvec[:, 0]
    if not valid_T(T):
        return None, None
    return T, inliers

def torch_load(path):
    import torch
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')

def eval_freereg_pair(pps, u_src, xyz_tgt, D_gt, K, T_gt, pcd):
    if pps is None or len(pps) == 0:
        return dict(num_corr=0, num_corr_pnp=0, num_corr_ir=0, IR=0.0, FMR=0,
                    RR=0, pose_valid=False, RRE=None, RTE=None, bad_pose=True)
    pps = np.asarray(pps, int)
    if pps.ndim != 2 or pps.shape[1] != 2:
        raise ValueError('invalid pps shape')
    u_all_src = np.asarray(u_src, int); xyz_all = np.asarray(xyz_tgt, float)
    uv0 = u_all_src[pps[:, 0]]
    xt0 = xyz_all[pps[:, 1]]
    H, W = D_gt.shape[:2]
    corr_valid = ((uv0[:, 0] >= 0) & (uv0[:, 0] < W) &
                  (uv0[:, 1] >= 0) & (uv0[:, 1] < H) &
                  np.isfinite(xt0).all(1) & (np.abs(xt0).sum(1) > 0))
    uv_pnp = uv0[corr_valid].astype(np.float64)
    xt_pnp = xt0[corr_valid]
    num_pnp = int(len(uv_pnp))
    # IR uses GT-depth-valid subset
    d_ir = D_gt[uv_pnp[:, 1].astype(int), uv_pnp[:, 0].astype(int)].astype(np.float64) if num_pnp else np.zeros(0)
    ir_mask = (d_ir > 0.0) & (d_ir <= DEPTH_LIMIT) & np.isfinite(d_ir)
    uv_ir = uv_pnp[ir_mask]; xt_ir = xt_pnp[ir_mask]; d_ir = d_ir[ir_mask]
    num_ir = int(len(uv_ir))
    if num_ir > 0:
        xsm = backproject_uv(uv_ir, d_ir, K)
        xt_img = xt_ir @ T_gt[:3, :3].T + T_gt[:3, 3]
        dist = np.linalg.norm(xt_img - xsm, axis=1)
        ins = int(np.sum(dist < IR_RADIUS))
        ir = float(ins / num_ir); fmr = int(ir >= IR_FMR_THR)
    else:
        ins = 0; ir = 0.0; fmr = 0
    out = dict(num_corr=num_pnp, num_corr_pnp=num_pnp, num_corr_ir=num_ir,
               n_inliers=ins, IR=ir, FMR=fmr, RR=0, pose_valid=False,
               RRE=None, RTE=None, bad_pose=True)
    if num_pnp >= 4:
        T_est, _ = pnp_ransac(xt_pnp, uv_pnp, K)
        if T_est is not None:
            rmse = rmse_points(pcd, T_gt, T_est)
            rre, rte = rre_rte(T_gt, T_est)
            out.update(RR=int(rmse < RMSE_THR), rmse=rmse,
                       pose_valid=True, RRE=rre, RTE=rte,
                       bad_pose=bool(rre >= RRE_BAD or rte >= RTE_BAD))
    if num_pnp < 4 or not out['pose_valid']:
        out['bad_pose'] = True
    return out

def eval_ours_pair(T_ours, T_gt, pcd):
    # T_ours maps image -> cloud; protocol needs cloud -> image
    if T_ours is None:
        return dict(num_corr=None, IR=None, FMR=None, RR=0, pose_valid=False,
                    RRE=None, RTE=None, bad_pose=True)
    try:
        Tout = np.asarray(T_ours, float)
    except Exception:
        Tout = None
    if Tout is None or not valid_T(Tout):
        return dict(num_corr=None, IR=None, FMR=None, RR=0, pose_valid=False,
                    RRE=None, RTE=None, bad_pose=True)
    T_est = np.linalg.inv(Tout)
    if not valid_T(T_est):
        return dict(num_corr=None, IR=None, FMR=None, RR=0, pose_valid=False,
                    RRE=None, RTE=None, bad_pose=True)
    rmse = rmse_points(pcd, T_gt, T_est)
    rre, rte = rre_rte(T_gt, T_est)
    return dict(num_corr=None, IR=None, FMR=None, RR=int(rmse < RMSE_THR),
                rmse=rmse, pose_valid=True, RRE=rre, RTE=rte,
                bad_pose=bool(rre >= RRE_BAD or rte >= RTE_BAD))

def get_feat_paths(dataset, base, p):
    if dataset == '7scenes':
        raw = base / 'feat_raw' / p['image_file'].replace('.png', '.feat.pth')
        da3 = base / 'feat_da3' / p['image_file'].replace('.png', '.feat.pth')
        tgt = base / 'feat_target' / p['cloud_file'].replace('.npy', '.feat.pth')
    else:
        # scannet_gen image_file = scene/color_XXX.png; cloud_file = scene/cloud_XXX.npy
        raw = base / 'feat_raw' / p['image_file'].replace('.png', '.feat.pth')
        da3 = base / 'feat_da3' / p['image_file'].replace('.png', '.feat.pth')
        tgt = base / 'feat_target' / p['cloud_file'].replace('.npy', '.feat.pth')
    return raw, da3, tgt

def eval_scene(args):
    cv2.setNumThreads(1)
    dataset, scene, rows, base, pps, ours_by, K_path = args
    K = load_K(K_path)
    out = []
    feat_cache = {}; tgt_xyz_cache = {}; depth_cache = {}; cloud_cache = {}
    for p in rows:
        pid = p['pair_id']
        # GT cloud->image: inv(image_pose) @ cloud_pose
        image_pose = np.asarray(p['source_pose'], float)
        cloud_pose = np.asarray(p['target_pose'], float)
        T_gt = np.linalg.inv(image_pose) @ cloud_pose
        if p['source_depth_gt'] not in depth_cache:
            D = cv2.imread(p['source_depth_gt'], -1)
            if D is None:
                raise FileNotFoundError(p['source_depth_gt'])
            depth_cache[p['source_depth_gt']] = D.astype(np.float64) / 1000.0
        D = depth_cache[p['source_depth_gt']]
        if p['target_cloud'] not in cloud_cache:
            cloud_cache[p['target_cloud']] = np.load(p['target_cloud']).astype(np.float64)
        pcd = cloud_cache[p['target_cloud']]
        # FreeReg raw/da3
        pp = pps.get(pid)
        if pp is not None:
            rp, dp, tp = get_feat_paths(dataset, base, p)
            if str(rp) not in feat_cache:
                sr = torch_load(rp); sd = torch_load(dp)
                feat_cache[str(rp)] = (np.asarray(sr['rgb_kpts_uv'], int), np.asarray(sd['rgb_kpts_uv'], int))
            u_raw, u_da3 = feat_cache[str(rp)]
            if str(tp) not in tgt_xyz_cache:
                ti = torch_load(tp)
                tgt_xyz_cache[str(tp)] = np.asarray(ti['dpt_kpts_xyz'], float)
            xyz_t = tgt_xyz_cache[str(tp)]
            raw_res = eval_freereg_pair(pp['pps_raw'], u_raw, xyz_t, D, K, T_gt, pcd)
            da3_res = eval_freereg_pair(pp['kept'], u_da3, xyz_t, D, K, T_gt, pcd)
        else:
            raw_res = dict(num_corr=0, IR=0.0, FMR=0, RR=0, pose_valid=False, RRE=None, RTE=None, bad_pose=True)
            da3_res = dict(raw_res)
        orow = ours_by.get(pid)
        ours_res = eval_ours_pair(None if orow is None else orow.get('T'), T_gt, pcd)
        out.append(dict(pair_id=pid, scene=scene, overlap=p['overlap'],
                        raw=raw_res, da3_prune=da3_res, ours=ours_res,
                        time_ours=None if orow is None else orow.get('time_s')))
    return out

def summarize_scene(rows, key):
    n = len(rows)
    rr = np.array([r[key]['RR'] for r in rows], float)
    bad = np.array([r[key]['bad_pose'] for r in rows])
    pose = [r[key] for r in rows if r[key]['pose_valid'] and r[key]['RRE'] is not None]
    d = dict(n=n, RR=float(rr.mean()), bad_pose=int(bad.sum()),
             bad_pose_rate=float(bad.mean()))
    if key == 'ours':
        d['IR'] = None; d['FMR'] = None
    else:
        irs = np.array([r[key]['IR'] for r in rows], float)
        fmr = np.array([r[key]['FMR'] for r in rows], float)
        d['IR'] = float(irs.mean()); d['FMR'] = float(fmr.mean())
        d['num_corr_pnp_mean'] = float(np.mean([r[key].get('num_corr_pnp', 0) for r in rows]))
        d['num_corr_ir_mean'] = float(np.mean([r[key].get('num_corr_ir', 0) for r in rows]))
    if pose:
        rres = np.array([x['RRE'] for x in pose]); rtes = np.array([x['RTE'] for x in pose])
        d['n_pose_valid'] = len(pose)
        d['RRE_mean'] = float(rres.mean()); d['RRE_median'] = float(np.median(rres))
        d['RTE_mean'] = float(rtes.mean()); d['RTE_median'] = float(np.median(rtes))
    else:
        d['n_pose_valid'] = 0; d['RRE_mean'] = None; d['RRE_median'] = None
        d['RTE_mean'] = None; d['RTE_median'] = None
    return d

def macro(scene_stats, key):
    vals = [s[key] for s in scene_stats if s.get(key) is not None]
    return float(np.mean(vals)) if vals else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['7scenes', 'scannet'], required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--pps', required=True)
    ap.add_argument('--ours', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    man = json.load(open(ROOT / a.manifest)); pairs = man['pairs']
    pps = pickle.load(open(ROOT / a.pps, 'rb'))
    ours_raw = json.load(open(ROOT / a.ours))
    ours_by = {r['pair_id']: r for r in ours_raw['records']}
    expected = [p['pair_id'] for p in pairs]
    if set(ours_by) != set(expected):
        raise ValueError(f'ours pair ids mismatch missing={len(set(expected)-set(ours_by))} extra={len(set(ours_by)-set(expected))}')
    scenes = sorted({p['scene'] for p in pairs})
    by_scene = {s: [p for p in pairs if p['scene'] == s] for s in scenes}
    tasks = []
    chunk = 100
    for s in scenes:
        if a.dataset == '7scenes':
            kp = Path('/home/data/return/paper_exam/datasets/7Scenes/data') / s / 'camera-intrinsics.txt'
        else:
            kp = Path('/home/data/return/paper_exam/datasets/scannet_gen/data') / s / 'camera-intrinsics.txt'
        rows = by_scene[s]
        for st in range(0, len(rows), chunk):
            tasks.append((a.dataset, s, rows[st:st+chunk], ROOT / a.base, pps, ours_by, str(kp)))
    all_rows = []
    with mp.get_context('spawn').Pool(min(a.jobs, len(tasks))) as pool:
        for rows in pool.imap_unordered(eval_scene, tasks):
            all_rows.extend(rows)
    all_rows.sort(key=lambda r: r['pair_id'])
    scene_stats = []
    for s in scenes:
        rows = [r for r in all_rows if r['scene'] == s]
        st = dict(scene=s,
                  raw=summarize_scene(rows, 'raw'),
                  da3_prune=summarize_scene(rows, 'da3_prune'),
                  ours=summarize_scene(rows, 'ours'))
        scene_stats.append(st)
    summary = dict(dataset=a.dataset, n=len(pairs), n_scenes=len(scenes),
                   protocol=dict(IR_radius=IR_RADIUS, depth_limit=DEPTH_LIMIT,
                                 IR_FMR_thr=IR_FMR_THR, RMSE_thr=RMSE_THR,
                                 RRE_bad=RRE_BAD, RTE_bad=RTE_BAD,
                                 PnP='cv2.solvePnPRansac SOLVEPNP_P3P iters=50000 reproj=8.0',
                                 GT='cloud_to_image = inv(image_pose) @ cloud_pose',
                                 aggregation='per-scene then equal-weight macro across scenes'))
    for method in ('raw', 'da3_prune', 'ours'):
        summary[method] = {k: macro([st[method] for st in scene_stats], k)
                           for k in ('IR', 'FMR', 'RR', 'RRE_mean', 'RRE_median',
                                     'RTE_mean', 'RTE_median', 'bad_pose_rate')}
        summary[method]['bad_pose_total'] = int(sum(st[method]['bad_pose'] for st in scene_stats))
        if method != 'ours':
            summary[method]['num_corr_pnp_mean'] = macro([st[method] for st in scene_stats], 'num_corr_pnp_mean')
            summary[method]['num_corr_ir_mean'] = macro([st[method] for st in scene_stats], 'num_corr_ir_mean')
    summary['per_scene'] = scene_stats
    json.dump(dict(summary=summary, pairs=all_rows), open(ROOT / a.out, 'w'), indent=1)
    print(json.dumps(summary, indent=1))

if __name__ == '__main__': main()
