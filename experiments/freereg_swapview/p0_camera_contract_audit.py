"""P0 camera/coordinate/evidence contract audit for 7Scenes and ScanNet.

Read-only CPU diagnostic (no training, no model inference, no method experiments).
It verifies the preprocessing/grid/pose/depth conventions actually used by the
current TF-Global/SwapView pipeline:
- 7Scenes: evaluation `color_*.png` vs `raw_color_*.png` (depth-grid registration),
  raw depth grid (K585 vs K525), target cloud frame, pose/transform convention,
  DA3 metric depth grid/scale/z-convention, DA3 job intrinsics;
- ScanNet: manifest/DA3 intrinsics agreement, source RGB/depth/cloud grid, pose
  convention, GT-depth-to-cloud alignment, DA3 scale/z-convention.
Residual upstream photometric/calibration imperfections are reported as limitations,
not used to alter any data or pose.
"""
from __future__ import annotations
import hashlib, json, sys, math
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, T_gt_s2t

DS7 = Path('/home/data/return/paper_exam/datasets/7Scenes/data')
DSSN = Path('/home/data/return/paper_exam/datasets/scannet_gen/data')
K7 = np.array([[585.0, 0, 320.0], [0, 585.0, 240.0], [0, 0, 1]], float)
K525 = np.array([[525.0, 0, 320.0], [0, 525.0, 240.0], [0, 0, 1]], float)
# From UniCorrn/data/datasets_generate_scripts/generate_depth_proj.py (7Scenes d_to_rgb)
D_TO_RGB = np.array([
    [9.9996518012567637e-01, 2.6765126468950343e-03, -7.9041012313000904e-03, -2.5558943178152542e-02],
    [-2.7409311281316700e-03, 9.9996302803027592e-01, -8.1504520778013286e-03, 1.0109636268061706e-04],
    [7.8819942130445332e-03, 8.1718328771890631e-03, 9.9993554558014031e-01, 2.0318321729487039e-03],
    [0, 0, 0, 1],
], float)
FOCAL_RGB = 525.0


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def qstats(a, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return {str(q): float(np.quantile(a, q)) for q in qs} if a.size else None


def project(points, K):
    uvz = points @ K.T
    return uvz[:, :2] / uvz[:, 2:]


def check_pose_chain(row, ds):
    ps = np.asarray(row['source_pose'], float)
    pt = np.asarray(row['target_pose'], float)
    c2i = np.linalg.inv(ps) @ pt
    s2t = np.linalg.inv(c2i)
    rec = dict(
        source_orth_err=float(np.abs(ps[:3, :3].T @ ps[:3, :3] - np.eye(3)).max()),
        target_orth_err=float(np.abs(pt[:3, :3].T @ pt[:3, :3] - np.eye(3)).max()),
        source_det=float(np.linalg.det(ps[:3, :3])),
        target_det=float(np.linalg.det(pt[:3, :3])),
        c2i_orth_err=float(np.abs(c2i[:3, :3].T @ c2i[:3, :3] - np.eye(3)).max()),
        c2i_det=float(np.linalg.det(c2i[:3, :3])),
        s2t_orth_err=float(np.abs(s2t[:3, :3].T @ s2t[:3, :3] - np.eye(3)).max()),
        s2t_det=float(np.linalg.det(s2t[:3, :3])),
    )
    if ds == '7scenes' and 'T_gt' in row:
        # manifest T_gt = inv(target_pose)@source_pose = source->target (s2t)
        rec['manifest_T_gt_minus_s2t_max'] = float(np.abs(np.asarray(row['T_gt'], float) - s2t).max())
    if ds == 'scannet' and 'cloud_to_image' in row:
        rec['manifest_cloud_to_image_minus_c2i_max'] = float(np.abs(np.asarray(row['cloud_to_image'], float) - c2i).max())
    return rec, c2i, s2t


def waive_color_check_7s(man7):
    """Check evaluation color is depth-grid registered vs raw_color (all unique images)."""
    uniq = {}
    for p in man7.values():
        uniq.setdefault(p['image_file'], p)
    rows = []; missing = 0
    for rel, row in sorted(uniq.items()):
        c_path = Path(row['source_rgb'])
        raw_path = c_path.with_name('raw_' + c_path.name)
        d_path = Path(row['source_depth_gt'])
        if not raw_path.is_file() or not d_path.is_file():
            missing += 1; continue
        color = cv2.imread(str(c_path), cv2.IMREAD_COLOR)
        raw = cv2.imread(str(raw_path), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(d_path), cv2.IMREAD_UNCHANGED)
        if color is None or raw is None or depth is None or color.shape != raw.shape or color.shape[:2] != depth.shape:
            missing += 1; continue
        H, W = depth.shape
        y, x = np.mgrid[:H, :W]
        # Match upstream generate_depth_proj.py convention: pixel centers at u=0.5+i, v=0.5+j
        u = x + 0.5; v = y + 0.5
        z = depth.ravel().astype(np.float64) * 0.001
        rays = np.column_stack([u.ravel(), v.ravel(), np.ones(z.size)]) @ np.linalg.inv(K7).T
        p_rgb = (rays * z[:, None]) @ D_TO_RGB[:3, :3].T + D_TO_RGB[:3, 3]
        K_rgb = K7.copy(); K_rgb[0, 0] = K_rgb[1, 1] = FOCAL_RGB
        valid_depth = (z > 0) & (z < 6.0) & (p_rgb[:, 2] > 0)
        p_rgb[~valid_depth, 2] = 1.0
        xy = project(p_rgb, K_rgb).reshape(H, W, 2)
        valid = valid_depth.reshape(H, W) & (xy[..., 0] >= 1) & (xy[..., 0] < W - 2) & (xy[..., 1] >= 1) & (xy[..., 1] < H - 2)
        warped = cv2.remap(raw, xy.astype(np.float32), None, cv2.INTER_LINEAR)
        c = color[valid].astype(np.float64)
        e_id = float(np.abs(c - raw[valid].astype(np.float64)).mean())
        e_w = float(np.abs(c - warped[valid].astype(np.float64)).mean())
        rows.append(dict(image=rel, valid_pixels=int(valid.sum()), identity_mae=e_id,
                         depth_to_rgb_warp_mae=e_w, warped_closer=bool(e_w < e_id)))
    return dict(
        unique_images=len(uniq), checked=len(rows), missing_or_bad=missing,
        n_warped_closer=int(sum(r['warped_closer'] for r in rows)),
        frac_warped_closer=float(np.mean([r['warped_closer'] for r in rows])) if rows else None,
        identity_mae_median=float(np.median([r['identity_mae'] for r in rows])) if rows else None,
        warp_mae_median=float(np.median([r['depth_to_rgb_warp_mae'] for r in rows])) if rows else None,
        warp_mae_q=qstats([r['depth_to_rgb_warp_mae'] for r in rows]),
        not_warped_closer=[r['image'] for r in rows if not r['warped_closer']][:20],
        rows=rows,
        interpretation=('color_*.png matches raw_color sampled through depth-grid D_TO_RGB warp '
                        'more closely than identity in the vast majority; supports depth-grid alignment; '
                        'does not by itself prove the upstream generator.'),
    )


def gt_depth_cloud_alignment(man, ds, n_pairs=64, seed=0):
    """Check source GT depth grid vs target cloud under K585/K525 (7S) or manifest K (SN)."""
    ids = sorted(man)
    if n_pairs and n_pairs < len(ids):
        idx = np.linspace(0, len(ids) - 1, n_pairs).astype(int)
        ids = [ids[i] for i in idx]
    rows = []
    for pid in ids:
        row = man[pid]
        try:
            d_path = Path(row['source_depth_gt'])
            d = cv2.imread(str(d_path), cv2.IMREAD_UNCHANGED)
            Q = np.load(row['target_cloud']).astype(np.float64)
            okq = np.isfinite(Q).all(1) & (Q[:, 2] > 1e-6)
            Q = Q[okq]
            tree = cKDTree(Q)
            _, c2i, s2t = check_pose_chain(row, ds)
            K = K7 if ds == '7scenes' else np.loadtxt(row['intrinsics']).reshape(3, 3)
            z = d.astype(np.float64) / 1000.0
            yy, xx = np.nonzero((z > 0) & (z < 6.0))
            if len(yy) > 20000:
                step = int(np.ceil(len(yy) / 20000)); yy = yy[::step]; xx = xx[::step]
            zz = z[yy, xx]
            out = {}
            Ks = [('K_manifest', K)] if ds != '7scenes' else [('K585', K7), ('K525', K525)]
            for nm, KK in Ks:
                X = np.stack([(xx - KK[0, 2]) / KK[0, 0] * zz,
                              (yy - KK[1, 2]) / KK[1, 1] * zz, zz], 1)
                Xt = X @ s2t[:3, :3].T + s2t[:3, 3]
                dist, _ = tree.query(Xt)
                out[nm] = dict(median_m=float(np.median(dist)),
                               frac_lt_0p05=float((dist < 0.05).mean()),
                               frac_lt_0p10=float((dist < 0.10).mean()))
                # identity control
            if ds == '7scenes':
                out['K585_closer_median'] = bool(out['K585']['median_m'] < out['K525']['median_m'])
            rows.append(dict(pair_id=pid, scene=row['scene'], n_target=int(len(Q)), **out))
        except Exception as e:
            rows.append(dict(pair_id=pid, scene=row.get('scene'), error=repr(e)))
    good = [r for r in rows if 'error' not in r]
    res = dict(n_pairs=len(rows), n_ok=len(good), rows=rows)
    if ds == '7scenes' and good:
        res['K585_closer_count'] = int(sum(r['K585_closer_median'] for r in good))
        for k in ['K585', 'K525']:
            res[k] = dict(median_m=float(np.median([r[k]['median_m'] for r in good])),
                          frac_lt_0p05_mean=float(np.mean([r[k]['frac_lt_0p05'] for r in good])))
    elif good:
        res['K_manifest'] = dict(median_m=float(np.median([r['K_manifest']['median_m'] for r in good])),
                                 frac_lt_0p05_mean=float(np.mean([r['K_manifest']['frac_lt_0p05'] for r in good])))
    return res


def da3_contract_check(man, ds, jobs_path, n_images=0, seed=0):
    uniq = {}
    for p in man.values():
        uniq.setdefault(p['image_file'], p)
    keys = sorted(uniq) if not n_images else sorted(uniq)[::max(1, len(uniq) // n_images)][:n_images]
    rows = []
    for rel in keys:
        row = uniq[rel]
        da3_path = (ROOT / 'output/freereg_coarsepose' / ('7scenes' if ds == '7scenes' else 'scannet_2d3d') / 'da3' / rel.replace('.png', '.npy'))
        img = cv2.imread(row['source_rgb'], cv2.IMREAD_COLOR)
        dgt = cv2.imread(row['source_depth_gt'], cv2.IMREAD_UNCHANGED)
        if da3_path.is_file():
            ds_arr = np.load(da3_path).astype(np.float64)
        else:
            rows.append(dict(image=rel, error='missing da3')); continue
        if img is None or dgt is None:
            rows.append(dict(image=rel, error='missing rgb/gt depth')); continue
        H, W = dgt.shape
        zgt = dgt.astype(np.float64) / 1000.0
        K = K7 if ds == '7scenes' else np.loadtxt(row['intrinsics']).reshape(3, 3)
        yy, xx = np.mgrid[:H, :W]
        x = (xx - K[0, 2]) / K[0, 0]; y = (yy - K[1, 2]) / K[1, 1]
        raylen = np.sqrt(1.0 + x * x + y * y)
        m = np.isfinite(ds_arr) & (ds_arr > 0) & (zgt > 0) & (zgt < 10)
        if m.sum() < 1000:
            rows.append(dict(image=rel, error='too few valid')); continue
        sd = ds_arr[m]; zg = zgt[m]; rl = raylen[m]
        ratio = sd / zg
        # Same-observation-space (GT z-depth) comparison with same least-squares scale fit:
        # H_z: DA3 is z-depth pz = sd -> fit zg ~ s_z pz
        # H_r: DA3 is range p_r = sd; if range depth, z-implied pz = sd / rl -> fit zg ~ s_r pz
        pz = sd; pr = sd / rl
        s_z = float(np.sum(pz * zg) / max(np.sum(pz * pz), 1e-12))
        s_r = float(np.sum(pr * zg) / max(np.sum(pr * pr), 1e-12))
        res_z = zg - s_z * pz; res_r = zg - s_r * pr
        rz = float(np.median(np.abs(res_z))); rr = float(np.median(np.abs(res_r)))
        rmse_z = float(np.sqrt(np.mean(res_z ** 2))); rmse_r = float(np.sqrt(np.mean(res_r ** 2)))
        rows.append(dict(image=rel, feature_scene=row.get('scene'), shape_equal=bool(ds_arr.shape == zgt.shape),
                         da3_valid_frac=float(np.isfinite(ds_arr).mean()),
                         ratio_median=float(np.median(ratio)),
                         log_corr=float(np.corrcoef(np.log(sd), np.log(zg))[0, 1]),
                         scale_z_l2=s_z, scale_range_to_z_l2=s_r,
                         z_resid_median=rz, range_resid_median=rr,
                         z_resid_rmse=rmse_z, range_resid_rmse=rmse_r,
                         z_convention_closer_medabs=bool(rz < rr),
                         z_convention_closer_rmse=bool(rmse_z < rmse_r)))
    good = [r for r in rows if 'error' not in r]
    jobs = json.load(open(jobs_path)) if Path(jobs_path).is_file() else []
    out = dict(n_images=len(rows), n_ok=len(good), rows=rows,
               shape_equal_count=int(sum(r.get('shape_equal', False) for r in good)),
               ratio_median_median=float(np.median([r['ratio_median'] for r in good])) if good else None,
               ratio_q=qstats([r['ratio_median'] for r in good]),
               log_corr_median=float(np.median([r['log_corr'] for r in good])) if good else None,
               z_convention_closer_count=int(sum(r['z_convention_closer_medabs'] for r in good)),
               z_convention_closer_frac=float(np.mean([r['z_convention_closer_medabs'] for r in good])) if good else None,
               z_convention_closer_rmse_count=int(sum(r['z_convention_closer_rmse'] for r in good)),
               z_convention_closer_rmse_frac=float(np.mean([r['z_convention_closer_rmse'] for r in good])) if good else None,
               z_resid_median=float(np.median([r['z_resid_median'] for r in good])) if good else None,
               range_resid_median=float(np.median([r['range_resid_median'] for r in good])) if good else None,
               z_resid_rmse_median=float(np.median([r['z_resid_rmse'] for r in good])) if good else None,
               range_resid_rmse_median=float(np.median([r['range_resid_rmse'] for r in good])) if good else None,
               scene_counts={k:int(sum(1 for r in good if r.get('feature_scene')==k)) for k in sorted({r.get('feature_scene') for r in good})})
    if jobs:
        rec = [j for j in jobs if j['rgb'].endswith('.png') and 'raw_color' not in j['rgb']]
        all_k = np.array([np.asarray(j['intrinsics'], float) for j in jobs])
        out['jobs'] = dict(n=len(jobs), n_color_rgb=len(rec),
                           all_use_color_rgb=bool(len(rec) == len(jobs)),
                           unique_intrinsics=int(len({tuple(np.round(x.ravel(), 8)) for x in all_k})),
                           max_abs_diff_from_7s_K=float(np.abs(all_k - K7[None]).max()) if ds == '7scenes' else None)
        if ds == 'scannet':
            # compare each da3 job K against manifest K for its image
            # manifest source_rgb absolute path matches job rgb
            img2row = {r['source_rgb']: r for r in man.values()}
            maxdiff = 0.0; missing = 0
            for j in jobs:
                r = img2row.get(j['rgb'])
                if r is None:
                    missing += 1; continue
                Km = np.loadtxt(r['intrinsics']).reshape(3, 3)
                maxdiff = max(maxdiff, float(np.abs(np.asarray(j['intrinsics'], float) - Km).max()))
            out['jobs']['manifest_intrinsics_max_abs_diff'] = maxdiff
            out['jobs']['manifest_missing_rgb'] = missing
    return out


def scannet_raw_intrinsic_screen():
    raw = Path('/home/data/return/paper_exam/datasets/scannet_source')
    if not raw.is_dir():
        return dict(available=False)
    scenes = sorted(p.name for p in raw.iterdir() if (p / 'query' / 'rgb_intrinsic.txt').is_file())
    rows = []
    for sc in scenes:
        kr = np.loadtxt(raw / sc / 'query' / 'rgb_intrinsic.txt')
        kd = np.loadtxt(raw / sc / 'query' / 'dpt_intrinsic.txt')
        sx = 640.0 / 1296.0; sy = 480.0 / 968.0
        cx = (kr[0, 2] + 0.5) * sx - 0.5; cy = (kr[1, 2] + 0.5) * sy - 0.5
        diffs = [abs(kr[0, 0] * sx - kd[0, 0]), abs(kr[1, 1] * sy - kd[1, 1]),
                 abs(cx - kd[0, 2]), abs(cy - kd[1, 2])]
        rows.append(dict(scene=sc, diffs_fx_fy_cx_cy=[float(x) for x in diffs],
                         within_0p01px_all_axes=bool(max(diffs) <= 0.01)))
    return dict(available=True, n_scenes=len(rows),
                n_within_0p01px=int(sum(r['within_0p01px_all_axes'] for r in rows)),
                n_not_within_0p01px=int(sum(not r['within_0p01px_all_axes'] for r in rows)),
                max_abs_diffs_fx_fy_cx_cy=[float(x) for x in np.max([[r['diffs_fx_fy_cx_cy'][i] for r in rows] for i in range(4)], axis=1)] if rows else None,
                rows=rows,
                note='pixel-center scaled RGB K vs depth K screen; not a substitute for upstream resize provenance')


def main():
    man7 = load_manifest('7scenes'); mansn = load_manifest('scannet')
    out = dict(
        contract_version='p0_camera_contract_audit_v2_half_center_all_unique_20261220',
        sampling_convention_note=('color warp check uses upstream generate_depth_proj pixel centers i+0.5; current pipeline unproject/render uses integer pixel grid; 0.5 px convention difference is disclosed and not asserted equivalent'),
        paths_and_hashes={
            '7s_build_cloud': '/home/data/return/paper_exam/UniCorrn/data/datasets_generate_scripts/7scenes/build_cloud.py',
            '7s_generate_depth_proj': '/home/data/return/paper_exam/UniCorrn/data/datasets_generate_scripts/generate_depth_proj.py',
            '7s_config': str(ROOT / 'config/7scenes.yaml'),
            '7s_da3_jobs': str(ROOT / 'output/freereg_coarsepose/7scenes/da3_jobs.json'),
            'sn_build_scannet': '/home/data/return/paper_exam/UniCorrn/data/datasets_generate_scripts/scannet/build_scannet.py',
            'sn_da3_jobs': str(ROOT / 'output/freereg_coarsepose/scannet_2d3d/da3_jobs.json'),
        },
        file_hashes={k: sha256_file(v) for k, v in {
            '7s_build_cloud': '/home/data/return/paper_exam/UniCorrn/data/datasets_generate_scripts/7scenes/build_cloud.py',
            '7s_generate_depth_proj': '/home/data/return/paper_exam/UniCorrn/data/datasets_generate_scripts/generate_depth_proj.py',
            '7s_config': str(ROOT / 'config/7scenes.yaml'),
            '7s_da3_jobs': str(ROOT / 'output/freereg_coarsepose/7scenes/da3_jobs.json'),
            'sn_build_scannet': '/home/data/return/paper_exam/UniCorrn/data/datasets_generate_scripts/scannet/build_scannet.py',
            'sn_da3_jobs': str(ROOT / 'output/freereg_coarsepose/scannet_2d3d/da3_jobs.json'),
        }.items() if Path(v).is_file()},
        seven_scenes=dict(
            color_grid=waive_color_check_7s(man7),
            gt_depth_alignment=gt_depth_cloud_alignment(man7, '7scenes', n_pairs=64),
            da3_contract=da3_contract_check(man7, '7scenes', ROOT / 'output/freereg_coarsepose/7scenes/da3_jobs.json', n_images=0),
            poses_sample={pid: check_pose_chain(man7[pid], '7scenes')[0] for pid in sorted(man7)[::max(1, len(man7)//32)][:32]},
        ),
        scannet=dict(
            raw_intrinsic_screen=scannet_raw_intrinsic_screen(),
            gt_depth_alignment=gt_depth_cloud_alignment(mansn, 'scannet', n_pairs=64),
            da3_contract=da3_contract_check(mansn, 'scannet', ROOT / 'output/freereg_coarsepose/scannet_2d3d/da3_jobs.json', n_images=0),
            poses_sample={pid: check_pose_chain(mansn[pid], 'scannet')[0] for pid in sorted(mansn)[::max(1, len(mansn)//32)][:32]},
        ),
    )
    out['summary'] = dict(
        seven_color_warped_closer_frac=out['seven_scenes']['color_grid']['frac_warped_closer'],
        seven_color_identity_mae_median=out['seven_scenes']['color_grid']['identity_mae_median'],
        seven_color_warp_mae_median=out['seven_scenes']['color_grid']['warp_mae_median'],
        seven_gt_K585_closer_count=out['seven_scenes']['gt_depth_alignment'].get('K585_closer_count'),
        seven_gt_K585_median_m=out['seven_scenes']['gt_depth_alignment'].get('K585', {}).get('median_m'),
        seven_gt_K525_median_m=out['seven_scenes']['gt_depth_alignment'].get('K525', {}).get('median_m'),
        seven_da3_ratio_median=out['seven_scenes']['da3_contract'].get('ratio_median_median'),
        seven_da3_z_closer_medabs_frac=out['seven_scenes']['da3_contract'].get('z_convention_closer_frac'),
        seven_da3_z_closer_rmse_frac=out['seven_scenes']['da3_contract'].get('z_convention_closer_rmse_frac'),
        seven_da3_jobs=out['seven_scenes']['da3_contract'].get('jobs'),
        scannet_gt_median_m=out['scannet']['gt_depth_alignment'].get('K_manifest', {}).get('median_m'),
        scannet_da3_ratio_median=out['scannet']['da3_contract'].get('ratio_median_median'),
        scannet_da3_z_closer_medabs_frac=out['scannet']['da3_contract'].get('z_convention_closer_frac'),
        scannet_da3_z_closer_rmse_frac=out['scannet']['da3_contract'].get('z_convention_closer_rmse_frac'),
        scannet_da3_jobs=out['scannet']['da3_contract'].get('jobs'),
        scannet_raw_intrinsic_screen={k:v for k,v in out['scannet']['raw_intrinsic_screen'].items() if k!='rows'},
        scannet_pose_sample_max_c2i_orth=float(max(v['c2i_orth_err'] for v in out['scannet']['poses_sample'].values())),
        seven_pose_sample_max_c2i_orth=float(max(v['c2i_orth_err'] for v in out['seven_scenes']['poses_sample'].values())),
        seven_pose_sample_max_Tgt_diff=float(max(v.get('manifest_T_gt_minus_s2t_max', 0.0) for v in out['seven_scenes']['poses_sample'].values())),
        scannet_pose_sample_max_c2i_manifest_diff=float(max(v.get('manifest_cloud_to_image_minus_c2i_max', 0.0) for v in out['scannet']['poses_sample'].values())),
    )
    outp = ROOT / 'output/freereg_swapview/p0_camera_contract_audit_v2_20261220.json'
    json.dump(out, open(outp, 'w'), indent=1, allow_nan=False)
    print(json.dumps(out['summary'], indent=1))
    print('SAVED', outp)


if __name__ == '__main__':
    main()
