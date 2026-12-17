"""Unified 7Scenes curated test (matchable, overlap>=0.5) evaluation.

Methods: FreeReg raw, FreeReg DA3+prune B, TF_GLOBAL (ours), identity reference.
Protocol:
- GT: T_gt = inv(cloud_pose) @ image_pose (source image camera -> target cloud camera)
- Pose error: utils.r_eval.compute_T_err; RR: RRE<20deg & RTE<0.5m; strict: 5deg & 0.2m.
- Invalid pose (non-SE3: last row wrong, R^T R != I, det(R) != +1, or non-finite/missing)
  is counted as failure in RR; its RRE/RTE are excluded from valid-pose means and set to
  a declared penalty (180deg, 10m) in all-pair penalty mean. Raw/valid outputs retained.
- IR_match: FreeReg gen_eval-style correspondence inlier ratio (<0.3m) on each method's
  own matches, using source GT depth at matched source pixels and the actual target cloud
  point at splat-supported target pixels. Filled-hole target pixels are excluded;
  valid_edges/total_edges reported. Only FreeReg raw / B have correspondences.
- IR_pose: unified pose-level inlier ratio for all methods: fixed <=3000 source GT depth
  pixels transformed by predicted pose; fraction whose nearest target cloud point <0.3m.
- All-pair & success-pair RRE/RTE reported; medians; identity baseline included.
"""
from __future__ import annotations
import argparse, json, pickle, sys, time, traceback, multiprocessing as mp
from pathlib import Path
import numpy as np, cv2
from scipy.spatial import cKDTree
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from utils.r_eval import compute_T_err

BASE = ROOT / 'output/freereg_coarsepose/7scenes'
K = np.array([[585.0, 0, 320.0], [0, 585.0, 240.0], [0, 0, 1.0]])
IR_THR = 0.3
PEN_RRE = 180.0
PEN_RTE = 10.0

def _torch_load(path):
    import torch
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')

def valid_se3(T):
    if T is None:
        return False, 'missing'
    try:
        T = np.asarray(T, float)
    except Exception:
        return False, 'non_array'
    if T.shape != (4, 4) or not np.isfinite(T).all():
        return False, 'shape_nonfinite'
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
        return False, 'bad_last_row'
    R = T[:3, :3]
    if np.abs(R.T @ R - np.eye(3)).max() > 1e-3:
        return False, 'non_orthogonal'
    if abs(np.linalg.det(R) - 1.0) > 1e-3:
        return False, 'det_not_plus1'
    return True, None

def proj_xyz(uv, d):
    uv = uv.astype(np.float64); d = d.astype(np.float64)
    x = (uv[:, 0] - K[0, 2]) / K[0, 0] * d
    y = (uv[:, 1] - K[1, 2]) / K[1, 1] * d
    return np.stack([x, y, d], 1)

def mk_pose(T_gt, T):
    ok, reason = valid_se3(T)
    if not ok:
        return dict(abstain=True, reason=reason, rre=None, rte=None,
                    rr=False, strict=False, rre_pen=PEN_RRE, rte_pen=PEN_RTE)
    rre, rte = map(float, compute_T_err(T_gt, np.asarray(T, float)))
    return dict(abstain=False, reason=None, rre=rre, rte=rte,
                rr=bool(rre < 20.0 and rte < 0.5),
                strict=bool(rre < 5.0 and rte < 0.2),
                rre_pen=rre, rte_pen=rte)

def ir_match(pps, s_uv, t_uv, Ds_gt, C_tgt, idxmap, T_gt):
    """Correspondence IR using actual target cloud points at splat-supported pixels."""
    if pps is None or len(pps) == 0:
        return 0.0, 0, 0, 0
    pps = np.asarray(pps, int)
    ds = Ds_gt[s_uv[:, 1], s_uv[:, 0]]
    ms = (ds > 0.01) & (ds < 10.0)
    tv = idxmap[t_uv[:, 1], t_uv[:, 0]]
    mt = tv >= 0
    good = pps[ms[pps[:, 0]] & mt[pps[:, 1]]]
    n_total = int(len(pps))
    n_valid = int(len(good))
    if n_valid == 0:
        return 0.0, 0, 0, n_total
    xs = proj_xyz(s_uv[good[:, 0]], ds[good[:, 0]])
    xs = xs @ T_gt[:3, :3].T + T_gt[:3, 3]
    xt = C_tgt[tv[good[:, 1]]]
    d = np.linalg.norm(xs - xt, axis=1)
    ins = int(np.sum(d < IR_THR))
    return float(ins / n_valid), ins, n_valid, n_total

def sample_source_points(D):
    D = D.astype(np.float64)
    ys, xs = np.where((D > 0.01) & (D < 10.0) & (np.arange(D.shape[0])[:, None] >= 5) &
                      (np.arange(D.shape[0])[:, None] < D.shape[0] - 5) &
                      (np.arange(D.shape[1])[None, :] >= 5) &
                      (np.arange(D.shape[1])[None, :] < D.shape[1] - 5))
    if len(ys) == 0:
        return np.zeros((0, 3))
    idx = np.arange(len(ys))
    if len(idx) > 3000:
        rs = np.random.RandomState(0)
        idx = np.sort(rs.choice(len(idx), 3000, replace=False))
    uv = np.stack([xs[idx], ys[idx]], 1)
    d = D[ys[idx], xs[idx]]
    return proj_xyz(uv, d)

def ir_pose(pts, tree, T):
    ok, _ = valid_se3(T)
    if not ok or len(pts) == 0:
        return 0.0
    T = np.asarray(T, float)
    P = pts @ T[:3, :3].T + T[:3, 3]
    d, _ = tree.query(P, k=1)
    return float(np.mean(d < IR_THR))

def agg(rows, key):
    rre_pen = np.array([r[key]['rre_pen'] for r in rows])
    rte_pen = np.array([r[key]['rte_pen'] for r in rows])
    rr = np.array([r[key]['rr'] for r in rows])
    st = np.array([r[key]['strict'] for r in rows])
    valid = np.array([not r[key]['abstain'] for r in rows])
    rres = np.array([r[key]['rre'] for r in rows if not r[key]['abstain']], float)
    rtes = np.array([r[key]['rte'] for r in rows if not r[key]['abstain']], float)
    succ = rr  # rr True implies valid pose
    out = dict(
        n=len(rows), n_valid_pose=int(valid.sum()), n_abstain=int((~valid).sum()),
        RR=float(rr.mean()), strict_RR=float(st.mean()), n_success=int(succ.sum()),
        RRE_mean_valid=float(rres.mean()) if len(rres) else None,
        RTE_mean_valid=float(rtes.mean()) if len(rtes) else None,
        RRE_median_valid=float(np.median(rres)) if len(rres) else None,
        RTE_median_valid=float(np.median(rtes)) if len(rtes) else None,
        RRE_mean_penalty=float(rre_pen.mean()), RTE_mean_penalty=float(rte_pen.mean()),
        success_mean_RRE=float(rres[succ[valid]].mean()) if succ[valid].any() else None,
        success_mean_RTE=float(rtes[succ[valid]].mean()) if succ[valid].any() else None,
        IR_pose=float(np.mean([r['ir_pose'][key] for r in rows])),
    )
    if any((key + '_ir_match') in r for r in rows):
        irs = np.array([r.get(key + '_ir_match', 0.0) for r in rows])
        out['IR_match'] = float(irs.mean())
        out['FMR'] = float(np.mean(irs > 0.05))
        out['IN'] = float(np.mean([r.get(key + '_inliers', 0) for r in rows]))
        out['n_valid_edges_mean'] = float(np.mean([r.get(key + '_nvalid', 0) for r in rows]))
        out['n_total_edges_mean'] = float(np.mean([r.get(key + '_ntotal', 0) for r in rows]))
    if key == 'ours':
        ts = [r['time_ours'] for r in rows if r.get('time_ours') is not None]
        if ts:
            out['time_mean_s'] = float(np.mean(ts))
            out['throughput_pairs_per_s_serial'] = float(1.0 / np.mean(ts))
    return out

def eval_scene(args):
    scene, rows, ours_by, fr_by, pps = args
    out = []
    src_cache = {}; cloud_cache = {}; idx_cache = {}
    feat_cache = {}; tgt_feat_cache = {}
    for p in rows:
        pid = p['pair_id']; T_gt = np.asarray(p['T_gt'], float)
        if p['source_depth_gt'] not in src_cache:
            Dsrc = cv2.imread(p['source_depth_gt'], -1).astype(np.float64) / 1000.0
            src_cache[p['source_depth_gt']] = (Dsrc, sample_source_points(Dsrc))
        Dsrc, pts = src_cache[p['source_depth_gt']]
        if p['target_cloud'] not in cloud_cache:
            C = np.load(p['target_cloud']).astype(np.float64)
            cloud_cache[p['target_cloud']] = (C, cKDTree(C))
        C, tree = cloud_cache[p['target_cloud']]
        idx_path = BASE / 'target_index' / p['cloud_file'].replace('.npy', '.npz')
        if str(idx_path) not in idx_cache:
            z = np.load(idx_path); idx_cache[str(idx_path)] = z['idx']
        idxmap = idx_cache[str(idx_path)]
        ours = ours_by.get(pid); fr = fr_by.get(pid)
        T_ours = None if ours is None else ours.get('T')
        T_raw = None if fr is None else fr.get('T_raw')
        T_da3 = None if fr is None else fr.get('T_da3')
        row = dict(pair_id=pid, scene=scene, overlap=p['overlap'],
                   ours=mk_pose(T_gt, T_ours),
                   raw=mk_pose(T_gt, T_raw),
                   da3_prune=mk_pose(T_gt, T_da3),
                   identity=mk_pose(T_gt, np.eye(4)),
                   ir_pose=dict(ours=ir_pose(pts, tree, T_ours),
                                raw=ir_pose(pts, tree, T_raw),
                                da3_prune=ir_pose(pts, tree, T_da3),
                                identity=ir_pose(pts, tree, np.eye(4))),
                   time_ours=None if ours is None else ours.get('time_s'),
                   raw_status=None if fr is None else fr.get('raw_status'),
                   da3_status=None if fr is None else fr.get('da3_status'))
        pp = pps.get(pid)
        if pp is not None:
            fk = p['image_file']
            if fk not in feat_cache:
                s_raw = _torch_load(BASE / 'feat_raw' / fk.replace('.png', '.feat.pth'))
                s_da3 = _torch_load(BASE / 'feat_da3' / fk.replace('.png', '.feat.pth'))
                feat_cache[fk] = (np.asarray(s_raw['rgb_kpts_uv']), np.asarray(s_da3['rgb_kpts_uv']))
            u_raw, u_da3 = feat_cache[fk]
            ck = p['cloud_file']
            if ck not in tgt_feat_cache:
                titem = _torch_load(BASE / 'feat_target' / ck.replace('.npy', '.feat.pth'))
                tgt_feat_cache[ck] = np.asarray(titem['dpt_kpts_uv'])
            tuv = tgt_feat_cache[ck]
            ir_r, in_r, nvr, ntr = ir_match(pp['pps_raw'], u_raw, tuv, Dsrc, C, idxmap, T_gt)
            ir_d, in_d, nvd, ntd = ir_match(pp['kept'], u_da3, tuv, Dsrc, C, idxmap, T_gt)
            row.update(raw_ir_match=ir_r, raw_inliers=in_r, raw_nvalid=nvr, raw_ntotal=ntr,
                       da3_prune_ir_match=ir_d, da3_prune_inliers=in_d,
                       da3_prune_nvalid=nvd, da3_prune_ntotal=ntd)
        else:
            row.update(raw_ir_match=0.0, raw_inliers=0, raw_nvalid=0, raw_ntotal=0,
                       da3_prune_ir_match=0.0, da3_prune_inliers=0, da3_prune_nvalid=0, da3_prune_ntotal=0)
        out.append(row)
    return out

def _check_ids(name, path, expected):
    d = json.load(open(path))
    recs = d.get('records', [])
    ids = [r['pair_id'] for r in recs]
    if len(ids) != len(set(ids)):
        raise ValueError(f'{name}: duplicate pair_id')
    missing = set(expected) - set(ids)
    extra = set(ids) - set(expected)
    if missing or extra:
        raise ValueError(f'{name}: missing={len(missing)} extra={len(extra)}')
    if d.get('complete') is not True:
        raise ValueError(f'{name}: complete flag is not True')
    return {r['pair_id']: r for r in recs}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default='output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json')
    ap.add_argument('--ours', default='output/freereg_coarsepose/7scenes/TF_GLOBAL.json')
    ap.add_argument('--freereg', default='output/freereg_coarsepose/7scenes/FREEREG_RAW_DA3PRUNE_poses.json')
    ap.add_argument('--pps', default='output/freereg_coarsepose/7scenes/freereg_match_pps.pkl')
    ap.add_argument('--out', default='output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50.json')
    ap.add_argument('--jobs', type=int, default=7)
    ap.add_argument('--allow-partial', action='store_true')
    a = ap.parse_args()
    man = json.load(open(ROOT / a.manifest)); pairs = man['pairs']
    expected = [p['pair_id'] for p in pairs]
    if a.allow_partial:
        ours_d = json.load(open(ROOT / a.ours)); fr_d = json.load(open(ROOT / a.freereg))
        ours = {r['pair_id']: r for r in ours_d['records']}
        fr = {r['pair_id']: r for r in fr_d['records']}
    else:
        ours = _check_ids('ours', ROOT / a.ours, expected)
        fr = _check_ids('freereg', ROOT / a.freereg, expected)
    pps = pickle.load(open(ROOT / a.pps, 'rb')) if Path(ROOT / a.pps).exists() else {}
    scenes = sorted({p['scene'] for p in pairs})
    by_scene = {s: [p for p in pairs if p['scene'] == s] for s in scenes}
    all_rows = []
    with mp.get_context('spawn').Pool(min(a.jobs, len(scenes))) as pool:
        for rows in pool.imap_unordered(eval_scene, [(s, by_scene[s], ours, fr, pps) for s in scenes]):
            all_rows.extend(rows)
    all_rows.sort(key=lambda r: r['pair_id'])
    summary = dict(
        dataset='7scenes_test_matchable_overlap50', n=len(pairs),
        overlap_source=man['overlap_source'],
        protocol=dict(
            GT='T_gt=inv(target_pose)@source_pose',
            pose_error='utils.r_eval.compute_T_err',
            RR='RRE<20 deg and RTE<0.5m', strict_RR='RRE<5 deg and RTE<0.2m',
            valid_pose_check='4x4 finite, last row 0001, R^T R=I (1e-3), det(R)=+1 (1e-3)',
            penalty='invalid/missing pose -> RR fail; penalty RRE=180deg RTE=10m in *_penalty mean',
            IR_match='gen_eval-style <0.3m on own correspondences; target point must have pre-fill splat support and uses actual cloud point',
            IR_pose='source GT depth fixed <=3000 pixels -> nearest target cloud point <0.3m (all methods)',
            note='7Scenes intrinsics K=585 approximate calibration from metadata'),
        ours=agg(all_rows, 'ours'),
        freereg_raw=agg(all_rows, 'raw'),
        freereg_da3_prune=agg(all_rows, 'da3_prune'),
        identity=agg(all_rows, 'identity'),
    )
    json.dump(dict(summary=summary, pairs=all_rows), open(ROOT / a.out, 'w'), indent=1)
    print(json.dumps(summary, indent=1))

if __name__ == '__main__': main()
