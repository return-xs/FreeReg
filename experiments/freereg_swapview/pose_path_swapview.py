"""Dev diagnostic: swap-view score along ours->GT pose path (basin/direction check)."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import (
    load_manifest, paths, get_K, T_gt_s2t, source_cloud_from_depth,
    native_source_field, rendered_field, edge_score_pair, swapview_scores)
from experiments.freereg_swapview.diag_swapview_named import SEL

def interp_T(T0, T1, a):
    if a <= 0.0:
        return T0.copy()
    if a >= 1.0:
        return T1.copy()
    R0 = T0[:3, :3]; t0 = T0[:3, 3]; t1 = T1[:3, 3]
    Rrel = Rot.from_matrix(R0.T @ T1[:3, :3]).as_rotvec()
    R = R0 @ Rot.from_rotvec(a * Rrel).as_matrix()
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = (1 - a) * t0 + a * t1
    return T

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default='named')
    ap.add_argument('--out', default='output/freereg_swapview/swapview_pose_path.json')
    ap.add_argument('--stride', type=int, default=4); ap.add_argument('--radius', type=int, default=2)
    ap.add_argument('--sigma', type=float, default=2.0)
    a = ap.parse_args()
    man = load_manifest('7scenes')
    diag = json.load(open(ROOT / 'output/freereg_coarsepose/7scenes/diag_selected_pairs_poses_20261218.json'))
    ids = SEL if a.pairs == 'named' else [x.strip() for x in a.pairs.split(',') if x.strip()]
    out = {}; t0all = time.time()
    for pid in ids:
        row = man[pid]; K = get_K('7scenes', row); pp = paths('7scenes', row)
        Ds = np.load(pp['source_da3']).astype(np.float32); Q = np.load(pp['target_cloud']).astype(np.float64)
        H, W = Ds.shape; P = source_cloud_from_depth(Ds, K, stride=1)
        E_s, info_s = native_source_field(Ds, K, stride=a.stride)
        E_t, info_t = rendered_field(Q, K, H, W, stride=a.stride, radius=a.radius)
        T_ours = np.asarray(diag[pid]['T_ours_img2cloud'], float); T_gt = T_gt_s2t(row)
        rec = []
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            T = interp_T(T_ours, T_gt, frac)
            sc = swapview_scores(T, P, Q, E_s, info_s, E_t, info_t, K, K, H, W,
                                 stride=a.stride, radius=a.radius, sigma=a.sigma, seed=0)
            rec.append(dict(frac=frac, sym_cd=sc['sym_cd'], src=sc['source']['centered_dice'],
                            tgt=sc['target']['centered_dice'], sup=sc['support_cd'],
                            shuffle=sc['spatial_shuffle_cd'], T=T.tolist()))
            print(pid[:20], 'frac', frac, 'sym', round(sc['sym_cd'], 4), 'src', round(sc['source']['centered_dice'], 4),
                  'tgt', round(sc['target']['centered_dice'], 4), flush=True)
        out[pid] = dict(scene=row['scene'], path=rec)
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(meta=dict(sigma=a.sigma, stride=a.stride, radius=a.radius,
                             note='dev diagnostic; ours->GT geodesic path, GT only diagnostic'),
                   results=out, wall=time.time() - t0all), open(outp, 'w'), indent=1)
    print('saved', outp, 'wall', round(time.time() - t0all, 1))
if __name__ == '__main__': main()
