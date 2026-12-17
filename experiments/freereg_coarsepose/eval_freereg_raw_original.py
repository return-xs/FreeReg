"""Evaluate cached original FreeReg raw architecture on original ScanNet pairs
(overlap.txt >= 0.5), using the repo's cached tale_features matches.

Mirrors pipeline/gen_eval.py protocol:
  IR = fraction matched correspondences with GT 3D error < 0.3m
  IN = mean number true correspondences
  FMR = fraction pairs with IR > 0.05
  RR = fraction pairs with RRE < 20 deg and RTE < 0.5m
"""
from __future__ import annotations
import glob, json, os, sys
from pathlib import Path
from collections import defaultdict
import multiprocessing as mp
import numpy as np
import torch
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from utils.r_eval import compute_T_err


def transform_points(pts, transform):
    return pts @ transform[:3, :3].T + transform[:3, 3]


def proj_2to3(uv, depth, intrinsic, depth_unit=1):
    uv_h = np.concatenate([uv, np.ones((len(uv), 1))], 1) * depth[:, None] / depth_unit
    cam = (np.linalg.inv(intrinsic) @ uv_h.T).T
    return cam[:, :3]


RGB_K = np.array([[1163.45,0,635.626],[0,1164.79,481.600],[0,0,1]], float)
DPT_K = np.array([[574.541,0,322.522],[0,577.584,238.559],[0,0,1]], float)
IR_THR = 0.3
RR_R = 20.0
RR_T = 0.5


def _eval_mask(ftype, item):
    if ftype in ['rgb']:
        uv = np.asarray(item['rgb_kpts_uv'])
        gtd = np.asarray(item['rgb_gtd'])
        K = RGB_K
    else:
        uv = np.asarray(item['dpt_kpts_uv'])
        gtd = np.asarray(item['dpt_gtd'])
        K = DPT_K
    uv_i = uv.astype(int)
    d = gtd[uv_i[:, 1], uv_i[:, 0]]
    xyz = proj_2to3(uv, d, K, depth_unit=1)
    mask = (d > 0.01) & (d < 15)
    return xyz, mask


def eval_scene(scene):
    base = ROOT / 'data/scannet' / scene / 'query'
    arr = np.loadtxt(base / 'overlap.txt')
    if arr.ndim == 1: arr = arr[None, :]
    pairs = [(int(round(float(z[0]))), int(round(float(z[1]))), float(z[2]))
             for z in arr if float(z[2]) >= 0.5]
    feat_cache = {}
    rows = []
    for i, j, ov in pairs:
        mp_path = ROOT / 'tale_features' / scene / 'match' / f'{i}-{j}.trans.npz'
        if not mp_path.exists():
            rows.append(dict(pair_id=f'{scene}:{i}->{j}', scene=scene, overlap=ov, missing=True))
            continue
        d = np.load(mp_path, allow_pickle=True)
        gt = np.asarray(d['gt'], float)
        Tpre = np.asarray(d['Tpre'], float)
        re, te = compute_T_err(gt, Tpre)
        rr = bool(re < RR_R and te < RR_T)
        try:
            if i not in feat_cache:
                feat_cache[i] = torch.load(ROOT / 'tale_features' / scene / 'feat' / f'{i}.feat.pth',
                                           map_location='cpu', weights_only=False)
            if j not in feat_cache:
                feat_cache[j] = torch.load(ROOT / 'tale_features' / scene / 'feat' / f'{j}.feat.pth',
                                           map_location='cpu', weights_only=False)
            sitem = feat_cache[i]; titem = feat_cache[j]
            pps = np.asarray(d['pps'], int)
            st = str(d['source_type']); tt = str(d['target_type'])
            gts, smask = _eval_mask(st, sitem)
            gtt, tmask = _eval_mask(tt, titem)
            if len(pps):
                sm = smask[pps[:, 0]]; tm = tmask[pps[:, 1]]
                good = pps[sm & tm]
            else:
                good = pps.reshape(0, 2)
            if len(good):
                ird = np.linalg.norm(transform_points(gts[good[:, 0]], gt) - gtt[good[:, 1]], axis=1)
                ins = int(np.sum(ird < IR_THR)); ir = float(np.mean(ird < IR_THR))
            else:
                ins = 0; ir = 0.0
        except Exception as e:
            ir = 0.0; ins = 0
        rows.append(dict(pair_id=f'{scene}:{i}->{j}', scene=scene, overlap=ov, missing=False,
                         rre=float(re), rte=float(te), rr=rr, ir=ir, inliers=ins))
    # free feature cache memory
    feat_cache.clear()
    return rows


def main():
    scenes = sorted(os.path.basename(x) for x in glob.glob(str(ROOT / 'data/scannet/scene*')))
    all_rows = []
    with mp.get_context('spawn').Pool(8) as pool:
        for rows in pool.imap_unordered(eval_scene, scenes):
            all_rows.extend(rows)
            print('done scene', len(rows), 'total', len(all_rows), flush=True)
    all_rows.sort(key=lambda r: r['pair_id'])
    n = len(all_rows)
    rr = np.mean([r.get('rr', False) for r in all_rows])
    rres = [r['rre'] for r in all_rows if 'rre' in r]
    rtes = [r['rte'] for r in all_rows if 'rte' in r]
    irs = [r.get('ir', 0.0) for r in all_rows]
    ins = [r.get('inliers', 0) for r in all_rows]
    fmrs = [1.0 if r.get('ir', 0.0) > 0.05 else 0.0 for r in all_rows]
    met = dict(n=n, n_missing=sum(r.get('missing', False) for r in all_rows),
               RR=float(rr), RRE_mean=float(np.mean(rres)) if rres else None,
               RTE_mean=float(np.mean(rtes)) if rtes else None,
               IR=float(np.mean(irs)), IN=float(np.mean(ins)),
               FMR=float(np.mean(fmrs)),
               success_mean_RRE=float(np.mean([r['rre'] for r in all_rows if r.get('rr')])) if any(r.get('rr') for r in all_rows) else None,
               success_mean_RTE=float(np.mean([r['rte'] for r in all_rows if r.get('rr')])) if any(r.get('rr') for r in all_rows) else None,
               note='cached original FreeReg raw architecture outputs (tale_features), original config intrinsics')
    out = ROOT / 'output/freereg_coarsepose/thresholdfree/scannet_original_FREEREG_RAW_metrics.json'
    json.dump(dict(metrics=met, pairs=all_rows), open(out, 'w'), indent=1)
    print(json.dumps(met, indent=1))

if __name__ == '__main__':
    main()
