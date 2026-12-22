"""Diagnostic control: project native edge points (no per-pose D1-D3 re-extraction)."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import (
    load_manifest, paths, get_K, T_gt_s2t, native_source_field, rendered_field,
    structural_points_from_depth, projection_swap_scores, render_raw_depth, edge_field)
from experiments.freereg_swapview.diag_swapview_named import SEL

def main():
    man = load_manifest('7scenes'); diag = json.load(open(ROOT/'output/freereg_coarsepose/7scenes/diag_selected_pairs_poses_20261218.json'))
    out = {}; t0 = time.time()
    for pid in SEL:
        row = man[pid]; K = get_K('7scenes', row); pp = paths('7scenes', row)
        Ds = np.load(pp['source_da3']).astype(np.float32); Q = np.load(pp['target_cloud']).astype(np.float64)
        H, W = Ds.shape; stride = 4
        X_s, w_s, E_s, feat_s = structural_points_from_depth(Ds, K, stride=stride)
        D_t, supp, sp = render_raw_depth(Q, K, H, W, radius=2)
        from scipy import ndimage as ndi
        dist = ndi.distance_transform_edt(~supp).astype(np.float32)
        conf = np.exp(-0.5 * (dist / max(3.5*sp, 1e-6)) ** 2)
        X_t, w_t, E_t, feat_t = structural_points_from_depth(D_t, K, stride=stride, conf_map=conf)
        poses = {'GT': T_gt_s2t(row), 'ours': np.asarray(diag[pid]['T_ours_img2cloud'], float),
                 'raw': np.linalg.inv(np.asarray(diag[pid]['T_raw_cloud2img'], float))}
        rec = {}
        for nm, T in poses.items():
            sc = projection_swap_scores(T, X_s, w_s, X_t, w_t, E_s, E_t, K, K, H, W, stride=stride, sigma=2.0)
            rec[nm] = sc
            print(pid[:20], nm, 'sym', round(sc['sym_cd'],4), 'src', round(sc['source']['centered_dice'],4), 'tgt', round(sc['target']['centered_dice'],4), flush=True)
        out[pid] = dict(scene=row['scene'], poses=rec)
    outp = ROOT/'output/freereg_swapview/swapview_projection_control.json'
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(meta=dict(note='dev control: project native weighted edge points; no re-extraction per pose; sigma2'),
                   results=out, wall=time.time()-t0), open(outp,'w'), indent=1)
    print('saved', outp, 'wall', round(time.time()-t0,1))
if __name__ == '__main__': main()
