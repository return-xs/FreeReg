"""Build the FreeReg + MatchAnything fused correspondence set for one pair.

Mirrors freereg_matchanything/fuse_eval.py: FreeReg tau=0.3 pruned edges are
always kept; MatchAnything edges are confidence-filtered, mapped onto the target
depth grid, deduplicated by target pixel and capped by confidence.
"""
import cv2
import numpy as np
import torch
from PIL import Image

from experiments.freereg_geometry_fusion.pilot import RGB, DEPTH, feature_path
from experiments.freereg_scale_prune.scale_prune import prune_edges
from pipeline.gen_match import pipeline_match


def backproject(uv, z, K):
    return np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * z,
                     (uv[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)


def unique_by_target_pixels(tu, conf, cap):
    keys = np.round(tu).astype(np.int64)
    order = np.argsort(-conf)
    seen, keep = set(), []
    for i in order:
        k = (int(keys[i, 0]), int(keys[i, 1]))
        if k in seen:
            continue
        seen.add(k)
        keep.append(i)
        if len(keep) >= cap:
            break
    return np.asarray(keep, dtype=np.int64)


def build_fused(cfg, stage, pair, idx, matches, dataset, cap=500, conf_th=0.05,
                geometry='measured', extra_tau=None):
    s, t = (torch.load(feature_path(stage, None, pair, f), map_location='cpu')
            for f in (pair.query, pair.target))
    for item, frame in ((s, pair.query), (t, pair.target)):
        item['to_fn'] = str(feature_path(stage, None, pair, frame))
    pm = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    sf, tf = pm.feature_pca_and_aggregate(s, t, pair.query, pair.target)
    fused = [pm.feature_merge_on_kpts(sf, s, 'rgb'),
             pm.feature_merge_on_kpts(tf, t, 'dpt')]
    pps = pm.feature_match(s, t, *fused)
    kept, _, _ = prune_edges(pps, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'], tau=0.3, seed=2929)
    su = np.asarray(s['rgb_kpts_uv'])[kept[:, 0]].astype(np.float64)
    tu = np.asarray(t['dpt_kpts_uv'])[kept[:, 1]].astype(np.float64)
    tx = np.asarray(t['dpt_kpts_xyz'])[kept[:, 1]].astype(np.float64)
    extra = {}
    if extra_tau:
        k2, _, _ = prune_edges(pps, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                               tau=float(extra_tau), seed=2929)
        extra = dict(su02=np.asarray(s['rgb_kpts_uv'])[k2[:, 0]].astype(np.float64),
                     tu02=np.asarray(t['dpt_kpts_uv'])[k2[:, 1]].astype(np.float64),
                     tx02=np.asarray(t['dpt_kpts_xyz'])[k2[:, 1]].astype(np.float64))

    z = np.load(matches / f'{dataset}-{idx:02d}.npz')
    uv0, uv1, conf = z['uv0'].astype(np.float64), z['uv1'].astype(np.float64), z['conf']
    if geometry == 'da3':
        d = np.load(t['zoe_fn']).astype(np.float64)
        Wt, Ht = cfg.meta.dpt_size
        if d.shape[:2] != (Ht, Wt):
            d = cv2.resize(d, (Wt, Ht), interpolation=cv2.INTER_LINEAR)
    else:
        d = np.array(Image.open(t['dpt_fn'])).astype(np.float64) / cfg.meta.dpt_scale
        Ht, Wt = d.shape[:2]
    m = conf >= conf_th
    u0, u1, cc = uv0[m], uv1[m], conf[m]
    i1 = np.round(u1).astype(int)
    ok = ((i1[:, 0] >= 0) & (i1[:, 0] < Wt) & (i1[:, 1] >= 0) & (i1[:, 1] < Ht))
    u0, u1, cc, i1 = u0[ok], u1[ok], cc[ok], i1[ok]
    zz = d[i1[:, 1], i1[:, 0]]
    good = zz > 0.05
    u0, u1, cc, zz = u0[good], u1[good], cc[good], zz[good]
    sel = unique_by_target_pixels(u1, cc, cap)
    u0, u1, zz, cc = u0[sel], u1[sel], zz[sel], cc[sel]
    Kt = np.asarray(cfg.meta.dpt_intrinsic, np.float64)
    Xma = backproject(u1, zz, Kt)
    U = np.vstack([su, u0])
    TU = np.vstack([tu, u1])
    X = np.vstack([tx, Xma])
    out = dict(s=s, t=t, su=su, tu=tu, tx=tx, u0=u0, u1=u1, Xma=Xma, conf=cc,
               U=U, TU=TU, X=X, n_fr=len(su), n_ma=len(u0))
    out.update(extra)
    return out
