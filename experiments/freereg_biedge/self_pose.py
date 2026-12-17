"""Self-built training-free pose/scale proposal from our own structure edges.

No FreeReg features/checkpoints/cached correspondences/A-arm pose are used.
Pipeline:
  source: GPT key-edge prompts + SAM3 masks + source DA3 depth -> 3D polygon
          corners (positions, incident 3D edge directions, angles, type B)
  target: our depth-image plane reconstruction edges/corners -> 3D corners
  matching: our global_scale_pose compatibility graph -> multi-peak scale
            distribution -> RANSAC triples + Umeyama similarity hypotheses.
GT is never read here.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from experiments.freereg_multiedge.common import backproject
from experiments.freereg_biedge import global_scale_pose as G

SOURCE_OBJECTS = ('table', 'chair', 'whiteboard', 'computer desk',
                  'monitor', 'water bottle')


def decompose_similarity(T: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Decompose 4x4 similarity [[sR,t],[0,1]] -> (s, R, t)."""
    T = np.asarray(T, np.float64)
    M = T[:3, :3]
    U, sv, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    s = float(np.mean(sv))
    return s, R, T[:3, 3].copy()


def transform_pts(X: np.ndarray, T: np.ndarray) -> np.ndarray:
    s, R, t = decompose_similarity(T)
    return s * (X @ R.T) + t


def inverse_transform_pts(X: np.ndarray, T: np.ndarray) -> np.ndarray:
    s, R, t = decompose_similarity(T)
    return ((X - t) / max(s, 1e-12)) @ R


def _best_masks(meta: Dict, masks: np.ndarray) -> Dict[str, Dict]:
    best = {}
    for i, d in enumerate(meta['detections']):
        k = d['prompt']
        if k not in best or d['score'] > best[k]['score']:
            best[k] = dict(score=float(d['score']), idx=i)
    return best


def source_corners_from_sam3(meta: Dict, masks: np.ndarray,
                             Ds: np.ndarray, Ks: np.ndarray,
                             object_names: Tuple[str, ...] = SOURCE_OBJECTS,
                             eps_frac: float = 0.035,
                             depth_pool: int = 5) -> List[Dict]:
    """Extract 3D polygon corners of source SAM3 masks using DA3 depth."""
    best = _best_masks(meta, masks)
    X = backproject(Ds.astype(np.float32), Ks)
    Hs, Ws = Ds.shape
    out = []
    for k in object_names:
        if k not in best:
            continue
        m = masks[best[k]['idx']].astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        eps = eps_frac * cv2.arcLength(c, True)
        ap = cv2.approxPolyDP(c, max(2.0, eps), True).reshape(-1, 2)
        if len(ap) < 3:
            continue
        pts3 = []
        for u, v in ap:
            y0, y1 = max(0, v - depth_pool), min(Hs, v + depth_pool + 1)
            x0, x1 = max(0, u - depth_pool), min(Ws, u + depth_pool + 1)
            subx = X[y0:y1, x0:x1]
            subm = m[y0:y1, x0:x1] > 0
            p = np.median(subx[subm], axis=0) if subm.any() else X[v, u]
            pts3.append(np.asarray(p, np.float64))
        pts3 = np.stack(pts3)
        n = len(pts3)
        for j in range(n):
            p = pts3[j]
            d1 = pts3[(j - 1) % n] - p
            d2 = pts3[(j + 1) % n] - p
            n1 = float(np.linalg.norm(d1)); n2 = float(np.linalg.norm(d2))
            if n1 < 0.05 or n2 < 0.05:
                continue
            d1 /= n1; d2 /= n2
            ang = float(np.degrees(np.arccos(np.clip(abs(d1 @ d2), -1, 1))))
            out.append(dict(x=p, dirs=[d1, d2], types=['B', 'B'],
                            angles=[ang], dihedrals=[], degree=2,
                            sup=n1 + n2, source=str(k)))
    return out


def target_corners_from_result(corners: List[Dict]) -> List[Dict]:
    """Convert our depth_plane_target corner dicts to matcher corner schema."""
    out = []
    for c in corners:
        dirs = [np.asarray(d, np.float64) for d in c.get('dirs', [])]
        if len(dirs) < 2:
            continue
        out.append(dict(x=np.asarray(c['x'], np.float64), dirs=dirs,
                        types=list(c.get('types', [])),
                        angles=[float(v) for v in c.get('angles', [])],
                        dihedrals=[float(v) for v in c.get('dihedrals', [])],
                        degree=int(c.get('degree', len(dirs))),
                        sup=float(c.get('sup', 0.0))))
    return out


def estimate_pose_from_structures(source_meta: Dict, masks: np.ndarray,
                                  Ds: np.ndarray, Ks: np.ndarray,
                                  target_corners: List[Dict],
                                  topk: int = 10, max_cost: float = 0.85,
                                  lo: float = 0.1, hi: float = 5.0,
                                  iters: int = 3000, thr: float = 0.15,
                                  seed: int = 0, max_hypotheses: int = 6
                                  ) -> Dict:
    """Build source SAM3 corners and run our own scale multi-peak + global
    pose hypotheses against target structure corners."""
    CS = source_corners_from_sam3(source_meta, masks, Ds, Ks)
    CT = target_corners_from_result(target_corners)
    out = dict(n_source_corners=len(CS), n_target_corners=len(CT),
               source_corners=CS, target_corners=CT,
               peak_info=None, hypotheses=[])
    if len(CS) < 3 or len(CT) < 3:
        return out
    pk = G.scale_peaks(CS, CT, topk=topk, max_cost=max_cost, lo=lo, hi=hi)
    out['peak_info'] = pk
    hyps = G.global_hypotheses(CS, CT, peak_info=pk, topk=topk,
                               max_cost=max_cost, iters=iters, thr=thr,
                               seed=seed, max_hypotheses=max_hypotheses)
    out['hypotheses'] = hyps
    if hyps:
        h = hyps[0]
        out['T'] = np.asarray(h['T'], np.float64)
        out['s'] = float(h['s'])
        out['n_inliers'] = int(h['n'])
    return out
