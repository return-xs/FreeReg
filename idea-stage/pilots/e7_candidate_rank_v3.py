"""E7 v3: candidate ranking with the v3 edge sets.

Image edges = object instances only (no scene edges); cloud edges = normal
creases (bins appear).  Everything else (candidates, score) is identical to
e7_candidate_rank.py so the result is directly comparable.
"""
import json
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, 'idea-stage/pilots')
import cn_crossmodal_pilot as P  # noqa: E402
from e5_artifacts import side_contrast_pair  # noqa: E402


def score_candidate(cloud, edge_pts, K, T, da3, da3_valid, e_img, ep_tree, H, W):
    Y = edge_pts @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if ok.sum() < 20:
        return None
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    # occlusion: a crease point behind the candidate's rendered surface is not
    # visible and must not enter the support denominator
    dr_raw = P.render_depth(cloud, K, T, H, W, splat=2)
    vis = ~(np.isfinite(dr_raw[vi, ui]) & (z > dr_raw[vi, ui] + 0.05))
    valid = ok & vis & da3_valid[vi, ui]
    if valid.sum() < 20:
        return None
    d, _ = ep_tree.query(np.stack([u[valid], v[valid]], 1), k=1)
    support = float(np.mean(d <= 5))
    # two-sided contrast on the cloud render and on the DA3 depth, sampled on
    # the SAME sides (fixed by the render's gradient direction)
    mask = (~np.isfinite(dr_raw)).astype(np.uint8) * 255
    d8 = np.where(np.isfinite(dr_raw), dr_raw, 0).astype(np.float32)
    din = cv2.inpaint(d8, mask, 3, cv2.INPAINT_NS)
    a_c, b_c, a_i, b_i = side_contrast_pair(din, da3, vi[valid], ui[valid])
    lc = np.log(np.maximum(a_c, 1e-6) / np.maximum(b_c, 1e-6))
    li = np.log(np.maximum(a_i, 1e-6) / np.maximum(b_i, 1e-6))
    strong = (np.abs(lc) > np.log(1.15)) & (np.abs(li) > np.log(1.15))
    contra = float(np.mean(np.sign(lc[strong]) != np.sign(li[strong]))) \
        if strong.sum() > 10 else 0.0
    return support, contra, support - 0.5 * contra


def main():
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    rows = []
    for pi, p in enumerate(pairs):
        d = np.load(f'idea-stage/pilots/e5v3/{pi}.npz', allow_pickle=True)
        cloud = d['cloud']; K = d['K']; T = d['T']
        edge_pts = cloud[d['cloud_edge']]
        H, W = d['image'].shape[:2]
        e_img = d['edge_img']
        da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy')
        da3_valid = np.isfinite(da3) & (da3 > 0.1)
        ep = np.stack(np.nonzero(e_img)[::-1], 1)
        tree = cKDTree(ep)
        up = P.gravity(cloud, T)
        c0 = cloud.mean(0)
        C = -T[:3, :3].T @ T[:3, 3]
        cands = [('gt', T)]
        for deg in (2, 5, 10, 20, 45):
            C2 = c0 + P.rot_up(up, deg) @ (C - c0)
            zax = c0 - C2; zax = zax / np.linalg.norm(zax)
            xax = np.cross(up, zax); xax = xax / max(np.linalg.norm(xax), 1e-6)
            yax = np.cross(zax, xax)
            R = np.stack([xax, yax, zax])
            Tc = np.eye(4); Tc[:3, :3] = R; Tc[:3, 3] = -R @ C2
            cands.append((f'orbit{deg}', Tc))
        for sh in (0.1, 0.25, 0.5):
            for ax in range(3):
                Tc = T.copy(); Tc[ax, 3] += sh
                cands.append((f't{ax}_{sh}', Tc))
        scored = []
        for name, Tc in cands:
            s = score_candidate(cloud, edge_pts, K, Tc, da3, da3_valid, e_img, tree, H, W)
            if s:
                scored.append(dict(name=name, support=s[0], contra=s[1], score=s[2]))
        gt = [s for s in scored if s['name'] == 'gt']
        if not gt:
            continue
        gt_score = gt[0]['score']
        wrong = [s for s in scored if s['name'] != 'gt']
        wrong.sort(key=lambda x: -x['score'])
        rank = 1 + sum(1 for s in wrong if s['score'] > gt_score)
        best_wrong = wrong[0] if wrong else None
        rows.append(dict(pair=pi, n_cand=len(scored), gt_score=gt_score,
                         rank=rank, best_wrong=best_wrong['name'] if best_wrong else None,
                         best_wrong_score=best_wrong['score'] if best_wrong else None,
                         gap=(gt_score - best_wrong['score']) if best_wrong else None,
                         gt_support=gt[0]['support'], gt_contra=gt[0]['contra']))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open('idea-stage/pilots/e7_candidate_rank_v3.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
