"""E7 (Codex's A experiment): candidate ranking with a three-part structural score.

Candidates per pair: GT pose, near-misses (yaw 2/5/10 deg, translation 0.1/0.25
m), strong errors (yaw 20/45 deg, translation 0.5 m). For each candidate we
render the cloud and compute:
  support        fraction of projected cloud edges within 5 px of an image edge
  contradiction  fraction of projected edges whose two-sided depth order flips
  unknown        fraction of projected edges landing on an image pixel with no
                 reliable monocular depth (holes) -- neither support nor conflict
score = support - 0.5 * contradiction (no per-pair tuning).

We report the GT rank, the best wrong score, and whether the GT wins.
"""
import json
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, 'idea-stage/pilots')
import cn_crossmodal_pilot as P  # noqa: E402
from e5_artifacts import edge_map, side_contrast  # noqa: E402


def score_candidate(cloud, K, T, da3, da3_valid, e_img, ep_tree, H, W):
    dr = P.render_depth(cloud, K, T, H, W, splat=2)
    mask = (~np.isfinite(dr)).astype(np.uint8) * 255
    d8 = np.where(np.isfinite(dr), dr, 0).astype(np.float32)
    din = cv2.inpaint(d8, mask, 3, cv2.INPAINT_NS)
    e_cl = edge_map(np.clip(din / din.max() * 255, 0, 255))
    ys, xs = np.nonzero(e_cl)
    if len(xs) < 20:
        return None
    z = din[ys, xs]
    Xc = np.stack([(xs - K[0, 2]) / K[0, 0] * z,
                   (ys - K[1, 2]) / K[1, 1] * z, z], 1)
    Xw = (Xc - T[:3, 3]) @ T[:3, :3]
    Yc = Xw @ T[:3, :3].T + T[:3, 3]
    ok = Yc[:, 2] > 0
    u = K[0, 0] * Yc[:, 0] / Yc[:, 2] + K[0, 2]
    v = K[1, 1] * Yc[:, 1] / Yc[:, 2] + K[1, 2]
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if ok.sum() < 20:
        return None
    ui = np.clip(np.round(u).astype(int), 0, H * 0 + W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    valid = ok & da3_valid[vi, ui]
    if valid.sum() < 20:
        return None
    d, _ = ep_tree.query(np.stack([u[valid], v[valid]], 1), k=1)
    support = float(np.mean(d <= 5))
    # two-sided contrast on the render and on the image (DA3)
    a_c, b_c = side_contrast(din, ys, xs)
    a_i, b_i = side_contrast(da3, vi, ui)
    lc = np.log(np.maximum(a_c, 1e-6) / np.maximum(b_c, 1e-6))
    li = np.log(np.maximum(a_i, 1e-6) / np.maximum(b_i, 1e-6))
    strong = valid & (np.abs(lc) > np.log(1.15)) & (np.abs(li) > np.log(1.15))
    contra = float(np.mean(np.sign(lc[strong]) != np.sign(li[strong]))) \
        if strong.sum() > 10 else 0.0
    unknown = float(1.0 - valid.sum() / max(ok.sum(), 1))
    return support, contra, unknown, float(support - 0.5 * contra)


def main():
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    rows = []
    for pi, p in enumerate(pairs):
        img, K, cloud, T = P.load_pair(p)
        H, W = img.shape[:2]
        da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy')
        da3_valid = np.isfinite(da3) & (da3 > 0.1)
        da3f = np.where(da3_valid, da3, np.nanmax(da3))
        e_img = edge_map(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)) | \
            edge_map(np.clip(da3f / da3f.max() * 255, 0, 255))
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
            R = np.stack([xax, yax, zax])      # world -> camera rows
            Tc = np.eye(4); Tc[:3, :3] = R; Tc[:3, 3] = -R @ C2
            cands.append((f'orbit{deg}', Tc))
        for sh in (0.1, 0.25, 0.5):
            for ax in range(3):
                Tc = T.copy(); Tc[ax, 3] += sh
                cands.append((f't{ax}_{sh}', Tc))
        scored = []
        for name, Tc in cands:
            s = score_candidate(cloud, K, Tc, da3, da3_valid, e_img, tree, H, W)
            if s:
                scored.append(dict(name=name, support=s[0], contra=s[1],
                                   unknown=s[2], score=s[3]))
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
    json.dump(rows, open('idea-stage/pilots/e7_candidate_rank.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
