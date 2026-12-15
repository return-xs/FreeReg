"""E4b: line-segment token matching (image vs GT-pose render).

Point corners fail because photo corners are texture while render corners are
depth discontinuities -- different objects. Line segments are comparable: both
modalities have geometric edges. Descriptor per segment: frozen ControlNet
feature at the midpoint + local depth patch + orientation + log length.
Match with orientation gating + mutual NN; score against GT projection.
"""
import argparse
import json
import sys

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, 'idea-stage/pilots')
import cn_crossmodal_pilot as P  # noqa: E402
from e4_token_match import depth_patch, sample_feat  # noqa: E402


def segments(gray, min_len=30):
    e = cv2.Canny(gray, 50, 150)
    hl = cv2.HoughLinesP(e, 1, np.pi / 180, threshold=40,
                         minLineLength=min_len, maxLineGap=6)
    if hl is None:
        return np.zeros((0, 4))
    s = hl.reshape(-1, 4).astype(float)
    # merge duplicates (same line, similar midpoint)
    out = []
    for q in s:
        mid = q[:2] + q[2:] / 2 * 0
        m = np.array([(q[0] + q[2]) / 2, (q[1] + q[3]) / 2])
        ang = np.degrees(np.arctan2(q[3] - q[1], q[2] - q[0])) % 180
        dup = False
        for o in out:
            om = np.array([(o[0] + o[2]) / 2, (o[1] + o[3]) / 2])
            oa = np.degrees(np.arctan2(o[3] - o[1], o[2] - o[0])) % 180
            if np.linalg.norm(m - om) < 6 and abs(ang - oa) < 5:
                dup = True
                break
        if not dup:
            out.append(q)
    return np.array(out) if out else np.zeros((0, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='idea-stage/pilots/e4_line')
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open('config/3dmatch.yaml'))['feat']['cn']
    ext = P.control_extractor(load_model=True, seed=cfg['seed'], t=cfg['step'],
                              basic=cfg['ckpts']['basic'],
                              yaml=cfg['ckpts']['yaml'],
                              sd_ckpt=cfg['ckpts']['sd_ckpt'],
                              cn_ckpt=cfg['ckpts']['cn_ckpt'],
                              prompt=cfg['prompt'])
    rows = []
    for pi, p in enumerate(json.load(open('idea-stage/pilots/hard7_pairs.json'))):
        img, K, cloud, T = P.load_pair(p)
        H, W = img.shape[:2]
        da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy')
        depth_r = P.render_depth(cloud, K, T, H, W, splat=2)
        gray = P.depth_to_gray(depth_r)
        gp = f'{args.out}_render_{pi}.png'
        Image.fromarray(gray).save(gp)
        gi = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        si = segments(gi)
        sr = segments(gray)
        if len(si) < 3 or len(sr) < 3:
            rows.append(dict(pair=pi, n_i=len(si), n_r=len(sr), error='few lines'))
            print(rows[-1], flush=True)
            continue
        fr, fg = P.feats_from(ext, f'{P.ROOT}/{p["ds"]}/data/{p["scene"]}/{p["image"]}',
                              None, mode='gray', gray_path=gp)
        fs, ft = ext.capturer.merge_feat(fr, fg, cfg['check_layers'],
                                         pca_dim=cfg['pca_dim'])
        mi = np.stack([[(q[0] + q[2]) / 2, (q[1] + q[3]) / 2] for q in si])
        mr = np.stack([[(q[0] + q[2]) / 2, (q[1] + q[3]) / 2] for q in sr])
        fi = sample_feat(fs, mi, (W, H))
        fr_ = sample_feat(ft, mr, (W, H))
        # depth signature at midpoints
        fi = np.hstack([fi, 0.5 * np.stack([depth_patch(da3, q) for q in mi])])
        fr_ = np.hstack([fr_, 0.5 * np.stack([depth_patch(depth_r, q) for q in mr])])
        fi = fi / np.linalg.norm(fi, axis=1, keepdims=True)
        fr_ = fr_ / np.linalg.norm(fr_, axis=1, keepdims=True)
        ang_i = np.degrees(np.arctan2(si[:, 3] - si[:, 1], si[:, 2] - si[:, 0])) % 180
        ang_r = np.degrees(np.arctan2(sr[:, 3] - sr[:, 1], sr[:, 2] - sr[:, 0])) % 180
        # candidate pairs gated by orientation
        S = fi @ fr_.T
        cand = []
        for a in range(len(si)):
            for b in range(len(sr)):
                d = abs(ang_i[a] - ang_r[b])
                d = min(d, 180 - d)
                if d <= 12:
                    cand.append((S[a, b], a, b))
        cand.sort(reverse=True)
        # mutual best within the orientation gate
        best_b = {}
        best_a = {}
        for sc, a, b in cand:
            best_a.setdefault(a, (sc, b))
            best_b.setdefault(b, (sc, a))
        pairs_ = [(a, b, sc) for a, (sc, b) in best_a.items()
                  if best_b.get(b, (None, None))[1] == a]
        # GT consistency of a segment pair
        good = 0
        for a, b, sc in pairs_:
            q = sr[b]
            p3 = []
            for pt in (q[:2], q[2:]):
                x, y = int(round(pt[0])), int(round(pt[1]))
                if not (0 <= x < W and 0 <= y < H) or not np.isfinite(depth_r[y, x]):
                    p3 = None
                    break
                d = depth_r[y, x]
                p3.append([(pt[0] - K[0, 2]) / K[0, 0] * d,
                           (pt[1] - K[1, 2]) / K[1, 1] * d, d])
            if p3 is None:
                continue
            Xw = (np.array(p3) - T[:3, 3]) @ T[:3, :3]
            Yc = Xw @ T[:3, :3].T + T[:3, 3]
            if (Yc[:, 2] <= 0).any():
                continue
            u = K[0, 0] * Yc[:, 0] / Yc[:, 2] + K[0, 2]
            v = K[1, 1] * Yc[:, 1] / Yc[:, 2] + K[1, 2]
            # distance from the image segment's midpoint to the projected midpoint
            pm = np.array([(u[0] + u[1]) / 2, (v[0] + v[1]) / 2])
            if np.linalg.norm(pm - mi[a]) < 15:
                good += 1
        rows.append(dict(pair=pi, n_i=len(si), n_r=len(sr), n_pairs=len(pairs_),
                         n_good=good, precision=good / max(len(pairs_), 1)))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(f'{args.out}.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
