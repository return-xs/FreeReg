"""Diagnostic: can the best structural alignment score separate registrable
(same-scene) from non-registrable (cross-scene) image/point-cloud pairs?

No training. For each source image and target cloud we run a coarse yaw sweep
about the estimated gravity axis, initialise translation by depth scale + 2D
correlation, and record the best depth-consistency count/ratio. Positives use
the real target; negatives use a target cloud from another scene.
"""
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, 'idea-stage/pilots')
from pose_sweep_pilot import Scorer, estimate_gravity_prior  # noqa: E402
from render_score import load_cloud  # noqa: E402


def load_pair(ds, src_scene, q, tgt_scene, d):
    if ds == '3dmatch':
        K_src = np.array([[585., 0, 320.], [0, 585., 240.], [0, 0, 1.]])
        K_tgt = K_src
        cloud = load_cloud(f'data/{ds}/{tgt_scene}/query/{d}.depth.png', K_tgt, 1000.0)
    elif ds == 'scannet':
        K_src = np.array([[1163.45, 0, 635.626], [0, 1164.79, 481.600], [0, 0, 1.]])
        K_tgt = np.array([[574.541, 0, 322.522], [0, 577.584, 238.559], [0, 0, 1.]])
        cloud = load_cloud(f'data/{ds}/{tgt_scene}/query/{d}.dense.depth.png', K_tgt, 1000.0)
    else:
        raise ValueError(ds)
    src = np.load(f'data/{ds}/{src_scene}/eval/query/{q}.depth.gen.npy')
    return K_src, cloud, src


def best_sweep(p, step=20):
    K, cloud, src = load_pair(p['ds'], p['scene'], p['q'],
                              p.get('target_scene', p['scene']), p['d'])
    scorer = Scorer(cloud, src, K)
    R_prior, axis = estimate_gravity_prior(cloud, src, K)
    best_count, best_ratio = -1, -1.0
    for deg in range(0, 360, step):
        Rz = Rot.from_rotvec(np.deg2rad(deg) * axis).as_matrix()
        R = Rz @ R_prior
        t = scorer.depth_translation(R)
        if t is None:
            continue
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        rend = scorer.render(T)
        both = np.isfinite(rend) & (scorer.ss > 0)
        if both.sum() < 100:
            continue
        lr = np.abs(np.log(np.maximum(rend[both], 1e-6) /
                           np.maximum(scorer.ss[both], 1e-6)))
        cnt = int((lr < 0.10).sum())
        ratio = float((lr < 0.10).mean())
        if cnt > best_count:
            best_count, best_ratio = cnt, ratio
    return dict(pair=p, best_count=best_count, best_ratio=best_ratio,
                positive=bool(p.get('positive', True)))


def main():
    pos = json.load(open('idea-stage/pilots/pairs_pilot4.json'))
    neg = []
    for p in pos:
        others = [q for q in pos if q['ds'] == p['ds'] and q['scene'] != p['scene']]
        if not others:
            continue
        tgt = others[0]
        neg.append(dict(p, target_scene=tgt['scene'], d=tgt['d'], positive=False))
    rows = []
    for p in pos:
        p = dict(p, positive=True)
        rows.append(best_sweep(p))
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    for p in neg:
        rows.append(best_sweep(p))
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    json.dump(rows, open('idea-stage/pilots/registrability_results.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
