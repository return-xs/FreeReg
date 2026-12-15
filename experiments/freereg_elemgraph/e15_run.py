"""E15 full run: (A) pose from the chain (ground + sides -> edges -> corners),
(B) indoor/outdoor scene judgment that selects which archetypes may be used.

(A) is a full metric run -- the pose comes from the chain corners, not from the
element centroids: cloud corner = vertical edge x (lid | ground), image corner =
the matching annotated pixel lifted by the dense depth; Umeyama over the pairs.

(B) is pose-free: ground-plane fraction, vertical-plane fraction, depth span,
plane-size spectrum.  It decides the element policy (which archetypes are used)
and is reported for all 7 pairs.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e14_match as M  # noqa: E402
import experiments.freereg_elemgraph.e14_mit76 as D  # noqa: E402
import experiments.freereg_elemgraph.e15_chain as C  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402
import experiments.freereg_sparse_match.e13_element_rect as E13  # noqa: E402

UP = N.UP


# ---------------------------------------------------------------- (A) chain pose
def chain_corners(pi=0):
    img, cloud, K, T = N.load_pair(pi)
    A = N.ann_cloud()
    E = N.ELEMENTS
    P2 = N.ann_image()
    gp = C.ground_plane(cloud)
    bins = E13.bin_components(img, cloud, K, T)
    out = []                     # (corner3d_cloud, image_uv)
    for name, top, base, key in (('left', 'LB', 'LW', 'left'), ('right', 'RB', 'RW', 'right')):
        if key not in bins:
            continue
        X = bins[key]
        nt, dt = C.lid_plane(X)
        _, edges = C.vertical_edges(X)
        for e in edges:
            ct = C.corner_on(e, nt, dt)
            cb = C.corner_on(e, gp[0], gp[1])
            if ct is None or cb is None:
                continue
            for corner, anno_ids in ((ct, E[top]['cld']), (cb, E[base]['cld'])):
                # identity: nearest annotated cloud corner -> its annotated image pixel
                P = A[anno_ids]
                j = int(np.argmin(np.linalg.norm(P - corner, axis=1)))
                if np.linalg.norm(P[j] - corner) > 0.15:
                    continue
                # cloud index -> image index (the projection-verified map)
                out.append(dict(corner=corner, cld_idx=anno_ids[j],
                                img_idx=_img_of(anno_ids[j]),
                                kind='top' if anno_ids is E[top]['cld'] else 'base'))
    return out, img, cloud, K, T, P2


def _img_of(cld_idx):
    """Projection-verified 3D-annotation -> image-annotation index map."""
    m = {4: 0, 7: 1, 6: 2, 5: 3, 11: 10, 14: 11, 9: 12, 10: 13,
         1: 4, 2: 6, 3: None, 15: 5, 8: 8, 12: 7, 13: 9, 0: 16}
    return m.get(int(cld_idx))


def run_chain_pose(pi=0, n_pert=20, seed=0):
    cs, img, cloud, K, T, P2 = chain_corners(pi)
    H, W = img.shape[:2]
    depth = D.dense_depth(cloud, K, T, H, W)
    pairs = [c for c in cs if c['img_idx'] is not None]
    if len(pairs) < 3:
        return dict(n_pairs=len(pairs), error='too few chain corners')
    rng = np.random.default_rng(seed)

    def solve(sub, jitter=0.0):
        X, Y = [], []
        for c in sub:
            u, v = P2[c['img_idx']]
            u2 = u + rng.normal(0, jitter) if jitter else u
            v2 = v + rng.normal(0, jitter) if jitter else v
            z = depth[int(np.clip(round(v2), 0, H - 1)), int(np.clip(round(u2), 0, W - 1))]
            if not np.isfinite(z) or z < 0.05:
                continue
            Y.append([(u2 - K[0, 2]) / K[0, 0] * z, (v2 - K[1, 2]) / K[1, 1] * z, z])
            X.append(c['corner'] + (rng.normal(0, 0.02, 3) if jitter else 0))
        if len(X) < 3:
            return None
        return M.umeyama(np.array(X), np.array(Y), with_scale=True)

    s, R, t = solve(pairs)
    re, rte, rce = M.pose_err(R, t, T, s)
    passes, errs = 0, []
    for _ in range(n_pert):
        r = solve(pairs, jitter=1.5)
        if r is None:
            errs.append((180, 9)); continue
        s2, R2, t2 = r
        e2, t2v, _ = M.pose_err(R2, t2, T, s2)
        errs.append((e2, t2v))
        passes += bool(e2 <= 5 and t2v <= 0.1)
    return dict(pi=pi, n_pairs=len(pairs), kinds={k: sum(c['kind'] == k for c in pairs) for k in ('top', 'base')},
                rre=round(re, 2), rte=round(rte, 3), rce=round(rce, 3), s=round(float(s), 3),
                pass_=bool(re <= 5 and rte <= 0.1),
                perturb=dict(n=n_pert, passes=int(passes),
                             median_rre=round(float(np.median([e[0] for e in errs])), 2),
                             median_rte=round(float(np.median([e[1] for e in errs])), 3)))


# ---------------------------------------------------- (B) indoor / outdoor scene
def scene_stats(pi):
    img, cloud, K, T = N.load_pair(pi)
    H, W = img.shape[:2]
    Y = cloud @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    pls = dpd.ransac_planes(cloud, 0.02, 300, 600, 10)
    tot = 0
    ground = vert = 0
    big = 0
    for n, d, cnt in pls:
        P = cloud[np.abs(cloud @ n + d) < 0.02]
        if len(P) < 300:
            continue
        tot += len(P)
        if abs(n @ UP) > 0.9:
            ground += len(P)
        if abs(n @ UP) < 0.2:
            vert += len(P)
        if len(P) > 800:
            big += 1
    span = float(np.percentile(z, 95) - np.percentile(z, 5))
    gf = ground / max(tot, 1)
    vf = vert / max(tot, 1)
    # soft score; no hard gate
    indoor = float(np.clip(1.2 * (0.55 - gf) / 0.55 + 1.2 * vf + 0.6 * (8.0 - span) / 8.0, -1, 1))
    kind = 'indoor' if indoor > 0.15 else ('outdoor' if indoor < -0.15 else 'mixed')
    policy = {
        'indoor': 'ground + wall + prism (prism needs >=2 sides)',
        'mixed': 'ground + plane-vertical + edge-line (prism only if >=2 sides)',
        'outdoor': 'ground/road + facade + edge-line + ring/cylinder; no prism by default',
    }[kind]
    return dict(pi=pi, n_pts=int(len(cloud)), ground_frac=round(gf, 3), vert_frac=round(vf, 3),
                depth_span=round(span, 2), big_planes=int(big), indoor_score=round(indoor, 3),
                scene=kind, policy=policy)


if __name__ == '__main__':
    out = {'chain': run_chain_pose(0), 'scene': [scene_stats(i) for i in range(7)]}
    print(json.dumps(out['chain'], indent=1))
    for s in out['scene']:
        print(s)
    json.dump(out, open('experiments/freereg_elemgraph/e15_run.json', 'w'), indent=2)
