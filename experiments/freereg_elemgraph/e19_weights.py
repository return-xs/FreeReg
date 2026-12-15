"""E19: observability weights -- do objects get surface weight and planes shape weight?

w_s (surface)  = normal-mode diversity of the element's points: k-means(k=3) on
                 per-point normals, count clusters holding >15% of the points.
                 1 mode -> 0, 3 modes -> 1.
w_g (shape)    = 1 - w_s, multiplied by the visible fraction of the element.
No free parameters, no labels.  Objects = the two bins' full point sets;
planes = the RANSAC planes across the 7 pairs.
"""
import json
import sys

import numpy as np
from scipy.cluster.vq import kmeans2

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_sparse_match.e13_element_rect as E13  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402


def point_normals(P, k=12):
    from scipy.spatial import cKDTree
    if len(P) > 4000:
        P = P[:: max(1, len(P) // 4000)]
    tree = cKDTree(P)
    _, idx = tree.query(P, k=min(k, len(P)))
    Nn = np.zeros((len(P), 3))
    for i in range(len(P)):
        nb = P[idx[i]]
        c = nb.mean(0)
        _, _, vt = np.linalg.svd(nb - c, full_matrices=False)
        n = vt[-1]
        Nn[i] = n if n[2] > 0 else -n
    return Nn


def w_surface(P):
    Nn = point_normals(P)
    if len(Nn) < 30:
        return None
    rng = np.random.default_rng(0)
    try:
        cen, lab = kmeans2(Nn, 3, minit='++', seed=0)
    except Exception:
        return None
    frac = np.array([np.mean(lab == k) for k in range(3)])
    modes = int(np.sum(frac > 0.15))
    return max(0.0, min(1.0, (modes - 1) / 2.0)), modes, frac.round(2).tolist()


def main():
    out = {'objects': {}, 'planes': {}}
    img, cloud, K, T = N.load_pair(0)
    bins = E13.bin_components(img, cloud, K, T)
    for name, X in bins.items():
        r = w_surface(X)
        if r is None:
            continue
        out['objects'][name] = dict(n_pts=int(len(X)), w_s=round(r[0], 2), modes=r[1],
                                    cluster_frac=r[2], w_g=round(1 - r[0], 2))
        print('object', name, out['objects'][name])
    for pi in range(7):
        _, cl, _, _ = N.load_pair(pi)
        for k, (n, d, c) in enumerate(dpd.ransac_planes(cl, 0.02, 200, 600, 10)[:6]):
            P = cl[np.abs(cl @ n + d) < 0.02]
            if len(P) < 100:
                continue
            r = w_surface(P)
            if r is None:
                continue
            out['planes'][f'p{pi}_{k}'] = dict(n_pts=int(len(P)), w_s=round(r[0], 2), modes=r[1],
                                               cluster_frac=r[2], w_g=round(1 - r[0], 2))
    ws_o = [v['w_s'] for v in out['objects'].values()]
    ws_p = [v['w_s'] for v in out['planes'].values()]
    out['summary'] = dict(objects_n=len(ws_o), objects_w_s_mean=round(float(np.mean(ws_o)), 2) if ws_o else None,
                          planes_n=len(ws_p), planes_w_s_mean=round(float(np.mean(ws_p)), 2) if ws_p else None,
                          planes_w_s_frac_zero=round(float(np.mean(np.array(ws_p) == 0)), 2) if ws_p else None)
    print(json.dumps(out['summary'], indent=1))
    json.dump(out, open('experiments/freereg_elemgraph/e19_weights.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
