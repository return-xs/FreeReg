"""Unified type-labelled reference edge set (silhouette + crease/contact).

Every reference edge is a polyline sampled in the image plane, each sample
carrying the local normal direction along which an edge locator may slide.
Nothing here touches the colour image: silhouettes come from depth jumps,
creases from intersections of planes fitted to the sensor depth.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .common import backproject
from .creases import crease_reference
from .refedges import silhouette_mask


def _floor_n_cam(P):
    from experiments.freereg_elemgraph import detect_elements as DE
    try:
        n_w, d_w, _ = DE.floor_plane(P['cloud'])
    except Exception:
        return None
    n = P['T'][:3, :3] @ np.asarray(n_w, float)
    return n / (np.linalg.norm(n) + 1e-9)


def _silhouette_polylines(mask, min_px=25):
    sk = skeletonize(mask)
    lab, n = ndi.label(sk, structure=np.ones((3, 3)))
    out = []
    ys, xs = np.nonzero(sk)
    for c in range(1, n + 1):
        sel = lab[ys, xs] == c
        if sel.sum() < min_px:
            continue
        xy = np.stack([xs[sel], ys[sel]], 1).astype(np.float32)
        out.append(xy)
    return out


def _arclength_samples(xy, nrm_hint, step=4.0, rad=5.0):
    """Greedy thinned samples + tangent from local PCA of the polyline."""
    tree = cKDTree(xy)
    order = np.lexsort((xy[:, 0], xy[:, 1]))
    chosen = []
    for i in order:
        if chosen:
            if np.min(np.linalg.norm(xy[chosen] - xy[i], axis=1)) < step:
                continue
        chosen.append(i)
    chosen = np.array(chosen)
    nb = tree.query_ball_point(xy[chosen], rad)
    nrm = np.zeros((len(chosen), 2), np.float32)
    for k, js in enumerate(nb):
        P = xy[js]
        if len(P) < 3:
            nrm[k] = nrm_hint
            continue
        C = P - P.mean(0)
        _, _, vt = np.linalg.svd(C.astype(np.float32), full_matrices=False)
        t = vt[0]
        nrm[k] = [-t[1], t[0]]
    return xy[chosen], nrm


def build_reference(P, min_sil=25, min_comp=18):
    """List of dicts, one per reference edge.

    dict(type, uv (K,2), n (K,2), src, comp)
    """
    D, K = P['depth'], P['K']
    H, W = D.shape
    nfloor = _floor_n_cam(P)
    edges = []
    # ---- crease / contact: local two-plane intersections, smoothed ----------
    for e in crease_reference(P, nfloor=nfloor, min_seg=min_comp):
        if len(e['uv']) < 3:
            continue
        e = dict(e)
        e['comp'] = len(edges)
        edges.append(e)
    # ---- silhouettes: depth jumps -------------------------------------------
    sil = silhouette_mask(D)
    for xy in _silhouette_polylines(sil, min_sil):
        uv, nrm = _arclength_samples(xy, np.array([1.0, 0.0], np.float32))
        edges.append(dict(type='sil', uv=uv, n=nrm, src='jump', comp=len(edges),
                          data=None))
    return dict(edges=edges, nfloor=nfloor)


def reference_points(ref, exclude_ends=True, end_px=3):
    """Flatten to (uv, normal, type, comp) arrays used by the scorer."""
    uv, nn, types, comps = [], [], [], []
    for e in ref['edges']:
        P, N = e['uv'], e['n']
        if len(P) == 0:
            continue
        sel = np.ones(len(P), bool)
        if exclude_ends and len(P) > 2 * end_px:
            sel[:end_px] = False
            sel[-end_px:] = False
        uv.append(P[sel])
        nn.append(N[sel])
        types += [e['type']] * int(sel.sum())
        comps += [e['comp']] * int(sel.sum())
    if not uv:
        return (np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32),
                np.zeros(0, 'U8'), np.zeros(0, int))
    return (np.vstack(uv).astype(np.float32), np.vstack(nn).astype(np.float32),
            np.array(types), np.array(comps))
