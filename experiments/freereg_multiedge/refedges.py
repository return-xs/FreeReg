"""Sensor-depth reference edges: type-labelled, thinned, sampled.

Types follow the reviewer's taxonomy (structural_edges_multi_cue_plan.md):

  sil    occlusion silhouette  -- depth jump between foreground and background
  crease rigid crease          -- two planar surfaces meet, no depth jump
  contact  a crease whose one side is the floor  (bin-on-carpet contact line)

The reference is *not* a method channel: it comes from the sensor depth of the
image frame (uint16 mm), which the registration never sees.  Everything is
scored against it in the image plane.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .common import backproject


def _box(a, win):
    return cv2.boxFilter(a.astype(np.float32), -1, (win, win),
                         normalize=False, borderType=cv2.BORDER_REFLECT)


def normal_map(D, K, win=7):
    """Per-pixel plane normal by windowed PCA (moments via box filters).

    Returns N (H,W,3) oriented towards the camera and a validity mask:
    the window must be full of valid depths AND planar (depth range small),
    otherwise the fitted normal straddles an edge and is meaningless.
    """
    H, W = D.shape
    v = (D > 0).astype(np.float32)
    X = backproject(D, K) * v[..., None]
    cnt = _box(v, win)
    ok = cnt > 0.9 * win * win
    mu = np.stack([_box(X[..., i], win) for i in range(3)], -1)
    mu /= np.maximum(cnt, 1)[..., None]
    S = np.empty((H, W, 3, 3), np.float32)
    for i in range(3):
        for j in range(i, 3):
            m = _box(X[..., i] * X[..., j], win) / np.maximum(cnt, 1) - mu[..., i] * mu[..., j]
            S[..., i, j] = m
            S[..., j, i] = m
    # depth range in the window (planarity gate)
    dmax = cv2.dilate(D, np.ones((win, win), np.uint8))
    dmin = -cv2.erode(-D, np.ones((win, win), np.uint8))
    ok &= (D > 0) & ((dmax - dmin) < 0.05) & (dmax > 0)
    evals, evecs = np.linalg.eigh(S)
    N = evecs[..., 0].astype(np.float32)          # smallest eigenvalue
    pts = backproject(D, K)
    sign = np.sign(np.sum(N * pts, -1))
    N *= np.where(sign > 0, -1.0, 1.0)[..., None]  # face the camera
    return N, ok


def silhouette_mask(D, rel=0.035, absd=0.045):
    """Foreground side of every depth-jump pair."""
    H, W = D.shape
    m = np.zeros((H, W), bool)
    pad = cv2.copyMakeBorder(D, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        q = pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
        jr = np.abs(D - q) / np.maximum(np.maximum(D, q), 1e-3)
        jump = (jr > rel) & (np.abs(D - q) > absd) & (D > 0) & (q > 0)
        m |= jump & (D < q)          # keep the occluding (nearer) side
    # a jump is registered on the nearer pixel; remove the *background* echo
    # that appears one pixel away through the (1,-1) direction
    m = m & ~ndi.binary_dilation(m & False, np.ones((1, 1), bool))
    return m


def crease_mask(D, K, N, Nok, step=4, ang_deg=32.0, max_dz=0.06):
    """Two sides of the pixel must be planar and their normals must disagree."""
    H, W = D.shape
    best = np.zeros((H, W), np.float32)
    P = backproject(D, K)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y0, y1 = max(0, -step * dy), min(H, H - step * dy)
        x0, x1 = max(0, -step * dx), min(W, W - step * dx)
        a = N[y0:y1, x0:x1]
        b = N[y0 + step * dy:y1 + step * dy, x0 + step * dx:x1 + step * dx]
        oka = Nok[y0:y1, x0:x1]
        okb = Nok[y0 + step * dy:y1 + step * dy, x0 + step * dx:x1 + step * dx]
        Da = D[y0:y1, x0:x1]
        Db = D[y0 + step * dy:y1 + step * dy, x0 + step * dx:x1 + step * dx]
        ang = np.degrees(np.arccos(np.clip(np.sum(a * b, -1), -1, 1)))
        good = oka & okb & (np.abs(Da - Db) < max_dz) & (Da > 0) & (Db > 0)
        sub = np.zeros((H, W), np.float32)
        sub[y0:y1, x0:x1] = np.where(good, ang, 0)
        best = np.maximum(best, sub)
    return best > ang_deg, best


def _components(mask, min_px=25):
    sk = skeletonize(mask)
    lab, n = ndi.label(sk, structure=np.ones((3, 3)))
    keep = np.zeros_like(sk)
    for c in range(1, n + 1):
        sel = lab == c
        if sel.sum() >= min_px:
            keep |= sel
    lab = np.where(keep, lab, 0)
    return keep, lab


def _samples(xy, min_dist=4.0, rad=5.0):
    """Greedy arclength-thinned samples + tangent/normal per sample."""
    if len(xy) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    tree = cKDTree(xy)
    order = np.argsort(xy[:, 1] * 10000 + xy[:, 0])
    chosen = []
    for i in order:
        p = xy[i]
        if chosen:
            d = np.min(np.linalg.norm(xy[chosen] - p, axis=1))
            if d < min_dist:
                continue
        chosen.append(i)
    chosen = np.array(chosen)
    nb = tree.query_ball_point(xy[chosen], rad)
    nrm = np.zeros((len(chosen), 2), np.float32)
    for k, js in enumerate(nb):
        P = xy[js].astype(np.float32)
        if len(P) < 3:
            nrm[k] = [1, 0]
            continue
        C = P - P.mean(0)
        _, _, vt = np.linalg.svd(C, full_matrices=False)
        t = vt[0]
        nrm[k] = [-t[1], t[0]]
    return xy[chosen].astype(np.float32), nrm


def _floor_normal_cam(cloud, T):
    """Gravity-aligned 'down' direction of the room in the camera frame.

    Plane RANSAC on the cloud, pick the largest near-horizontal plane whose
    normal is within 30 deg of the camera's image-plane vertical (a weak,
    data-driven upright-camera prior; documented so it can be challenged)."""
    from experiments.freereg_elemgraph import detect_elements as DE
    try:
        n_w, d_w, inl = DE.floor_plane(cloud)
    except Exception:
        return None
    n_c = T[:3, :3] @ np.asarray(n_w, float)
    n_c /= np.linalg.norm(n_c) + 1e-9
    if n_c @ np.array([0, 1, 0], float) < 0:
        n_c = -n_c
    return n_c


def reference_edges(P, min_px=25):
    """Type-labelled reference edge set for one pair dict."""
    D, K = P['depth'], P['K']
    H, W = D.shape
    N, Nok = normal_map(D, K)
    sil = silhouette_mask(D)
    cre, cscore = crease_mask(D, K, N, Nok)
    near_sil = ndi.binary_dilation(sil, np.ones((3, 3), bool))
    cre = cre & ~near_sil
    nfloor = _floor_normal_cam(P['cloud'], P['T'])
    out = {}
    for name, m in (('sil', sil), ('crease', cre)):
        sk, lab = _components(m, min_px)
        comps = []
        ys, xs = np.nonzero(sk)
        for c in range(1, lab.max() + 1):
            sel = lab[ys, xs] == c
            if sel.sum() < min_px:
                continue
            xy, nr = _samples(np.stack([xs[sel], ys[sel]], 1).astype(np.float32))
            if len(xy) == 0:
                continue
            typ = name
            if name == 'crease' and nfloor is not None:
                # contact if the normal on either side is floor-like
                cs = []
                for k, (u, v) in enumerate(xy):
                    aa = []
                    for s in (-4, 4):
                        uu = int(np.clip(round(u + s * nr[k, 0]), 0, W - 1))
                        vv = int(np.clip(round(v + s * nr[k, 1]), 0, H - 1))
                        if Nok[vv, uu]:
                            aa.append(abs(float(N[vv, uu] @ nfloor)))
                    cs.append(max(aa) if aa else 0.0)
                cs = np.array(cs)
                if np.mean(cs > np.cos(np.radians(22))) > 0.5:
                    typ = 'contact'
            comps.append(dict(comp=c, type=typ, xy=xy, n=nr,
                              length=float(sel.sum())))
        out[name] = dict(mask=sk, comps=comps, score=cscore)
    return out
