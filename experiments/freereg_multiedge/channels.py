"""Evidence channels -> response maps in the colour-image frame.

Image channels
  rgb   grey gradient magnitude
  col   CIE-Lab colour gradient (chroma + lightness)
  d3d   DA3 monocular-depth  |grad log z|        (depth discontinuity)
  d3n   DA3 normal discontinuity (4-neighbour)
  d3p   DA3 plane-boundary score (25 px windows, planarity gated)

Cloud channels (projected with the GT pose; the pose is NOT estimated here)
  cldn  cloud normal-discontinuity points
  cldp  supported plane-intersection lines of the cloud
  clds  cloud silhouette (depth discontinuity of the projected cloud)
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree

from .common import backproject, project

GAUSS = 1.5


def _grad_mag(a):
    a = a.astype(np.float32)
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def _norm(a):
    # divide by the 99th percentile but do NOT clip: clipping creates a plateau
    # of identical values at the top, which destroys any threshold sweep.
    s = np.percentile(a, 99.0)
    return (a / max(float(s), 1e-9)).astype(np.float32)


def image_channels(P):
    img = P['image']
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), GAUSS)
    rgb = _grad_mag(g)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (0, 0), GAUSS)
    col = np.sqrt(sum(_grad_mag(lab[..., i]) ** 2 for i in range(3)))

    d = P['da3'].astype(np.float32)
    ld = np.log(np.maximum(d, 1e-3))
    d3d = _grad_mag(cv2.GaussianBlur(ld, (0, 0), GAUSS))
    # DA3 normals.  The window sets both noise and localisation: 13 px smeared
    # the discontinuity band to +-5 px (measured), 7 px keeps the band tight
    # while remaining smooth enough on DA3's own depth.
    X = backproject(d, P['K'])
    win = 7
    v = (d > 0).astype(np.float32)
    N = _moments_normals(X, v, win)
    ang = np.zeros(d.shape, np.float32)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = N[max(0, -dy):d.shape[0] - max(0, dy), max(0, -dx):d.shape[1] - max(0, dx)]
        b = N[max(0, dy):d.shape[0] + min(0, dy), max(0, dx):d.shape[1] + min(0, dx)]
        dot = np.sum(a * b, -1)
        sub = np.zeros(d.shape, np.float32)
        sub[max(0, -dy):d.shape[0] - max(0, dy), max(0, -dx):d.shape[1] - max(0, dx)] = 1 - dot
        ang = np.maximum(ang, sub)
    d3n = ang
    # DA3 plane-boundary score
    from .creases import coarse_candidates
    dd = cv2.GaussianBlur(np.where(d > 0, d, np.nanmedian(d[d > 0])), (0, 0), 1.0)
    _, d3p, _, _ = coarse_candidates(dd, P['K'], win=25, step=10, ang_deg=10.0,
                                     max_dz=0.06, planarity_max=0.02)
    out = dict(rgb=_norm(cv2.GaussianBlur(rgb, (0, 0), 0.7)),
               col=_norm(cv2.GaussianBlur(col, (0, 0), 0.7)),
               d3d=_norm(d3d), d3n=_norm(d3n), d3p=_norm(d3p))
    # frozen-feature boundary map (CLIP patch tokens; a stand-in for diffusion
    # features, which need an SD checkpoint that is not available locally)
    fp = 'experiments/freereg_multiedge/featgrad/%d.npy' % P['pi']
    try:
        fm = np.load(fp).astype(np.float32)
        if fm.shape != d.shape:
            fm = cv2.resize(fm, (d.shape[1], d.shape[0]))
        out['feat'] = _norm(cv2.GaussianBlur(fm, (0, 0), 1.5))
    except Exception:
        out['feat'] = np.zeros_like(d, dtype=np.float32)
    return out


def _moments_normals(X, v, win):
    H, W = v.shape
    cnt = cv2.boxFilter(v, -1, (win, win), normalize=False, borderType=cv2.BORDER_REFLECT)
    mu = np.stack([cv2.boxFilter(X[..., i] * v, -1, (win, win), normalize=False,
                                 borderType=cv2.BORDER_REFLECT) for i in range(3)], -1)
    mu /= np.maximum(cnt, 1)[..., None]
    S = np.empty((H, W, 3, 3), np.float32)
    for i in range(3):
        for j in range(i, 3):
            m = (cv2.boxFilter(X[..., i] * X[..., j] * v, -1, (win, win),
                               normalize=False, borderType=cv2.BORDER_REFLECT) /
                 np.maximum(cnt, 1) - mu[..., i] * mu[..., j])
            S[..., i, j] = m
            S[..., j, i] = m
    ev, evec = np.linalg.eigh(S)
    N = evec[..., 0].astype(np.float32)
    s = np.sign(np.sum(N * X, -1))
    N *= np.where(s > 0, -1.0, 1.0)[..., None]
    return N


def _splat(uv, H, W, sigma=GAUSS, weight=None):
    m = np.zeros((H, W), np.float32)
    if len(uv) == 0:
        return m
    ui = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
    vi = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)
    np.add.at(m, (vi, ui), 1.0 if weight is None else weight)
    m = np.minimum(m, 3.0)
    return cv2.GaussianBlur(m, (0, 0), sigma)


def cloud_channels(P):
    """Normal-discontinuity and supported plane intersections, projected."""
    cloud, K, T = P['cloud'], P['K'], P['T']
    H, W = P['image'].shape[:2]
    out = {}
    # ---- normal discontinuity -------------------------------------------------
    tree = cKDTree(cloud)
    _, idx = tree.query(cloud, k=14)
    nb = cloud[idx]                       # (N,14,3)
    c = nb.mean(1)
    C = nb - c[:, None]
    # per-point normals by PCA
    cov = np.einsum('nki,nkj->nij', C, C)
    ev, evec = np.linalg.eigh(cov)
    Np = evec[:, :, 0]
    # hemisphere-align within the neighbourhood, then max angle
    d = np.einsum('nki,ni->nk', C, Np)     # signed projection of neighbours
    Nq = Np[idx]                          # (N,14,3)
    s = np.sign(np.einsum('nki,ni->nk', Nq, Np))
    s[s == 0] = 1
    dots = np.clip(np.einsum('nki,ni->nk', Nq * s[..., None], Np), -1, 1)
    ang = np.degrees(np.arccos(dots.min(1)))
    score = ang
    keep = score > 40
    uv, ok, z = project(cloud[keep], K, T, W, H)
    out['cldn'] = _norm(_splat(uv[ok], H, W))
    # ---- supported plane intersections ---------------------------------------
    from .planes import _adjacent_pairs, _line_pixels  # noqa: F401  (shared maths)
    planes = _ransac_planes(cloud, max_planes=8, thr=0.02, min_inl=400)
    segs = []
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            n1, d1 = planes[i]['n'], planes[i]['d']
            n2, d2 = planes[j]['n'], planes[j]['d']
            if abs(n1 @ n2) > np.cos(np.radians(25)):
                continue
            p0, dirv = _line_pixels(n1, d1, n2, d2)
            if p0 is None:
                continue
            t = (cloud - p0) @ dirv
            perp = np.linalg.norm((cloud - p0) - np.outer(t, dirv), axis=1)
            # support: points near the line from BOTH planes
            near = perp < 0.06
            if near.sum() < 40:
                continue
            supp = near & (np.abs(cloud @ n1 - d1) < 0.03) & (np.abs(cloud @ n2 - d2) < 0.03)
            if supp.sum() < 30:
                continue
            ts = np.sort(t[supp])
            # split into contiguous runs (gap > 10 cm)
            brk = np.nonzero(np.diff(ts) > 0.10)[0]
            runs = np.split(ts, brk + 1)
            for run in runs:
                if len(run) < 20 or run[-1] - run[0] < 0.12:
                    continue
                tt = np.arange(run[0], run[-1], 0.01)
                segs.append(p0[None, :] + tt[:, None] * dirv[None, :])
    X = np.vstack(segs) if segs else np.zeros((0, 3))
    uv, ok, z = project(X, K, T, W, H)
    out['cldp'] = _norm(_splat(uv[ok], H, W))
    # ---- dense 3D analog of the 25-px plane boundary -----------------------
    from .cloudstruct import local_plane_boundary, project_scores
    Q, sc = local_plane_boundary(cloud, voxel=0.025, r=0.10)
    full = project_scores(cloud, Q, sc)
    uv2, ok2, z2 = project(cloud, K, T, W, H)
    w = np.clip(full[ok2] / 90.0, 0.0, 1.5)
    out['cld2'] = _norm(_splat(uv2[ok2], H, W, weight=w))
    return out


def _ransac_planes(P, max_planes=8, thr=0.02, min_inl=400, iters=600, seed=0):
    rng = np.random.default_rng(seed)
    Q = P.astype(np.float64)
    remain = np.ones(len(Q), bool)
    out = []
    for _ in range(max_planes):
        if remain.sum() < min_inl:
            break
        R = Q[remain]
        best = (-1, None, None)
        for _ in range(iters):
            S = R[rng.integers(0, len(R), 3)]
            n = np.cross(S[1] - S[0], S[2] - S[0])
            L = np.linalg.norm(n)
            if L < 1e-9:
                continue
            n = n / L
            d = float(n @ S[0])
            k = int((np.abs(R @ n - d) < thr).sum())
            if k > best[0]:
                best = (k, n, d)
        k, n, d = best
        if k < min_inl:
            break
        I = R[np.abs(R @ n - d) < thr]
        c = I.mean(0)
        _, _, vt = np.linalg.svd(I - c, full_matrices=False)
        n = vt[2] / np.linalg.norm(vt[2])
        d = float(n @ c)
        out.append(dict(n=n, d=d, npx=k))
        sel = np.nonzero(remain)[0]
        remain[sel[np.abs(R @ n - d) < thr]] = False
    return out


ALL_CHANNELS = ['rgb', 'col', 'd3d', 'd3n', 'd3p', 'cldn', 'cldp', 'cld2']


def channel_maps(P):
    m = image_channels(P)
    m.update(cloud_channels(P))
    return m
