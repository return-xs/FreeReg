"""SwapView-TF common utilities: bidirectional cross-view structural edge consistency.

No training, no GT inference, no hard thresholds, no FreeReg branch/cache usage beyond
the existing TF-Global v2 D1-D3 structural operators for the native baseline.
GT poses/depth are read only by offline diagnostic/evaluation helpers.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.d1d3_core import compute_d1_d3_fields

MAN7 = ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'
MANSN = ROOT / 'output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json'
K7 = np.array([[585.0, 0, 320.0], [0, 585.0, 240.0], [0, 0, 1.0]], np.float64)


def get_K(ds, row):
    if ds == '7scenes':
        return K7.copy()
    return np.loadtxt(row['intrinsics'], np.float64).reshape(3, 3)


def load_manifest(ds):
    man = MAN7 if ds == '7scenes' else MANSN
    return {p['pair_id']: p for p in json.load(open(man))['pairs']}


def paths(ds, row):
    base = ROOT / 'output/freereg_coarsepose' / ('7scenes' if ds == '7scenes' else 'scannet_2d3d')
    image_file = row['image_file']; cloud_file = row['cloud_file']
    return dict(
        base=base,
        source_da3=base / 'da3' / image_file.replace('.png', '.npy'),
        target_cloud=Path(row['target_cloud']),
        source_depth_gt=row.get('source_depth_gt'),
    )


def T_gt_s2t(row):
    """Protocol: T_gt_c2i = inv(source_pose) @ target_pose (cloud->image);
    source->target (s2t) is its inverse."""
    Rs = np.asarray(row['source_pose'], float)
    Rt = np.asarray(row['target_pose'], float)
    T_c2i = np.linalg.inv(Rs) @ Rt
    return np.linalg.inv(T_c2i)


def source_cloud_from_depth(D, K, stride=1, max_depth=6.0):
    """Backproject source depth (diagnostic uses only depth <= 6m? no: use all finite positive)."""
    H, W = D.shape
    yy, xx = np.mgrid[0:H:stride, 0:W:stride]
    d = D[::stride, ::stride]
    vc = np.isfinite(d) & (d > 1e-6)
    x = (xx[vc] - K[0, 2]) / K[0, 0] * d[vc]
    y = (yy[vc] - K[1, 2]) / K[1, 1] * d[vc]
    z = d[vc]
    return np.stack([x, y, z], 1).astype(np.float64)


def render_raw_depth(cloud, K, H, W, radius=2):
    """Raw z-buffer depth (no fill): returns depth (0=missing), support mask, spacing_px."""
    C = np.asarray(cloud, np.float64)
    C = C[np.isfinite(C).all(1) & (C[:, 2] > 1e-6)]
    if len(C) == 0:
        return np.zeros((H, W), np.float32), np.zeros((H, W), bool), 2.0
    z = C[:, 2]
    u = np.round(K[0, 0] * C[:, 0] / z + K[0, 2]).astype(np.int64)
    v = np.round(K[1, 1] * C[:, 1] / z + K[1, 2]).astype(np.int64)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if not inb.any():
        return np.zeros((H, W), np.float32), np.zeros((H, W), bool), 2.0
    u = u[inb]; v = v[inb]; z = z[inb]
    # pre-splat support and spacing
    supp = np.zeros((H, W), bool); supp[v, u] = True
    ys, xs = np.nonzero(supp); uv = np.stack([xs, ys], 1).astype(np.float64)
    if len(uv) >= 2:
        rs = np.random.RandomState(0)
        sub = uv[rs.choice(len(uv), min(len(uv), 3000), replace=False)]
        try:
            dd, _ = cKDTree(uv).query(sub, k=2)
            spacing = float(max(np.median(dd[:, 1]), 1e-6))
        except Exception:
            spacing = 2.0
    else:
        spacing = 2.0
    offs = [(dy, dx) for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1) if dy * dy + dx * dx <= radius * radius]
    zbuf = np.full(H * W, np.inf, np.float64)
    for dy, dx in offs:
        vv = v + dy; uu = u + dx
        m = (vv >= 0) & (vv < H) & (uu >= 0) & (uu < W)
        if m.any():
            np.minimum.at(zbuf, vv[m] * W + uu[m], z[m])
    D = zbuf.reshape(H, W).astype(np.float32)
    D[~np.isfinite(D)] = 0.0
    return D, supp, spacing


def render_raw_depth_ids(cloud, K, H, W, radius=2):
    """Raw z-buffer (no fill) with winner original target-cloud point IDs.
    Same projection/offsets/r_z as render_raw_depth(); returns depth, pre-splat
    support, spacing, winner_id (-1=no point), collision_count. Verified in
    audit_geometry_id.py: depth equals render_raw_depth() bit-for-bit.
    """
    C = np.asarray(cloud, np.float64)
    ok = np.isfinite(C).all(1) & (C[:, 2] > 1e-6)
    ids = np.nonzero(ok)[0]
    C = C[ok]
    if len(C) == 0:
        return (np.zeros((H, W), np.float32), np.zeros((H, W), bool), 2.0,
                np.full((H, W), -1, np.int32), np.zeros((H, W), np.int32))
    z = C[:, 2]
    u = np.round(K[0, 0] * C[:, 0] / z + K[0, 2]).astype(np.int64)
    v = np.round(K[1, 1] * C[:, 1] / z + K[1, 2]).astype(np.int64)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if not inb.any():
        return (np.zeros((H, W), np.float32), np.zeros((H, W), bool), 2.0,
                np.full((H, W), -1, np.int32), np.zeros((H, W), np.int32))
    u = u[inb]; v = v[inb]; z = z[inb]; ids = ids[inb]
    supp = np.zeros((H, W), bool); supp[v, u] = True
    ys, xs = np.nonzero(supp); uv = np.stack([xs, ys], 1).astype(np.float64)
    if len(uv) >= 2:
        rs = np.random.RandomState(0)
        sub = uv[rs.choice(len(uv), min(len(uv), 3000), replace=False)]
        try:
            dd, _ = cKDTree(uv).query(sub, k=2)
            spacing = float(max(np.median(dd[:, 1]), 1e-6))
        except Exception:
            spacing = 2.0
    else:
        spacing = 2.0
    offs = [(dy, dx) for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1) if dy * dy + dx * dx <= radius * radius]
    all_idx = []; all_z = []; all_id = []
    for dy, dx in offs:
        vv = v + dy; uu = u + dx
        m = (vv >= 0) & (vv < H) & (uu >= 0) & (uu < W)
        if m.any():
            all_idx.append(vv[m] * W + uu[m])
            all_z.append(z[m]); all_id.append(ids[m])
    if not all_idx:
        return (np.zeros((H, W), np.float32), supp, spacing,
                np.full((H, W), -1, np.int32), np.zeros((H, W), np.int32))
    idx = np.concatenate(all_idx); zz = np.concatenate(all_z); ii = np.concatenate(all_id)
    coll = np.bincount(idx, minlength=H * W).reshape(H, W).astype(np.int32)
    # deterministic: sort by (pixel, z, id); first entry per pixel is unique winner.
    # Explicit grouping avoids relying on duplicate advanced-index assignment order.
    order = np.lexsort((ii, zz, idx))
    idx_s = idx[order]; z_s = zz[order]; id_s = ii[order]
    first = np.empty(len(idx_s), bool)
    first[0] = True
    first[1:] = idx_s[1:] != idx_s[:-1]
    wsel = order[first]
    zmap = np.full(H * W, np.inf, np.float64)
    idmap = np.full(H * W, -1, np.int32)
    win_pix = idx[wsel]
    zmap[win_pix] = zz[wsel]
    idmap[win_pix] = ii[wsel]
    D = zmap.reshape(H, W).astype(np.float32)
    D[~np.isfinite(D)] = 0.0
    return D, supp, spacing, idmap.reshape(H, W), coll


def edge_field(D, K, stride=4, conf_ratio=3.5, conf_map=None):
    """D1-D3 continuous edge field on coarse stride grid; optional continuous confidence weight.
    Returns (edge, feat, conf_coarse, valid_coarse). D is raw observed depth with holes=0;
    holes are invalid in local_features and do not get filled/propagated.
    """
    D = np.asarray(D, np.float32)
    feat, edge = compute_d1_d3_fields(D, K, stride=stride)
    H, W = D.shape
    ys = feat['ys0']; xs = feat['xs0']
    if conf_map is None:
        supp = np.isfinite(D) & (D > 0)
        dist = ndi.distance_transform_edt(~supp).astype(np.float32)
        conf_map = np.exp(-0.5 * (dist / max(float(conf_ratio), 1e-6)) ** 2)
    conf_s = conf_map[ys[:, None], xs[None, :]].astype(np.float64)
    vc_s = feat['vc'].astype(np.float64)
    edge = edge * conf_s
    return edge, feat, conf_s, vc_s


def native_source_field(Ds, K, stride=4):
    edge, feat, conf_s, vc_s = edge_field(Ds, K, stride=stride, conf_ratio=3.5)
    info = dict(valid=vc_s, conf=conf_s, support_frac=float(vc_s.mean()), kind='native_source')
    return edge, info


def rendered_field(cloud_view, K, H, W, stride=4, radius=2, conf_ratio=3.5):
    D, supp, spacing = render_raw_depth(cloud_view, K, H, W, radius=radius)
    nH = (H + stride - 1) // stride; nW = (W + stride - 1) // stride
    if D.max() <= 0:
        z = np.zeros((nH, nW), np.float64)
        return z, dict(valid=np.zeros((nH, nW)), conf=np.zeros((nH, nW)), support_frac=0.0,
                       spacing=float(spacing), depth_max=0.0, kind='rendered_empty')
    dist = ndi.distance_transform_edt(~supp).astype(np.float32)
    sig = max(float(conf_ratio) * float(spacing), 1e-6)
    conf = np.exp(-0.5 * (dist / sig) ** 2)
    edge, feat, conf_s, vc_s = edge_field(D, K, stride=stride, conf_ratio=conf_ratio, conf_map=conf)
    info = dict(valid=vc_s, conf=conf_s, support_frac=float(supp.mean()),
                spacing=float(spacing), depth_max=float(D.max()),
                valid_frac=float(feat['vc'].mean()), kind='rendered')
    return edge, info


def _blur(E, sigma):
    # nearest boundary avoids spurious zero-padding border energy on constant maps
    if sigma and sigma > 0:
        return ndi.gaussian_filter(E.astype(np.float64), float(sigma), mode='nearest')
    return E.astype(np.float64)


def centered_dice_from_maps(a, b, eps=1e-12):
    """Centered soft Dice between two already-preprocessed nonnegative maps on fixed grid.
    Constant maps become zero; zero map gives 0; sign can be negative."""
    A = a - a.mean(); B = b - b.mean()
    aa = float(np.sum(A * A)); bb = float(np.sum(B * B)); ab = float(np.sum(A * B))
    if aa <= eps or bb <= eps:
        return 0.0, dict(aa=aa, bb=bb, ab=ab)
    return float(2.0 * ab / (aa + bb + eps)), dict(aa=aa, bb=bb, ab=ab)


def edge_score_pair(E_native, E_swap, sigma=2.0):
    a = _blur(E_native, sigma); b = _blur(E_swap, sigma)
    cd, diag = centered_dice_from_maps(a, b)
    aa = float(np.sum(a * a)); bb = float(np.sum(b * b)); ab = float(np.sum(a * b))
    dice = 2.0 * ab / (aa + bb) if (aa > 1e-12 and bb > 1e-12) else 0.0
    cos = ab / np.sqrt(aa * bb) if (aa > 1e-12 and bb > 1e-12) else 0.0
    return dict(centered_dice=cd, dice=float(dice), cosine=float(cos),
                aa=aa, bb=bb, ab=ab, energy_ratio=float(np.sqrt(bb / max(aa, 1e-12))))


def support_score(info_native, info_swap, sigma=2.0):
    """Support/confidence-map-only control (no edge map)."""
    a = _blur(info_native['conf'] * info_native['valid'], sigma)
    b = _blur(info_swap['conf'] * info_swap['valid'], sigma)
    cd, diag = centered_dice_from_maps(a, b)
    return dict(centered_dice=cd, **diag)


def spatial_control_scores(E_native, E_swap, sigma=2.0, seed=0, shifts=((4, 6), (-5, 7))):
    """Spatial controls on the FINAL smoothed fields (blur first, then destroy space):
    preserve smoothed histogram/energy + fixed non-cyclic shifts, same evaluation grid."""
    a = _blur(E_native, sigma)
    b = _blur(E_swap, sigma)
    rng = np.random.RandomState(seed)
    flat = b.reshape(-1).copy(); rng.shuffle(flat)
    b_shuf = flat.reshape(b.shape)
    cd_shuf, _ = centered_dice_from_maps(a, b_shuf)
    outs = []
    H, W = b.shape
    for dy, dx in shifts:
        bs = np.zeros_like(b)
        y0s = max(0, dy); y1s = min(H, H + dy); x0s = max(0, dx); x1s = min(W, W + dx)
        y0d = max(0, -dy); y1d = min(H, H - dy); x0d = max(0, -dx); x1d = min(W, W - dx)
        if y1s > y0s and x1s > x0s:
            bs[y0d:y0d + (y1s - y0s), x0d:x0d + (x1s - x0s)] = b[y0s:y1s, x0s:x1s]
        cd, _ = centered_dice_from_maps(a, bs)
        outs.append(cd)
    return dict(shuffle_cd=float(cd_shuf), shift_mean_cd=float(np.mean(outs)), shift_cds=[float(x) for x in outs])


def swapview_scores(T_s2t, P_source, Q_target, E_s, info_s, E_t, info_t, Ks, Kt, H, W,
                    stride=4, radius=2, sigma=2.0, seed=0):
    """T_s2t maps source camera -> target camera (cloud->image is inv(T_s2t)).
    Returns source-view, target-view and symmetric centered-Dice scores + controls.
    """
    T = np.asarray(T_s2t, np.float64)
    T_c2i = np.linalg.inv(T)
    Q_in_s = Q_target @ T_c2i[:3, :3].T + T_c2i[:3, 3]
    E_ts, info_ts = rendered_field(Q_in_s, Ks, H, W, stride=stride, radius=radius)
    s_src = edge_score_pair(E_s, E_ts, sigma=sigma)
    P_in_t = P_source @ T[:3, :3].T + T[:3, 3]
    E_st, info_st = rendered_field(P_in_t, Kt, H, W, stride=stride, radius=radius)
    s_tgt = edge_score_pair(E_t, E_st, sigma=sigma)
    out = dict(source=s_src, target=s_tgt,
               sym_cd=0.5 * (s_src['centered_dice'] + s_tgt['centered_dice']),
               sym_cos=0.5 * (s_src['cosine'] + s_tgt['cosine']),
               min_cd=min(s_src['centered_dice'], s_tgt['centered_dice']),
               support_source=support_score(info_s, info_ts, sigma=sigma),
               support_target=support_score(info_t, info_st, sigma=sigma),
               spatial_source=spatial_control_scores(E_s, E_ts, sigma=sigma, seed=seed),
               spatial_target=spatial_control_scores(E_t, E_st, sigma=sigma, seed=seed),
               meta_ts=dict(support_frac=info_ts['support_frac'], spacing=info_ts['spacing']),
               meta_st=dict(support_frac=info_st['support_frac'], spacing=info_st['spacing']))
    out['support_cd'] = 0.5 * (out['support_source']['centered_dice'] + out['support_target']['centered_dice'])
    out['spatial_shuffle_cd'] = 0.5 * (out['spatial_source']['shuffle_cd'] + out['spatial_target']['shuffle_cd'])
    out['spatial_shift_cd'] = 0.5 * (out['spatial_source']['shift_mean_cd'] + out['spatial_target']['shift_mean_cd'])
    return out


def structural_points_from_depth(D, K, stride=4, conf_map=None, conf_ratio=3.5):
    """D1-D3 native edge weights + 3D points at coarse stride grid (no fill)."""
    edge, feat, conf_s, vc_s = edge_field(D, K, stride=stride, conf_ratio=conf_ratio, conf_map=conf_map)
    vc = feat['vc']
    X = feat['X'][vc].astype(np.float64)
    w = edge[vc].astype(np.float64)
    return X, w, edge, feat


def project_edge_points(X_cam, w, K, H, W, stride=4):
    """Project weighted structural points in a camera frame to a coarse edge map
    using full-res z-buffer visibility and block max pooling (no thresholds)."""
    X_cam = np.asarray(X_cam, np.float64); w = np.asarray(w, np.float64)
    nH = (H + stride - 1) // stride; nW = (W + stride - 1) // stride
    out = np.zeros((nH * stride, nW * stride), np.float64)
    if len(X_cam) == 0:
        return np.zeros((nH, nW), np.float64)
    z = X_cam[:, 2]; ok = np.isfinite(X_cam).all(1) & (z > 1e-6) & np.isfinite(w)
    X_cam = X_cam[ok]; w = w[ok]; z = z[ok]
    if len(z) == 0:
        return np.zeros((nH, nW), np.float64)
    u = np.round(K[0, 0] * X_cam[:, 0] / z + K[0, 2]).astype(np.int64)
    v = np.round(K[1, 1] * X_cam[:, 1] / z + K[1, 2]).astype(np.int64)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u = u[inb]; v = v[inb]; z = z[inb]; w = w[inb]
    if len(z) == 0:
        return np.zeros((nH, nW), np.float64)
    ix = v * W + u
    zmap = np.full(H * W, np.inf, np.float64)
    np.minimum.at(zmap, ix, z)
    vis = z <= zmap[ix] + 1e-6
    wmap = np.zeros(H * W, np.float64)
    np.maximum.at(wmap, ix[vis], w[vis])
    wmap = wmap.reshape(H, W)
    out[:H, :W] = wmap
    # block max (for edges) over stride x stride cells
    padH = nH * stride - H; padW = nW * stride - W
    if padH or padW:
        out = np.pad(out, ((0, padH), (0, padW)), mode='constant')
    out = out.reshape(nH, stride, nW, stride).max(axis=(1, 3))
    return out


def projection_swap_scores(T_s2t, X_s, w_s, X_t, w_t, E_s, E_t, Ks, Kt, H, W, stride=4, sigma=2.0):
    """Control: project precomputed native structural edge points into the swapped view
    (no per-candidate D1-D3 re-estimation), then same centered-Dice comparison."""
    T = np.asarray(T_s2t, np.float64); T_c2i = np.linalg.inv(T)
    Xt_in_s = X_t @ T_c2i[:3, :3].T + T_c2i[:3, 3]
    E_ts = project_edge_points(Xt_in_s, w_t, Ks, H, W, stride=stride)
    Xs_in_t = X_s @ T[:3, :3].T + T[:3, 3]
    E_st = project_edge_points(Xs_in_t, w_s, Kt, H, W, stride=stride)
    ss = edge_score_pair(E_s, E_ts, sigma=sigma)
    st = edge_score_pair(E_t, E_st, sigma=sigma)
    return dict(source=ss, target=st,
                sym_cd=0.5 * (ss['centered_dice'] + st['centered_dice']),
                min_cd=min(ss['centered_dice'], st['centered_dice']))


def source_view_score(T_s2t, Q_target, E_s, info_s, K, H, W, stride=4, radius=2, sigma=2.0):
    """Fast inference score for F1: only render target cloud into source camera view
    and compare source-view edge maps; no target-view render, no controls."""
    T = np.asarray(T_s2t, np.float64); T_c2i = np.linalg.inv(T)
    Qs = Q_target @ T_c2i[:3, :3].T + T_c2i[:3, 3]
    E_ts, info_ts = rendered_field(Qs, K, H, W, stride=stride, radius=radius)
    sc = edge_score_pair(E_s, E_ts, sigma=sigma)
    return dict(source_centered_dice=sc['centered_dice'], source_cosine=sc['cosine'],
                support_frac=float(info_ts['support_frac']))
