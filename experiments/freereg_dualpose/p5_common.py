"""P5 final-architecture pilot common utilities (training-free, no GT inference).

Includes deterministic target original-point ID z-buffer, raw-RoMa dense readout
(no match_threshold / no attenuate_cert / no out-of-range certainty zeroing),
correspondence sampling, group-level fit/verification split, threshold-free
multi-hypothesis robust solver (no triplet cheirality filter, no inlier threshold),
continuous verification energy, local correspondence refinement, and v2 metrics.
GT is read only by offline evaluation functions.
"""
from __future__ import annotations
import hashlib, json, math, sys
from pathlib import Path
import numpy as np, cv2, torch
from scipy import ndimage as ndi

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
BASE = {
    '7scenes': ROOT / 'output/freereg_coarsepose/7scenes',
    'scannet': ROOT / 'output/freereg_coarsepose/scannet_2d3d',
}
MANIFEST = {
    '7scenes': ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json',
    'scannet': ROOT / 'output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json',
}
COMPARE = {
    '7scenes': BASE['7scenes'] / 'compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json',
    'scannet': BASE['scannet'] / 'compare_scannet_test_overlap50_agreement_v2_conf_adap_v2.json',
}
PRED = {
    '7scenes': BASE['7scenes'] / 'TF_GLOBAL_CONF_ADAP_V2.json',
    'scannet': BASE['scannet'] / 'TF_GLOBAL_CONF_ADAP_V2.json',
}
OUT = ROOT / 'output/freereg_dualpose'
P5_ROOTS = OUT / 'p5_runs'

def load_manifest(ds):
    return json.load(open(MANIFEST[ds]))['pairs']

def get_pairs90():
    meta = json.load(open(OUT / 'p5_pairs90.json'))
    mans = {ds: {p['pair_id']: p for p in load_manifest(ds)} for ds in ('7scenes','scannet')}
    rows = []
    for x in meta['pairs']:
        p = dict(mans[x['dataset']][x['pair_id']])
        p['dataset'] = x['dataset']; p['block'] = x['block']; p['scene'] = x['scene']
        rows.append(p)
    return rows

def get_K(ds, row):
    if ds == '7scenes':
        return np.array([[585.0, 0, 320.0], [0, 585.0, 240.0], [0, 0, 1.0]], np.float64)
    K = np.loadtxt(row['intrinsics'], dtype=np.float64)
    return K.reshape(3, 3)

def paths(ds, row):
    base = BASE[ds]
    img = row['image_file']; cloud = row['cloud_file']
    return dict(
        base=base,
        source_rgb=row['source_rgb'],
        source_da3=base / 'da3' / img.replace('.png', '.npy'),
        source_depth_gt=row['source_depth_gt'],
        target_cloud=row['target_cloud'],
        target_depth=base / 'target_depth' / cloud.replace('.npy', '.depth.npy'),
        src_struct=base / 'structural_cache/src' / img.replace('.png', '.npz'),
        tgt_struct=base / 'structural_cache/tgt_conf_adap_v2' / cloud.replace('.npy', '.npz'),
    )

def render_depth_ids(C, K, H=480, W=640, radius=2):
    """Deterministic two-pass z-buffer: min depth per pixel, then lowest original ID at min depth."""
    C = np.asarray(C, np.float64)
    if C.ndim != 2 or C.shape[1] != 3:
        raise ValueError('cloud shape')
    ok = np.isfinite(C).all(1) & (C[:, 2] > 0.0)
    ids = np.where(ok)[0]; C = C[ok]
    if len(C) == 0:
        return np.zeros((H, W), np.float32), np.full((H, W), -1, np.int64), np.zeros((H, W), bool)
    z = C[:, 2]
    u = np.round(K[0, 0] * C[:, 0] / z + K[0, 2]).astype(np.int64)
    v = np.round(K[1, 1] * C[:, 1] / z + K[1, 2]).astype(np.int64)
    offs = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
            if dy * dy + dx * dx <= radius * radius]
    zb = np.full(H * W, np.inf, np.float64)
    for dy, dx in offs:
        vv = v + dy; uu = u + dx
        m = (vv >= 0) & (vv < H) & (uu >= 0) & (uu < W)
        if m.any():
            np.minimum.at(zb, vv[m] * W + uu[m], z[m])
    zb = zb.reshape(H, W)
    idm = np.full(H * W, np.iinfo(np.int64).max, np.int64)
    for dy, dx in offs:
        vv = v + dy; uu = u + dx
        m = (vv >= 0) & (vv < H) & (uu >= 0) & (uu < W)
        if not m.any():
            continue
        vv2 = vv[m]; uu2 = uu[m]; zz = z[m]; ii = ids[m]
        win = zz <= zb[vv2, uu2] + 1e-9
        if win.any():
            np.minimum.at(idm, vv2[win] * W + uu2[win], ii[win])
    idm = idm.reshape(H, W)
    idm[idm == np.iinfo(np.int64).max] = -1
    support = np.isfinite(zb)
    if support.any():
        inds = ndi.distance_transform_edt(~support, return_distances=False, return_indices=True)
        depth = zb[tuple(inds)].astype(np.float32)
    else:
        depth = np.zeros((H, W), np.float32)
    return depth, idm, support

# ---------------- raw RoMa dense readout ----------------
def raw_dense_forward(roma, img0_u8, img1_u8, device):
    """Raw symmetric RoMa dense readout, bypassing wrapper thresholds/sampling and
    attenuate_cert/low-res clamp/out-of-range certainty zeroing/flow clamp.

    Returns flow_ab (normalized target coords, HxWx2, raw unclipped),
    cert_logits_ab (HxW raw logits; sigmoid gives continuous weights).
    Inputs are C-order RGB uint8 images (source, target/render/edge image).
    Image resize/padding is exactly resized-by-longest-edge-and-stretch at 560,
    then optional upsample at 864 (frozen model config).
    """
    from roma.utils.utils import resize_by_longest_edge_and_stretch
    def to_tensor(img):
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().to(device) / 255.0
    x0 = to_tensor(img0_u8); x1 = to_tensor(img1_u8)
    hs0, ws0 = roma.h_resized, roma.w_resized
    use_amp = str(device).startswith('cuda')
    ctx = torch.autocast('cuda', dtype=torch.float16) if use_amp else torch.no_grad()
    with torch.no_grad():
        if use_amp:
            with torch.autocast('cuda', dtype=torch.float16):
                imA = resize_by_longest_edge_and_stretch(x0, hs0)
                imB = resize_by_longest_edge_and_stretch(x1, hs0)
                corresps = roma.forward_symmetric({'im_A': imA[None], 'im_B': imB[None]})
                if getattr(roma, 'upsample_preds', False):
                    finest = corresps[1]
                    hs, ws = roma.upsample_res
                    imA2 = resize_by_longest_edge_and_stretch(x0, hs)
                    imB2 = resize_by_longest_edge_and_stretch(x1, hs)
                    sf = math.sqrt(roma.upsample_res[0] * roma.upsample_res[1] /
                                   (roma.w_resized * roma.h_resized))
                    cr = roma.forward_symmetric({'im_A': imA2[None], 'im_B': imB2[None], 'corresps': finest},
                                                upsample=True, batched=True, scale_factor=sf)
                else:
                    cr = corresps
        else:
            imA = resize_by_longest_edge_and_stretch(x0, hs0)
            imB = resize_by_longest_edge_and_stretch(x1, hs0)
            corresps = roma.forward_symmetric({'im_A': imA[None], 'im_B': imB[None]})
            if getattr(roma, 'upsample_preds', False):
                finest = corresps[1]
                hs, ws = roma.upsample_res
                imA2 = resize_by_longest_edge_and_stretch(x0, hs)
                imB2 = resize_by_longest_edge_and_stretch(x1, hs)
                sf = math.sqrt(roma.upsample_res[0] * roma.upsample_res[1] /
                               (roma.w_resized * roma.h_resized))
                cr = roma.forward_symmetric({'im_A': imA2[None], 'im_B': imB2[None], 'corresps': finest},
                                            upsample=True, batched=True, scale_factor=sf)
            else:
                cr = corresps
        flow = cr[1]['flow'].float().cpu().numpy()       # [2,2,H,W] batch: A->B, B->A
        cert = cr[1]['certainty'].float().cpu().numpy()  # [2,1,H,W] raw logits
    flow_ab = np.transpose(flow[0], (1, 2, 0)).astype(np.float32)  # [H,W,2]
    cert_ab = cert[0, 0].astype(np.float32)
    return dict(flow_ab=flow_ab, cert_ab=cert_ab, grid_hw=flow_ab.shape[:2])

def sigmoid_np(x):
    x = np.asarray(x, np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ez = np.exp(x[~pos]); out[~pos] = ez / (1.0 + ez)
    return out

def sample_dense_corr(flow_res, cert_res, img_s, img_t, idmap, budget=5000, seed=0):
    """Fixed-budget probability sampling proportional to sigmoid(raw certainty).
    Domain validity: source/target pixels must be within image bounds (no clamp);
    target pixel must bind an original point ID via idmap support; else null target_id=-1.
    """
    flow = flow_res['flow_ab']; cert = cert_res['cert_ab']
    Hg, Wg = flow.shape[:2]
    wcert = sigmoid_np(cert)
    flat = wcert.reshape(-1)
    s = float(flat.sum())
    k = min(int(budget), flat.size)
    rng = np.random.RandomState(seed)
    out_empty = dict(qid=np.zeros(0, np.int64), u0=np.zeros((0, 2), np.float64), u1=np.zeros((0, 2), np.float64),
                     wcert=np.zeros(0, np.float32), target_id=np.full(0, -1, np.int64),
                     valid=np.zeros(0, bool), null_out=np.zeros(0, bool), sel=np.zeros(0, np.int64),
                     grid_hw=(Hg, Wg), total_mass=s)
    if not np.isfinite(s) or s <= 0:
        return out_empty
    p = flat / s
    sel = rng.choice(flat.size, size=k, replace=False, p=p)
    rows = (sel // Wg).astype(np.int64); cols = (sel % Wg).astype(np.int64)
    xs = np.linspace(-1 + 1.0 / Wg, 1 - 1.0 / Wg, Wg)
    ys = np.linspace(-1 + 1.0 / Hg, 1 - 1.0 / Hg, Hg)
    gx = xs[cols]; gy = ys[rows]
    Hs, Ws = img_s; Ht, Wt = img_t
    u0 = np.stack([(gx + 1) * 0.5 * Ws, (gy + 1) * 0.5 * Hs], 1)
    fxy = flow[rows, cols]
    u1 = np.stack([(fxy[:, 0] + 1) * 0.5 * Wt, (fxy[:, 1] + 1) * 0.5 * Ht], 1)
    in_s = (u0[:, 0] >= 0) & (u0[:, 0] <= Ws - 1) & (u0[:, 1] >= 0) & (u0[:, 1] <= Hs - 1)
    in_t = np.isfinite(u1).all(1) & (u1[:, 0] >= 0) & (u1[:, 0] <= Wt - 1) & (u1[:, 1] >= 0) & (u1[:, 1] <= Ht - 1)
    tids = np.full(k, -1, np.int64)
    if in_t.any():
        ui = np.floor(u1[in_t]).astype(int)
        ui[:, 0] = np.clip(ui[:, 0], 0, Wt - 1); ui[:, 1] = np.clip(ui[:, 1], 0, Ht - 1)
        tids[in_t] = idmap[ui[:, 1], ui[:, 0]]
    valid = in_s & in_t & (tids >= 0)
    null_out = in_s & (~valid)
    qid = rows * Wg + cols
    return dict(qid=qid, u0=u0, u1=u1, wcert=flat[sel].astype(np.float32), target_id=tids,
                valid=valid, null_out=null_out, sel=sel.astype(np.int64), grid_hw=(Hg, Wg), total_mass=s)

# ---------------- fit / verification group split ----------------
def split_folds(corrB, corrC, pair_id):
    """Build connected components over (source query grid cell, target cloud point ID)
    across B and C valid correspondences; assign whole components to fit/verification
    deterministically before any pose proposal. Returns fold arrays (-1 invalid, 0 fit, 1 verif)
    and statistics. Groups cannot cross split.
    """
    entries = []  # (branch, local_idx, qid, tid)
    for br, c in (('B', corrB), ('C', corrC)):
        for li in np.nonzero(c['valid'])[0]:
            entries.append((br, int(li), int(c['qid'][li]), int(c['target_id'][li])))
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    for br, li, qid, tid in entries:
        union(('q', qid), ('t', tid))
    comps = {}
    for br, li, qid, tid in entries:
        r = find(('q', qid))
        comps.setdefault(r, []).append((br, li))
    roots = sorted(comps.keys(), key=lambda r: repr(r))
    seed = int(hashlib.md5(pair_id.encode()).hexdigest()[:8], 16)
    rng = np.random.RandomState(seed)
    rng.shuffle(roots)
    load = [0, 0]; comp_fold = {}
    for r in roots:
        f = 0 if load[0] <= load[1] else 1
        comp_fold[r] = f; load[f] += len(comps[r])
    foldB = np.full(len(corrB['valid']), -1, np.int8)
    foldC = np.full(len(corrC['valid']), -1, np.int8)
    for r, items in comps.items():
        for br, li in items:
            if br == 'B': foldB[li] = comp_fold[r]
            else: foldC[li] = comp_fold[r]
    sizes = [len(v) for v in comps.values()]
    stats = dict(n_valid_B=int(corrB['valid'].sum()), n_valid_C=int(corrC['valid'].sum()),
                 n_comps=len(comps), max_comp=max(sizes) if sizes else 0,
                 fit_n=int((foldB == 0).sum() + (foldC == 0).sum()),
                 verif_n=int((foldB == 1).sum() + (foldC == 1).sum()),
                 fit_B=int((foldB == 0).sum()), verif_B=int((foldB == 1).sum()),
                 fit_C=int((foldC == 0).sum()), verif_C=int((foldC == 1).sum()))
    return foldB, foldC, stats

def combine_corr(corrB, foldB, corrC, foldC, fold, pcd, equal_branch_mass=True):
    """Fixed combined correspondence set (u0,X,w) for a given fold.
    Null/unsupported correspondences are excluded with fixed null rule; no candidate dependence.
    Total mass per non-empty branch is equal (1/2 each) if equal_branch_mass else pooled.
    """
    parts = []
    for c, f in ((corrB, foldB), (corrC, foldC)):
        m = (f == fold)
        if m.any():
            u = c['u0'][m].astype(np.float64)
            X = pcd[c['target_id'][m]].astype(np.float64)
            parts.append((u, X))
    if not parts:
        return (np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0))
    if len(parts) == 1:
        u, X = parts[0]
        return u, X, np.ones(len(u)) / float(len(u))
    if equal_branch_mass:
        us = []; Xs = []; ws = []
        for u, X in parts:
            us.append(u); Xs.append(X); ws.append(np.full(len(u), 0.5 / len(u)))
        return np.concatenate(us, 0), np.concatenate(Xs, 0), np.concatenate(ws, 0)
    else:
        u = np.concatenate([p[0] for p in parts], 0); X = np.concatenate([p[1] for p in parts], 0)
        return u, X, np.ones(len(u)) / float(len(u))

# ---------------- continuous robust pose solver ----------------
def _skew(v):
    z = torch.zeros_like(v[0])
    return torch.stack([torch.stack([z, -v[2], v[1]]),
                        torch.stack([v[2], z, -v[0]]),
                        torch.stack([-v[1], v[0], z])])

def _exp_so3(w):
    th = torch.linalg.norm(w) + 1e-8
    Kx = _skew(w); I = torch.eye(3, device=w.device, dtype=w.dtype)
    return I + torch.sin(th) / th * Kx + (1 - torch.cos(th)) / (th * th) * (Kx @ Kx)

def p3p_loss_t(T, X, u, w, Kt, sigma=16.0, eps_z=0.01, tau_z=0.05, pen_w=10.0):
    R = T[:3, :3]; t = T[:3, 3]
    Xc = X @ R.T + t; z = Xc[:, 2]
    zs = torch.sqrt(z * z + eps_z * eps_z)
    up = Kt[0, 0] * Xc[:, 0] / zs + Kt[0, 2]
    vp = Kt[1, 1] * Xc[:, 1] / zs + Kt[1, 2]
    r2 = (up - u[:, 0]) ** 2 + (vp - u[:, 1]) ** 2
    bar = torch.nn.functional.softplus(-z / tau_z)
    loss = torch.log1p(r2 / (sigma * sigma)) + pen_w * bar * bar
    denom = w.sum().clamp(min=1e-12)
    return (w * loss).sum() / denom

def pose_energy(T, u, X, w, K, sigma=16.0, eps_z=0.01, tau_z=0.05, pen_w=10.0):
    T = np.asarray(T, np.float64)
    if len(u) == 0 or not np.isfinite(T).all():
        return float('inf')
    Xc = X @ T[:3, :3].T + T[:3, 3]; z = Xc[:, 2]
    zs = np.sqrt(z * z + eps_z * eps_z)
    up = K[0, 0] * Xc[:, 0] / zs + K[0, 2]
    vp = K[1, 1] * Xc[:, 1] / zs + K[1, 2]
    r2 = (up - u[:, 0]) ** 2 + (vp - u[:, 1]) ** 2
    bar = np.logaddexp(0.0, -z / tau_z)
    loss = np.log1p(r2 / (sigma * sigma)) + pen_w * bar * bar
    den = float(w.sum())
    if den <= 1e-12 or not np.isfinite(loss).all():
        return float('inf')
    return float((w * loss).sum() / den)

def valid_T(T):
    try:
        T = np.asarray(T, float)
    except Exception:
        return False
    if T.shape != (4, 4) or not np.isfinite(T).all():
        return False
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
        return False
    R = T[:3, :3]
    if np.abs(R.T @ R - np.eye(3)).max() > 1e-3:
        return False
    return abs(np.linalg.det(R) - 1.0) <= 1e-3

def robust_pose_solver_multi(u, X, weights, K, n_triplets=256, n_keep=8, refine_steps=250,
                              sigma=16.0, seed=0, top_out=4, subset_max=768):
    """Threshold-free fixed-budget multi-hypothesis solver.
    P3P proposals on sampled triplets (no cheirality/inlier filtering; unified loss
    handles all points with fixed denominator + continuous negative-depth penalty);
    deterministic subset scores all proposals; top n_keep refined via Adam under the
    same loss; returns top_out (energy, T_cloud2image) sorted ascending.
    """
    u = np.asarray(u, np.float64); X = np.asarray(X, np.float64); weights = np.asarray(weights, np.float64)
    if len(u) < 4 or len(u) != len(X):
        return []
    K = np.asarray(K, np.float64); H, W = 480, 640
    rng = np.random.RandomState(seed); n = len(u)
    img_pts = u.reshape(-1, 1, 2); obj_pts = X.reshape(-1, 1, 3)
    props = []
    for _ in range(int(n_triplets)):
        idx = rng.choice(n, 3, replace=False)
        try:
            ret, rvecs, tvecs = cv2.solveP3P(obj_pts[idx], img_pts[idx], K, None, flags=cv2.SOLVEPNP_P3P)
        except Exception:
            continue
        if not ret or rvecs is None:
            continue
        for rv, tv in zip(rvecs, tvecs):
            R, _ = cv2.Rodrigues(np.asarray(rv, np.float64))
            tv = np.asarray(tv, np.float64).ravel()
            if not np.isfinite(R).all() or not np.isfinite(tv).all():
                continue
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tv
            # no cheirality filter: finite proposal accepted, continuous penalty in loss
            if valid_T(T):
                props.append(T)
    if not props:
        return []
    sub = np.linspace(0, n - 1, min(n, int(subset_max)), dtype=int) if n > subset_max else np.arange(n)
    Xt = torch.tensor(X, dtype=torch.float64); ut = torch.tensor(u, dtype=torch.float64)
    wt = torch.tensor(weights, dtype=torch.float64); Kt = torch.tensor(K, dtype=torch.float64)
    Xs = Xt[sub]; us = ut[sub]; ws = wt[sub]
    scores = []
    for T in props:
        s = p3p_loss_t(torch.tensor(T, dtype=torch.float64), Xs, us, ws, Kt, sigma).item()
        scores.append(s if np.isfinite(s) else float('inf'))
    order = np.argsort(scores)[:int(n_keep)]
    refined = []
    for j in order:
        T0 = props[j]
        rv0, _ = cv2.Rodrigues(T0[:3, :3]); rv0 = rv0.ravel()
        p = torch.tensor(np.concatenate([rv0, T0[:3, 3]]), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([p], lr=0.01)
        Xsf = Xs.float(); usf = us.float(); wsf = ws.float(); Ktf = Kt.float()
        for _ in range(int(refine_steps)):
            opt.zero_grad()
            Tt = torch.eye(4, dtype=torch.float32)
            Tt[:3, :3] = _exp_so3(p[:3]); Tt[:3, 3] = p[3:]
            loss = p3p_loss_t(Tt, Xsf, usf, wsf, Ktf, sigma)
            loss.backward(); opt.step()
        with torch.no_grad():
            T1 = np.eye(4)
            T1[:3, :3] = _exp_so3(p[:3]).detach().cpu().numpy().astype(np.float64)
            T1[:3, 3] = p[3:].detach().cpu().numpy().astype(np.float64)
            s = p3p_loss_t(torch.tensor(T1, dtype=torch.float64), Xs, us, ws, Kt, sigma).item()
        if valid_T(T1) and np.isfinite(s):
            refined.append((float(s), T1))
    refined.sort(key=lambda z: z[0])
    # fixed-budget output: keep top_out refined solutions without similarity-threshold dedup
    return refined[:int(top_out)]

def refine_corr_pose(T0, u, X, w, K, steps=150, lr=0.01, sigma=16.0, subset_max=768):
    """Local pose child optimizing fixed fit-correspondence robust loss only.
    Preserves parent outside function; caller stores both.
    """
    if len(u) < 4 or not valid_T(T0):
        return None
    K = np.asarray(K, np.float64); n = len(u)
    sub = np.linspace(0, n - 1, min(n, int(subset_max)), dtype=int) if n > subset_max else np.arange(n)
    uu = np.asarray(u, np.float64)[sub]; XX = np.asarray(X, np.float64)[sub]; ww = np.asarray(w, np.float64)[sub]
    rv0, _ = cv2.Rodrigues(np.asarray(T0, np.float64)[:3, :3])
    p0 = np.concatenate([rv0.ravel(), np.asarray(T0, np.float64)[:3, 3]])
    p = torch.tensor(p0, dtype=torch.float32, requires_grad=True)
    ut = torch.tensor(uu, dtype=torch.float32); Xt = torch.tensor(XX, dtype=torch.float32)
    wt = torch.tensor(ww, dtype=torch.float32); Kt = torch.tensor(K, dtype=torch.float32)
    opt = torch.optim.Adam([p], lr=float(lr))
    for _ in range(int(steps)):
        opt.zero_grad()
        Tt = torch.eye(4, dtype=torch.float32)
        Tt[:3, :3] = _exp_so3(p[:3]); Tt[:3, 3] = p[3:]
        loss = p3p_loss_t(Tt, Xt, ut, wt, Kt, sigma)
        loss.backward(); opt.step()
    with torch.no_grad():
        T = np.eye(4)
        T[:3, :3] = _exp_so3(p[:3]).detach().cpu().numpy().astype(np.float64)
        T[:3, 3] = p[3:].detach().cpu().numpy().astype(np.float64)
    return T if valid_T(T) else None

# ---------------- offline v2 evaluation helpers (GT used only here) ----------------
def T_gt_cloud2img(row):
    return np.linalg.inv(np.asarray(row['source_pose'], np.float64)) @ np.asarray(row['target_pose'], np.float64)

def rmse_points(points, T_gt, T_est):
    a = points @ T_gt[:3, :3].T + T_gt[:3, 3]
    b = points @ T_est[:3, :3].T + T_est[:3, 3]
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))

def rre_rte(T_gt, T_est):
    Rg = T_gt[:3, :3]; Re = T_est[:3, :3]
    x = 0.5 * (np.trace(Re.T @ Rg) - 1.0)
    rre = float(np.degrees(np.arccos(np.clip(x, -1.0, 1.0))))
    rte = float(np.linalg.norm(T_gt[:3, 3] - T_est[:3, 3]))
    return rre, rte

def eval_pose_est(T_est_cloud2img, row, pcd):
    """Return v2 pose metrics for candidate T_est cloud->image or None/invalid."""
    T_gt = T_gt_cloud2img(row)
    if T_est_cloud2img is None:
        return dict(RR=0, pose_valid=False, RRE=None, RTE=None, rmse=None, bad_pose=True)
    T_est = np.asarray(T_est_cloud2img, np.float64)
    if not valid_T(T_est):
        return dict(RR=0, pose_valid=False, RRE=None, RTE=None, rmse=None, bad_pose=True)
    rmse = rmse_points(pcd, T_gt, T_est)
    rre, rte = rre_rte(T_gt, T_est)
    return dict(RR=int(rmse < 0.1), pose_valid=True, RRE=rre, RTE=rte, rmse=rmse,
                bad_pose=bool(rre >= 5.0 or rte >= 0.1))

def eval_pose_ours(T_ours_img2cloud, row, pcd):
    """Convenience for saved TF_GLOBAL T (image->cloud); converts to T_est cloud->image."""
    if T_ours_img2cloud is None:
        return eval_pose_est(None, row, pcd)
    T = np.asarray(T_ours_img2cloud, np.float64)
    if not valid_T(T):
        return eval_pose_est(None, row, pcd)
    return eval_pose_est(np.linalg.inv(T), row, pcd)

def backproject_uv(uv, d, K):
    return np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * d,
                     (uv[:, 1] - K[1, 2]) / K[1, 1] * d, d], 1)

def ir_fmr_from_corr(u, X, row, K, pcd=None):
    """v2 correspondence metrics for a fixed correspondence set (u source pix, X target 3D).
    num_correspondences: correspondences whose source pixel has valid GT image depth 0<d<=6m.
    """
    d_img = cv2.imread(row['source_depth_gt'], -1)
    if d_img is None:
        return dict(num_corr=len(u), num_corr_ir=0, n_inliers=0, IR=0.0, FMR=0)
    if d_img.ndim == 3:
        d_img = d_img[:, :, 0]
    d_img = d_img.astype(np.float64) / 1000.0
    H, W = d_img.shape[:2]
    if len(u) == 0:
        return dict(num_corr=0, num_corr_ir=0, n_inliers=0, IR=0.0, FMR=0)
    ui = np.floor(u).astype(int)
    ui[:, 0] = np.clip(ui[:, 0], 0, W - 1); ui[:, 1] = np.clip(ui[:, 1], 0, H - 1)
    d = d_img[ui[:, 1], ui[:, 0]]
    m = np.isfinite(d) & (d > 0.0) & (d <= 6.0)
    n_ir = int(m.sum())
    if n_ir == 0:
        return dict(num_corr=int(len(u)), num_corr_ir=0, n_inliers=0, IR=0.0, FMR=0)
    T_gt = T_gt_cloud2img(row)
    x_img = backproject_uv(u[m], d[m], K)
    x_p = X[m] @ T_gt[:3, :3].T + T_gt[:3, 3]
    dist = np.linalg.norm(x_p - x_img, axis=1)
    ins = int(np.sum(dist < 0.05))
    ir = float(ins / n_ir)
    return dict(num_corr=int(len(u)), num_corr_ir=n_ir, n_inliers=ins, IR=ir, FMR=int(ir >= 0.1))

if __name__ == '__main__':
    # self-tests
    C = np.array([[0., 0., 1.0], [0., 0., 2.0]])
    d1, i1, s1 = render_depth_ids(C, np.array([[585., 0, 320.], [0, 585., 240.], [0, 0, 1.]]), 480, 640, 2)
    d2, i2, s2 = render_depth_ids(C[::-1].copy(), np.array([[585., 0, 320.], [0, 585., 240.], [0, 0, 1.]]), 480, 640, 2)
    assert abs(float(d1[240, 320]) - 1.0) < 1e-6 and i1[240, 320] == 0 and i2[240, 320] == 1
    assert np.allclose(d1, d2) and np.array_equal(s1, s2)
    K = np.array([[585., 0, 320.], [0, 585., 240.], [0, 0, 1.]]); X = np.array([[0., 0., 2.0]])
    assert pose_energy(np.eye(4), np.array([[320., 240.]]), X, np.ones(1), K) < 1e-9
    Tb = np.eye(4); Tb[2, 3] = -5.0
    assert pose_energy(Tb, np.array([[320., 240.]]), X, np.ones(1), K) > 1.0
    print('p5_common self-test OK')
