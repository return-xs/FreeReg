"""Cross-modal bidirectional structure-edge loop v1.1 (training-free, conditional pose H).

Fixes after Codex review:
- self-built pose/scale from source SAM3 corners + target depth-plane corners (self_pose.py);
- source prior label render priority + small-hole-only fill (no full fill_holes);
- T->S verification uses target depth agreement + target skeleton, classifies
  geometry_supported / depth_consistent_no_boundary / conflict / not_visible;
  subpixel signed normal-gradient contour residual r_loc;
- source-aware background merge with component-level protected boundaries and
  merged-plane residual revalidation;
- normals refit on final hybrid depth;
- raw plane support ancestry restored before edge filtering (target-only branch works);
- loop state consistent: verify -> update prior -> filter in same round;
- optional skip internal corner computation + cached source projection.
No training, no GT in method (GT only read by separate evaluation/diagnostic).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from experiments.freereg_biedge.depth_plane_target import (
    reconstruct_target_depth, edge_geometry_valid)
from experiments.freereg_biedge.edge_depth_v2 import (
    extract_edges_v2, corners_from_edges_and_junctions)

ROOT = Path('/home/data/return/paper_exam/FreeReg')
KEY_OBJECTS = ('table', 'chair', 'whiteboard', 'computer desk', 'monitor')


from experiments.freereg_biedge.self_pose import (
    decompose_similarity, transform_pts, inverse_transform_pts)


# --------------------------------------------------------------------------
# source prior rendering into target view
# --------------------------------------------------------------------------
def _zbuffer_splat(Xt: np.ndarray, valid: np.ndarray, Kt: np.ndarray,
                   H: int, W: int) -> Dict:
    z = Xt[..., 2]
    uv = Xt @ Kt.T
    u = uv[..., 0] / np.maximum(uv[..., 2], 1e-9)
    v = uv[..., 1] / np.maximum(uv[..., 2], 1e-9)
    ok = valid & np.isfinite(Xt).all(-1) & (z > 0.2) & (z < 8.0) & \
         (u >= 0) & (u < W - 0.5) & (v >= 0) & (v < H - 0.5)
    ys, xs = np.nonzero(ok)
    zz = z[ok]
    ui = np.round(u[ok]).astype(np.int64)
    vi = np.round(v[ok]).astype(np.int64)
    t_idx = vi * W + ui
    order = np.argsort(zz, kind='stable')
    t_sorted = t_idx[order]
    uniq, first = np.unique(t_sorted, return_index=True)
    src_flat = (ys[order] * Xt.shape[1] + xs[order]).astype(np.int64)
    owner_flat = src_flat[first]
    owner = np.full(H * W, -1, np.int64)
    owner[uniq] = owner_flat
    zbuf = np.zeros(H * W, np.float64)
    zbuf[uniq] = zz[order][first]
    return dict(uniq=uniq, owner=owner.reshape(H, W),
                zbuf=zbuf.reshape(H, W),
                owner_src_flat=owner, owner_idx=uniq)


def _mask_best_per_prompt(meta: Dict, masks: np.ndarray) -> Dict[str, Dict]:
    best = {}
    for i, d in enumerate(meta['detections']):
        k = d['prompt']
        if k not in best or d['score'] > best[k]['score']:
            best[k] = dict(score=float(d['score']), idx=i)
    for k, v in best.items():
        v['mask'] = masks[v['idx']]
    return best


def _fill_small_holes(mask: np.ndarray, max_area: int = 80) -> np.ndarray:
    """Fill only small interior holes (keep large occlusion/gap holes)."""
    inv = ~mask
    lab, n = ndi.label(inv)
    if n == 0:
        return mask.copy()
    out = mask.copy()
    sizes = ndi.sum(inv, lab, range(1, n + 1))
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    for i, s in enumerate(sizes, start=1):
        if i in border or s > max_area:
            continue
        out[lab == i] = True
    return out


def render_source_prior(Ds: np.ndarray, Ks: np.ndarray,
                        meta: Dict, masks: np.ndarray,
                        T: np.ndarray, Kt: np.ndarray,
                        target_hw: Tuple[int, int],
                        object_names: Tuple[str, ...] = KEY_OBJECTS,
                        band_px: int = 8) -> Dict:
    H, W = target_hw
    from experiments.freereg_multiedge.common import backproject
    X = backproject(Ds.astype(np.float32), Ks)
    Xt = transform_pts(X.reshape(-1, 3), T).reshape(X.shape)
    valid = np.isfinite(Ds) & (Ds > 0)
    zb = _zbuffer_splat(Xt, valid, Kt, H, W)
    owner = zb['owner']
    zbuf = zb['zbuf']
    best = _mask_best_per_prompt(meta, masks)
    order = sorted(best.items(), key=lambda kv: -kv[1]['score'])
    label_names = [k for k, _ in order]
    label_of_prompt = {k: i for i, k in enumerate(label_names)}
    # priority: highest score fills first and is NOT overwritten by lower score
    own_flat = owner.ravel() >= 0
    own_pos = np.nonzero(own_flat)[0]
    own_m = owner.ravel()[own_flat]
    label_flat = np.full(H * W, -1, np.int16)
    for k in label_names:
        m = best[k]['mask']
        vals = m.ravel()[own_m]
        todo = own_pos[vals & (label_flat[own_pos] < 0)]
        label_flat[todo] = label_of_prompt[k]
    label_t = label_flat.reshape(H, W)
    obj_masks: Dict[str, np.ndarray] = {}
    obj_masks_raw: Dict[str, np.ndarray] = {}
    obj_bounds: Dict[str, np.ndarray] = {}
    prior_boundary = np.zeros((H, W), bool)
    for k in object_names:
        if k not in best:
            continue
        m = best[k]['mask']
        ren_flat = np.zeros(H * W, bool)
        ren_flat[own_pos] = m.ravel()[own_m]
        ren_raw = ren_flat.reshape(H, W)
        obj_masks_raw[k] = ren_raw
        ren = ndi.binary_closing(ren_raw, structure=np.ones((3, 3)))
        ren = _fill_small_holes(ren, max_area=80)
        er = ndi.binary_erosion(ren, structure=np.ones((3, 3)))
        bd = ren & ~er
        obj_masks[k] = ren
        obj_bounds[k] = bd
        prior_boundary |= bd
    if prior_boundary.any():
        src_bdist = ndi.distance_transform_edt(~prior_boundary).astype(np.float32)
    else:
        src_bdist = np.full((H, W), 1e6, np.float32)
    return dict(label_t=label_t, label_names=label_names,
                obj_masks=obj_masks, obj_masks_raw=obj_masks_raw,
                obj_bounds=obj_bounds, prior_boundary=prior_boundary,
                src_bdist=src_bdist, src_depth=zbuf.astype(np.float32),
                coverage=float(len(zb['uniq']) / (H * W)),
                best_masks=best, band_px=band_px,
                owner=owner)


# --------------------------------------------------------------------------
# Branch T->S: verify/localize source edges with target geometry + source RGB
# --------------------------------------------------------------------------
def prepare_t2s_cache(meta: Dict, masks: np.ndarray, source_rgb: np.ndarray,
                      Ds: np.ndarray, Ks: np.ndarray) -> Dict:
    from experiments.freereg_multiedge.common import backproject
    Hs, Ws = Ds.shape
    Xs = backproject(Ds.astype(np.float32), Ks)
    best = _mask_best_per_prompt(meta, masks)
    gray = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.8)
    sdf_grad = {}
    bounds = {}
    for k, d in best.items():
        m = d['mask']
        er = ndi.binary_erosion(m, structure=np.ones((3, 3)))
        bd = m & ~er
        by, bx = np.nonzero(bd)
        inb = (by > 5) & (by < Hs - 6) & (bx > 5) & (bx < Ws - 6)
        by, bx = by[inb], bx[inb]
        bounds[k] = (by, bx)
        # outward normal from signed distance field gradient
        sdf = ndi.distance_transform_edt(m) - ndi.distance_transform_edt(~m)
        gy_, gx_ = np.gradient(sdf.astype(np.float32))
        sdf_grad[k] = (gx_.astype(np.float32), gy_.astype(np.float32))
    return dict(Xs=Xs, gray=gray, best=best, bounds=bounds,
                sdf_grad=sdf_grad, Hs=Hs, Ws=Ws)


def branch_t2s_verify_source(meta: Dict, masks: np.ndarray,
                             source_rgb: np.ndarray,
                             Ds: np.ndarray, Ks: np.ndarray,
                             T: np.ndarray, Kt: np.ndarray,
                             D_target: np.ndarray,
                             skeleton_target: np.ndarray,
                             support_band_px: float = 8.0,
                             verify_thr: float = 0.20,
                             cache: Optional[Dict] = None) -> Dict:
    """Verify source contours against target geometry + depth consistency and
    measure signed normal-gradient contour localization residual r_loc."""
    Hs, Ws = Ds.shape
    Ht, Wt = skeleton_target.shape
    if cache is None:
        cache = prepare_t2s_cache(meta, masks, source_rgb, Ds, Ks)
    Xs = cache['Xs']
    gray = cache['gray']
    tdist_target = (ndi.distance_transform_edt(~skeleton_target).astype(np.float32)
                    if skeleton_target.any() else np.full((Ht, Wt), 1e6, np.float32))
    out = {}
    for k, d in cache['best'].items():
        by, bx = cache['bounds'][k]
        if len(by) == 0:
            out[k] = dict(n_boundary=0, n_inview=0, visible_frac=0.0,
                          target_supported_frac=0.0, depth_agree_frac=0.0,
                          status='not_visible_in_target', verified=False,
                          prior_active=False, r_loc_mean_px=0.0,
                          r_loc_valid_frac=0.0, r_loc_std_px=0.0)
            continue
        P = Xs[by, bx]
        Pt = transform_pts(P, T)
        uv = Pt @ Kt.T
        u = uv[:, 0] / np.maximum(uv[:, 2], 1e-9)
        v = uv[:, 1] / np.maximum(uv[:, 2], 1e-9)
        inview = (Pt[:, 2] > 0.2) & (Pt[:, 2] < 8.0) & \
                 (u >= 0) & (u < Wt - 0.5) & (v >= 0) & (v < Ht - 0.5)
        n_in = int(inview.sum())
        if n_in:
            yi = np.round(v[inview]).astype(int)
            xi = np.round(u[inview]).astype(int)
            dd = tdist_target[yi, xi]
            geom_frac = float(np.mean(dd <= support_band_px))
            zt = D_target[yi, xi]
            zp = Pt[inview, 2]
            tol_d = np.maximum(0.12, 0.08 * np.maximum(zt, 0.1))
            valid_z = zt > 0
            if valid_z.any():
                agree = np.zeros_like(zt, bool)
                agree[valid_z] = np.abs(zp[valid_z] - zt[valid_z]) <= tol_d[valid_z]
                depth_agree = float(agree.mean())
            else:
                depth_agree = 0.0
        else:
            geom_frac = 0.0; depth_agree = 0.0
        visible_frac = float(n_in / len(by))
        geom_ok = geom_frac >= verify_thr
        depth_ok = depth_agree >= 0.50
        if visible_frac < 0.10:
            status = 'not_visible_in_target'
        elif geom_ok and depth_ok:
            status = 'geometry_supported'
        elif geom_ok:
            status = 'geometry_supported_depth_conflict'
        elif depth_ok:
            status = 'depth_consistent_no_boundary'
        else:
            status = 'unsupported'
        # subpixel signed normal-gradient residual r_loc
        gx_s, gy_s = cache['sdf_grad'][k]
        nx = gx_s[by, bx].astype(np.float64)
        ny = gy_s[by, bx].astype(np.float64)
        nn = np.hypot(nx, ny); good = nn > 1e-6
        nx = np.where(good, nx / np.maximum(nn, 1e-9), 0.0)
        ny = np.where(good, ny / np.maximum(nn, 1e-9), 0.0)
        # sample gray along normal at offsets -3..3, step max(1, len/2000)
        step = max(1, len(by) // 2000)
        sel = np.arange(0, len(by), step)
        offs = np.arange(-3, 4, dtype=np.float64)
        shifts, peaks = [], []
        for idx in sel:
            if not good[idx]:
                continue
            xs_ = bx[idx] + nx[idx] * offs
            ys_ = by[idx] + ny[idx] * offs
            prof = ndi.map_coordinates(gray, [ys_, xs_], order=1, mode='nearest')
            der = np.diff(prof)  # 6 intervals; peak position between samples
            j = int(np.argmax(np.abs(der)))
            # parabolic sub-sample refinement on |der|
            a = abs(der[j])
            denom = 1.0
            delta = 0.0
            if 0 < j < len(der) - 1:
                b0 = abs(der[j - 1]); b2 = abs(der[j + 1])
                den = (b0 - 2 * a + b2)
                if abs(den) > 1e-6:
                    delta = np.clip(0.5 * (b0 - b2) / den, -0.5, 0.5)
            t_peak = 0.5 * (offs[j] + offs[j + 1]) + delta
            # significance: peak derivative relative to profile range
            rng = float(prof.max() - prof.min())
            if rng > 15.0:
                shifts.append(t_peak); peaks.append(a / max(rng, 1e-6))
        shifts = np.asarray(shifts, dtype=float)
        out[k] = dict(
            n_boundary=int(len(by)), n_inview=n_in,
            visible_frac=visible_frac,
            target_supported_frac=geom_frac,
            depth_agree_frac=depth_agree,
            status=status,
            verified=bool(status in ('geometry_supported',
                                     'geometry_supported_depth_conflict')),
            prior_active=bool(status in ('geometry_supported',
                                         'geometry_supported_depth_conflict',
                                         'depth_consistent_no_boundary')),
            r_loc_mean_px=float(np.mean(np.abs(shifts))) if len(shifts) else 0.0,
            r_loc_std_px=float(np.std(shifts)) if len(shifts) else 0.0,
            r_loc_valid_frac=float(len(shifts) / max(len(sel), 1)),
            rgb_grad_strength=float(np.median(peaks)) if peaks else 0.0)
    return dict(prompts=out, tdist_target=tdist_target,
                support_band_px=support_band_px, verify_thr=verify_thr)


# --------------------------------------------------------------------------
# source-aware target plane-label merge (component-level protected boundaries)
# --------------------------------------------------------------------------
def merge_labels_source_aware(D_rec: np.ndarray, L: np.ndarray,
                              normals: np.ndarray, offsets: np.ndarray,
                              K: np.ndarray, label_layer: np.ndarray,
                              src_bdist: np.ndarray,
                              band_px: float = 8.0,
                              source_support_max: float = 0.25,
                              max_merged_rms: float = 0.08) -> Dict:
    """Merge adjacent same-layer labels with component-level protected-boundary
    checks (no transitive bypass) and merged-plane residual validation."""
    H, W = D_rec.shape
    from experiments.freereg_multiedge.common import backproject
    rays = backproject(np.ones((H, W), np.float32), K).astype(np.float64)
    Xrec = backproject(D_rec, K)
    nlab = len(normals)
    if nlab == 0:
        return dict(L=L, plane_normals=normals, plane_d=offsets,
                    old_to_new=np.zeros(0, np.int32), label_layer=label_layer,
                    merged=[], all_pairs=[], n_before=0, n_after=0)

    def pz(p, ys, xs):
        nr = rays[ys, xs] @ normals[p]
        d = offsets[p] if offsets[p] > 0 else 0.0
        z = np.where(nr > 1e-6, d / np.maximum(nr, 1e-6), np.inf)
        return z

    pair_pix: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray]]] = {}
    Ah, Bh = L[:, :-1], L[:, 1:]
    m = (Ah != Bh) & (Ah >= 0) & (Bh >= 0)
    yy, xx = np.nonzero(m)
    for y, x in zip(yy, xx):
        a, b = int(Ah[y, x]), int(Bh[y, x])
        pair_pix.setdefault((min(a, b), max(a, b)), []).append(
            (np.array([y]), np.array([x + 1])))
    Av, Bv = L[:-1, :], L[1:, :]
    m = (Av != Bv) & (Av >= 0) & (Bv >= 0)
    yy, xx = np.nonzero(m)
    for y, x in zip(yy, xx):
        a, b = int(Av[y, x]), int(Bv[y, x])
        pair_pix.setdefault((min(a, b), max(a, b)), []).append(
            (np.array([y + 1]), np.array([x])))

    entries = []
    for (a, b), chunks in sorted(pair_pix.items()):
        if label_layer[a] != label_layer[b]:
            continue
        ys_ = np.concatenate([c[0] for c in chunks])
        xs_ = np.concatenate([c[1] for c in chunks])
        ang = float(np.degrees(np.arccos(np.clip(
            abs(float(normals[a] @ normals[b])), -1.0, 1.0))))
        za = pz(a, ys_, xs_); zb = pz(b, ys_, xs_)
        ok = np.isfinite(za) & np.isfinite(zb)
        med_diff = float(np.median(np.abs(za[ok] - zb[ok]))) if ok.any() else 0.0
        src_sup = float(np.mean(src_bdist[ys_, xs_] <= band_px))
        layer = int(label_layer[a])
        if layer == 1:
            allowed = (ang < 10.0) and (med_diff < 0.06)
            protected = False
        else:
            allowed = (ang < 15.0) and (med_diff < 0.12)
            protected = src_sup > source_support_max
        entries.append(dict(key=(a, b), a=a, b=b, angle=ang,
                            med_diff=med_diff, src_support=src_sup,
                            layer=layer, allowed=bool(allowed),
                            protected=bool(protected)))
    protected_set = {e['key'] for e in entries if e['protected']}
    parent = list(range(nlab))
    members = {i: {i} for i in range(nlab)}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    def has_protected_cross(compA, compB):
        for x in members[compA]:
            for y in members[compB]:
                key = (min(x, y), max(x, y))
                if key in protected_set:
                    return True
        return False

    def merged_rms(comp):
        mask = np.isin(L, list(members[comp])) & (D_rec > 0)
        pts = Xrec[mask]
        if len(pts) < 3:
            return 0.0
        pts = pts[::max(1, len(pts) // 3000)]
        c0 = pts.mean(0); Q = pts - c0
        _, _, vt = np.linalg.svd(Q, full_matrices=False)
        n = vt[2]
        return float(np.sqrt(np.mean((Q @ n) ** 2)))

    merged_log = []
    for e in entries:
        e = dict(e); e['merged'] = False
        if e['allowed'] and not e['protected']:
            ra, rb = find(e['a']), find(e['b'])
            if ra != rb and not has_protected_cross(ra, rb):
                # tentative union + residual validation
                old_members = set(members[ra])
                members[ra] |= members[rb]
                rms = merged_rms(ra)
                if rms <= max_merged_rms:
                    parent[rb] = ra
                    members.pop(rb, None)
                    e['merged'] = True
                    e['merged_rms'] = rms
                else:
                    members[ra] = old_members
                    e['merged_rms'] = rms
                    e['rejected_residual'] = True
        merged_log.append(e)

    roots = [find(i) for i in range(nlab)]
    used = sorted(set(roots[int(v)] for v in np.unique(L[L >= 0])))
    remap = {r: i for i, r in enumerate(used)}
    Lm = np.full_like(L, -1)
    val = L >= 0
    Lm[val] = [remap[roots[int(v)]] for v in L[val]]
    Lm = Lm.astype(np.int32)
    old_to_new = np.full(nlab, -1, np.int32)
    for i in range(nlab):
        if roots[i] in remap:
            old_to_new[i] = remap[roots[i]]
    new_layer = np.zeros(len(used), np.int8)
    for old_i in range(nlab):
        if old_to_new[old_i] >= 0:
            new_layer[old_to_new[old_i]] = label_layer[old_i]
    new_normals, new_offsets = [], []
    for r in used:
        new_id = remap[r]
        mask = (Lm == new_id) & (D_rec > 0)
        pts = Xrec[mask]
        if len(pts) >= 3:
            c0 = pts.mean(0); Q = pts - c0
            _, _, vt = np.linalg.svd(Q[::max(1, len(pts) // 5000)],
                                     full_matrices=False)
            n = vt[2] / (np.linalg.norm(vt[2]) + 1e-12)
            d = float(n @ c0)
            if d < 0:
                n, d = -n, -d
            new_normals.append(n.astype(np.float64)); new_offsets.append(d)
        else:
            mem = [i for i in range(nlab) if roots[i] == r]
            new_normals.append(np.asarray(normals[mem[0]], np.float64))
            new_offsets.append(float(offsets[mem[0]]))
    return dict(L=Lm, plane_normals=np.stack(new_normals),
                plane_d=np.array(new_offsets, np.float64),
                old_to_new=old_to_new, label_layer=new_layer,
                merged=merged_log, n_before=nlab, n_after=len(used),
                n_merged_pairs=sum(1 for e in merged_log if e['merged']))


def refit_planes_from_depth(D: np.ndarray, L: np.ndarray, K: np.ndarray,
                            old_normals: np.ndarray,
                            old_offsets: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    from experiments.freereg_multiedge.common import backproject
    X = backproject(D, K)
    ns, ds = [], []
    max_angle = 0.0
    for lab in range(len(old_normals)):
        mask = (L == lab) & (D > 0)
        pts = X[mask]
        if len(pts) >= 20:
            pts = pts[::max(1, len(pts) // 5000)]
            c0 = pts.mean(0); Q = pts - c0
            _, _, vt = np.linalg.svd(Q, full_matrices=False)
            n = vt[2] / (np.linalg.norm(vt[2]) + 1e-12)
            d = float(n @ c0)
            if d < 0:
                n, d = -n, -d
            ang = float(np.degrees(np.arccos(np.clip(
                abs(float(n @ old_normals[lab])), -1, 1))))
            max_angle = max(max_angle, ang)
            ns.append(n); ds.append(d)
        else:
            ns.append(old_normals[lab]); ds.append(old_offsets[lab])
    return np.stack(ns), np.array(ds, np.float64), max_angle


def annotate_raw_plane_support(edges: List[Dict], Lm: np.ndarray,
                               raw_px_ids_by_label: Dict[int, np.ndarray],
                               W: int, radius_px: float = 3.0) -> None:
    """Restore raw plane inlier ancestry fraction for every edge before filtering."""
    H = Lm.shape[0]
    trees = {}
    for lab, ids in raw_px_ids_by_label.items():
        if ids is None or len(ids) == 0:
            continue
        yy = (ids // W).astype(np.float64)
        xx = (ids % W).astype(np.float64)
        trees[int(lab)] = cKDTree(np.stack([yy, xx], 1))
    for e in edges:
        px = np.asarray(e.get('fit_px_ids', ()), np.int64).ravel()
        if px.size == 0:
            e['raw_plane_support_frac'] = 0.0
            e['raw_verified'] = False
            continue
        yy, xx = px // W, px % W
        labs = Lm[yy, xx]
        labs = labs[labs >= 0]
        uniq_labs = sorted(set(int(v) for v in np.unique(labs))) if labs.size else []
        q = np.stack([yy, xx], 1).astype(np.float64)
        best = np.full(len(px), np.inf)
        for lab in uniq_labs:
            if lab in trees:
                dd, _ = trees[lab].query(q, k=1)
                best = np.minimum(best, dd)
        frac = float(np.mean(best <= radius_px)) if np.isfinite(best).any() else 0.0
        e['parent_plane_ids'] = uniq_labs
        e['plane_label'] = int(np.bincount(labs).argmax()) if labs.size else -1
        e['raw_plane_support_frac'] = frac
        e['raw_verified'] = bool(frac >= 0.25)


def filter_target_edges(edges: List[Dict], src_bdist: np.ndarray,
                        band_px: float = 8.0,
                        c_frac_min: float = 0.40,
                        b_min_len: float = 0.05) -> Tuple[List[Dict], Dict]:
    H, W = src_bdist.shape
    kept = []
    stats = dict(before=len(edges), dropped=0)
    for e in edges:
        px = np.asarray(e.get('fit_px_ids', ()), np.int64).ravel()
        if px.size == 0:
            stats['dropped'] += 1; continue
        yy, xx = px // W, px % W
        d = src_bdist[yy, xx]
        frac_band = float(np.mean(d <= band_px))
        med = float(np.median(d))
        typ = e['type']
        raw_sup = float(e.get('raw_plane_support_frac', 0.0))
        length = float(e['length'])
        if typ == 'B':
            keep = length >= b_min_len
        else:
            keep = (frac_band >= c_frac_min) or \
                   (raw_sup >= 0.5 and length >= 0.15)
        if not keep:
            stats['dropped'] += 1; continue
        e = dict(e)
        e['source_prior_dist_med'] = med
        e['source_prior_frac_band'] = frac_band
        source_ev = frac_band >= c_frac_min
        target_ev = (raw_sup >= 0.25) or (typ == 'B' and length >= b_min_len)
        e['cross_modal_support'] = ('both_supported' if source_ev and target_ev
                                    else ('target_only' if target_ev
                                          else 'source_only'))
        kept.append(e)
    kept.sort(key=lambda e: -e['length'])
    for i, e in enumerate(kept):
        e['id'] = i
    stats['after'] = len(kept)
    stats['by_type_after'] = {t: sum(1 for e in kept if e['type'] == t) for t in 'BCP'}
    return kept, stats


def run_cross_modal_loop(raw_depth: np.ndarray, Kt: np.ndarray,
                         Dt: np.ndarray,
                         Ds: np.ndarray, Ks: np.ndarray,
                         source_rgb: np.ndarray,
                         sam3_meta: Dict, sam3_masks: np.ndarray,
                         T_pose: np.ndarray,
                         n_rounds: int = 2,
                         view_ns: str = 'target10_cross_modal') -> Dict:
    t0 = time.time()
    H, W = raw_depth.shape
    rec = reconstruct_target_depth(raw_depth, Kt, view_ns=view_ns)
    D_rec, L0 = rec['D_rec'], rec['L']
    N0, d0 = rec['plane_normals'], rec['plane_d']
    layer0 = rec['label_layer']
    src_render = render_source_prior(Ds, Ks, sam3_meta, sam3_masks, T_pose,
                                     Kt, (H, W), KEY_OBJECTS, band_px=8)
    src_bdist = src_render['src_bdist']
    src_cache = prepare_t2s_cache(sam3_meta, sam3_masks, source_rgb, Ds, Ks)
    verified_prompts: List[str] = []
    active_prompts: List[str] = []
    log = []
    last = {}
    for rnd in range(n_rounds):
        t_r = time.time()
        mg = merge_labels_source_aware(D_rec, L0, N0, d0, Kt, layer0,
                                      src_bdist, band_px=8.0)
        Lm, Nm0 = mg['L'], mg['plane_normals']
        new_layer = mg['label_layer']
        # Hybrid depth: near layer keeps raw-plane reconstruction; background
        # uses upstream dense depth (provenance completed_upstream).
        D_hyb = D_rec.copy()
        lay_pix = np.where(Lm >= 0, new_layer[np.clip(Lm, 0, len(new_layer) - 1)], 0)
        near_pix = (Lm >= 0) & (lay_pix == 1)
        bg_pix = (Lm >= 0) & (lay_pix == 2)
        use_dense = bg_pix & np.isfinite(Dt) & (Dt > 0)
        D_hyb[use_dense] = Dt[use_dense]
        # refit normals on final hybrid depth
        Nm, dm, normal_change = refit_planes_from_depth(D_hyb, Lm, Kt, Nm0, mg['plane_d'])
        edges_raw, _, info = extract_edges_v2(
            D_hyb, Kt, L=Lm, plane_normals=Nm, is_source=False,
            max_edges=160, raw_valid=np.zeros((H, W), bool), raw_depth=None,
            view_ns=view_ns, compute_corners=False)
        edges_raw = [e for e in edges_raw if edge_geometry_valid(e, D_hyb, Kt)]
        # ---- T->S verify on current target geometry -> update source prior ----
        ver = branch_t2s_verify_source(
            sam3_meta, sam3_masks, source_rgb, Ds, Ks, T_pose, Kt,
            D_hyb, info['skeleton'], support_band_px=8.0, verify_thr=0.20,
            cache=src_cache)
        verified_prompts = [k for k in KEY_OBJECTS
                            if ver['prompts'].get(k, {}).get('verified', False)]
        active_prompts = [k for k in KEY_OBJECTS
                          if ver['prompts'].get(k, {}).get('prior_active', False)]
        pb = np.zeros((H, W), bool)
        for k in active_prompts:
            if k in src_render['obj_bounds']:
                pb |= src_render['obj_bounds'][k]
        if pb.any():
            src_bdist = ndi.distance_transform_edt(~pb).astype(np.float32)
        else:
            pb = np.zeros((H, W), bool)
            src_bdist = np.full((H, W), 1e6, np.float32)
        # ---- raw ancestry + filter with updated same-round prior ----
        raw_ids = {}
        old_to_new = mg['old_to_new']
        for old_lab, ids in rec.get('plane_raw_px_ids', {}).items():
            if 0 <= old_lab < len(old_to_new):
                nl = int(old_to_new[old_lab])
                if nl >= 0:
                    raw_ids.setdefault(nl, []).append(ids)
        raw_ids = {k: np.concatenate(v) for k, v in raw_ids.items()}
        annotate_raw_plane_support(edges_raw, Lm, raw_ids, W)
        edges, fstats = filter_target_edges(edges_raw, src_bdist, band_px=8.0,
                                            c_frac_min=0.40)
        for e in edges:
            lab = int(e.get('plane_label', -1))
            lay = int(new_layer[lab]) if 0 <= lab < len(new_layer) else 0
            if lay == 1:
                e['geometry_origin'] = 'raw_depth_plane_reconstruction'
                e['depth_component'] = 'near_plane_raw_reconstruction'
            elif lay == 2:
                e['geometry_origin'] = 'upstream_dense_background_hybrid'
                e['depth_component'] = 'background_dense_completed_upstream'
            else:
                e['geometry_origin'] = 'mixed_or_unknown'
                e['depth_component'] = 'mixed_or_unknown'
            e['boundary_origin'] = 'reconstructed_label_boundary'
            e['provenance'] = 'completed_upstream'
            e['cross_modal_geometry'] = e['depth_component']
        corners = corners_from_edges_and_junctions(
            edges, info['skeleton'], D_hyb, Kt)
        eids = {e['id'] for e in edges}
        corners = [dict(c, geometry_origin='filtered_edge_intersection_or_junction',
                        boundary_origin='reconstructed_label_boundary')
                   for c in corners
                   if set(c.get('edge_ids', [])) <= eids and c.get('degree', 0) >= 2]
        log.append(dict(round=rnd + 1,
                        labels_before=mg['n_before'], labels_after=mg['n_after'],
                        merged_pairs=mg['n_merged_pairs'],
                        edges_raw=len(edges_raw), edges_kept=len(edges),
                        corners=len(corners),
                        verified_prompts=verified_prompts,
                        active_prompts=active_prompts,
                        edge_stats=fstats,
                        max_normal_change_deg=normal_change,
                        source_verify={k: {kk: vv for kk, vv in v.items() if kk != 'mask'}
                                       for k, v in ver['prompts'].items()},
                        time_s=time.time() - t_r))
        last = dict(D_hyb=D_hyb, Lm=Lm, Nm=Nm, dm=dm, mg=mg, edges=edges,
                    corners=corners, info=info, source_verify=ver,
                    verified_prompts=verified_prompts,
                    active_prompts=active_prompts, prior_boundary=pb,
                    src_bdist=src_bdist)
    total_time = time.time() - t0
    return dict(rec=rec, source_render=src_render,
                verified_prompts=last['verified_prompts'],
                active_prompts=last['active_prompts'],
                prior_boundary=last['prior_boundary'],
                src_bdist=last['src_bdist'],
                D_final=last['D_hyb'], L_final=last['Lm'],
                plane_normals_final=last['Nm'], plane_d_final=last['dm'],
                edges=last['edges'], corners=last['corners'],
                edge_info=last['info'], source_verify=last['source_verify'],
                merge_final=last['mg'], rounds=log,
                total_time=total_time, pose_T=T_pose)
