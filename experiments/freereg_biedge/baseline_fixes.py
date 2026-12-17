"""P0-1: solver / evaluation / split baseline repairs (training-free, GT only in eval)."""
import pickle
import json
from pathlib import Path
from itertools import combinations
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
OUT = ROOT / 'output/freereg_biedge'
OUT.mkdir(parents=True, exist_ok=True)


def kabsch_dirs(a, b, w=None):
    """Wahba rotation for unit directions (uncentered): R a_i ~= b_i."""
    if w is None:
        w = np.ones(len(a))
    H = (a * w[:, None]).T @ b
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ D @ U.T


def _weighted_centroid(X, w):
    w = np.asarray(w, float)
    sw = float(w.sum())
    if sw <= 0:
        raise ValueError('weights must have positive sum')
    return (X * w[:, None]).sum(0) / sw


def kabsch_points(A, B, w=None):
    """Correct point-set Kabsch: weighted centroids removed first.

    Zero-weight points must not affect the rotation; weights are normalized.
    """
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if w is None:
        w = np.ones(len(A), float)
    w = np.asarray(w, float)
    if len(A) != len(B) or len(w) != len(A) or w.sum() <= 0:
        raise ValueError('kabsch_points: invalid shapes/weights')
    w = w / w.sum()  # normalization makes solution invariant to weight scale
    Ac = A - _weighted_centroid(A, w)
    Bc = B - _weighted_centroid(B, w)
    return kabsch_dirs(Ac, Bc, w)


def umeyama_points(A, B, estimate_scale=True, w=None):
    """Weighted similarity transform: B ~= s R A + t (weighted centroids)."""
    A = np.asarray(A, float); B = np.asarray(B, float)
    if w is None:
        w = np.ones(len(A), float)
    w = np.asarray(w, float)
    if w.sum() <= 0:
        raise ValueError('weights must have positive sum')
    w = w / w.sum()  # unit-sum weights: no absolute epsilon bias on scale
    Ac = A - _weighted_centroid(A, w)
    Bc = B - _weighted_centroid(B, w)
    R = kabsch_dirs(Ac, Bc, w)
    if estimate_scale:
        num = float(np.sum(w[:, None] * Bc * (Ac @ R.T)))
        den = float(np.sum(w[:, None] * Ac * Ac))
        if den <= 1e-12:
            raise ValueError('degenerate point variance')
        s = num / den
    else:
        s = 1.0
    t = _weighted_centroid(B, w) - s * (_weighted_centroid(A, w) @ R.T)
    return R, t, s


def load_camera_intrinsics(scene, src, tgt, rgb_shape, depth_shape):
    """Per-pair intrinsics from the dataset calibration files, resized to the
    actual image resolution (never hard-coded across scenes/resolutions).

    Source: rgb_intrinsic.txt for source RGB/DA3 depth (1296x968 in ScanNet
    pairs here but matched to the actual image size by explicit scaling).
    Target: dpt_intrinsic.txt for target depth (640x480).
    """
    base = ROOT / 'data/scannet' / scene / 'query'

    def _read(fn):
        K = np.loadtxt(base / fn)
        return np.asarray(K, float).reshape(3, 3)

    def _fit(K, shape, ref_hw):
        H, W = shape[:2]
        rh, rw = ref_hw
        K = K.copy()
        if (H, W) != (rh, rw):
            K[0, 0] *= W / rw; K[1, 1] *= H / rh
            K[0, 2] *= W / rw; K[1, 2] *= H / rh
        return K

    Ks = _fit(_read('rgb_intrinsic.txt'), rgb_shape, (968, 1296))
    Kt = _fit(_read('dpt_intrinsic.txt'), depth_shape, (480, 640))
    return Ks, Kt


def pose_err(T_gt, T, s=1.0):
    """Rotation error (deg), translation error (m), scale error."""
    T_gt = np.asarray(T_gt, float); T = np.asarray(T, float)
    R = T_gt[:3, :3].T @ (T[:3, :3] / max(s, 1e-9))
    rre = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    rte = float(np.linalg.norm(T_gt[:3, 3] - T[:3, 3]))
    return rre, rte


def synthetic_kabsch_test(seed=0):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    t = np.array([2.5, -1.2, 4.0])
    A = rng.normal(size=(12, 3)) * 1.5 + np.array([0.5, 0.2, 3.0])
    B = A @ Q.T + t
    # old uncentered (buggy) vs fixed centered
    R_old = kabsch_dirs(A, B)
    R_new = kabsch_points(A, B)
    t_new = B.mean(0) - A.mean(0) @ R_new.T
    rot_old = float(np.degrees(np.arccos(np.clip((np.trace(R_old.T @ Q) - 1) / 2, -1, 1))))
    rot_new = float(np.degrees(np.arccos(np.clip((np.trace(R_new.T @ Q) - 1) / 2, -1, 1))))
    trans_new = float(np.linalg.norm(t_new - t))
    # similarity scale test
    Bs = 0.73 * (A @ Q.T) + t
    Rs, ts, ss = umeyama_points(A, Bs)
    rot_s = float(np.degrees(np.arccos(np.clip((np.trace(Rs.T @ Q) - 1) / 2, -1, 1))))
    return dict(rot_err_uncentered_deg=rot_old, rot_err_centered_deg=rot_new,
                trans_err_centered_m=trans_new,
                sim_scale=float(ss), sim_rot_err_deg=rot_s,
                sim_trans_err_m=float(np.linalg.norm(ts - t)))


def gt_motion(T):
    T = np.asarray(T, float)
    rot = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))
    trans = float(np.linalg.norm(T[:3, 3]))
    return rot, trans


def audit_identity(entries):
    I = np.eye(4)
    rows = []
    for i, e in enumerate(entries):
        T = np.asarray(e['gt'], float)
        rot, trans = gt_motion(T)
        rre, rte = pose_err(T, I)
        rows.append(dict(pair=i, name=e.get('pair'), gt_rot=rot, gt_trans=trans,
                         id_rre=rre, id_rte=rte,
                         id_RR_official=bool(rre < 20 and rte < 0.5),
                         id_RR_strict=bool(rre < 5 and rte < 0.2)))
    return dict(n=len(rows),
                identity_RR_official=int(sum(r['id_RR_official'] for r in rows)),
                identity_RR_strict=int(sum(r['id_RR_strict'] for r in rows)),
                rows=rows)


def assets_available(scene, src, tgt):
    da3 = ROOT / 'output/freereg_da3/strict-full-scannet' / scene / 'zoe' / f'{src}.depth.gen.npy'
    rgb = ROOT / 'data/scannet' / scene / 'query' / f'{src}.color.png'
    dep = ROOT / 'data/scannet' / scene / 'query' / f'{tgt}.dense.depth.png'
    es = ROOT / 'output/freereg_creasepnp/edgeviz' / f'src_edges_{scene}_{src}.npz'
    et = ROOT / 'output/freereg_creasepnp/edgeviz' / f'tgt_labels_{scene}_{tgt}.npz'
    return da3.exists() and rgb.exists() and dep.exists() and es.exists() and et.exists()


def build_split_manifest():
    """Audit old adjacent-frame split; freeze non-adjacent large-baseline split
    from full cache by GT motion + asset availability (+ scene holdout).
    Selection uses dataset/motion rules only, NOT method performance.
    """
    old = pickle.load(open(ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl', 'rb'))['scannet']
    full = pickle.load(open(ROOT / 'output/matchanything/full_cache_roma_scannet.pkl', 'rb'))['scannet']
    old_audit = audit_identity(old)
    cand = []
    for i, e in enumerate(full):
        sc, src, tgt = e['pair']
        if not assets_available(sc, src, tgt):
            continue
        rot, trans = gt_motion(e['gt'])
        try:
            gap = abs(int(src) - int(tgt))
        except Exception:
            gap = -1
        cand.append(dict(cache_index=i, pair=e['pair'], scene=sc, src=src, tgt=tgt,
                         gt_rot=round(rot, 2), gt_trans=round(trans, 3),
                         frame_gap=gap, gt=e['gt']))
    asset_pairs = cand
    # non-adjacent & large-baseline rule (frozen): frame gap >= 2 and
    # (rotation >= 20 deg or translation >= 0.5 m)
    large = [c for c in asset_pairs
             if c['frame_gap'] >= 2 and (c['gt_rot'] >= 20 or c['gt_trans'] >= 0.5)]
    # by-scene holdout: 3 scenes dev (first 3 alphabetically), rest test
    scenes = sorted({c['scene'] for c in large})
    dev_scenes = scenes[:max(1, len(scenes) // 2)]
    dev = [c for c in large if c['scene'] in dev_scenes]
    test = [c for c in large if c['scene'] not in dev_scenes]
    new_audit_all = audit_identity([{'gt': c['gt'], 'pair': c['pair']} for c in large])
    large_clean = [{k: v for k, v in c.items() if k != 'gt'} for c in large]
    old_audit_clean = {k: v for k, v in old_audit.items() if k != 'rows'}
    old_audit_clean['rows'] = old_audit['rows']
    new_audit_clean = {k: v for k, v in new_audit_all.items() if k != 'rows'}
    new_audit_clean['rows'] = new_audit_all['rows']
    manifest = dict(
        rule=dict(asset='DA3+RGB+depth+edge labels exist',
                  frame_gap_min=2, motion='gt_rot>=20deg OR gt_trans>=0.5m',
                  holdout='scene-level alphabetical half dev/test; no method performance'),
        old_split=dict(n=len(old), audit=old_audit_clean),
        asset_available_n=len(asset_pairs),
        new_nontrivial_all=dict(n=len(large), audit=new_audit_clean, entries=large_clean),
        dev_scenes=dev_scenes,
        dev_pairs=[dict(cache_index=c['cache_index'], pair=c['pair'],
                        gt_rot=c['gt_rot'], gt_trans=c['gt_trans'], frame_gap=c['frame_gap'])
                   for c in dev],
        test_pairs=[dict(cache_index=c['cache_index'], pair=c['pair'],
                         gt_rot=c['gt_rot'], gt_trans=c['gt_trans'], frame_gap=c['frame_gap'])
                    for c in test],
    )
    return manifest


def load_cache_pair(source='full', cache_index=3473):
    if source == 'full':
        data = pickle.load(open(ROOT / 'output/matchanything/full_cache_roma_scannet.pkl', 'rb'))['scannet']
    elif source == 'old':
        data = pickle.load(open(ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl', 'rb'))['scannet']
    else:
        data = pickle.load(open(source, 'rb'))['scannet']
    return data[cache_index]


if __name__ == '__main__':
    res = synthetic_kabsch_test()
    print('Kabsch synthetic:', json.dumps(res, indent=1))
    man = build_split_manifest()
    print('old split identity official RR:', man['old_split']['audit']['identity_RR_official'],
          '/', man['old_split']['n'])
    print('new nontrivial all n=', man['new_nontrivial_all']['n'],
          'identity official RR=', man['new_nontrivial_all']['audit']['identity_RR_official'])
    print('dev scenes', man['dev_scenes'], 'dev n', len(man['dev_pairs']),
          'test n', len(man['test_pairs']))
    json.dump(dict(kabsch_synthetic=res, manifest=man),
              open(OUT / 'baseline_audit.json', 'w'), indent=1)
    print('saved', OUT / 'baseline_audit.json')
