"""Image-side key-structure edge extraction using GPT prompt list + SAM3
(object contour -> B, wall/floor region boundary -> C, major vertices -> J)
validated/lifted by DA3 predicted depth + DA3 25px normals.

NO dense depth on image side, NO GT pose, NO manual annotations/edges.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import cv2
from scipy import ndimage as ndi
from experiments.freereg_biedge.edge_depth_v2 import moment_normals_valid
from experiments.freereg_coarsepose import cloud_utils as CU

ROOT = Path('/home/data/return/paper_exam/FreeReg')
SAM3_DIR = ROOT / 'output/freereg_coarsepose/sam3'

CFG = dict(
    image_normal_win=25,
    smooth_sigma=1.5,
    normal_sigma=1.5,
    border_margin=4.0,
    min_mask_area=200,
    max_objects=10,
    max_regions=6,
    per_object_pts=10,
    per_region_pts=10,
    source_max_points=260,
    dedupe_px=3.0,
    depth_jump_thr=0.10,
    crease_deg_thr=20.0,
    da3_win=25,
)

REGION_WORDS = ('wall', 'floor', 'ceiling', 'ground')


def _is_region(prompt):
    p = str(prompt).lower()
    return any(w in p for w in REGION_WORDS)


def _norm_smooth(D, valid, sigma):
    Dv = np.where(valid, D, 0.0).astype(np.float32)
    num = cv2.GaussianBlur(Dv * valid.astype(np.float32), (0, 0), sigma)
    den = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
    return np.where(valid & (den > 1e-3), num / np.maximum(den, 1e-6), 0.0).astype(np.float32)


def load_sam3_keyedges(scene, src):
    d = SAM3_DIR / scene / src
    meta_p = d / 'sam3_meta.json'; mask_p = d / 'sam3_masks.npz'
    if not meta_p.exists() or not mask_p.exists():
        raise FileNotFoundError(f'missing keyedge SAM3 cache: {d}')
    meta = json.load(open(meta_p))
    masks = np.load(mask_p)['masks']
    return masks, meta


def select_instances(masks, meta, cfg=None):
    c = dict(CFG, **(cfg or {}))
    det = meta.get('detections', [])
    objs, regs = [], []
    for i, d in enumerate(det):
        if i >= len(masks):
            break
        area = int(masks[i].sum())
        if area < int(c['min_mask_area']):
            continue
        score = float(d.get('score', 0.0))
        item = dict(idx=i, key=f"{str(d.get('prompt'))}#{i}",
                    prompt=str(d.get('prompt')), score=score, area=area,
                    is_region=_is_region(d.get('prompt', '')),
                    mask=masks[i])
        (regs if item['is_region'] else objs).append(item)
    keyf = lambda z: z['score'] * np.sqrt(max(z['area'], 1))
    objs.sort(key=lambda z: -keyf(z))
    regs.sort(key=lambda z: -keyf(z))
    objs = objs[:int(c['max_objects'])]
    regs = regs[:int(c['max_regions'])]
    return regs + objs


def _contour_tangent(cnt, idx, D, valid, K, radius=5):
    N = len(cnt); P = []
    for k in range(-radius, radius + 1):
        u, v = cnt[(idx + k) % N]
        p, _, _ = CU.strict_ray_point(D, valid, K, float(u), float(v))
        if p is not None:
            P.append(p)
    if len(P) < 2:
        return None
    return CU.tangent_from_points(np.stack(P))


def _classify(jump, dih, is_region, cfg):
    if jump > float(cfg['depth_jump_thr']):
        return 'B'
    if dih >= float(cfg['crease_deg_thr']):
        return 'C'
    # no geometric evidence -> weak/unknown P (do not default object to B)
    return 'P'


def build_image_cloud(assets, scene, src, cfg=None):
    c = dict(CFG, **(cfg or {}))
    t0 = time.time()
    D = np.asarray(assets['Ds'], np.float32).copy()
    valid = np.isfinite(D) & (D > 0.1)
    if D.shape[:2] != assets['source_rgb'].shape[:2]:
        raise ValueError(f'DA3 depth shape {D.shape} != source RGB {assets["source_rgb"].shape[:2]}')
    K = np.asarray(assets['Ks'], float)
    H, W = D.shape
    Dsm = _norm_smooth(D, valid, float(c['smooth_sigma']))
    N, plan, supp, X = moment_normals_valid(Dsm, valid, K, win=int(c['image_normal_win']))
    dot = np.sum(N * X, axis=2)
    N[(dot > 0) & valid] *= -1.0
    Ns = np.zeros_like(N)
    for k in range(3):
        Ns[..., k] = cv2.GaussianBlur(N[..., k] * valid.astype(np.float32),
                                      (0, 0), float(c['normal_sigma']))
    Ns /= np.maximum(np.linalg.norm(Ns, axis=2, keepdims=True), 1e-9)
    Ns[~valid] = 0.0

    masks, meta = load_sam3_keyedges(scene, src)
    instances = select_instances(masks, meta, c)
    records = []
    n_masks_used = 0; n_corners = 0; n_contour = 0
    contour_cache = []
    # instance boundary masks for T-junction detection (near another SAM3 boundary)
    inst_edges = []
    for ins in instances:
        m = ins['mask'].astype(np.uint8)
        er = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=1)
        inst_edges.append(((m > 0) & ~(er > 0)).astype(np.uint8))

    def _add_record(u, v, idx, cnt, is_region, inst, kind, source_kind):
        nonlocal n_corners, n_contour
        if not (c['border_margin'] <= u < W - c['border_margin'] and
                c['border_margin'] <= v < H - c['border_margin']):
            return False
        p, ui, vi = CU.strict_ray_point(D, valid, K, u, v)
        if p is None:
            return False
        tang = _contour_tangent(cnt, idx, D, valid, K, radius=5)
        if tang is None:
            tang = _contour_tangent(cnt, idx, D, valid, K, radius=10)
        if tang is None:
            return False
        Ncnt = len(cnt)
        p1 = np.asarray(cnt[(idx - 2) % Ncnt], float); p2 = np.asarray(cnt[(idx + 2) % Ncnt], float)
        t2d = p2 - p1
        if np.linalg.norm(t2d) < 1e-6:
            t2d = np.array([1.0, 0.0])
        ns, nm = CU.sample_normals_side(Ns, valid, u, v, tangent_uv=t2d, max_k=3)
        dih = CU.dihedral(ns) if len(ns) else 0.0
        jump = CU.depth_jump_sides(D, valid, u, v, tangent_uv=t2d, offs=(3.0, 6.0))
        typ = _classify(jump, dih, is_region, c)
        cand_type = 'C' if is_region else 'B'
        # local contour turn + T-junction vs another selected instance boundary
        Nc_ = len(cnt)
        a4 = np.asarray(cnt[(idx - 4) % Nc_], float); b4 = np.asarray(cnt[(idx + 4) % Nc_], float)
        v1 = np.asarray([u, v], float) - a4; v2 = b4 - np.asarray([u, v], float)
        n1 = np.linalg.norm(v1); n2 = np.linalg.norm(v2)
        turn = float(np.degrees(np.arccos(np.clip(
            (v1 @ v2) / max(n1 * n2, 1e-9), -1, 1)))) if n1 > 1e-6 and n2 > 1e-6 else 0.0
        is_T = False
        ui_, vi_ = int(round(u)), int(round(v))
        y0, y1 = max(0, vi_ - 4), min(H, vi_ + 5)
        x0, x1 = max(0, ui_ - 4), min(W, ui_ + 5)
        for j_ins, e in enumerate(inst_edges):
            if j_ins == inst.get('_sel_idx', -1):
                continue
            if e[y0:y1, x0:x1].any():
                is_T = True; break
        if kind == 'corner':
            struct = 'corner'
        elif is_T:
            struct = 'T'
        elif turn >= 30.0:
            struct = 'corner'
        else:
            struct = 'mid'
        records.append(dict(
            struct=struct, plane_id=str(inst['key']),
            uv=[float(u), float(v)], x=p, u=tang, type=typ,
            kind=kind, dihedral=float(dih), depth_jump=float(jump),
            side_normals=ns, side_mask=nm,
            edge_id=f"sam3:{inst['key']}:{kind}:{idx}",
            source_kind=source_kind, sam3_prompt=inst['prompt'],
            sam3_instance=inst['key'], sam3_rel=('region_boundary' if is_region else
                                                ('major_vertex' if kind == 'corner' else 'object_contour')),
            cand_type=cand_type, score=float(inst['score']), area=int(inst['area']),
        ))
        if kind == 'corner': n_corners += 1
        else: n_contour += 1
        return True

    # prepare contours and vertices
    prepared = []
    for _si, inst in enumerate(instances):
        inst['_sel_idx'] = _si
    for inst in instances:
        m = inst['mask'].astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        cnt_obj = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cnt_obj) < 60:
            continue
        cnt = cnt_obj[:, 0, :].astype(float)
        per = cv2.arcLength(cnt_obj, True)
        eps = max(3.0, 0.025 * per)
        major = cv2.approxPolyDP(cnt_obj, eps, True).reshape(-1, 2).astype(float)
        prepared.append((inst, cnt, major))

    # 1) major vertices J (priority), deduped
    used = []
    for inst, cnt, major in prepared:
        for j, (u, v) in enumerate(major):
            if len(records) >= int(c['source_max_points']):
                break
            if any(np.hypot(u - q[0], v - q[1]) < float(c['dedupe_px']) for q in used):
                continue
            # nearest contour index
            cdist = np.linalg.norm(cnt - np.array([u, v]), axis=1)
            idx = int(np.argmin(cdist))
            if _add_record(float(u), float(v), idx, cnt, inst['is_region'], inst, 'corner', 'sam3_major_vertex'):
                used.append((float(u), float(v)))
    # 2) contour edge points (object B / region C candidates)
    for inst, cnt, major in prepared:
        if len(records) >= int(c['source_max_points']):
            break
        n_pts = int(c['per_region_pts'] if inst['is_region'] else c['per_object_pts'])
        if len(cnt) <= 3:
            continue
        idxs = np.linspace(0, len(cnt) - 1, min(n_pts, len(cnt))).astype(int)
        added = 0
        for idx in idxs:
            if len(records) >= int(c['source_max_points']):
                break
            u, v = cnt[int(idx)]
            if any(np.hypot(u - q[0], v - q[1]) < float(c['dedupe_px']) for q in used):
                continue
            sk = 'sam3_region_boundary' if inst['is_region'] else 'sam3_object_contour'
            if _add_record(float(u), float(v), int(idx), cnt, inst['is_region'], inst, 'mid', sk):
                used.append((float(u), float(v))); added += 1
        if added > 0:
            n_masks_used += 1

    cloud = CU.package_cloud(records, max_side=3)
    # selected SAM3 mask boundary mask (for optional edge-alignment validation)
    edge_mask = np.zeros((H, W), bool)
    ker = np.ones((3, 3), np.uint8)
    for inst in instances:
        m = inst['mask'].astype(np.uint8)
        er = cv2.erode(m, ker, iterations=1)
        edge_mask |= (m > 0) & ~(er > 0)
    info = dict(
        image_time_s=time.time() - t0,
        n_points=len(records), n_sam3_major_corners=n_corners, n_sam3_contour=n_contour,
        n_masks_available=len(meta.get('detections', [])), n_masks_selected=len(instances),
        n_masks_used=n_masks_used,
        n_type_B=int(sum(1 for r in records if r['type'] == 'B')),
        n_type_C=int(sum(1 for r in records if r['type'] == 'C')),
        n_type_P=int(sum(1 for r in records if r['type'] == 'P')),
        n_region=int(sum(1 for r in records if r['source_kind'] == 'sam3_region_boundary' or
                         (r['source_kind'] == 'sam3_major_vertex' and _is_region(r['sam3_prompt'])))),
        prompts=meta.get('prompts', []), gpt_fallback=bool(meta.get('gpt_fallback', False)),
        gpt_model=meta.get('gpt_model'),
    )
    maps = dict(D=D, valid=valid, N=Ns, Dsm=Dsm, K=K, plan=plan, edge_mask=edge_mask)
    return cloud, info, maps
