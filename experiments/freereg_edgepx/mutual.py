"""Dual-branch mutual optimization of key-structure edge sampling (EdgePX v2).

Given an initial similarity pose T (source camera -> target camera):
  branch R->T (image/source -> point cloud/target):
      project source key structure points into target dense depth plane;
      snap to nearest compatible target dense-depth/normal structure pixel
      (structure-change edge), re-lift using target dense depth and normals;
  branch T->R (point cloud/target -> image/source):
      project target key structure points (original + induced) back into
      source dense-depth/normal plane; snap to nearest compatible source
      structure pixel (dense skeleton or SAM3 mask contour), re-lift using
      source dense depth and normals;
  keep mutual pairs (source-projected->target snapped and target-projected->
  source snapped with type/normal/tangent compatibility), refit similarity
  from adjusted true 3D points + undirected directions, and let the runner
  apply frozen independent gate + non-degrading commit rule.

No GT, no training, no FreeReg branches/caches.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

from experiments.freereg_edgepx import dense_points as DP
from experiments.freereg_edgepx.pair_match import TYPE_COST, refine_similarity_points_dirs

MUTUAL_CFG = dict(
    snap_radius_px=6.0,
    dedupe_px=5.0,
    rounds=2,
    inlier_dist=0.12,
    inlier_ang_deg=25.0,
    min_fit_pairs=4,
    robust_iters=2,
    max_source_points=180,
    max_target_points=180,
    dir_weight=0.15,
    scale_lo=0.80,
    scale_hi=1.25,
    type_cost_max=0.35,
    min_mutual_pairs=6,
    angle_thr_deg=30.0,
)


def _type_id(t):
    s = str(t)
    return 0 if s == 'B' else (1 if s == 'C' else 2)


def _compat(t1, t2, max_cost=0.35):
    return float(TYPE_COST[_type_id(t1), _type_id(t2)]) <= max_cost + 1e-9



def tangent_angle_deg(R, us, ut):
    """Undirected tangent residual under T: angle between R*u_source and u_target."""
    us = np.asarray(us, float); ut = np.asarray(ut, float)
    ns = float(np.linalg.norm(us)); nt = float(np.linalg.norm(ut))
    if ns < 1e-9 or nt < 1e-9:
        return 1e9
    Ru = np.asarray(R, float) @ (us / ns)
    return float(np.degrees(np.arccos(np.clip(abs(float(Ru @ (ut / nt))), 0, 1))))

def _project_sim(P, T, K):
    Y = np.asarray(P, float) @ np.asarray(T, float)[:3, :3].T + np.asarray(T, float)[:3, 3]
    uv = Y @ K.T
    z = uv[:, 2]
    u = uv[:, 0] / np.maximum(z, 1e-9)
    v = uv[:, 1] / np.maximum(z, 1e-9)
    return Y, u, v, z


def _invert_sim(T):
    sR = np.asarray(T, float)[:3, :3]
    det = np.linalg.det(sR)
    s = max(det ** (1.0 / 3.0), 1e-9)
    R = sR / s
    t = np.asarray(T, float)[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T / s
    Ti[:3, 3] = -R.T @ t / s
    return Ti


class StructureSide:
    """Snappable structure locations for one side.

    If cloud is given (default in EdgePX v2), snap to the sampled structural-
    change keypoints of that side; otherwise fall back to dense skeleton /
    SAM3 contour pixels (ablation path).
    """
    def __init__(self, maps, K, instances=None, is_source=False,
                 sam3_step=2, border=4.0, cloud=None, use_events=False,
                 dense_cfg=None):
        self.maps = maps; self.K = K; self.is_source = is_source
        self.cloud = cloud
        self.instances = instances
        self.dense_cfg = dense_cfg
        H, W = maps['valid'].shape
        self.key_tree = None
        self.events = None
        if use_events:
            ev = DP.collect_event_locations(maps, K, instances=instances,
                                            is_source=is_source,
                                            cfg=self.dense_cfg)
            for ii, e in enumerate(ev):
                e['idx'] = ii
            self.events = ev
            self.ev_uv = (np.asarray([e['uv'] for e in ev], float)
                          if ev else np.zeros((0, 2)))
            self.ev_tree = cKDTree(self.ev_uv) if ev else None
            # optional cloud index for mapping snapped events to sampled keypoints
            if cloud is not None and len(cloud['P']) > 0:
                self.key_uv = np.asarray(cloud['PIX'], float)
                self.key_tree = cKDTree(self.key_uv)
            if ev:
                self.pix = np.zeros((0, 2)); self.tree = None
                return
            use_events = False
            if cloud is None or len(cloud['P']) == 0:
                use_events = True
        if use_events:
            return
        if cloud is not None and len(cloud['P']) > 0:
            self.key_uv = np.asarray(cloud['PIX'], float)
            self.key_P = np.asarray(cloud['P'], float)
            self.key_U = np.asarray(cloud['U'], float)
            self.key_T = np.asarray(cloud['T'], object)
            self.key_NS = np.asarray(cloud['NS'], float)
            self.key_KIND = np.asarray(cloud['KIND'], object)
            self.key_prompt = np.asarray(cloud.get('SAM3_PROMPT', [''] * len(self.key_uv)), object)
            self.key_inst = np.asarray(cloud.get('SAM3_INST', [''] * len(self.key_uv)), object)
            self.key_rel = np.asarray(cloud.get('SAM3_REL', [''] * len(self.key_uv)), object)
            self.key_srckind = np.asarray(cloud.get('SRC_KIND', [''] * len(self.key_uv)), object)
            self.key_edge = np.asarray(cloud.get('E', [''] * len(self.key_uv)), object)
            self.key_tree = cKDTree(self.key_uv)
            self.pix = np.zeros((0, 2)); self.tree = None
            return
        ys, xs = np.nonzero(maps['skel'])
        types = np.array(['B' if maps['skB'][y, x] else 'C'
                          for y, x in zip(ys, xs)], object)
        pix = [np.stack([xs, ys], 1).astype(float)]
        ty = [types]
        extra_meta = [None] * len(ys)
        if is_source and instances:
            for inst in instances:
                m = cv2.resize(inst['mask'].astype(np.uint8), (W, H),
                               interpolation=cv2.INTER_NEAREST)
                cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_NONE)
                if not cnts:
                    continue
                c = max(cnts, key=cv2.contourArea)[:, 0, :]
                sel = c[::max(1, int(sam3_step))]
                sel = sel[(sel[:, 0] >= border) & (sel[:, 0] < W - border) &
                          (sel[:, 1] >= border) & (sel[:, 1] < H - border)]
                if len(sel):
                    pix.append(sel.astype(float))
                    ty.append(np.array(['P'] * len(sel), object))
                    extra_meta.extend([(str(inst['prompt']), str(inst['key']))
                                       for _ in range(len(sel))])
        if pix:
            self.pix = np.concatenate(pix, axis=0)
            self.pix_type = np.concatenate(ty, axis=0)
            self.extra_meta = extra_meta
            self.tree = cKDTree(self.pix)
        else:
            self.pix = np.zeros((0, 2)); self.pix_type = np.zeros(0, object)
            self.extra_meta = []; self.tree = None

    def _event_attr(self, ev, expect_type):
        H, W = self.maps['valid'].shape
        u0, v0 = ev['uv']
        if getattr(self, 'key_tree', None) is not None:
            d, j = self.key_tree.query([u0, v0], k=1)
            if float(d) <= 1.5:
                j = int(j)
                return dict(
                    uv=np.asarray(self.key_uv[j], float),
                    x=np.asarray(self.cloud['P'][j], float),
                    u=np.asarray(self.cloud['U'][j], float),
                    type=str(self.cloud['T'][j]),
                    kind=str(self.cloud['KIND'][j]),
                    dihedral=0.0,
                    side_normals=np.asarray(self.cloud['NS'][j], float),
                    side_mask=np.linalg.norm(self.cloud['NS'][j], axis=1) > 0.5,
                    depth_jump=0.0,
                    edge_id=str(self.cloud['E'][j]),
                    source_kind='mutual_keypoint',
                    sam3_prompt=str(np.asarray(self.cloud.get('SAM3_PROMPT', [''] * len(self.key_uv)), object)[j]),
                    sam3_instance=str(np.asarray(self.cloud.get('SAM3_INST', [''] * len(self.key_uv)), object)[j]),
                    sam3_rel=str(np.asarray(self.cloud.get('SAM3_REL', [''] * len(self.key_uv)), object)[j]),
                    keypoint_idx=j, is_new=False, event_idx=int(ev.get('idx', -1)),
                )
        p, ui, vi = DP._pixel_ray_point(self.maps, u0, v0, self.K)
        if p is None:
            return None
        ptype = str(ev.get('type', 'C'))
        if ev.get('is_sam3'):
            ptype = self._infer_contour_type(ui, vi, p)
        # tangent: local skeleton PCA (strict valid geometry). Do NOT
        # overwrite a legitimate in-plane tangent (z may be ~0 for vertical
        # edges in camera coordinates); skip event if no local edge support.
        tang = DP._local_tangent_3d(self.maps, self.maps['skel'], ui, vi, self.K)
        if tang is None or not np.isfinite(tang).all() or np.linalg.norm(tang) < 1e-6:
            return None
        zt = max(abs(float(tang[2])), 1e-3)
        uv2 = np.array([tang[0] / zt * self.K[0, 0],
                        tang[1] / zt * self.K[1, 1]])
        ns, nmask = DP._sample_side_normals(self.maps, ui, vi, uv2, max_k=3)
        if len(ns) == 0:
            return None
        dih = DP._dihedral_from_normals(ns)
        cidx = None; new = True
        return dict(
            uv=np.array([float(ui), float(vi)]), x=p, u=tang,
            type=ptype, kind=str(ev.get('kind', 'corner')),
            dihedral=float(dih), side_normals=ns, side_mask=nmask,
            depth_jump=0.0, edge_id=str(ev.get('edge_id', '')),
            source_kind=('mutual_keypoint' if cidx is not None else 'mutual_adjusted'),
            sam3_prompt=str(ev.get('sam3_prompt', '')),
            sam3_instance=str(ev.get('sam3_instance', '')),
            sam3_rel=str(ev.get('sam3_rel', '')),
            keypoint_idx=cidx, is_new=bool(new),
        )

    def snap(self, u, v, expect_type, radius, max_cost=0.35,
             attr_cache=None):
        """Find nearest compatible structure keypoint/pixel and attributes."""
        if getattr(self, 'ev_tree', None) is not None:
            idxs = self.ev_tree.query_ball_point([u, v], radius)
            if not idxs:
                return None
            order = sorted(idxs, key=lambda j: (self.ev_uv[j, 0] - u) ** 2 +
                           (self.ev_uv[j, 1] - v) ** 2)
            for k in order:
                ev = self.events[k]
                # lightweight type compatibility pre-check
                t0 = str(ev.get('type', 'C'))
                if not ev.get('is_sam3') and not _compat(expect_type, t0, max_cost):
                    continue
                attr = self._event_attr(ev, expect_type)
                if attr is None:
                    continue
                if not _compat(expect_type, attr['type'], max_cost):
                    continue
                attr['event_idx'] = int(k)
                return attr
            return None
        if getattr(self, 'key_tree', None) is not None:
            idxs = self.key_tree.query_ball_point([u, v], radius)
            if not idxs:
                return None
            best = None
            for k in sorted(idxs, key=lambda j: (self.key_uv[j, 0] - u) ** 2 +
                            (self.key_uv[j, 1] - v) ** 2):
                if not _compat(expect_type, self.key_T[k], max_cost):
                    continue
                best = k
                break
            if best is None:
                return None
            k = best
            return dict(
                uv=np.asarray(self.key_uv[k], float),
                x=np.asarray(self.key_P[k], float),
                u=np.asarray(self.key_U[k], float),
                type=str(self.key_T[k]), kind=str(self.key_KIND[k]),
                dihedral=0.0,
                side_normals=np.asarray(self.key_NS[k], float),
                side_mask=np.linalg.norm(self.key_NS[k], axis=1) > 0.5,
                depth_jump=0.0,
                edge_id=str(self.key_edge[k]),
                source_kind='mutual_keypoint',
                sam3_prompt=str(self.key_prompt[k]),
                sam3_instance=str(self.key_inst[k]),
                sam3_rel=str(self.key_rel[k]),
                keypoint_idx=int(k),
            )
        if self.tree is None:
            return None
        idxs = self.tree.query_ball_point([u, v], radius)
        if not idxs:
            return None
        best = None
        H, W = self.maps['valid'].shape
        for k in sorted(idxs, key=lambda j: (self.pix[j, 0] - u) ** 2 +
                        (self.pix[j, 1] - v) ** 2):
            pu, pv = self.pix[k]
            # snap inside valid depth
            p, ui, vi = DP._pixel_ray_point(self.maps, pu, pv, self.K)
            if p is None:
                continue
            ptype = self.maps['skB'][vi, ui] and 'B' or 'C'
            if self.pix_type[k] == 'P' and self.extra_meta[k] is not None:
                # infer SAM3 contour type using dense depth/normals on the fly
                ptype = self._infer_contour_type(ui, vi, p)
            if not _compat(expect_type, ptype, max_cost):
                continue
            best = (k, pu, pv, ui, vi, p, ptype)
            break
        if best is None:
            return None
        k, pu, pv, ui, vi, p, ptype = best
        tang = DP._local_tangent_3d(self.maps, self.maps['skel'], ui, vi, self.K)
        if tang is None:
            return None
        zt = max(abs(float(tang[2])), 1e-3)
        uv2 = np.array([tang[0] / zt * self.K[0, 0],
                        tang[1] / zt * self.K[1, 1]])
        ns, nmask = DP._sample_side_normals(self.maps, ui, vi, uv2, max_k=3)
        if len(ns) == 0:
            return None
        dih = DP._dihedral_from_normals(ns)
        meta = self.extra_meta[k] if (self.is_source and
                                      k < len(self.extra_meta) and
                                      self.extra_meta[k] is not None) else None
        prompt, inst = (meta if meta is not None else ('', ''))
        return dict(
            uv=np.array([float(ui), float(vi)]), x=p, u=tang,
            type=ptype, kind='snapped', dihedral=float(dih),
            side_normals=ns, side_mask=nmask, depth_jump=0.0,
            edge_id=f"snap:{ptype}:{ui}:{vi}", source_kind='mutual_adjusted',
            sam3_prompt=prompt, sam3_instance=inst,
            sam3_rel=('contour' if meta is not None else ''),
        )

    def _infer_contour_type(self, ui, vi, p):
        maps = self.maps; H, W = maps['valid'].shape
        z = float(p[2])
        y0, y1 = max(0, vi - 6), min(H, vi + 7)
        x0, x1 = max(0, ui - 6), min(W, ui + 7)
        Dg = maps.get('D_geom', maps['D'])
        sub = maps['valid'][y0:y1, x0:x1]
        if sub.any():
            dz = np.abs(Dg[y0:y1, x0:x1][sub] - z)
            jump = float(np.max(dz)) if len(dz) else 0.0
        else:
            jump = 0.0
        ns, _ = DP._sample_side_normals(maps, ui, vi, None, max_k=3)
        dih = DP._dihedral_from_normals(ns) if len(ns) else 0.0
        if jump > 0.10:
            return 'B'
        if dih >= 25.0:
            return 'C'
        return 'P'


def _mutual_round(src, tgt, T, src_maps, tgt_maps, src_side, tgt_side,
                  K, Ksrc, cfg, id_offset_src=0, id_offset_tgt=0,
                  anchor_corrs=None):
    c = dict(MUTUAL_CFG, **(cfg or {}))
    t0 = time.time()
    # ------------------ branch R->T: project source -> target ----------
    s_pts = src['P']; s_uv = src['PIX']
    s_type = src['T']; s_u = src['U']; s_src_kind = src.get('SRC_KIND', [''] * len(s_pts))
    # use source pixel in dense plane (PIX may be full RGB in old schema);
    # dense_points cloud PIX is dense-plane pixel 640x480.
    Y, u_t, v_t, z_t = _project_sim(s_pts, T, K)
    Ht, Wt = tgt_maps['valid'].shape
    r2t = []  # (source_idx, target_snap)
    for i in range(len(s_pts)):
        if not (np.isfinite(u_t[i]) and np.isfinite(v_t[i]) and z_t[i] > 0.1):
            continue
        if not (-5 <= u_t[i] < Wt + 5 and -5 <= v_t[i] < Ht + 5):
            continue
        snap = tgt_side.snap(u_t[i], v_t[i], s_type[i],
                             float(c['snap_radius_px']),
                             float(c['type_cost_max']))
        if snap is not None:
            r2t.append((i, snap, float(np.hypot(snap['uv'][0] - u_t[i],
                                                 snap['uv'][1] - v_t[i]))))
    # ------------------ branch T->R: project target (orig + r2t) -> source
    T_inv = _invert_sim(T)
    t_candidates = []
    for j in range(len(tgt['P'])):
        t_candidates.append(dict(idx=j, x=tgt['P'][j], uv=tgt['PIX'][j],
                                 type=tgt['T'][j], u=tgt['U'][j],
                                 origin='target_orig', source_ref=None))
    for k, (si, snap, d) in enumerate(r2t):
        t_candidates.append(dict(idx=len(tgt['P']) + k, x=snap['x'],
                                 uv=snap['uv'], type=snap['type'], u=snap['u'],
                                 origin='R2T_induced', source_ref=si,
                                 snap=snap))
    t2r = []
    for tc in t_candidates:
        Xs, us, vs, zs = _project_sim(tc['x'][None, :], T_inv, Ksrc)
        if not (np.isfinite(us[0]) and np.isfinite(vs[0]) and zs[0] > 0.1):
            continue
        Hs, Ws = src_maps['valid'].shape
        if not (-5 <= us[0] < Ws + 5 and -5 <= vs[0] < Hs + 5):
            continue
        snap = src_side.snap(us[0], vs[0], tc['type'],
                             float(c['snap_radius_px']),
                             float(c['type_cost_max']))
        if snap is not None:
            t2r.append((tc, snap, float(np.hypot(snap['uv'][0] - us[0],
                                                 snap['uv'][1] - vs[0]))))
    # ------------------ build symmetric mutual pairs --------------------
    # Both branches generate candidates independently:
    #   R2T: source original i -> target snap t; snap t back to source s
    #   T2R: target original j -> source snap s; snap s back to target t
    # A pair (s,t) is kept only if it satisfies round-trip event closure
    # (s->t and t->s deterministically return the same events) and tangent
    # consistency under the source->target rotation R.
    def _lab(prefix, snap, fallback_idx=None):
        if snap.get('keypoint_idx') is not None:
            return f"{prefix}{int(snap['keypoint_idx'])}", int(snap['keypoint_idx']), False
        ev = snap.get('event_idx')
        if ev is not None:
            return f"{prefix}+{int(ev)}", -1, True
        if fallback_idx is not None:
            return f"{prefix}{int(fallback_idx)}", int(fallback_idx), False
        return f"{prefix}+?", -1, True

    def _same_event(a, b, tol=2.5):
        if a.get('keypoint_idx') is not None and b.get('keypoint_idx') is not None:
            if int(a['keypoint_idx']) == int(b['keypoint_idx']):
                return True
        ea = a.get('event_idx'); eb = b.get('event_idx')
        if ea is not None and eb is not None and int(ea) == int(eb):
            return True
        return float(np.linalg.norm(np.asarray(a['uv']) - np.asarray(b['uv']))) <= tol

    Rcur = np.asarray(T, float)[:3, :3]
    Rad = Rcur / max(np.linalg.det(Rcur) ** (1.0 / 3.0), 1e-9)

    def _angle_ok(ssnap, tsnap):
        # correct convention: T maps source -> target, compare R*u_source with u_target
        return tangent_angle_deg(Rad, ssnap['u'], tsnap['u'])

    def _closure(ssnap, tsnap):
        Yt, ut, vt, zt = _project_sim(ssnap['x'][None, :], T, K)
        if not (np.isfinite(ut[0]) and np.isfinite(vt[0]) and zt[0] > 0.1):
            return False
        t2 = tgt_side.snap(ut[0], vt[0], ssnap['type'],
                           float(c['snap_radius_px']), float(c['type_cost_max']))
        if t2 is None or not _same_event(t2, tsnap):
            return False
        Xs, us, vs, zs = _project_sim(tsnap['x'][None, :], T_inv, Ksrc)
        if not (np.isfinite(us[0]) and np.isfinite(vs[0]) and zs[0] > 0.1):
            return False
        s2 = src_side.snap(us[0], vs[0], tsnap['type'],
                           float(c['snap_radius_px']), float(c['type_cost_max']))
        if s2 is None or not _same_event(s2, ssnap):
            return False
        return True

    raw_pairs = []
    # R2T branch anchored by original source keypoints
    s_back = {}
    for tc, snap, dist in t2r:
        if tc['origin'] == 'R2T_induced' and tc['source_ref'] is not None:
            s_back.setdefault(tc['source_ref'], []).append((tc, snap, dist))
    for si, tsnap, d_t in r2t:
        backs = s_back.get(si, [])
        if not backs:
            continue
        tc, ssnap, d_s = min(backs, key=lambda z: z[2])
        if not (_compat(src['T'][si], tsnap['type'], float(c['type_cost_max'])) and
                _compat(tsnap['type'], ssnap['type'], float(c['type_cost_max']))):
            continue
        ang = _angle_ok(ssnap, tsnap)
        if ang > float(c['angle_thr_deg']):
            continue
        sl, sidx, snew = _lab('S', ssnap, si)
        tl, tidx, tnew = _lab('T', tsnap, tc['idx'] if tc['origin'] == 'target_orig' else None)
        raw_pairs.append(dict(source_idx=int(si), src_snap=ssnap,
                              tgt_idx=int(tidx), tgt_snap=tsnap,
                              s_label=sl, t_label=tl, s_idx_lab=int(sidx),
                              t_idx_lab=int(tidx), s_new=bool(snew), t_new=bool(tnew),
                              s_orig_label=f"S{int(si)}",
                              t_orig_label=(f"T{int(tc['idx'])}" if tc['origin'] == 'target_orig' else 'R2T_induced'),
                              d_t=float(d_t), d_s=float(d_s), angle=ang,
                              origin='R2T',
                              src_kind_orig=str(s_src_kind[si]),
                              sam3_prompt=str(src.get('SAM3_PROMPT', [''] * len(s_pts))[si]),
                              sam3_instance=str(src.get('SAM3_INST', [''] * len(s_pts))[si]),
                              sam3_rel=str(src.get('SAM3_REL', [''] * len(s_pts))[si])))
    # T2R branch anchored by original target keypoints (independent candidates)
    for tc, ssnap, d_s in t2r:
        if tc['origin'] != 'target_orig':
            continue
        j = int(tc['idx'])
        Yt, ut, vt, zt = _project_sim(ssnap['x'][None, :], T, K)
        if not (np.isfinite(ut[0]) and np.isfinite(vt[0]) and zt[0] > 0.1):
            continue
        tback = tgt_side.snap(ut[0], vt[0], ssnap['type'],
                              float(c['snap_radius_px']), float(c['type_cost_max']))
        if tback is None:
            continue
        if not (_compat(tgt['T'][j], ssnap['type'], float(c['type_cost_max'])) and
                _compat(ssnap['type'], tback['type'], float(c['type_cost_max']))):
            continue
        ang = _angle_ok(ssnap, tback)
        if ang > float(c['angle_thr_deg']):
            continue
        d_t = float(np.hypot(tback['uv'][0] - ut[0], tback['uv'][1] - vt[0]))
        sl, sidx, snew = _lab('S', ssnap, None)
        tl, tidx, tnew = _lab('T', tback, j)
        raw_pairs.append(dict(source_idx=-1, src_snap=ssnap,
                              tgt_idx=int(tidx), tgt_snap=tback,
                              s_label=sl, t_label=tl, s_idx_lab=int(sidx),
                              t_idx_lab=int(tidx), s_new=bool(snew), t_new=bool(tnew),
                              s_orig_label='T2R',
                              t_orig_label=f"T{j}",
                              d_t=float(d_t), d_s=float(d_s), angle=ang,
                              origin='T2R',
                              src_kind_orig='',
                              sam3_prompt=str(ssnap.get('sam3_prompt', '')),
                              sam3_instance=str(ssnap.get('sam3_instance', '')),
                              sam3_rel=str(ssnap.get('sam3_rel', ''))))
    # round-trip closure verification
    pairs = [p for p in raw_pairs if _closure(p['src_snap'], p['tgt_snap'])]
    n_closure_pass = len(pairs)
    # dedupe mutual pairs to 1-1 on both snapped source and target pixels
    pairs.sort(key=lambda p: (p['d_t'] + p['d_s'], 0 if p['origin'] == 'R2T' else 1))
    ded = []; used_t = set(); used_s = set()
    for p in pairs:
        key_t = (round(p['tgt_snap']['uv'][0]), round(p['tgt_snap']['uv'][1]))
        key_s = (round(p['src_snap']['uv'][0]), round(p['src_snap']['uv'][1]))
        if key_t in used_t or key_s in used_s:
            continue
        used_t.add(key_t); used_s.add(key_s); ded.append(p)
    pairs = ded
    info = dict(n_src=len(s_pts), n_tgt=len(tgt['P']),
                n_r2t=int(len(r2t)), n_t2r=int(len(t2r)),
                n_from_r2t=int(sum(1 for p in pairs if p['origin'] == 'R2T')),
                n_from_t2r=int(sum(1 for p in pairs if p['origin'] == 'T2R')),
                n_closure_pass=int(n_closure_pass),
                n_mutual_raw=int(len(pairs)), n_mutual=int(len(pairs)),
                time_s=time.time() - t0)
    if len(pairs) < 3:
        return dict(T=T, pairs=[], corrs=[], info=info, changed=False)
    # Build joint fit pool: mutual adjusted pairs + consistent initial anchor
    # correspondences not superseded by mutual adjustment. Initial anchors are
    # revalidated under the same residual rules during robust fitting.
    cand = [('mutual', p) for p in pairs]
    if anchor_corrs:
        mut_s_used = set(); mut_t_used = set()
        for p in pairs:
            if int(p.get('source_idx', -1)) >= 0:
                mut_s_used.add(int(p['source_idx']))
            if int(p.get('s_idx_lab', -1)) >= 0:
                mut_s_used.add(int(p['s_idx_lab']))
            if int(p.get('t_idx_lab', -1)) >= 0:
                mut_t_used.add(int(p['t_idx_lab']))
            tol = str(p.get('t_orig_label', ''))
            if tol.startswith('T') and tol[1:].isdigit():
                mut_t_used.add(int(tol[1:]))
        for ac in anchor_corrs:
            si = int(ac.get('s_idx', -1)); ti = int(ac.get('t_idx', -1))
            if si in mut_s_used or ti in mut_t_used:
                continue
            xs = np.asarray(ac.get('xs', [np.nan] * 3), float)
            xt = np.asarray(ac.get('xt', [np.nan] * 3), float)
            ds = np.asarray(ac.get('dir_s', [np.nan] * 3), float)
            dt = np.asarray(ac.get('dir_t', [np.nan] * 3), float)
            if not (np.isfinite(xs).all() and np.isfinite(xt).all() and
                    np.isfinite(ds).all() and np.isfinite(dt).all()):
                continue
            if si in mut_s_used or ti in mut_t_used:
                continue
            mut_s_used.add(si); mut_t_used.add(ti)
            cand.append(('anchor', ac))
    Xs_all = np.stack([p['src_snap']['x'] if tag == 'mutual' else
                       np.asarray(p['xs'], float) for tag, p in cand])
    Yt_all = np.stack([p['tgt_snap']['x'] if tag == 'mutual' else
                       np.asarray(p['xt'], float) for tag, p in cand])
    Us_all = np.stack([p['src_snap']['u'] if tag == 'mutual' else
                       np.asarray(p['dir_s'], float) for tag, p in cand])
    Vt_all = np.stack([p['tgt_snap']['u'] if tag == 'mutual' else
                       np.asarray(p['dir_t'], float) for tag, p in cand])
    # initial T passed as similarity; extract unit R,s,t
    sR = np.asarray(T, float)[:3, :3]
    s0 = max(np.linalg.det(sR) ** (1.0 / 3.0), 1e-9)
    R0 = sR / s0; t0 = np.asarray(T, float)[:3, 3]

    def _resid_sel(Rc, tc, sc):
        pred = sc * (Xs_all @ Rc.T) + tc
        dpos = np.linalg.norm(pred - Yt_all, axis=1)
        # undirected direction residual under current similarity (rotation only)
        Urot = Us_all @ Rc.T
        dots = np.sum(Vt_all * Urot, axis=1)
        nrm = np.linalg.norm(Vt_all, axis=1) * np.linalg.norm(Urot, axis=1)
        ang = np.degrees(np.arccos(np.clip(np.abs(dots) / np.maximum(nrm, 1e-9), 0, 1)))
        sel = (dpos <= float(c['inlier_dist'])) & (ang <= float(c['inlier_ang_deg']))
        return sel, dpos, ang

    sel, dpos0, ang0 = _resid_sel(R0, t0, s0)
    if int(sel.sum()) < int(c['min_fit_pairs']):
        info.update(n_inlier=int(sel.sum()), fit_ok=False, scale=float(s0))
        return dict(T=T, pairs=[], corrs=[], info=info, changed=False)
    Rn, tn, sn = R0, t0, s0
    cur_sel = sel
    did_fit = False
    for _ in range(max(1, int(c['robust_iters']))):
        Xs = Xs_all[cur_sel]; Yt = Yt_all[cur_sel]
        Us = Us_all[cur_sel]; Vt = Vt_all[cur_sel]
        try:
            R1, t1, s1 = refine_similarity_points_dirs(
                Xs, Yt, Us, Vt, init=(Rn, tn, sn),
                dir_weight=float(c['dir_weight']), iters=3)
        except Exception:
            break
        if not (np.isfinite(s1) and float(c['scale_lo']) <= s1 <= float(c['scale_hi']) and
                np.all(np.isfinite(R1)) and np.all(np.isfinite(t1))):
            break
        did_fit = True
        Rn, tn, sn = R1, t1, s1
        sel2, _, _ = _resid_sel(Rn, tn, sn)
        if int(sel2.sum()) < int(c['min_fit_pairs']):
            break
        if np.array_equal(sel2, cur_sel):
            break
        cur_sel = sel2
    if not did_fit or cur_sel.sum() < int(c['min_fit_pairs']):
        info.update(n_inlier=int(cur_sel.sum()), fit_ok=False, scale=float(s0))
        return dict(T=T, pairs=[], corrs=[], info=info, changed=False)
    # sanity: final similarity must explain selected pairs with small residual
    _sel_fin, dpos_fin, ang_fin = _resid_sel(Rn, tn, sn)
    if (not bool(_sel_fin[cur_sel].all()) or
            float(np.median(dpos_fin[cur_sel])) > float(c['inlier_dist'])):
        info.update(n_inlier=int(cur_sel.sum()), fit_ok=False, scale=float(s0))
        return dict(T=T, pairs=[], corrs=[], info=info, changed=False)
    # keep selected inliers (mutual adjusted + consistent anchors)
    selected_cand = [c for c, keep in zip(cand, cur_sel) if bool(keep)]
    pairs = [p for tag, p in selected_cand if tag == 'mutual']
    info.update(n_inlier=int(cur_sel.sum()), fit_ok=True,
                fit_median_res=float(np.median(np.linalg.norm(
                    (sn * (Xs_all[cur_sel] @ Rn.T) + tn) - Yt_all[cur_sel], axis=1))))
    Tnew = np.eye(4); Tnew[:3, :3] = sn * Rn; Tnew[:3, 3] = tn
    # residual arrays for selected corr records
    _sel2, dpos_fin2, ang_fin2 = _resid_sel(Rn, tn, sn)
    # build correspondence records (with stable labels/IDs for visualization)
    corrs = []
    sel_pos = 0
    for tag, p in selected_cand:
        idx_global = cand.index((tag, p)) if False else None
        if tag == 'mutual':
            ss = p['src_snap']; ts = p['tgt_snap']
            uvs = ss['uv']; uvt = ts['uv']
            corrs.append(dict(
                s_idx=int(p['s_idx_lab']), t_idx=int(p['t_idx_lab']),
                s_label=str(p['s_label']), t_label=str(p['t_label']),
                s_orig_label=str(p['s_orig_label']), t_orig_label=str(p['t_orig_label']),
                s_new=bool(p['s_new']), t_new=bool(p['t_new']),
                s_orig_idx=int(p['source_idx']),
                xs=[float(v) for v in ss['x']], xt=[float(v) for v in ts['x']],
                pix_s=[float(uvs[0]), float(uvs[1])],
                pix_t=[float(uvt[0]), float(uvt[1])],
                dir_s=[float(v) for v in ss['u']],
                dir_t=[float(v) for v in ts['u']],
                type_s=str(ss['type']), type_t=str(ts['type']),
                kind_s='mutual_snapped', kind_t='mutual_snapped',
                edge_s=str(ss.get('edge_id', '')), edge_t=str(ts.get('edge_id', '')),
                sam3_prompt_s=str(p.get('sam3_prompt', '')),
                sam3_instance_s=str(p.get('sam3_instance', '')),
                sam3_rel_s=str(p.get('sam3_rel', '')),
                src_kind_s=str(p.get('src_kind_orig', '')),
                dist=float(np.linalg.norm(Tnew[:3, :3] @ ss['x'] + Tnew[:3, 3] - ts['x'])),
                angle_deg=float(p['angle']),
                adjusted=True, corr_origin='mutual',
                snap_dist_t=float(p['d_t']), snap_dist_s=float(p['d_s']),
            ))
        else:
            ac = p
            si = int(ac.get('s_idx', -1)); ti = int(ac.get('t_idx', -1))
            # locate selected index for residual (safe: find matching global row)
            corrs.append(dict(
                s_idx=si, t_idx=ti,
                s_label=str(ac.get('s_label', f"S{si}")),
                t_label=str(ac.get('t_label', f"T{ti}")),
                s_orig_label=str(ac.get('s_label', f"S{si}")),
                t_orig_label=str(ac.get('t_label', f"T{ti}")),
                s_new=False, t_new=False, s_orig_idx=si,
                xs=[float(v) for v in np.asarray(ac['xs'], float)],
                xt=[float(v) for v in np.asarray(ac['xt'], float)],
                pix_s=[float(v) for v in ac.get('pix_s', [0, 0])],
                pix_t=[float(v) for v in ac.get('pix_t', [0, 0])],
                dir_s=[float(v) for v in np.asarray(ac['dir_s'], float)],
                dir_t=[float(v) for v in np.asarray(ac['dir_t'], float)],
                type_s=str(ac.get('type_s', '')), type_t=str(ac.get('type_t', '')),
                kind_s=str(ac.get('kind_s', ac.get('kind', 'initial'))),
                kind_t=str(ac.get('kind_t', ac.get('kind', 'initial'))),
                edge_s=str(ac.get('edge_s', '')), edge_t=str(ac.get('edge_t', '')),
                sam3_prompt_s=str(ac.get('sam3_prompt_s', '')),
                sam3_instance_s=str(ac.get('sam3_instance_s', '')),
                sam3_rel_s=str(ac.get('sam3_rel_s', '')),
                src_kind_s=str(ac.get('src_kind_s', '')),
                adjusted=False, kept_initial=True, corr_origin='initial_kept',
                snap_dist_t=0.0, snap_dist_s=0.0,
                **{k: ac[k] for k in ('dist', 'angle_deg') if k in ac},
            ))
    info.update(scale=float(sn), n_mutual=int(len(pairs)),
                n_anchor_kept=int(len(selected_cand) - len(pairs)),
                n_new_src=int(sum(1 for p in pairs if p['s_new'])),
                n_new_tgt=int(sum(1 for p in pairs if p['t_new'])))
    return dict(T=Tnew, pairs=pairs, corrs=corrs, info=info, changed=True)



def _snap_record(snap):
    return dict(
        uv=np.asarray(snap['uv'], float), x=np.asarray(snap['x'], float),
        u=np.asarray(snap['u'], float), type=str(snap['type']),
        kind=str(snap.get('kind', 'corner')),
        dihedral=float(snap.get('dihedral', 0.0)),
        depth_jump=float(snap.get('depth_jump', 0.0)),
        side_normals=np.asarray(snap['side_normals'], float),
        side_mask=np.asarray(snap.get('side_mask', np.ones(len(snap['side_normals']), bool)), bool),
        edge_id=str(snap.get('edge_id', '')), turn=0.0,
        source_kind=str(snap.get('source_kind', 'mutual_adjusted')),
        sam3_prompt=str(snap.get('sam3_prompt', '')),
        sam3_instance=str(snap.get('sam3_instance', '')),
        sam3_rel=str(snap.get('sam3_rel', '')),
    )


def _updated_cloud(cloud, pairs, key, dedupe_px=2.0):
    """Append newly induced structural event keypoints to cloud for next round."""
    cur_pix = np.asarray(cloud['PIX'], float)
    new_recs = []
    for p in pairs:
        sn = p[key]
        if not sn.get('is_new', sn.get('keypoint_idx') is None):
            continue
        uv = np.asarray(sn['uv'], float)
        if len(cur_pix) and float(np.min(np.linalg.norm(cur_pix - uv, axis=1))) < dedupe_px:
            continue
        if any(np.linalg.norm(np.asarray(r['uv'], float) - uv) < dedupe_px
               for r in new_recs):
            continue
        if sn.get('x') is None or sn.get('u') is None or not np.isfinite(sn['x']).all():
            continue
        new_recs.append(_snap_record(sn))
    if not new_recs:
        return cloud, 0
    max_side = int(cloud['NS'].shape[1]) if cloud.get('NS') is not None and cloud['NS'].ndim == 3 else 3
    newc = DP._package(new_recs, max_side=max_side)
    out = {}
    for k, v in cloud.items():
        if k == 'records':
            continue
        nv = newc.get(k)
        if isinstance(v, np.ndarray) and nv is not None and getattr(nv, 'ndim', 0) >= 1 and len(nv) == len(new_recs):
            if k in ('NDEG', 'NCD') and len(v) != len(cur_pix):
                continue
            out[k] = np.concatenate([v, nv], axis=0)
        else:
            out[k] = v
    out['F'] = np.concatenate([np.asarray(cloud.get('F', np.full(len(cur_pix), 0.5)), float),
                               newc['F']]) if 'F' in out else newc['F']
    out['KEY'] = np.concatenate([np.asarray(cloud.get('KEY', np.ones(len(cur_pix), bool)), bool),
                                 newc['KEY']])
    out['records'] = list(cloud.get('records', [])) + list(new_recs)
    return out, len(new_recs)

def mutual_optimize(src, tgt, T0, src_maps, tgt_maps, src_side, tgt_side,
                    K, Ksrc, cfg=None, eval_gate_fn=None, min_support=8,
                    init_corrs=None, init_accepted=False):
    """Run fixed rounds of dual-branch mutual adjustment with non-degrading
    update using an independent gate callback.

    eval_gate_fn(T) -> dict(pass_=bool, score=float, obs=dict, reasons=list)
    Returns final pose, final correspondences, log of rounds, accepted flag.
    """
    c = dict(MUTUAL_CFG, **(cfg or {}))
    T = np.asarray(T0, float)
    gate = eval_gate_fn(T) if eval_gate_fn is not None else dict(pass_=False, score=0.0, reasons=['no_gate'])
    log = []
    final = None
    cur_src, cur_tgt = src, tgt
    cur_src_side, cur_tgt_side = src_side, tgt_side
    for rnd in range(int(c['rounds'])):
        out = _mutual_round(cur_src, cur_tgt, T, src_maps, tgt_maps,
                            cur_src_side, cur_tgt_side, K, Ksrc, c,
                            anchor_corrs=init_corrs)
        info = out['info']
        if not out['changed'] or int(info.get('n_mutual', 0)) < int(c['min_mutual_pairs']):
            log.append(dict(round=rnd, changed=False, n_mutual=len(out['corrs']),
                            info=info, gate_score=gate.get('score'),
                            gate_pass=gate.get('pass_'), committed=False,
                            reasons=['mutual_failed']))
            break
        gnew = eval_gate_fn(out['T']) if eval_gate_fn is not None else \
            dict(pass_=False, score=0.0, reasons=['no_gate'])
        support_ok = len(out['corrs']) >= int(min_support)
        pass_new = bool(gnew.get('pass_', False) and support_ok)
        prev_pass = bool(gate.get('pass_', False))
        prev_score = float(gate.get('score', 0.0))
        new_score = float(gnew.get('score', 0.0))
        # non-degrading rule: only a passing candidate may commit; if prev
        # failed, a passing candidate is accepted; if both pass require score
        # >= prev (tol 1e-9). Never advance on a non-passing candidate.
        commit = bool(pass_new and ((not prev_pass) or new_score >= prev_score - 1e-9))
        # sampling state update only on commit (fed into next round)
        added_s = added_t = 0
        state_s = len(cur_src['P']); state_t = len(cur_tgt['P'])
        if commit:
            T = out['T']; gate = gnew; final = out
            cur_src, added_s = _updated_cloud(cur_src, out['pairs'], 'src_snap',
                                              float(c.get('dedupe_px', 5.0)))
            cur_tgt, added_t = _updated_cloud(cur_tgt, out['pairs'], 'tgt_snap',
                                              float(c.get('dedupe_px', 5.0)))
            state_s = len(cur_src['P']); state_t = len(cur_tgt['P'])
            # rebuild sides so next round anchors/snaps see committed state
            try:
                cur_src_side = StructureSide(
                    src_maps, K, instances=getattr(cur_src_side, 'instances', None),
                    is_source=True, cloud=cur_src, use_events=True,
                    dense_cfg=getattr(cur_src_side, 'dense_cfg', None))
                cur_tgt_side = StructureSide(
                    tgt_maps, K, instances=None, is_source=False,
                    cloud=cur_tgt, use_events=True,
                    dense_cfg=getattr(cur_tgt_side, 'dense_cfg', None))
            except Exception:
                pass
        log.append(dict(
            round=rnd, changed=True, committed=bool(commit),
            n_mutual=len(out['corrs']), n_r2t=info.get('n_r2t'),
            n_t2r=info.get('n_t2r'), info=info,
            prev_score=prev_score, prev_pass=prev_pass,
            gate_score=new_score, gate_pass=bool(pass_new),
            obs=gnew.get('obs', {}), reasons=gnew.get('reasons', []),
            support_ok=bool(support_ok),
            added_src_state=int(added_s), added_tgt_state=int(added_t),
            state_src_points=int(state_s), state_tgt_points=int(state_t),
            state_src_nm=len(out['corrs']), state_tgt_nm=len(out['corrs']),
            candidate_T=np.asarray(out['T'], float).tolist(),
            correspondences=[dict(c) for c in out['corrs']],
        ))
        if not commit:
            # if candidate rejected, stop (non-degrading: keep previous pose)
            break
    # final decision: a committed mutual pose must pass gate + support;
    # otherwise fall back to the initial pose/correspondences if they were accepted.
    if final is not None and len(final['corrs']) >= int(min_support):
        gate_final = eval_gate_fn(final['T']) if eval_gate_fn is not None else gate
        if bool(gate_final.get('pass_', False)):
            return dict(T=final['T'], corrs=final['corrs'], accepted=True,
                        gate=gate_final, log=log, changed=True)
    # no accepted mutual update: keep initial state (non-degrading)
    T_init = np.asarray(T0, float)
    gate_init = eval_gate_fn(T_init) if eval_gate_fn is not None else dict(
        pass_=False, score=0.0, reasons=['no_gate'])
    acc_init = bool(init_accepted and gate_init.get('pass_', False))
    return dict(T=T_init, corrs=list(init_corrs or []), accepted=acc_init,
                gate=gate_init, log=log, changed=False)
