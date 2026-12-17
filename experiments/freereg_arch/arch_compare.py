"""Unified cross-modal architecture comparison: A dual-branch / B cyclic / C nested.

All methods are self-built training-free (no FreeReg branch/cached matches).
GT is never read in this module; runner evaluates offline only.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage as ndi

from experiments.freereg_biedge import global_scale_pose as G
from experiments.freereg_biedge.baseline_fixes import umeyama_points
from experiments.freereg_biedge.self_pose import (
    source_corners_from_sam3, target_corners_from_result,
    estimate_pose_from_structures, decompose_similarity)
from experiments.freereg_biedge.cross_modal_loop import (
    KEY_OBJECTS, render_source_prior, prepare_t2s_cache,
    branch_t2s_verify_source, merge_labels_source_aware,
    refit_planes_from_depth, annotate_raw_plane_support,
    filter_target_edges)
from experiments.freereg_biedge.depth_plane_target import edge_geometry_valid
from experiments.freereg_biedge.edge_depth_v2 import (
    extract_edges_v2, corners_from_edges_and_junctions)


def _pose_from_pairs(pairs: List[Tuple[int, int]], CS: List[Dict],
                     CT: List[Dict]) -> Optional[np.ndarray]:
    if len(pairs) < 3:
        return None
    A = np.stack([CS[s]['x'] for s, _ in pairs])
    B = np.stack([CT[t]['x'] for _, t in pairs])
    R, t, s = umeyama_points(A, B, estimate_scale=True)
    if s <= 0:
        return None
    T = np.eye(4); T[:3, :3] = s * R; T[:3, 3] = t
    return T


def invert_similarity(T: np.ndarray) -> np.ndarray:
    s, R, t = decompose_similarity(T)
    out = np.eye(4)
    out[:3, :3] = (1.0 / max(s, 1e-12)) * R.T
    out[:3, 3] = -(1.0 / max(s, 1e-12)) * (R.T @ t)
    return out


def _unique_pairs(pairs: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    seen = set(); out = []
    for s, t in pairs:
        key = (int(s), int(t))
        if key not in seen:
            seen.add(key); out.append(key)
    return out


def _make_target_state(rec: Dict, Dt: np.ndarray, Kt: np.ndarray,
                       src_bdist: np.ndarray, view_ns: str) -> Dict:
    H, W = rec['D_rec'].shape
    D_rec, L0 = rec['D_rec'], rec['L']
    N0, d0, layer0 = rec['plane_normals'], rec['plane_d'], rec['label_layer']
    mg = merge_labels_source_aware(D_rec, L0, N0, d0, Kt, layer0, src_bdist,
                                   band_px=8.0)
    Lm, Nm0 = mg['L'], mg['plane_normals']
    new_layer = mg['label_layer']
    D_hyb = D_rec.copy()
    lp = np.where(Lm >= 0, new_layer[np.clip(Lm, 0, len(new_layer) - 1)], 0)
    bg = (Lm >= 0) & (lp == 2)
    use = bg & np.isfinite(Dt) & (Dt > 0)
    D_hyb[use] = Dt[use]
    Nm, dm, normal_change = refit_planes_from_depth(D_hyb, Lm, Kt, Nm0,
                                                    mg['plane_d'])
    e_raw, _, info = extract_edges_v2(
        D_hyb, Kt, L=Lm, plane_normals=Nm, is_source=False, max_edges=160,
        raw_valid=np.zeros((H, W), bool), raw_depth=None, view_ns=view_ns,
        compute_corners=False)
    e_raw = [e for e in e_raw if edge_geometry_valid(e, D_hyb, Kt)]
    raw_ids = {}
    o2n = mg['old_to_new']
    for old_lab, ids in rec.get('plane_raw_px_ids', {}).items():
        if 0 <= old_lab < len(o2n):
            nl = int(o2n[old_lab])
            if nl >= 0:
                raw_ids.setdefault(nl, []).append(ids)
    raw_ids = {k: np.concatenate(v) for k, v in raw_ids.items()}
    annotate_raw_plane_support(e_raw, Lm, raw_ids, W)
    edges, fstats = filter_target_edges(e_raw, src_bdist, band_px=8.0,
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
    corners = corners_from_edges_and_junctions(edges, info['skeleton'], D_hyb, Kt)
    eids = {e['id'] for e in edges}
    corners = [dict(c, geometry_origin='filtered_edge_intersection_or_junction',
                    boundary_origin='reconstructed_label_boundary')
               for c in corners
               if set(c.get('edge_ids', [])) <= eids and c.get('degree', 0) >= 2]
    return dict(D=D_hyb, L=Lm, N=Nm, d=dm, edges=edges, corners=corners,
                skeleton=info['skeleton'], merge=mg,
                raw_edge_n=len(e_raw), normal_change=normal_change,
                edge_stats=fstats)


class ArchRunner:
    def __init__(self, rec: Dict, Dt: np.ndarray, Kt: np.ndarray,
                 Ds: np.ndarray, Ks: np.ndarray,
                 source_rgb: np.ndarray, meta: Dict, masks: np.ndarray,
                 view_ns: str = 'pair1_arch'):
        self.rec = rec; self.Dt = Dt; self.Kt = Kt
        self.Ds = Ds; self.Ks = Ks; self.meta = meta; self.masks = masks
        self.view_ns = view_ns
        self.CS = source_corners_from_sam3(meta, masks, Ds, Ks)
        self.t2s_cache = prepare_t2s_cache(meta, masks, source_rgb, Ds, Ks)
        self._match_cache = {}
        self._prior_cache = {}
        self._verify_cache = {}

    def match(self, CT: List[Dict], reverse: bool = False) -> Dict:
        # cache by CT coords + direction
        key = (reverse, tuple(np.round(np.concatenate([c['x'] for c in CT]), 3).tolist()))
        if key in self._match_cache:
            return self._match_cache[key]
        t0 = time.time()
        if not reverse:
            pk = G.scale_peaks(self.CS, CT, topk=10, max_cost=0.85, lo=0.1, hi=5.0)
            hyps = G.global_hypotheses(self.CS, CT, peak_info=pk, topk=10,
                                       max_cost=0.85, iters=3000, thr=0.15,
                                       seed=0, max_hypotheses=6)
            h = hyps[0] if hyps else None
            T = np.asarray(h['T'], float) if h else None
            pairs = [tuple(map(int, p)) for p in h['inl']] if h else []
            out = dict(T=T, pairs=pairs, scale=float(h['s']) if h else None,
                       n_inliers=int(h['n']) if h else 0,
                       n_hypotheses=len(hyps), time_s=time.time() - t0,
                       direction='rgb_to_depth')
        else:
            # depth-major: target corners are "source" of matching call
            pk = G.scale_peaks(CT, self.CS, topk=10, max_cost=0.85, lo=0.1, hi=5.0)
            hyps = G.global_hypotheses(CT, self.CS, peak_info=pk, topk=10,
                                       max_cost=0.85, iters=3000, thr=0.15,
                                       seed=0, max_hypotheses=6)
            h = hyps[0] if hyps else None
            if h is not None:
                T_inv = np.asarray(h['T'], float)
                T = invert_similarity(T_inv)  # source->target forward
                pairs = [(int(s), int(t)) for (t, s) in h['inl']]
                sc = 1.0 / max(float(h['s']), 1e-12)
            else:
                T = None; pairs = []; sc = None
            out = dict(T=T, pairs=pairs, scale=sc,
                       n_inliers=int(h['n']) if h else 0,
                       n_hypotheses=len(hyps), time_s=time.time() - t0,
                       direction='depth_to_rgb')
        self._match_cache[key] = out
        return out

    def render_prior(self, T: np.ndarray) -> Dict:
        key = tuple(np.round(T.ravel(), 6).tolist())
        if key not in self._prior_cache:
            t0 = time.time()
            sr = render_source_prior(self.Ds, self.Ks, self.meta, self.masks,
                                     T, self.Kt, self.Dt.shape, KEY_OBJECTS,
                                     band_px=8)
            sr['render_time_s'] = time.time() - t0
            self._prior_cache[key] = sr
        return self._prior_cache[key]

    def verify_source(self, T: np.ndarray, D_target: np.ndarray,
                      skeleton: np.ndarray) -> Dict:
        sr = self.render_prior(T)
        t0 = time.time()
        ver = branch_t2s_verify_source(
            self.meta, self.masks, None, self.Ds, self.Ks, T, self.Kt,
            D_target, skeleton, support_band_px=8.0, verify_thr=0.20,
            cache=self.t2s_cache)
        verified = [k for k in KEY_OBJECTS
                    if ver['prompts'].get(k, {}).get('verified', False)]
        active = [k for k in KEY_OBJECTS
                  if ver['prompts'].get(k, {}).get('prior_active', False)]
        pb = np.zeros_like(skeleton, bool)
        for k in active:
            if k in sr['obj_bounds']:
                pb |= sr['obj_bounds'][k]
        if pb.any():
            src_bdist = ndi.distance_transform_edt(~pb).astype(np.float32)
        else:
            pb = np.zeros_like(skeleton, bool)
            src_bdist = np.full(skeleton.shape, 1e6, np.float32)
        return dict(prompts=ver['prompts'], verified=verified,
                    active=active, prior_boundary=pb,
                    src_bdist=src_bdist,
                    verify_time_s=time.time() - t0)

    def update_target(self, src_bdist: np.ndarray) -> Dict:
        t0 = time.time()
        st = _make_target_state(self.rec, self.Dt, self.Kt, src_bdist,
                                self.view_ns)
        st['update_time_s'] = time.time() - t0
        st['CT'] = target_corners_from_result(st['corners'])
        return st

    def initial_state(self):
        # baseline single-side target state w/o source prior: use all-key prior
        # from a neutral prior? For architecture start, use baseline target
        # edges/corners from our depth_plane_target result passed by runner.
        raise NotImplementedError


def _edge_summary(st: Dict) -> Dict:
    from collections import Counter
    return dict(n_edges=len(st['edges']),
                types=dict(Counter(e['type'] for e in st['edges'])),
                n_corners=len(st['corners']),
                raw_verified=sum(1 for e in st['edges'] if e.get('raw_verified')),
                support=dict(Counter(e.get('cross_modal_support') for e in st['edges'])),
                raw_edge_n=st.get('raw_edge_n', 0))


def run_architecture(mode: str, runner: ArchRunner,
                     base_edges: List[Dict], base_corners: List[Dict],
                     skel0: np.ndarray, D0: np.ndarray,
                     n_blocks: int = 2,
                     fixed_major: Optional[str] = None) -> Dict:
    """mode in {'A','B','C'}; fixed_major in {None,'rgb','depth'} for B."""
    t0 = time.time()
    CT0 = target_corners_from_result(base_corners)
    blocks = []
    corr_log = []
    if mode == 'A':
        # Parallel dual branches, one pass, no cycle
        m_rgb = runner.match(CT0, reverse=False)
        T_rgb = m_rgb['T']
        v_rgb = runner.verify_source(T_rgb, D0, skel0)
        target_rgb = runner.update_target(v_rgb['src_bdist'])
        m_dep = runner.match(CT0, reverse=True)
        T_dep = m_dep['T']
        v_dep = runner.verify_source(T_dep, D0, skel0)
        target_dep = runner.update_target(v_dep['src_bdist'])
        pairs_union = _unique_pairs(m_rgb['pairs'] + m_dep['pairs'])
        T_union = _pose_from_pairs(pairs_union, runner.CS, CT0)
        if T_union is None:
            T_union = T_rgb if T_rgb is not None else T_dep
        final_state = target_rgb  # RGB-major helps target
        final_source_ver = v_dep  # Depth-major helps source
        result = dict(
            mode='A', n_blocks=1,
            final_state=final_state, source_verify=final_source_ver,
            T=T_union, T_blocks=[T_rgb, T_dep, T_union],
            correspondences=dict(unique_pairs=len(pairs_union),
                                 rgb_pairs=len(m_rgb['pairs']),
                                 depth_pairs=len(m_dep['pairs'])),
            branch_results=dict(
                rgb=dict(scale=m_rgb['scale'], n_inliers=m_rgb['n_inliers'],
                         n_hypotheses=m_rgb['n_hypotheses'],
                         source_verified=v_rgb['verified'],
                         target=_edge_summary(target_rgb)),
                depth=dict(scale=m_dep['scale'], n_inliers=m_dep['n_inliers'],
                           n_hypotheses=m_dep['n_hypotheses'],
                           source_verified=v_dep['verified'],
                           target=_edge_summary(target_dep))),
            match_time_s=m_rgb['time_s'] + m_dep['time_s'],
            total_time_s=time.time() - t0)
        return result

    if mode in ('B', 'C'):
        cur_skel = skel0; cur_D = D0
        cur_CT = CT0
        T_last = None
        src_ver_last = None
        state_last = None
        for k in range(n_blocks):
            tb = time.time()
            if mode == 'B':
                # choose major side
                if fixed_major in ('rgb', 'depth'):
                    major = fixed_major
                else:
                    # confidence-gated: source active/verified vs target raw support
                    # initial target raw support fraction from baseline result? use
                    # current observed edge raw_verified fraction computed later;
                    # approximate target confidence from previous state or default
                    tgt_conf = 0.0
                    if state_last is not None and len(state_last['edges']):
                        tgt_conf = np.mean([e.get('raw_verified', False)
                                            for e in state_last['edges']])
                    else:
                        # baseline edges passed without raw_verified annotations?
                        tgt_conf = float(np.mean([e.get('raw_verified', False)
                                                  for e in base_edges])) if base_edges else 0.0
                    src_conf = 0.0
                    if src_ver_last is not None:
                        src_conf = len(src_ver_last['active']) / max(len(KEY_OBJECTS), 1)
                    else:
                        src_conf = len(KEY_OBJECTS) / max(len(KEY_OBJECTS), 1)
                    major = 'rgb' if src_conf >= tgt_conf else 'depth'
                m = runner.match(cur_CT, reverse=(major == 'depth'))
                T_k = m['T']
                pairs = m['pairs']
            else:  # mode C: dual inner branches
                m_rgb = runner.match(cur_CT, reverse=False)
                m_dep = runner.match(cur_CT, reverse=True)
                pairs = _unique_pairs(m_rgb['pairs'] + m_dep['pairs'])
                T_rgb = m_rgb['T']; T_dep = m_dep['T']
                T_k = _pose_from_pairs(pairs, runner.CS, cur_CT)
                if T_k is None:
                    T_k = T_rgb if T_rgb is not None else T_dep
                major = 'dual'
            if T_k is None:
                blocks.append(dict(block=k + 1, major=major, failed=True))
                break
            v = runner.verify_source(T_k, cur_D, cur_skel)
            st = runner.update_target(v['src_bdist'])
            # ancestry/dedup correspondence summary
            if mode == 'C':
                info = dict(rgb_pairs=len(m_rgb['pairs']),
                            depth_pairs=len(m_dep['pairs']),
                            unique_pairs=len(pairs),
                            scale_rgb=m_rgb['scale'], scale_depth=m_dep['scale'])
            else:
                info = dict(pairs=len(pairs), scale=m['scale'],
                            n_inliers=m['n_inliers'],
                            n_hypotheses=m['n_hypotheses'],
                            match_time_s=m['time_s'])
            blocks.append(dict(
                block=k + 1, major=major,
                source_verified=v['verified'], source_active=v['active'],
                source_status={kk: vv.get('status') for kk, vv in v['prompts'].items()},
                target=_edge_summary(st),
                correspondences=info,
                T=T_k.tolist(),
                time_s=time.time() - tb))
            corr_log.append(info)
            T_last = T_k; src_ver_last = v; state_last = st
            # update state for next block
            cur_skel = st['skeleton']; cur_D = st['D']
            cur_CT = st['CT']
        return dict(mode=mode, fixed_major=fixed_major, n_blocks=n_blocks,
                    final_state=state_last, source_verify=src_ver_last,
                    T=T_last, blocks=blocks, total_time_s=time.time() - t0)
    raise ValueError(mode)
