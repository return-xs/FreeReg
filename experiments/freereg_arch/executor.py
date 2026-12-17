"""Unified A/B/C architecture executor with switches and independent gate.

One executor, switch-ablated:
  dual  in {0,1}   : parallel RGB-major + Depth-major branches in a block
  cycle in {1,2}   : number of blocks
  major in {rgb,depth,adaptive} : single-branch major-side rule (dual=0)
  dedup in {0,1}   : ancestry dedup/conflict resolution when merging branches
  branch_validate  : branch reliability + full-pose/scale consistency check
  accept_gate      : independent raw/geometry submission gate + non-degrading
                     update rule (off = legacy support-based update ablation)

Architecture equivalences:
  A = dual=1, cycle=1, branch_validate=1, dedup=1, accept_gate=1
  B = dual=0, cycle=1/2, major in {rgb,depth,adaptive}
  C = dual=1, cycle=1/2
Responsibilities separated:
  - proposal/state update uses raw_recon (50% spatial-block split of raw depth);
  - independent acceptance uses raw_holdout + fixed single-side skeleton + CV;
  - pose/state commit is atomic; rejection/abstention keeps previous snapshot;
  - caches are per-executor-instance and keyed by full corner descriptor +
    matcher params + seed (no cross-config reuse);
  - total proposal budget ("total" mode) is allocated across cycle*duals.
No GT is read anywhere here.  No training.
"""
from __future__ import annotations

import copy
import hashlib
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage as ndi

from experiments.freereg_arch import acceptance as AC
from experiments.freereg_arch import state_clean as SC
from experiments.freereg_arch import struct_match as SM
from experiments.freereg_biedge import global_scale_pose as G
from experiments.freereg_biedge.baseline_fixes import umeyama_points
from experiments.freereg_biedge.cross_modal_loop import (
    KEY_OBJECTS, render_source_prior, prepare_t2s_cache,
    branch_t2s_verify_source, merge_labels_source_aware,
    refit_planes_from_depth, annotate_raw_plane_support,
    filter_target_edges)
from experiments.freereg_biedge.depth_plane_target import edge_geometry_valid
from experiments.freereg_biedge.edge_depth_v2 import (
    extract_edges_v2, corners_from_edges_and_junctions)

DEFAULT_CFG = dict(
    dual=1, cycle=1, major='rgb', dedup=1, branch_validate=1,
    accept_gate=1, update_state=1, fixed_state_reproposal=0,
    merge_branches=1, gate_variant='full', require_cv=0,
    max_src_corners=28, max_tgt_corners=48,
    seed=0, match_topk=6, match_max_cost=0.85, match_top_hyps=6,
    match_max_maps=3, dir_thr=45.0, thr=0.15,
    budget_mode='total', total_iters=3000, per_block_iters=3000,
    min_accept_gain=0.0,
)


def _jsonify(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, tuple):
        return [_jsonify(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _jsonify(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_jsonify(v) for v in x]
    return x


def _pose_from_pairs(pairs, CS, CT):
    if len(pairs) < 3:
        return None, None
    A = np.stack([CS[s]['x'] for s, _ in pairs])
    B = np.stack([CT[t]['x'] for _, t in pairs])
    try:
        R, t, s = umeyama_points(A, B, estimate_scale=True)
    except Exception:
        return None, None
    if not np.isfinite(s) or s <= 1e-9:
        return None, None
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return T, float(s)


def _invert_maps(maps):
    out = []
    for m in maps:
        a = tuple((int(j), int(i)) for i, j in m['assign'])
        out.append(dict(cost=float(m['cost']), m=int(m.get('m', len(a))),
                        assign=a))
    return out


def _arr_hash(a) -> str:
    arr = np.ascontiguousarray(np.asarray(a, float))
    h = hashlib.blake2b(digest_size=16)
    h.update(str(arr.shape).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def _corners_signature(CS):
    """Content hash of the complete corner descriptor (no rounding)."""
    sig = []
    for c in CS:
        inc = []
        for e in c.get('incident', []):
            inc.append((str(e.get('type')), _arr_hash(e['dir']),
                        str(e.get('edge_id')),
                        repr(e.get('dihedral')), repr(float(e.get('length', 0.0))),
                        bool(e.get('raw_verified', False)),
                        repr(e.get('ancestry')),
                        str(e.get('plane_label'))))
        pix = c.get('pix', [np.nan, np.nan])
        sig.append((_arr_hash(c['x']), tuple(inc), _arr_hash(pix),
                    str(c.get('instance_id')), str(c.get('corner_uid')),
                    repr(c.get('ancestry_key')), repr(c.get('plane_labels')),
                    bool(c.get('raw_verified', False))))
    return tuple(sig)


def _edge_summary(st: Dict) -> Dict:
    from collections import Counter
    edges = st.get('edges', [])
    return dict(
        n_edges=len(edges),
        types=dict(Counter(e['type'] for e in edges)),
        n_corners=len(st.get('corners', [])),
        raw_verified=sum(1 for e in edges if e.get('raw_verified')),
        raw_verified_frac=float(np.mean([e.get('raw_verified', False)
                                         for e in edges])) if edges else 0.0,
        support=dict(Counter(e.get('cross_modal_support') for e in edges)),
        raw_edge_n=st.get('raw_edge_n', 0),
    )


def _merge_contract(T_init, pairs, CS, CT, maps_by_pair, thr=0.15,
                    dir_thr=45.0, max_iter=4):
    """Refit on merged pairs and keep only pairs satisfying the FINAL pose
    distance + frozen-shared-mapping direction contract; returns real
    residuals and per-pair frozen assignments."""
    from experiments.freereg_arch import struct_match as SM
    Tcur = T_init
    valid, assigns = list(pairs), []
    for it in range(max_iter):
        s, R, t = SM.pose_similarity(Tcur)
        new_valid, new_as, ds, dirs = [], [], [], []
        for si, tj in pairs:
            xs = CS[si]['x']; xt = CT[tj]['x']
            pred = s * (R @ xs) + t
            dd = float(np.linalg.norm(pred - xt))
            if dd > thr:
                continue
            cms = maps_by_pair.get((int(si), int(tj)))
            if not cms:
                continue
            best = min(cms, key=lambda mm: float(mm['cost']) + 0.45 *
                       min(SM.shared_dir_residual_deg(R, CS[si], CT[tj],
                                                      mm['assign']) / 32.0, 2.0))
            dr = SM.shared_dir_residual_deg(R, CS[si], CT[tj], best['assign'])
            if dr > dir_thr:
                continue
            new_valid.append((int(si), int(tj)))
            new_as.append(best['assign']); ds.append(dd); dirs.append(dr)
        if len(new_valid) < 3:
            return None
        T2, s2 = _pose_from_pairs(new_valid, CS, CT)
        if T2 is None:
            return None
        same = (set(new_valid) == set(valid) and len(new_valid) == len(valid))
        Tcur = T2; valid = new_valid; assigns = new_as
        if same:
            break
    # final residuals under exported pose and frozen assignments
    s, R, t = SM.pose_similarity(Tcur)
    fd, fdir, fvalid, fas = [], [], [], []
    for idx, (si, tj) in enumerate(valid):
        xs = CS[si]['x']; xt = CT[tj]['x']
        pred = s * (R @ xs) + t
        dd = float(np.linalg.norm(pred - xt))
        dr = SM.shared_dir_residual_deg(R, CS[si], CT[tj], assigns[idx])
        if dd <= thr and dr <= dir_thr:
            fvalid.append((si, tj)); fas.append(assigns[idx])
            fd.append(dd); fdir.append(dr)
    if len(fvalid) < 3:
        return None
    return dict(T=Tcur, s=float(s), pairs=fvalid, assigns=fas,
                median_d=float(np.median(fd)),
                mean_dir_deg=float(np.mean(fdir)))


class UnifiedExecutor:
    def __init__(self, assets: Dict, cfg: Optional[Dict] = None):
        self.cfg = dict(DEFAULT_CFG, **(cfg or {}))
        self.assets = assets
        self.Ds = assets['Ds']; self.Ks = assets['Ks']
        self.Kt = assets['Kt']; self.source_rgb = assets['source_rgb']
        self.raw = assets['raw']; self.raw_recon = assets['raw_recon']
        self.raw_holdout = assets['raw_holdout']
        self.rec = assets['base']['rec']
        self.raw_shape = self.raw.shape
        self.meta = assets['meta']
        self.masks = assets['masks']
        self.view_ns = assets.get('view_ns', 'arch_p0')
        # source instances (multi-instance retained)
        self.instances = SC.select_instances(self.meta, self.masks)
        self.meta_inst, self.masks_inst, self.inst_keys, self.key_to_prompt = \
            SC.synthetic_instance_inputs(self.meta, self.masks, self.instances)
        self.inst_keys_prior = [k for k in self.inst_keys
                                if self.key_to_prompt.get(k) in KEY_OBJECTS]
        self.CS = SC.source_corners_clean(
            self.meta, self.masks, self.Ds, self.Ks,
            instances=self.instances)
        # independent witness built from raw_holdout + base skeleton
        # witness uses object-instance boundaries only (wall/floor planar
        # symmetry can falsely support rotated room poses)
        self.obj_instances = [x for x in self.instances
                              if x['prompt'] in SC.SOURCE_OBJECTS]
        self.P_src = SC.source_boundary_points(
            self.meta, self.masks, self.Ds, self.Ks,
            instances=self.obj_instances, max_points=12000, per_mask_cap=2000)
        base_skel = assets['base']['edge_info']['skeleton']
        self.src_hw = self.source_rgb.shape[:2]
        self.witness = AC.prepare_witness(self.P_src, self.raw_holdout,
                                          base_skel, self.Kt,
                                          Ds=self.Ds, Ks=self.Ks)
        self.t2s_cache = prepare_t2s_cache(self.meta_inst, self.masks_inst,
                                           self.source_rgb, self.Ds, self.Ks)
        self._base_state = self._build_initial_state()
        self._match_cache = {}
        self._render_cache = {}
        self._verify_cache = {}
        self._disc_cache = {}
        self._prev_obs_cache = {}
        self.timers = dict(match=0.0, eval=0.0, verify=0.0, update=0.0)

    # ------------------------------------------------------------------ state
    def _build_initial_state(self) -> Dict:
        base = self.assets['base']
        raw_c = SC.corners_from_edges_unmerged(
            base['edges'], base['edge_info']['skeleton'],
            base['rec']['D_rec'], self.Kt)
        eids = {e['id'] for e in base['edges']}
        raw_c = [dict(c,
                      geometry_origin='raw_recon_edge_intersection_or_junction',
                      boundary_origin='reconstructed_label_boundary')
                 for c in raw_c
                 if set(c.get('edge_ids', [])) <= eids and
                 c.get('degree', 0) >= 2]
        corners = SC.target_corners_clean(
            raw_c, base['edges'], self.Kt, self.raw_shape)
        return dict(
            D=base['rec']['D_rec'], L=base['merge']['L'],
            N=base['merge']['plane_normals'], d=base['merge']['plane_d'],
            edges=base['edges'], corners=corners, CT=corners,
            skeleton=base['edge_info']['skeleton'],
            merge=base['merge'], raw_edge_n=len(base['edges']),
            normal_change=0.0,
            edge_stats=dict(before=len(base['edges']),
                            after=len(base['edges'])),
            provenance='raw_recon_single_side',
        )

    def initial_state(self) -> Dict:
        return copy.deepcopy(self._base_state)

    def _make_target_state(self, src_bdist: np.ndarray) -> Dict:
        t0 = time.time()
        rec, Kt, view_ns = self.rec, self.Kt, self.view_ns
        H, W = rec['D_rec'].shape
        D_rec, L0 = rec['D_rec'], rec['L']
        N0, d0, layer0 = rec['plane_normals'], rec['plane_d'], rec['label_layer']
        mg = merge_labels_source_aware(D_rec, L0, N0, d0, Kt, layer0,
                                       src_bdist, band_px=8.0)
        Lm, Nm0 = mg['L'], mg['plane_normals']
        new_layer = mg['label_layer']
        # D_hyb = D_rec only (no upstream dense depth -> no leakage from
        # raw_holdout); refit planes on the same reconstructed depth.
        D_hyb = D_rec.copy()
        Nm, dm, normal_change = refit_planes_from_depth(
            D_hyb, Lm, Kt, Nm0, mg['plane_d'])
        e_raw, _, info = extract_edges_v2(
            D_hyb, Kt, L=Lm, plane_normals=Nm, is_source=False, max_edges=160,
            raw_valid=np.zeros((H, W), bool), raw_depth=None,
            view_ns=view_ns, compute_corners=False)
        e_raw = [e for e in e_raw if edge_geometry_valid(e, D_hyb, Kt)]
        raw_ids = {}
        o2n = mg['old_to_new']
        for old_lab, ids in rec.get('plane_raw_px_ids', {}).items():
            if 0 <= old_lab < len(o2n):
                nl = int(o2n[old_lab])
                if nl >= 0:
                    raw_ids.setdefault(nl, []).append(ids)
        raw_ids = {k: np.concatenate(v) for k, v in raw_ids.items()} \
            if raw_ids else {}
        annotate_raw_plane_support(e_raw, Lm, raw_ids, W)
        edges, fstats = filter_target_edges(e_raw, src_bdist, band_px=8.0,
                                            c_frac_min=0.40)
        for e in edges:
            lab = int(e.get('plane_label', -1))
            lay = int(new_layer[lab]) if 0 <= lab < len(new_layer) else 0
            e['geometry_origin'] = ('raw_recon_near_plane'
                                    if lay == 1 else
                                    'raw_recon_background_plane')
            e['depth_component'] = e['geometry_origin']
            e['boundary_origin'] = 'reconstructed_label_boundary'
            e['provenance'] = 'raw_recon_plane_reconstruction'
        corners_raw = SC.corners_from_edges_unmerged(
            edges, info['skeleton'], D_hyb, Kt)
        eids = {e['id'] for e in edges}
        corners_raw = [
            dict(c, geometry_origin='filtered_edge_intersection_or_junction',
                 boundary_origin='reconstructed_label_boundary')
            for c in corners_raw
            if set(c.get('edge_ids', [])) <= eids and c.get('degree', 0) >= 2]
        corners = SC.target_corners_clean(
            corners_raw, edges, Kt, self.raw_shape)
        st = dict(D=D_hyb, L=Lm, N=Nm, d=dm, edges=edges, corners=corners,
                  CT=corners, skeleton=info['skeleton'], merge=mg,
                  raw_edge_n=len(e_raw), normal_change=float(normal_change),
                  edge_stats=fstats, provenance='raw_recon_source_aware')
        st['_update_time_s'] = time.time() - t0
        return st

    # ------------------------------------------------------------- source ops
    def render_prior(self, T: np.ndarray) -> Dict:
        key = tuple(np.round(np.asarray(T, float).ravel(), 6).tolist())
        if key not in self._render_cache:
            t0 = time.time()
            sr = render_source_prior(
                self.Ds, self.Ks, self.meta_inst, self.masks_inst, T, self.Kt,
                self.raw_shape, object_names=tuple(self.inst_keys_prior),
                band_px=8)
            sr['render_time_s'] = time.time() - t0
            self._render_cache[key] = sr
        return self._render_cache[key]

    def verify_source(self, T, D_target, skeleton) -> Dict:
        key = (_arr_hash(np.asarray(T, float)),
               _arr_hash(D_target), _arr_hash(skeleton))
        if key in self._verify_cache:
            return self._verify_cache[key]
        t0 = time.time()
        sr = self.render_prior(T)
        ver = branch_t2s_verify_source(
            self.meta_inst, self.masks_inst, self.source_rgb, self.Ds, self.Ks,
            T, self.Kt, D_target, skeleton, support_band_px=8.0,
            verify_thr=0.20, cache=self.t2s_cache)
        prompts = ver['prompts']
        verified_inst = [k for k in self.inst_keys_prior
                         if prompts.get(k, {}).get('verified', False)]
        active_inst = [k for k in self.inst_keys_prior
                       if prompts.get(k, {}).get('prior_active', False)]
        verified_base = sorted(set(self.key_to_prompt[k]
                                   for k in verified_inst))
        active_base = sorted(set(self.key_to_prompt[k] for k in active_inst))
        pb = np.zeros_like(skeleton, bool)
        for k in active_inst:
            if k in sr['obj_bounds']:
                pb |= sr['obj_bounds'][k]
        if pb.any():
            src_bdist = ndi.distance_transform_edt(~pb).astype(np.float32)
        else:
            pb = np.zeros_like(skeleton, bool)
            src_bdist = np.full(skeleton.shape, 1e6, np.float32)
        out = dict(
            prompts={k: {kk: vv for kk, vv in v.items() if kk != 'mask'}
                     for k, v in prompts.items()},
            prompt_base={k: self.key_to_prompt[k] for k in prompts},
            verified=verified_base,
            verified_instances=verified_inst,
            active=active_base,
            active_instances=active_inst,
            prior_boundary=pb, src_bdist=src_bdist,
        )
        self.timers['verify'] += time.time() - t0
        self._verify_cache[key] = out
        return out

    # ------------------------------------------------------------------ match
    def _match_sig(self, CT, reverse, iters, seed):
        cs_u = self.CS[:int(self.cfg['max_src_corners'])]
        ct_u = CT[:int(self.cfg['max_tgt_corners'])]
        return (_corners_signature(cs_u), _corners_signature(ct_u),
                bool(reverse), int(iters), int(seed),
                int(self.cfg['match_topk']), float(self.cfg['match_max_cost']),
                int(self.cfg['match_top_hyps']), int(self.cfg['match_max_maps']),
                float(self.cfg['dir_thr']), float(self.cfg['thr']),
                bool(reverse))

    def match(self, CT, reverse: bool, iters: int, seed: int) -> Dict:
        sig = self._match_sig(CT, reverse, iters, seed)
        if sig in self._match_cache:
            return self._match_cache[sig]
        t0 = time.time()
        kw = dict(topk=self.cfg['match_topk'],
                  max_cost=self.cfg['match_max_cost'],
                  iters=int(iters), seed=int(seed),
                  thr=float(self.cfg['thr']),
                  dir_thr=float(self.cfg['dir_thr']),
                  max_hypotheses=self.cfg['match_top_hyps'],
                  max_maps=self.cfg['match_max_maps'],
                  lo=(0.2 if reverse else 0.1),
                  hi=(10.0 if reverse else 5.0),
                  thr_div_peak=(1 if reverse else 0))
        CS_u = self.CS[:int(self.cfg['max_src_corners'])]
        CT_u = CT[:int(self.cfg['max_tgt_corners'])]
        if not reverse:
            res = SM.match_corners(CS_u, CT_u, **kw)
            hyps = res['hypotheses']
            maps_by_pair = res['maps_by_pair']
            assigns = res['assigns']
            uok = res['uok']
        else:
            # match CT (as source) -> CS (as target); invert to unified CS->CT
            res_rev = SM.match_corners(CT_u, CS_u, **kw)
            maps_fwd = {}
            for (i_t, j_s), maps in res_rev.get('maps_by_pair', {}).items():
                maps_fwd[(j_s, i_t)] = _invert_maps(maps)
            assigns_fwd = {k: v[0]['assign'] for k, v in maps_fwd.items()}
            Uf = res_rev['U'].T
            uok = Uf <= self.cfg['match_max_cost']
            hyps = []
            for h in res_rev['hypotheses']:
                T_inv = SM.invert_similarity(h['T'])
                h2 = SM.refine_hypothesis(
                    T_inv, CS_u, CT_u, assigns_fwd, uok,
                    thr=float(self.cfg['thr']), dir_thr=float(self.cfg['dir_thr']),
                    maps_by_pair=maps_fwd)
                if h2 is None:
                    continue
                h2['median_d'] = float(np.median(h2['d']))
                h2['mean_dir_deg'] = float(np.mean(h2['dir']))
                h2['score'] = float(h2['n']) - 0.5 * h2['median_d'] - \
                    0.002 * h2['mean_dir_deg']
                # h2['assigns'] already frozen by refine_hypothesis
                hyps.append(h2)
            hyps.sort(key=lambda z: -z['score'])
            kept = []
            for h in hyps:
                dup = False
                for q in kept:
                    if (abs(h['s'] - q['s']) / max(q['s'], 1e-9) < 0.08 and
                            np.linalg.norm(h['R'] - q['R']) < 0.15 and
                            np.linalg.norm(h['T'][:3, 3] - q['T'][:3, 3]) < 0.15):
                        dup = True
                        break
                if not dup:
                    kept.append(h)
                if len(kept) >= self.cfg['match_top_hyps']:
                    break
            hyps = kept
            maps_by_pair = maps_fwd
            res = res_rev
        dt = time.time() - t0
        self.timers['match'] += dt
        out = dict(
            direction='depth_to_rgb' if reverse else 'rgb_to_depth',
            hypotheses=hyps, maps_by_pair=maps_by_pair,
            n_candidates=int(res.get('n_candidates', 0)),
            n_pairs=int(res.get('n_pairs', 0)),
            peaks=[dict(center=float(p['center']), sigma=float(p['sigma']),
                        support=float(p['support']))
                   for p in res.get('peaks', [])],
            time_s=dt, iters=int(iters), seed=int(seed),
            n_triples_sampled=int(res.get('n_triples_sampled', 0)),
            n_triples_valid=int(res.get('n_triples_valid', 0)),
            n_hyps_refined=int(res.get('n_hyps_refined', 0)),
            n_hyp_candidates=int(res.get('n_hyp_candidates', 0)),
        )
        self._match_cache[sig] = out
        return out

    # ------------------------------------------------------------- evaluation
    def eval_obs(self, T) -> Dict:
        t0 = time.time()
        obs = AC.evaluate_pose_observation(T, self.witness, self.Kt)
        self.timers['eval'] += time.time() - t0
        return obs

    def evaluate_hyp(self, h, CT, maps_by_pair) -> Dict:
        obs = self.eval_obs(h['T'])
        assigns = list(h.get('assigns', []))
        assigns_map = {(int(a), int(b)): asg
                       for (a, b), asg in zip(h['inl'], assigns)}
        cv = AC.correspondence_cv(
            h['inl'], self.CS, CT, maps_by_pair=maps_by_pair,
            src_hw=self.src_hw, assigns_map=assigns_map)
        variant = self.cfg.get('gate_variant', 'full')
        gate = AC.evaluate_gate(
            obs, variant=variant, cv=cv,
            require_cv=bool(self.cfg.get('require_cv', 0)))
        if self.cfg['accept_gate']:
            accepted = bool(gate['pass_'])
        else:
            accepted = True  # ablation: no submission gate
        reasons = list(gate['reasons']) + list(cv['reasons'])
        return dict(
            accepted=accepted,
            T=h['T'], s=float(h['s']), pairs=list(h['inl']),
            assigns=assigns,
            n_pairs=int(h['n']), median_d=float(h.get('median_d', 0.0)),
            mean_dir_deg=float(h.get('mean_dir_deg', 0.0)),
            support_score=float(h.get('score', 0.0)),
            obs=obs, gate=gate, cv=cv, reasons=reasons,
            gate_variant=variant,
        )

    def evaluate_branch(self, name: str, match_res: Dict, CT) -> Dict:
        maps_by_pair = match_res['maps_by_pair']
        hyps = match_res['hypotheses']
        evals = []
        for h in hyps:
            e = self.evaluate_hyp(h, CT, maps_by_pair)
            evals.append(e)
        selected = None
        if evals:
            if self.cfg['accept_gate']:
                passing = [e for e in evals if e['accepted']]
                if passing:
                    passing.sort(key=lambda e: (-e['gate']['score'],
                                                -e['n_pairs'],
                                                e['median_d']))
                    selected = passing[0]
            else:
                evals_sorted = sorted(
                    evals, key=lambda e: (-e['n_pairs'], e['median_d'],
                                          e['mean_dir_deg']))
                selected = evals_sorted[0]
                selected['accepted'] = True
        # compact hypothesis logs (drop full obs for non-selected? keep summary)
        hlog = []
        for e in evals:
            hlog.append(dict(
                n_pairs=e['n_pairs'], s=round(e['s'], 4),
                median_d=round(e['median_d'], 4),
                mean_dir_deg=round(e['mean_dir_deg'], 2),
                support_score=round(e['support_score'], 3),
                accepted=e['accepted'],
                obs={k: (round(float(v), 4) if isinstance(v, (int, float)) else v)
                     for k, v in e['obs'].items()},
                gate={k: (bool(v) if k == 'pass_' else
                          (round(float(v), 4) if isinstance(v, (int, float)) else v))
                      for k, v in e['gate'].items()},
                cv=dict(status=e['cv']['status'],
                        ratio=round(float(e['cv']['ratio']), 3),
                        median_dist=round(float(e['cv']['median_dist']), 4),
                        n_unique=e['cv']['n_unique'],
                        n_groups=e['cv']['n_groups'],
                        heldout_total=e['cv']['heldout_total'],
                        heldout_inliers=e['cv']['heldout_inliers'],
                        reasons=e['cv']['reasons']),
                reasons=e['reasons'],
            ))
        return dict(
            branch=name, accepted=bool(selected is not None and
                                       selected.get('accepted', False)),
            selected=selected, hyps_log=hlog,
            n_candidates=match_res['n_candidates'],
            n_pairs_compat=match_res['n_pairs'],
            peaks=match_res['peaks'], match_time_s=match_res['time_s'],
            iters=match_res['iters'], seed=match_res['seed'],
            match_stats=dict(
                n_triples_sampled=match_res.get('n_triples_sampled', 0),
                n_triples_valid=match_res.get('n_triples_valid', 0),
                n_hyps_refined=match_res.get('n_hyps_refined', 0),
                n_hyp_candidates=match_res.get('n_hyp_candidates', 0)),
        )

    # ------------------------------------------------------------ dual combine
    def combine_dual(self, brs: List[Dict], CT) -> Dict:
        names = [b['branch'] for b in brs]
        accepted_brs = [b for b in brs if b['accepted'] and
                        b['selected'] is not None]
        log = dict(branches=names,
                   accepted={b['branch']: b['accepted'] for b in brs},
                   consistency=None, merge=None, reason='')
        if self.cfg['accept_gate'] and not accepted_brs:
            log['reason'] = 'no_branch_accepted'
            return dict(candidate=None, accepted=False, log=log)
        if not accepted_brs:
            accepted_brs = [b for b in brs if b['selected'] is not None]
        if not accepted_brs:
            log['reason'] = 'no_hypothesis'
            return dict(candidate=None, accepted=False, log=log)
        if len(accepted_brs) == 1:
            e = accepted_brs[0]['selected']
            log['reason'] = 'single_branch_only'
            log['selected_branch'] = accepted_brs[0]['branch']
            return dict(candidate=e, accepted=True, log=log)
        b1, b2 = accepted_brs[0], accepted_brs[1]
        e1, e2 = b1['selected'], b2['selected']
        variant = self.cfg.get('gate_variant', 'full')
        maps = {}
        for b in brs:
            maps.update(b.get('maps_by_pair') or {})
        # branch-level assigns map for merged contract / CV
        assigns_map = {}
        for e in (e1, e2):
            for (s_, t_), asg in zip(e['pairs'], e.get('assigns', [])):
                assigns_map[(int(s_), int(t_))] = asg

        def _make_merged(pairs_merge, log_extra=None):
            T0, s0 = _pose_from_pairs(pairs_merge, self.CS, CT)
            if T0 is None or len(pairs_merge) < 3:
                return None
            con = _merge_contract(T0, pairs_merge, self.CS, CT, maps,
                                  thr=float(self.cfg['thr']),
                                  dir_thr=float(self.cfg['dir_thr']))
            if con is None:
                return None
            pairs_m = con['pairs']; assigns_m = con['assigns']
            amap = {(int(a), int(b)): asg
                    for (a, b), asg in zip(pairs_m, assigns_m)}
            obs = self.eval_obs(con['T'])
            cv = AC.correspondence_cv(
                list(dict.fromkeys(pairs_m)), self.CS, CT,
                maps_by_pair=maps, src_hw=self.src_hw, assigns_map=amap)
            gate = AC.evaluate_gate(
                obs, variant=variant, cv=cv,
                require_cv=bool(self.cfg.get('require_cv', 0)))
            merge_pass = bool(gate['pass_']) if self.cfg['accept_gate'] else True
            return dict(accepted=merge_pass, T=con['T'], s=con['s'],
                        pairs=pairs_m, assigns=assigns_m,
                        n_pairs=len(pairs_m),
                        median_d=con['median_d'],
                        mean_dir_deg=con['mean_dir_deg'],
                        support_score=float(len(pairs_m)),
                        obs=obs, gate=gate, cv=cv,
                        reasons=list(gate['reasons']) + list(cv['reasons']),
                        merged=True, merged_from=names)

        if not self.cfg['branch_validate']:
            pairs_list = [(b1['branch'], e1['gate']['score'], e1['pairs']),
                          (b2['branch'], e2['gate']['score'], e2['pairs'])]
            if self.cfg['dedup']:
                mp = AC.merge_pairs_ancestry(pairs_list, self.CS, CT)
                pairs_merge = mp['pairs']
            else:
                pairs_merge = AC.merge_pairs_raw(pairs_list)
            mc = _make_merged(pairs_merge)
            if mc is None:
                best = e1 if e1['gate']['score'] >= e2['gate']['score'] else e2
                log['reason'] = 'merge_fit_failed'
                return dict(candidate=best, accepted=True, log=log)
            log['merge'] = dict(merged=True, legacy=True,
                                n_pairs=mc['n_pairs'])
            if self.cfg['accept_gate'] and not mc['accepted']:
                best = e1 if e1['gate']['score'] >= e2['gate']['score'] else e2
                log['merge_rejected_reasons'] = mc['reasons']
                log['reason'] = 'legacy_merge_rejected_gate'
                return dict(candidate=best, accepted=True, log=log)
            return dict(candidate=mc, accepted=True, log=log)
        cons = AC.pose_consistency(e1['T'], e2['T'], e1['pairs'], e2['pairs'],
                                   self.CS, CT)
        log['consistency'] = cons
        if not cons['consistent']:
            log['reason'] = 'branches_inconsistent:' + ','.join(cons['reasons'])
            best = e1 if e1['gate']['score'] >= e2['gate']['score'] else e2
            log['selected_branch'] = b1['branch'] if best is e1 else b2['branch']
            return dict(candidate=best, accepted=True, log=log)
        if not self.cfg.get('merge_branches', 1):
            log['reason'] = 'merge_disabled_select_best'
            best = e1 if e1['gate']['score'] >= e2['gate']['score'] else e2
            log['selected_branch'] = b1['branch'] if best is e1 else b2['branch']
            return dict(candidate=best, accepted=True, log=log)
        branch_info = [(b1['branch'], e1['gate']['score'], e1['pairs']),
                       (b2['branch'], e2['gate']['score'], e2['pairs'])]
        if self.cfg['dedup']:
            mp = AC.merge_pairs_ancestry(branch_info, self.CS, CT)
            pairs_merge = mp['pairs']
            dedup_log = dict(dedup=True, n_unique=len(pairs_merge),
                             duplicates_dropped=mp['duplicates_dropped'])
        else:
            pairs_merge = AC.merge_pairs_raw(branch_info)
            dedup_log = dict(dedup=False, n_entries=len(pairs_merge),
                             n_unique=len(set(pairs_merge)))
        mc = _make_merged(pairs_merge)
        if mc is None:
            log['reason'] = 'merge_fit_failed'
            best = e1 if e1['gate']['score'] >= e2['gate']['score'] else e2
            log['selected_branch'] = b1['branch'] if best is e1 else b2['branch']
            return dict(candidate=best, accepted=True, log=log)
        merge_pass = bool(mc['accepted'])
        dedup_log.update(
            gate_pass=bool(mc['gate']['pass_']),
            cv_status=mc['cv']['status'],
            cv_ratio=round(float(mc['cv']['ratio']), 3),
            obs_score=round(float(mc['gate']['score']), 4),
            n_contract_pairs=int(mc['n_pairs']),
            median_d=round(float(mc['median_d']), 4),
            mean_dir_deg=round(float(mc['mean_dir_deg']), 2))
        log['merge'] = dedup_log
        pool = [e1, e2]
        if merge_pass:
            pool.append(mc)
        else:
            log['merge_rejected_reasons'] = mc['reasons']
        if self.cfg['accept_gate']:
            pool.sort(key=lambda e: (-e['gate']['score'], -e['n_pairs']))
        else:
            pool.sort(key=lambda e: (-e['n_pairs'], e['median_d']))
        chosen = pool[0]
        log['chosen'] = ('merged' if chosen is mc else
                         (b1['branch'] if chosen is e1 else b2['branch']))
        log['reason'] = 'merged' if chosen is mc else 'kept_best_single_branch'
        return dict(candidate=chosen, accepted=True, log=log)

    def _choose_major(self, CT) -> Dict:
        if self.cfg['major'] in ('rgb', 'depth'):
            return dict(major=self.cfg['major'], mode='fixed')
        sig = _corners_signature(CT)
        if sig in self._disc_cache:
            return self._disc_cache[sig]
        CS_u = self.CS[:int(self.cfg['max_src_corners'])]
        CT_u = CT[:int(self.cfg['max_tgt_corners'])]
        Ns, Nt = len(CS_u), len(CT_u)
        U = np.full((Ns, Nt), 10.0, float)
        for s in range(Ns):
            for t in range(Nt):
                c, _ = SM.typed_unary_cost(
                    CS_u[s], CT_u[t], angle_tol=25.0,
                    max_inc=4)
                U[s, t] = c
        def disc_rows(M):
            vals = []
            for r in M:
                o = np.sort(r)
                if len(o) < 2:
                    vals.append(0.0)
                    continue
                vals.append(float(o[1] - o[0]))
            vals = np.asarray(vals)
            return dict(margin_med=float(np.median(vals)) if len(vals) else 0.0,
                        disc_frac=float(np.mean(vals >= 0.10)) if len(vals) else 0.0,
                        n=int(len(vals)))
        src = disc_rows(U)
        tgt = disc_rows(U.T)
        src_key = (src['disc_frac'], src['margin_med'])
        tgt_key = (tgt['disc_frac'], tgt['margin_med'])
        major = 'rgb' if src_key >= tgt_key else 'depth'
        out = dict(major=major, mode='adaptive_descriptor_discriminability',
                   src_disc=src, tgt_disc=tgt)
        self._disc_cache[sig] = out
        return out

    def _budget_iters(self, n_branches: int) -> int:
        if self.cfg['budget_mode'] == 'total':
            denom = max(1, int(self.cfg['cycle']) * int(n_branches))
            return max(1, int(self.cfg['total_iters']) // denom)
        return int(self.cfg['per_block_iters'])

    def run(self) -> Dict:
        t_all = time.time()
        state = self.initial_state()
        state_committed = state
        T_committed = None
        pairs_committed = None
        obs_committed = None
        cv_committed = None
        corr_committed = None
        blocks = []
        total_proposals = 0
        total_branch_calls = 0
        total_sampled = 0
        total_valid_tri = 0
        total_refined = 0
        prev_gate_score = None
        for k in range(int(self.cfg['cycle'])):
            tb = time.time()
            CT = state['CT']
            dual = bool(self.cfg['dual'])
            if dual:
                n_br = 2
                branch_names = ['rgb', 'depth']
                major_info = dict(major='dual', mode='dual')
            else:
                n_br = 1
                major_info = self._choose_major(CT)
                branch_names = [major_info['major']]
            iters_this = self._budget_iters(n_br)
            seed_this = int(self.cfg['seed']) + \
                (k if self.cfg['fixed_state_reproposal'] else 0)
            brs = []
            for name in branch_names:
                total_branch_calls += 1
                try:
                    mres = self.match(CT, reverse=(name == 'depth'),
                                      iters=iters_this, seed=seed_this)
                    total_proposals += int(iters_this)
                    total_sampled += int(mres.get('n_triples_sampled', 0))
                    total_valid_tri += int(mres.get('n_triples_valid', 0))
                    total_refined += int(mres.get('n_hyps_refined', 0))
                    br = self.evaluate_branch(name, mres, CT)
                    br['maps_by_pair'] = mres['maps_by_pair']
                except Exception as e:
                    br = dict(branch=name, accepted=False, selected=None,
                              hyps_log=[], n_candidates=0, n_pairs_compat=0,
                              peaks=[], match_time_s=0.0, iters=iters_this,
                              seed=seed_this,
                              error=f'{type(e).__name__}: {e}')
                brs.append(br)
            if dual:
                try:
                    comb = self.combine_dual(brs, CT)
                    cand = comb['candidate']
                    comb_log = comb['log']
                except Exception as e:
                    sel = [b['selected'] for b in brs if b['selected']]
                    cand = sel[0] if sel else None
                    comb_log = dict(reason='combine_error',
                                    error=f'{type(e).__name__}: {e}')
            else:
                b = brs[0]
                cand = b.get('selected') if b.get('accepted') else None
                comb_log = dict(single_branch=b['branch'],
                                accepted=b['accepted'])
                if b.get('error'):
                    comb_log['error'] = b['error']
            # strip maps_by_pair before logging
            for b in brs:
                b.pop('maps_by_pair', None)
            if cand is None:
                blocks.append(dict(
                    block=k + 1, major=major_info, dual=dual,
                    iters_per_branch=iters_this, seed=seed_this,
                    branches=[{kk: vv for kk, vv in b.items()
                               if kk not in ('selected',)} for b in brs],
                    combine=comb_log, decision='rejected_no_accepted_hyp',
                    keep_previous=True, time_s=time.time() - tb,
                    state_after=_edge_summary(state),
                ))
                break
            decision = 'accepted'
            reject_reason = None
            if self.cfg['accept_gate'] and T_committed is not None:
                prev_score = float(prev_gate_score)
                cand_score = float(cand['gate']['score'])
                min_gain = float(self.cfg['min_accept_gain'])
                if cand_score < prev_score + min_gain - 1e-9:
                    decision = 'rejected_below_prev'
                    reject_reason = ('score_below_previous',
                                     round(cand_score, 4), round(prev_score, 4))
            blk_log = dict(
                block=k + 1, major=major_info, dual=dual,
                iters_per_branch=iters_this, seed=seed_this,
                branches=[{kk: vv for kk, vv in b.items()
                           if kk not in ('selected', 'maps_by_pair')}
                          for b in brs],
                combine=comb_log,
                candidate=dict(
                    T=_jsonify(cand['T']),
                    s=round(float(cand['s']), 5),
                    n_pairs=int(cand['n_pairs']),
                    merged=bool(cand.get('merged', False)),
                    obs_score=round(float(cand['gate']['score']), 4),
                    obs_gate_pass=bool(cand['gate']['pass_']),
                    cv_status=cand['cv']['status'],
                    cv_ratio=round(float(cand['cv']['ratio']), 3),
                    obs={kk: (round(float(vv), 4)
                              if isinstance(vv, (int, float)) else vv)
                         for kk, vv in cand['obs'].items()},
                    gate_reasons=cand['gate']['reasons'],
                    cv_reasons=cand['cv']['reasons'],
                ),
                decision=decision, reject_reason=reject_reason,
                keep_previous=bool(decision != 'accepted'),
            )
            if decision != 'accepted':
                blk_log['time_s'] = time.time() - tb
                blk_log['state_after'] = _edge_summary(state)
                blocks.append(blk_log)
                # identical state + seed would repeat the same rejected
                # proposal; stop (budget already logged)
                break
            # atomic commit: compute state snapshot for accepted pose; an
            # inner state-update failure keeps the previously committed snapshot
            try:
                v = self.verify_source(cand['T'], state['D'], state['skeleton'])
                if self.cfg['fixed_state_reproposal']:
                    new_state = state_committed
                elif self.cfg['update_state']:
                    new_state = self._make_target_state(v['src_bdist'])
                    self.timers['update'] += new_state.get('_update_time_s', 0.0)
                else:
                    new_state = state
            except Exception as e:
                blk_log['decision'] = 'rejected_update_error'
                blk_log['reject_reason'] = f'{type(e).__name__}: {e}'
                blk_log['keep_previous'] = True
                blk_log['time_s'] = time.time() - tb
                blk_log['state_after'] = _edge_summary(state_committed)
                blocks.append(blk_log)
                break
            T_committed = cand['T']
            pairs_committed = cand['pairs']
            obs_committed = cand['obs']
            cv_committed = cand['cv']
            prev_gate_score = float(cand['gate']['score'])
            corr_committed = AC.corr_records(
                cand['pairs'], self.CS, CT,
                assigns=cand.get('assigns'))
            cand_committed = cand
            state_committed = new_state
            state = new_state
            blk_log.update(
                source_verify=dict(
                    verified=v['verified'], active=v['active'],
                    verified_instances=v['verified_instances'],
                    active_instances=v['active_instances'],
                    status={p: v['prompts'][p].get('status')
                            for p in v['prompts']},
                ),
                state_after=_edge_summary(state),
                time_s=time.time() - tb,
            )
            blocks.append(blk_log)
        # final result snapshot (correspondence coords stored at fit time)
        recs = corr_committed if corr_committed is not None else []
        out = dict(
            T=(None if T_committed is None else _jsonify(T_committed)),
            s=(None if T_committed is None else
               round(float(np.cbrt(np.linalg.det(T_committed[:3, :3]))), 5)),
            has_pose=bool(T_committed is not None),
            correspondences=recs,
            blocks=blocks,
            state_summary=_edge_summary(state_committed),
            timers=dict(**{k: round(v, 4) for k, v in self.timers.items()}),
            total_time_s=time.time() - t_all,
            total_proposals=total_proposals,
            total_branch_calls=total_branch_calls,
            total_triples_sampled=total_sampled,
            total_triples_valid=total_valid_tri,
            total_hyps_refined=total_refined,
            n_source_corners=len(self.CS),
            n_target_corners_final=len(state_committed['CT']),
            cfg=dict(self.cfg),
        )
        return out
