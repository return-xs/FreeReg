"""Only replace an accepted coarse match when both local directions support it."""
from dataclasses import dataclass

import numpy as np
import torch

from .fine_match import (_coarse_graph, make_shortlist, query_window, select_matches,
                         target_window)


@dataclass(frozen=True)
class GuardConfig:
    min_local_gain: float = 0.015

    def __post_init__(self):
        if not 0 < self.min_local_gain <= 2:
            raise ValueError('min_local_gain must be in (0, 2]')


def local_proposal(blocks, i0, j0, q_uv, t_uv, kind, peak_radius, min_margin, min_gain):
    """Return (i, j, gain, old_margins, new_margins), or no proposal.

    The global maximum of the same-evidence local matrix is mutual best. Require
    it to be unique, and compare signed per-direction distance to the best
    *different peak* at both the old and the new locations.
    """
    bits = np.isfinite(blocks[0]).astype(np.uint8) + 2*np.isfinite(blocks[1]).astype(np.uint8)
    score = np.where(bits == kind, np.nan_to_num(blocks, nan=0).sum(axis=0) / (2 if kind == 3 else 1), -np.inf)
    if kind == 0 or not np.isfinite(score[i0,j0]):
        return None
    i, j = np.unravel_index(np.argmax(score), score.shape)
    gain = float(score[i,j] - score[i0,j0])
    if gain < min_gain or (score == score[i,j]).sum() != 1:
        return None
    channels = [k for k in (0,1) if kind & (1 << k)]
    if any(blocks[k,i,j] < blocks[k,i0,j0] for k in channels):
        return None

    def margins(a, b):
        far_q = ((q_uv - q_uv[a])**2).sum(axis=1) > peak_radius**2
        far_t = ((t_uv - t_uv[b])**2).sum(axis=1) > peak_radius**2
        forward = score[a, far_t]
        backward = score[far_q, b]
        if not np.isfinite(forward).any() or not np.isfinite(backward).any():
            return None
        return np.asarray([score[a,b] - forward.max(), score[a,b] - backward.max()])

    prev, new = margins(i0,j0), margins(i,j)
    if prev is None or new is None or np.any(new < min_margin) or np.any(new < prev):
        return None
    return int(i), int(j), gain, prev, new


def _normalized(blocks):
    out, valid = [], []
    for x in blocks:
        good = np.isfinite(x).all(axis=1) & (np.linalg.norm(np.nan_to_num(x), axis=1) > 1e-7)
        clean = np.where(good[:,None], x, 0)
        out.append(clean / np.maximum(np.linalg.norm(clean,axis=1,keepdims=True), 1e-12))
        valid.append(good)
    return out, valid


@dataclass
class GuardedMatches:
    uv: np.ndarray
    ids: np.ndarray
    edges: object
    margin: np.ndarray
    diagnostics: dict
    provenance: dict


def match(ext, native_depth, native_ids, mc, cfg, guard, dataset_cfg, device):
    edges = _coarse_graph(ext.query, ext.target, mc, device)
    short = make_shortlist(edges, cfg.shortlist_topk)
    base, margins = select_matches(short, mc, ext.image_uv, ext.native_uv)
    base_uv, base_ids = ext.image_uv[base.q], ext.target_ids[base.t]
    uv, ids = base_uv.copy(), base_ids.copy()
    final = base[np.arange(len(base))]
    output_margin = margins.copy()
    n = len(base)
    moved = np.zeros(n, dtype=bool)
    local_gain = np.zeros(n, dtype=np.float32)
    old_scores = np.full((n,2), np.nan, dtype=np.float32)
    old_margins = np.full((n,2), np.nan, dtype=np.float32)
    new_margins = np.full((n,2), np.nan, dtype=np.float32)
    proposed = conflicts = 0
    examined = 0
    if n and ext.fine is not None and not cfg.coarse_only:
        h,w = ext.fine.query_depth.shape
        windows = []
        used_per_region = {}
        for row, grp in enumerate(base.group):
            if len(windows) == cfg.max_seeds:
                break
            if used_per_region.get(grp, 0) >= cfg.seeds_per_region:
                continue
            q0 = base_uv[row]
            t0 = ext.native_uv[base.t[row]]
            Q = query_window(q0,(h,w),cfg)
            T = target_window(t0,native_depth,native_ids,ext.fine.target_xyz,dataset_cfg,cfg)
            # Include both prior endpoints explicitly, without increasing a capped window.
            if not np.any((T == t0).all(axis=1)):
                T = np.vstack((t0, T[:cfg.max_target_window-1]))
            windows.append((row,Q[:,1]*w+Q[:,0],native_ids[T[:,1],T[:,0]]))
            used_per_region[grp] = used_per_region.get(grp, 0) + 1
        all_q = np.unique(np.concatenate([a for _,a,_ in windows]))
        all_ids = np.unique(np.concatenate([t for _,_,t in windows]))
        qcoords = np.column_stack((all_q % w, all_q // w))
        v,u = np.where(native_ids >= 0)
        by_id = np.empty((len(ext.fine.target_xyz),2),dtype=np.int64)
        by_id[native_ids[v,u]] = np.column_stack((u,v))
        target_uv = by_id[all_ids]
        qa, ta = ext.fine.sample(qcoords,target_uv,all_ids)
        QF, QV = _normalized(qa)
        TF, TV = _normalized(ta)
        base_keys = set(base_uv[:,1]*w+base_uv[:,0]); base_targets = set(base_ids)
        reserved_q, reserved_t = set(), set()
        for row, qkeys, tids in windows:
            a,b = np.searchsorted(all_q,qkeys),np.searchsorted(all_ids,tids)
            qkey = base_uv[row,1]*w+base_uv[row,0]
            i0 = int(np.flatnonzero(qkeys==qkey)[0]); j0 = int(np.flatnonzero(tids==base_ids[row])[0])
            blocks = np.full((2,len(a),len(b)),np.nan,dtype=np.float32)
            for k,(x,y,xv,yv) in enumerate(zip(QF,TF,QV,TV)):
                ok = xv[a,None] & yv[None,b]
                blocks[k] = np.where(ok,np.clip(x[a] @ y[b].T,-1,1),np.nan)
            examined += 1
            old_scores[row] = blocks[:,i0,j0]
            p = local_proposal(blocks,i0,j0,qcoords[a],target_uv[b],base.evidence[row],
                               cfg.same_peak_px,mc.min_margin,guard.min_local_gain)
            if p is None:
                continue
            proposed += 1
            i,j,gain,prev,new = p
            qnew,tnew = qkeys[i],tids[j]
            if ((qnew != qkey and qnew in base_keys) or (tnew != base_ids[row] and tnew in base_targets)
                    or qnew in reserved_q or tnew in reserved_t):
                conflicts += 1
                continue
            reserved_q.add(qnew); reserved_t.add(tnew)
            uv[row], ids[row] = qcoords[a[i]], tnew
            final.geo[row], final.diffusion[row] = blocks[:,i,j]
            moved[row] = True
            local_gain[row] = gain
            old_margins[row], new_margins[row] = prev,new
            output_margin[row] = new.min()
    return GuardedMatches(uv,ids,final,output_margin,
                          {'mode':'guarded' if examined else 'coarse_unchanged', 'coarse_edges':len(edges),
                           'shortlist_edges':len(short), 'examined':examined, 'proposed':proposed,
                           'conflicts':conflicts, 'moved':int(moved.sum())},
                          {'base_uv':base_uv,'base_point_ids':base_ids,'moved':moved,'local_gain':local_gain,
                           'old_local_scores':old_scores,'old_local_margins':old_margins,'new_local_margins':new_margins})
