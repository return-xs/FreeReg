"""Anchor-D5 coarse candidate contract and selector.

Contract (frozen, no training / no GT / no threshold classification):
- candidate bank = mandatory TF-Global V2 default top1 anchor + SP proposal slots
  (optionally D4 slots in ablations; anchor-only mode is supported), all valid
  SE(3) T_s2t transforms;
- every candidate is independently scored by the exact frozen TF-Global D5
  composite likelihood:
      S_D5(T) = obj_sel.score(x) + 0.05 * obj_search.score(x)
  with D5 declared structural representations (point_cache_2500 source and
  filled_target_field target) and explicit default scoring sigmas sg=.15, st=.40;
- selection = argmax over candidates; ties follow candidate order (anchor first);
  the selected original T is returned without extra refinement;
- candidate multiplicity does not vote (no rotation-only consensus, no slots);
- any invalid SE(3) candidate or any non-finite candidate score fails the pair
  explicitly (never silently dropped from the argmax pool).
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from experiments.freereg_coarsepose.continuous_global import ContinuousObjective
from experiments.freereg_swapview.swapview_common import paths

ROOT = Path('/home/data/return/paper_exam/FreeReg')
D5_SCORER_VERSION = 'anchor_d5_common_tfglobal_v2_v2'
D5_OBJ_SEL = dict(n_eval=400, w_exp=2.0, w_floor=0.0)
D5_OBJ_SEARCH = dict(n_eval=350, w_exp=1.0, w_floor=0.3)
D5_SEARCH_WEIGHT = 0.05
# explicit score_batch sigmas equal to TF-Global D5 defaults
D5_SG = 0.15
D5_ST = 0.40


def _valid_se3(T):
    """Strict finite rigid SE(3) validity check for every selector candidate."""
    try:
        T = np.asarray(T, dtype=np.float64)
    except Exception:
        return False
    if T.shape != (4, 4) or not np.isfinite(T).all():
        return False
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        return False
    R = T[:3, :3]
    if float(np.abs(R.T @ R - np.eye(3)).max()) > 1e-3:
        return False
    if abs(float(np.linalg.det(R)) - 1.0) > 1e-3:
        return False
    return True


def _load_cache(path):
    z = np.load(path)
    P = np.asarray(z['P'], dtype=np.float64)
    NP = np.asarray(z['NP'], dtype=np.float64)
    wP = np.asarray(z['wP'], dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or NP.shape != P.shape or wP.shape != (P.shape[0],):
        raise ValueError('bad cache shapes at ' + str(path))
    if not (np.isfinite(P).all() and np.isfinite(NP).all() and np.isfinite(wP).all()):
        raise ValueError('nonfinite cache at ' + str(path))
    return P, NP, wP


def make_d5_objectives(dataset, row, base=None):
    """Load D5's declared structural representation caches and build frozen D5 objectives.

    ``base`` optional cache base (used only for explicit approved new-split
    confirmation; default keeps canonical dataset base).
    """
    base = Path(base) if base is not None else paths(dataset, row)['base']
    src = base / 'structural_cache/src' / row['image_file'].replace('.png', '.npz')
    tgt = base / 'structural_cache/tgt_conf_adap_v2' / row['cloud_file'].replace('.npy', '.npz')
    Ps, NPs, wPs = _load_cache(src)
    Pt, NPt, wPt = _load_cache(tgt)
    obj_search = ContinuousObjective(Ps, NPs, wPs, Pt, NPt, wPt, **D5_OBJ_SEARCH)
    obj_sel = ContinuousObjective(Ps, NPs, wPs, Pt, NPt, wPt, **D5_OBJ_SEL)
    return obj_search, obj_sel


def candidate_rotvec_translation(Ts):
    X = []
    for T in Ts:
        T = np.asarray(T, dtype=np.float64)
        rv = Rot.from_matrix(T[:3, :3]).as_rotvec()
        X.append(np.r_[rv, T[:3, 3]])
    return np.asarray(X, dtype=np.float64)


def score_candidates_d5(anchor_T, sp_Ts, d4_Ts=None, include_anchor=True,
                        include_d4=False, include_sp=True, dataset=None, row=None,
                        objectives=None):
    """Score candidate bank with the frozen common D5 composite likelihood.

    Candidate ordering: anchor (if included) -> D4 ranks (if included) -> SP ranks
    (if included). Returns deterministic metadata + selected original T. No GT is
    accepted, imported or read here. Any invalid candidate or non-finite score
    raises instead of silently shrinking the candidate bank.
    """
    Ts = []
    roles = []
    sources = []
    ranks = []
    if include_anchor:
        if anchor_T is None:
            raise ValueError('anchor_T is None but include_anchor=True')
        Ts.append(np.asarray(anchor_T, dtype=np.float64))
        roles.append('anchor'); sources.append('anchor'); ranks.append(0)
    if include_d4:
        if not d4_Ts:
            raise ValueError('include_d4=True but no D4 candidates')
        for i, T in enumerate(d4_Ts):
            Ts.append(np.asarray(T, dtype=np.float64))
            roles.append(f'd4_rank{i}'); sources.append('d4'); ranks.append(i)
    if include_sp:
        for i, T in enumerate(sp_Ts or []):
            Ts.append(np.asarray(T, dtype=np.float64))
            roles.append(f'sp_rank{i}'); sources.append('sp'); ranks.append(i)
    if not Ts:
        raise ValueError('empty candidate bank')
    for i, T in enumerate(Ts):
        if not _valid_se3(T):
            raise ValueError(f'invalid SE(3) candidate at bank index {i} role {roles[i]}')
    if objectives is None:
        objectives = make_d5_objectives(dataset, row)
    obj_search, obj_sel = objectives
    X = candidate_rotvec_translation(Ts)
    s_search = np.asarray(obj_search.score_batch(X, sg=D5_SG, st=D5_ST), dtype=np.float64).reshape(-1)
    s_sel = np.asarray(obj_sel.score_batch(X, sg=D5_SG, st=D5_ST), dtype=np.float64).reshape(-1)
    if s_search.shape != (len(Ts),) or s_sel.shape != (len(Ts),):
        # fallback for unexpected vector/matrix return shape
        s_search = np.asarray([float(obj_search.score(x, sg=D5_SG, st=D5_ST)) for x in X], dtype=np.float64)
        s_sel = np.asarray([float(obj_sel.score(x, sg=D5_SG, st=D5_ST)) for x in X], dtype=np.float64)
    if not (np.isfinite(s_search).all() and np.isfinite(s_sel).all()):
        raise ValueError('nonfinite D5 objective component score')
    scores = s_sel + D5_SEARCH_WEIGHT * s_search
    if not np.isfinite(scores).all():
        raise ValueError('nonfinite D5 composite candidate score')
    # deterministic argmax: first candidate wins ties (anchor-first ordering)
    bi = int(np.argmax(scores))
    anchor_score = float(scores[0]) if include_anchor else None
    best_sp = None
    sp_idx = [i for i, s in enumerate(sources) if s == 'sp']
    if sp_idx:
        j = max(sp_idx, key=lambda i: (scores[i], -i))
        best_sp = float(scores[j])
    return dict(
        ok=True, error=None,
        scorer_version=D5_SCORER_VERSION,
        d5_obj_sel=D5_OBJ_SEL, d5_obj_search=D5_OBJ_SEARCH,
        d5_search_weight=D5_SEARCH_WEIGHT, d5_sg=D5_SG, d5_st=D5_ST,
        n_candidates=len(Ts), n_finite=len(Ts),
        candidate_roles=roles, candidate_sources=sources,
        candidate_scores=[float(x) for x in scores],
        selected_index=bi, selected_role=roles[bi], selected_source=sources[bi],
        selected_rank=int(ranks[bi]), selected_score=float(scores[bi]),
        anchor_score=anchor_score,
        best_sp_score=best_sp,
        delta_vs_anchor=(float(scores[bi] - anchor_score) if anchor_score is not None else None),
        T=np.asarray(Ts[bi], dtype=np.float64).tolist(),
        include_anchor=bool(include_anchor), include_d4=bool(include_d4),
        include_sp=bool(include_sp),
    )
