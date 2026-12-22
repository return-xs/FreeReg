"""D1-A frozen-bank rotation-evidence selector.

Frozen contract (training-free, no GT, no hard threshold/classification filter):
- candidate bank is the existing Anchor-D5 dense_grid+raw bank: mandatory frozen
  TF-Global V2 default top1 anchor (not GT) + SP proposal slots; the selected
  candidate's ORIGINAL SE(3) T_s2t is returned unchanged.
- channel 1 (D5): frozen TF-Global D5 composite likelihood score S_D5(T) via
  ``anchor_d5_selector.score_candidates_d5`` (same caches, objectives and sigmas).
- channel 2 (rotation evidence): source/target D1-D3 structural-cache normals
  (target filled_target_field) are unit-normalized; one single RandomState(0)
  draws N=300 source indices then N=300 target indices without replacement;
  cache weights wP (signed cache values allowed, normalized by their sum) weight
  the relative-rotation-sensitive, translation- and normal-sign-invariant kernel
      E_rot(T) = mean_{k in {5,10,25,50}}
                 sum_{a,b} w_a v_b exp(-k (1 - ((R n_a) . n_b)^2)).
  No GT, no candidate labels, no threshold classification.
- combination: per pair over the candidate bank, population z-score each channel
  (std <= 1e-12 -> all-zero z, numeric degeneracy guard), score
      S_i = z_D5_i + LAMBDA_ROT * z_rot_i,  LAMBDA_ROT = 0.1 frozen.
  Selection = argmax S_i; ties follow candidate order (anchor first). No slot
  voting, no extra refinement, no pose modification.
- any invalid SE(3) candidate, non-finite score/input or bad cache raises the
  pair explicitly (never silently shrinks the argmax pool).
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np

from experiments.freereg_swapview.swapview_common import paths
from experiments.freereg_swapview.anchor_d5_selector import (
    _valid_se3, make_d5_objectives, score_candidates_d5,
)

ROOT = Path('/home/data/return/paper_exam/FreeReg')
D1A_SCORER_VERSION = 'd1a_multiscale_normal_zadd_v1_20261220'
KERNEL_KAPPAS = (5.0, 10.0, 25.0, 50.0)
LAMBDA_ROT = 0.1
NORMAL_SUBSAMPLE = 300
SUBSAMPLE_SEED = 0
ZSCORE_STD_EPS = 1e-12
WEIGHT_CANCEL_EPS = 1e-12  # numeric near-cancellation guard for signed cache weights


def _load_normal_cache(path):
    """Load P/NP/wP cache and return unit-normalized normals + weight vector."""
    z = np.load(path)
    NP = np.asarray(z['NP'], dtype=np.float64)
    wP = np.asarray(z['wP'], dtype=np.float64)
    if NP.ndim != 2 or NP.shape[1] != 3 or wP.shape != (NP.shape[0],):
        raise ValueError('bad normal cache shapes at ' + str(path))
    if not (np.isfinite(NP).all() and np.isfinite(wP).all()):
        raise ValueError('nonfinite normal cache at ' + str(path))
    if len(NP) == 0:
        raise ValueError('empty normal cache at ' + str(path))
    nrm = np.linalg.norm(NP, axis=1)
    if not np.isfinite(nrm).all() or float(nrm.min()) <= 1e-12:
        raise ValueError('degenerate/zero normal in cache at ' + str(path))
    # Signed cache weights are part of the frozen cache contract (some caches
    # contain tiny negative numerical values). Require finite weights and a
    # numerically non-cancelled signed sum; record signedness metadata rather
    # than treating cache weights as probabilities.
    abs_sum = float(np.abs(wP).sum())
    signed_sum = float(wP.sum())
    if abs_sum <= 0.0 or abs(signed_sum) <= WEIGHT_CANCEL_EPS * abs_sum:
        raise ValueError('near-zero/zero signed normal cache weight sum at ' + str(path))
    return NP / nrm[:, None], wP


def load_rotation_normals(dataset, row, n_subsample=NORMAL_SUBSAMPLE, seed=SUBSAMPLE_SEED, base=None):
    """Deterministic weighted normal sub-sample from declared structural caches.

    ``base`` optional cache base (used only for explicit approved new-split
    confirmation; default keeps canonical dataset base).
    """
    base = Path(base) if base is not None else paths(dataset, row)['base']
    src = base / 'structural_cache/src' / row['image_file'].replace('.png', '.npz')
    tgt = base / 'structural_cache/tgt_conf_adap_v2' / row['cloud_file'].replace('.npy', '.npz')
    Ns, ws = _load_normal_cache(src)
    Nt, wt = _load_normal_cache(tgt)
    if int(n_subsample) <= 0:
        raise ValueError('n_subsample must be positive')
    rng = np.random.RandomState(int(seed))
    ii = rng.choice(len(Ns), min(int(n_subsample), len(Ns)), replace=False)
    jj = rng.choice(len(Nt), min(int(n_subsample), len(Nt)), replace=False)
    ns = Ns[ii]
    nt = Nt[jj]
    ws = ws[ii]
    wt = wt[jj]
    if not (np.isfinite(ws).all() and np.isfinite(wt).all()):
        raise ValueError('nonfinite subsampled normal weights')
    ws_abs = float(np.abs(ws).sum()); wt_abs = float(np.abs(wt).sum())
    ws_sum = float(ws.sum()); wt_sum = float(wt.sum())
    if ws_abs <= 0.0 or wt_abs <= 0.0 or abs(ws_sum) <= WEIGHT_CANCEL_EPS * ws_abs or abs(wt_sum) <= WEIGHT_CANCEL_EPS * wt_abs:
        raise ValueError('near-zero/zero signed subsampled normal weight sum')
    ws_cancel = abs(ws_sum) / ws_abs
    wt_cancel = abs(wt_sum) / wt_abs
    ws = ws / ws_sum
    wt = wt / wt_sum
    if not (np.isfinite(ns).all() and np.isfinite(nt).all() and
            np.isfinite(ws).all() and np.isfinite(wt).all()):
        raise ValueError('nonfinite subsampled normals/weights')
    return dict(
        ns=ns, ws=ws, nt=nt, wt=wt,
        negative_weights_source=int((ws < 0).sum()),
        negative_weights_target=int((wt < 0).sum()),
        signed_sum_abs_ratio_source=float(ws_cancel),
        signed_sum_abs_ratio_target=float(wt_cancel),
    )


def rotation_evidence_scores(Ts, ns, ws, nt, wt,
                             kappas=KERNEL_KAPPAS):
    """Translation-free multi-scale normal-orientation consistency per candidate."""
    Ts = [np.asarray(T, dtype=np.float64) for T in Ts]
    if not Ts:
        raise ValueError('empty candidate bank')
    for i, T in enumerate(Ts):
        if not _valid_se3(T):
            raise ValueError(f'invalid SE(3) T at candidate index {i}')
    ns = np.asarray(ns, dtype=np.float64)
    nt = np.asarray(nt, dtype=np.float64)
    ws = np.asarray(ws, dtype=np.float64)
    wt = np.asarray(wt, dtype=np.float64)
    if (ns.ndim != 2 or ns.shape[1] != 3 or nt.ndim != 2 or nt.shape[1] != 3 or
            ws.shape != (len(ns),) or wt.shape != (len(nt),) or
            len(ns) == 0 or len(nt) == 0):
        raise ValueError('bad normal arrays')
    if not (np.isfinite(ns).all() and np.isfinite(nt).all() and
            np.isfinite(ws).all() and np.isfinite(wt).all()):
        raise ValueError('nonfinite normal arrays')
    if float(ws.sum()) <= 0.0 or float(wt.sum()) <= 0.0:
        raise ValueError('nonpositive normal weights')
    if (float(np.abs(np.linalg.norm(ns, axis=1) - 1.0).max()) > 1e-3 or
            float(np.abs(np.linalg.norm(nt, axis=1) - 1.0).max()) > 1e-3):
        raise ValueError('non-unit normal arrays')
    R = np.asarray([T[:3, :3] for T in Ts], dtype=np.float64)
    U = np.einsum('mij,nj->mni', R, ns)
    dots = np.matmul(U, nt.T)  # (m, n_s, n_t)
    rot = np.zeros(len(Ts), dtype=np.float64)
    for kappa in kappas:
        K = np.exp(-float(kappa) * (1.0 - dots * dots))
        pair = (K * ws[None, :, None] * wt[None, None, :]).sum(axis=(1, 2))
        rot += pair
    rot /= float(len(kappas))
    if not np.isfinite(rot).all():
        raise ValueError('nonfinite rotation evidence score')
    return rot


def zscore_candidates(x, eps=ZSCORE_STD_EPS):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError('nonfinite or empty candidate channel')
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=0))
    if not (math.isfinite(mu) and math.isfinite(sd)):
        raise ValueError('nonfinite channel statistics')
    if sd <= float(eps):
        return np.zeros(len(x), dtype=np.float64)
    return (x - mu) / sd


def select_d1a_rotation_from_bank(Ts, d5_scores, normals,
                                  lambdas=LAMBDA_ROT,
                                  kappas=KERNEL_KAPPAS):
    """Frozen D1-A combination over ordered candidate bank (anchor first)."""
    Ts = [np.asarray(T, dtype=np.float64) for T in Ts]
    if not Ts:
        raise ValueError('empty candidate bank')
    for i, T in enumerate(Ts):
        if not _valid_se3(T):
            raise ValueError(f'invalid SE(3) T at candidate index {i}')
    d5 = np.asarray(d5_scores, dtype=np.float64).reshape(-1)
    if d5.shape != (len(Ts),) or not np.isfinite(d5).all():
        raise ValueError('bad/nonfinite D5 candidate scores')
    rot = rotation_evidence_scores(Ts, normals['ns'], normals['ws'],
                                   normals['nt'], normals['wt'], kappas=kappas)
    z_d5 = zscore_candidates(d5)
    z_rot = zscore_candidates(rot)
    lam = float(lambdas)
    if not math.isfinite(lam):
        raise ValueError('nonfinite lambda')
    combined = z_d5 + lam * z_rot
    if not np.isfinite(combined).all():
        raise ValueError('nonfinite combined candidate score')
    bi = int(np.argmax(combined))
    t0i = int(np.argmax(d5))
    return dict(
        ok=True, error=None,
        scorer_version=D1A_SCORER_VERSION,
        kappas=[float(k) for k in kappas],
        lambda_rot=lam,
        normal_subsample=int(NORMAL_SUBSAMPLE),
        normal_subsample_used_source=int(len(normals['ns'])),
        normal_subsample_used_target=int(len(normals['nt'])),
        normal_weights_negative_source=int(normals.get('negative_weights_source', 0)),
        normal_weights_negative_target=int(normals.get('negative_weights_target', 0)),
        normal_signed_sum_abs_ratio_source=float(normals.get('signed_sum_abs_ratio_source', 1.0)),
        normal_signed_sum_abs_ratio_target=float(normals.get('signed_sum_abs_ratio_target', 1.0)),
        weight_cancel_eps=float(WEIGHT_CANCEL_EPS),
        subsample_seed=int(SUBSAMPLE_SEED),
        zscore_std_eps=float(ZSCORE_STD_EPS),
        n_candidates=len(Ts),
        candidate_scores=[float(x) for x in d5],
        candidate_rotation_scores=[float(x) for x in rot],
        candidate_z_d5=[float(x) for x in z_d5],
        candidate_z_rot=[float(x) for x in z_rot],
        candidate_combined_scores=[float(x) for x in combined],
        selected_index=bi,
        selected_score=float(combined[bi]),
        selected_d5_score=float(d5[bi]),
        selected_rotation_score=float(rot[bi]),
        T=np.asarray(Ts[bi], dtype=np.float64).tolist(),
        d5_top1_index=t0i,
        d5_top1_score=float(d5[t0i]),
        T_d5_top1=np.asarray(Ts[t0i], dtype=np.float64).tolist(),
        extra_refinement=False, threshold=False, GT_in_selection=False,
    )


def build_candidate_bank(anchor_T, sp_Ts, include_anchor=True, include_sp=True):
    """Build ordered frozen bank: anchor first, then SP ranks (original T)."""
    Ts = []
    roles, sources, ranks = [], [], []
    if include_anchor:
        if anchor_T is None:
            raise ValueError('anchor_T is None but include_anchor=True')
        Ts.append(np.asarray(anchor_T, dtype=np.float64))
        roles.append('anchor'); sources.append('anchor'); ranks.append(0)
    if include_sp:
        for i, T in enumerate(sp_Ts or []):
            Ts.append(np.asarray(T, dtype=np.float64))
            roles.append(f'sp_rank{i}'); sources.append('sp'); ranks.append(i)
    if not Ts:
        raise ValueError('empty candidate bank')
    return Ts, roles, sources, ranks


def score_candidates_d1a(anchor_T, sp_Ts, dataset, row,
                         objectives=None, normals=None,
                         include_anchor=True, include_sp=True):
    """Score frozen bank with D5 + rotation evidence and select original T."""
    Ts, roles, sources, ranks = build_candidate_bank(
        anchor_T, sp_Ts, include_anchor=include_anchor, include_sp=include_sp)
    if objectives is None:
        objectives = make_d5_objectives(dataset, row)
    d5_res = score_candidates_d5(
        anchor_T, sp_Ts or [], include_anchor=include_anchor,
        include_d4=False, include_sp=include_sp,
        dataset=dataset, row=row, objectives=objectives)
    if len(d5_res['candidate_scores']) != len(Ts):
        raise ValueError('D5 candidate bank size mismatch')
    if normals is None:
        normals = load_rotation_normals(dataset, row)
    res = select_d1a_rotation_from_bank(
        Ts, d5_res['candidate_scores'], normals)
    res.update(dict(
        candidate_roles=roles, candidate_sources=sources, candidate_ranks=ranks,
        selected_role=roles[res['selected_index']],
        selected_source=sources[res['selected_index']],
        selected_rank=int(ranks[res['selected_index']]),
        d5_top1_rank=int(ranks[res['d5_top1_index']]),
        d5_top1_role=roles[res['d5_top1_index']],
        d5_top1_source=sources[res['d5_top1_index']],
        anchor_score=float(d5_res['candidate_scores'][0]) if include_anchor else None,
        delta_combined_vs_anchor=(float(res['selected_score'] -
                                        res['candidate_combined_scores'][0])
                                  if include_anchor else None),
        include_anchor=bool(include_anchor), include_sp=bool(include_sp),
        include_d4=False,
    ))
    return res
