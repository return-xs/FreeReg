"""D1-D fixed-budget multi-channel proposal bank + continuous multi-evidence selector.

Frozen contract (training-free, no GT, no hard threshold/classification gate):
- proposal channels:
    * mandatory frozen TF-Global V2 default top1 anchor (not GT);
    * D4 candidates (rank 0..N4-1; 7S full: 13);
    * SP dense_grid+raw candidates (rank 0..NS-1; 7S full: 10..13).
  All generated/visible proposals (13 D4 + NS SP) are counted in the fixed
  search budget even when not retained.
- D1-D fixed-budget bank: retain anchor + up to 13 proposal slots, filled by
  deterministic rank-interleaved stream
      D4_0, SP_0, D4_1, SP_1, ...
  skipping candidates numerically identical to an already-retained candidate
  (max abs entry diff <= 1e-9, rtol=0; duplicates never add votes or coverage).
  Stream exhaustion leaves a legal underfill; no proposal is fabricated.
- continuous evidence channels per candidate T (all GT-free):
    E_D5         frozen D5 composite likelihood (same objectives/caches/sigmas);
    E_normal_dot FixedSourceViewObjective normal_dot component for
                 dense_source_grid + raw_target_field;
    E_edge_cd    same objective's edge_cd component;
    E_rot        frozen D1-A multi-scale normal-orientation kernel;
    E_nn_abs     weighted absolute normal alignment of source points mapped to
                 their target nearest neighbor under T (400-point seed-0 sample
                 from the structural caches, source weights normalized by sum).
- combination over retained bank:
      z_c = candidate population z-score (ddof=0; std <= 1e-12 -> zeros)
      S = 3.0 z_D5 + 4.0 z_normal_dot + 2.0 z_edge_cd
          + 2.0 z_rot + 1.0 z_nn_abs
  selection = argmax S; ties follow candidate order (anchor first). The
  selected ORIGINAL T_s2t is returned unchanged; no refinement/pose edit.
- any invalid SE(3) candidate, non-finite evidence/input or bad cache raises the
  pair explicitly (never silently shrinks the pool or denominator).
"""
from __future__ import annotations
import math
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from experiments.freereg_swapview.swapview_common import paths, get_K
from experiments.freereg_swapview.anchor_d5_selector import (
    _valid_se3, make_d5_objectives, score_candidates_d5,
    candidate_rotvec_translation, D5_SG, D5_ST,
)
from experiments.freereg_swapview.structure_representations import (
    build_representation_inputs,
)
from experiments.freereg_swapview.d1a_rotation_selector import (
    KERNEL_KAPPAS, LAMBDA_ROT, NORMAL_SUBSAMPLE, SUBSAMPLE_SEED,
    WEIGHT_CANCEL_EPS, load_rotation_normals, rotation_evidence_scores,
)

ROOT = Path('/home/data/return/paper_exam/FreeReg')
D1D_SCORER_VERSION = 'd1d_fixedbudget_multievidence_v2_20261220'
D1D_PROPOSAL_SLOTS = 13
D1D_DEDUP_ATOL = 1e-9
D1D_WEIGHTS = dict(d5=3.0, normal_dot=4.0, edge_cd=2.0, rot=2.0, nn=1.0)
D1D_CHANNEL_ORDER = ('d5', 'normal_dot', 'edge_cd', 'rot', 'nn')
D1D_ZSCORE_STD_EPS = 1e-12
D1D_NN_SUBSAMPLE = 400
D1D_NN_SEED = 0
D1D_SOURCE_REP = 'dense_source_grid'
D1D_TARGET_REP = 'raw_target_field'


def _as_valid_Ts(Ts, label):
    out = []
    for i, T in enumerate(Ts):
        arr = np.asarray(T, dtype=np.float64)
        if not _valid_se3(arr):
            raise ValueError(f'invalid SE(3) {label} candidate at index {i}')
        out.append(arr)
    return out


def build_fixed_budget_bank(anchor_T, d4_Ts, sp_Ts,
                            n_slots=D1D_PROPOSAL_SLOTS,
                            dedup_atol=D1D_DEDUP_ATOL):
    """Deterministically assemble anchor + <=13 interleaved unique proposals.

    Returns metadata plus indices into the full all-candidate pool ordered as
    [anchor, D4 ranks..., SP ranks...].
    """
    if anchor_T is None:
        raise ValueError('anchor_T is None')
    anchor = np.asarray(anchor_T, dtype=np.float64)
    if not _valid_se3(anchor):
        raise ValueError('invalid anchor SE(3)')
    d4 = _as_valid_Ts(list(d4_Ts or []), 'D4')
    sp = _as_valid_Ts(list(sp_Ts or []), 'SP')
    if not d4 and not sp:
        raise ValueError('no proposal candidates available')
    if int(n_slots) <= 0:
        raise ValueError('n_slots must be positive')
    # pool index mapping: 0 anchor; 1..len(d4) D4; 1+len(d4).. SP
    entries = [dict(pool_index=0, source='anchor', rank=0, role='anchor')]
    for r in range(len(d4)):
        entries.append(dict(pool_index=1 + r, source='d4', rank=r,
                            role=f'd4_rank{r}'))
    for r in range(len(sp)):
        entries.append(dict(pool_index=1 + len(d4) + r, source='sp', rank=r,
                            role=f'sp_rank{r}'))
    all_Ts = [anchor] + d4 + sp
    # deterministic rank-interleaved stream D4_0, SP_0, D4_1, SP_1, ...
    stream = []
    for r in range(max(len(d4), len(sp))):
        if r < len(d4):
            stream.append(dict(pool_index=1 + r, source='d4', rank=r,
                               role=f'd4_rank{r}'))
        if r < len(sp):
            stream.append(dict(pool_index=1 + len(d4) + r, source='sp', rank=r,
                               role=f'sp_rank{r}'))
    retained = [entries[0]]
    kept_Ts = [anchor]
    duplicate_skipped = []
    unretained = []
    for ent in stream:
        if len(retained) >= 1 + int(n_slots):
            unretained.append(ent)
            continue
        T = all_Ts[ent['pool_index']]
        if any(np.allclose(T, K, rtol=0.0, atol=float(dedup_atol)) for K in kept_Ts):
            duplicate_skipped.append(dict(ent))
            continue
        retained.append(dict(ent))
        kept_Ts.append(T)
    return dict(
        Ts=kept_Ts,
        roles=[e['role'] for e in retained],
        sources=[e['source'] for e in retained],
        ranks=[int(e['rank']) for e in retained],
        bank_pool_indices=[int(e['pool_index']) for e in retained],
        all_Ts=all_Ts,
        all_roles=[e['role'] for e in entries],
        all_sources=[e['source'] for e in entries],
        all_ranks=[int(e['rank']) for e in entries],
        stream=[dict(e) for e in stream],
        duplicate_skipped=duplicate_skipped,
        unretained=[dict(e) for e in unretained],
        n_generated_proposals=int(len(d4) + len(sp)),
        n_retained_proposals=int(len(retained) - 1),
        n_slots_requested=int(n_slots),
        underfill=bool(len(retained) < 1 + int(n_slots)),
        dedup_atol=float(dedup_atol),
    )


def zscore_candidates(x, eps=D1D_ZSCORE_STD_EPS):
    """Population z-score with deterministic degenerate-channel guard."""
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


def load_nn_sample(dataset, row, base=None, n_subsample=D1D_NN_SUBSAMPLE,
                   seed=D1D_NN_SEED, timing=None):
    """Deterministic source/target normal sample for E_nn_abs."""
    base = Path(base) if base is not None else paths(dataset, row)['base']
    src = base / 'structural_cache/src' / row['image_file'].replace('.png', '.npz')
    tgt = base / 'structural_cache/tgt_conf_adap_v2' / row['cloud_file'].replace('.npy', '.npz')

    def load(path):
        z = np.load(path)
        P = np.asarray(z['P'], dtype=np.float64)
        N = np.asarray(z['NP'], dtype=np.float64)
        w = np.asarray(z['wP'], dtype=np.float64)
        if P.ndim != 2 or P.shape[1] != 3 or N.shape != P.shape or w.shape != (len(P),):
            raise ValueError('bad cache shapes at ' + str(path))
        if len(P) == 0:
            raise ValueError('empty cache at ' + str(path))
        if not (np.isfinite(P).all() and np.isfinite(N).all() and np.isfinite(w).all()):
            raise ValueError('nonfinite cache at ' + str(path))
        return P, N, w

    t0 = time.perf_counter()
    Ps, Ns, wPs = load(src)
    Qt, Nt, wQt = load(tgt)
    t1 = time.perf_counter()
    if int(n_subsample) <= 0:
        raise ValueError('n_subsample must be positive')
    rng = np.random.RandomState(int(seed))
    ii = rng.choice(len(Ps), min(int(n_subsample), len(Ps)), replace=False)
    jj = rng.choice(len(Qt), min(int(n_subsample), len(Qt)), replace=False)
    Ps, Ns, ws = Ps[ii], Ns[ii], wPs[ii]
    Qt, Nt, wt = Qt[jj], Nt[jj], wQt[jj]
    ws_abs = float(np.abs(ws).sum()); wt_abs = float(np.abs(wt).sum())
    ws_sum = float(ws.sum()); wt_sum = float(wt.sum())
    if (ws_abs <= 0.0 or wt_abs <= 0.0 or
            abs(ws_sum) <= WEIGHT_CANCEL_EPS * ws_abs or
            abs(wt_sum) <= WEIGHT_CANCEL_EPS * wt_abs):
        raise ValueError('near-zero/zero signed subsampled normal weight sum')
    ws = ws / ws_sum
    wt = wt / wt_sum
    if not (np.isfinite(ws).all() and np.isfinite(wt).all()):
        raise ValueError('nonfinite subsampled normal weights')
    t2 = time.perf_counter()
    if timing is not None:
        timing['nn_cache_load_sec'] = t1 - t0
        timing['nn_sample_prepare_sec'] = t2 - t1
    return dict(
        Ps=Ps, Ns=Ns, ws=ws, Qt=Qt, Nt=Nt, wt=wt,
        negative_weights_source=int((ws < 0).sum()),
        negative_weights_target=int((wt < 0).sum()),
        signed_sum_abs_ratio_source=float(abs(ws_sum) / ws_abs),
        signed_sum_abs_ratio_target=float(abs(wt_sum) / wt_abs),
        n_source=int(len(Ps)), n_target=int(len(Qt)), seed=int(seed),
    )


def _nn_scores_with_tree(Ts, sample, tree):
    out = []
    Ps = sample['Ps']; Ns = sample['Ns']; ws = sample['ws']
    Nt = sample['Nt']
    for T in Ts:
        R = T[:3, :3]; t = T[:3, 3]
        x = Ps @ R.T + t
        u = Ns @ R.T
        d, idx = tree.query(x, k=1)
        if not (np.isfinite(d).all() and np.isfinite(idx).all()):
            raise ValueError('nonfinite nearest-neighbor query')
        al = np.abs(np.sum(u * Nt[idx], axis=1))
        val = float((ws * al).sum())
        if not math.isfinite(val):
            raise ValueError('nonfinite nn_abs score')
        out.append(val)
    return np.asarray(out, dtype=np.float64)


def nn_abs_scores(Ts, sample, timing=None, retained_Ts=None):
    """Weighted absolute nearest-neighbor normal alignment under each T."""
    Ts = _as_valid_Ts(list(Ts), 'nn')
    if not Ts:
        raise ValueError('empty candidate bank')
    for k in ('Ps', 'Ns', 'Qt', 'Nt'):
        if not np.isfinite(np.asarray(sample[k], dtype=np.float64)).all():
            raise ValueError(f'nonfinite sample {k}')
    if not np.isfinite(np.asarray(sample['ws'], dtype=np.float64)).all():
        raise ValueError('nonfinite sample weights')
    t0 = time.perf_counter()
    tree = cKDTree(sample['Qt'])
    t1 = time.perf_counter()
    out = _nn_scores_with_tree(Ts, sample, tree)
    t2 = time.perf_counter()
    if retained_Ts is not None and timing is not None:
        retained_Ts = _as_valid_Ts(list(retained_Ts), 'nn-retained')
        t3 = time.perf_counter()
        _ = _nn_scores_with_tree(retained_Ts, sample, tree)
        t4 = time.perf_counter()
    else:
        t3 = t4 = None
    if timing is not None:
        timing['nn_tree_build_sec'] = t1 - t0
        timing['nn_score_full_sec'] = t2 - t1
        if t3 is not None:
            timing['nn_score_retained_sec'] = t4 - t3
    return out


def fixed_field_component_scores(Ts, dataset, row, base=None, timing=None,
                                 retained_Ts=None):
    """Return (normal_dot, edge_cd) from dense_source_grid + raw_target_field."""
    Ts = _as_valid_Ts(list(Ts), 'fixed-field')
    if not Ts:
        raise ValueError('empty candidate bank')
    t0 = time.perf_counter()
    pp = paths(dataset, row)
    Ds = np.load(pp['source_da3']).astype(np.float32)
    Q = np.load(row['target_cloud']).astype(np.float64)
    if Ds.ndim != 2 or Ds.shape[0] <= 0 or Ds.shape[1] <= 0:
        raise ValueError('bad source DA3 depth shape')
    if Q.ndim != 2 or Q.shape[1] != 3 or len(Q) == 0 or not np.isfinite(Q).all():
        raise ValueError('bad target cloud')
    K = get_K(dataset, row)
    H, W = Ds.shape
    t1 = time.perf_counter()
    obj, _ = build_representation_inputs(
        Ds, Q, K, H, W, source_rep=D1D_SOURCE_REP, target_rep=D1D_TARGET_REP)
    t2 = time.perf_counter()
    comp = obj.score_components(Ts)
    t3 = time.perf_counter()
    nd = np.asarray(comp['normal_dot'], dtype=np.float64).reshape(-1)
    ec = np.asarray(comp['edge_cd'], dtype=np.float64).reshape(-1)
    if nd.shape != (len(Ts),) or ec.shape != (len(Ts),):
        raise ValueError('fixed-field component shape mismatch')
    if not (np.isfinite(nd).all() and np.isfinite(ec).all()):
        raise ValueError('nonfinite fixed-field component score')
    if timing is not None:
        timing['fixedfield_load_inputs_sec'] = t1 - t0
        timing['fixedfield_build_rep_sec'] = t2 - t1
        timing['fixedfield_score_full_sec'] = t3 - t2
        if retained_Ts is not None:
            retained_Ts = _as_valid_Ts(list(retained_Ts), 'fixed-field-retained')
            t4 = time.perf_counter()
            comp_r = obj.score_components(retained_Ts)
            timing['fixedfield_score_retained_sec'] = time.perf_counter() - t4
            _ = comp_r
    return nd, ec


def combine_multievidence(channels, weights=None, eps=D1D_ZSCORE_STD_EPS):
    """Combine per-candidate channel dict arrays with frozen z-score weights."""
    if weights is None:
        weights = D1D_WEIGHTS
    n = None
    arrs = {}
    for k in D1D_CHANNEL_ORDER:
        if k not in channels:
            raise ValueError(f'missing channel {k!r}')
        x = np.asarray(channels[k], dtype=np.float64).reshape(-1)
        if len(x) == 0 or not np.isfinite(x).all():
            raise ValueError(f'bad/nonfinite channel {k!r}')
        if n is None:
            n = len(x)
        elif len(x) != n:
            raise ValueError('channel length mismatch')
        arrs[k] = x
    z = {k: zscore_candidates(arrs[k], eps=eps) for k in D1D_CHANNEL_ORDER}
    combined = np.zeros(n, dtype=np.float64)
    for k in D1D_CHANNEL_ORDER:
        w = float(weights[k])
        if not math.isfinite(w):
            raise ValueError(f'nonfinite weight {k!r}')
        combined += w * z[k]
    if not np.isfinite(combined).all():
        raise ValueError('nonfinite combined D1-D score')
    return combined, z


def _select_subset(channels_pool, indices, mode, weights=None):
    """Selection over a subset of a larger per-candidate channel pool."""
    idx = list(indices)
    if not idx:
        raise ValueError('empty subset')
    if mode == 'd5':
        score = np.asarray(channels_pool['d5'], dtype=np.float64)[idx]
        if not np.isfinite(score).all():
            raise ValueError('nonfinite D5 subset score')
        bi = int(np.argmax(score))
        return dict(bank_index=bi, pool_index=int(idx[bi]), score=float(score[bi]),
                    combined_scores=[float(x) for x in score],
                    z_scores={'d5': [float(x) for x in zscore_candidates(score)]})
    if mode == 'd1a':
        d5 = np.asarray(channels_pool['d5'], dtype=np.float64)[idx]
        rot = np.asarray(channels_pool['rot'], dtype=np.float64)[idx]
        if not (np.isfinite(d5).all() and np.isfinite(rot).all()):
            raise ValueError('nonfinite D1-A subset input')
        zd = zscore_candidates(d5)
        zr = zscore_candidates(rot)
        comp = zd + float(LAMBDA_ROT) * zr
        bi = int(np.argmax(comp))
        return dict(bank_index=bi, pool_index=int(idx[bi]), score=float(comp[bi]),
                    combined_scores=[float(x) for x in comp],
                    z_scores={'d5': [float(x) for x in zd], 'rot': [float(x) for x in zr]})
    if mode == 'multiev':
        sub = {k: np.asarray(channels_pool[k], dtype=np.float64)[idx]
               for k in D1D_CHANNEL_ORDER}
        comp, z = combine_multievidence(sub, weights=weights)
        bi = int(np.argmax(comp))
        return dict(bank_index=bi, pool_index=int(idx[bi]), score=float(comp[bi]),
                    combined_scores=[float(x) for x in comp],
                    z_scores={k: [float(x) for x in z[k]] for k in D1D_CHANNEL_ORDER})
    raise ValueError(f'unknown selection mode {mode!r}')


def _add_branch_meta(r, all_Ts, bank, old_idx, new_idx, is_old):
    pi = int(r['pool_index'])
    idx = old_idx if is_old else new_idx
    r = dict(r)
    r.update(
        T=np.asarray(all_Ts[pi], float).tolist(),
        role=bank['all_roles'][pi], source=bank['all_sources'][pi],
        rank=int(bank['all_ranks'][pi]),
        bank_roles=[bank['all_roles'][i] for i in idx],
        bank_sources=[bank['all_sources'][i] for i in idx],
        bank_ranks=[int(bank['all_ranks'][i]) for i in idx],
        bank_pool_indices=[int(i) for i in idx],
        n_candidates=len(idx),
    )
    return r


def score_d5_branches_d1d(anchor_T, d4_Ts, sp_Ts, dataset, row,
                          objectives=None, base=None, timing=None):
    """D5-only stage (isolated from feature channels) for all D1-D banks.

    Always produces old_d5/new_d5/all27_d5 selections if D5 itself is valid, so
    a later feature-channel failure cannot erase the historical T0/reference.
    """
    bank = build_fixed_budget_bank(anchor_T, d4_Ts, sp_Ts)
    all_Ts = bank['all_Ts']
    t0 = time.perf_counter()
    if objectives is None:
        objectives = make_d5_objectives(dataset, row, base=base)
    t1 = time.perf_counter()
    d5_res = score_candidates_d5(
        anchor_T, sp_Ts, d4_Ts=d4_Ts, include_anchor=True, include_d4=True,
        include_sp=True, dataset=dataset, row=row, objectives=objectives)
    t2 = time.perf_counter()
    if len(d5_res.get('candidate_scores', [])) != len(all_Ts):
        raise ValueError('D5 full-pool candidate bank size mismatch')
    d5_scores = np.asarray(d5_res['candidate_scores'], dtype=np.float64)
    if not np.isfinite(d5_scores).all():
        raise ValueError('nonfinite D5 scores')
    if (d5_res.get('candidate_sources') != bank['all_sources'] or
            d5_res.get('candidate_roles') != bank['all_roles']):
        raise ValueError('D5 full-pool ordering mismatch')
    if timing is not None:
        timing['d5_objectives_load_sec'] = t1 - t0
        timing['d5_score_full_sec'] = t2 - t1
        # timed retained-bank-only D5 scoring replay (same objectives; no reuse of scores)
        obj_search, obj_sel = objectives
        Xr = candidate_rotvec_translation(bank['Ts'])
        t3 = time.perf_counter()
        _ = obj_search.score_batch(Xr, sg=D5_SG, st=D5_ST)
        _ = obj_sel.score_batch(Xr, sg=D5_SG, st=D5_ST)
        timing['d5_score_retained_sec'] = time.perf_counter() - t3
    old_idx = [0] + [i for i, s in enumerate(bank['all_sources']) if s == 'sp']
    new_idx = bank['bank_pool_indices']
    all_idx = list(range(len(all_Ts)))
    channels_d5 = dict(d5=d5_scores)
    branches = {}
    for mode, name, idx, is_old in [
            ('d5', 'old_d5', old_idx, True),
            ('d5', 'new_d5', new_idx, False)]:
        r = _select_subset(channels_d5, idx, mode)
        branches[name] = _add_branch_meta(
            r, all_Ts, bank, old_idx, new_idx, is_old)
    r_all = _select_subset(channels_d5, all_idx, 'd5')
    pi = int(r_all['pool_index'])
    r_all = dict(r_all)
    r_all.update(T=np.asarray(all_Ts[pi], float).tolist(),
                 role=bank['all_roles'][pi],
                 source=bank['all_sources'][pi],
                 rank=int(bank['all_ranks'][pi]),
                 pool_role=bank['all_roles'][pi],
                 pool_source=bank['all_sources'][pi],
                 pool_rank=int(bank['all_ranks'][pi]),
                 selected_index=int(pi))
    branches['all27_d5'] = r_all
    return dict(ok=True, error=None, bank=bank, d5_res=d5_res,
                d5_scores=d5_scores, channels_d5=channels_d5,
                old_idx=old_idx, new_idx=new_idx, branches=branches)


def score_candidates_d1d(anchor_T, d4_Ts, sp_Ts, dataset, row,
                         objectives=None, normals=None, nn_sample=None,
                         base=None, weights=None, d5_stage=None, timing=None):
    """Run D1-D fixed-budget bank fusion, five-channel evidence and selections.

    Returns main selection (new bank x multiev) plus D5/D1A/multiev ablation
    selections for old bank (anchor+SP), new bank (anchor+interleaved unique)
    and historical D5-all27 top1. No GT is accepted or read.

    ``d5_stage`` may be supplied from :func:`score_d5_branches_d1d` so callers
    can isolate D5-only branches from feature-channel failures.
    Per-channel timings include both full-pool attribution scoring and a
    separately timed retained-bank main-verifier replay (same caches/tree).
    """
    if timing is None:
        timing = {}
    if d5_stage is None:
        d5_stage = score_d5_branches_d1d(
            anchor_T, d4_Ts, sp_Ts, dataset, row, objectives=objectives,
            base=base, timing=timing)
    bank = d5_stage['bank']
    all_Ts = bank['all_Ts']
    bank_Ts = bank['Ts']
    d5_scores = d5_stage['d5_scores']
    old_idx = d5_stage['old_idx']
    new_idx = d5_stage['new_idx']
    # rotation channel on full pool (shared frozen evidence implementation)
    t0 = time.perf_counter()
    if normals is None:
        normals = load_rotation_normals(dataset, row, base=base)
    t1 = time.perf_counter()
    rot_scores = rotation_evidence_scores(
        all_Ts, normals['ns'], normals['ws'], normals['nt'], normals['wt'])
    t2 = time.perf_counter()
    _ = rotation_evidence_scores(
        bank_Ts, normals['ns'], normals['ws'], normals['nt'], normals['wt'])
    t3 = time.perf_counter()
    timing['rot_normals_load_sec'] = t1 - t0
    timing['rot_score_full_sec'] = t2 - t1
    timing['rot_score_retained_sec'] = t3 - t2
    # fixed-field components + nearest-neighbor normal alignment
    nd_scores, ec_scores = fixed_field_component_scores(
        all_Ts, dataset, row, base=base, timing=timing, retained_Ts=bank_Ts)
    if nn_sample is None:
        nn_sample = load_nn_sample(dataset, row, base=base, timing=timing)
    nn_scores = nn_abs_scores(
        all_Ts, nn_sample, timing=timing, retained_Ts=bank_Ts)
    channels_all = dict(d5=d5_scores, normal_dot=nd_scores, edge_cd=ec_scores,
                        rot=rot_scores, nn=nn_scores)
    branches = dict(d5_stage['branches'])
    t_sel0 = time.perf_counter()
    # D1-A / multiev branches for old bank (anchor + all SP)
    for mode, name in [('d1a', 'old_d1a'), ('multiev', 'old_multiev')]:
        tb = time.perf_counter()
        r = _select_subset(channels_all, old_idx, mode, weights)
        timing['selector_combine_' + name + '_sec'] = time.perf_counter() - tb
        branches[name] = _add_branch_meta(
            r, all_Ts, bank, old_idx, new_idx, True)
    # D1-A / multiev branches for new fixed-budget bank
    for mode, name in [('d1a', 'new_d1a'), ('multiev', 'new_multiev')]:
        tb = time.perf_counter()
        r = _select_subset(channels_all, new_idx, mode, weights)
        timing['selector_combine_' + name + '_sec'] = time.perf_counter() - tb
        branches[name] = _add_branch_meta(
            r, all_Ts, bank, old_idx, new_idx, False)
    timing['selector_combine_all_branches_sec'] = time.perf_counter() - t_sel0
    # derived totals: full-pool attribution workload vs retained-bank main verifier
    load_keys = ('d5_objectives_load_sec', 'rot_normals_load_sec',
                 'fixedfield_load_inputs_sec', 'fixedfield_build_rep_sec',
                 'nn_cache_load_sec', 'nn_sample_prepare_sec', 'nn_tree_build_sec')
    full_keys = ('d5_score_full_sec', 'rot_score_full_sec',
                 'fixedfield_score_full_sec', 'nn_score_full_sec')
    ret_keys = ('d5_score_retained_sec', 'rot_score_retained_sec',
                'fixedfield_score_retained_sec', 'nn_score_retained_sec')
    timing['full_pool_attribution_total_sec'] = float(
        sum(timing.get(k, 0.0) for k in load_keys + full_keys) +
        timing.get('selector_combine_all_branches_sec', 0.0))
    timing['retained_bank_main_verifier_total_sec'] = float(
        sum(timing.get(k, 0.0) for k in load_keys + ret_keys) +
        timing.get('selector_combine_new_multiev_sec', 0.0))
    timing['note'] = ('per-channel timings include shared cache/representation loads; '
                      'retained-bank total replays scoring on retained bank using the same '
                      'already-loaded caches/representation/tree for honest budget breakdown')

    main = branches['new_multiev']
    return dict(
        ok=True, error=None,
        scorer_version=D1D_SCORER_VERSION,
        weights={k: float(v) for k, v in (weights or D1D_WEIGHTS).items()},
        channel_order=list(D1D_CHANNEL_ORDER),
        source_rep=D1D_SOURCE_REP, target_rep=D1D_TARGET_REP,
        nn_subsample=int(D1D_NN_SUBSAMPLE), nn_seed=int(D1D_NN_SEED),
        zscore_std_eps=float(D1D_ZSCORE_STD_EPS),
        dedup_atol=float(D1D_DEDUP_ATOL),
        proposal_slots=int(D1D_PROPOSAL_SLOTS),
        n_candidates=len(new_idx),
        n_generated_proposals=int(bank['n_generated_proposals']),
        n_retained_proposals=int(bank['n_retained_proposals']),
        underfill=bool(bank['underfill']),
        duplicate_skipped=bank['duplicate_skipped'],
        unretained=bank['unretained'],
        bank_pool_indices=[int(i) for i in bank['bank_pool_indices']],
        candidate_roles=bank['roles'],
        candidate_sources=bank['sources'],
        candidate_ranks=[int(x) for x in bank['ranks']],
        selected_index=int(main['bank_index']),
        selected_pool_index=int(main['pool_index']),
        selected_role=main['role'],
        selected_source=main['source'],
        selected_rank=int(main['rank']),
        selected_score=float(main['score']),
        T=main['T'],
        candidate_scores=[float(x) for x in np.asarray(channels_all['d5'], float)[new_idx]],
        candidate_channel_scores={k: [float(x) for x in np.asarray(channels_all[k], float)[new_idx]]
                                  for k in D1D_CHANNEL_ORDER},
        candidate_z_scores={k: main['z_scores'][k] for k in D1D_CHANNEL_ORDER},
        candidate_combined_scores=main['combined_scores'],
        channels_all={k: [float(x) for x in np.asarray(channels_all[k], float)]
                      for k in D1D_CHANNEL_ORDER},
        all_roles=bank['all_roles'],
        all_sources=bank['all_sources'],
        all_ranks=bank['all_ranks'],
        d5_all27_scores=[float(x) for x in d5_scores],
        d5_all27_selected_index=int(branches['all27_d5']['selected_index']),
        d5_all27_selected_role=branches['all27_d5']['pool_role'],
        d5_all27_selected_source=branches['all27_d5']['pool_source'],
        d5_all27_selected_rank=int(branches['all27_d5']['pool_rank']),
        d5_all27_T=branches['all27_d5']['T'],
        branches={k: {kk: vv for kk, vv in v.items()
                      if kk in ('T', 'bank_index', 'pool_index', 'score', 'role',
                                'source', 'rank', 'selected_index', 'pool_role',
                                'pool_source', 'pool_rank', 'bank_roles',
                                'bank_sources', 'bank_ranks', 'bank_pool_indices',
                                'n_candidates', 'combined_scores', 'z_scores')}
                  for k, v in branches.items()},
        timing=dict(timing),
        normal_weights_negative_source=int(normals.get('negative_weights_source', 0)),
        normal_weights_negative_target=int(normals.get('negative_weights_target', 0)),
        nn_weights_negative_source=int(nn_sample.get('negative_weights_source', 0)),
        nn_weights_negative_target=int(nn_sample.get('negative_weights_target', 0)),
        extra_refinement=False, threshold=False, GT_in_selection=False,
    )

