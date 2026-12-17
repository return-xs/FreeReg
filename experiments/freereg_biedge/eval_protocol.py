"""P0-1: isolated GT-only evaluation protocol (methods never import this).

Fixes from Codex review:
- similarities T = [[sR, t],[0,1]] are decomposed by polar projection before
  rotation error (the old trace formula treated sR as R and returned wrong RRE);
- NaN/inf and non-unit direction inputs are rejected instead of silently passing;
- expected pair x seed manifest is checked for missing/duplicate records;
- raw and final correspondences are scored from explicit, separate keys;
- IR reported both micro (all correspondences pooled) and macro (per-pair mean);
  structure metrics are NOT conflated with the original repo's IN/FMR names;
- missing timing is never reported as 0 seconds / infinite FPS.
"""
import numpy as np


def _finite(x):
    a = np.asarray(x, float)
    return bool(np.isfinite(a).all())


def decompose_pose(T_pred):
    """Return (R, s) from a valid 4x4 rigid/similarity matrix, else (None,None).

    Rejects: non-finite, reflection (det<=0), anisotropic scaling / general
    affine blocks (singular values must agree within 2%), illegal last row.
    """
    T = np.asarray(T_pred, float)
    if T.shape != (4, 4) or not _finite(T):
        return None, None
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
        return None, None
    A = T[:3, :3]
    if np.linalg.det(A) <= 1e-9:
        return None, None
    U, S, Vt = np.linalg.svd(A)
    if S[-1] <= 1e-9 or S[0] / S[-1] > 1.02:
        return None, None
    R = U @ Vt
    if np.linalg.det(R) < 0:
        return None, None
    s = float(np.mean(S))
    return R, s


def pose_metrics(T_gt, T_pred, rot_thr=20.0, trans_thr=0.5,
                 gt_scale=1.0):
    if T_pred is None:
        return dict(abstain=True, rre=None, rte=None, rr=False, pred_scale=None)
    T_gt = np.asarray(T_gt, float)
    T = np.asarray(T_pred, float)
    if T.shape != (4, 4):
        return dict(abstain=True, rre=None, rte=None, rr=False, pred_scale=None)
    R_pred, s_pred = decompose_pose(T)
    if R_pred is None:
        return dict(abstain=True, rre=None, rte=None, rr=False, pred_scale=None)
    R_gt = T_gt[:3, :3]
    # normalize gt rotation too (accepts gt saved as similarity if ever)
    R_gt, s_gt = decompose_pose(T_gt)
    if R_gt is None:
        return dict(abstain=True, rre=None, rte=None, rr=False, pred_scale=None)
    R = R_gt.T @ R_pred
    rre = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    rte = float(np.linalg.norm(T_gt[:3, 3] - T[:3, 3]))
    return dict(abstain=False, rre=rre, rte=rte,
                rr=bool(rre < rot_thr and rte < trans_thr),
                pred_scale=s_pred)


def _unit_dirs(d):
    a = np.asarray(d, float)
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2 or a.shape[1] != 3 or len(a) == 0 or not _finite(a):
        return None
    n = np.linalg.norm(a, axis=1)
    if np.any(n < 1e-8):
        return None
    return a / n[:, None]


def corr_is_true(c, T_gt, pos_thr=0.15, dir_thr=15.0):
    """c = [s_idx, t_idx, x_s, x_t, (dirs_s, dirs_t)].

    Any non-finite coordinate or malformed direction arrays return False
    (never silently pass).  Directions are unit-normalized before the angle.
    """
    T_gt = np.asarray(T_gt, float)
    if T_gt.shape != (4, 4) or not _finite(T_gt):
        return False
    Rg, s_gt = decompose_pose(T_gt)
    if Rg is None:
        return False
    tg = T_gt[:3, 3]
    xs = np.asarray(c[2], float).reshape(-1)
    xt = np.asarray(c[3], float).reshape(-1)
    if xs.shape != (3,) or xt.shape != (3,):
        return False
    if not (_finite(xs) and _finite(xt)):
        return False
    # position uses full similarity (sR x + t); direction uses R only
    if np.linalg.norm(s_gt * (Rg @ xs) + tg - xt) > pos_thr:
        return False
    # record structure: 4 fields (positions only) or exactly >=6 with both
    # direction fields declared; 5 fields is malformed (one-sided directions)
    if len(c) == 5:
        return False
    if len(c) >= 6:
        if c[4] is None or c[5] is None:
            return False
        ds = _unit_dirs(c[4])
        dt = _unit_dirs(c[5])
        if ds is None or dt is None:
            return False
        ds = ds @ Rg.T
        # undirected direction consistency: best angle over all dir pairs
        dots = np.abs(ds @ dt.T)
        ang = np.degrees(np.arccos(np.clip(dots, 0, 1)))
        if float(np.min(ang)) > dir_thr:
            return False
    return True


def _check_manifest(rows, expected_keys):
    """expected_keys: set of (pair, seed).  Returns completeness audit dict."""
    if expected_keys is None:
        return dict(expected=len(rows), observed=len(rows), missing=[],
                    extra=[], duplicates=[], complete=True)
    keys = [(r['pair'], r.get('seed', 0)) for r in rows]
    from collections import Counter
    cnt = Counter(keys)
    seen = set(keys)
    missing = sorted(set(expected_keys) - seen)
    extra = sorted(seen - set(expected_keys))
    dups = sorted([k for k, v in cnt.items() if v > 1])
    return dict(expected=len(expected_keys), observed=len(keys),
                missing=missing, extra=extra, duplicates=dups,
                complete=(not missing and not extra and not dups))


def summarize_records(records, gt_by_pair, arm=None, seed=None,
                      rot_thr=20.0, trans_thr=0.5, expected_keys=None,
                      corr_stage='final', pose_stage=None,
                      strict_manifest=True):
    """Aggregate one arm (and optional seed).

    strict_manifest=True (default for formal metrics): expected_keys must be
    supplied; missing pairs count as failures (and empty-correspondence IR=0).
    Duplicate/extra records raise ValueError.  raw/final pose and
    correspondences are selected by explicit keys, never substituted.
    """
    rows = [r for r in records if (arm is None or r.get('arm') == arm) and
            (seed is None or r.get('seed') == seed)]
    if expected_keys is None and strict_manifest:
        raise ValueError('formal evaluation requires expected_keys manifest')
    # duplicate / extra detection
    keys = [(r['pair'], r.get('seed', 0)) for r in rows]
    from collections import Counter
    cnt = Counter(keys)
    dups = [k for k, v in cnt.items() if v > 1]
    if dups:
        raise ValueError(f'duplicate records: {dups}')
    if expected_keys is not None:
        expected_keys = set(expected_keys)
        extra = sorted(set(keys) - expected_keys)
        if extra:
            raise ValueError(f'extra records outside manifest: {extra}')
        missing = sorted(expected_keys - set(keys))
        n = len(expected_keys)
    else:
        missing = []
        n = len(rows)
    key_to_row = {(r['pair'], r.get('seed', 0)): r for r in rows}
    pose_key = 'raw_T' if ((pose_stage or corr_stage) == 'raw') else 'T'
    n_abstain = n_rr = 0
    rres, rtes = [], []
    times = []
    finite_time = 0
    true_by_pair, out_by_pair = {}, {}
    for key in (sorted(expected_keys) if expected_keys is not None else keys):
        r = key_to_row.get(key)
        if r is None:
            n_abstain += 1
            out_by_pair[key] = 0
            true_by_pair[key] = 0
            continue
        idx = r['pair']
        gt = gt_by_pair[idx]
        status = str(r.get('status', '')).lower()
        declared_abstain = bool(r.get('abstain', False)) or status in (
            'abstain', 'failed', 'discard', 'reject', 'failure')
        T_pred = None if declared_abstain else r.get(pose_key)
        mf = pose_metrics(gt, T_pred, rot_thr, trans_thr)
        t = r.get('time_total', None)
        if t is not None and np.isfinite(float(t)) and float(t) >= 0:
            times.append(float(t)); finite_time += 1
        if mf['abstain']:
            n_abstain += 1
        else:
            n_rr += int(mf['rr'])
            rres.append(mf['rre']); rtes.append(mf['rte'])
        if corr_stage == 'raw':
            if 'raw_corr' not in r:
                raise KeyError(f"raw_corr missing for pair {idx}")
            corr = r['raw_corr'] or []
        else:
            if 'final_corr' in r:
                corr = r['final_corr'] or []
            elif 'correspondences' in r:
                corr = r['correspondences'] or []
            else:
                raise KeyError(f"final correspondence key missing for pair {idx}")
        seen = set(); tc = oc = 0
        for c in corr:
            k2 = (c[0], c[1])
            if k2 in seen:
                continue
            seen.add(k2)
            oc += 1
            if corr_is_true(c, gt):
                tc += 1
        true_by_pair[key] = tc; out_by_pair[key] = oc
    # IR: macro over ALL expected pairs (empty corr = 0) + conditional + coverage
    per_pair = [true_by_pair[k] / out_by_pair[k] if out_by_pair[k] else 0.0
                for k in true_by_pair]
    nonempty = [k for k in out_by_pair if out_by_pair[k] > 0]
    micro = (sum(true_by_pair.values()) / sum(out_by_pair.values())
             if sum(out_by_pair.values()) else None)
    macro_all = float(np.mean(per_pair)) if per_pair else None
    macro_nonempty = (float(np.mean([true_by_pair[k] / out_by_pair[k]
                                     for k in nonempty])) if nonempty else None)
    coverage = (len(nonempty) / len(out_by_pair)) if out_by_pair else None
    mean_t = float(np.mean(times)) if times and finite_time == n and n > 0 else None
    return dict(n=n, n_out_pose=n - n_abstain, n_abstain=n_abstain,
                n_missing=len(missing), missing=missing,
                RR_official=(n_rr / n) if n else None,
                RRE_med=float(np.median(rres)) if rres else None,
                RRE_mean=float(np.mean(rres)) if rres else None,
                RTE_med=float(np.median(rtes)) if rtes else None,
                RTE_mean=float(np.mean(rtes)) if rtes else None,
                IR_micro=micro, IR_macro_all=macro_all,
                IR_macro_nonempty=macro_nonempty, IR_coverage=coverage,
                corr_stage=corr_stage, pose_stage=('raw' if pose_key == 'raw_T' else 'final'),
                true_corr=int(sum(true_by_pair.values())),
                out_corr=int(sum(out_by_pair.values())),
                time_mean_s=mean_t,
                FPS=(1.0 / mean_t) if mean_t else None,
                timing_complete=bool(n > 0 and finite_time == n),
                formal=bool(expected_keys is not None and not missing))
