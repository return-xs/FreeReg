"""Frozen hybrid selector for the three-expert candidate pool.

Near regime (source median depth < 1.2 in log metres):
    0.7 * rank(scale-normalised render) + 0.3 * rank(plain render)
Far regime (default since 2026-12-06):
    w_n * rank(scale-normalised render) + w_s * rank(sparse inliers)
The optional legacy term -support_w * log(1 + cross-source support) is only
added when support_w != 0; the default support_w is now 0.0 because the
equal-condition ablation showed identical success with support_w=0.02.

The far weights are a pair-level inverse-variance heuristic:
    sigma_render^2 = [disp^2 / tiles + (c * |log scale|)^2] * coverage_factor
                     + eps
    sigma_sparse^2 = 1 / (n_inl + 1) + eps
    sigma_render^2 = 1e6 when the render evidence is invalid
                     (fewer than 4 valid tiles or score >= 10)
    w_n, w_s are proportional to 1 / sigma^2 and normalised to sum to 1.

Both weights are estimated from the best candidate of each expert and shared by
the whole pair; this is not per-candidate weighting. `|log scale|` is a scale-
bias proxy, not a calibrated monocular depth error.

All required score fields are validated (presence, length, finiteness); missing
or non-finite inputs raise instead of silently falling back. Labels (`ok`) are
not used by the selector.
"""
import numpy as np
from scipy.stats import rankdata

DEFAULT = dict(depth_threshold=1.2,
               near_w_norm=0.7, near_w_plain=0.3,
               support_w=0.0,
               far_c=1.0, far_d=2.0, far_eps=0.05)


def ranks(v, lower=True):
    x = np.asarray(v, dtype=float)
    if not lower:
        x = -x
    return rankdata(x, method='average') - 1.0


def pick_min(score, sparse):
    sp = np.asarray(sparse, dtype=float)
    return int(np.lexsort((np.arange(len(sp)), -sp, np.asarray(score)))[0])


def _field(row, key, n):
    if key not in row:
        raise KeyError(f'missing score field: {key}')
    a = np.asarray(row[key], dtype=float)
    if a.ndim != 1 or len(a) != n:
        raise ValueError(f'score field {key} has length {len(a)}, expected {n}')
    if not np.isfinite(a).all():
        raise ValueError(f'score field {key} contains non-finite values')
    return a


def pair_features(row, use_support=True):
    log_depth = float(row['log_depth'])
    if not np.isfinite(log_depth):
        raise ValueError('non-finite log_depth')
    n = len(row['norm'])
    near = log_depth < DEFAULT['depth_threshold']
    fields = ['plain', 'norm', 'sparse']
    if not near:
        fields += ['scale', 'norm_disp', 'norm_cov', 'norm_tiles']
    arr = {k: _field(row, k, n) for k in fields}
    # support is optional from 2026-12-06 on; only validate it when requested
    if use_support and 'sup' in row:
        arr['sup'] = _field(row, 'sup', n)

    rn = ranks(arr['norm'], True)
    rs = ranks(arr['sparse'], False)
    rp = ranks(arr['plain'], True)
    return dict(
        rn=rn, rs=rs, rp=rp, near=near, log_depth=log_depth,
        i_n=int(np.argmin(rn)),
        i_s=int(np.argmax(arr['sparse'])),
        i_p=int(np.argmin(rp)),
        norm_score=arr['norm'],
        **{k: v for k, v in arr.items() if k not in ('norm', 'plain')})


def hybrid_pick(row, params=None):
    p = dict(DEFAULT, **(params or {}))
    f = pair_features(row, use_support=(p['support_w'] != 0.0))
    if f['near']:
        score = p['near_w_norm'] * f['rn'] + p['near_w_plain'] * f['rp']
        return pick_min(score, f['sparse']), f

    tiles = max(f['norm_tiles'][f['i_n']], 1.0)
    base = f['norm_disp'][f['i_n']] ** 2 / tiles
    base += (p['far_c'] * abs(np.log(max(f['scale'][f['i_n']], 1e-6)))) ** 2
    if f['norm_cov'][f['i_n']] >= 0:
        base *= 1.0 + p['far_d'] * max(0.0, 0.5 - f['norm_cov'][f['i_n']])
    if f['norm_tiles'][f['i_n']] < 4 or f['norm_score'][f['i_n']] >= 10:
        sig_n = 1e6
    else:
        sig_n = base + p['far_eps']
    sig_s = 1.0 / (f['sparse'][f['i_s']] + 1.0) + p['far_eps']
    w_n, w_s = 1.0 / sig_n, 1.0 / sig_s
    z = w_n + w_s
    w_n, w_s = w_n / z, w_s / z
    score = w_n * f['rn'] + w_s * f['rs']
    if p['support_w'] != 0.0:
        if 'sup' not in f:
            raise KeyError('support_w != 0 but score dump has no sup field')
        score = score - p['support_w'] * np.log1p(f['sup'])
    return pick_min(score, f['sparse']), f
