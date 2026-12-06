"""Training-free per-correspondence scale-consistency pruning.

Input: original mutual edges and both frames' 3D keypoints. No ground truth.
The module estimates a scale hypothesis from pairwise target/source distance
ratios, keeps the largest greedy clique of edges consistent with that scale,
and returns the scale used to correct the source-side points.

Frozen parameters (see refine-logs/FINAL_PROPOSAL.md): log band 0.20, nine
quantile hypotheses, minimum 6 edges, fixed seed. Degenerate input falls back
to the untouched original edges.
"""
import numpy as np

TAU = 0.20
GRID = 9
MIN_EDGES = 6
EPS = 1e-9


def _ratios(q, p):
    dq = np.linalg.norm(q[:, None, :] - q[None, :, :], axis=-1)
    dp = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = dp / (dq + EPS)
    finite = np.isfinite(r) & (dq > EPS) & (dp > EPS)
    np.fill_diagonal(finite, False)
    return r, finite


def _greedy_clique(compat, order):
    kept = []
    for i in order:
        if all(compat[i, j] for j in kept):
            kept.append(i)
    return kept


def prune_edges(edges, src_xyz, tgt_xyz, tau=TAU, grid=GRID, min_edges=MIN_EDGES, seed=0):
    """Return (kept_edges, scale, stats). ``kept_edges`` indexes the input edges."""
    edges = np.asarray(edges, dtype=np.int64)
    n = len(edges)
    stats = dict(n_edges=n, kept=0, scale=1.0, tau=float(tau), fallback=None)
    if n < min_edges:
        stats['fallback'] = 'too_few_edges'
        return edges, 1.0, stats

    q = np.asarray(src_xyz, dtype=np.float64)[edges[:, 0]]
    p = np.asarray(tgt_xyz, dtype=np.float64)[edges[:, 1]]
    r, finite = _ratios(q, p)
    valid = r[finite]
    if valid.size < 2:
        stats['fallback'] = 'no_valid_ratio'
        return edges, 1.0, stats

    log_valid = np.log(np.clip(valid, 1e-6, 1e6))
    hypotheses = np.exp(np.quantile(log_valid, np.linspace(0.1, 0.9, grid)))
    rng = np.random.RandomState(seed)
    tiebreak = rng.permutation(n) / float(n)

    best = None
    for hyp in hypotheses:
        with np.errstate(divide='ignore', invalid='ignore'):
            compat = finite & (np.abs(np.log(np.clip(r, 1e-9, None) / hyp)) < tau)
        compat |= compat.T
        score = compat.sum(1) + tiebreak
        order = np.argsort(-score)
        kept = _greedy_clique(compat, order)
        if best is None or len(kept) > len(best[1]):
            best = (float(hyp), kept)

    hyp, kept = best
    if len(kept) < min_edges:
        stats['fallback'] = 'subset_too_small'
        stats['best_hypothesis'] = hyp
        return edges, 1.0, stats

    sub = r[np.ix_(kept, kept)]
    sub_valid = sub[finite[np.ix_(kept, kept)]]
    scale = float(np.median(sub_valid)) if sub_valid.size else hyp
    if not np.isfinite(scale) or scale <= 0:
        stats['fallback'] = 'bad_scale'
        return edges, 1.0, stats

    stats.update(kept=len(kept), scale=scale, hypothesis=hyp,
                 subset_fraction=len(kept) / float(n))
    return edges[kept], scale, stats
