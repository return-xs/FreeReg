"""Matching-set construction for sparse rendered targets (E10).

The rendered target only exposes the cloud edge points that are visible at the
candidate pose.  On sparse scenes (e.g. scene0457_023: 393 visible anchors vs
18k image edge pixels) the usual symmetric mutual-NN + Lowe-ratio rule keeps
almost nothing, because one target competes with thousands of sources.

These helpers build alternative match sets from the same similarity matrix.
Only the assignment changes; the features and anchors are identical to E9.
"""
import numpy as np


def mutual_nn(sim, ratio=None):
    """symmetric mutual NN; optional Lowe ratio on the source side.

    sim: (Ns, Nt) cosine similarity between source and target descriptors.
    Returns (i_idx, j_idx, scores).
    """
    nn_st = sim.argmax(1)
    nn_ts = sim.argmax(0)
    keep = nn_ts[nn_st] == np.arange(len(nn_st))
    if ratio is not None:
        best = sim.max(1)
        second = np.sort(sim, 1)[:, -2]
        keep &= (1 - best) < ratio * (1 - second)
    i = np.nonzero(keep)[0]
    return i, nn_st[i], sim[i, nn_st[i]]


def target_centric(sim, topk=3, floor=None, max_per_source=1):
    """one source per target: j -> argmax_i sim[i, j].

    Sparse targets cannot absorb the symmetric-competition penalty, so the
    assignment is driven by the target side (each target carries a fixed 3D
    point).  A candidate is kept when the target is among the source's top-k
    targets (source-side ambiguity guard), its similarity passes `floor`, and
    the source keeps at most `max_per_source` targets (None = unlimited).

    Returns (i_idx, j_idx, scores).
    """
    ns, nt = sim.shape
    j = np.arange(nt)
    i = sim.argmax(0)
    score = sim[i, j]
    keep = np.ones(nt, bool)
    if floor is not None:
        keep &= score >= floor
    if topk is not None:
        rows = sim[i]                      # (nt, nt) chosen source's similarities
        rank = (rows > score[:, None]).sum(1)
        keep &= rank < topk
    if max_per_source is not None:
        # keep the best `max_per_source` targets per source
        cand = np.nonzero(keep)[0]
        if len(cand):
            order = cand[np.lexsort((-score[cand], i[cand]))]
            _, first = np.unique(i[order], return_index=True)
            starts = np.sort(first)
            counts = np.diff(np.r_[starts, len(order)])
            sel = np.concatenate([starts[k] + np.arange(min(max_per_source, counts[k]))
                                  for k in range(len(starts))])
            keep = np.zeros(nt, bool); keep[order[sel]] = True
    jj = np.nonzero(keep)[0]
    return i[jj], jj, score[jj]


def target_centric_nofloor(sim, topk=None):
    return target_centric(sim, topk=topk, floor=None, max_per_source=1)
