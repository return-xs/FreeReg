"""Deterministic coarse-to-fine descriptor matching, with no camera pose input."""
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class MatchConfig:
    region_topk: int = 4
    members_per_region: int = 48
    region_batch: int = 64
    min_similarity: float = 0.20
    min_margin: float = 0.008
    matches_per_image_region: int = 8
    max_matches: int = 96

    def __post_init__(self):
        if min(self.region_topk, self.members_per_region, self.region_batch,
               self.matches_per_image_region, self.max_matches) < 1:
            raise ValueError('Match budgets must be positive')
        if not -1 <= self.min_similarity <= 1 or not 0 <= self.min_margin <= 2:
            raise ValueError('Invalid cosine or margin threshold')


@dataclass
class Descriptors:
    group: np.ndarray                # integer region coordinates, one row per descriptor
    features: tuple                  # each block is in the same space as its counterpart


@dataclass
class Matches:
    query: np.ndarray
    target: np.ndarray
    cosine: np.ndarray
    margin: np.ndarray
    region_score: np.ndarray


def _table(data, limit, device):
    # Normalize each feature block before fusion, as in FreeReg. Missing blocks
    # are represented by zero and are excluded from pairwise averaging below.
    blocks = [torch.as_tensor(f, dtype=torch.float32, device=device) for f in data.features]
    if not blocks or any(f.ndim != 2 or len(f) != len(data.group) for f in blocks):
        raise ValueError('Expected one descriptor per region entry in every feature block')
    valid = []
    features = []
    for f in blocks:
        good = torch.isfinite(f).all(dim=1) & (torch.linalg.norm(f.nan_to_num(), dim=1) > 1e-7)
        f = torch.where(good[:, None], f, 0.0)
        features.append(torch.nn.functional.normalize(f, dim=1))
        valid.append(good)
    keep = torch.stack(valid, dim=1).any(dim=1).cpu().numpy()
    ids = np.flatnonzero(keep)
    if not len(ids):
        return None
    _, group_idx = np.unique(data.group[ids], axis=0, return_inverse=True)
    order = np.argsort(group_idx, kind='stable')
    bounds = np.r_[0, np.cumsum(np.bincount(group_idx))]
    members = np.full((len(bounds) - 1, limit), -1, dtype=np.int64)
    pools = [torch.zeros((len(members), f.shape[1]), dtype=f.dtype, device=device) for f in features]
    # Pool all valid members; cap only the detail search, evenly over stable row order.
    for g, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        rows = ids[order[start:end]]
        sel = rows[np.arange(min(len(rows), limit)) * len(rows) // min(len(rows), limit)]
        members[g, :len(sel)] = sel
    # Fixed-order per-group reduction via cumulative sums, without CUDA atomics.
    ordered_ids = torch.as_tensor(ids[order], device=device)
    offsets = torch.as_tensor(bounds, device=device)
    for i, f in enumerate(features):
        summed = torch.cat((f.new_zeros((1, f.shape[1])), f[ordered_ids].cumsum(dim=0)))
        mean = summed[offsets[1:]] - summed[offsets[:-1]]
        # Avoid treating floating cancellation as an available feature block.
        observed = torch.cat((offsets.new_zeros(1), valid[i][ordered_ids].long().cumsum(0)))
        present = observed[offsets[1:]] > observed[offsets[:-1]]
        pools[i] = torch.nn.functional.normalize(torch.where(present[:, None], mean, 0.0), dim=1)
    pool_valid = [p.abs().amax(dim=1) > 0 for p in pools]
    return features, valid, members, pools, pool_valid


def _similarities(fs, ft, masks, maskt):
    numer = denom = None
    for a, b, ma, mb in zip(fs, ft, masks, maskt):
        v = a @ b.transpose(-1, -2)
        ok = (ma[..., :, None] & mb[..., None, :]).to(v.dtype)
        numer = v * ok if numer is None else numer + v * ok
        denom = ok if denom is None else denom + ok
    return (numer / denom.clamp_min(1)).clamp(-1, 1).masked_fill(denom == 0, -torch.inf)


def _top_two(a, b, scores):
    """Choose distinct counterpart IDs; ties resolve by smaller ID."""
    order = np.lexsort((b, -scores, a))
    ordered_a = a[order]
    first = np.r_[0, np.flatnonzero(np.diff(ordered_a)) + 1]
    end = np.r_[first[1:], len(order)]
    first = first[end - first > 1]  # No well-defined margin with one candidate.
    return order[first], scores[order[first]] - scores[order[first + 1]]


def match_regions(query, target, cfg=MatchConfig(), device='cpu'):
    if len(query.features) != len(target.features) or any(
        q.shape[1] != t.shape[1] for q, t in zip(query.features, target.features)
    ):
        raise ValueError('Feature blocks must share descriptor spaces')
    i0 = np.empty(0, dtype=np.int64)
    f0 = np.empty(0, dtype=np.float32)
    empty = Matches(i0, i0, f0, f0, f0)
    q = _table(query, cfg.members_per_region, device)
    t = _table(target, cfg.members_per_region, device)
    if q is None or t is None:
        return empty
    fq, vq, mq, pq, p_vq = q
    ft, vt, mt, pt, p_vt = t
    # Union of directional top-k at region level; exact reciprocity is decided
    # only at detailed member level on this one shared candidate graph.
    region = _similarities(pq, pt, p_vq, p_vt)
    # The FreeReg PyTorch 1.12 build does not expose stable CUDA argsort.
    # Coarse tables are small; use stable CPU sorting for explicit tie ordering.
    ranking = -region.cpu().numpy()
    cols = np.argsort(ranking, axis=1, kind='stable')[:, :cfg.region_topk]
    qcols = np.argsort(ranking, axis=0, kind='stable')[:cfg.region_topk]
    forward = np.arange(len(mq))[:, None] * len(mt) + cols
    backward = qcols * len(mt) + np.arange(len(mt))[None, :]
    candidates = torch.as_tensor(np.union1d(forward, backward), device=device)
    rg, tg = torch.div(candidates, len(mt), rounding_mode='floor'), candidates % len(mt)
    keep = torch.isfinite(region[rg, tg])
    rg, tg = rg[keep], tg[keep]
    if not len(rg):
        return empty
    mq = torch.as_tensor(mq, device=device)
    mt = torch.as_tensor(mt, device=device)
    edges = []
    for g, h in zip(rg.split(cfg.region_batch), tg.split(cfg.region_batch)):
        u, v = mq[g], mt[h]
        u0, v0 = u.clamp_min(0), v.clamp_min(0)
        s = _similarities([f[u0] for f in fq], [f[v0] for f in ft],
                          [m[u0] & (u >= 0) for m in vq], [m[v0] & (v >= 0) for m in vt])
        b, i, j = torch.where(torch.isfinite(s))
        edges.append(tuple(x.cpu().numpy() for x in (u[b, i], v[b, j], s[b, i, j], g[b], region[g[b], h[b]])))
    qi, ti, score, group, coarse = map(np.concatenate, zip(*edges))
    if not len(qi):
        return empty
    qbest, qmargin = _top_two(qi, ti, score)
    tbest, tmargin = _top_two(ti, qi, score)
    # A matching edge is identical in both directional reductions.
    _, qhit, thit = np.intersect1d(qbest, tbest, assume_unique=True, return_indices=True)
    best = qbest[qhit]
    margin = np.minimum(qmargin[qhit], tmargin[thit])
    ok = (score[best] >= cfg.min_similarity) & (margin >= cfg.min_margin)
    best, margin = best[ok], margin[ok]
    order = np.lexsort((ti[best], qi[best], -score[best], -margin))
    accepted, count = [], {}
    for j in order:
        g = int(group[best[j]])
        if count.get(g, 0) >= cfg.matches_per_image_region:
            continue
        count[g] = count.get(g, 0) + 1
        accepted.append(j)
        if len(accepted) == cfg.max_matches:
            break
    accepted = np.asarray(accepted, dtype=np.int64)
    best = best[accepted]
    return Matches(qi[best], ti[best], score[best], margin[accepted], coarse[best])
