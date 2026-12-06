"""Evidence-aware shortlists and fixed-budget local matching; no pose input."""
from dataclasses import dataclass

import numpy as np
import torch

from .matching import _table, _similarities


@dataclass(frozen=True)
class FineConfig:
    coarse_only: bool = False
    shortlist_topk: int = 3
    max_seeds: int = 192
    seeds_per_region: int = 6
    radius_px: int = 6
    step_px: int = 3
    max_target_window: int = 16
    same_peak_px: float = 4.0
    depth_relative_jump: float = 0.03

    def __post_init__(self):
        if min(self.shortlist_topk, self.max_seeds, self.seeds_per_region, self.radius_px,
               self.step_px, self.max_target_window) < 1 or self.radius_px % self.step_px:
            raise ValueError('Local window radius must be a positive multiple of sampling step')
        if self.shortlist_topk < 2 or self.same_peak_px < 0 or self.depth_relative_jump <= 0:
            raise ValueError('Shortlists need two distinct candidates; invalid local gates')


@dataclass
class Edges:
    q: np.ndarray
    t: np.ndarray
    geo: np.ndarray
    diffusion: np.ndarray
    group: np.ndarray
    region: np.ndarray

    def __len__(self):
        return len(self.q)

    def __getitem__(self, i):
        return Edges(*(x[i] for x in self.fields()))

    def fields(self):
        return self.q, self.t, self.geo, self.diffusion, self.group, self.region

    @property
    def evidence(self):
        return np.isfinite(self.geo).astype(np.uint8) + 2 * np.isfinite(self.diffusion).astype(np.uint8)

    @property
    def score(self):
        a, b = np.isfinite(self.geo), np.isfinite(self.diffusion)
        return ((np.where(a, self.geo, 0) + np.where(b, self.diffusion, 0)) /
                np.maximum(a.astype(np.uint8) + b.astype(np.uint8), 1))


@dataclass
class MatchResult:
    uv: np.ndarray
    ids: np.ndarray
    edges: Edges
    margin: np.ndarray
    diagnostics: dict


def _combine(parts):
    if not parts:
        i = np.empty(0, dtype=np.int64)
        f = np.empty(0, dtype=np.float32)
        return Edges(i, i, f, f, i, f)
    return Edges(*map(np.concatenate, zip(*(x.fields() for x in parts))))


def _coarse_graph(q, t, cfg, device):
    qtab = _table(q, cfg.members_per_region, device)
    ttab = _table(t, cfg.members_per_region, device)
    if qtab is None or ttab is None:
        return _combine([])
    fq, vq, mq, pq, pvq = qtab
    ft, vt, mt, pt, pvt = ttab
    region = _similarities(pq, pt, pvq, pvt).cpu().numpy()
    forward = np.argsort(-region, axis=1, kind='stable')[:, :cfg.region_topk]
    backward = np.argsort(-region, axis=0, kind='stable')[:cfg.region_topk]
    pairs = np.union1d(np.arange(len(mq))[:, None] * len(mt) + forward,
                       backward * len(mt) + np.arange(len(mt))[None, :])
    rg, tg = np.divmod(pairs, len(mt))
    good = np.isfinite(region[rg, tg])
    rg, tg = rg[good], tg[good]
    mq, mt = torch.as_tensor(mq, device=device), torch.as_tensor(mt, device=device)
    out = []
    for start in range(0, len(rg), cfg.region_batch):
        g, h = rg[start:start + cfg.region_batch], tg[start:start + cfg.region_batch]
        u, v = mq[g], mt[h]
        a, b = u.clamp_min(0), v.clamp_min(0)
        blocks = []
        for f, j, vm, vn in zip(fq, ft, vq, vt):
            valid = (vm[a] & (u >= 0))[:, :, None] & (vn[b] & (v >= 0))[:, None, :]
            blocks.append((f[a] @ j[b].transpose(-1, -2)).clamp(-1, 1).masked_fill(~valid, torch.nan))
        geo = blocks[0]
        diff = blocks[1] if len(blocks) > 1 else torch.full_like(geo, torch.nan)
        k, i, j = torch.where(torch.isfinite(geo) | torch.isfinite(diff))
        ki = k.cpu().numpy()
        out.append(Edges(u[k, i].cpu().numpy(), v[k, j].cpu().numpy(), geo[k, i, j].cpu().numpy(),
                         diff[k, i, j].cpu().numpy(), g[ki], region[g[ki], h[ki]]))
    return _combine(out)


def _direction_topk(a, b, score, k):
    order = np.lexsort((b, -score, a))
    ids = a[order]
    first = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    rank = np.arange(len(ids)) - np.repeat(first, np.diff(np.r_[first, len(ids)]))
    return order[rank < k]


def make_shortlist(edges, topk):
    if not len(edges):
        return edges
    evidence, score = edges.evidence, edges.score
    kept = []
    for kind in (3, 2, 1):
        choose = np.flatnonzero(evidence == kind)
        if len(choose):
            a, b, s = edges.q[choose], edges.t[choose], score[choose]
            kept.append(choose[np.union1d(_direction_topk(a, b, s, topk),
                                         _direction_topk(b, a, s, topk))])
    return edges[np.concatenate(kept)] if kept else edges[:0]


def _seeds(short, cfg):
    evidence, score = short.evidence, short.score
    used, counts = [], {}
    # Fixed evidence priority: both > diffusion only > geometry only.
    # round-robin over image regions before adding another seed to one region.
    for kind in (3, 2, 1):
        rows = np.flatnonzero(evidence == kind)
        rows = rows[np.lexsort((short.t[rows], short.q[rows], -score[rows], short.group[rows]))]
        groups = {}
        for i in rows:
            g = int(short.group[i])
            if len(groups.setdefault(g, [])) < cfg.seeds_per_region - counts.get(g, 0):
                groups[g].append(i)
        for n in range(cfg.seeds_per_region):
            for g, entries in groups.items():
                if n < len(entries):
                    used.append(entries[n]); counts[g] = counts.get(g, 0) + 1
                    if len(used) == cfg.max_seeds:
                        return short[np.asarray(used, dtype=np.int64)]
    return short[np.asarray(used, dtype=np.int64)]


def _direction_winners(a, b, score, opposite_uv, radius):
    order = np.lexsort((b, -score, a))
    ids = a[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    ends = np.r_[starts[1:], len(order)]
    out = {}
    for start, end in zip(starts, ends):
        first = order[start]
        alt = order[start + 1:end]
        if opposite_uv is not None and len(alt):
            delta = opposite_uv[b[alt]] - opposite_uv[b[first]]
            alt = alt[np.sum(delta * delta, axis=1) > radius * radius]
        if len(alt):
            out[int(first)] = float(score[first] - score[alt[0]])
    return out


def select_matches(edges, mc, query_uv, target_uv, peak_radius=0):
    winners, margins, used_q, used_t, counts = [], [], set(), set(), {}
    evidence, score = edges.evidence, edges.score
    for kind in (3, 2, 1):
        rows = np.flatnonzero(evidence == kind)
        if not len(rows):
            continue
        q, t, s = edges.q[rows], edges.t[rows], score[rows]
        forward = _direction_winners(q, t, s, target_uv if peak_radius else None, peak_radius)
        backward = _direction_winners(t, q, s, query_uv if peak_radius else None, peak_radius)
        both = [(i, min(m, backward[i])) for i, m in forward.items() if i in backward]
        both.sort(key=lambda item: (-item[1], -s[item[0]], q[item[0]], t[item[0]]))
        for i, margin in both:
            row = rows[i]; g = edges.group[row]
            if (s[i] < mc.min_similarity or margin < mc.min_margin or q[i] in used_q or t[i] in used_t
                    or counts.get(g, 0) >= mc.matches_per_image_region):
                continue
            winners.append(row); margins.append(margin)
            used_q.add(q[i]); used_t.add(t[i]); counts[g] = counts.get(g, 0) + 1
            if len(winners) >= mc.max_matches:
                return edges[np.asarray(winners, dtype=np.int64)], np.asarray(margins)
    return edges[np.asarray(winners, dtype=np.int64)], np.asarray(margins)


def query_window(uv, shape, cfg):
    d = np.arange(-cfg.radius_px, cfg.radius_px + 1, cfg.step_px)
    delta = np.stack(np.meshgrid(d, d), axis=-1).reshape(-1, 2)
    p = uv + delta
    return p[((p >= 0) & (p < np.array(shape[::-1]))).all(axis=1)]


def target_window(uv, native_depth, native_ids, xyz, dataset_cfg, cfg):
    # Nearby measured pixels on the seed's surface only. A ray in the native
    # pixel grid may cross missing observations but not a witnessed depth jump.
    h, w = native_depth.shape
    x, y = map(int, uv)
    r = cfg.radius_px
    xx, yy = np.meshgrid(np.arange(max(x-r, 0), min(x+r+1, w)),
                         np.arange(max(y-r, 0), min(y+r+1, h)))
    u, v = xx.ravel(), yy.ravel()
    z = native_depth[y, x]
    if not np.isfinite(z) or z <= 0:
        return np.empty((0, 2), dtype=np.int64)
    tolerance = min(dataset_cfg.proj.max_range_inwin, max(0.03, cfg.depth_relative_jump * z))
    d = native_depth[v, u]; ids = native_ids[v, u]
    lo, hi = dataset_cfg.match.dpt_mask.min, dataset_cfg.match.dpt_mask.max
    ok = (ids >= 0) & np.isfinite(d) & (d > lo) & (d < hi) & (np.abs(d - z) <= tolerance)
    ok[ok] &= np.isfinite(xyz[ids[ok]]).all(axis=1)
    u, v = u[ok], v[ok]
    dx, dy = u-x, v-y
    path_t = np.arange(1, r) / r
    between = native_depth[y + np.rint(dy[:, None]*path_t).astype(int),
                           x + np.rint(dx[:, None]*path_t).astype(int)]
    good = ~np.any(np.isfinite(between) & (between > 0) & (np.abs(between - z) > tolerance), axis=1)
    u, v = u[good], v[good]
    if len(u) > cfg.max_target_window:
        # Cover the window rather than choosing only the centered few pixels.
        rank = np.lexsort((u, v, (u-x)**2+(v-y)**2))
        sel = rank[np.arange(cfg.max_target_window) * len(rank) // cfg.max_target_window]
        u, v = u[sel], v[sel]
    return np.column_stack((u, v))


def _fine_edges(ext, short, seeds, native_depth, native_ids, dataset_cfg, cfg, device):
    h, w = ext.fine.query_depth.shape
    codes = ext.image_uv[:, 1] * w + ext.image_uv[:, 0]
    qwin, twin = {}, {}
    for a, b in zip(seeds.q, seeds.t):
        if a not in qwin:
            u = query_window(ext.image_uv[a], (h, w), cfg)
            qwin[a] = u[:, 1] * w + u[:, 0]
        if b not in twin:
            u = target_window(ext.native_uv[b], native_depth, native_ids,
                              ext.fine.target_xyz, dataset_cfg, cfg)
            twin[b] = native_ids[u[:, 1], u[:, 0]]
    uq = np.unique(np.concatenate([codes] + list(qwin.values())))
    ut = np.unique(np.concatenate([ext.target_ids] + list(twin.values())))
    uv = np.column_stack((uq % w, uq // w))
    # One pixel representative per target ID, using the earliest raster index.
    # The native projection is one-to-one on observed IDs (validated on entry).
    yy, xx = np.where(native_ids >= 0)
    raster = np.empty((len(ext.fine.target_xyz), 2), dtype=np.int64)
    raster[native_ids[yy, xx]] = np.column_stack((xx, yy))
    target_uv = raster[ut]
    fq, ft = ext.fine.sample(uv, target_uv, ut)
    qb, tb = np.searchsorted(uq, codes), np.searchsorted(ut, ext.target_ids)
    # Include the entire coarse shortlist as an alternate, not only seeds.
    all_edges = [Edges(qb[short.q], tb[short.t], short.geo, short.diffusion, short.group, short.region)]
    qloc = {k: np.searchsorted(uq, v) for k, v in qwin.items()}
    tloc = {k: np.searchsorted(ut, v) for k, v in twin.items()}
    for i, a, b in zip(range(len(seeds)), seeds.q, seeds.t):
        aa, bb = qloc[a], tloc[b]
        if not len(aa) or not len(bb):
            continue
        q, t = np.repeat(aa, len(bb)), np.tile(bb, len(aa))
        all_edges.append(Edges(q, t, np.full(len(q), np.nan), np.full(len(q), np.nan),
                           np.full(len(q), seeds.group[i]), np.full(len(q), seeds.region[i])))
    joined = _combine(all_edges)
    # Dedup by (original image pixel, real point ID); first parent wins ties.
    # The score is recomputed once per edge below, independent of window origin.
    _, first_edges = np.unique(joined.q * len(ut) + joined.t, return_index=True)
    joined = joined[np.sort(first_edges)]
    def normalize(x):
        x = torch.as_tensor(x, device=device, dtype=torch.float32)
        good = torch.isfinite(x).all(dim=1) & (torch.linalg.norm(x.nan_to_num(), dim=1) > 1e-7)
        return torch.nn.functional.normalize(torch.where(good[:, None], x, 0), dim=1), good
    parts = []
    for a, b in zip(fq, ft):
        a, ma = normalize(a); b, mb = normalize(b)
        rows = []
        for q, t in zip(np.array_split(joined.q, max(1, (len(joined)+8191)//8192)),
                        np.array_split(joined.t, max(1, (len(joined)+8191)//8192))):
            v = (a[q] * b[t]).sum(dim=1).clamp(-1, 1).masked_fill(~(ma[q] & mb[t]), torch.nan)
            rows.append(v.cpu().numpy())
        parts.append(np.concatenate(rows))
    joined.geo = parts[0]
    joined.diffusion = parts[1] if len(parts)>1 else np.full(len(joined), np.nan)
    joined = joined[joined.evidence != 0]
    return joined, uv, target_uv, ut


def match(ext, native_depth, native_ids, mc, cfg, dataset_cfg, device):
    coarse = _coarse_graph(ext.query, ext.target, mc, device)
    short = make_shortlist(coarse, cfg.shortlist_topk)
    if len(short) and ext.fine is not None and not cfg.coarse_only:
        seeds = _seeds(short, cfg)
        edges, uv, tuv, ids = _fine_edges(ext, short, seeds, native_depth, native_ids,
                                         dataset_cfg, cfg, device)
        winners, margin = select_matches(edges, mc, uv, tuv, cfg.same_peak_px)
        stages = {'mode': 'native_fine', 'seeds': len(seeds), 'fine_edges': len(edges)}
    else:
        # A still compares runners-up in the complete original candidate graph.
        # With topk >= 2 they are present in the shortlist in both directions.
        winners, margin = select_matches(short, mc, ext.image_uv, ext.native_uv)
        uv, ids = ext.image_uv, ext.target_ids
        stages = {'mode': 'coarse_only' if cfg.coarse_only else 'no_native_fine', 'seeds': 0, 'fine_edges': 0}
    q_out, t_out = uv[winners.q], ids[winners.t]
    old_uv = {tuple(p) for p in ext.image_uv}
    stages.update(coarse_edges=len(coarse), shortlist_edges=len(short),
                  new_image_pixels=sum(tuple(p) not in old_uv for p in q_out),
                  new_observed_points=int((~np.isin(t_out, ext.target_ids)).sum()),
                  evidence_counts={str(k): int((winners.evidence == k).sum()) for k in (1, 2, 3)})
    return MatchResult(q_out, t_out, winners, margin, stages)
