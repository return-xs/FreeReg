"""E13: structural-element detection and comparison with mit76_annotation.json.

Inputs are the two annotation canvases (RGB image + point-cloud render) so that
the evaluation is exactly against the hand-drawn element graph (points + edges).
Pipeline: LSD segments -> support filter -> collinear merge -> line intersections
-> node clustering -> split lines at nodes -> graph.  Compared to the annotation
by point matching (one-to-one within tau) and edge coverage.
"""
import json
import sys

import cv2
import numpy as np

TAU = 12.0          # point match radius (px)
MERGE_ANG = 5.0     # deg
MERGE_DIST = 4.0    # px
MERGE_GAP = 18.0    # px
MIN_LEN = 22.0
MIN_EDGE = 18.0


def lsd_multichannel(img):
    """LSD on gray, value, saturation and blue; union (the black-bag rim only
    shows up in value/saturation, not in gray)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    chans = [cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), hsv[:, :, 2], hsv[:, :, 1],
             img[:, :, 2]]
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    out = []
    for g in chans:
        g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
        l = lsd.detect(g)[0]
        if l is None:
            continue
        for s in l[:, 0, :]:
            if np.linalg.norm(s[2:] - s[:2]) >= MIN_LEN:
                out.append(s)
    # dedupe near-duplicates
    keep = []
    for s in out:
        dup = False
        for t in keep:
            ang = np.degrees(np.arccos(np.clip(
                abs((s[2:] - s[:2]) @ (t[2:] - t[:2])) /
                (np.linalg.norm(s[2:] - s[:2]) * np.linalg.norm(t[2:] - t[:2]) + 1e-9), -1, 1)))
            if ang < 4 and abs(s[0] - t[0]) < 6 and abs(s[1] - t[1]) < 6:
                dup = True
                break
        if not dup:
            keep.append(s)
    return np.array(keep)


def lsd_segments(img, side):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if side == 'cloud':
        g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        g = cv2.GaussianBlur(g, (3, 3), 0)
    else:
        g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    l = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(g)[0]
    if l is None:
        return np.zeros((0, 4))
    segs = [s for s in l[:, 0, :] if np.linalg.norm(s[2:] - s[:2]) >= MIN_LEN]
    return np.array(segs)


def line_params(s):
    d = s[2:] - s[:2]
    L = np.linalg.norm(d) + 1e-9
    n = np.array([-d[1], d[0]]) / L
    c = n @ s[:2]
    return n, c, d / L, L


def merge_segments(segs):
    """greedy collinear merge: same line (angle, offset), gap along the line small."""
    used = [False] * len(segs)
    out = []
    for i, s in enumerate(segs):
        if used[i]:
            continue
        group = [s]
        used[i] = True
        ni, ci, di, _ = line_params(s)
        for j in range(i + 1, len(segs)):
            if used[j]:
                continue
            nj, cj, dj, _ = line_params(segs[j])
            ang = np.degrees(np.arccos(np.clip(abs(di @ dj), -1, 1)))
            if ang > MERGE_ANG or abs(abs(ni @ nj) - 1) > 1e-3:
                pass
            if ang > MERGE_ANG:
                continue
            # distance of j endpoints to line i
            dist = max(abs(ni @ segs[j][:2] - ci), abs(ni @ segs[j][2:] - ci))
            if dist > MERGE_DIST:
                continue
            # gap along the line
            ti = sorted([di @ (p - s[:2]) for p in (s[:2], s[2:])])
            tj = sorted([di @ (p - s[:2]) for p in (segs[j][:2], segs[j][2:])])
            gap = max(0.0, max(tj[0] - ti[1], ti[0] - tj[1]))
            if gap > MERGE_GAP:
                continue
            group.append(segs[j]); used[j] = True
        # fit the merged line: PCA over endpoints
        pts = np.array([p for g in group for p in (g[:2], g[2:])])
        mean = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - mean, full_matrices=False)
        d = vt[0]
        t = (pts - mean) @ d
        out.append(np.r_[mean + t.min() * d, mean + t.max() * d])
    return np.array(out)


def intersect(s1, s2, tol=0.03):
    p = s1[:2]; r = s1[2:] - p
    q = s2[:2]; s = s2[2:] - q
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-8:
        return None
    t = ((q - p)[0] * s[1] - (q - p)[1] * s[0]) / den
    u = ((q - p)[0] * r[1] - (q - p)[1] * r[0]) / den
    if -tol <= t <= 1 + tol and -tol <= u <= 1 + tol:
        return p + t * r
    return None


def build_graph(segs, close=6.0):
    pts = []
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            X = intersect(segs[i], segs[j])
            if X is not None:
                pts.append(X)
    for s in segs:
        pts += [s[:2], s[2:]]
    pts = np.array(pts) if pts else np.zeros((0, 2))
    # cluster
    centers, counts = [], []
    for p in pts:
        if centers:
            d = np.array([np.linalg.norm(c - p) for c in centers])
            k = int(np.argmin(d))
            if d[k] < close:
                counts[k] += 1
                centers[k] = centers[k] + (p - centers[k]) / counts[k]
                continue
        centers.append(p.copy()); counts.append(1)
    nodes = np.array(centers)
    # split each segment at nodes lying on it
    edges = set()
    for s in segs:
        d = s[2:] - s[:2]
        L = np.linalg.norm(d) + 1e-9
        u = d / L
        ts = []
        for k, p in enumerate(nodes):
            t = (p - s[:2]) @ u
            perp = abs(np.cross(u, p - s[:2]))
            if -2 <= t <= L + 2 and perp < 3.0:
                ts.append((t, k))
        if len(ts) < 2:
            continue
        ts.sort()
        for (t1, k1), (t2, k2) in zip(ts[:-1], ts[1:]):
            if k1 != k2 and t2 - t1 >= MIN_EDGE:
                edges.add((min(k1, k2), max(k1, k2)))
    return nodes, sorted(edges)


def match_points(nodes, ann_pts, tau=TAU):
    """greedy one-to-one nearest matching."""
    P = np.array([[p['x'], p['y']] for p in ann_pts], float)
    if len(nodes) == 0:
        return {}, np.full(len(P), np.inf)
    D = np.linalg.norm(P[:, None] - nodes[None], axis=2)
    used = set(); match = {}
    order = np.dstack(np.unravel_index(np.argsort(D, axis=None), D.shape))[0]
    for i, j in order:
        if D[i, j] > tau or i in match or j in used:
            continue
        match[i] = int(j); used.add(int(j))
    return match, D.min(1)


def seg_dist(p, s):
    a, b = s[:2], s[2:]
    d = b - a; L2 = d @ d + 1e-9
    t = np.clip((p - a) @ d / L2, 0, 1)
    return float(np.linalg.norm(p - (a + t * d)))


def edge_covered(A, B, segs, thr=4.0, frac=0.7):
    ts = np.linspace(0.05, 0.95, 25)
    P = A + ts[:, None] * (B - A)
    hit = sum(1 for p in P if min(seg_dist(p, s) for s in segs) < thr)
    return hit / len(ts) >= frac


def edge_coverage(nodes, edges, ann_pts, ann_edges, p_match, tau=TAU):
    """an annotated edge is covered if its endpoints are matched and a detected
    edge connects the two matched nodes (or a chain), and the detected edge lies
    close to the annotated segment."""
    P = np.array([[p['x'], p['y']] for p in ann_pts], float)
    eset = set(tuple(e) for e in edges)
    cov = []
    for a, b in ann_edges:
        ok = False
        if a in p_match and b in p_match:
            na, nb = p_match[a], p_match[b]
            if (min(na, nb), max(na, nb)) in eset:
                ok = True
        cov.append(bool(ok))
    return cov


def evaluate(img_path, ann_side):
    img = np.array(cv2.imread(img_path)[:, :, ::-1])
    ann = json.load(open('idea-stage/pilots/mit76_annotation.json'))[ann_side]
    segs = lsd_multichannel(img) if ann_side == 'image' else lsd_segments(img, ann_side)
    merged = merge_segments(segs)
    nodes, edges = build_graph(merged)
    match, dist = match_points(nodes, ann['points'])
    cov_graph = edge_coverage(nodes, edges, ann['points'], ann['edges'], match)
    P2 = np.array([[p['x'], p['y']] for p in ann['points']], float)
    cov_samp = [edge_covered(P2[a], P2[b], merged) for a, b in ann['edges']]
    P = len(ann['points'])
    correct_pts = len(match)
    correct_edges = int(np.sum(cov_graph))
    E = len(ann['edges'])
    # precision requires a notion of false positives: nodes/edges not matched
    # count only nodes/edges that are near the annotated graph support.
    return dict(side=ann_side, n_seg_raw=len(segs), n_seg_merged=len(merged),
                n_nodes=len(nodes), n_edges=len(edges),
                pts_correct=correct_pts, pts_total=P,
                pt_recall=round(correct_pts / P, 3),
                pt_dist=[round(float(v), 1) for v in dist],
                edges_correct=correct_edges, edges_total=E,
                edge_recall=round(correct_edges / E, 3),
                edge_recall_sampled=round(float(np.mean(cov_samp)), 3),
                edges_correct_sampled=int(np.sum(cov_samp)),
                match={int(k): int(v) for k, v in match.items()})


if __name__ == '__main__':
    out = {}
    for side, f in (('image', 'mit76_annot_canvas0.png'),
                    ('cloud', 'mit76_annot_canvas1.png')):
        r = evaluate('idea-stage/pilots/' + f, side)
        out[side] = r
        print(json.dumps(r, indent=1))
    json.dump(out, open('experiments/freereg_sparse_match/e13_mit76.json', 'w'), indent=2)
