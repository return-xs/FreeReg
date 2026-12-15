"""Per-pair, per-step visualisation (one folder per pair, one figure per step).

Layout (updated after user feedback):
  00_input_image.png          the photo alone
  01_image_instances.png      SAM 3 instances, contour + label only
  02_mask_<i>_<class>.png     each mask alone
  03_cloud.png                point cloud, 2x2 multi-view (no photo)
  04_cloud_instances.png      lifted 3D instance surfaces, 2x2 multi-view
  05_image_vertices.png       OBJECT anchors: floor-contact corners first,
                              then contour extremes / ellipse axes
  05b_structural_anchors.png  STRUCTURE anchors: image lines + line
                              intersections, and 3D plane intersections
                              snapped to them (green = detected, red = not)
  06_cloud_vertices.png       3D candidate vertices, 2x2 multi-view
  07_matches.png              image | 3D | bipartite match sketch
  08_layout_graph.png         layout graph, 2x2 multi-view
  summary.json

Why the split: on scene0457_01/022 the object-contour vertices all landed on
the bedsheet, while the anchors a human would use are the cabinet/floor/wall
junction and the obtuse wall-wall-floor corner. 05 and 05b therefore separate
"object anchors" from "structure anchors"; the structure ones are computed from
the cloud and checked against real image lines, not GT projection alone.
"""
import argparse
import itertools
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

SAM3_ROOT = '/home/data/return/paper_exam/FreeReg/research/sam3'
sys.path.insert(0, f'{SAM3_ROOT}/sam3-main')

ROOT = '/home/data/return/paper_exam/datasets'


# ---------------------------------------------------------------- io / geometry
def load_pair(p):
    base = f'{ROOT}/{p["ds"]}/data/{p["scene"]}'
    img = np.array(Image.open(f'{base}/{p["image"]}').convert('RGB'))
    K = np.loadtxt(f'{base}/camera-intrinsics.txt')
    cloud = np.load(f'{base}/{p["cloud"]}')
    T = np.array(json.load(open('idea-stage/pilots/hard7_meta.json'))[
        f'{p["ds"]}|{p["scene"]}|{p["image"]}|{p["cloud"]}'], float)
    return img, K, cloud, T


def project(X, K, T):
    Y = X @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    return u, v, z


def build_model():
    torch.autocast('cuda', dtype=torch.bfloat16).__enter__()
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    m = build_sam3_image_model(checkpoint_path=f'{SAM3_ROOT}/sam3.pt')
    return Sam3Processor(m)


# ---------------------------------------------------------------- SAM 3
def sam3_instances(processor, img, vocab):
    st = processor.set_image(Image.fromarray(img))
    out = []
    H, W = img.shape[:2]
    for cls in vocab:
        r = processor.set_text_prompt(state=st, prompt=cls)
        masks = r['masks'].detach().float().cpu().numpy()
        scores = r['scores'].detach().float().cpu().numpy()
        for m, s in zip(masks, scores):
            m = m.reshape(H, W) > 0.5
            if m.sum() < 0.004 * H * W:
                continue
            out.append(dict(cls=cls, mask=m, score=float(s)))
    out.sort(key=lambda d: -d['score'])
    kept = []
    for d in out:
        if any(iou(d['mask'], k['mask']) > 0.6 for k in kept):
            continue
        kept.append(d)
    part_cls = {'plastic bag', 'bag', 'lid', 'handle', 'cover', 'towel'}
    struct_cls = {'wall', 'floor', 'ceiling', 'door', 'whiteboard'}
    order = sorted(kept, key=lambda d: -int(d['mask'].sum()))
    merged = []
    for d in order:
        placed = False
        if d['cls'] in part_cls:
            for k in merged:
                if k['cls'] in struct_cls:
                    continue
                if int(k['mask'].sum()) < 2 * int(d['mask'].sum()):
                    continue
                ker = cv2.dilate(k['mask'].astype(np.uint8),
                                 np.ones((9, 9), np.uint8)) > 0
                if (ker & d['mask']).sum() > 0.25 * d['mask'].sum():
                    k['mask'] = np.logical_or(k['mask'], d['mask'])
                    k['parts'] = k.get('parts', []) + [d['cls']]
                    placed = True
                    break
        if not placed:
            d['parts'] = d.get('parts', [])
            merged.append(d)
    return merged


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return inter / max(union, 1)


# ---------------------------------------------------------------- masks / lift
def lift(mask, cloud, K, T, img_shape, min_pts=40):
    H, W = img_shape[:2]
    u, v, z = project(cloud, K, T)
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    sel = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H) & mask[vi, ui]
    P = cloud[sel]
    if len(P) < min_pts:
        return P
    zz = z[sel]
    return P[zz <= np.quantile(zz, 0.2) + 0.35]


def floor_contact_points(mask, floor_mask, band=8):
    """Bottom boundary points of an object that sit on the floor.

    A human anchor is the junction of a cabinet/door/bed with the floor, not a
    point in the middle of its surface.  We keep the bottom-most contour band
    and require overlap with the (dilated) floor mask; the two end points of
    that band are the left/right floor-contact corners.
    """
    if not floor_mask.any():
        return np.zeros((0, 2), np.float32)
    m = mask.astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return np.zeros((0, 2), np.float32)
    ymax = ys.max()
    band_mask = m.copy()
    band_mask[:max(0, ymax - band), :] = 0
    fd = cv2.dilate(floor_mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    if not (band_mask.astype(bool) & fd).any():
        return np.zeros((0, 2), np.float32)
    by, bx = np.nonzero(band_mask)
    pts = np.array([[bx.min(), by[bx.argmin()]],
                    [bx.max(), by[bx.argmax()]],
                    [bx.mean(), by.max()]], np.float32)
    return pts


def contour_vertices(mask, max_corners=6):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros((0, 2), np.float32)
    cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    peri = cv2.arcLength(cnt, True)
    if peri < 1e-6:
        return np.zeros((0, 2), np.float32)
    ap = cv2.approxPolyDP(cnt, 0.02 * peri, True).reshape(-1, 2)
    if len(ap) > max_corners:
        ap = ap[np.linspace(0, len(ap) - 1, max_corners).astype(int)]
    circ = 4 * np.pi * area / (peri * peri)
    extra = []
    if circ > 0.55 and len(cnt) >= 5:
        (ex, ey), (MA, ma), ang = cv2.fitEllipse(cnt)
        ca, sa = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
        for k in range(4):
            t = k * np.pi / 2
            extra.append([ex + 0.5 * MA * np.cos(t) * ca - 0.5 * ma * np.sin(t) * sa,
                          ey + 0.5 * MA * np.cos(t) * sa + 0.5 * ma * np.sin(t) * ca])
    return (np.vstack([ap, np.array(extra).reshape(-1, 2)]) if extra
            else ap).astype(np.float32)


def cloud_vertices(P):
    if len(P) < 10:
        return np.zeros((0, 3))
    c = P.mean(0)
    _, _, V = np.linalg.svd(P - c, full_matrices=False)
    out = []
    for i in range(3):
        d = (P - c) @ V[i]
        out.append(P[np.argmin(d)])
        out.append(P[np.argmax(d)])
    return np.array(out)


# ---------------------------------------------------------------- structure

def voxel_down(P, v=0.02):
    key = np.floor(P / v).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    return P[np.sort(idx)]


def ransac_planes(P, n_planes=8, thresh=0.02, iters=300, min_pts=250, seed=0):
    """Plain numpy RANSAC (no open3d dependency)."""
    rng = np.random.default_rng(seed)
    P = P.copy()
    out = []
    for _ in range(n_planes):
        if len(P) < min_pts:
            break
        best = None
        for _ in range(iters):
            i, j, k = rng.choice(len(P), 3, replace=False)
            n = np.cross(P[j] - P[i], P[k] - P[i])
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n /= nn
            d = -float(P[i] @ n)
            inl = np.abs(P @ n + d) < thresh
            if best is None or inl.sum() > best[0]:
                best = (int(inl.sum()), n, d, inl)
        if best is None or best[0] < min_pts:
            break
        _, n, d, inl = best
        out.append((n, d))
        P = P[~inl]
    return out


def structure_anchors(cloud, max_planes=8):
    """3D structure anchors: plane-triple points and supported pair-line ends.

    Returns (points, labels).  These are the anchors a human uses (two walls and
    the floor meeting, a cabinet face meeting the floor, ...), independent of
    any object mask.
    """
    pts = voxel_down(cloud, 0.02)
    tree = cKDTree(pts)
    planes = ransac_planes(pts, max_planes)
    lo, hi = pts.min(0) - 0.2, pts.max(0) + 0.2
    out, labels = [], []
    for i, j, k in itertools.combinations(range(len(planes)), 3):
        N = np.stack([planes[i][0], planes[j][0], planes[k][0]])
        b = -np.array([planes[i][1], planes[j][1], planes[k][1]])
        if abs(np.linalg.det(N)) < 1e-6:
            continue
        q = np.linalg.solve(N, b)
        if not (np.all(q >= lo) and np.all(q <= hi)):
            continue
        if tree.query(q[None], k=1)[0][0] < 0.10:
            out.append(q)
            labels.append('triple')
    for i, j in itertools.combinations(range(len(planes)), 2):
        L = np.cross(planes[i][0], planes[j][0])
        ln = np.linalg.norm(L)
        if ln < 1e-6:
            continue
        L /= ln
        A = np.stack([planes[i][0], planes[j][0]])
        b = -np.array([planes[i][1], planes[j][1]])
        x0, *_ = np.linalg.lstsq(A, b, rcond=None)
        ts = []
        for ax in range(3):
            if abs(L[ax]) > 1e-6:
                for bb in (lo[ax], hi[ax]):
                    t = (bb - x0[ax]) / L[ax]
                    q = x0 + t * L
                    if np.all(q >= lo - 1e-6) and np.all(q <= hi + 1e-6):
                        ts.append(t)
        if len(ts) < 2:
            continue
        t0, t1 = min(ts), max(ts)
        if t1 - t0 < 0.10:
            continue
        samp = np.stack([x0 + t * L for t in np.linspace(t0, t1, 30)])
        d, _ = tree.query(samp, k=1)
        if np.median(d) < 0.06 and np.mean(d < 0.10) > 0.6:
            for t in (t0, t1):
                out.append(x0 + t * L)
                labels.append('line')
    return (np.array(out) if out else np.zeros((0, 3))), labels


def image_structure(img, min_len=40):
    """Real image line segments and their intersections (no GT).

    Structural anchors on the image side are junctions of long lines: door
    frame x floor, cabinet edge x floor, wall x wall x floor.  Short texture
    lines are dropped, and intersections are deduplicated within 6 px.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    hl = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50,
                         minLineLength=min_len, maxLineGap=6)
    if hl is None:
        return np.zeros((0, 2, 2)), np.zeros((0, 2))
    segs = hl.reshape(-1, 2, 2).astype(float)
    H, W = img.shape[:2]
    # drop border artifacts (the letterbox frame gives strong fake edges)
    legal = []
    for sg in segs:
        p = sg.reshape(-1)
        if p[0] < 6 or p[2] < 6 or p[0] > W - 6 or p[2] > W - 6:
            continue
        if p[1] < 6 or p[3] < 6 or p[1] > H - 6 or p[3] > H - 6:
            continue
        legal.append(sg)
    segs = np.array(legal).reshape(-1, 2, 2)
    lens = np.linalg.norm(segs[:, 0] - segs[:, 1], axis=1) if len(segs) else []
    def kind(sg):
        d = sg[1] - sg[0]
        a = abs(np.degrees(np.arctan2(d[1], d[0]))) % 180
        if a < 20 or a > 160:
            return 'H'
        if 70 < a < 110:
            return 'V'
        return 'O'
    cand = []
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            if max(lens[i], lens[j]) < 35:
                continue
            ki, kj = kind(segs[i]), kind(segs[j])
            if ki == kj and ki != 'O':
                continue                      # parallel-ish, no junction
            q = seg_inter(*segs[i], *segs[j])
            if q is None:
                continue
            if not (0 <= q[0] <= W and 0 <= q[1] <= H):
                continue
            cand.append(q)
    # long-line endpoints are junctions too (door frame meeting the floor)
    for i in range(len(segs)):
        if lens[i] >= 60:
            cand.extend([segs[i][0], segs[i][1]])
    cand.sort(key=lambda q: (abs(q[0] - W / 2) + abs(q[1] - H / 2)))
    pts = []
    for q in cand:
        if all(np.linalg.norm(q - p) > 8 for p in pts):
            pts.append(q)
    pts = pts[:60]
    return segs, (np.array(pts).reshape(-1, 2) if pts else np.zeros((0, 2)))


def seg_inter(p1, p2, p3, p4):
    d1, d2 = p2 - p1, p4 - p3
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
    s = ((p3[0] - p1[0]) * d1[1] - (p3[1] - p1[1]) * d1[0]) / den
    # allow the crossing to lie slightly outside a segment: Hough segments
    # often stop short of the corner they meet at
    if -0.30 <= t <= 1.30 and -0.30 <= s <= 1.30:
        return p1 + t * d1
    return None


# ---------------------------------------------------------------- rendering
AZIMS = (35, 125, 215, 305)


def multiview(cloud, surfaces, title, path, elev=22, edges=None, labels=None):
    fig = plt.figure(figsize=(12, 10))
    for k, az in enumerate(AZIMS):
        ax = fig.add_subplot(2, 2, k + 1, projection='3d')
        ax.scatter(cloud[::6, 0], cloud[::6, 1], cloud[::6, 2], s=1,
                   c='lightgray')
        for P, col in surfaces:
            if len(P):
                ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=5, color=col)
        if edges is not None:
            for a, b, txt in edges:
                ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], 'g-', lw=1)
        if labels is not None:
            for c, txt in labels:
                ax.text(c[0], c[1], c[2], txt, fontsize=7)
        ax.view_init(elev=elev, azim=az)
        ax.set_title(f'azim {az}', fontsize=8)
        ax.set_box_aspect((1, 1, 1))
        ax.tick_params(labelsize=5)
    fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main

def mask_junctions(inst, H, W, dil=9):
    """Structure anchors from the segmentation itself.

    A human anchor is where surfaces meet: cabinet/floor/wall, wall/wall/floor.
    Instead of projecting 3D planes or fitting Hough lines, take the contacts of
    the SAM masks: pairwise contact bands (wall-floor, object-floor) and
    three-mask junctions (wall-wall-floor, cabinet-wall-floor).
    """
    k = np.ones((dil, dil), np.uint8)
    ms = [(i, it['cls'], it['mask'].astype(np.uint8)) for i, it in enumerate(inst)]
    pairs, triples = [], []
    for a in range(len(ms)):
        for b in range(a + 1, len(ms)):
            ia, ca, ma = ms[a]
            ib, cb, mb = ms[b]
            if ca == cb and ca not in ('wall', 'floor'):
                continue
            da = cv2.dilate(ma, k) > 0
            db = cv2.dilate(mb, k) > 0
            band = (da & mb.astype(bool)) | (db & ma.astype(bool))
            if band.sum() < 20:
                continue
            pairs.append(dict(a=ia, b=ib, cls=(ca, cb), band=band))
    for a in range(len(ms)):
        for b in range(a + 1, len(ms)):
            for c in range(b + 1, len(ms)):
                ids = [ms[a][0], ms[b][0], ms[c][0]]
                cls = {ms[a][1], ms[b][1], ms[c][1]}
                if 'floor' not in cls and 'wall' not in cls:
                    continue
                da = cv2.dilate(ms[a][2], k) > 0
                db = cv2.dilate(ms[b][2], k) > 0
                dc = cv2.dilate(ms[c][2], k) > 0
                j = da & db & dc
                if j.sum() < 15:
                    continue
                n, lab, st, cen = cv2.connectedComponentsWithStats(
                    j.astype(np.uint8), 8)
                for q in range(1, n):
                    if st[q, cv2.CC_STAT_AREA] < 12:
                        continue
                    triples.append(dict(ids=ids, cls=tuple(sorted(cls)),
                                        xy=(float(cen[q][0]), float(cen[q][1])),
                                        area=int(st[q, cv2.CC_STAT_AREA])))
    return pairs, triples



def band_vertices(band, eps_frac=0.03):
    """Vertices of a thin contact band: contour corners (bends + endpoints).

    The band is L-shaped along a skirting board, so ordering by principal axis
    mixes the two arms.  Its contour keeps the bend, and approxPolyDP on the
    contour returns the corner where the wall meets the floor at an angle.
    """
    n, lab, st, _ = cv2.connectedComponentsWithStats(band.astype(np.uint8), 8)
    out = []
    for c in range(1, n):
        if st[c, cv2.CC_STAT_AREA] < 25:
            continue
        m = (lab == c).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        peri = cv2.arcLength(cnt, True)
        if peri < 20:
            continue
        ap = cv2.approxPolyDP(cnt, eps_frac * peri, True).reshape(-1, 2)
        out.extend(ap.astype(float))
    if not out:
        return np.zeros((0, 2))
    P = np.array(out)
    keep = []
    for q in P:
        if all(np.linalg.norm(q - r) > 12 for r in keep):
            keep.append(q)
    return np.array(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='idea-stage/pilots/viz_steps')
    ap.add_argument('--only', default='')
    args = ap.parse_args()
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    vocab_by_scene = {
        'mit_76_studyroom': ['trash can', 'plastic bag', 'door', 'whiteboard',
                             'wall', 'floor'],
        'hotel_umd': ['towel', 'ceiling light', 'door', 'wall', 'floor'],
        'brown_cogsci_1': ['chair', 'table', 'wall', 'floor'],
        'brown_cs_2': ['table', 'monitor', 'chair', 'door', 'wall', 'floor'],
        'scene0457_01': ['bed', 'cabinet', 'dresser', 'nightstand', 'wall',
                         'floor'],
    }
    proc = build_model()
    rows = []
    for p in pairs:
        if args.only and args.only not in p['scene']:
            continue
        img, K, cloud, T = load_pair(p)
        H, W = img.shape[:2]
        tag = f"{p['ds']}_{p['scene']}_{p['image'].replace('.png', '')}"
        d = f'{args.out}/{tag}'
        os.makedirs(d, exist_ok=True)
        Image.fromarray(img).save(f'{d}/00_input_image.png')
        vocab = vocab_by_scene.get(p['scene'], ['object', 'furniture',
                                                'wall', 'floor'])
        inst = sam3_instances(proc, img, vocab)
        rng = np.random.default_rng(3)
        cols = rng.integers(50, 240, size=(max(len(inst), 1), 3))
        floor_m = np.zeros((H, W), bool)
        for it in inst:
            if it['cls'] == 'floor':
                floor_m |= it['mask']
        # 01
        vis = img.copy()
        for i, it in enumerate(inst):
            cnts, _ = cv2.findContours(it['mask'].astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, tuple(int(c) for c in cols[i]), 2)
            ys, xs = np.nonzero(it['mask'])
            lab = it['cls'] + ('+' + '+'.join(it['parts']) if it.get('parts') else '')
            cv2.putText(vis, lab, (int(xs.mean()) - 20, int(ys.mean())),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(vis, lab, (int(xs.mean()) - 20, int(ys.mean())),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, tuple(int(c) for c in cols[i]), 1)
        Image.fromarray(vis).save(f'{d}/01_image_instances.png')
        for i, it in enumerate(inst):
            mm = np.zeros((H, W), np.uint8)
            mm[it['mask']] = 255
            cv2.putText(mm, f"{it['cls']} {it['score']:.2f}", (5, 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, 128, 1)
            Image.fromarray(mm).save(
                f'{d}/02_mask_{i:02d}_{it["cls"].replace(" ", "_")}.png')
        # 03 multi-view cloud
        multiview(cloud, [], f'{tag}: point cloud only (4 views)',
                  f'{d}/03_cloud.png')
        # 04 multi-view lifted instances
        P3, names = [], []
        for i, it in enumerate(inst):
            P = lift(it['mask'], cloud, K, T, img.shape)
            if len(P) >= 40:
                P3.append((P, cols[i] / 255.))
                names.append(f"{it['cls']}#{i}")
        multiview(cloud, P3,
                  f'{tag}: lifted 3D instance surfaces (GT-lift, diagnostic; 4 views)',
                  f'{d}/04_cloud_instances.png')
        # structure anchors are needed here too: the figure the user looks at
        # should carry the cabinet/floor/wall contact and the wall-floor bend,
        # not only object-surface points.
        pairs_c, triples_c = mask_junctions(inst, H, W)
        struct_pts = []
        for pc in pairs_c:
            struct_pts += [('B', q) for q in band_vertices(pc['band'])]
        for tc in triples_c:
            struct_pts.append(('J', np.array(tc['xy'])))
        # 05 anchors: structure (B/J) + object floor-contact (C) + surface (V)
        vis = img.copy()
        nv = 0
        contact_count = 0
        for kind, q in struct_pts:
            col = {'B': (255, 0, 255), 'J': (0, 165, 255)}[kind]
            cv2.drawMarker(vis, (int(q[0]), int(q[1])), col,
                           cv2.MARKER_DIAMOND, 12, 2)
            cv2.putText(vis, f'{nv}{kind}', (int(q[0]) + 5, int(q[1]) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2)
            cv2.putText(vis, f'{nv}{kind}', (int(q[0]) + 5, int(q[1]) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
            nv += 1
        for i, it in enumerate(inst):
            if it['cls'] in {'wall', 'floor', 'ceiling'}:
                continue
            col = tuple(int(c) for c in cols[i])
            cpts = floor_contact_points(it['mask'], floor_m)
            pts = [('C', q) for q in cpts]
            pts += [('V', q) for q in contour_vertices(it['mask'])]
            for kind, q in pts:
                cv2.drawMarker(vis, (int(q[0]), int(q[1])), col,
                               cv2.MARKER_CROSS, 12, 2)
                cv2.putText(vis, f'{nv}{kind}', (int(q[0]) + 4, int(q[1]) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2)
                cv2.putText(vis, f'{nv}{kind}', (int(q[0]) + 4, int(q[1]) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
                nv += 1
                contact_count += int(kind == 'C')
        txt = (f'{nv} anchors: {len(struct_pts)} structure B/J, '
               f'{contact_count} floor-contact C, rest V')
        cv2.putText(vis, txt, (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 2)
        cv2.putText(vis, txt, (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1)
        Image.fromarray(vis).save(f'{d}/05_image_vertices.png')
        # 05b structure anchors from mask contacts/junctions (image only)
        vis = img.copy()
        band_pts = []
        for pc in pairs_c:
            vis[pc['band']] = (0.35 * vis[pc['band']] +
                               np.array([255, 255, 255]) * 0.55).astype(np.uint8)
            band_pts.extend(band_vertices(pc['band']))
        nn = 0
        for tc in triples_c:
            x, y = int(tc['xy'][0]), int(tc['xy'][1])
            cv2.circle(vis, (x, y), 7, (255, 0, 255), 2)
            cv2.putText(vis, f"J{nn}", (x + 8, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
            cv2.putText(vis, f"J{nn}", (x + 8, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 0, 255), 1)
            nn += 1
        for k, q in enumerate(band_pts):
            cv2.circle(vis, (int(q[0]), int(q[1])), 5, (255, 0, 255), 2)
            cv2.putText(vis, f'{k}', (int(q[0]) + 6, int(q[1]) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2)
            cv2.putText(vis, f'{k}', (int(q[0]) + 6, int(q[1]) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
        txt = (f'{len(pairs_c)} contacts (white), {len(band_pts)} contact '
               f'vertices (magenta), {len(triples_c)} triple junctions')
        cv2.putText(vis, txt, (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (255, 255, 255), 2)
        cv2.putText(vis, txt, (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (0, 0, 0), 1)
        Image.fromarray(vis).save(f'{d}/05b_structural_anchors.png')
        # 05c: 3D structure anchors alone (4 views)
        S3, slabels = structure_anchors(cloud)
        Ssurf = []
        if len(S3):
            tri = np.array([S3[k] for k in range(len(S3)) if slabels[k] == 'triple']
                           ).reshape(-1, 3)
            lin = np.array([S3[k] for k in range(len(S3)) if slabels[k] == 'line']
                           ).reshape(-1, 3)
            if len(tri):
                Ssurf.append((tri, 'gold'))
            if len(lin):
                Ssurf.append((lin, 'white'))
        multiview(cloud, Ssurf,
                  f'{tag}: 3D structure anchors — plane triples (gold), '
                  f'supported pair-line ends (white); 4 views',
                  f'{d}/05c_cloud_structure.png')
        # 06 multi-view 3D vertices
        pts = []
        for (P, col) in P3:
            pts.append((cloud_vertices(P), col))
        multiview(cloud, pts, f'{tag}: 3D candidate vertices (4 views)',
                  f'{d}/06_cloud_vertices.png')
        # 07 matches
        fig = plt.figure(figsize=(14, 4.2))
        ax0 = fig.add_subplot(1, 3, 1)
        ax1 = fig.add_subplot(1, 3, 2, projection='3d')
        ax2 = fig.add_subplot(1, 3, 3)
        ax0.imshow(vis); ax0.set_title('image anchors (structure)', fontsize=9)
        ax0.axis('off')
        for k, (P, col) in enumerate(P3):
            ax1.scatter(P[:, 0], P[:, 1], P[:, 2], s=5, color=col,
                        label=names[k])
        ax1.legend(fontsize=6); ax1.set_title('3D surfaces', fontsize=9)
        ax1.set_box_aspect((1, 1, 1))
        ax2.set_xlim(0, 1); ax2.set_ylim(0, max(len(P3), 1) + 1)
        for k in range(len(P3)):
            x = 0.5 + 0.25 * np.sin(k * 2.1)
            ax2.plot([0, x], [k + 1, k + 1], 'o-', color=cols[k] / 255.)
            ax2.text(-0.04, k + 1, f'img {k}', fontsize=7, ha='right')
            ax2.text(x + 0.02, k + 1, f'3D {k}', fontsize=7)
        ax2.set_title('lift-based association (diagnostic)', fontsize=9)
        ax2.axis('off')
        plt.tight_layout(); plt.savefig(f'{d}/07_matches.png', dpi=140)
        plt.close(fig)
        # 08 layout graph multi-view
        cen = [P.mean(0) for P, _ in P3]
        edges = []
        for a in range(len(cen)):
            for b in range(a + 1, len(cen)):
                edges.append((cen[a], cen[b], f'{np.linalg.norm(cen[a]-cen[b]):.2f}'))
        multiview(cloud, [(np.array([c]), cols[i] / 255.) for i, c in enumerate(cen)],
                  f'{tag}: layout graph, edges = 3D distance (4 views)',
                  f'{d}/08_layout_graph.png', edges=edges,
                  labels=[(c, f'{i}') for i, c in enumerate(cen)])
        rows.append(dict(tag=tag, n_instances=len(inst),
                         instances=[dict(cls=it['cls'], score=it['score'],
                                         pixels=int(it['mask'].sum()))
                                    for it in inst],
                         n_lifted=len(P3),
                         n_object_anchors=nv, n_contact=contact_count,
                         n_contacts=len(pairs_c), n_junctions=len(triples_c),
                         n_contact_vertices=len(band_pts),
                         n_struct_3d=len(S3),
                         dir=d))
        json.dump(rows[-1], open(f'{d}/summary.json', 'w'), indent=2)
        print(tag, len(inst), 'masks', len(P3), 'lifted', nv, 'obj-anchors',
              len(pairs_c), 'contacts', len(band_pts), 'contact-verts',
              len(triples_c), 'junctions',
              len(S3), '3D-struct', flush=True)
    json.dump(rows, open(f'{args.out}/summary.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
