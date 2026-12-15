"""D2-lite: anchor recall under real image evidence (GT only for scoring).

For each hard pair:
  image anchors (no GT): SAM 3 masks -> object floor-contact points (C),
      mask contact-band vertices (B), 3-mask junctions (J);
  3D anchors  (no image): plane triple points (T) and supported pair-line
      ends (L) from the cloud.
GT is used *only* to project the 3D anchors and check whether a real image
anchor lies within 10 px. We then ask the question that matters for the
constellation stage: does one pair offer >=3 matched, non-collinear anchors?

Outputs `idea-stage/pilots/d2_anchor_recall.json` and, per pair,
`primitives_filtered/d2_anchor_<tag>.png`.
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, 'idea-stage/pilots')
import viz_steps as V  # noqa: E402


def anchors_image(inst, H, W):
    pairs_c, triples_c = V.mask_junctions(inst, H, W)
    out = []
    floor_m = np.zeros((H, W), bool)
    for it in inst:
        if it['cls'] == 'floor':
            floor_m |= it['mask']
    for i, it in enumerate(inst):
        if it['cls'] in {'wall', 'floor', 'ceiling'}:
            continue
        for q in V.floor_contact_points(it['mask'], floor_m):
            out.append(dict(x=float(q[0]), y=float(q[1]), type='C', obj=i))
    for pc in pairs_c:
        for q in V.band_vertices(pc['band']):
            out.append(dict(x=float(q[0]), y=float(q[1]), type='B',
                            obj=f"{pc['cls'][0]}-{pc['cls'][1]}"))
    for tc in triples_c:
        out.append(dict(x=tc['xy'][0], y=tc['xy'][1], type='J',
                        obj='-'.join(tc['cls'])))
    return out, pairs_c, triples_c


def main():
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
    proc = V.build_model()
    rows = []
    for p in pairs:
        img, K, cloud, T = V.load_pair(p)
        H, W = img.shape[:2]
        tag = f"{p['ds']}_{p['scene']}_{p['image'].replace('.png', '')}"
        vocab = vocab_by_scene.get(p['scene'], ['object', 'wall', 'floor'])
        inst = V.sam3_instances(proc, img, vocab)
        A, pairs_c, triples_c = anchors_image(inst, H, W)
        S3, slabels = V.structure_anchors(cloud)
        matched = []
        if len(S3) and A:
            u, v, z = V.project(S3, K, T)
            tree = cKDTree(np.array([[a['x'], a['y']] for a in A]))
            for k in range(len(S3)):
                if not (z[k] > 0 and 0 <= u[k] < W and 0 <= v[k] < H):
                    continue
                d, idx = tree.query([u[k], v[k]], k=1)
                matched.append(dict(k=k, label=slabels[k], d=float(d),
                                    hit=bool(d <= 10), a_idx=int(idx)))
                for thr in (20, 30):
                    matched[-1][f'hit{thr}'] = bool(d <= thr)
        # non-collinear set among matched image anchors within 10 px
        pts = np.array([[A[m['a_idx']]['x'], A[m['a_idx']]['y']]
                        for m in matched if m['hit']])
        n_noncol = 0
        if len(pts) >= 3:
            best = 0
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    for k in range(j + 1, len(pts)):
                        ar = abs(np.cross(pts[j] - pts[i], pts[k] - pts[i])) / 2
                        best = max(best, ar)
            n_noncol = 3 if best > 400 else 0
        hit_labels = {m['label'] for m in matched if m['hit']}
        rows.append(dict(tag=tag, n_img=len(A), n_3d=len(S3),
                         n_matched=sum(m['hit'] for m in matched),
                         n_matched20=sum(m.get('hit20', False) for m in matched),
                         n_matched30=sum(m.get('hit30', False) for m in matched),
                         median_d=float(np.median([m['d'] for m in matched]))
                         if matched else None,
                         types={t: sum(a['type'] == t for a in A)
                                for t in ('C', 'B', 'J')},
                         hit_types=sorted(hit_labels),
                         n_noncollinear=n_noncol,
                         best_triangle_area=float(best) if len(pts) >= 3 else 0.0))
        # figure
        vis = img.copy()
        for a in A:
            col = {'C': (0, 255, 255), 'B': (255, 0, 255), 'J': (0, 165, 255)}[a['type']]
            cv2.circle(vis, (int(a['x']), int(a['y'])), 4, col, 1)
        if len(S3):
            u, v, z = V.project(S3, K, T)
            for m in matched:
                if m['hit']:
                    cv2.drawMarker(vis, (int(u[m['k']]), int(v[m['k']])),
                                   (0, 255, 0), cv2.MARKER_TILTED_CROSS, 12, 2)
        txt = (f"{len(A)} image anchors (C/B/J), {len(S3)} 3D anchors, "
               f"{sum(m['hit'] for m in matched)} matched <=10px, "
               f"non-collinear>=3: {bool(n_noncol)}")
        cv2.putText(vis, txt, (8, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 2)
        cv2.putText(vis, txt, (8, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 1)
        os.makedirs('idea-stage/pilots/primitives_filtered', exist_ok=True)
        Image.fromarray(vis).save(
            f'idea-stage/pilots/primitives_filtered/d2_anchor_{tag}.png')
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open('idea-stage/pilots/d2_anchor_recall.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
