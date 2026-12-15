"""Evaluate the cloud-side annotation (mit76_cloud3d_annotation.json) against the
E13 detector on a clean render at the GT camera.

The annotator exports 3D keypoints (actual cloud vertices) + edges + camera K/T.
They are projected with K/T to the 640x480 GT view, the cloud is rendered at that
same pose, and the detector is scored with the image-side protocol:
  point: one-to-one within 12 px; edge: 25 samples, >=70% within 4 px.
Run after exporting from e13_annotate_cloud.ipynb / annotate_mit76_cloud3d.html.
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_sparse_match.e13_elements as E  # noqa: E402
from cn_crossmodal_pilot import render_depth  # noqa: E402

ANN = 'mit76_cloud3d_annotation.json'


def main():
    if not os.path.exists(ANN):
        print(f'{ANN} not found: export it from e13_annotate_cloud.ipynb '
              '(or annotate_mit76_cloud3d.html) first.')
        return
    a = json.load(open(ANN))
    d = np.load('idea-stage/pilots/e5v4/0.npz', allow_pickle=True)
    cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = d['image'].shape[:2]
    if 'camera' in a:
        K = np.array(a['camera']['K'], float)
        T = np.array(a['camera']['T'], float)
    else:                                  # annotate_mit76_cloud3d.html exports no camera
        K, T = d['K'], d['T']
    R, t = T[:3, :3], T[:3, 3]

    raw = a['cloud3d']['points']
    pts3 = np.array([(p if isinstance(p, (list, tuple)) else [p['x'], p['y'], p['z']])
                     for p in raw], float)
    edges3 = a['cloud3d']['edges']
    Y = pts3 @ R.T + t
    P = np.stack([K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2],
                  K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]], 1)

    # clean render at the same camera
    zb = render_depth(cloud, K, T, H, W, splat=3)
    m = np.isnan(zb).astype(np.uint8)
    zf = zb.copy(); zf[np.isnan(zf)] = np.nanmedian(zb)
    zf = cv2.inpaint(zf.astype(np.float32), m, 3, cv2.INPAINT_TELEA)
    zf = cv2.GaussianBlur(zf, (5, 5), 0)
    gray = cv2.normalize(zf, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite('idea-stage/figures/e13_cloud_render_gt.png', gray)

    segs = E.lsd_segments(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), 'image')
    merged = E.merge_segments(segs)
    nodes, graph_edges = E.build_graph(merged)
    # match the annotated 2D points to detected nodes
    ann_pts = [dict(x=float(p[0]), y=float(p[1])) for p in P]
    match, dist = E.match_points(nodes, ann_pts)
    cov = [E.edge_covered(P[u], P[v], merged) for u, v in edges3]

    out = dict(n_points=len(P), matched_points=len(match), point_recall=round(len(match) / max(len(P), 1), 3),
               point_dist=[round(float(v), 1) for v in dist],
               n_edges=len(edges3), covered_edges=int(np.sum(cov)),
               edge_recall=round(float(np.mean(cov)) if cov else 0.0, 3),
               n_segments=len(merged), n_nodes=len(nodes))
    print(json.dumps(out, indent=1))
    json.dump(out, open('experiments/freereg_sparse_match/e13_cloud_eval.json', 'w'), indent=2)

    # overlay
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(gray, cmap='gray'); ax.axis('off')
    for s in merged:
        ax.plot([s[0], s[2]], [s[1], s[3]], '-', color='#94a3b8', lw=0.7, alpha=0.6)
    for k, (u, v) in enumerate(edges3):
        ax.plot([P[u, 0], P[v, 0]], [P[u, 1], P[v, 1]], '-',
                color='#22c55e' if cov[k] else '#ef4444', lw=1.8)
    for i, p in enumerate(P):
        ax.plot(p[0], p[1], 'o', ms=6, mfc='#22c55e' if i in match else '#ef4444', mec='white')
        ax.text(p[0] + 5, p[1] - 5, str(i), color='yellow', fontsize=8)
    ax.set_title(f'cloud side: points {len(match)}/{len(P)}, edges {int(np.sum(cov))}/{len(edges3)}')
    plt.tight_layout(); plt.savefig('idea-stage/figures/e13_cloud_overlay_gt.png', dpi=150,
                                    bbox_inches='tight')
    print('saved idea-stage/figures/e13_cloud_overlay_gt.png')


if __name__ == '__main__':
    main()
