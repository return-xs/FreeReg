"""Layout graph for the mit_76 pair: two colour bins + the largest planes.

Nodes: bin1, bin2, plane0, plane1, plane2 (3D centroids).
Edges: pairwise 3D distances; the two bins and the wall/floor planes make the
"two bins between walls" layout visible.

Diagnostic: the bin masks are lifted with GT to get 3D points; the graph is a
visualisation of the layout, not an automatic matcher yet.
"""
import json

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from PIL import Image

ROOT = '/home/data/return/paper_exam/datasets'


def load():
    p = json.load(open('idea-stage/pilots/hard7_pairs.json'))[0]
    base = f'{ROOT}/{p["ds"]}/data/{p["scene"]}'
    img = np.array(Image.open(f'{base}/{p["image"]}'))
    K = np.loadtxt(f'{base}/camera-intrinsics.txt')
    cloud = np.load(f'{base}/{p["cloud"]}')
    T = np.array(json.load(open('idea-stage/pilots/hard7_meta.json'))[
        f'{p["ds"]}|{p["scene"]}|{p["image"]}|{p["cloud"]}'], float)
    return img, K, cloud, T


def blue_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, np.array([95, 80, 40]), np.array([135, 255, 255]))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    comps = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 3000]
    return lab, comps


def project(X, K, T):
    Y = X @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    return u, v, z


def main():
    img, K, cloud, T = load()
    H, W = img.shape[:2]
    lab, comps = blue_mask(img)
    Y = cloud @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = np.round(K[0, 0] * Y[:, 0] / z + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Y[:, 1] / z + K[1, 2]).astype(int)
    inb = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    nodes, edges = [], []
    for ci, comp in enumerate(comps):
        cm = lab == comp
        ys, xs = np.nonzero(cm)
        sel = inb & cm[np.clip(v, 0, H - 1), np.clip(u, 0, W - 1)]
        P = Y[sel]
        if len(P) < 100:
            continue
        c3 = P.mean(0)
        nodes.append(dict(name=f'bin{ci+1}', c3=c3,
                          c2=np.array([xs.mean(), ys.mean()]),
                          color=(255, 80, 80), npts=len(P)))
    # largest planes
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(cloud)
    pc = pc.voxel_down_sample(0.02)
    pts = np.asarray(pc.points)
    work = o3d.geometry.PointCloud()
    work.points = o3d.utility.Vector3dVector(pts)
    for pi in range(3):
        if len(work.points) < 200:
            break
        model, inl = work.segment_plane(0.02, 3, 500)
        if len(inl) < 200:
            break
        P = np.asarray(work.points)[inl]
        nodes.append(dict(name=f'plane{pi}', c3=P.mean(0),
                          c2=np.array(project(P.mean(0)[None], K, T)[:2]).ravel(),
                          color=(80, 80, 255), npts=len(P)))
        work = work.select_by_index(inl, invert=True)
    # edges: all pairs, 3D distance
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            d = float(np.linalg.norm(nodes[i]['c3'] - nodes[j]['c3']))
            edges.append((i, j, d))
    # image
    vis = img.copy()
    for ci, comp in enumerate(comps):
        cm = lab == comp
        vis[cm] = (0.6 * vis[cm] + 0.4 * np.array([255, 0, 0])).astype(np.uint8)
    for i, j, d in edges:
        a = tuple(int(x) for x in nodes[i]['c2'])
        b = tuple(int(x) for x in nodes[j]['c2'])
        if 0 <= a[0] < W and 0 <= a[1] < H and 0 <= b[0] < W and 0 <= b[1] < H:
            cv2.line(vis, a, b, (0, 255, 0), 2)
            mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
            cv2.putText(vis, f'{d:.2f}', mid, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0), 1)
    for n in nodes:
        c = tuple(int(x) for x in n['c2'])
        if 0 <= c[0] < W and 0 <= c[1] < H:
            cv2.circle(vis, c, 6, n['color'], -1)
            cv2.putText(vis, n['name'], (c[0] + 8, c[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, n['color'], 2)
    Image.fromarray(vis).save(
        'idea-stage/pilots/primitives_filtered/mit76_layout_graph.png')
    # 3D
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(pts[::4, 0], pts[::4, 1], pts[::4, 2], s=1, c='lightgray')
    for n in nodes:
        ax.scatter(*n['c3'], s=80, c=[np.array(n['color']) / 255.])
        ax.text(*n['c3'], n['name'], fontsize=8)
    for i, j, d in edges:
        a, b = nodes[i]['c3'], nodes[j]['c3']
        ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], 'g-', lw=1)
    ax.set_title('mit_76 layout graph: bin1/bin2 + largest planes')
    ax.set_box_aspect((1, 1, 1))
    plt.tight_layout()
    plt.savefig('idea-stage/pilots/primitives_filtered/mit76_layout_graph_cloud.png',
                dpi=160)
    plt.close(fig)
    json.dump(dict(nodes=[dict(name=n['name'], c3=n['c3'].tolist(),
                               c2=n['c2'].tolist(), npts=n['npts']) for n in nodes],
                   edges=[dict(i=i, j=j, d=d) for i, j, d in edges]),
              open('idea-stage/pilots/mit76_layout_graph.json', 'w'), indent=2)
    print('nodes', [(n['name'], n['npts']) for n in nodes])
    print('edges', len(edges))


if __name__ == '__main__':
    main()
