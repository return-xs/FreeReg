"""E14 element nodes: one node per structural element, in both modalities.

Element codes (mapping table lives in idea-stage/IDEA_REPORT_20261210_e14.md):
  LB  left bin top      image [0,1,2,3]   cloud [4,5,6,7]
  RB  right bin top     image [10,11,12,13] cloud [9,10,11,14]
  LW  left bin BASE on the floor  image [4,5,6] cloud [1,2,3,15]
  RW  right bin BASE on the floor image [7,8,9] cloud [8,12,13]
      (these were mislabelled "whiteboards" until 2026-12-11: the crops show
       they are the two bins' footprints where the body meets the carpet;
       |n.UP| = 0.985/0.987 -> horizontal, h = -1.45/-1.42, i.e. 0.72 m below
       the bin tops.  top-base pairs are vertical prisms with a 4-5 cm
       horizontal offset.)
  WC  wall corner       image [16]        cloud [0]

A node is ONE structural landmark: its centroid is a point correspondence that
does not require matching any interior detail (the can-rim-as-one-point rule).
"""
import json

import numpy as np

UP = np.array([0.05, 0.87, 0.5]); UP = -UP / np.linalg.norm(UP)  # room up (floor RANSAC normal points down)

ELEMENTS = {
    'LB': dict(type='quad', img=[0, 1, 2, 3], cld=[4, 5, 6, 7]),
    'RB': dict(type='quad', img=[10, 11, 12, 13], cld=[9, 10, 11, 14]),
    'LW': dict(type='quad', img=[4, 5, 6], cld=[1, 2, 3, 15]),
    'RW': dict(type='quad', img=[7, 8, 9], cld=[8, 12, 13, 16]),
    'WC': dict(type='corner', img=[16], cld=[0]),
}


def load_pair(pi=0):
    d = np.load(f'idea-stage/pilots/e5v3/{pi}.npz', allow_pickle=True)
    return d['image'], d['cloud'], d['K'], d['T']


def ann_image():
    a = json.load(open('idea-stage/pilots/mit76_annotation.json'))['image']
    return np.array([[p['x'], p['y']] for p in a['points']], float)


def ann_cloud():
    a = json.load(open('idea-stage/pilots/mit76_cloud3d_annotation.json'))['cloud3d']
    return np.array(a['points'], float)


def quad_from_points(P):
    """3 or 4 ordered points -> (centroid, normal, e1, e2, w, h, 4 corners).
    For 3 points the 4th corner is the parallelogram completion; this is the
    only assumption used, and it is checked by the plane residual."""
    P = np.asarray(P, float)
    if len(P) == 3:
        # The three annotated corners come in arbitrary order.  The common corner
        # of the completed parallelogram must be the vertex whose interior angle
        # is closest to 90 deg (the rectangle's right angle) -- NOT always P[0]:
        # RW's interior angles are 54.5/94.1/31.4 deg, so P[0] is wrong and the
        # completed corner and the centroid were both displaced (Codex review).
        best = None
        for k in range(3):
            v1, v2 = P[(k + 1) % 3] - P[k], P[(k + 2) % 3] - P[k]
            c = abs(float(v1 @ v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-12))
            if best is None or c < best[0]:
                best = (c, k)
        k = best[1]
        e1, e2 = P[(k + 1) % 3] - P[k], P[(k + 2) % 3] - P[k]
        P4 = np.array([P[k], P[k] + e1, P[k] + e1 + e2, P[k] + e2])
    else:
        e1, e2 = P[1] - P[0], P[3] - P[0]
        P4 = P
    n = np.cross(e1, e2)
    n = n / max(np.linalg.norm(n), 1e-9)
    w, h = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    # aspect must not depend on which side is called w: use min/max, since the
    # annotation's cyclic start/direction differ between the two canvases
    aspect = min(w, h) / max(max(w, h), 1e-9)
    c = P4.mean(0)
    return c, n, e1 / max(w, 1e-9), e2 / max(h, 1e-9), w, h, P4, aspect


def cloud_nodes():
    A = ann_cloud()
    out = {}
    for code, e in ELEMENTS.items():
        P = A[e['cld']]
        if e['type'] == 'quad':
            c, n, e1, e2, w, h, P4, asp = quad_from_points(P)
            out[code] = dict(type='quad', c=c, n=n, e1=e1, e2=e2, w=w, h=h,
                             aspect=asp, corners=P4,
                             gravity=abs(float(n @ UP)))
        else:
            out[code] = dict(type='corner', c=P.mean(0), n=None, w=None, h=None,
                             aspect=None, corners=P, gravity=None)
    return out


def image_nodes(P2, depth, K, mode='render'):
    """Lift the annotated image element corners to the camera frame.

    mode='render': z from the rendered cloud depth at that pixel (metric)
    mode='da3'   : z from the monocular depth, so every node is scaled by an
                   unknown global s and the pose stage must estimate it
    """
    out = {}
    H, W = depth.shape
    for code, e in ELEMENTS.items():
        ids = e['img']
        uv = P2[ids]
        z = np.array([depth[int(np.clip(round(v), 0, H - 1)), int(np.clip(round(u), 0, W - 1))]
                      for u, v in uv], float)
        Xc = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * z,
                       (uv[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)
        if e['type'] == 'quad':
            c, n, e1, e2, w, h, P4, asp = quad_from_points(Xc)
            out[code] = dict(type='quad', c=c, n=n, e1=e1, e2=e2, w=w, h=h,
                             aspect=asp, corners=P4, uv=uv)
        else:
            out[code] = dict(type='corner', c=Xc.mean(0), n=None, w=None, h=None,
                             aspect=None, corners=Xc, uv=uv)
    return out


def relation_matrix(nodes, codes):
    """Pairwise relation descriptors that are invariant to rigid motion and to
    a global scale: angle between normals and log distance ratio.

    Distances are normalised by the median pairwise distance, so the matrix is
    comparable between the metric cloud and a scaled image lift.
    """
    C = np.array([nodes[c]['c'] for c in codes])
    D = np.linalg.norm(C[:, None] - C[None], axis=2)
    med = np.median(D[np.triu_indices(len(codes), 1)]) if len(codes) > 1 else 1.0
    R = np.zeros((len(codes), len(codes), 2))
    for i in range(len(codes)):
        for j in range(len(codes)):
            ni, nj = nodes[codes[i]]['n'], nodes[codes[j]]['n']
            R[i, j, 0] = 0.0 if (ni is None or nj is None) else abs(float(ni @ nj))
            R[i, j, 1] = float(np.log(D[i, j] / med + 1e-9)) if i != j else 0.0
    return R
