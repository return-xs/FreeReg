"""The point cloud's OWN image plane (no GT pose).

A scene cloud has no capture image, so "its own image plane" must be a virtual
view derived from the cloud itself:

  gravity      = floor plane (RANSAC on the cloud's own points)
  long axis    = principal horizontal axis of the floor-projected points
  camera       = eye height 1.5 m above the floor, at one end of the long axis,
                 looking along it
  K            = the same pinhole as the RGB camera (640x480, f=570) so the
                 two image planes are comparable

From this view we render a z-buffer depth map and run the SAME structural-edge
operators as on the RGB side (25-px normal map, 25-px side-plane angle, plane
labelling on the rendered depth).
"""
import sys

import cv2
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')

from experiments.freereg_elemgraph.detect_elements import floor_plane  # noqa: E402


def look_at(eye, target, up):
    z = target - eye
    z = z / (np.linalg.norm(z) + 1e-9)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(np.array([1.0, 0, 0]), z)
    x = x / (np.linalg.norm(x) + 1e-9)
    y = np.cross(z, x)
    # camera y must point DOWN (image v grows downward); flipping x and y keeps
    # the determinant at +1
    if y @ up > 0:
        x, y = -x, -y
    R = np.stack([x, y, z])          # world -> camera
    t = -R @ eye
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T


def room_view(cloud, dist=4.0, eye_h=1.5):
    """Camera pose for the cloud's own room view (no GT pose involved).

    gravity = the cloud's own floor RANSAC normal, view axis = the long
    horizontal axis of the floor-projected points, eye at `eye_h` above the
    floor, `dist` metres back along the axis from the room centre.

    Sign bookkeeping: `floor_plane` returns nf with nf.x = df, and the room can
    lie on either side, so the height of a point is (up.x - d_floor) where
    up = +/-nf and d_floor = +/-df are flipped together.  Getting this wrong
    (the earlier version used +/-df without flipping) put the eye 2*df away
    from the room, which threw every point 60 deg below the optical axis.
    """
    nf, df, _ = floor_plane(cloud)
    nf = nf / (np.linalg.norm(nf) + 1e-9)
    up, d_floor = nf, float(df)
    if up @ (cloud.mean(0) - up * d_floor) < 0:
        up, d_floor = -nf, -float(df)
    e1 = np.cross(up, np.array([1.0, 0, 0]))
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(up, np.array([0, 1.0, 0]))
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    xy = np.stack([cloud @ e1, cloud @ e2], 1)    # e1, e2 are perpendicular to up
    c = xy.mean(0)
    _, _, vt = np.linalg.svd(xy - c, full_matrices=False)
    ax = vt[0][0] * e1 + vt[0][1] * e2
    target = c[0] * e1 + c[1] * e2 + up * (d_floor + eye_h)
    eye = target - ax * dist
    return look_at(eye, target, up)


def canonical_view(cloud, K=None, eye_h=1.5, margin=0.8):
    H, W = 480, 640
    if K is None:
        K = np.array([[570.34, 0, W / 2], [0, 570.34, H / 2], [0, 0, 1]])
    nf, df, _ = floor_plane(cloud)
    up = nf / (np.linalg.norm(nf) + 1e-9)
    # orient 'up' away from the floor (points are above it)
    if up @ (cloud.mean(0) - up * df) < 0:
        up = -up
    e1 = np.cross(up, np.array([1.0, 0, 0]))
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(up, np.array([0, 1.0, 0]))
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    P = cloud - np.outer(cloud @ up - df, up)     # project to the floor plane
    xy = np.stack([P @ e1, P @ e2], 1)
    c = xy.mean(0)
    C = xy - c
    _, _, vt = np.linalg.svd(C, full_matrices=False)
    d = vt[0]                                     # long axis in the floor plane
    ax = d[0] * e1 + d[1] * e2
    ext = float(np.percentile(np.abs((xy - c) @ d), 95))
    c2 = c[0] * e1 + c[1] * e2          # a point on the floor plane
    target = c2 + up * eye_h
    eye = target - ax * (ext + margin)
    T = look_at(eye, target, up)
    return T, K


def render_depth(cloud, T, K, H=480, W=640, splat=1):
    Y = cloud @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.round(u[ok]).astype(int); vi = np.round(v[ok]).astype(int)
    d = np.full((H, W), np.inf, np.float32)
    offs = range(-splat, splat + 1)
    for du in offs:
        for dv in offs:
            uu = np.clip(ui + du, 0, W - 1); vv = np.clip(vi + dv, 0, H - 1)
            np.minimum.at(d, (vv, uu), z[ok])
    d[~np.isfinite(d)] = 0.0
    return d


def densify(d, max_hole=9):
    """Fill the holes of a sparse splat render (the cloud is ~14k points, so a
    640x480 z-buffer covers at most a few percent of the pixels)."""
    if (d > 0).mean() > 0.8:
        return d
    miss = (d <= 0).astype(np.uint8) * 255
    dd = np.where(d > 0, d, 0).astype(np.float32)
    # only inpaint small holes; large empty regions stay empty
    filled = cv2.inpaint(dd, miss, 5, cv2.INPAINT_NS)
    small = cv2.morphologyEx(miss, cv2.MORPH_OPEN, np.ones((max_hole, max_hole), np.uint8))
    out = np.where(small > 0, 0.0, filled).astype(np.float32)
    return out


def cloud_view_maps(cloud, K=None, f=300.0, dist=4.0, eye_h=1.5):
    """Depth / normal / 25-px side-plane maps of the cloud in its OWN view."""
    import proto_planes as PP
    from experiments.freereg_multiedge.creases import coarse_candidates, _normals_moments
    H, W = 480, 640
    if K is None:
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    T = room_view(cloud, dist=dist, eye_h=eye_h)
    nf, df, _ = floor_plane(cloud)
    up = nf / (np.linalg.norm(nf) + 1e-9)
    if up @ (cloud.mean(0) - up * df) < 0:
        up = -up
    d = densify(render_depth(cloud, T, K, H, W, splat=3))
    v = (d > 0).astype(np.float32)
    X = np.stack([(np.arange(W)[None] - K[0, 2]) / K[0, 0] * d,
                  (np.arange(H)[:, None] - K[1, 2]) / K[1, 1] * d, d], -1).astype(np.float32)
    N, ev, cnt = _normals_moments(X, v, 25)
    planarity = np.sqrt(np.maximum(ev[..., 0], 0))
    _, side, _, flat = coarse_candidates(d, K, win=25, step=10, ang_deg=10.0,
                                         max_dz=0.15, planarity_max=0.03)
    return dict(T=T, K=K, depth=d, normals=N, planarity=planarity, side=side,
                valid=v > 0, up=up)
