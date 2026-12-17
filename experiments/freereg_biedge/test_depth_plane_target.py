"""Regression tests for Codex review counterexamples (run with python)."""
import sys, numpy as np
from pathlib import Path
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_biedge.depth_plane_target import (
    select_near_layer_points, fit_ransac_planes, reassign_near_planes_by_depth,
    edge_geometry_valid)
from experiments.freereg_biedge.edge_depth_v2 import (
    _split_path_at_turns, _ordered_paths, corners_from_edges_and_junctions)

def test_line_splitting():
    for slope in [0.0, 0.1, 0.3, 0.7, 1.0]:
        x = np.arange(400); y = np.round(slope * x).astype(int)
        path = np.stack([y, x], 1)
        assert len(_split_path_at_turns(path)) == 1, ('slope', slope)
        assert len(_split_path_at_turns(path[::-1])) == 1, ('rev', slope)
    print('PASS line splitting slopes 0..1 & reversed')

def test_loop_coverage():
    mask = np.zeros((30, 40), bool)
    mask[5, 5:35] = 1; mask[25, 5:35] = 1; mask[5:26, 5] = 1; mask[5:26, 34] = 1
    paths = _ordered_paths(mask)
    cov = np.zeros_like(mask)
    for p in paths:
        for y, x in p: cov[y, x] = True
    assert cov[mask].all() and cov.sum() == mask.sum(), (cov.sum(), mask.sum())
    print('PASS loop coverage 100%')

def test_ambiguous_assignment_respects_tolerance():
    # Planes at z=1.0, 1.02, 2.0. Cores: plane0 x 0..19, plane1 x 20..39,
    # plane2 x 100..119 (all y 0..19). Ambiguous points at x=95, z=1.01 fit
    # planes 0/1 within 3.5cm but are spatially closest to plane2's core (5px
    # away vs >55px). They must NOT be assigned to plane2 (2m residual ~1m).
    ys_c, xs_c, zs_c, cores = [], [], [], []
    blocks = [(1.0, 0, 20), (1.06, 20, 40), (2.0, 100, 120)]
    for pi, (z0, x0, x1) in enumerate(blocks):
        for y in range(20):
            for x in range(x0, x1):
                ys_c.append(y); xs_c.append(x); zs_c.append(z0)
    ys_amb = np.full(5, 10); xs_amb = np.arange(93, 98); zs_amb = np.full(5, 1.03)
    ys_all = np.array(ys_c + list(ys_amb))
    xs_all = np.array(xs_c + list(xs_amb))
    zs_all = np.array(zs_c + list(zs_amb))
    u, v = np.meshgrid(np.arange(200), np.arange(200))
    rays_arr = np.stack([(u - 100) / 500.0, (v - 100) / 500.0, np.ones_like(u)], -1).astype(np.float64)
    P = rays_arr[ys_all, xs_all] * zs_all[:, None]
    planes = []
    off = 0
    for pi, (z0, x0, x1) in enumerate(blocks):
        n = (x1 - x0) * 20
        sel = np.zeros(len(P), bool); sel[off:off + n] = True; off += n
        planes.append(dict(n=np.array([0., 0., 1.]), d=z0, sel=sel, count=n))
    out = reassign_near_planes_by_depth(planes, P, ys_all, xs_all, rays_arr,
                                        depth_tol=0.035, refine_iters=0)
    assert len(out) == 3, len(out)
    for p in out:
        z_pt = zs_all[p['sel']]
        assert np.max(np.abs(p['d'] - z_pt)) <= 0.035 + 1e-6, 'residual violation'
    assert int(out[2]['sel'].sum()) == 20 * 20, 'ambiguous point leaked into 2m plane'
    print('PASS ambiguous assignment tolerance invariant (no incompatible plane)')

def test_weak_planes_not_all_deleted():
    # 7 disjoint planes x 100 points each (well separated in image): must keep
    # all 7 with no global support-fraction cutoff.
    rng = np.random.default_rng(0)
    H = W = 300
    ys_all, xs_all, zs_all, planes = [], [], [], []
    off = 0
    for pi in range(7):
        npts = 100
        y0 = (pi // 4) * 80; x0 = (pi % 4) * 70
        ys_g = y0 + rng.integers(0, 60, npts)
        xs_g = x0 + rng.integers(0, 55, npts)
        z0 = 1.0 + 0.1 * pi
        ys_all.append(ys_g); xs_all.append(xs_g); zs_all.append(np.full(npts, z0))
    ys_all = np.concatenate(ys_all); xs_all = np.concatenate(xs_all)
    zs_all = np.concatenate(zs_all)
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays_arr = np.stack([(u - W / 2) / 500.0, (v - H / 2) / 500.0, np.ones_like(u)], -1).astype(np.float64)
    P = rays_arr[ys_all, xs_all] * zs_all[:, None]
    for pi in range(7):
        sel = np.zeros(len(P), bool); sel[pi * 100:(pi + 1) * 100] = True
        planes.append(dict(n=np.array([0., 0., 1.]), d=1.0 + 0.1 * pi,
                           sel=sel, count=100))
    from experiments.freereg_biedge.depth_plane_target import reject_redundant_near_planes
    kept = reject_redundant_near_planes(planes, ys_all, xs_all, rays_arr, H, W,
                                        min_inliers=40)
    assert len(kept) == 7, len(kept)
    print('PASS 7 small planes retained')

def test_edge_geometry_direction_and_mixed_layer():
    # Oblique edge spanning 1m-2m along near-viewing direction (Codex
    # counterexample): support pixels have continuous depth along projected path
    # -> must pass.  Mixed-layer jump -> must fail.
    K = np.array([[500., 0., 50.], [0., 500., 50.], [0., 0., 1.]])
    H = W = 128
    P0 = np.array([0.20, 0.10, 1.0]); P1 = np.array([0.20, 0.30, 2.0])  # near-ray oblique
    D = np.zeros((H, W), np.float32)
    ys, xs = [], []
    ts = np.linspace(1.0, 2.0, 25)
    for t in ts:
        P = P0 + (t - 1.0) * (P1 - P0)
        u = int(round(500 * P[0] / P[2] + 50)); v = int(round(500 * P[1] / P[2] + 50))
        u = min(max(u, 0), W - 1); v = min(max(v, 0), H - 1)
        if not ys or (v, u) != (ys[-1], xs[-1]):
            ys.append(v); xs.append(u)
        D[v, u] = t
    px = (np.array(ys) * W + np.array(xs)).astype(int)
    e = dict(p0=P0, p1=P1, fit_px_ids=tuple(px))
    assert edge_geometry_valid(e, D, K)
    D[ys[len(ys) // 2], xs[len(xs) // 2]] = 2.6
    assert not edge_geometry_valid(e, D, K)
    print('PASS oblique view-ray edge kept / mixed-layer edge rejected')

def test_bb_rectangle_corners():
    K = np.eye(3)
    D = np.ones((100, 100), np.float32) * 2.0
    edges = []
    # square in plane z=2: p0,p1 3D, u unit, length
    pts = [np.array([-0.2, -0.1, 2.0]), np.array([0.2, -0.1, 2.0]),
           np.array([0.2, 0.1, 2.0]), np.array([-0.2, 0.1, 2.0])]
    for i in range(4):
        p0 = pts[i]; p1 = pts[(i + 1) % 4]
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        edges.append(dict(id=i, type='B', p0=p0, p1=p1, u=u,
                          length=float(np.linalg.norm(p1 - p0)),
                          dihedral=0.0, depth_jump=1.0))
    sk = np.zeros((100, 100), bool)
    corners = corners_from_edges_and_junctions(edges, sk, D, K)
    assert len(corners) == 4, len(corners)
    print('PASS B-B rectangle corners=4')

if __name__ == '__main__':
    test_line_splitting()
    test_loop_coverage()
    test_ambiguous_assignment_respects_tolerance()
    test_weak_planes_not_all_deleted()
    test_edge_geometry_direction_and_mixed_layer()
    test_bb_rectangle_corners()
    print('ALL TESTS PASSED')
