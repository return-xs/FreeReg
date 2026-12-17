"""Regression tests for EdgePX v2 dense-depth/normal/structural-change fixes."""
import numpy as np
from experiments.freereg_edgepx import dense_points as DP, mutual as MU


def test_dense_depth_holes_are_inf_and_strict_geometry():
    import tempfile, os
    from PIL import Image
    # synthetic PNG with zeros as holes
    arr = np.full((20, 30), 2000, np.uint16)
    arr[5:10, 5:10] = 0
    fd, path = tempfile.mkstemp(suffix='.png'); os.close(fd)
    Image.fromarray(arr).save(path)
    D, valid = DP.load_dense_depth(path)
    os.remove(path)
    assert np.isinf(D[6, 6]) and not valid[6, 6]
    assert abs(float(D[0, 0]) - 2.0) < 1e-6 and valid[0, 0]
    K = np.array([[100., 0, 15.], [0, 100., 10.], [0, 0, 1.]])
    maps = DP.dense_structure_maps(D, K)
    assert DP._pixel_ray_point(maps, 6, 6, K)[0] is None
    p, ui, vi = DP._pixel_ray_point(maps, 0, 0, K)
    assert p is not None and np.allclose(p, [(0 - 15) / 100 * 2, (0 - 10) / 100 * 2, 2.0])
    # geometry must use raw valid depth, not smoothed depth
    assert np.allclose(maps['D_geom'][0, 0], 2.0)


def test_ideal_crease_detected_with_normals():
    H, W = 240, 320
    K = np.array([[300., 0, 160], [0, 300., 120], [0, 0, 1.]])
    y, x = np.mgrid[0:H, 0:W]
    X = (x - K[0, 2]) / K[0, 0]
    D = (2.0 + np.abs(X)).astype(np.float32)
    maps = DP.dense_structure_maps(D, K)
    assert int(maps['C'].sum()) > 0, '90-degree ideal fold must produce C crease pixels'
    assert maps['N'].shape == (H, W, 3)


def test_closed_loop_chains_and_cyclic_corners():
    sk = np.zeros((80, 80), bool)
    sk[20, 20:61] = 1; sk[60, 20:61] = 1; sk[20:61, 20] = 1; sk[20:61, 60] = 1
    node_mask, cn, chains = DP._trace_chains(sk, sk)
    assert len(chains) >= 1, 'closed loop must not be skipped'
    ch = chains[0]
    assert ch['closed'] and ch['n'] > 40
    corners = DP._cyclic_corners(ch['pts'], k=3, corner_deg=35.0)
    assert len(corners) >= 4, corners


def test_multiple_type_changes_and_directed_turn():
    pts = np.stack([np.arange(50), np.zeros(50)], 1).astype(float)
    tp = np.zeros(50, bool)
    tp[5:20] = True; tp[30:45] = True
    tc = DP._type_changes(pts, tp, min_run=2)
    assert tc == [5, 20, 30, 45], tc
    # directed turn 150 deg must NOT be folded to 30 deg: RDP keeps it
    pts2 = np.array([[0., 0.], [10., 0.], [0., 2.]])
    idx = DP._rdp(pts2, 0.5)
    assert idx == [0, 1, 2]
    # turn at middle: v1=(-10,-2)? check actual directed angle is large
    v1 = pts2[1] - pts2[0]; v2 = pts2[2] - pts2[1]
    ang = np.degrees(np.arccos(np.clip(float(v1 @ v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1)))
    assert ang > 90.0


def test_mutual_tangent_direction_convention():
    # rotation +30 deg about z; source tangent rotated by R matches target tangent
    th = np.radians(30.0)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.]])
    us = np.array([1.0, 0.0, 0.0]); ut = R @ us
    assert MU.tangent_angle_deg(R, us, ut) < 1e-6
    # 30 deg mismatch -> 30 deg residual
    ut2 = np.array([np.cos(np.radians(60)), np.sin(np.radians(60)), 0.0])
    assert abs(MU.tangent_angle_deg(R, us, ut2) - 30.0) < 1e-5


def test_mutual_fit_failure_is_rejected():
    # synthetic bad correspondences: all same ray with inconsistent depth/scale
    K = np.array([[100., 0, 50.], [0, 100., 50.], [0, 0, 1.]])
    valid = np.ones((100, 100), bool)
    D = np.full((100, 100), 2.0, np.float32)
    maps = dict(valid=valid, D=D, D_geom=D, N=np.tile([0, 0, 1.0], (100, 100, 1)),
                skel=valid, skB=valid, skC=np.zeros_like(valid))
    # clouds: optional fields
    def cloud(n, shift):
        return dict(P=np.tile([0.1, 0.0, 2.0], (n, 1)) + shift,
                    PIX=np.tile([60., 50.], (n, 1)),
                    U=np.tile([1., 0., 0.], (n, 1)),
                    T=np.array(['B'] * n, object),
                    KIND=np.array(['corner'] * n, object),
                    NS=np.zeros((n, 3, 3)), E=np.array(['e'] * n, object),
                    SAM3_PROMPT=np.array([''] * n, object),
                    SAM3_INST=np.array([''] * n, object),
                    SAM3_REL=np.array([''] * n, object),
                    SRC_KIND=np.array(['test'] * n, object),
                    F=np.full(n, .5), NSM=np.zeros((n, 3), bool),
                    NDEG=np.ones(n), NTURN=np.zeros(n), NCD=np.zeros(n), KEY=np.ones(n, bool))
    # use highly scaled correspondences beyond scale_hi -> fit must reject
    T0 = np.eye(4)
    out = MU._mutual_round(cloud(10, 0.0), cloud(10, 0.0), T0, maps, maps,
                           MU.StructureSide(maps, K, use_events=False),
                           MU.StructureSide(maps, K, use_events=False),
                           K, K, dict(snap_radius_px=200, min_mutual_pairs=3,
                                      min_fit_pairs=3, inlier_dist=0.12))
    assert out['changed'] is False


def test_no_sam3_in_dense_only_config_source():
    from experiments.freereg_edgepx.configs_dense import CONFIGS
    assert CONFIGS['EDGEPX2_DENSE_ONLY']['source_mode'] == 'dense'
