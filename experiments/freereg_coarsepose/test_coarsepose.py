import numpy as np
from experiments.freereg_coarsepose import prep_gpt_prompts as G, image_struct as IS, cloud_struct as CS, run_coarsepose as R_mod


def test_prompt_parser():
    p = G._parse_prompts('```json\n["table", "wall", "chair"]\n```')
    assert p == ['table', 'wall', 'chair']


def test_image_strict_ray_and_classify():
    D = np.full((20, 20), 2.0, np.float32)
    D[5, 5] = 0.0
    valid = D > 0
    K = np.array([[100., 0, 10.], [0, 100., 10.], [0, 0, 1.]])
    p, ui, vi = IS.CU.strict_ray_point(D, valid, K, 5, 5)
    assert p is None
    p, ui, vi = IS.CU.strict_ray_point(D, valid, K, 10, 10)
    assert p is not None and abs(p[2] - 2.0) < 1e-6
    assert IS._classify(0.2, 0.0, False, IS.CFG) == 'B'
    assert IS._classify(0.0, 30.0, True, IS.CFG) == 'C'
    assert IS._classify(0.0, 0.0, True, IS.CFG) == 'P'


def test_target_cloud_plane_intersection_and_edges():
    H, W = 120, 160
    K = np.array([[140., 0, 80.], [0, 140., 60.], [0, 0, 1.]])
    y, x = np.mgrid[0:H, 0:W]
    # foreground square at 1.5m on 2.5m background -> clear depth/normal edges
    D = np.full((H, W), 2.5, np.float32)
    D[30:90, 50:110] = 1.5
    maps = {}
    class A: pass
    assets = dict(Kt=K)
    cloud, info, maps = CS.build_target_cloud(assets, D, dict(plane_stride=8, target_max_points=40, plane_iters=40))
    assert len(cloud['P']) > 0
    assert len(cloud['P']) == len(cloud['U']) == len(cloud['NS'])
    assert np.isfinite(cloud['P']).all()


def test_invert_sim():
    th = np.radians(25.0); c, s = np.cos(th), np.sin(th)
    Rm = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    T = np.eye(4); T[:3, :3] = 1.1 * Rm; T[:3, 3] = np.array([0.3, -0.2, 0.5])
    Ti = R_mod._invert_sim(T)
    assert np.allclose(Ti @ T, np.eye(4), atol=1e-9)
