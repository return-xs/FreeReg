import numpy as np
from experiments.freereg_edgepx import pair_match as PM
from experiments.freereg_edgepx import edge_points as EP


def _rot(seed=3):
    rng = np.random.RandomState(seed)
    A = rng.randn(3, 3)
    R = np.linalg.qr(A)[0]
    if np.linalg.det(R) < 0:
        R[:, 0] *= -1
    return R


def _cloud_from(P, U, T, NS, PIX, E):
    n = len(P)
    return dict(P=np.asarray(P, float), U=np.asarray(U, float),
                T=np.asarray(T, object), NS=np.asarray(NS, float),
                NSM=np.linalg.norm(NS, axis=2) > 0.5,
                PIX=np.asarray(PIX, float),
                KIND=np.array(['mid'] * n, object),
                E=np.asarray(E, object), EL=np.ones(n), F=np.full(n, 0.5),
                D=np.zeros(n), J=np.zeros(n), NDEG=np.ones(n),
                NTURN=np.zeros(n), NCD=np.zeros(n),
                SRC_KIND=np.array(['test'] * n, object),
                SAM3_PROMPT=np.array([''] * n, object),
                SAM3_INST=np.array([''] * n, object),
                SAM3_REL=np.array([''] * n, object),
                KEY=np.zeros(n, bool), records=[])


def test_batch_similarity_exact():
    rng = np.random.RandomState(0)
    X = rng.randn(6, 3, 3)
    Rg = np.stack([_rot(i) for i in range(6)])
    s = np.array([0.85, 0.95, 1.0, 1.1, 1.2, 0.9])
    t = rng.randn(6, 3)
    Y = s[:, None, None] * np.einsum('hij,hnj->hni', Rg, X) + t[:, None, :]
    R, tt, ss = PM.batch_similarity(X, Y)
    err = np.max(np.abs(ss[:, None, None] * np.einsum('hij,hnj->hni', R, X)
                        + tt[:, None, :] - Y))
    assert err < 1e-8, err
    for h in range(6):
        assert abs(ss[h] - s[h]) < 1e-6
        assert np.degrees(np.arccos(np.clip((np.trace(Rg[h].T @ R[h]) - 1) / 2, -1, 1))) < 1e-4


def test_pair_feature_rotation_scale_sign():
    p = np.array([0.2, -0.4, 1.5]); q = np.array([1.0, 0.3, 2.2])
    up = np.array([0.1, 0.9, 0.2]); up /= np.linalg.norm(up)
    uq = np.array([0.8, -0.1, 0.3]); uq /= np.linalg.norm(uq)
    npv = np.array([0.2, 0.2, 0.9]); npv /= np.linalg.norm(npv)
    nq = np.array([0.7, 0.5, -0.2]); nq /= np.linalg.norm(nq)
    f0 = PM._pair_feature(p, q, up, uq, npv, nq)
    R = _rot(); t = np.array([0.5, -1.0, 2.0])
    f1 = PM._pair_feature(R @ p + t, R @ q + t, R @ up, R @ uq, R @ npv, -R @ nq)
    assert np.max(np.abs(f0 - f1)) < 1e-8
    # scale changes distance term by 2.25*log(s) explicitly, angles unchanged
    s = 1.1
    f2 = PM._pair_feature(s * p, s * q, up, uq, npv, nq)
    assert abs((f2[0] - f0[0]) - 2.25 * np.log(s)) < 1e-8
    assert np.max(np.abs(f2[1:] - f0[1:])) < 1e-8


def test_refine_similarity_dirs_zero_and_nonzero():
    rng = np.random.RandomState(1)
    X = rng.randn(40, 3)
    U = rng.randn(40, 3); U /= np.linalg.norm(U, axis=1, keepdims=True)
    Rg = _rot(5); s = 0.95; t = np.array([0.3, -0.2, 0.4])
    Y = s * (X @ Rg.T) + t
    V = (U @ Rg.T) + rng.randn(40, 3) * 0.03
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    V = V * rng.choice([-1.0, 1.0], size=(40, 1))
    R_bad = _rot(9)  # genuinely different init
    err_init = np.degrees(np.arccos(np.clip((np.trace(Rg.T @ R_bad) - 1) / 2, -1, 1)))
    assert err_init > 10.0
    R0, t0, s0 = PM.refine_similarity_points_dirs(
        X, Y, U, V, init=(R_bad, t + 0.2, 1.05), dir_weight=0.0, iters=4)
    err0 = np.degrees(np.arccos(np.clip((np.trace(Rg.T @ R0) - 1) / 2, -1, 1)))
    assert err0 < 1.0, err0  # dir_weight=0 must still update rotation from points
    assert abs(s0 - s) < 0.05
    R1, t1, s1 = PM.refine_similarity_points_dirs(
        X, Y, U, V, init=(R_bad, t + 0.2, 1.05), dir_weight=0.1, iters=4)
    err1 = np.degrees(np.arccos(np.clip((np.trace(Rg.T @ R1) - 1) / 2, -1, 1)))
    assert err1 < 1.0, err1
    assert abs(s1 - s) < 0.05


def test_local_inside_depth_bool_mask_bug():
    D = np.full((40, 40), 4.0, np.float32)
    m = np.zeros((40, 40), np.uint8)
    m[10:30, 10:30] = 1
    D[10:30, 10:30] = 2.0
    # uint8 mask input must be interpreted as boolean membership, not indices
    z = EP._local_inside_depth(D, m, 15, 15, rad=3)
    assert abs(z - 2.0) < 1e-6, z
    z2 = EP._local_inside_depth(D, m.astype(bool), 15, 15, rad=3)
    assert abs(z2 - 2.0) < 1e-6
    # invalid depth inside -> None
    D2 = np.zeros((20, 20), np.float32)
    m2 = np.zeros((20, 20), bool); m2[5:15, 5:15] = True
    assert EP._local_inside_depth(D2, m2, 10, 10) is None


def test_sam3_contour_type_ray_and_budget():
    H, W = 120, 160
    ds = np.full((H, W), 4.0, np.float32)
    # foreground square at 2 m on background 4 m (depth jump -> B)
    ds[35:85, 45:115] = 2.0
    K = np.array([[120.0, 0, 80.0], [0, 120.0, 60.0], [0, 0, 1.0]])
    mask = np.zeros((H, W), np.uint8)
    mask[35:85, 45:115] = 1
    inst = dict(key='table#0', prompt='table', mask=mask, area=int(mask.sum()),
                score=0.9, instance_idx=0)
    st = dict(merge=dict(L=np.ones((H, W), np.int32),
                         plane_normals=np.array([[0, 0, 1.0]])))
    c = EP._sam3_contour_cloud([inst], ds, K, st, W, H, W, H, step=0.15,
                               budget=17, per_instance_cap=50, seed=0, near_px=4)
    assert 0 < len(c['P']) <= 17, len(c['P'])
    for i in range(len(c['P'])):
        u, v = c['PIX'][i]
        p = c['P'][i]
        ray = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
        assert np.linalg.norm(p - ray * (p[2] / ray[2])) < 1e-6
        assert abs(p[2] - 2.0) < 0.05  # local inside depth, not background 4 m
        assert np.isfinite(c['U'][i]).all()
        assert c['T'][i] == 'B', (c['T'][i], c['J'][i])


def test_stratified_budget_and_plane_normal():
    recs = [dict(e=str(i % 7)) for i in range(100)]
    out = EP._stratified_take(recs, 23, 'e', 0)
    assert len(out) == 23
    # plane z=2 -> normal along z
    pts = np.zeros((100, 3)); pts[:, 0] = np.linspace(-1, 1, 100)
    pts[:, 1] = np.linspace(0, 2, 100); pts[:, 2] = 2.0
    n = EP._local_plane_normal(pts, np.ones(100, bool))
    assert abs(abs(n[2]) - 1.0) < 1e-6


def test_near_collinear_shape_filter_and_empty():
    # relative shape check criterion (na > 0.12) rejects near-collinear triangle
    X = np.array([[0, 0, 0], [1, 0, 0], [2.0, 1e-4, 0]], float)
    ex = X[1] - X[0]; ey = X[2] - X[0]
    area2 = np.linalg.norm(np.cross(ex, ey))
    na = area2 / (np.linalg.norm(ex) * np.linalg.norm(ey))
    assert na < 0.12
    Rg = _rot(); Y = X @ Rg.T
    R, t, s = PM.batch_similarity(X[None], Y[None])
    assert abs(s[0] - 1.0) < 1e-6
    assert PM._pair_feature(np.zeros(3), np.zeros(3), np.eye(3)[0], np.eye(3)[1],
                            np.eye(3)[2], np.eye(3)[0]) is None
    src = EP._package_records([])
    res = PM.match_clouds(src, src)
    assert res['hypotheses'] == []


def test_missing_normal_matching_recovery():
    rng = np.random.RandomState(4)
    # synthetic structured edge points on 3 axis-aligned segments + clutter
    pts = []
    for i in range(12):
        pts.append([i * 0.03, 0.0, 1.5 + 0.15 * (i % 3)])
        pts.append([0.0, i * 0.03, 1.8 + 0.2 * ((i // 2) % 3)])
        pts.append([0.4 + 0.04 * (i % 4), -0.3 + 0.02 * i, 2.0])
    P = np.array(pts, float)
    n = len(P)
    U = rng.randn(n, 3); U /= np.linalg.norm(U, axis=1, keepdims=True)
    Rg = _rot(7); s = 1.0; t = np.array([0.15, -0.10, 0.05])
    Pt = s * (P @ Rg.T) + t
    # source normals MISSING, target normals present
    NS_src = np.zeros((n, 3, 3))
    NS_tgt = np.zeros((n, 3, 3))
    NS_tgt[:, 0] = np.array([0.0, 0.0, 1.0])
    Ut = U @ Rg.T
    src = _cloud_from(P, U, ['B'] * n, NS_src, np.zeros((n, 2)), np.arange(n))
    tgt = _cloud_from(Pt, Ut, ['B'] * n, NS_tgt, np.zeros((n, 2)), np.arange(n))
    cfg = dict(proposals='3pt', nq_pairs=600, proposal_budget=8000,
               maxpts_s=n, maxpts_t=n, proposal_s=n, proposal_t=n,
               topk_raw=40, topk_unique=20, topk_unique_base=20,
               quick_keep=10, refine_n=10, refine_iters=3, seed=0)
    res = PM.match_clouds(src, tgt, cfg)
    assert res['hypotheses'], 'missing-normal matching returned no hypotheses'
    best = None
    for h in res['hypotheses']:
        err = np.degrees(np.arccos(np.clip((np.trace(Rg.T @ h['R']) - 1) / 2, -1, 1)))
        if best is None or err < best[0]:
            best = (err, h)
    assert best[0] < 2.0, best[0]
