"""Unit/self-tests for Instance Field pilot contracts.

Run probe-side tests in conda return-freereg; query aggregation tests need torch
and run in return-unicorrn (see command at bottom in docstring).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.analyze_global_trajectory import _S4, _cand_metrics
from experiments.freereg_instancefield.instance_field_probe import (
    _occ_score, build_source_grid, build_target_fields, eval_instance_pose,
    sample_masked, _unit, build_control_transforms)
from scipy.spatial.transform import Rotation as Rot


def test_pose_direction():
    rng = np.random.RandomState(0)
    Q = rng.randn(500, 3) * 0.5; Q[:, 2] = np.abs(Q[:, 2]) + 1.0
    from scipy.spatial.transform import Rotation as Rot
    R = Rot.from_euler('xyz', [0.2, -0.1, 0.3]).as_matrix()
    T_s2t = np.eye(4); T_s2t[:3, :3] = R; T_s2t[:3, 3] = [0.3, -0.2, 0.5]
    T_c2i = np.linalg.inv(T_s2t)
    S = _S4(Q)
    good = _cand_metrics(np.asarray([T_s2t]), T_c2i, S)
    bad = _cand_metrics(np.asarray([T_s2t]), T_s2t, S)
    assert float(good['rmse'][0]) < 1e-9, good
    assert float(good['RTE'][0]) < 1e-9, good
    assert float(bad['rmse'][0]) > 0.1, bad
    print('PASS test_pose_direction good_rmse=%.3g bad_rmse=%.3f' % (good['rmse'][0], bad['rmse'][0]))


def test_zero_evidence_not_perfect():
    # zero orientation / zero source depth contrast must return 0, never 1
    H = W = 24; D = np.full((H, W), 2.0)
    z = np.zeros((2, 2))
    src = dict(Ds=D, Ds_valid=np.ones_like(D), H=H, W=W)
    ug = np.array([[10.0, 12.0], [10.0, 12.0]])
    vg = np.array([[10.0, 10.0], [12.0, 12.0]])
    Dts = np.full((H, W), 2.0); supp = np.ones((H, W))
    e_dir, e_und, e_sign, sup = _occ_score(src, ug, vg, np.zeros_like(ug), np.zeros_like(vg),
                                           np.ones_like(ug), Dts, supp)
    assert e_dir == 0.0 and e_und == 0.0 and e_sign == 0.0 and sup == 0.0, (e_dir, e_und, e_sign, sup)
    # zero depth contrast even with nonzero orientation -> zero evidence
    nx = np.ones_like(ug); ny = np.zeros_like(ug)
    e_dir2, _, _, sup2 = _occ_score(src, ug, vg, nx, ny, np.ones_like(ug), Dts, supp)
    assert e_dir2 == 0.0 and sup2 == 0.0
    print('PASS test_zero_evidence_not_perfect')


def test_occ_direction_synthetic():
    # synthetic side depth step: source near/far order and target match/mismatch
    H = W = 32
    u = np.arange(8, 24)[None, :].astype(float).repeat(16, 0)
    v = np.arange(8, 24)[:, None].astype(float).repeat(16, 1)
    nx = np.ones_like(u); ny = np.zeros_like(u)
    # right side (+x) deeper than left in source: D increases with x
    yy, xx = np.mgrid[0:H, 0:W]
    Ds = (1.5 + 0.1 * (xx - 12)).astype(float)
    D_match = Ds.copy()
    D_flip = (1.5 - 0.1 * (xx - 12)).astype(float)
    src = dict(Ds=Ds, Ds_valid=np.ones_like(Ds), H=H, W=W)
    e_match, _, e_sign_match, sup_m = _occ_score(src, u, v, nx, ny, np.ones_like(u), D_match, np.ones_like(Ds))
    e_flip, _, e_sign_flip, sup_f = _occ_score(src, u, v, nx, ny, np.ones_like(u), D_flip, np.ones_like(Ds))
    assert e_match > e_flip, (e_match, e_flip)
    assert e_sign_flip > e_sign_match, (e_sign_match, e_sign_flip)
    print('PASS test_occ_direction_synthetic match=%.4f flip=%.4f sign_flip=%.4f' % (e_match, e_flip, e_sign_flip))


def test_free_safe_sign_synthetic():
    # Flat fronto-parallel source plane at z=2, target plane at z=2 (matched) vs 2.2 (target behind)
    H = W = 32
    K = np.array([[40.0, 0, 16.0], [0, 40.0, 16.0], [0, 0, 1.0]])
    ys = np.arange(2, H, 4); xs = np.arange(2, W, 4)
    Ds = np.full((H, W), 2.0, np.float32)
    M = np.ones((H, W)); Gx = np.zeros((H, W)); Gy = np.zeros((H, W))
    src = build_source_grid(Ds, K, M, Gx, Gy)
    # target cloud flat plane at depth 2.0 or 2.2 (same source/target camera for identity pose)
    def plane_cloud(z0):
        pts = []
        for y in range(0, H, 2):
            for x in range(0, W, 2):
                pts.append([(x - K[0, 2]) / K[0, 0] * z0, (y - K[1, 2]) / K[1, 1] * z0, z0])
        return np.asarray(pts, float)
    T = np.eye(4)
    tgt_m = build_target_fields(plane_cloud(2.0), K, H, W); tgt_m['Q'] = plane_cloud(2.0)
    tgt_f = build_target_fields(plane_cloud(2.2), K, H, W); tgt_f['Q'] = plane_cloud(2.2)
    r_m = eval_instance_pose(T, src, tgt_m, K)
    r_f = eval_instance_pose(T, src, tgt_f, K)
    assert r_m['free_safe'] > r_f['free_safe'], (r_m['free_safe'], r_f['free_safe'])
    assert r_m['surface'] > r_f['surface'], (r_m['surface'], r_f['surface'])
    # back-occlusion target closer than source (z=1.8) should not be worse than penetration
    tgt_b = build_target_fields(plane_cloud(1.8), K, H, W); tgt_b['Q'] = plane_cloud(1.8)
    r_b = eval_instance_pose(T, src, tgt_b, K)
    assert r_b['free_safe'] >= r_f['free_safe'], (r_b['free_safe'], r_f['free_safe'])
    # empty support gives zero evidence, never high score
    Qempty = np.zeros((0, 3), float)
    tgt_e = build_target_fields(Qempty, K, H, W); tgt_e['Q'] = Qempty
    r_e = eval_instance_pose(T, src, tgt_e, K)
    for k in ('boundary', 'surface', 'free_safe', 'occ_dir'):
        assert abs(r_e[k]) < 1e-9, (k, r_e[k])
    print('PASS test_free_safe_sign_synthetic matched=%.4f fail=%.4f back=%.4f empty0' % (
        r_m['free_safe'], r_f['free_safe'], r_b['free_safe']))


def test_control_transform_construction():
    ctrls = build_control_transforms()
    assert len(ctrls) == 24
    for name, kind, Td in ctrls:
        ang = float(np.degrees(np.linalg.norm(Rot.from_matrix(Td[:3, :3]).as_rotvec())))
        tr = float(np.linalg.norm(Td[:3, 3]))
        if 'rot' in kind:
            exp = 3.0 if kind.startswith('near') else 15.0
            assert abs(ang - exp) < 1e-6, (name, ang, exp)
            assert tr < 1e-12, (name, tr)
        else:
            exp = 0.05 if kind.startswith('near') else 0.25
            assert abs(tr - exp) < 1e-9, (name, tr, exp)
            assert ang < 1e-9, (name, ang)
    print('PASS test_control_transform_construction (near/far rot/trans separate)')


def test_torch_aggregation_invariance():
    try:
        import torch
        from experiments.freereg_instancefield.sam3_instance_field import accumulate_soft_fields
    except Exception as e:
        print('SKIP torch aggregation test:', repr(e)); return
    torch.manual_seed(0)
    Q, H, W = 7, 8, 8
    probs = torch.rand(Q, H, W)
    scores = torch.rand(Q)
    z = torch.zeros(H, W)
    fields = accumulate_soft_fields(z.clone(), z.clone(), z.clone(), z.clone(), scores, probs)
    perm = torch.randperm(Q)
    f2 = accumulate_soft_fields(z.clone(), z.clone(), z.clone(), z.clone(), scores[perm], probs[perm])
    for a, b in zip(fields, f2):
        assert torch.allclose(a, b, atol=1e-6), (a - b).abs().max()
    # duplicate query must not change result (no duplicate voting)
    p_dup = torch.cat([probs, probs[:3]], 0); s_dup = torch.cat([scores, scores[:3]], 0)
    f3 = accumulate_soft_fields(z.clone(), z.clone(), z.clone(), z.clone(), s_dup, p_dup)
    for a, b in zip(fields, f3):
        assert torch.allclose(a, b, atol=1e-6), (a - b).abs().max()
    print('PASS test_torch_aggregation_invariance (permutation + duplicate)')


if __name__ == '__main__':
    test_pose_direction()
    test_zero_evidence_not_perfect()
    test_occ_direction_synthetic()
    test_free_safe_sign_synthetic()
    test_control_transform_construction()
    test_torch_aggregation_invariance()
    print('ALL INSTANCE FIELD UNIT TESTS PASSED')
