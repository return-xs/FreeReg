"""Freereg-scalehyp 选择器的单元测试（无 GPU、无真值数据）。"""
import unittest

import numpy as np

from .exsim3_lite import (coarse_scale, reprojection_inliers, select_candidates,
                          MIN_EDGES)


def _synthetic(n=80, s=0.9, noise=0.01, outliers=0.3, seed=0):
    rng = np.random.RandomState(seed)
    # 源相机坐标下的真实三维点，目标点 = s R q + t
    q = rng.uniform(-2, 2, size=(n, 3))
    q[:, 2] = rng.uniform(1.0, 5.0, size=n)
    ang = 0.3
    R = np.array([[np.cos(ang), -np.sin(ang), 0],
                  [np.sin(ang), np.cos(ang), 0],
                  [0, 0, 1]])
    t = np.array([0.3, -0.2, 0.5])
    p = s * q @ R.T + t
    # 模拟单目深度：q 被逐点尺度扰动；目标点不变
    q_obs = q * (1.0 + noise * rng.randn(n))[:, None]
    if outliers:
        m = int(outliers * n)
        idx = rng.choice(n, m, replace=False)
        p[idx] = rng.uniform(-2, 2, size=(m, 3))
    edges = np.stack([np.arange(n), np.arange(n)], 1)
    K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
    uv = np.stack([500 * q[:, 0] / q[:, 2] + 320,
                   500 * q[:, 1] / q[:, 2] + 240], 1)
    return q_obs, p, edges, uv, K, R, t, s


class TestScaleHypothesis(unittest.TestCase):
    def test_coarse_scale_recovers_known_scale(self):
        q, p, edges, _, _, _, _, s = _synthetic(s=0.8, outliers=0.1, seed=1)
        n = len(edges)
        dq = np.linalg.norm(q[:, None] - q[None], axis=-1)
        dp = np.linalg.norm(p[:, None] - p[None], axis=-1)
        valid = (dq > 1e-9) & (dp > 1e-9)
        np.fill_diagonal(valid, False)
        with np.errstate(divide='ignore', invalid='ignore'):
            r = np.where(valid, dp / dq, np.nan)
        valid &= np.isfinite(r)
        s0, _ = coarse_scale(r, valid)
        self.assertLess(abs(s0 - s) / s, 0.1, msg=f's0={s0} true={s}')

    def test_select_returns_union_and_keeps_true_edges(self):
        q, p, edges, _, _, _, _, s = _synthetic(noise=0.0, outliers=0.2, seed=2)
        cand, stats = select_candidates(None, q, p, edges, d_thr=0.2)
        self.assertIsNotNone(cand)
        self.assertEqual(cand['src'].shape, cand['tgt'].shape)
        self.assertEqual(len(cand['src']), len(cand['edges']))
        self.assertGreater(stats['n_union'], len(edges))
        # 无噪声时真实尺度应被覆盖：至少一半并集点的尺度接近真值
        frac = np.mean(np.abs(cand['zeta'] - s) / s < 0.16)
        self.assertGreater(frac, 0.5)
        # 并集边号必须落在原边范围内
        self.assertTrue(np.all((cand['edges'] >= 0) & (cand['edges'] < len(edges))))

    def test_shuffled_depth_is_worse_than_true_depth(self):
        q, p, edges, _, _, _, _, s = _synthetic(noise=0.02, outliers=0.3, seed=3)
        cand_true, _ = select_candidates(None, q, p, edges, d_thr=0.2)
        rng = np.random.RandomState(4)
        q_sh = q[rng.permutation(len(q))]
        cand_sh, _ = select_candidates(None, q_sh, p, edges, d_thr=0.2)
        # 真深度下并集里真值边比例应更高（用 p 与 q 的对应关系判断）
        err_true = np.linalg.norm(cand_true['src'] - (cand_true['tgt'] - 0) , axis=1)
        # 直接比较：真深度时尺度估计更接近已知 s
        self.assertLess(abs(cand_true['zeta'].mean() - s) / s,
                        abs(cand_sh['zeta'].mean() - s) / s + 1e-6)
        self.assertTrue(np.isfinite(err_true).all())

    def test_fallback_small_input(self):
        q = np.zeros((5, 3))
        p = np.zeros((5, 3))
        edges = np.stack([np.arange(5), np.arange(5)], 1)
        cand, stats = select_candidates(None, q, p, edges, d_thr=0.2)
        self.assertIsNone(cand)
        self.assertEqual(stats['fallback'], 'too_few_edges')

    def test_deterministic(self):
        q, p, edges, _, _, _, _, _ = _synthetic(seed=5)
        a, sa = select_candidates(None, q, p, edges, d_thr=0.2, seed=7)
        b, sb = select_candidates(None, q, p, edges, d_thr=0.2, seed=7)
        self.assertTrue(np.array_equal(a['src'], b['src']))
        self.assertTrue(np.array_equal(a['edges'], b['edges']))
        self.assertEqual(sa['n_union'], sb['n_union'])

    def test_reprojection_inliers_true_pose(self):
        q, p, edges, uv, K, R, t, s = _synthetic(noise=0.0, outliers=0.0, seed=6)
        # T 源→目标：p = s R q + t，其中 q 是源点（这里用无噪声 q）
        T = np.eye(4)
        T[:3, :3] = s * R
        T[:3, 3] = t
        mask, err = reprojection_inliers(T, uv, p, edges, K, px=5.0)
        self.assertTrue(mask.all(), msg=f'err max={err.max():.3f}')
        bad = uv.copy()
        bad[:, 0] += 100.0
        mask2, err2 = reprojection_inliers(T, bad, p, edges, K, px=5.0)
        self.assertFalse(mask2.any())


if __name__ == '__main__':
    unittest.main()
