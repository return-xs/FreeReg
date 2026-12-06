"""Regression checks for contracts, not a substitute for real model inference."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from config import gen_config
from . import benchmark
from .features import Extraction, depth_cloud
from .matching import Descriptors, MatchConfig, match_regions
from .model import FreeRegAnchor
from .pose import PoseConfig, solve_pose


class PipelineTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(41)
        xyz = rng.uniform(-1, 1, (36, 3))
        K = np.array([[580., 0, 320], [0, 590, 240], [0, 0, 1]])
        tilt = 0.19
        R = np.array([[np.cos(tilt), 0, -np.sin(tilt)], [0, 1, 0], [np.sin(tilt), 0, np.cos(tilt)]])
        t = np.array([0.2, -0.3, 4.1])
        p = (xyz @ R.T + t) @ K.T
        return xyz, K, p[:, :2] / p[:, 2:], R, t

    def test_pose_direction_and_scale(self):
        xyz, K, uv, R, t = self.fixture()
        for scale in (1., 10.):
            T, diag = solve_pose(uv, xyz * scale, K, np.ones(len(uv)))
            self.assertEqual(diag['reason'], 'ok')
            np.testing.assert_allclose(T[:3, :3], R, atol=1e-9)
            np.testing.assert_allclose(T[:3, 3], t * scale, atol=1e-9)
        xyz[:, 2] = 0
        T, diag = solve_pose(uv, xyz, K, np.ones(len(uv)))
        self.assertIsNone(T)
        self.assertEqual(diag['reason'], 'degenerate_match_geometry')

    def test_descriptor_indices_and_invalid(self):
        f = np.eye(12, dtype=np.float32)
        g = np.arange(12)[:, None] // 4
        for values, n in ((f.copy(), 12), (np.vstack((f[:-1], np.zeros_like(f[-1]))), 11)):
            m = match_regions(Descriptors(g, (f,)), Descriptors(g, (values,)))
            self.assertEqual(len(m.query), n)
            np.testing.assert_array_equal(m.query, m.target)
        # A single valid comparison must not be promoted to a high-confidence match.
        m = match_regions(Descriptors(g[:1], (f[:1],)), Descriptors(g[:1], (f[:1],)))
        self.assertEqual(len(m.query), 0)

    def test_mocked_feature_forward_and_serialization(self):
        xyz, K, uv, R, t = self.fixture()
        f = np.eye(len(uv), dtype=np.float32)
        group = np.arange(len(uv))[:, None] // 4
        ext = Extraction(Descriptors(group, (f,)), Descriptors(group, (f,)), uv, np.arange(len(uv)), 'fixture')
        model = FreeRegAnchor.__new__(FreeRegAnchor)
        model.encoder = SimpleNamespace(extract=lambda *args: ext)
        model.matching, model.pose, model.device = MatchConfig(), PoseConfig(), torch.device('cpu')
        pred = model.infer(np.zeros((480, 640, 3), dtype=np.uint8), K, xyz)
        self.assertEqual(pred.diagnostics['reason'], 'ok')
        np.testing.assert_allclose(pred.transform[:3, :3], R, atol=1e-7)
        np.testing.assert_allclose(pred.transform[:3, 3], t, atol=1e-7)
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            path = Path(tmp) / 'result.npz'
            pred.save(path)
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['point_ids'], pred.point_ids)
                np.testing.assert_array_equal(saved['transform'], pred.transform)

    def test_real_split_ground_truth_and_saved_failure(self):
        expected = {'3dmatch': 1210, 'kitti': 342, 'scannet': 4660}
        if not Path('data/3dmatch').is_dir():
            self.skipTest('Local FreeReg benchmark datasets not present')
        for name, n in expected.items():
            cfg = gen_config(f'config/{name}.yaml')
            pairs = list(benchmark.pairs(cfg))
            self.assertEqual(len(pairs), n)
            pair = pairs[0]
            rgb, K, xyz, depth, idx = benchmark.load_inputs(pair, cfg)
            self.assertEqual(rgb.shape[:2][::-1], tuple(cfg.meta.rgb_size))
            self.assertEqual(len(xyz), int((idx >= 0).sum()))
            z = np.argwhere(idx >= 0)[0]
            self.assertAlmostEqual(xyz[idx[tuple(z)], 2], depth[tuple(z)])
            gt = benchmark.ground_truth(pair, cfg)
            path = Path('tale_features') / pair.scene.name / 'match' / (pair.query+'-'+pair.target+'.trans.npz')
            if path.is_file():
                with np.load(path, allow_pickle=False) as archived:
                    np.testing.assert_allclose(gt, archived['gt'], atol=1e-8)
            with tempfile.TemporaryDirectory(dir='.') as tmp:
                f = Path(tmp) / 'prediction.npz'
                np.savez(f, point_ids=np.empty(0, dtype=np.int64), uv=np.empty((0, 2), dtype=np.int64),
                         transform=np.empty((0, 4, 4)))
                s = benchmark.score_saved(pair, cfg, f)
                self.assertEqual((s['ir'], s['fmr'], s['rr'], s['rte_m']), (0.0, False, False, None))
                # Check inversion across the actual persistence/scoring boundary.
                np.savez(f, point_ids=np.empty(0, dtype=np.int64), uv=np.empty((0, 2), dtype=np.int64),
                         transform=np.linalg.inv(gt))
                s = benchmark.score_saved(pair, cfg, f)
                self.assertTrue(s['rr'])
                self.assertLess(s['rre_deg'], 0.01)
                self.assertLess(s['rte_m'], 1e-8)


if __name__ == '__main__':
    unittest.main()
