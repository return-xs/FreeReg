import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from config import gen_config
from .benchmark import pairs, score_saved
from .fine_match import (Edges, FineConfig, make_shortlist, match, select_matches, target_window)
from .features import Descriptors, Extraction, depth_cloud
from .matching import MatchConfig
from .model import FreeRegAnchor
from .pose import PoseConfig


class FineTests(unittest.TestCase):
    def test_margins_cannot_borrow_different_evidence(self):
        e = Edges(np.array([0, 0, 1, 2, 0]), np.array([0, 1, 0, 0, 2]),
                  np.array([.78, .6, .59, np.nan, np.nan]),
                  np.array([.75, .6, .6, .99, .99]), np.zeros(5, dtype=int), np.ones(5))
        short = make_shortlist(e, 2)
        self.assertEqual(len(short), 5)
        win, margin = select_matches(short, MatchConfig(), None, None)
        self.assertEqual(list(zip(win.q, win.t, win.evidence)), [(0, 0, 3)])
        self.assertAlmostEqual(margin[0], .165)
        win, _ = select_matches(e[[0, 1, 3, 4]], MatchConfig(), None, None)
        self.assertEqual(len(win), 0, 'A different evidence type is not a runner-up')

    def test_window_cannot_cross_observed_depth_boundary(self):
        cfg = gen_config('config/3dmatch.yaml')
        d = np.zeros((11, 11), dtype=np.float32)
        d[5, 4:9] = [2, 2, 4, 2, 2]
        K = np.eye(3); xyz, ids = depth_cloud(d, K)
        uv = target_window([5, 5], d, ids, xyz, cfg, FineConfig())
        self.assertEqual({tuple(p) for p in uv}, {(4, 5), (5, 5)})
        with_hole = d.copy(); with_hole[5, 6] = 0
        xyz2, ids2 = depth_cloud(with_hole, K)
        uv = target_window([5, 5], with_hole, ids2, xyz2, cfg, FineConfig())
        self.assertEqual({tuple(p) for p in uv}, {(4, 5), (5, 5), (7, 5), (8, 5)})

    def test_fine_can_return_unseen_image_pixel_and_true_point(self):
        cfg = gen_config('config/3dmatch.yaml')
        d = np.full((24, 24), 2, dtype=np.float32)
        xyz, ids = depth_cloud(d, np.eye(3))
        uv = np.array([[7,8],[16,17]], dtype=np.int64)
        point_ids = ids[uv[:,1],uv[:,0]]
        f = np.eye(2, dtype=np.float32)
        desc = Descriptors(np.array([[0],[0]]), (f,))
        # Frozen feature stand-in: real new peaks at 10,8 and 13,17.
        # Low-similarity locations remain available as same-type alternatives.
        class Raster:
            query_depth = d
            target_xyz = xyz
            def sample(self, q, t, original_ids):
                np.testing.assert_array_equal(ids[t[:,1], t[:,0]], original_ids)
                Q = np.column_stack((np.zeros(len(q)), np.zeros(len(q)), np.ones(len(q))))
                T = np.column_stack((np.zeros(len(t)), np.zeros(len(t)), -np.ones(len(t))))
                Q[(q[:,0]==10)&(q[:,1]==8)] = [1,0,0]
                Q[(q[:,0]==13)&(q[:,1]==17)] = [0,1,0]
                T[(t[:,0]==7)&(t[:,1]==8)] = [1,0,0]
                T[(t[:,0]==16)&(t[:,1]==17)] = [0,1,0]
                return [Q],[T]
        ext = Extraction(desc, desc, uv, point_ids, 'fixture', uv, Raster())
        m = match(ext, d, ids, MatchConfig(), FineConfig(), cfg, 'cpu')
        self.assertEqual(set(map(tuple,m.uv)), {(10,8),(13,17)})
        self.assertEqual(set(m.ids), set(point_ids))
        self.assertEqual(m.diagnostics['new_image_pixels'], 2)
        self.assertEqual(len(m.margin),2)

    def test_model_one_pose_and_saved_scores(self):
        cfg = gen_config('config/3dmatch.yaml')
        model = FreeRegAnchor.__new__(FreeRegAnchor)
        model.dataset_cfg, model.pose, model.matching, model.fine = cfg, PoseConfig(), MatchConfig(), FineConfig()
        model.device = torch.device('cpu')
        model.encoder = SimpleNamespace(extract=lambda *a: None)
        from .fine_match import MatchResult
        edges = Edges(np.array([0]), np.array([0]), np.array([.9]), np.array([np.nan]), np.array([0]), np.array([.1]))
        m = MatchResult(np.array([[0,0]]), np.array([0]), edges, np.array([.1]), {})
        with patch('freereg_anchor_fine.model.match', return_value=m), \
             patch('freereg_anchor_fine.model.solve_pose', return_value=(None, {'reason':'mock'})) as p, \
             patch.object(model.encoder, 'extract', return_value=SimpleNamespace(branch='test')):
            result = model.infer(np.zeros((2,2,3), dtype=np.uint8), np.eye(3), np.array([[0,0,2]]))
            self.assertEqual(p.call_count,1)
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            path = Path(tmp)/'p.npz'; result.save(path)
            with np.load(path, allow_pickle=False) as saved:
                self.assertEqual(saved['evidence'].tolist(),[1])
                self.assertTrue(np.isnan(saved['diffusion_score']).all())
            if Path('data/3dmatch').is_dir():
                row = score_saved(next(pairs(cfg)),cfg,path)
                self.assertFalse(row['rr'])


if __name__ == '__main__':
    unittest.main()
