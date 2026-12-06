import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from .depth_support import rgb_geometry_valid

from .geometry_fusion import GeometryAwareFusion


class GeometryFusionTest(unittest.TestCase):
    def test_all_valid_and_mixed_against_dense_oracle(self):
        generator = torch.Generator().manual_seed(55)
        a = torch.randn(13, 8, generator=generator)
        b = torch.randn(17, 8, generator=generator)
        for source, target in [(torch.ones(13, dtype=torch.bool), torch.ones(17, dtype=torch.bool)),
                               (torch.arange(13) % 2 == 0, torch.arange(17) % 3 == 0),
                               (torch.zeros(13, dtype=torch.bool), torch.zeros(17, dtype=torch.bool))]:
            diff = (a[:, None] - b).square()
            same = source[:, None] & target
            cost = torch.where(same, diff.sum(-1), 2 * diff[:, :, :5].sum(-1))
            ra, rb = cost.argmin(1), cost.argmin(0)
            expect = [(i, j) for i, j in enumerate(ra.tolist()) if rb[j] == i]
            for k in (1, 4, 6, 50):
                i, j = GeometryAwareFusion(k)(a, b, source, target, 5)
                self.assertEqual(list(zip(i, j)), expect)

    def test_mask_not_inferred_from_zeros_and_missing_ignores_values(self):
        a = torch.tensor([[0., 0.]])
        b = torch.tensor([[1., 0.], [0., 10.]])
        fused = GeometryAwareFusion(1)
        valid, missing = torch.tensor([True]), torch.tensor([False])
        self.assertEqual(fused(a, b, valid, valid.repeat(2), 1)[1].tolist(), [0])
        self.assertEqual(fused(a, b, missing, valid.repeat(2), 1)[1].tolist(), [1])
        self.assertEqual(fused(a, b, valid, torch.tensor([True, False]), 1)[1].tolist(), [1])

    def test_edge_support_uses_the_original_window_and_keeps_original_missing(self):
        z = np.ones((10, 12))
        z[:, 6:] = 4.
        item = {'zoe_fn': Path('mocked.npy'), 'rgb_gf_valid': torch.tensor([True, True, False, True]),
                'rgb_kpts_uv': np.array([[3, 3], [6, 3], [10, 8], [0, 0]])}
        projection = SimpleNamespace(filter_edge=True, win_length=2, max_range_inwin=.5)
        with patch('experiments.freereg_geometry_fusion.depth_support.np.load', return_value=z):
            self.assertEqual(rgb_geometry_valid(item, projection, 'edge').tolist(), [True, False, False, False])
            self.assertEqual(rgb_geometry_valid(item, projection, 'distance').tolist(), [True, True, False, True])
            torch.testing.assert_close(rgb_geometry_valid(item, projection, 'soft_edge'),
                                       torch.tensor([1., 1/6, 0., 0.]))

    def test_soft_weights_match_full_cost(self):
        gen = torch.Generator().manual_seed(123)
        a, b = torch.randn(11, 7, generator=gen), torch.randn(9, 7, generator=gen)
        sw, tw = torch.linspace(0, 1, 11), torch.arange(9) % 3 != 0
        w = sw[:, None] * tw
        d = (a[:, None] - b).square()
        cost = d[:, :, :4].sum(-1) * (2-w) + d[:, :, 4:].sum(-1) * w
        x, y = cost.argmin(1), cost.argmin(0)
        expected = [(i, j) for i, j in enumerate(x.tolist()) if y[j] == i]
        actual = GeometryAwareFusion(3)(a, b, sw, tw, 4)
        self.assertEqual(list(zip(*actual)), expected)

    def test_empty_and_ties_across_blocks(self):
        a = torch.zeros(6, 2)
        b = torch.zeros(4, 2)
        x, y = GeometryAwareFusion(2)(a, b, torch.ones(6, dtype=torch.bool), torch.zeros(4, dtype=torch.bool), 1)
        self.assertEqual((x.tolist(), y.tolist()), ([0], [0]))
        x, y = GeometryAwareFusion(2)(a[:0], b, torch.ones(0, dtype=torch.bool), torch.zeros(4, dtype=torch.bool), 1)
        self.assertEqual((x.tolist(), y.tolist()), ([], []))


if __name__ == '__main__':
    unittest.main()
