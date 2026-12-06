import unittest

import torch

from .local_scaling import local_scaled_mutual


def squared_l2(a, b):
    return (a[:, None] - b[None, :]).square().sum(dim=-1)


class TestLocalScaling(unittest.TestCase):
    def test_blocks_match_dense_formula(self):
        gen = torch.Generator().manual_seed(123)
        for n, m in ((5, 17), (17, 5), (19, 23), (1, 1)):
            a, b = (torch.randn(size, 7, generator=gen) for size in (n, m))
            d = squared_l2(a, b)
            r = d.sort(dim=1).values[:, :10].mean(dim=1)
            c = d.sort(dim=0).values[:10, :].mean(dim=0)
            s = d - (r[:, None] + c[None, :]) / 2
            want = [(i, j) for i, j in enumerate(s.argmin(dim=1).tolist()) if s[:, j].argmin() == i]
            for block in (3, 6, 100):
                i, j = local_scaled_mutual(a, b, squared_l2, block_size=block)
                self.assertEqual(list(zip(i.tolist(), j.tolist())), want)

    def test_ties_choose_lowest_index(self):
        a, b = torch.zeros(11, 3), torch.zeros(12, 3)
        i, j = local_scaled_mutual(a, b, squared_l2, block_size=2)
        self.assertEqual((i.tolist(), j.tolist()), ([0], [0]))

    def test_empty_side(self):
        for n, m in ((0, 2), (2, 0), (0, 0)):
            i, j = local_scaled_mutual(torch.zeros(n, 3), torch.zeros(m, 3), squared_l2)
            self.assertEqual((i.tolist(), j.tolist()), ([], []))

    def test_rescales_rank_not_only_score(self):
        a = torch.tensor([[0.], [0.12]])
        b = torch.tensor([[0.], [0.3]])
        d = squared_l2(a, b)
        self.assertEqual(d.argmin(dim=1).tolist(), [0, 0])
        i, j = local_scaled_mutual(a, b, squared_l2)
        self.assertEqual((i.tolist(), j.tolist()), ([0, 1], [0, 1]))


if __name__ == '__main__':
    unittest.main()
