"""Unit tests for frozen SAM3 area-weight extraction contract (torch CPU)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_instancefield.sam3_area_weight import (
    _raw_query, prompt_area_weight, EPS_AREA,
)


class FakeBackbone:
    def forward_text(self, *args, **kwargs):
        return {}


class FakeModel:
    def __init__(self, masks, logits):
        self.backbone = FakeBackbone()
        self._masks = masks
        self._logits = logits
        self.flags = {}

    def _get_dummy_prompt(self):
        return None

    def forward_grounding(self, **kwargs):
        self.flags['grad_enabled'] = bool(torch.is_grad_enabled())
        self.flags['inference_mode'] = bool(torch.is_inference_mode_enabled())
        return dict(pred_logits=self._logits, pred_masks=self._masks,
                    presence_logit_dec=torch.zeros(1, 1))


class FakeProcessor:
    device = 'cpu'
    find_stage = None


def test_raw_query_inference_mode_and_exact_grid_sampling():
    H = W = 8
    # ramp logits across x; exact coarse samples at ys=[0,4], xs=[0,4]
    ramp = torch.arange(W, dtype=torch.float32)[None, None, None, :].expand(1, 1, 1, H, W)
    logits = torch.zeros(1, 1, 1)
    model = FakeModel(ramp, logits)
    ys = torch.tensor([0, 4], dtype=torch.long)
    xs = torch.tensor([0, 4], dtype=torch.long)
    scores, probs = _raw_query(model, FakeProcessor(), {'backbone_out': {}},
                               'wall', H, W, ys, xs, 2, 2)
    assert model.flags.get('inference_mode') is True, model.flags
    assert model.flags.get('grad_enabled') is False, model.flags
    assert probs.shape == (1, 2, 2)
    expected = torch.tensor([[0.0, 4.0], [0.0, 4.0]])
    got = torch.logit(probs[0].clamp(1e-6, 1 - 1e-6))
    assert torch.allclose(got, expected, atol=2e-3), (got, expected)


def test_area_formula_eps_and_duplicate_query_max():
    # normal valid grid: A=16
    scores = torch.tensor([0.8, 0.8])
    probs = torch.ones(2, 4, 4)
    valid = torch.ones(4, 4, dtype=torch.bool)
    ba, bna, A = prompt_area_weight(scores, probs, valid)
    assert torch.allclose(A, torch.tensor([16.0, 16.0]))
    assert torch.allclose(ba, torch.full((4, 4), 0.8 / (16.0 + EPS_AREA)))
    assert torch.allclose(bna, torch.full((4, 4), 0.8))
    # near-zero area uses A+eps (NOT clamp): probs=eps, A=eps -> c*eps/(eps+eps)=c/2
    p_small = torch.full((1, 1, 1), EPS_AREA)
    ba_s, bna_s, A_s = prompt_area_weight(torch.tensor([1.0]), p_small,
                                          torch.ones(1, 1, dtype=torch.bool))
    assert torch.allclose(A_s, torch.tensor([EPS_AREA]))
    assert torch.allclose(ba_s, torch.tensor([[0.5]]))
    # exact duplicate query is idempotent under max, not added
    ba1, bna1, _ = prompt_area_weight(torch.tensor([0.6]), probs[:1], valid)
    ba2, bna2, _ = prompt_area_weight(torch.tensor([0.6, 0.6]), probs[:2], valid)
    assert torch.allclose(ba1, ba2) and torch.allclose(bna1, bna2)
    # query permutation invariant
    ba_perm, bna_perm, _ = prompt_area_weight(torch.tensor([0.8, 0.3]),
                                              torch.stack([probs[0], 0.4 * probs[1]]), valid)
    ba_perm2, bna_perm2, _ = prompt_area_weight(torch.tensor([0.3, 0.8]),
                                                torch.stack([0.4 * probs[1], probs[0]]), valid)
    assert torch.allclose(ba_perm, ba_perm2) and torch.allclose(bna_perm, bna_perm2)


if __name__ == '__main__':
    tests = [test_raw_query_inference_mode_and_exact_grid_sampling,
             test_area_formula_eps_and_duplicate_query_max]
    for t in tests:
        t(); print('PASS', t.__name__)
    print('ALL SAM3 AREA UNIT TESTS PASSED (%d)' % len(tests))
