"""Soft-mask stress tests: scaling, translation, nesting, near-zero masks.

Runs frozen aggregation -> weight field -> weighted normal_dot scoring ->
selection flips / margins on synthetic geometry (no GT; CPU torch)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.fixed_field_proposal import FixedSourceViewObjective
from experiments.freereg_instancefield.sam3_area_weight import prompt_area_weight, EPS_AREA
from experiments.freereg_instancefield.iabef_probe import normalize_weight_field, _normal_dot_base


def _synthetic_obj():
    rng = np.random.RandomState(4)
    H = W = 32; stride = 4; nH, nW = 8, 8
    E = rng.rand(nH, nW)
    N = rng.randn(nH, nW, 3); N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)
    D = np.full((nH, nW), 2.0)
    vc = np.ones((nH, nW))
    Q = np.stack([rng.uniform(-0.7, 0.7, 64), rng.uniform(-0.7, 0.7, 64),
                  rng.uniform(1.4, 2.6, 64)], 1)
    Nt = rng.randn(64, 3); Nt /= np.linalg.norm(Nt, axis=1, keepdims=True)
    wt = rng.rand(64) + 0.1
    K = np.array([[50.0, 0, 16.0], [0, 50.0, 16.0], [0, 0, 1.0]])
    obj = FixedSourceViewObjective(E, N, D, vc, Q, wt, Nt, np.arange(64),
                                   K, H, W, stride=stride, sigma=2.0)
    Ts = [np.eye(4)]
    T2 = np.eye(4); T2[0, 3] = 0.03; T2[1, 3] = -0.02; Ts.append(T2)
    T3 = np.eye(4); T3[:3, :3] = np.array([[0.9998, -0.02, 0.0], [0.02, 0.9998, 0.0], [0.0, 0.0, 1.0]])
    Ts.append(T3)
    return obj, np.asarray(Ts)


def _base_masks():
    # four soft rectangular masks on 8x8 coarse grid; scores continuous
    probs = torch.zeros(4, 8, 8)
    probs[0, 0:4, 0:4] = 0.9
    probs[1, 2:6, 2:6] = 0.8
    probs[2, 5:7, 5:7] = 0.7
    probs[3, 1:7, 5:7] = 0.6
    scores = torch.tensor([0.8, 0.6, 0.7, 0.5], dtype=torch.float32)
    return probs, scores


def _weights(probs, scores, valid_t):
    ba, _, _ = prompt_area_weight(scores, probs, valid_t)
    valid = valid_t.numpy().astype(bool)
    _, w = normalize_weight_field(ba.numpy().astype(np.float64), valid)
    return w, ba.numpy().astype(np.float64)


def _evaluate(obj, Ts, w):
    r = _normal_dot_base(obj, Ts, weight_field=w)
    sc = np.asarray(r['weighted'], float)
    top = int(np.argmax(sc))
    margin = float(sc[top] - np.partition(sc, -2)[-2]) if len(sc) > 1 else None
    return sc, top, margin


def main():
    obj, Ts = _synthetic_obj()
    valid_t = torch.ones(8, 8, dtype=torch.bool)
    probs0, scores0 = _base_masks()
    w0, ba0 = _weights(probs0, scores0, valid_t)
    sc0, top0, margin0 = _evaluate(obj, Ts, w0)
    cases = {}
    # 1) soft mask scaling
    p = probs0.clone(); p[1] = p[1] * 0.5
    w, ba = _weights(p, scores0, valid_t)
    cases['scale_mask_half'] = (w, ba)
    # 2) spatial translation of one mask
    p = probs0.clone(); p[2] = torch.roll(p[2], shifts=(1, 1), dims=(0, 1))
    w, ba = _weights(p, scores0, valid_t)
    cases['translate_mask_1_1'] = (w, ba)
    # 3) nested small high-confidence mask
    p2 = torch.cat([probs0, torch.zeros(1, 8, 8)], 0)
    p2[4, 3:5, 3:5] = 0.95
    s2 = torch.cat([scores0, torch.tensor([0.9])], 0)
    w, ba = _weights(p2, s2, valid_t)
    cases['nested_small_high_conf'] = (w, ba)
    # 4) near-zero response query
    p3 = torch.cat([probs0, torch.full((1, 8, 8), EPS_AREA)], 0)
    s3 = torch.cat([scores0, torch.tensor([0.8])], 0)
    w, ba = _weights(p3, s3, valid_t)
    cases['near_zero_response'] = (w, ba)

    out = dict(base=dict(weights_mean=float(w0.mean()),
                         scores=sc0.tolist(), top1=top0, margin=margin0),
               cases={})
    for name, (w, ba) in cases.items():
        sc, top, margin = _evaluate(obj, Ts, w)
        out['cases'][name] = dict(
            weight_delta_mean=float(np.mean(w - w0)),
            weight_delta_maxabs=float(np.max(np.abs(w - w0))),
            b_area_max=float(ba.max()),
            score_delta_mean=float(np.mean(sc - sc0)),
            score_delta_maxabs=float(np.max(np.abs(sc - sc0))),
            scores=sc.tolist(), top1=top, margin=margin,
            selection_flip=bool(top != top0),
            original_margin=margin0)
        assert np.isfinite(sc).all() and np.isfinite(w).all()
    outp = ROOT / 'output/freereg_instancefield/iabef_mask_stress_units.json'
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=1)
    print(json.dumps(out, indent=1))
    print('SAVED', outp)
    print('PASS all soft-mask stress cases finite; recorded weight/score/selection changes')


if __name__ == '__main__':
    main()
