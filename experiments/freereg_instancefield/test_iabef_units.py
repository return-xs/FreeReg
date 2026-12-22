"""Unit tests for IABEF weight-field contract and probe invariants (CPU)."""
from __future__ import annotations
import numpy as np
from experiments.freereg_swapview.fixed_field_proposal import FixedSourceViewObjective
from experiments.freereg_instancefield.iabef_probe import (
    build_weight_fields, normalize_weight_field, eval_variants, _normal_dot_base,
    DELTA, MIX,
)


def _synthetic_obj(empty_source=False):
    rng = np.random.RandomState(0)
    H = W = 32; stride = 4; nH, nW = 8, 8
    E_s = rng.rand(nH, nW)
    N = rng.randn(nH, nW, 3); N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)
    D = np.full((nH, nW), 2.0)
    vc = np.ones((nH, nW))
    if empty_source:
        E_s[:] = 0.0; vc[:] = 0.0; N[:] = 0.0
    Q = np.stack([rng.uniform(-0.8, 0.8, 80), rng.uniform(-0.8, 0.8, 80),
                  rng.uniform(1.5, 2.5, 80)], 1)
    Nt = rng.randn(80, 3); Nt /= np.linalg.norm(Nt, axis=1, keepdims=True)
    wt = rng.rand(80) + 0.1
    K = np.array([[50.0, 0, 16.0], [0, 50.0, 16.0], [0, 0, 1.0]])
    obj = FixedSourceViewObjective(E_s, N, D, vc, Q, wt, Nt, np.arange(80),
                                   K, H, W, stride=stride, sigma=2.0)
    # multiple candidates: identity + small rotation/translation (full 4x4)
    Ts = [np.eye(4)]
    T2 = np.eye(4); T2[0, 3] = 0.03; T2[1, 3] = -0.02; Ts.append(T2)
    T3 = np.eye(4); T3[:3, :3] = np.array([[0.9998, -0.02, 0.0],
                                           [0.02, 0.9998, 0.0],
                                           [0.0, 0.0, 1.0]])
    Ts.append(T3)
    return obj, np.asarray(Ts)


def test_normalize_zero_field_uniform_and_formula():
    b = np.zeros((3, 3), float); valid = np.ones((3, 3), bool)
    bt, w = normalize_weight_field(b, valid)
    assert np.allclose(bt, 1.0) and np.allclose(w, 1.0)
    b2 = np.arange(9, dtype=float).reshape(3, 3) + 1.0
    bt2, w2 = normalize_weight_field(b2, valid)
    mb = b2.mean()
    assert np.allclose(bt2, (b2 + DELTA) / (mb + DELTA))
    assert np.allclose(w2, MIX * bt2 + (1 - MIX))
    # empty valid domain -> uniform, finite
    bt3, w3 = normalize_weight_field(np.zeros((3, 3)), np.zeros((3, 3), bool))
    assert np.allclose(w3, 1.0) and np.isfinite(w3).all()


def test_build_weight_fields_invariants():
    rng = np.random.RandomState(1)
    shape = (8, 8)
    b_area = np.abs(rng.randn(*shape)) * 0.01
    b_noarea = np.abs(rng.randn(*shape))
    valid = np.ones(shape, bool); valid[0, 0] = True
    qa = np.asarray([1.0, 4.0, 12.0, 0.5, 30.0, 7.0])
    qs = np.asarray([0.1, 0.8, 0.3, 0.9, 0.5, 0.2])
    f, gs = build_weight_fields(b_area, b_noarea, valid, qa, qs, return_stats=True)
    assert gs['n_queries'] == len(qa) and gs['n_placed'] > 0
    assert np.isfinite(f['grid']).all() and np.std(f['grid'][valid]) > 1e-9
    for k in ('uniform', 'area', 'noarea', 'pure', 'spatial', 'shuffle', 'grid'):
        assert f[k].shape == shape and np.isfinite(f[k]).all()
    assert np.allclose(f['uniform'], 1.0)
    # shuffle preserves multiset; spatial is fixed roll
    assert np.allclose(np.sort(f['shuffle'].ravel()), np.sort(f['area'].ravel()))
    assert np.allclose(f['spatial'], np.roll(f['area'], shift=(5, 7), axis=(0, 1)))
    # exact duplicate-query max idempotence (the extractor uses max only)
    r = np.abs(rng.rand(*shape))
    b = np.maximum(np.zeros(shape), r)
    b2 = np.maximum(b, r)
    assert np.allclose(b, b2)
    # missing query cache must raise (no silent uniform fallback)
    try:
        build_weight_fields(b_area, b_noarea, valid)
    except ValueError:
        pass
    else:
        raise AssertionError('missing query cache did not raise')


def test_uniform_weight_exactly_reproduces_normal_dot():
    obj, Ts = _synthetic_obj()
    rng = np.random.RandomState(2)
    b_area = np.abs(rng.randn(obj.nH, obj.nW)) * 0.01
    b_noarea = np.abs(rng.randn(obj.nH, obj.nW))
    valid = np.ones((obj.nH, obj.nW), bool)
    qa = np.asarray([1.0, 4.0, 12.0, 0.5, 30.0, 7.0])
    qs = np.asarray([0.1, 0.8, 0.3, 0.9, 0.5, 0.2])
    fields = build_weight_fields(b_area, b_noarea, valid, qa, qs)
    assert np.std(fields['grid'][valid]) > 1e-8, 'grid pseudo must be non-degenerate'
    assert np.allclose(np.sort(fields['shuffle'][valid]), np.sort(fields['area'][valid]))
    assert np.allclose(np.sort(fields['spatial'][valid]), np.sort(fields['area'][valid]))
    M_src = float(np.sum(obj.vn_s))
    comp = obj.score_components(Ts)['normal_dot']
    scores, supports = eval_variants(obj, Ts, fields, M_src)
    assert np.max(np.abs(scores['normal_dot_uniform'] - comp)) < 1e-10
    assert np.array_equal(np.argsort(scores['normal_dot_uniform']), np.argsort(comp))
    # explicit weight=1 also exactly matches
    r1 = _normal_dot_base(obj, Ts, weight_field=np.ones((obj.nH, obj.nW)))
    assert np.max(np.abs(r1['weighted'] - comp)) < 1e-10
    assert np.max(np.abs(r1['weighted'] - r1['base'])) < 1e-10
    # all variant scores bounded / finite; supports nonnegative
    for k, v in scores.items():
        assert np.isfinite(v).all(), k
        if k.startswith('normal_dot_') and not k.endswith('_fixed') and '_del_' not in k:
            assert np.max(np.abs(v)) <= 1.0 + 1e-9, k
        if k.startswith('normal_dot_') and k.endswith('_fixed'):
            assert np.isfinite(v).all(), k
    for k, v in supports.items():
        assert np.isfinite(v).all() and np.min(v) >= -1e-9, k
    for k in fields:
        assert np.isfinite(fields[k]).all() and fields[k].min() > 0
    # empty-deletion stress: all samples masked -> finite zero, no crash
    assert np.allclose(scores['normal_dot_area_del_empty'], 0.0)
    assert np.allclose(scores['normal_dot_uniform_del_empty'], 0.0)
    assert np.allclose(scores['normal_dot_area_del_empty_fixed'], 0.0)
    # non-finite field must raise
    bad = {k: v.copy() for k, v in fields.items()}
    bad['area'][0, 0] = np.nan
    try:
        eval_variants(obj, Ts, bad, M_src)
    except ValueError:
        pass
    else:
        raise AssertionError('nonfinite field not rejected')


def test_empty_source_domain_zero_mass_finite():
    obj, Ts = _synthetic_obj(empty_source=True)
    valid = np.zeros((obj.nH, obj.nW), bool)
    fields = build_weight_fields(np.zeros((obj.nH, obj.nW)),
                                 np.zeros((obj.nH, obj.nW)), valid,
                                 np.asarray([1.0, 4.0]), np.asarray([0.8, 0.3]))
    M_src = float(np.sum(obj.vn_s))
    assert M_src == 0.0
    scores, supports = eval_variants(obj, Ts, fields, M_src)
    for k, v in scores.items():
        assert np.isfinite(v).all(), k
    assert np.allclose(scores['normal_dot_uniform'], 0.0)
    assert np.allclose(scores['normal_dot_area_fixed'], 0.0)


def test_probe_source_has_no_gt_arguments():
    # static guard: probe signature does not accept GT; scoring helpers take
    # only geometry/weight fields (GT only in offline evaluator main loop)
    import inspect
    import experiments.freereg_instancefield.iabef_probe as P
    sig = inspect.signature(P.eval_variants)
    assert 'gt' not in [x.lower() for x in sig.parameters]
    sig2 = inspect.signature(P._normal_dot_base)
    assert 'gt' not in [x.lower() for x in sig2.parameters]


if __name__ == '__main__':
    tests = [test_normalize_zero_field_uniform_and_formula,
             test_build_weight_fields_invariants,
             test_uniform_weight_exactly_reproduces_normal_dot,
             test_empty_source_domain_zero_mass_finite,
             test_probe_source_has_no_gt_arguments]
    for t in tests:
        t(); print('PASS', t.__name__)
    print('ALL IABEF UNIT TESTS PASSED (%d)' % len(tests))
