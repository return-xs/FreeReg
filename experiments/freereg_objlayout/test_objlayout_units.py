"""Unit tests for SSCOF M0 observation-card audit helpers (CPU)."""
from __future__ import annotations
import inspect, json
from pathlib import Path
import numpy as np
from experiments.freereg_objlayout.objlayout_probe import (
    _backproject_source, source_cards, source_geo_cards, target_cards,
    layout_distance, _cards_from_labels, _agg_combo, _validate_owner_cache,
    _blank_combos, _empty_cards, _build_empty_cloud_record,
    validate_frozen_pairs, validate_bank_contract, TGT_VARIANTS, STRIDE,
    OWNER_FORMULA_VERSION, ROOT, FROZEN_RULE,
)


def test_backproject_and_source_cards_synthetic():
    H = W = 32
    Ds = np.full((H, W), 2.0, np.float32)
    K = np.array([[60.0, 0.0, 16.0], [0.0, 60.0, 16.0], [0.0, 0.0, 1.0]])
    X, valid, ys, xs = _backproject_source(Ds, K)
    assert X.shape == (8, 8, 3) and valid.all()
    assert np.allclose(X[..., 2], 2.0)
    owner = np.zeros((8, 8), np.int32); owner[0:2, 0:3] = 7; owner[4:6, 4:7] = 9
    best = np.ones((8, 8), np.float32)
    cards = source_cards(owner, best, Ds, K, k_top=2)
    assert cards['n_owner_cells'] == 3 and len(cards['weights']) == 2
    assert np.allclose(sorted(cards['weights']), [6.0, 52.0])
    assert np.all(np.isfinite(cards['centers'])) and cards['extents'].shape == (2, 3)
    c1 = source_cards(owner, best, Ds, K, k_top=1)
    assert len(c1['weights']) == 1 and c1['weights'][0] == 52.0
    empty = source_cards(owner, np.zeros((8, 8), np.float32), Ds, K, k_top=2,
                         valid_src=np.zeros((8, 8), bool))
    assert len(empty['centers']) == 0


def test_target_cards_kmeans_voxel_determinism_and_shapes():
    rng = np.random.RandomState(0)
    Q = rng.randn(300, 3)
    a = target_cards(Q, 'kmeans', k=8, seed=0)
    b = target_cards(Q, 'kmeans', k=8, seed=0)
    assert a['centers'].shape == (8, 3) and a['extents'].shape == (8, 3)
    assert np.isfinite(a['centers']).all() and np.allclose(a['weights'].sum(), len(Q))
    assert np.allclose(a['centers'], b['centers'])
    v = target_cards(Q, 'voxel', k=16, seed=0)
    assert len(v['centers']) > 0 and np.isfinite(v['centers']).all()
    assert v['centers'].shape[1] == 3 and v['extents'].shape == v['centers'].shape
    g = source_geo_cards(Q, np.ones(len(Q), bool), k=4, seed=0)
    assert len(g['centers']) == 4 and np.allclose(g['weights'].sum(), len(Q))


def test_layout_distance_direction_and_weights():
    src = dict(centers=np.array([[0., 0., 0.], [1., 0., 0.]]), weights=np.array([1., 1.]))
    tgt = dict(centers=np.array([[0., 1., 0.], [1., 1., 0.]]), weights=np.array([1., 1.]))
    T = np.eye(4); T[1, 3] = 1.0
    assert abs(layout_distance(src, tgt, T, target_scale=1.0)) < 1e-12
    T_wrong = np.eye(4)
    assert layout_distance(src, tgt, T_wrong, 1.0) > 0.5
    d1 = layout_distance(src, tgt, T, 2.0)
    assert abs(d1) < 1e-12
    tgt2 = dict(centers=np.array([[0., 0., 0.], [2., 1., 0.]]), weights=np.array([100., 1.]))
    assert layout_distance(src, tgt2, T, 1.0) > 0


def test_tiny_positive_mass_kept_and_empty_or_k_gt_n():
    X = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
    labels = np.array([0, 0, 1])
    w = np.array([1.0, 1.0, 1e-14])
    c, ws, ex = _cards_from_labels(X, labels, w, 2)
    assert len(ws) == 2 and np.min(ws) > 0
    for fn in (lambda: target_cards(np.zeros((0, 3)), 'kmeans', 4),
               lambda: target_cards(np.zeros((0, 3)), 'voxel', 4),
               lambda: source_geo_cards(np.zeros((4, 4, 3)), np.zeros((4, 4), bool), 4)):
        r = fn(); assert len(r['centers']) == 0
    Q = np.array([[0., 0., 0.], [1., 2., 3.]])
    r = target_cards(Q, 'kmeans', 8)
    assert len(r['centers']) == 2
    H = W = 32; Ds = np.full((H, W), 2.0, np.float32)
    K = np.array([[60., 0., 16.], [0., 60., 16.], [0., 0., 1.]])
    owner = np.zeros((8, 8), np.int32); best = np.full((8, 8), 1e-14, np.float32)
    sc = source_cards(owner, best, Ds, K, k_top=2)
    assert len(sc['weights']) >= 1 and np.isfinite(sc['weights']).all()
    # negative per-pixel owner weight must be rejected before aggregation
    bad = np.ones((8, 8), np.float32); bad[0, 0] = -1.0
    try:
        source_cards(owner, bad, Ds, K, k_top=2)
        raise AssertionError('negative pixel weight accepted')
    except ValueError:
        pass


def test_layout_distance_non_self_inverse_rotation_and_scale():
    ang = 0.7
    R = np.array([[np.cos(ang), -np.sin(ang), 0.],
                  [np.sin(ang), np.cos(ang), 0.],
                  [0., 0., 1.]])
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = [0.4, -0.3, 0.2]
    src = dict(centers=np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
               weights=np.array([1., 2., 3.]))
    tgt = dict(centers=src['centers'] @ R.T + T[:3, 3], weights=np.array([1., 2., 3.]))
    assert abs(layout_distance(src, tgt, T, target_scale=1.0)) < 1e-12
    T_bad = np.eye(4); T_bad[:3, :3] = R.T; T_bad[:3, 3] = [0.4, -0.3, 0.2]
    d_bad = layout_distance(src, tgt, T_bad, 1.0)
    assert d_bad > 0.05 and d_bad > layout_distance(src, tgt, T, 1.0) + 0.05
    d1 = layout_distance(src, dict(centers=tgt['centers'] + np.array([0.2, 0., 0.]), weights=tgt['weights']), T, 1.0)
    d2 = layout_distance(src, dict(centers=tgt['centers'] + np.array([0.2, 0., 0.]), weights=tgt['weights']), T, 2.0)
    assert abs(d2 - 0.5 * d1) < 1e-12


def test_no_gt_arguments_in_observation_helpers():
    for fn in (source_cards, source_geo_cards, target_cards, layout_distance):
        pars = [p.lower() for p in inspect.signature(fn).parameters]
        assert all(p not in ('gt', 'gt_pose', 'pose_gt', 'label', 'labels', 'gt_label') for p in pars), (fn.__name__, pars)


def _ok_row(scene='s1', oracle=1, baseline_RR=0):
    rec = dict(status='ok', reason='', n_src_cards=1, n_tgt_cards=1,
               layout_d_gt=0.2, layout_d_near_ctrl_mean=0.2, layout_d_far_ctrl_mean=0.4,
               gt_diff_near=0.0, gt_diff_far=-0.2, gt_wins_frac_near=0.5,
               layout_d_bank=[0.2], layout_argmin=0, controls={})
    return dict(scene=scene, combos={'c': rec},
                metrics=dict(RR=[1], RRE=[1.0], RTE=[0.01]),
                oracle=oracle, baseline_RR=baseline_RR)


def test_agg_combo_invalid_denominators_and_na():
    good = _ok_row(oracle=1, baseline_RR=0)
    bad = dict(scene='s1', combos={'c': dict(status='invalid', reason='empty_target_cloud', layout_argmin=None)},
               metrics=dict(RR=[], RRE=[], RTE=[]), oracle=1, baseline_RR=1)
    r = _agg_combo([good, bad], 'c')
    assert abs(r['selected_RR_scene_macro'] - 0.5) < 1e-12
    assert abs(r['bad_rate_scene_macro'] - 0.5) < 1e-12 and r['bad_total'] == 1
    assert r['n_selected_pose_valid'] == 1
    assert abs(r['selected_RRE_mean_scene_macro'] - 1.0) < 1e-12
    assert abs(r['top1_RR_given_oracle_scene_macro'] - 0.5) < 1e-12
    assert r['paired_repairs_vs_baseline'] == 1 and r['paired_regressions_vs_baseline'] == 1
    assert r['n_skipped'] == 1 and r['n_pairs'] == 2
    # no oracle samples -> pooled/scene top1 NA (None), not 0
    r2 = _agg_combo([_ok_row(oracle=0)], 'c')
    assert r2['top1_RR_given_oracle_scene_macro'] is None
    assert r2['top1_RR_given_oracle_pooled'] is None


def test_empty_cloud_record_contract():
    fr = dict(selection=dict(selection=dict(bank_pool_indices=[2, 5, 7], selected_pool_index=5)),
              branches=dict(new_multiev=dict(metric=dict(RR=1))),
              proposal_coverage=dict(new_bank_14=dict(oracle_RR1=1)))
    owner = np.zeros((2, 2), np.int32); best = np.ones((2, 2), np.float32); valid = np.ones((2, 2), bool)
    src_by = {'sam3_top16': dict(centers=np.zeros((1, 3)), weights=np.ones(1), extents=np.ones((1, 3)))}
    rec = _build_empty_cloud_record('7scenes', 'pair_x', 'scene_x', fr, owner, valid, src_by)
    assert len(rec['combos']) == len(TGT_VARIANTS) and len(rec['combos']) == 5
    for c, v in rec['combos'].items():
        assert v['status'] == 'invalid' and v['reason'] == 'empty_target_cloud'
        assert v['layout_d_gt'] is None and v['layout_argmin'] is None and v['layout_d_bank'] is None
    agg = _agg_combo([rec], 'sam3_top16__kmeans32')
    assert agg['selected_RR_scene_macro'] == 0.0 and agg['bad_total'] == 1
    assert agg['n_selected_pose_valid'] == 0 and agg['selected_RRE_mean_scene_macro'] is None
    assert agg['paired_regressions_vs_baseline'] == 1 and agg['n_skipped'] == 1


def test_validated_owner_cache_contract():
    from experiments.freereg_objlayout.source_owner_cards import (
        PROMPTS, PER_PROMPT_SLOTS, SAM3_CKPT,
    )
    nH = nW = 4
    fm = dict(formula_version=OWNER_FORMULA_VERSION,
              source_rgb_resolved='/home/data/x/rgb.png',
              source_da3='/home/data/x/da3.npy',
              stride=STRIDE, raw_query_slots=4000, expected_query_slots=4000,
              per_prompt=[[p, PER_PROMPT_SLOTS] for p in PROMPTS],
              prompt_list=PROMPTS, prompts=PROMPTS,
              checkpoint=str(SAM3_CKPT), inference_mode=True,
              grid_shape=[nH, nW])
    arrs = dict(owner_map=np.zeros((nH, nW), np.int16),
                best_weight=np.ones((nH, nW), np.float32),
                valid_src=np.ones((nH, nW), np.uint8))
    from experiments.freereg_objlayout.source_owner_cards import _cache_ok
    owner, best, valid = _validate_owner_cache(fm, arrs, '/home/data/x/rgb.png', '/home/data/x/da3.npy', nH, nW)
    assert owner.shape == (nH, nW) and valid.dtype == bool and valid.all()
    assert _cache_ok(fm, arrs, '/home/data/x/rgb.png', '/home/data/x/da3.npy')
    for mutate in ('missing_expected', 'valid_value', 'valid_float', 'neg_best', 'nan_best',
                   'bad_grid', 'bad_per_prompt', 'per_prompt_float'):
        fm2 = dict(fm); a2 = {k: v.copy() for k, v in arrs.items()}
        if mutate == 'missing_expected':
            fm2.pop('expected_query_slots')
        elif mutate == 'valid_value':
            a2['valid_src'][0, 0] = 2
        elif mutate == 'valid_float':
            a2['valid_src'] = a2['valid_src'].astype(np.float32)
        elif mutate == 'neg_best':
            a2['best_weight'][0, 0] = -1.0
        elif mutate == 'nan_best':
            a2['best_weight'][0, 0] = np.nan
        elif mutate == 'bad_grid':
            fm2['grid_shape'] = [nH + 1, nW]
        elif mutate == 'bad_per_prompt':
            fm2['per_prompt'] = fm['per_prompt'][:-1]
        elif mutate == 'per_prompt_float':
            fm2['per_prompt'] = [[p, 200.5] if i == 0 else [p, 200] for i, (p, _) in enumerate(fm['per_prompt'])]
        # probe consumption contract must reject every mutated cache
        try:
            _validate_owner_cache(fm2, a2, '/home/data/x/rgb.png', '/home/data/x/da3.npy', nH, nW)
            raise AssertionError('invalid cache accepted by probe: ' + mutate)
        except ValueError:
            pass
        # generator reuse contract must agree with probe (never reuse what probe rejects)
        assert _cache_ok(fm2, a2, '/home/data/x/rgb.png', '/home/data/x/da3.npy') is False, mutate


def test_frozen_manifest_and_bank_contract():
    payload = json.load(open(ROOT / 'output/freereg_instancefield/pilot_pairs.json'))
    assert payload['rule'] == FROZEN_RULE
    pairs = validate_frozen_pairs(payload)
    assert len(pairs) == 72
    bad = json.loads(json.dumps(payload))
    bad['pairs'][0], bad['pairs'][1] = bad['pairs'][1], bad['pairs'][0]
    try:
        validate_frozen_pairs(bad); raise AssertionError('reordered manifest accepted')
    except ValueError:
        pass
    bad2 = json.loads(json.dumps(payload))
    bad2['pairs'][1]['pair_id'] = bad2['pairs'][0]['pair_id']
    try:
        validate_frozen_pairs(bad2); raise AssertionError('duplicate manifest accepted')
    except ValueError:
        pass
    bank = [1, 3]
    bTs = np.stack([np.eye(4), np.eye(4)], 0)
    A = validate_bank_contract(bank, bTs)
    assert A.shape == (2, 4, 4)
    for args in (([1, 3], np.eye(4)), ([1], np.zeros((0, 4, 4))),
                 ([1, 3], np.full((2, 4, 4), np.nan))):
        try:
            validate_bank_contract(*args); raise AssertionError('bad bank accepted')
        except ValueError:
            pass


if __name__ == '__main__':
    tests = [test_backproject_and_source_cards_synthetic,
             test_target_cards_kmeans_voxel_determinism_and_shapes,
             test_layout_distance_direction_and_weights,
             test_tiny_positive_mass_kept_and_empty_or_k_gt_n,
             test_layout_distance_non_self_inverse_rotation_and_scale,
             test_no_gt_arguments_in_observation_helpers,
             test_agg_combo_invalid_denominators_and_na,
             test_empty_cloud_record_contract,
             test_validated_owner_cache_contract,
             test_frozen_manifest_and_bank_contract]
    for t in tests:
        t(); print('PASS', t.__name__)
    print('ALL OBJLAYOUT UNIT TESTS PASSED (%d)' % len(tests))
