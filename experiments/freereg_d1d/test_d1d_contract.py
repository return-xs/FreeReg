"""Unit/contract tests for D1-D fixed-budget multi-evidence selector."""
from __future__ import annotations
import inspect
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))

from experiments.freereg_d1d import d1d_multievidence_selector as S
from experiments.freereg_d1d import eval_full_d1d as E


def _T(tx=0.0, ty=0.0, tz=0.0, R=None):
    T = np.eye(4, dtype=np.float64)
    if R is not None:
        T[:3, :3] = R
    T[:3, 3] = [tx, ty, tz]
    return T


def test_bank_interleave_dedup_budget():
    anchor = _T(0, 0, 0)
    d4 = [_T(1, 0, 0), _T(2, 0, 0), _T(3, 0, 0), _T(4, 0, 0)]
    sp = [_T(2, 0, 0), _T(5, 0, 0), _T(6, 0, 0)]  # sp0 duplicates d4_1
    b = S.build_fixed_budget_bank(anchor, d4, sp, n_slots=4)
    # stream: d4_0(T1), sp_0(T2), d4_1(T2 dup), sp_1(T5), d4_2(T3), sp_2(T6), d4_3(T4)
    # retain anchor + d4_0 + sp_0 + sp_1 + d4_2 = 5 entries
    assert b['roles'] == ['anchor', 'd4_rank0', 'sp_rank0', 'sp_rank1', 'd4_rank2'], b['roles']
    assert len(b['duplicate_skipped']) == 1
    assert b['duplicate_skipped'][0]['role'] == 'd4_rank1'
    assert len(b['unretained']) >= 1
    assert b['n_generated_proposals'] == 7
    assert b['n_retained_proposals'] == 4
    assert b['underfill'] is False


def test_bank_underfill_no_fabrication():
    anchor = _T(0, 0, 0)
    d4 = [_T(1, 0, 0)]
    sp = [_T(1, 0, 0)]  # duplicate of d4_0
    b = S.build_fixed_budget_bank(anchor, d4, sp, n_slots=13)
    assert len(b['Ts']) == 2
    assert b['underfill'] is True
    assert b['n_retained_proposals'] == 1
    assert b['n_generated_proposals'] == 2


def test_bank_invalid_se3_raises():
    anchor = _T(0, 0, 0)
    bad = _T(1, 0, 0)
    bad[0, 0] = 2.0
    for args in [(bad, [], [_T(1, 0, 0)]), (anchor, [bad], []), (anchor, [], [bad])]:
        try:
            S.build_fixed_budget_bank(*args)
            raise AssertionError('expected invalid SE(3) error')
        except ValueError as e:
            assert 'invalid' in str(e).lower()


def test_zscore_population_and_guards():
    x = np.array([1.0, 2.0, 3.0])
    z = S.zscore_candidates(x)
    assert np.allclose(z, (x - x.mean()) / x.std(ddof=0))
    assert np.isclose(float(np.std(z, ddof=0)), 1.0)
    assert np.allclose(S.zscore_candidates(np.ones(5)), 0.0)
    for bad in [np.array([]), np.array([1.0, np.nan]), np.array([1.0, np.inf])]:
        try:
            S.zscore_candidates(bad)
            raise AssertionError('expected bad channel error')
        except ValueError:
            pass


def test_combine_multievidence_weights():
    ch = dict(d5=np.array([0., 1., 2.]),
              normal_dot=np.array([2., 1., 0.]),
              edge_cd=np.array([1., 3., 2.]),
              rot=np.array([0., 0., 1.]),
              nn=np.array([3., 2., 1.]))
    comp, z = S.combine_multievidence(ch)
    exp = (S.D1D_WEIGHTS['d5'] * S.zscore_candidates(ch['d5']) +
           S.D1D_WEIGHTS['normal_dot'] * S.zscore_candidates(ch['normal_dot']) +
           S.D1D_WEIGHTS['edge_cd'] * S.zscore_candidates(ch['edge_cd']) +
           S.D1D_WEIGHTS['rot'] * S.zscore_candidates(ch['rot']) +
           S.D1D_WEIGHTS['nn'] * S.zscore_candidates(ch['nn']))
    assert S.D1D_WEIGHTS == dict(d5=3.0, normal_dot=4.0, edge_cd=2.0, rot=2.0, nn=1.0)
    assert np.allclose(comp, exp)
    # constant edge channel -> zero contribution not crash
    ch2 = dict(ch); ch2['edge_cd'] = np.ones(3)
    comp2, _ = S.combine_multievidence(ch2)
    assert np.isfinite(comp2).all()
    # missing / nonfinite channel
    for bad in [{k: v for k, v in ch.items() if k != 'rot'},
                {**ch, 'd5': np.array([0., np.nan, 1.])}]:
        try:
            S.combine_multievidence(bad)
            raise AssertionError('expected bad combine input error')
        except ValueError:
            pass


def test_tie_break_candidate_order():
    ch = dict(d5=np.array([5.0, 5.0, 5.0]),
              normal_dot=np.array([1.0, 1.0, 1.0]),
              edge_cd=np.array([2.0, 2.0, 2.0]),
              rot=np.array([3.0, 3.0, 3.0]),
              nn=np.array([4.0, 4.0, 4.0]))
    ch_pool = {k: np.asarray(v) for k, v in ch.items()}
    for mode in ('d5', 'd1a', 'multiev'):
        r = S._select_subset(ch_pool, [0, 1, 2], mode)
        assert r['bank_index'] == 0 and r['pool_index'] == 0
    r = S._select_subset(ch_pool, [2, 1], 'multiev')
    assert r['pool_index'] == 2  # subset order preserved


def test_nn_abs_scores_known_value():
    # source point at origin, unit z normal; target point at same location
    sample = dict(
        Ps=np.array([[0., 0., 0.]]), Ns=np.array([[0., 0., 1.]]),
        ws=np.array([1.0]),
        Qt=np.array([[0., 0., 0.], [10., 0., 0.]]),
        Nt=np.array([[0., 0., 1.], [1., 0., 0.]]), wt=np.array([1.0, 0.0]))
    T = _T(0, 0, 0)
    out = S.nn_abs_scores([T], sample)
    assert float(out[0]) == 1.0
    # rotate source normal x (dot with target z = 0)
    T2 = _T(0, 0, 0, R=np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]))
    out2 = S.nn_abs_scores([T2], sample)
    assert abs(float(out2[0])) < 1e-12
    # invalid pose rejected
    bad = np.eye(4); bad[0, 0] = np.nan
    try:
        S.nn_abs_scores([bad], sample)
        raise AssertionError('expected invalid pose error')
    except ValueError:
        pass


def test_sanitized_row_no_gt_keys():
    row = {
        'image_file': 'a.png', 'cloud_file': 'b.npy', 'target_cloud': '/x.npy',
        'source_pose': [[1, 0, 0, 0]], 'target_pose': [[1, 0, 0, 0]],
        'source_depth_gt': '/gt.npy', 'scene': 'chess', 'pair_id': 'p1',
    }
    s = E._sanitized_row(row, '7scenes')
    assert set(s.keys()) == {'image_file', 'cloud_file', 'target_cloud'}
    assert 'source_pose' not in s and 'target_pose' not in s and 'source_depth_gt' not in s
    # shrink wrapped selection source must not reference GT transforms
    src = inspect.getsource(E._one_pair)
    assert 'T_gt_s2t' not in src and 'source_depth_gt' not in src and 'source_pose' not in src
    ssrc = inspect.getsource(S)
    for forbidden in ('T_gt_s2t', 'source_depth_gt', 'source_pose', 'target_pose'):
        assert forbidden not in ssrc


def test_metric_checks_vs_and_helpers():
    # real raw-reference schema: per-pair raw metrics summarized with n_valid_pairs
    cj = json.load(open(ROOT / 'output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json'))
    pf = json.load(open(ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'))
    ids = [r['pair_id'] for r in pf['pairs']]
    scenes = {r['pair_id']: r['scene'] for r in pf['pairs']}
    raw_by_id = {r['pair_id']: r['raw'] for r in cj['pairs']}
    from experiments.freereg_swapview.eval_full_representation_compare import summarize
    raw = summarize(raw_by_id, ids, scenes)
    assert raw['n_valid_pairs'] == 2629 and raw['bad_pose_total'] == 1839
    good = dict(n_valid_pairs=2629, RR=0.45, RRE_mean=6.8, RRE_median=4.5,
                RTE_mean=0.199, RTE_median=0.156, bad_pose_rate=0.745,
                bad_pose_total=1800)
    c = E._metric_checks_vs(good, raw, 'vs_raw')
    assert all(c.values()), c
    poor = dict(good); poor['RR'] = 0.39
    c2 = E._metric_checks_vs(poor, raw, 'vs_raw')
    assert c2['vs_raw.RR_nonweaker'] is False
    # bad_pose_total can worsen while macro bad_pose_rate improves (unequal scene sizes)
    better_macro_worse_total = dict(good, bad_pose_rate=0.771007, bad_pose_total=1848)
    c3 = E._metric_checks_vs(better_macro_worse_total, raw, 'vs_raw')
    assert c3['vs_raw.bad_pose_rate_nonweaker'] is True
    assert c3['vs_raw.bad_pose_total_nonweaker'] is False
    assert E._proto_problems({'RR': 1, 'pose_valid': True, 'bad_pose': False,
                              'RRE': 1.0, 'RTE': 0.01, 'rmse': 0.01},
                             {'RR': 1, 'pose_valid': True, 'bad_pose': False,
                              'RRE': 1.0, 'RTE': 0.01, 'rmse': 0.01}) == []
    assert E._check_metric_equal({'RR': 1, 'pose_valid': True, 'bad_pose': False,
                                  'RRE': 1.0, 'RTE': 0.01, 'rmse': 0.01},
                                 {'RR': 1, 'pose_valid': True, 'bad_pose': False,
                                  'RRE': 1.0, 'RTE': 0.01, 'rmse': 0.01})


def test_coverage_helpers_same_candidate_conjunction():
    m = dict(RR=np.array([1, 0]),
             RRE=np.array([6.0, 1.0]),
             RTE=np.array([0.01, 0.2]))
    cov = E._coverage_from_candidate_metrics(m)
    assert cov['oracle_RR1'] == 1 and cov['oracle_RRE_lt5'] == 1
    assert cov['oracle_RTE_lt01'] == 1
    # RRE<5 candidate is NOT the RTE<0.1 candidate -> same-candidate conjunction false
    assert cov['oracle_both5'] == 0
    m2 = dict(RR=np.array([1, 0]),
              RRE=np.array([1.0, 6.0]),
              RTE=np.array([0.01, 0.2]))
    assert E._coverage_from_candidate_metrics(m2)['oracle_both5'] == 1
    # aggregate synthetic coverage pass/fail
    ids = ['p1', 'p2', 'p3']
    scenes = {'p1': 'a', 'p2': 'a', 'p3': 'b'}
    def row(pid, old_rr, new_rr, raw_rr=0):
        def pool(rr):
            o = dict(oracle_RR1=rr, oracle_RRE_lt5=rr, oracle_RTE_lt01=rr,
                     oracle_both5=rr, raw_RR_covered=int(raw_rr == 1 and rr == 1),
                     pool_n=14)
            return o
        return dict(pair_id=pid, scene=scenes[pid], raw_RR=raw_rr,
                    old_bank_14=pool(old_rr), new_bank_14=pool(new_rr))
    rows = [row('p1', 0, 1, raw_rr=1), row('p2', 0, 1, raw_rr=1), row('p3', 0, 1, raw_rr=0)]
    agg = E._aggregate_proposal_coverage(rows, ids, scenes, 0.0, 0.0)
    assert agg['valid'] and agg['proposal_contribution_pass']
    assert agg['gains_losses']['oracle_RR1'] == dict(gain_0_to_1=3, loss_1_to_0=0, net=3)
    rows2 = [row('p1', 1, 1, raw_rr=1), row('p2', 1, 1, raw_rr=1), row('p3', 1, 1, raw_rr=0)]
    agg2 = E._aggregate_proposal_coverage(rows2, ids, scenes, 0.0, 0.0)
    assert agg2['valid'] and not agg2['proposal_contribution_pass']


def test_common_valid_intersection_asymmetric_validity():
    def vm(rr=1, rre=1.0, rte=0.01):
        return dict(RR=rr, pose_valid=True, bad_pose=False, RRE=rre, RTE=rte,
                    rmse=0.01)
    main = {'p1': vm(), 'p2': vm(), 'p3': E.invalid_metric('bad')}
    ref = {'p1': vm(rr=0, rre=2.0, rte=0.02), 'p2': E.invalid_metric('bad'),
           'p3': vm()}
    ids = ['p1', 'p2', 'p3']; scenes = {p: 'a' for p in ids}
    b = E._common_valid_block(main, ref, ids, scenes, 'ref')
    assert b['n_main_valid'] == 2 and b['n_reference_valid'] == 2
    assert b['n_common_valid'] == 1 and b['common_ids'] == ['p1']
    assert b['main_common']['n'] == 1 and b['reference_common']['n'] == 1
    assert b['main_common']['RR'] == 1.0 and b['reference_common']['RR'] == 0.0
    assert b['common_equals_all'] is False


def test_partial_failure_serialization_preserves_d5_branches():
    b = S.build_fixed_budget_bank(
        _T(0, 0, 0), [_T(1, 0, 0), _T(2, 0, 0)], [_T(3, 0, 0), _T(4, 0, 0)])
    anchor = b['Ts'][0]
    br = dict(T=np.asarray(anchor, float).tolist(), bank_index=0, pool_index=0,
              score=1.0, role='anchor', source='anchor', rank=0)
    all27 = dict(T=np.asarray(anchor, float).tolist(), selected_index=0,
                 pool_role='anchor', pool_source='anchor', pool_rank=0,
                 role='anchor', source='anchor', rank=0)
    d5_stage = dict(
        bank=b, d5_scores=np.array([0.2, 0.1, 0.3, 0.4, 0.0]),
        branches={'old_d5': dict(br), 'new_d5': dict(br), 'all27_d5': dict(all27)})
    part = E._partial_selection_from_d5(d5_stage, 'boom')
    assert part['ok'] is False and part['error'] == 'boom'
    assert part['feature_stage_ok'] is False
    assert set(part['branches'].keys()) == {'old_d5', 'new_d5', 'all27_d5'}
    ok, err = E._verify_selection_membership(part, b)
    assert ok and err is None


def test_scannet_wrapper_adapter_and_config():
    from experiments.freereg_d1d import eval_full_d1d_scannet as W
    assert W.E.APPROVED_INPUTS['scannet_full']['n'] == 551
    rows, meta = W.E.load_rows(
        'output/freereg_swapview/tf_candidates_scannet551.json', 'd4 candidates')
    assert len(rows) == 551 and int(meta['n']) == 551
    # non-D4 approved file is left untouched by adapter
    ann, ameta = W.E.load_rows(
        'output/freereg_coarsepose/scannet_2d3d/TF_GLOBAL_CONF_ADAP_V2.json', 'anchor')
    assert len(ann) == 551 and 'n' not in ameta
    # config YAML matches frozen selector constants
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(str(ROOT / 'config/d1d_default.yaml'))
    assert cfg.version == S.D1D_SCORER_VERSION
    assert int(cfg.bank_fusion.proposal_slots) == S.D1D_PROPOSAL_SLOTS
    assert abs(float(cfg.bank_fusion.dedup_atol) - S.D1D_DEDUP_ATOL) < 1e-15
    assert {k: float(v) for k, v in cfg.evidence_channels.weights.items()} == S.D1D_WEIGHTS
    assert list(cfg.evidence_channels.order) == list(S.D1D_CHANNEL_ORDER)
    assert cfg.proposal_channels.d4.files.scannet == 'output/freereg_swapview/tf_candidates_scannet551.json'
    assert cfg.proposal_channels.d4.files['7scenes'] == 'output/freereg_swapview/tf_candidates_7s_full.json'


def test_evaluator_source_isolation_and_provenance_schema():
    # worker init must not reopen full manifest; it takes sanitized rows only
    src_init = inspect.getsource(E._init_worker)
    assert 'sanitized_rows' in src_init and 'load_manifest' not in src_init
    assert 'pairs_file' not in src_init
    # all27 branch normalization provides standard role/source/rank in selector
    ssrc = inspect.getsource(S.score_d5_branches_d1d)
    assert 'role=bank' in ssrc and 'source=bank' in ssrc and 'rank=' in ssrc
    out = inspect.getsource(E._verify_selection_membership)
    assert 'membership_mismatch' in out


def main():
    tests = [
        ('bank_interleave_dedup_budget', test_bank_interleave_dedup_budget),
        ('bank_underfill_no_fabrication', test_bank_underfill_no_fabrication),
        ('bank_invalid_se3_raises', test_bank_invalid_se3_raises),
        ('zscore_population_and_guards', test_zscore_population_and_guards),
        ('combine_multievidence_weights', test_combine_multievidence_weights),
        ('tie_break_candidate_order', test_tie_break_candidate_order),
        ('nn_abs_scores_known_value', test_nn_abs_scores_known_value),
        ('sanitized_row_no_gt_keys', test_sanitized_row_no_gt_keys),
        ('metric_checks_vs_and_helpers', test_metric_checks_vs_and_helpers),
        ('coverage_helpers_same_candidate_conjunction', test_coverage_helpers_same_candidate_conjunction),
        ('common_valid_intersection_asymmetric_validity', test_common_valid_intersection_asymmetric_validity),
        ('partial_failure_serialization_preserves_d5_branches', test_partial_failure_serialization_preserves_d5_branches),
        ('scannet_wrapper_adapter_and_config', test_scannet_wrapper_adapter_and_config),
        ('evaluator_source_isolation_and_provenance_schema', test_evaluator_source_isolation_and_provenance_schema),
    ]
    results = []
    failed = 0
    for name, fn in tests:
        try:
            fn()
            results.append(dict(name=name, passed=True, error=None))
            print('PASS', name)
        except Exception as e:
            failed += 1
            results.append(dict(name=name, passed=False, error=repr(e)))
            print('FAIL', name, repr(e))
    out = dict(n_tests=len(tests), n_failed=failed,
               passed=bool(failed == 0), tests=results)
    outp = ROOT / 'output/freereg_swapview/d1d_contract_tests.json'
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=1)
    print('SAVED', outp)
    raise SystemExit(0 if failed == 0 else 1)


if __name__ == '__main__':
    main()
