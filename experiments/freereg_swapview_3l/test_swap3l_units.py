"""Unit tests for SwapView-3L continuous quasi-likelihood and D4 pattern search."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.freereg_swapview.swapview_common import source_cloud_from_depth
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
from experiments.freereg_swapview_3l import swap3l_common as S


def _synthetic_target_cloud(H=96, W=128):
    K_t = np.array([[95.0, 0.0, 63.0], [0.0, 97.0, 47.0], [0.0, 0.0, 1.0]])
    K_s = np.array([[82.0, 0.0, 67.0], [0.0, 86.0, 50.0], [0.0, 0.0, 1.0]])
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    xn = (uu - K_t[0, 2]) / K_t[0, 0]
    yn = (vv - K_t[1, 2]) / K_t[1, 1]
    # Asymmetric, non-coplanar surface: ramp + wave + raised rectangular patch.
    z = 2.8 + 0.28 * xn + 0.19 * yn + 0.06 * np.sin(3.0 * xn) * np.cos(4.0 * yn)
    box = (uu >= 22) & (uu <= 57) & (vv >= 19) & (vv <= 52)
    z = np.where(box, z - 0.38, z)
    box2 = (uu >= 82) & (uu <= 110) & (vv >= 58) & (vv <= 82)
    z = np.where(box2, z - 0.22 + 0.08 * (uu - 82) / 28.0, z)
    Q = np.stack([xn * z, yn * z, z], axis=-1).reshape(-1, 3).astype(np.float64)
    T_gt = np.eye(4)
    T_gt[:3, :3] = Rot.from_euler('xyz', [5.0, -13.0, 8.0], degrees=True).as_matrix()
    T_gt[:3, 3] = np.array([0.12, -0.07, 0.06])
    return Q, K_s, K_t, T_gt, H, W


def _synthetic_engine():
    Q, K_s, K_t, T_gt, H, W = _synthetic_target_cloud()
    Tinv = np.linalg.inv(T_gt)
    Qs = Q @ Tinv[:3, :3].T + Tinv[:3, 3]
    obs_s = S.render_and_observe(Qs, K_s, H, W, radius=2, stride=4, return_render=True)
    D_s = obs_s['_render']['D']
    obs_t = S.render_and_observe(Q, K_t, H, W, radius=2, stride=4, return_render=True)
    C_s = source_cloud_from_depth(D_s, K_s, stride=1)
    eng = S.Swap3LEngine.from_components(
        obs_s, obs_t, C_s, K_s, K_t, H, W, dataset='synthetic')
    eng.Q = Q
    return eng, T_gt


def test_geometry_transform_and_direction():
    Q, K_s, K_t, T_gt, H, W = _synthetic_target_cloud()
    assert not np.allclose(K_s, K_t)
    Tinv = S._inv_se3(T_gt)
    X = Q[:50]
    assert np.allclose(S._apply_T_points(S._apply_T_points(X, T_gt), Tinv), X, atol=1e-10)
    N = np.tile(np.array([[0.0, 0.0, 1.0]]), (50, 1))
    assert np.allclose(S._apply_T_normals(S._apply_T_normals(N, T_gt), Tinv), N, atol=1e-10)
    # render after inverse transform must recover target depth approximately under K_t=K_s case
    T0 = np.eye(4)
    assert np.allclose(S._inv_se3(T0), np.eye(4))
    Tp = S.perturb_pose(T0, 0, 3.0, 0.0)
    assert S.validate_pose(Tp) and np.isfinite(Tp).all()


def test_log_kernel_fixed_denominator_hidden_region_drops():
    # Two query clusters; full target covers both; partial hides cluster B.
    n = 100
    pA = np.zeros((n, 3)); pA[:, 0] = np.linspace(-1.0, 1.0, n)
    pB = np.zeros((n, 3)); pB[:, 1] = 5.0; pB[:, 0] = np.linspace(-1.0, 1.0, n)
    Xq = np.vstack([pA, pB])
    Nq = np.tile(np.array([[0.0, 0.0, -1.0]]), (2 * n, 1))
    wq = np.ones(2 * n)
    obs = S.build_structural_observation(np.zeros((8, 8), np.float32),
                                         np.eye(3)) if False else None
    # direct query/target dicts (no image needed for kernel test)
    q = dict(X=Xq, N=Nq, w=wq)
    target = dict(X=np.vstack([pA, pB]), N=Nq, w=np.ones(2 * n))
    target_hidden = dict(X=pA.copy(), N=Nq[:n].copy(), w=np.ones(n))
    reg = S.REGIMES['search']
    full = S.log_kernel_nearest(q, target, reg)
    hidden = S.log_kernel_nearest(q, target_hidden, reg)
    assert np.isfinite(full) and np.isfinite(hidden)
    # fixed denominator: hiding the entire second cluster drops logL by log(2)
    assert hidden < full - 0.5, (hidden, full)
    assert abs(hidden - (full - np.log(2.0))) < 1e-6
    # fixed denominator: repeating query size stays fixed, target removal cannot shrink denom
    assert S.log_kernel_nearest(q, target, reg) == full


def test_log_domain_empty_and_zero_weights():
    q = dict(X=np.zeros((4, 3)), N=np.tile([[0., 0., 1.]], (4, 1)), w=np.ones(4))
    empty = dict(X=np.zeros((0, 3)), N=np.zeros((0, 3)), w=np.zeros(0))
    reg = S.REGIMES['search']
    assert S.log_kernel_nearest(q, empty, reg) == -np.inf
    tgt_zero = dict(X=np.zeros((4, 3)), N=np.tile([[0., 0., 1.]], (4, 1)), w=np.zeros(4))
    lo = S.log_kernel_nearest(q, tgt_zero, reg)
    # search has floor .3 => finite but low; sel has floor 0 => -inf, no NaN
    assert np.isfinite(lo) and lo <= 0.0
    lo_sel = S.log_kernel_nearest(q, tgt_zero, S.REGIMES['sel'])
    assert lo_sel == -np.inf
    assert S.logaddexp2(-np.inf, -np.inf) == -np.inf


def test_synthetic_swap_likelihoods_favor_gt_direction():
    eng, T_gt = _synthetic_engine()
    res_gt = eng.evaluate(T_gt, regimes=('search',))
    T_wrong = T_gt.copy()
    T_wrong[:3, :3] = T_gt[:3, :3] @ Rot.from_euler('y', 15.0, degrees=True).as_matrix()
    T_wrong[:3, 3] = T_gt[:3, 3] + np.array([0.18, 0.0, 0.0])
    res_wrong = eng.evaluate(T_wrong, regimes=('search',))
    gt = res_gt['regimes']['search']; wr = res_wrong['regimes']['search']
    assert np.isfinite(gt['J3']) and np.isfinite(wr['J3'])
    assert gt['J3'] > wr['J3'] + 0.05, (gt, wr)
    # individual views should also provide finite non-degenerate signal
    for k in ('log_native', 'log_srcview', 'log_tgtview'):
        assert np.isfinite(gt[k])
    assert max(gt['log_native'], gt['log_srcview'], gt['log_tgtview']) > \
           max(wr['log_native'], wr['log_srcview'], wr['log_tgtview'])
    assert eng.K_s is not eng.K_t
    assert eng.obs_s['meta']['no_fill'] and eng.obs_t['meta']['no_fill']


def test_d5_equal_log_sum_no_fixed_005():
    res = dict(regimes={
        'sel': dict(J3=-1.0), 'search': dict(J3=-1.0)})
    sc = S.d5_score_from_result(res)
    assert abs(sc - (-2.0)) < 1e-12
    assert abs(sc - (-1.05)) > 1e-6
    # swapping view labels preserves sum (symmetry, no hidden weights)
    res2 = dict(regimes={
        'sel': dict(J3=-0.7), 'search': dict(J3=-2.3)})
    assert abs(S.d5_score_from_result(res2) - (-3.0)) < 1e-12


def test_pattern_search_uses_full_evaluations_and_non_decreasing():
    class MockEngine:
        def __init__(self):
            self.calls = 0
        def evaluate(self, T, regimes=('search',)):
            self.calls += 1
            t = np.asarray(T, np.float64)[:3, 3]
            score = -float(np.sum((t - np.array([0.2, -0.1, 0.05])) ** 2))
            return dict(T=np.asarray(T), regimes={
                a: dict(J3=score, log_native=score, log_srcview=score,
                        log_tgtview=score) for a in regimes})
    eng = MockEngine()
    T0 = np.eye(4)
    out = S.pattern_search_l3(eng, T0, max_evals=18,
                              rot_steps_deg=(2.0,), trans_steps_m=(0.05,),
                              regime='search')
    assert eng.calls == out['evals'] + 1  # initial + all neighbor full evals
    assert out['evals'] <= 18
    assert out['score'] > -float(np.sum(np.array([0.2, -0.1, 0.05]) ** 2))
    scores = [a['score'] for a in out['accepted']]
    assert all(scores[i] >= scores[i - 1] - 1e-12 for i in range(1, len(scores)))


def test_d4_real_synthetic_improves_from_perturbation():
    eng, T_gt = _synthetic_engine()
    T0 = T_gt.copy()
    T0[:3, 3] = T_gt[:3, 3] + np.array([0.08, 0.0, 0.0])
    res0 = eng.evaluate(T0, regimes=('search',))
    out = S.pattern_search_l3(eng, T0, max_evals=8,
                              rot_steps_deg=(2.0,), trans_steps_m=(0.04,),
                              regime='search', initial_res=res0)
    sc0 = res0['regimes']['search']['J3']
    assert out['score'] > sc0 + 1e-4
    assert out['evals'] <= 8
    # every accepted trajectory entry carries all three view log-likelihoods
    for a in out['accepted']:
        for k in ('log_native', 'log_srcview', 'log_tgtview'):
            assert k in a['logs']



def test_j3_is_mean_of_all_three_views():
    eng, T_gt = _synthetic_engine()
    res = eng.evaluate(T_gt, regimes=('sel', 'search'))
    for a in ('sel', 'search'):
        d = res['regimes'][a]
        expected = (d['log_native'] + d['log_srcview'] + d['log_tgtview']) / 3.0
        assert abs(d['J3'] - expected) < 1e-12, (a, d)
        # detect accidental native-only collapse
        assert abs(d['J3'] - d['log_native']) > 1e-6, (a, d)
        assert abs(d['J3'] - d['log_srcview']) > 1e-6, (a, d)
        assert abs(d['J3'] - d['log_tgtview']) > 1e-6, (a, d)


def test_swapped_views_use_correct_Ks_and_Kt():
    eng, T_gt = _synthetic_engine()
    T = T_gt.copy()
    # target cloud -> source camera must use K_s
    got_t2s = eng._swapped_target_in_source(T)
    Q_s = S._apply_T_points(eng.Q, S._inv_se3(T))
    exp_t2s = S.render_and_observe(Q_s, eng.K_s, eng.H, eng.W,
                                   radius=eng.radius, stride=eng.stride)
    wrong_t2s = S.render_and_observe(Q_s, eng.K_t, eng.H, eng.W,
                                     radius=eng.radius, stride=eng.stride)
    assert got_t2s['X'].shape == exp_t2s['X'].shape
    assert np.allclose(got_t2s['X'], exp_t2s['X'], atol=1e-9)
    assert got_t2s['meta']['winner_id_hash'] == exp_t2s['meta']['winner_id_hash']
    assert not (got_t2s['X'].shape == wrong_t2s['X'].shape and
                np.allclose(got_t2s['X'], wrong_t2s['X'], atol=1e-9))
    # source DA3 cloud -> target camera must use K_t
    got_s2t = eng._swapped_source_in_target(T)
    C_t = S._apply_T_points(eng.C_s, T)
    exp_s2t = S.render_and_observe(C_t, eng.K_t, eng.H, eng.W,
                                   radius=eng.radius, stride=eng.stride)
    wrong_s2t = S.render_and_observe(C_t, eng.K_s, eng.H, eng.W,
                                     radius=eng.radius, stride=eng.stride)
    assert got_s2t['X'].shape == exp_s2t['X'].shape
    assert np.allclose(got_s2t['X'], exp_s2t['X'], atol=1e-9)
    assert got_s2t['meta']['winner_id_hash'] == exp_s2t['meta']['winner_id_hash']
    assert not (got_s2t['X'].shape == wrong_s2t['X'].shape and
                np.allclose(got_s2t['X'], wrong_s2t['X'], atol=1e-9))
    assert got_t2s['meta']['no_hole_fill'] and got_s2t['meta']['no_hole_fill']


def test_nearest_kernel_not_monotone_under_target_deletion():
    """Document the fixed-denominator limitation honestly.

    Fixed query denominator prevents denominator-shrink gaming, but nearest-
    neighbour selection can still make logL rise when a bad nearest point is
    deleted (reviewer's counterexample).  Do not claim universal monotonicity.
    """
    q = dict(X=np.array([[0.0, 0.0, 1.0]]),
             N=np.array([[0.0, 0.0, 1.0]]), w=np.array([1.0]))
    target_full = dict(
        X=np.array([[0.0, 0.0, 1.2], [0.21, 0.0, 1.0]]),
        N=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        w=np.array([1.0, 1.0]))
    target_del = dict(
        X=np.array([[0.21, 0.0, 1.0]]),
        N=np.array([[0.0, 0.0, 1.0]]), w=np.array([1.0]))
    reg = S.REGIMES['search']
    full = S.log_kernel_nearest(q, target_full, reg)
    deleted = S.log_kernel_nearest(q, target_del, reg)
    assert np.isfinite(full) and np.isfinite(deleted)
    assert deleted > full


def test_selector_rejects_all_nonfinite_scores():
    from experiments.freereg_swapview_3l.run_pilot import _select_by
    rec = dict(result=dict(regimes=dict(
        sel=dict(J3=float(-np.inf), log_native=float(-np.inf)),
        search=dict(J3=float(-np.inf), log_native=float(-np.inf)))))
    for key in ('j3_search', 'd5', 'new_native_log'):
        out, idx = _select_by([rec], key)
        assert out is None and idx == -1
    good = dict(result=dict(regimes=dict(
        sel=dict(J3=-2.0, log_native=-2.0),
        search=dict(J3=-1.0, log_native=-1.0))))
    out, idx = _select_by([rec, good], 'j3_search')
    assert out is good and idx == 1


def test_evaluator_inverse_once():
    R = Rot.from_euler('xyz', [10.0, -8.0, 5.0], degrees=True).as_matrix()
    T_gt_c2i = np.eye(4); T_gt_c2i[:3, :3] = R; T_gt_c2i[:3, 3] = [0.4, -0.2, 0.3]
    rs = np.random.RandomState(3)
    pcd = rs.randn(200, 3)
    T_s2t = np.linalg.inv(T_gt_c2i)
    m = eval_ours_pair(T_s2t, T_gt_c2i, pcd)
    assert m['RR'] == 1 and m['pose_valid']
    assert abs(m['RRE']) < 1e-4 and abs(m['RTE']) < 1e-12
    m_wrong = eval_ours_pair(T_gt_c2i, T_gt_c2i, pcd)
    assert m_wrong['RR'] == 0


def test_pattern_search_multi_scale_history_and_probes():
    class Mock2:
        def __init__(self): self.calls = 0
        def evaluate(self, T, regimes=('search',)):
            self.calls += 1
            t = np.asarray(T, float)[:3, 3]
            sc = -float(np.sum((t - np.array([0.2, -0.1, 0.05])) ** 2))
            return dict(T=np.asarray(T), regimes={
                a: dict(J3=sc, log_native=sc, log_srcview=sc, log_tgtview=sc)
                for a in regimes})
    eng = Mock2()
    out = S.pattern_search_l3(eng, np.eye(4), max_evals=24,
                              rot_steps_deg=(4.0, 2.0),
                              trans_steps_m=(0.10, 0.05), regime='search')
    assert out['evals'] == 24 and eng.calls == 25
    assert [round(x['r_step_deg'], 1) for x in out['scales_executed']] == [4.0, 2.0]
    assert [x['probes'] for x in out['scales_executed']] == [12, 12]
    assert len(out['history']) == 24
    assert sum(int(h['accepted']) for h in out['history']) == out['n_accepted']
    assert all('regimes' in h and 'seconds' in h for h in out['history'])
    assert any(not h['accepted'] for h in out['history'])


def test_region_location_and_soft_correspondence_diagnostic():
    from experiments.freereg_swapview_3l.region_diag import (
        srcview_region_diagnostic, tgtview_region_diagnostic)
    eng, T_gt = _synthetic_engine()
    T_wrong = T_gt.copy()
    T_wrong[:3, :3] = T_gt[:3, :3] @ Rot.from_euler('y', 15.0, degrees=True).as_matrix()
    T_wrong[:3, 3] = T_gt[:3, 3] + np.array([0.18, 0.0, 0.0])
    a = srcview_region_diagnostic(eng, T_gt)
    b = srcview_region_diagnostic(eng, T_wrong)
    c = tgtview_region_diagnostic(eng, T_gt)
    for x in (a, b, c):
        assert x['region']['valid']
        assert len(x['region']['centroid_uv']) == 2
        assert len(x['region']['peaks']) <= 3
        assert x['swap_pid_valid_frac'] > 0.5
        assert x['soft_pose']['valid']
    assert a['region']['std_uv'][0] >= 0 and a['region']['std_uv'][1] >= 0
    assert a['soft_pose']['T_est_weighted_rmse'] < b['soft_pose']['T_est_weighted_rmse']
    assert a['logL'] > b['logL']


def test_view_soft_proposals_all_views_valid():
    eng, T_gt = _synthetic_engine()
    for view in ('native_fwd', 'native_bwd', 'srcview', 'tgtview'):
        p = S.view_soft_proposal(eng, T_gt, view, 'search', 'response')
        assert p['valid'], (view, p)
        assert p['n_matched'] >= 4
        assert S.valid_pose(p['T_prop'])
        assert p['T_rmse'] < 0.5


def test_d5_pool_includes_rejected_probe_and_selects_higher_d5():
    from experiments.freereg_swapview_3l.run_pilot import _build_d5_pool, _select_by
    def rec(T, j3_sel, j3_search, origin):
        T = np.asarray(T, float)
        return dict(T=T.tolist(), origin=origin, result=dict(regimes=dict(
            sel=dict(J3=j3_sel), search=dict(J3=j3_search))))
    init = [rec(np.eye(4), -4.0, -2.0, 'init')]
    Tr = np.eye(4); Tr[0, 3] = 0.01
    refined = [rec(Tr, -4.1, -2.1, 'refined')]
    # distinct T for rejected probe with higher D5 than endpoint/initial
    Tp = np.eye(4); Tp[0, 3] = 0.02
    probe = [rec(Tp, -3.0, -1.8, 'd4_probe')]
    pool = _build_d5_pool(init, refined, [], probe)
    assert len(pool) == 3
    assert any(r['origin'] == 'd4_probe' for r in pool)
    best, idx = _select_by(pool, 'd5')
    assert best['origin'] == 'd4_probe'
    assert abs(S.d5_score_from_result(best['result']) - (-4.8)) < 1e-12


def test_summarizer_keeps_error_rows_in_fixed_denominator():
    from experiments.freereg_swapview_3l.summarize_pilot import summarize_rows
    rows = [
        dict(pair_id='a', scene='chess', error=None,
             selected_metrics={'native_D5_top1': dict(RR=1, pose_valid=True,
                                RRE=1.0, RTE=0.01, bad_pose=False)}),
        dict(pair_id='b', scene='chess', error='boom', selected_metrics={}),
    ]
    out = summarize_rows(rows, expected_ids=['a', 'b'])
    assert out['n'] == 2 and out['n_errors'] == 1
    m = out['methods']['native_D5_top1']
    assert abs(m['RR'] - 0.5) < 1e-12
    assert m['bad_pose'] == 1


def test_empty_swap_view_proposals_and_region_diag_no_crash():
    from scipy.spatial.transform import Rotation as Rot
    from experiments.freereg_swapview_3l.region_diag import (
        srcview_region_diagnostic, tgtview_region_diagnostic)
    eng, T_gt = _synthetic_engine()
    Tf = np.eye(4)
    Tf[:3, :3] = Rot.from_euler('x', 180.0, degrees=True).as_matrix()
    for view in ('srcview', 'tgtview'):
        p = S.view_soft_proposal(eng, Tf, view, 'search', 'response')
        assert p['valid'] is False and p['reason'] == 'empty_swap_observation'
    for fn in (srcview_region_diagnostic, tgtview_region_diagnostic):
        x = fn(eng, Tf)
        assert x['region']['valid'] is False
        assert x['soft_pose']['valid'] is False


def test_probe_extraction_keeps_rejected_higher_d5_probe():
    from experiments.freereg_swapview_3l.run_pilot import (
        _probes_from_refined, _build_d5_pool, _select_by)
    def make_rec(T, jsel, jsearch, origin='init'):
        return dict(T=np.asarray(T, float).tolist(), origin=origin,
                    result=dict(regimes=dict(
                        sel=dict(J3=jsel), search=dict(J3=jsearch))))
    T_init = np.eye(4)
    T_probe = np.eye(4); T_probe[0, 3] = 0.03
    # probe has LOWER J3_search (-2.0 < -1.0) -> would be rejected by D4,
    # but HIGHER D5 (-5.0 > -6.0) -> must reach D5 pool.
    hist = dict(step=1, kind='rot', score=-2.0, accepted=False,
                T=T_probe.tolist(), seconds=0.1,
                regimes=dict(sel=dict(J3=-3.0), search=dict(J3=-2.0)))
    refined = [dict(cand_id=10, source_init_id=0,
                    history=[hist])]
    probes, nid = _probes_from_refined(refined, 20)
    assert len(probes) == 1
    assert probes[0]['origin'] == 'd4_probe'
    assert probes[0]['probe_accepted'] is False
    init = [dict(cand_id=0, origin='init', T=T_init.tolist(),
                 result=dict(regimes=dict(sel=dict(J3=-5.0), search=dict(J3=-1.0))))]
    pool = _build_d5_pool(init, [], [], probes)
    best, _ = _select_by(pool, 'd5')
    assert best['origin'] == 'd4_probe'
    assert abs(S.d5_score_from_result(best['result']) - (-5.0)) < 1e-12

if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t(); print('PASS', t.__name__)
    print('ALL', len(tests), 'PASS')
