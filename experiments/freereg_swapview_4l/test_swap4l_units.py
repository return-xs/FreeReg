"""Unit tests for SwapView-4L four likelihoods and ID-anchored crossswap."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.freereg_swapview_3l import swap3l_common as S3
from experiments.freereg_swapview_3l.test_swap3l_units import _synthetic_engine
from experiments.freereg_swapview_4l import swap4l_common as S4
from itertools import combinations


def _fourl_synthetic():
    base, T_gt = _synthetic_engine()
    eng = S4.FourLLEngine.from_base_engine(
        base, cross_n_source=200, cross_n_target=200, cross_knn=16)
    return eng, T_gt


def test_four_views_and_fixed_samples():
    eng, T_gt = _fourl_synthetic()
    assert len(eng.cross_idx_s) == 200 and len(eng.cross_idx_t) == 200
    assert eng.cross_ns.shape == (200, 3) and eng.cross_nt.shape == (200, 3)
    assert np.allclose(np.linalg.norm(eng.cross_ns, axis=1), 1.0, atol=1e-8)
    assert np.allclose(np.linalg.norm(eng.cross_nt, axis=1), 1.0, atol=1e-8)
    res = eng.evaluate(T_gt, regimes=('sel', 'search'))
    for a in ('sel', 'search'):
        d = res['regimes'][a]
        for v in ('log_native', 'log_srcview', 'log_tgtview', 'log_crossswap'):
            assert v in d and np.isfinite(d[v]), (a, v, d.get(v))
        logs = S4.regime_logs(d)
        assert set(logs) == set(S4.VIEWS)
        assert abs(S4.subset_of_logs(logs, ('orig', 'crossswap')) -
                   ((logs['orig'] + logs['crossswap']) / 2.0)) < 1e-12


def test_all_15_subsets_order_and_failure_semantics():
    logs = dict(orig=-1.0, srcview=-2.0, tgtview=-3.0, crossswap=-4.0)
    subsets = []
    for k in range(1, 5):
        for combo in combinations(S4.VIEWS, k):
            subsets.append(combo)
            expected = np.mean([logs[v] for v in combo])
            assert abs(S4.subset_of_logs(logs, combo) - expected) < 1e-12
    assert len(subsets) == 15
    bad = dict(logs); bad['crossswap'] = float('-inf')
    assert not np.isfinite(S4.subset_of_logs(bad, ('orig', 'crossswap')))
    assert np.isfinite(S4.subset_of_logs(bad, ('orig', 'srcview')))
    res = {'regimes': {
        'sel': {S4.VIEW_KEYS[v]: logs[v] for v in S4.VIEWS},
        'search': {S4.VIEW_KEYS[v]: logs[v] for v in S4.VIEWS}}}
    assert abs(S4.subset_score_from_result(res, ('orig', 'crossswap')) -
               (2 * np.mean([-1.0, -4.0]))) < 1e-12


def test_crossswap_fixed_denominator_removing_visibility_cannot_increase():
    eng, T_gt = _fourl_synthetic()
    Tinv = S3._inv_se3(T_gt)
    vis_t = np.ones(len(eng.cross_idx_t), dtype=bool)
    vis_s = np.ones(len(eng.cross_idx_s), dtype=bool)
    full, _ = eng._crossswap_logL(T_gt, Tinv, vis_t, vis_s)
    vis_t2 = vis_t.copy(); vis_t2[0] = False
    less, _ = eng._crossswap_logL(T_gt, Tinv, vis_t2, vis_s)
    assert np.isfinite(full) and np.isfinite(less)
    assert less <= full + 1e-12, (full, less)
    empty, meta = eng._crossswap_logL(T_gt, Tinv, np.zeros_like(vis_t), vis_s)
    assert empty == float('-inf') and meta['cross_L'] == 0.0


def test_crossswap_synthetic_gt_vs_wrong():
    eng, T_gt = _fourl_synthetic()
    res_gt = eng.evaluate(T_gt, regimes=('search',))
    Tw = T_gt.copy()
    Tw[:3, :3] = T_gt[:3, :3] @ Rot.from_euler('y', 15.0, degrees=True).as_matrix()
    Tw[:3, 3] = T_gt[:3, 3] + np.array([0.18, 0.0, 0.0])
    res_w = eng.evaluate(Tw, regimes=('search',))
    d_gt = res_gt['regimes']['search']; d_w = res_w['regimes']['search']
    assert np.isfinite(d_gt['log_crossswap']) and np.isfinite(d_gt['log_native'])
    # Crossswap should show some GT preference on the asymmetric non-coplanar scene
    assert d_gt['log_crossswap'] > d_w['log_crossswap']


def test_both_regimes_share_fixed_cross_mass_and_metadata():
    eng, T_gt = _fourl_synthetic()
    res = eng.evaluate(T_gt, regimes=('sel', 'search'))
    assert res['meta']['cross_vis_target_total'] == 200
    assert res['meta']['cross_vis_source_total'] == 200
    assert res['regimes']['sel']['log_crossswap'] == res['regimes']['search']['log_crossswap']
    assert eng.n_render == 2 and eng.n_d1d3 == 2


def test_crossswap_log_domain_stable_far_field_nonempty_finite():
    """Far nonempty visibility has finite logL (not -inf); rate may underflow to 0."""
    eng, T_gt = _fourl_synthetic()
    Tinv = S3._inv_se3(T_gt)
    vis_t = np.ones(len(eng.cross_idx_t), dtype=bool)
    vis_s = np.ones(len(eng.cross_idx_s), dtype=bool)
    saved = eng.cross_pt.copy()
    try:
        eng.cross_pt = eng.cross_pt + np.array([100.0, 0.0, 0.0])
        logL, meta = eng._crossswap_logL(T_gt, Tinv, vis_t, vis_s)
        assert np.isfinite(logL), logL
        assert logL < -100.0
        assert meta['cross_logL'] == logL
    finally:
        eng.cross_pt = saved
    # Only genuine empty visibility returns -inf
    empty, _ = eng._crossswap_logL(T_gt, Tinv, np.zeros_like(vis_t), vis_s)
    assert empty == float('-inf')


def test_view_failure_isolation_keeps_other_views():
    eng, T_gt = _fourl_synthetic()
    orig = eng._render_obs_and_ids
    calls = {'n': 0}
    def flaky(cloud, K, H=None, W=None):
        calls['n'] += 1
        if calls['n'] == 1:
            raise RuntimeError('injected srcview render failure')
        return orig(cloud, K, H, W)
    eng._render_obs_and_ids = flaky
    try:
        res = eng.evaluate(T_gt, regimes=('search',))
        d = res['regimes']['search']
        assert np.isfinite(d['log_native'])
        assert np.isfinite(d['log_tgtview'])
        assert d['log_srcview'] == float('-inf')
        assert d['log_crossswap'] == float('-inf')
        assert 'srcview_render' in res['meta'].get('view_errors', {})
    finally:
        eng._render_obs_and_ids = orig


def test_camera_and_cross_contract_metadata_and_subset_api():
    eng, T_gt = _fourl_synthetic()
    assert eng.H_s == eng.H_t and eng.W_s == eng.W_t
    m = eng.meta()
    for k in ('H_s', 'W_s', 'H_t', 'W_t', 'K_s', 'K_t'):
        assert k in m['camera']
    assert m['cross_contract']['normal_alignment'].startswith('undirected')
    assert m['cross_contract']['denominator'] == 'fixed N_t*N_s'
    res = eng.evaluate(T_gt, regimes=('sel', 'search'))
    j_sel = eng.subset_regime_score(res, ('orig', 'srcview'), 'sel')
    j_search = eng.subset_regime_score(res, ('orig', 'srcview'), 'search')
    assert abs(eng.subset_d5_score(res, ('orig', 'srcview')) -
               (j_sel + j_search)) < 1e-12
    for fn in (eng.score_search, eng.score_d5):
        try:
            fn(res)
        except ValueError:
            pass
        else:
            raise AssertionError('legacy J3 API should raise')


def test_runner_summarise_fixed_denominator_keeps_error_pair():
    from experiments.freereg_swapview_4l import run_4l_frozen as R4
    logs = {S4.VIEW_KEYS[v]: -1.0 for v in S4.VIEWS}
    regs = {'sel': logs, 'search': logs}
    good = dict(pair_id='p1', scene='s', error=None, candidates=[
        dict(cand_id=0, origin='test', regimes=regs, cross_meta={},
             metrics_offline=dict(RR=1, pose_valid=True, RRE=1.0, RTE=0.01,
                                  bad_pose=False))])
    bad = dict(pair_id='p2', scene='s', error='injected',
               candidates=[])
    summary, selected, newrows = R4.summarise_subset(
        [good, bad], ('orig',), expected_ids=['p1', 'p2'])
    assert summary['RR'] == 0.5
    assert selected['p2'] is None
    assert len(newrows) == 2


def test_prepare_dataset_meta_ids_missing_rows_scene_macro():
    from experiments.freereg_swapview_4l import run_4l_frozen as R4
    D = dict(meta=dict(ids=['a1', 'a2', 'a3', 'b1'],
                       scene_by_id=dict(a1='A', a2='A', a3='A', b1='B')),
             rows=[dict(pair_id='a1', scene='A'),
                   dict(pair_id='a2', scene='A'),
                   dict(pair_id='b1', scene='B')])
    ids, scene_by_id, rows_by_id = R4._prepare_dataset(D, '7scenes')
    assert ids == ['a1', 'a2', 'a3', 'b1']
    assert scene_by_id['a3'] == 'A'
    logs = {S4.VIEW_KEYS[v]: -1.0 for v in S4.VIEWS}
    regs = {'sel': logs, 'search': logs}
    def good(pid, scene):
        return dict(pair_id=pid, scene=scene, error=None, candidates=[
            dict(cand_id=0, origin='t', regimes=regs, cross_meta={},
                 metrics_offline=dict(RR=1, pose_valid=True, RRE=1.0,
                                      RTE=0.01, bad_pose=False))])
    summary, _, newrows = R4.summarise_subset(
        [good('a1', 'A'), good('a2', 'A'), good('b1', 'B')], ('orig',),
        expected_ids=ids, scene_by_id=scene_by_id)
    assert abs(summary['RR'] - (5.0 / 6.0)) < 1e-12, summary['RR']
    # scene None row must not crash scene sorting or macro
    D2 = dict(meta=dict(ids=['x']), rows=[dict(pair_id='x', scene=None)])
    ids2, sc2, _ = R4._prepare_dataset(D2, '7scenes')
    assert sc2['x'] == '__missing__'

def test_camera_helpers_and_from_base_preserve_target_dims():
    eng, T_gt = _fourl_synthetic()
    eng.H_s, eng.W_s = 96, 128
    eng.H_t, eng.W_t = 80, 180
    captured = []
    orig_ro = S3.render_and_observe
    def fake_ro(cloud, K, H, W, **kw):
        captured.append((int(H), int(W)))
        return {'X': np.zeros((0, 3)), 'N': np.zeros((0, 3)),
                'w': np.zeros(0), 'pid': np.zeros(0, int)}
    S3.render_and_observe = fake_ro
    try:
        eng._swapped_target_in_source(T_gt)
        eng._swapped_source_in_target(T_gt)
    finally:
        S3.render_and_observe = orig_ro
    assert captured == [(96, 128), (80, 180)], captured
    base, _ = _synthetic_engine()
    base.H_s, base.W_s = 96, 128
    base.H_t, base.W_t = 80, 180
    e2 = S4.FourLLEngine.from_base_engine(base, cross_n_source=16,
                                           cross_n_target=16, cross_knn=8)
    assert (e2.H_s, e2.W_s, e2.H_t, e2.W_t) == (96, 128, 80, 180)

def test_nonfinite_crossswap_kernel_sets_explicit_error():
    eng, T_gt = _fourl_synthetic()
    saved = eng.cross_nt.copy()
    try:
        eng.cross_nt[0] = np.nan
        res = eng.evaluate(T_gt, regimes=('search',))
        d = res['regimes']['search']
        assert d['log_crossswap'] == float('-inf')
        assert any(k.startswith('crossswap') for k in res['meta'].get('view_errors', {}))
        assert np.isfinite(d['log_native'])
    finally:
        eng.cross_nt = saved

def test_diagnostics_single_side_missing_metadata_and_totals():
    from experiments.freereg_swapview_4l import controls_crossswap as C
    from experiments.freereg_swapview_4l import decompose_crossswap as DC
    logs = {S4.VIEW_KEYS[v]: -1.0 for v in S4.VIEWS}
    regs = {'sel': logs, 'search': logs}
    c = dict(regimes=regs, cross_meta=dict(vis_t=40, vis_s=0,
                                           vis_t_total=100, vis_s_total=100))
    comp = C.candidate_components(c, n_t=400, n_s=400)
    assert np.isfinite(comp['orig'])
    assert abs(comp['cross_vis_t_only'] - np.log(0.4)) < 1e-12
    assert comp['cross_vis_s_only'] == float('-inf')
    assert comp['cross_vis_only'] == float('-inf')
    # missing cross metadata must not hide orig
    c2 = dict(regimes=regs)
    comp2 = C.candidate_components(c2, n_t=400, n_s=400)
    assert np.isfinite(comp2['orig']) and comp2['cross_full'] == float('-inf')
    # all-visible 50/50 uses actual totals, not CLI default 400
    c3 = dict(regimes=regs, cross_meta=dict(vis_t=50, vis_s=50,
                                            vis_t_total=50, vis_s_total=50))
    comp3 = C.candidate_components(c3, n_t=400, n_s=400)
    assert abs(comp3['cross_vis_only']) < 1e-12
    dc = DC.decompose_candidate(c, 400, 400)
    assert dc['status'] == 'empty_visible_side'
    assert abs(dc['f_t'] - 0.4) < 1e-12 and dc['f_s'] == 0.0
    dc3 = DC.decompose_candidate(c3, 400, 400)
    assert abs(dc3['log_vis']) < 1e-12 and dc3['status'] == 'ok'


def test_empty_expected_ids_explicit_and_rejected():
    from experiments.freereg_swapview_4l import run_4l_frozen as R4
    D = dict(meta=dict(ids=[]), rows=[dict(pair_id='ghost', scene='S')])
    ids, sc, _ = R4._prepare_dataset(D, '7scenes')
    assert ids == [], ids
    try:
        R4.summarise_subset([], ('orig',), expected_ids=[])
    except ValueError as e:
        assert 'empty' in str(e).lower()
    else:
        raise AssertionError('empty expected_ids must raise')

def test_controls_all_error_rows_and_mixed_scene_do_not_crash():
    import json, sys
    from experiments.freereg_swapview_4l import controls_crossswap as C
    base = ROOT / 'output' / 'freereg_swapview_4l'
    tmp_in = base / '_unit_controls_all_error.json'
    tmp_out = base / '_unit_controls_all_error_out.json'
    try:
        D = dict(meta=dict(dataset='7scenes', ids=['p1', 'p2']),
                 rows=[dict(pair_id='p1', scene='A', error='injected',
                            candidates=[]),
                       dict(pair_id='p2', scene=None, error='injected',
                            candidates=[])])
        tmp_in.write_text(json.dumps(D))
        old = sys.argv
        sys.argv = ['controls_crossswap.py', '--input', str(tmp_in),
                    '--out', str(tmp_out)]
        try:
            C.main()
        finally:
            sys.argv = old
        out = json.loads(tmp_out.read_text())
        for k in C.SELECTORS:
            assert k in out['summary']['methods'], k
        assert out['summary']['n'] == 2
    finally:
        for f in (tmp_in, tmp_out):
            if f.exists():
                f.unlink()

def test_decompose_marks_exception_and_nonfinite_and_per_row_samples():
    from experiments.freereg_swapview_4l import decompose_crossswap as DC
    logs = {S4.VIEW_KEYS[v]: -1.0 for v in S4.VIEWS}
    logs['log_crossswap'] = float('-inf')
    regs = {'sel': logs, 'search': logs}
    c_exc = dict(regimes=regs, cross_meta=dict(
        vis_t=0, vis_s=0, vis_t_total=100, vis_s_total=100,
        view_errors={'srcview_render': 'boom'}))
    d_exc = DC.decompose_candidate(c_exc, 100, 100)
    assert d_exc['status'] == 'exception', d_exc
    c_nf = dict(regimes=regs, cross_meta=dict(
        vis_t=40, vis_s=40, vis_t_total=100, vis_s_total=100,
        view_errors={'crossswap': 'FloatingPointError: nonfinite crossswap'}))
    d_nf = DC.decompose_candidate(c_nf, 100, 100)
    assert d_nf['status'] == 'nonfinite', d_nf
    # missing cross meta status
    c_mm = dict(regimes=regs, cross_meta={})
    assert DC.decompose_candidate(c_mm, 100, 100)['status'] == 'missing_visibility_metadata'
    # per-row fallback sample sizes (not first pair)
    c_no_tot = dict(cross_meta=dict(vis_t=50, vis_s=50))
    row50 = dict(meta=dict(engine=dict(cross_sample=dict(
        n_source_sample=50, n_target_sample=50))))
    row100 = dict(meta=dict(engine=dict(cross_sample=dict(
        n_source_sample=100, n_target_sample=100))))
    assert DC._row_sample_sizes(c_no_tot, row50, 400, 400) == (50, 50)
    assert DC._row_sample_sizes(c_no_tot, row100, 400, 400) == (100, 100)


def test_variant_options_and_cross_only_matches_full():
    base, T_gt = _synthetic_engine()
    for kw in (dict(cross_normal_mode='directed'),
               dict(cross_weight_mode='planarity'),
               dict(cross_normal_mode='directed', cross_weight_mode='planarity')):
        e = S4.FourLLEngine.from_base_engine(
            base, cross_n_source=200, cross_n_target=200, cross_knn=16, **kw)
        if kw.get('cross_weight_mode') == 'planarity':
            assert e.cross_ws.shape == (200,) and e.cross_wt.shape == (200,)
            assert np.all(e.cross_ws >= 0) and np.all(e.cross_ws <= 1)
        res_full = e.evaluate(T_gt, regimes=('search',))
        e2 = S4.FourLLEngine.from_base_engine(
            base, cross_n_source=200, cross_n_target=200, cross_knn=16, **kw)
        res_fast = e2.evaluate_crossswap_only(T_gt)
        lf = res_full['regimes']['search']['log_crossswap']
        lc = res_fast['log_crossswap']
        assert np.isfinite(lf) and np.isfinite(lc), (kw, lf, lc)
        assert abs(lf - lc) < 1e-12, (kw, lf, lc)
        assert res_fast['meta']['cross_vis_target'] == res_full['meta']['cross_vis_target']
        assert res_fast['meta']['cross_vis_source'] == res_full['meta']['cross_vis_source']
        m = e.meta()
        assert m['cross_contract']['normal_mode'] == kw.get('cross_normal_mode', 'undirected')
        assert m['cross_contract']['weight_mode'] == kw.get('cross_weight_mode', 'uniform')

def test_directed_normal_mode_changes_flipped_normal_kernel():
    eng, T_gt = _fourl_synthetic()
    Tinv = S3._inv_se3(T_gt)
    vis_t = np.ones(len(eng.cross_idx_t), dtype=bool)
    vis_s = np.ones(len(eng.cross_idx_s), dtype=bool)
    saved = eng.cross_nt.copy()
    try:
        eng.cross_nt = -eng.cross_nt
        lu, _ = eng._crossswap_logL(T_gt, Tinv, vis_t, vis_s)
        eng.cross_normal_mode = 'directed'
        ld, _ = eng._crossswap_logL(T_gt, Tinv, vis_t, vis_s)
        assert ld < lu
    finally:
        eng.cross_nt = saved


def test_planarity_weight_nonfinite_zero_and_no_floor():
    base, T_gt = _synthetic_engine()
    e = S4.FourLLEngine.from_base_engine(
        base, cross_n_source=200, cross_n_target=200, cross_knn=16,
        cross_weight_mode='planarity')
    Tinv = S3._inv_se3(T_gt)
    vis = np.ones(len(e.cross_idx_t), dtype=bool)
    # no positive floor: uniform tiny positive weights shift logL by 2*log(w)
    saved_t, saved_s = e.cross_wt.copy(), e.cross_ws.copy()
    try:
        e.cross_wt[:] = 1.0; e.cross_ws[:] = 1.0
        l1, m1 = e._crossswap_logL(T_gt, Tinv, vis, vis)
        e.cross_wt[:] = 1e-310; e.cross_ws[:] = 1e-310
        l2, m2 = e._crossswap_logL(T_gt, Tinv, vis, vis)
        assert np.isfinite(l1) and np.isfinite(l2)
        assert abs((l2 - l1) - 2.0 * np.log(1e-310)) < 1e-6, (l1, l2)
        assert m2['cross_status'] == 'ok'
        # all zero weights -> legitimate -inf zero-structural-weight, not NaN
        e.cross_wt[:] = 0.0; e.cross_ws[:] = 0.0
        lz, mz = e._crossswap_logL(T_gt, Tinv, vis, vis)
        assert lz == float('-inf') and mz['cross_status'] == 'zero_structural_weight'
        # single NaN weight must raise (explicit nonfinite), not silently drop
        e.cross_wt[:] = 1.0; e.cross_ws[:] = 1.0; e.cross_wt[0] = np.nan
        try:
            e._crossswap_logL(T_gt, Tinv, vis, vis)
        except FloatingPointError as ex:
            assert 'nonfinite' in str(ex).lower()
        else:
            raise AssertionError('NaN structural weight must raise')
    finally:
        e.cross_wt, e.cross_ws = saved_t, saved_s

def test_fast_and_full_status_contract_on_error_and_zero_weight():
    base, T_gt = _synthetic_engine()
    e1 = S4.FourLLEngine.from_base_engine(
        base, cross_n_source=200, cross_n_target=200, cross_knn=16,
        cross_weight_mode='planarity')
    e2 = S4.FourLLEngine.from_base_engine(
        base, cross_n_source=200, cross_n_target=200, cross_knn=16,
        cross_weight_mode='planarity')
    for e in (e1, e2):
        e.cross_ws[:] = 0.0; e.cross_wt[:] = 0.0
    rfull = e1.evaluate(T_gt, regimes=('search',))
    rfast = e2.evaluate_crossswap_only(T_gt)
    assert rfull['regimes']['search']['log_crossswap'] == float('-inf')
    assert rfast['log_crossswap'] == float('-inf')
    assert rfull['meta']['cross_status'] == 'zero_structural_weight'
    assert rfast['meta']['cross_status'] == 'zero_structural_weight'
    # render failure status must also agree (no default ok)
    e3 = S4.FourLLEngine.from_base_engine(
        base, cross_n_source=200, cross_n_target=200, cross_knn=16)
    e4 = S4.FourLLEngine.from_base_engine(
        base, cross_n_source=200, cross_n_target=200, cross_knn=16)
    def fail_render(cloud, K, H=None, W=None):
        raise RuntimeError('injected')
    e3._render_obs_and_ids = fail_render
    e4._render_obs_and_ids = fail_render
    rf = e3.evaluate(T_gt, regimes=('search',))
    rs = e4.evaluate_crossswap_only(T_gt)
    assert rf['meta']['cross_status'] == 'exception'
    assert rs['meta']['cross_status'] == 'exception'
    assert rf['regimes']['search']['log_crossswap'] == float('-inf')
    assert rs['log_crossswap'] == float('-inf')

if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t(); print('PASS', t.__name__)
    print('ALL', len(tests), 'PASS')
