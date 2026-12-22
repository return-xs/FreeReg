"""Unit tests for multi-representation proposal/evidence diagnostic (CPU, no GT)."""
from __future__ import annotations
import inspect
import numpy as np
from experiments.freereg_multirep.multirep_diag import (
    build_roundrobin_bank, formula_score, zscore, _sanitize_component,
    _sanitized_rows, _metrics_macro, _oracle_block, pose_dedup_lists,
    paired_profile, membership_representatives, validate_metrics_provenance,
    _selected_metric, select_candidate, strict_join_check,
    BANK_SLOTS, COMPONENT_KEYS, FORMULA_NAMES, PRIOR_FORMULA_NAMES,
    CANDIDATE_SET_NAMES, FROZEN_REFS, _sanitized_proposals,
    refresh_selections_from_evidence, SELECTOR_VERSION,
    _metric_deltas, validate_metrics_cache_row, validate_metrics_cache_schema,
    resolve_output_paths,
)
from experiments.freereg_multirep.multirep_common import (
    get_dataset_spec, load_inference_manifest, index_unique_pair_rows, sha256_file,
)


def _synthetic_specs():
    specs = [('anchor', 0)]
    for i in range(3): specs.append(('d4', i))
    for i in range(3): specs.append(('sp_raw', i))
    for i in range(3): specs.append(('sp_filled', i))
    for i in range(3): specs.append(('sp_point', i))
    return specs


def _synthetic_Ts(n):
    Ts = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        Ts[i, 0, 3] = float(i)
    return Ts


def test_roundrobin_bank_order_and_slots():
    specs = _synthetic_specs(); Ts = _synthetic_Ts(len(specs))
    meta = build_roundrobin_bank(specs, Ts, n_slots=4)
    # anchor index 0; streams d4_0 (idx1), sp_raw_0 (idx4), sp_filled_0 (idx7), sp_point_0 (idx10)
    assert meta['retained_indices'] == [0, 1, 4, 7, 10], meta
    assert meta['underfill'] is False and meta['n_retained_proposals'] == 4
    assert meta['slots_by_stream'] == {'d4': 1, 'sp_raw': 1, 'sp_filled': 1, 'sp_point': 1}
    # full 13 slots no duplicates (4 ranks per stream) -> 4/3/3/3 allocation
    specs4 = [('anchor', 0)] + [(s, r) for r in range(4) for s in ('d4', 'sp_raw', 'sp_filled', 'sp_point')]
    Ts4 = _synthetic_Ts(len(specs4))
    meta13 = build_roundrobin_bank(specs4, Ts4, n_slots=13)
    assert meta13['slots_by_stream'] == {'d4': 4, 'sp_raw': 3, 'sp_filled': 3, 'sp_point': 3}
    assert meta13['underfill'] is False
    # duplicate numeric skipped and later unique fills; metadata records duplicate_of
    Ts2 = Ts.copy(); Ts2[4] = Ts2[1]
    meta2 = build_roundrobin_bank(specs, Ts2, n_slots=3)
    assert len(meta2['retained_indices']) == 4 and 4 not in meta2['retained_indices']
    assert len(meta2['duplicate_skipped']) == 1
    assert meta2['duplicate_skipped'][0]['duplicate_of_index'] == 1
    # underfill when streams exhausted
    small = [('anchor', 0), ('d4', 0), ('sp_raw', 0)]
    Ts3 = _synthetic_Ts(len(small))
    m3 = build_roundrobin_bank(small, Ts3, n_slots=5)
    assert m3['retained_indices'] == [0, 1, 2] and m3['underfill'] is True
    # candidate_ids propagated
    cids = ['cid%d' % i for i in range(len(specs))]
    m4 = build_roundrobin_bank(specs, Ts, n_slots=2, candidate_ids=cids)
    assert m4['retained_ids'] == [cids[i] for i in m4['retained_indices']]
    # global pool dedup first occurrence retained
    kept, dup = pose_dedup_lists(specs, Ts2)
    assert 4 not in kept and dup[4] == 1 and kept[0] == 0


def test_roundrobin_rejects_invalid():
    specs = _synthetic_specs(); Ts = _synthetic_Ts(len(specs))
    try:
        build_roundrobin_bank([('d4', 0)], Ts[:1], n_slots=1)
        raise AssertionError('missing anchor accepted')
    except ValueError:
        pass
    Tbad = Ts.copy(); Tbad[1, 0, 0] = 2.0
    try:
        build_roundrobin_bank(specs, Tbad, n_slots=2)
        raise AssertionError('non-SE3 accepted')
    except ValueError:
        pass
    try:
        build_roundrobin_bank(specs, None, n_slots=2)
        raise AssertionError('missing Ts accepted')
    except ValueError:
        pass


def _synthetic_rec(n=10):
    rng = np.random.RandomState(0)
    raw = {k: rng.randn(n).tolist() for k in COMPONENT_KEYS}
    fill = {k: (0.5 * np.asarray(raw[k]) + rng.randn(n) * 0.2).tolist() for k in COMPONENT_KEYS}
    return dict(d5=rng.randn(n).tolist(), rot=rng.randn(n).tolist(),
                nn=rng.randn(n).tolist(), raw=raw, fill=fill)


def test_formula_scores_and_zscore_degenerate():
    rec = _synthetic_rec(10)
    idx = [0, 2, 4, 6]
    for name in FORMULA_NAMES:
        sc = formula_score(rec, idx, name)
        assert sc.shape == (len(idx),) and np.isfinite(sc).all()
    # M_raw_nd equals zscore of raw normal_dot on idx
    sc = formula_score(rec, idx, 'M_raw_nd')
    assert np.allclose(sc, zscore(np.asarray(rec['raw']['normal_dot'])[idx]))
    # M_raw5 formula equals manual weighted zsum
    exp = (3*zscore(np.asarray(rec['d5'])[idx]) +
           4*zscore(np.asarray(rec['raw']['normal_dot'])[idx]) +
           2*zscore(np.asarray(rec['raw']['edge_cd'])[idx]) +
           2*zscore(np.asarray(rec['rot'])[idx]) +
           1*zscore(np.asarray(rec['nn'])[idx]))
    assert np.allclose(formula_score(rec, idx, 'M_raw5'), exp)
    # M_dual_avg = 0.5*M_raw5 + 0.5*M_fill5 same subset, no restandardization
    assert np.allclose(formula_score(rec, idx, 'M_dual_avg'),
                       0.5*formula_score(rec, idx, 'M_raw5') + 0.5*formula_score(rec, idx, 'M_fill5'))
    # M_raw5_geomx2: same geom total weight 12 as M_dual, raw only
    exp_gx2 = (3*zscore(np.asarray(rec['d5'])[idx]) +
               8*zscore(np.asarray(rec['raw']['normal_dot'])[idx]) +
               4*zscore(np.asarray(rec['raw']['edge_cd'])[idx]) +
               2*zscore(np.asarray(rec['rot'])[idx]) +
               1*zscore(np.asarray(rec['nn'])[idx]))
    assert np.allclose(formula_score(rec, idx, 'M_raw5_geomx2'), exp_gx2)
    assert np.allclose(formula_score(rec, idx, 'M_raw5_geomx2'),
                       2*formula_score(rec, idx, 'M_raw5') - 3*zscore(np.asarray(rec['d5'])[idx]) -
                       2*zscore(np.asarray(rec['rot'])[idx]) - zscore(np.asarray(rec['nn'])[idx]))
    # if fill equals raw identically, M_dual_avg equals M_raw5
    rec_eq = dict(rec); rec_eq['fill'] = rec['raw']
    assert np.allclose(formula_score(rec_eq, idx, 'M_dual_avg'),
                       formula_score(rec_eq, idx, 'M_raw5'))
    # degenerate channel -> zeros
    assert np.allclose(zscore(np.ones(5)), 0.0)
    # invalid subset / unknown formula
    for fn in (lambda: formula_score(rec, [], 'M_raw5'),
               lambda: formula_score(rec, [0], 'unknown')):
        try:
            fn(); raise AssertionError('invalid accepted')
        except ValueError:
            pass


def test_sanitize_component_and_sanitized_rows():
    n = 5
    c = {k: list(range(n)) for k in COMPONENT_KEYS}
    c['normal_dot'] = [float(x) for x in range(n)]
    out = _sanitize_component(c, 'x')
    assert set(out) == set(COMPONENT_KEYS)
    c2 = dict(c); c2['normal_dot'] = [0.0, np.nan, 1, 2, 3]
    try:
        _sanitize_component(c2, 'x'); raise AssertionError('NaN accepted')
    except ValueError:
        pass
    c3 = dict(c); c3.pop('edge_cd')
    try:
        _sanitize_component(c3, 'x'); raise AssertionError('missing key accepted')
    except ValueError:
        pass
    man = {'p': {'image_file': 'a.png', 'cloud_file': 'b.npy',
                 'target_cloud': '/x/b.npy', 'source_pose': [[1]], 'target_pose': [[2]]}}
    s = _sanitized_rows(man)['p']
    assert set(s) == {'image_file', 'cloud_file', 'target_cloud'}
    man_sn = {'p': {'image_file': 'a.png', 'cloud_file': 'b.npy',
                    'target_cloud': '/x/b.npy', 'intrinsics': '/x/K.txt',
                    'source_pose': [[1]], 'target_pose': [[2]], 'scene': 's'}}
    s_sn = _sanitized_rows(man_sn, 'scannet')['p']
    assert set(s_sn) == {'image_file', 'cloud_file', 'target_cloud', 'intrinsics'}
    assert 'source_pose' not in s_sn and 'target_pose' not in s_sn
    # proposal sanitizer strips archived score/eval fields, keeps identity + T only
    T0 = None
    raw_maps = {'anchor': {'p': {'pair_id': 'p', 'T': np.eye(4).tolist(), 'RR': 1,
                                 'time_s': 1.0}},
                'd4': {'p': {'pair_id': 'p', 'candidates': [
                    {'T': np.eye(4).tolist(), 'RR': 1, 'RRE': 2.0}]}}}
    sm = _sanitized_proposals(raw_maps)
    assert set(sm['anchor']['p']) == {'pair_id', 'T'}
    assert set(sm['d4']['p']['candidates'][0]) == {'T'}


def test_metrics_macro_and_oracle_block():
    sel = {
        'a1': dict(RR=1, RRE=1.0, RTE=0.05),
        'a2': dict(RR=0, RRE=6.0, RTE=0.05),
        'b1': dict(RR=1, RRE=2.0, RTE=0.20),
    }
    scene = {'a1': 'a', 'a2': 'a', 'b1': 'b'}
    s = _metrics_macro(sel, scene)
    assert abs(s['RR'] - 0.75) < 1e-12
    assert abs(s['bad_pose_rate'] - 0.75) < 1e-12
    assert s['bad_pose_total'] == 2
    # per-scene mean RRE then macro: scene a=(1+6)/2=3.5, scene b=2 -> 2.75
    assert abs(s['RRE_mean'] - 2.75) < 1e-12
    # columnar cache schema (real schema: RR/RRE/RTE lists)
    col = dict(RR=[0, 1], RRE=[6.0, 1.0], RTE=[0.2, 0.05])
    om = _oracle_block(col, [0, 1])
    assert om['oracle_RR1'] == 1 and om['oracle_both5'] == 1 and om['pool_n'] == 2
    # invalid cached entry handled as RR0/bad and excluded from valid RRE/RTE
    col_bad = dict(RR=[1, 1], RRE=[None, 1.0], RTE=[None, 0.05])
    om2 = _oracle_block(col_bad, [0, 1])
    assert om2['n_valid'] == 1 and om2['oracle_RR1'] == 1
    m_bad = _selected_metric(col_bad, 0)
    assert m_bad['RR'] == 0 and m_bad['RRE'] is None and m_bad['pose_valid'] is False
    m_ok = _selected_metric(col_bad, 1)
    assert m_ok['pose_valid'] is True and m_ok['RR'] == 1


def test_no_gt_arguments_and_defaults_unchanged():
    for fn in (build_roundrobin_bank, formula_score, zscore):
        pars = [p.lower() for p in inspect.signature(fn).parameters]
        assert all(p not in ('gt', 'gt_pose', 'pose_gt', 'labels', 'label') for p in pars), (fn.__name__, pars)
    assert BANK_SLOTS == 13
    assert FORMULA_NAMES == ('M_raw5', 'M_fill5', 'M_dual_avg', 'M_dual',
                             'M_raw5_geomx2', 'M_raw_nd', 'M_fill_nd')
    assert PRIOR_FORMULA_NAMES == ('M_raw5', 'M_fill5', 'M_dual_avg', 'M_dual',
                                   'M_raw_nd', 'M_fill_nd')
    assert CANDIDATE_SET_NAMES == ('current_bank14', 'bank_b14_rr4', 'pool_unique')
    assert SELECTOR_VERSION == 'multirep_diag_control_scannet_20261221'


def test_paired_profile_identity_and_invalid_metrics():
    scene = {'a1': 'a', 'a2': 'a', 'b1': 'b'}
    sel_a = {'a1': dict(RR=0, RRE=6.0, RTE=0.2), 'a2': dict(RR=1, RRE=1.0, RTE=0.05),
             'b1': dict(RR=0, RRE=2.0, RTE=0.05)}
    sel_b = {'a1': dict(RR=1, RRE=3.0, RTE=0.05), 'a2': dict(RR=0, RRE=6.0, RTE=0.2),
             'b1': dict(RR=1, RRE=2.0, RTE=0.05)}
    p = paired_profile(sel_a, sel_b, scene)
    # scene a repairs=1 regressions=1 delta 0; scene b repairs=1 delta 1/1=1 -> macro delta .5
    assert abs(p['delta_RR_macro'] - 0.5) < 1e-12 and p['identity_error'] < 1e-12
    assert p['repairs_total'] == 2 and p['regressions_total'] == 1
    assert abs(p['delta_metrics']['RR'] - p['delta_RR_macro']) < 1e-12
    assert 'RRE_mean' in p['delta_metrics'] and 'RTE_mean' in p['delta_metrics']
    assert 'bad_pose_rate' in p['delta_metrics'] and 'n_valid_pairs' in p['delta_metrics']
    # invalid pose -> RR0/bad1 and excluded from RRE/RTE, fixed denominator
    m = _metrics_macro({'x': dict(RR=1, RRE=None, RTE=None, pose_valid=False),
                        'y': dict(RR=1, RRE=1.0, RTE=0.05, pose_valid=True)}, {'x': 's', 'y': 's'})
    assert m['n'] == 2 and m['n_valid_pairs'] == 1 and m['n_invalid_pairs'] == 1
    assert abs(m['RR'] - 0.5) < 1e-12 and m['bad_pose_total'] == 1
    assert m['RRE_mean'] == 1.0
    # scene with no valid pose must not be silently dropped
    m2 = _metrics_macro({'x': dict(RR=1, RRE=None, RTE=None, pose_valid=False)}, {'x': 's'})
    assert m2['RRE_mean'] is None and m2['any_scene_without_valid_pose'] is True


def test_noncontiguous_pool_indices_and_raw_index_return():
    rec = _synthetic_rec(12)
    idx = [9, 2, 7, 4]
    sc = formula_score(rec, idx, 'M_raw5')
    assert sc.shape == (4,)
    # manual subset zscore on non-contiguous indices
    exp = (3*zscore(np.asarray(rec['d5'])[idx]) +
           4*zscore(np.asarray(rec['raw']['normal_dot'])[idx]) +
           2*zscore(np.asarray(rec['raw']['edge_cd'])[idx]) +
           2*zscore(np.asarray(rec['rot'])[idx]) +
           1*zscore(np.asarray(rec['nn'])[idx]))
    assert np.allclose(sc, exp)
    j = select_candidate(rec, idx, 'M_raw5')
    assert j in idx and j == idx[int(np.argmax(exp))]


def test_membership_cross_stream_duplicate():
    # current candidate id sp_raw:r0 duplicates retained d4:r1 in global pool order
    cids = ['p|anchor|r0', 'p|d4|r0', 'p|d4|r1', 'p|sp_raw|r0', 'p|sp_raw|r1']
    dup_of = [None, None, None, 'p|d4|r1', None]
    pool_idx = [0, 1, 2, 4]  # sp_raw:r0 removed as duplicate representative d4:r1
    cur_idx = [0, 3]         # current bank holds raw sp_raw:r0 identity
    reps = membership_representatives(cids, dup_of, cur_idx, pool_idx)
    assert reps == ['p|anchor|r0', 'p|d4|r1']
    try:
        membership_representatives(cids, [None] * len(cids), [0, 3], pool_idx)
        raise AssertionError('unrepresented current id accepted')
    except ValueError:
        pass


def test_provenance_mismatch_raises():
    expected = dict(manifest_hash='m', proposal_hashes={'d4': 'a'},
                    evaluator_version='v', evaluator_files_sha256={'f': 'h'},
                    pose_convention='p')
    meta = dict(expected)
    assert validate_metrics_provenance(meta, expected) is True
    for k in expected:
        bad = dict(meta); bad[k] = 'DIFFERENT'
        try:
            validate_metrics_provenance(bad, expected)
            raise AssertionError('mismatch accepted: ' + k)
        except ValueError:
            pass
    try:
        validate_metrics_provenance({}, expected)
        raise AssertionError('missing provenance accepted')
    except ValueError:
        pass


def test_strict_join_rejects_truncated_metric_columns():
    n = 4
    cids = [f'p|sp_raw|r{i}' for i in range(n)]
    ph = [f'h{i}' for i in range(n)]
    ev = dict(pair_id='p', n_pool_raw=n, candidate_ids=cids, pose_hashes=ph,
              sources=['sp_raw'] * n, ranks=list(range(n)))
    mt = dict(candidate_ids=list(cids), pose_hashes=list(ph),
              names=[['sp_raw', i] for i in range(n)],
              RR=[1, 0, 1, 0], RRE=[1.0, 2.0, 3.0, 4.0], RTE=[0.1, 0.2, 0.3, 0.4])
    assert strict_join_check(ev, mt) is True
    for bad_key in ('RRE', 'RTE'):
        mt2 = dict(mt)
        mt2[bad_key] = list(mt[bad_key])[:-1]
        try:
            strict_join_check(ev, mt2)
            raise AssertionError('truncated ' + bad_key + ' accepted')
        except ValueError:
            pass
    for bad_key in ('candidate_ids', 'pose_hashes', 'names', 'RR'):
        mt2 = dict(mt)
        mt2[bad_key] = list(mt[bad_key])[:-1]
        try:
            strict_join_check(ev, mt2)
            raise AssertionError('truncated ' + bad_key + ' accepted')
        except ValueError:
            pass



def test_dataset_specs_and_frozen_refs():
    assert get_dataset_spec('7scenes')['n_pairs'] == 2629
    assert get_dataset_spec('scannet')['n_pairs'] == 551
    for ds in ('7scenes', 'scannet'):
        spec = get_dataset_spec(ds)
        assert spec['metrics_cache'].name.endswith('.json')
        assert set(spec['proposal_files']) == {'anchor', 'd4', 'sp_raw', 'sp_filled', 'sp_point'}
        assert FROZEN_REFS[ds]['n_pairs'] == spec['n_pairs']
        for ref in ('default', 'da3', 'raw'):
            m = FROZEN_REFS[ds][ref]
            for k in ('RR', 'RRE_mean', 'RTE_mean', 'bad_pose_rate', 'n_valid_pairs'):
                assert np.isfinite(float(m[k]))
            assert int(m['n_valid_pairs']) == spec['n_pairs']
    sn = FROZEN_REFS['scannet']
    assert abs(sn['default']['RR'] - 0.7079392679285567) < 1e-15
    assert abs(sn['default']['RRE_mean'] - 4.678129520904376) < 1e-15
    assert abs(sn['da3']['RR'] - 0.6217875911477679) < 1e-15
    assert abs(sn['da3']['RTE_mean'] - 0.18150064213509645) < 1e-15
    assert sn['default']['n_valid_pairs'] == 551 and sn['default']['bad_pose_total'] == 253


def _synthetic_evidence_row(n=7):
    rec = _synthetic_rec(n)
    cids = [f'p|sp_raw|r{i}' for i in range(n)]
    sources = ['sp_raw'] * n; ranks = list(range(n)); ph = [f'h{i}' for i in range(n)]
    sets = {'current_bank14': [0, 1, 3], 'bank_b14_rr4': [0, 2, 4, 5], 'pool_unique': list(range(n))}
    prior = {}
    for sn in CANDIDATE_SET_NAMES:
        prior[sn] = {}
        for f in PRIOR_FORMULA_NAMES:
            j = select_candidate(rec, sets[sn], f)
            prior[sn][f] = dict(pool_index=j, candidate_id=cids[j], pose_hash=ph[j],
                                source=sources[j], rank=ranks[j])
    return dict(pair_id='p', n_pool_raw=n, sources=sources, ranks=ranks,
                candidate_ids=cids, pose_hashes=ph,
                current_bank14={'retained_indices': sets['current_bank14']},
                bank_b14_rr4={'retained_indices': sets['bank_b14_rr4']},
                pool_unique_indices=sets['pool_unique'],
                selections=prior, timing={'load_inputs_sec': 0.1},
                **{k: rec[k] for k in ('d5', 'rot', 'nn', 'raw', 'fill')})


def test_reuse_selection_refresh_preserves_prior_and_adds_geomx2():
    ev = [_synthetic_evidence_row()]
    refresh_selections_from_evidence(ev)
    row = ev[0]
    for sn in CANDIDATE_SET_NAMES:
        assert set(row['selections'][sn]) == set(FORMULA_NAMES)
        assert 'selection_refresh_sec' in row['timing']
    # changed stored prior selection must fail (do not silently accept drift)
    ev2 = [_synthetic_evidence_row()]
    ev2[0]['selections']['pool_unique']['M_dual'] = dict(
        ev2[0]['selections']['pool_unique']['M_dual'], pool_index=99)
    try:
        refresh_selections_from_evidence(ev2)
        raise AssertionError('prior selection drift accepted')
    except ValueError:
        pass


def test_reuse_selection_refresh_rejects_truncated_channels():
    ev = [_synthetic_evidence_row()]
    ev[0]['d5'] = ev[0]['d5'][:-1]
    try:
        refresh_selections_from_evidence(ev)
        raise AssertionError('truncated channel accepted')
    except ValueError:
        pass
    ev = [_synthetic_evidence_row()]
    ev[0]['raw']['normal_dot'] = ev[0]['raw']['normal_dot'][:-1]
    try:
        refresh_selections_from_evidence(ev)
        raise AssertionError('truncated raw component accepted')
    except ValueError:
        pass


def test_metrics_schema_allows_protocol_invalid_and_duplicate_pose_hash():
    mt = dict(names=[['sp_raw', 0], ['sp_raw', 1], ['sp_raw', 2]],
              candidate_ids=['p|sp_raw|r0', 'p|sp_raw|r1', 'p|sp_raw|r2'],
              pose_hashes=['h0', 'h0', 'h2'],  # duplicate pose hash across streams is legal
              RR=[1, 0, 0], RRE=[1.0, None, None], RTE=[0.05, None, None])
    assert validate_metrics_cache_row('p', mt) is True
    assert validate_metrics_cache_schema({'p': mt}, ['p']) is True
    # malformed partial null, null with RR=1, NaN, duplicate candidate id rejected
    bads = [
        dict(mt, RR=[1, 0, 0], RRE=[1.0, None, 2.0], RTE=[0.05, 0.1, 0.1]),
        dict(mt, RR=[1, 1, 0], RRE=[1.0, None, None], RTE=[0.05, None, None]),
        dict(mt, RR=[1, 0, 0], RRE=[1.0, float('nan'), 2.0], RTE=[0.05, 0.1, 0.1]),
        dict(mt, candidate_ids=['p|sp_raw|r0', 'p|sp_raw|r0', 'p|sp_raw|r2']),
        dict(mt, RRE=[1.0, None]),
    ]
    for bad in bads:
        try:
            validate_metrics_cache_row('p', bad)
            raise AssertionError('malformed metrics row accepted')
        except ValueError:
            pass
    try:
        validate_metrics_cache_schema({}, ['p'])
        raise AssertionError('missing metrics row accepted')
    except ValueError:
        pass


def test_metric_deltas_full_and_missing_fields():
    a = dict(RR=.5, RRE_mean=4.0, RRE_median=2.0, RTE_mean=.15,
             RTE_median=.10, bad_pose_rate=.5, bad_pose_total=10, n_valid_pairs=20)
    b = dict(RR=.4, RRE_mean=5.0, RRE_median=2.5, RTE_mean=.20,
             RTE_median=.12, bad_pose_rate=.6, bad_pose_total=12, n_valid_pairs=19)
    d = _metric_deltas(a, b)
    assert abs(d['RR'] - .1) < 1e-12 and abs(d['bad_pose_total'] - (-2)) < 1e-12
    assert abs(d['n_valid_pairs'] - 1) < 1e-12
    a2 = dict(a); a2['RRE_median'] = None
    assert _metric_deltas(a2, b)['RRE_median'] is None


def test_output_paths_reuse_no_overwrite():
    base = 'output/freereg_d1d'
    ev, sm = resolve_output_paths('7scenes', 'output/freereg_d1d/old_evidence.json', base=base)
    assert ev.endswith('multirep_evidence_7s_control.json')
    assert sm.endswith('multirep_diagnosis_summary_7s_control.json')
    ev, sm = resolve_output_paths('7scenes', None, base=base)
    assert ev.endswith('multirep_evidence_7s.json')
    assert sm.endswith('multirep_diagnosis_summary.json')
    ev, sm = resolve_output_paths('scannet', None, base=base)
    assert ev.endswith('multirep_evidence_scannet.json')
    assert sm.endswith('multirep_diagnosis_summary_scannet.json')
    try:
        resolve_output_paths('7scenes', 'output/freereg_d1d/old_evidence.json',
                             out_evidence='output/freereg_d1d/old_evidence.json', base=base)
        raise AssertionError('same input/output accepted')
    except ValueError:
        pass
    try:
        resolve_output_paths('7scenes', 'output/freereg_d1d/old_evidence.json',
                             out_summary='output/freereg_d1d/old_evidence.json', base=base)
        raise AssertionError('summary overwrite input accepted')
    except ValueError:
        pass


def test_reuse_refresh_rejects_missing_prior_blocks():
    # missing whole selections
    ev = [_synthetic_evidence_row()]; del ev[0]['selections']
    try:
        refresh_selections_from_evidence(ev); raise AssertionError('missing selections accepted')
    except ValueError:
        pass
    # missing set
    ev = [_synthetic_evidence_row()]; del ev[0]['selections']['pool_unique']
    try:
        refresh_selections_from_evidence(ev); raise AssertionError('missing set accepted')
    except ValueError:
        pass
    # missing old formula
    ev = [_synthetic_evidence_row()]; del ev[0]['selections']['current_bank14']['M_dual']
    try:
        refresh_selections_from_evidence(ev); raise AssertionError('missing formula accepted')
    except ValueError:
        pass
    # missing identity field in prior selection
    ev = [_synthetic_evidence_row()]
    del ev[0]['selections']['bank_b14_rr4']['M_raw5']['pose_hash']
    try:
        refresh_selections_from_evidence(ev); raise AssertionError('incomplete identity accepted')
    except ValueError:
        pass


def test_inference_manifests_and_proposal_duplicate_rejection():
    for ds in ('7scenes', 'scannet'):
        spec = get_dataset_spec(ds)
        inf = load_inference_manifest(ds)
        assert len(inf['pairs']) == spec['n_pairs']
        assert inf['meta']['source_manifest_sha256'] == sha256_file(spec['manifest'])['sha256']
        allowed = {'pair_id', 'scene', 'image_file', 'cloud_file', 'target_cloud', 'intrinsics'}
        for r in inf['pairs']:
            assert set(r) <= allowed
            assert not (set(r) & {'source_pose', 'target_pose', 'T_gt', 'cloud_to_image'})
    rows = [{'pair_id': 'a'}, {'pair_id': 'b'}]
    assert set(index_unique_pair_rows(rows)) == {'a', 'b'}
    for bad_rows in ([{'pair_id': 'a'}, {'pair_id': 'a'}],
                     [{'pair_id': 'a'}, {}],
                     [{}, {'pair_id': 'b'}]):
        try:
            index_unique_pair_rows(bad_rows)
            raise AssertionError('duplicate/missing pair_id accepted')
        except ValueError:
            pass

if __name__ == '__main__':
    tests = [test_roundrobin_bank_order_and_slots, test_roundrobin_rejects_invalid,
             test_formula_scores_and_zscore_degenerate,
             test_sanitize_component_and_sanitized_rows,
             test_metrics_macro_and_oracle_block,
             test_no_gt_arguments_and_defaults_unchanged,
             test_paired_profile_identity_and_invalid_metrics,
             test_noncontiguous_pool_indices_and_raw_index_return,
             test_membership_cross_stream_duplicate,
             test_provenance_mismatch_raises,
             test_strict_join_rejects_truncated_metric_columns,
             test_dataset_specs_and_frozen_refs,
             test_reuse_selection_refresh_preserves_prior_and_adds_geomx2,
             test_reuse_selection_refresh_rejects_truncated_channels,
             test_metrics_schema_allows_protocol_invalid_and_duplicate_pose_hash,
             test_metric_deltas_full_and_missing_fields,
             test_output_paths_reuse_no_overwrite,
             test_reuse_refresh_rejects_missing_prior_blocks,
             test_inference_manifests_and_proposal_duplicate_rejection]
    for t in tests:
        t(); print('PASS', t.__name__)
    print('ALL MULTIREP UNIT TESTS PASSED (%d)' % len(tests))
