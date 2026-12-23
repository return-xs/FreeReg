"""CPU unit tests for dense-pool x M_dual selection/evaluation helpers."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(EXP))
import copy, json
from densepool_common import (
    _check_stream_order, numeric_dedup, dense_pool_indices, zscore, m_dual_scores,
    dense_selection_from_row, pose_sha256, pose_hash16, valid_T, RULE_SPEC, OUT,
    SPECS, sha256_file, read_json,
)
from eval_densepool import (
    _checks, _delta, DEFAULT_REPRO_TOL, _compare_rows_for_replay, _write_result,
    _load_references, SUMMARY_KEYS,
)
from experiments.freereg_rgbdv2.eval_rgbdv2 import _summarize, _paired

def _row(format='multirep', n=9):
    sources = ['anchor'] + ['d4']*2 + ['sp_raw']*2 + ['sp_filled']*2 + ['sp_point']*2
    assert len(sources) == n
    vals = {k: list(np.linspace(0.1, 1.0, n) + i) for i, k in enumerate(
        ['d5','rot','nn','raw_nd','raw_edge','fill_nd','fill_edge'])}
    if format == 'multirep':
        return dict(pair_id='p', scene='s', sources=sources, ranks=[0]+[0,1]+[0,1]+[0,1]+[0,1],
                    n_pool_raw=n, n_pool_unique=n, pool_unique_indices=list(range(n)),
                    d5=vals['d5'], rot=vals['rot'], nn=vals['nn'],
                    raw=dict(normal_dot=vals['raw_nd'], edge_cd=vals['raw_edge']),
                    fill=dict(normal_dot=vals['fill_nd'], edge_cd=vals['fill_edge']))
    return dict(pair_id='p', scene='s', specs=[[s, r] for s, r in zip(sources, [0]+[0,1]+[0,1]+[0,1]+[0,1])],
                n_pool_raw=n, n_pool_unique=n, pool_unique_indices=list(range(n)),
                channels=dict(d5=vals['d5'], rot=vals['rot'], nn=vals['nn'],
                              raw=dict(normal_dot=vals['raw_nd'], edge_cd=vals['raw_edge']),
                              fill=dict(normal_dot=vals['fill_nd'], edge_cd=vals['fill_edge'])))

def test_stream_order_and_pool_filter():
    _check_stream_order(['anchor','d4','d4','sp_raw','sp_filled','sp_point'],
                        [0,0,1,0,0,0], 'ok')
    for src,rank in [(['anchor','sp_raw','d4','sp_filled','sp_point'],[0,0,0,0,0]),
                     (['d4','anchor','sp_raw','sp_filled','sp_point'],[0,0,0,0,0]),
                     (['anchor','d4','sp_raw','sp_filled'],[0,0,0,0])]:
        try:
            _check_stream_order(src, rank, 'bad')
        except ValueError:
            pass
        else:
            raise AssertionError(f'bad stream accepted {src}')
    idx = dense_pool_indices([0,2,3,5,7,8], ['anchor','d4','d4','sp_raw','sp_raw','sp_filled','sp_filled','sp_point','sp_point'])
    assert idx.tolist() == [0,2,3,5]
    try:
        dense_pool_indices([1,2], ['anchor','d4'])  # anchor missing
    except ValueError:
        pass
    else:
        raise AssertionError('missing anchor accepted')

def test_numeric_dedup_allows_pose_duplicates_first_wins():
    T0 = np.eye(4); T1 = np.eye(4); T1[0,3] = 0.5; T2 = T0.copy(); T2[1,3] = 0.2
    Ts = np.stack([T0, T1, T2, T0], 0)
    kept, dup = numeric_dedup(Ts)
    assert kept == [0, 1, 2]
    assert dup == [None, None, None, 0]

def test_zscore_mdual_manual_and_tie():
    z = zscore([1.0, 2.0, 3.0])
    assert np.allclose(z, np.array([-1.22474487, 0.0, 1.22474487]), atol=1e-8)
    assert np.allclose(zscore([5.0, 5.0, 5.0]), 0.0)
    r = _row('multirep')
    ch = {'d5': np.asarray(r['d5']), 'raw_normal_dot': np.asarray(r['raw']['normal_dot']),
          'fill_normal_dot': np.asarray(r['fill']['normal_dot']),
          'raw_edge_cd': np.asarray(r['raw']['edge_cd']),
          'fill_edge_cd': np.asarray(r['fill']['edge_cd']),
          'rot': np.asarray(r['rot']), 'nn': np.asarray(r['nn'])}
    idx = np.array([0,1,2,3,4,5,6])
    s = m_dual_scores(ch, idx)
    manual = (3*zscore(ch['d5'][idx]) + 4*zscore(ch['raw_normal_dot'][idx]) +
              4*zscore(ch['fill_normal_dot'][idx]) + 2*zscore(ch['raw_edge_cd'][idx]) +
              2*zscore(ch['fill_edge_cd'][idx]) + 2*zscore(ch['rot'][idx]) + zscore(ch['nn'][idx]))
    assert np.allclose(s, manual)
    # all-constant channels -> all zero scores -> first pool item (anchor index 0)
    for k in ch: ch[k] = np.ones(9)
    sel = dense_selection_from_row(dict(r, d5=[1]*9, rot=[1]*9, nn=[1]*9,
                                        raw={'normal_dot':[1]*9,'edge_cd':[1]*9},
                                        fill={'normal_dot':[1]*9,'edge_cd':[1]*9}), '7scenes')
    assert sel['selected_pool_index'] == 0 and sel['selected_source'] == 'anchor'
    assert sel['pool_dense_indices'] == [0,1,2,3,4,5,6]

def test_schema_adapters_give_identical_selection():
    a = dense_selection_from_row(_row('multirep'), 'scannet')
    b = dense_selection_from_row(_row('rgbdv2'), 'rgbdv2')
    assert a['pool_dense_indices'] == b['pool_dense_indices']
    assert a['scores'] == b['scores']
    assert a['selected_pool_index'] == b['selected_pool_index']

def test_summary_paired_and_strict_checks():
    ids = ['a1','a2','b1']; scene = {'a1':'A','a2':'A','b1':'B'}
    new = {'a1':dict(RR=1, RRE=2.0, RTE=.05, pose_valid=True, bad_pose=False),
           'a2':dict(RR=1, RRE=2.0, RTE=.05, pose_valid=True, bad_pose=False),
           'b1':dict(RR=0, RRE=10.0, RTE=.2, pose_valid=True, bad_pose=True)}
    default = {'a1':dict(RR=0, RRE=3.0, RTE=.08, pose_valid=True, bad_pose=False),
               'a2':dict(RR=1, RRE=3.0, RTE=.08, pose_valid=True, bad_pose=False),
               'b1':dict(RR=0, RRE=10.0, RTE=.2, pose_valid=True, bad_pose=True)}
    sn = _summarize(new, ids, scene); sd = _summarize(default, ids, scene)
    assert sn['n'] == 3 and sn['n_valid_pairs'] == 3 and sn['n_invalid_pairs'] == 0
    assert abs(sn['RR'] - 0.5) < 1e-12 and abs(sd['RR'] - 0.25) < 1e-12
    assert sn['n_valid_scenes'] == 2
    assert abs(sn['RRE_mean'] - 6.0) < 1e-12 and abs(sn['RRE_median'] - 6.0) < 1e-12
    assert abs(sd['RRE_mean'] - 6.5) < 1e-12 and abs(sd['RRE_median'] - 6.5) < 1e-12
    pr = _paired(default, new, scene, ids)
    assert pr['repairs_total'] == 1 and pr['regressions_total'] == 0
    assert abs(pr['delta_RR_macro'] - (sn['RR'] - sd['RR'])) < 1e-12
    da3 = {k: sd[k] for k in ('RR','RRE_mean','RRE_median','RTE_mean','RTE_median',
                             'bad_pose_rate','bad_pose_total','n_valid_pairs')}
    da3['RR'] = 0.4
    c = _checks(sn, sd, da3, '7scenes')
    assert c['RR_gt_DA3'] and c['all_required_and_regression_checks_pass']
    # median-only violation must fail strict checks (not only mean)
    sn2 = dict(sn); sn2['RRE_median'] = sd['RRE_median'] + 0.01
    c2 = _checks(sn2, sd, da3, '7scenes')
    assert not c2['nonworse_default']['RRE_median'] and not c2['all_nonworse_default']
    # zero-valid scene must fail check
    snz = dict(sn); snz['per_scene'] = [dict(s) for s in sn['per_scene']]
    snz['per_scene'][1]['n_valid'] = 0
    cz = _checks(snz, sd, da3, '7scenes')
    assert not cz['no_scene_without_valid_pose']
    # RGBD requires RR > max of both variants
    da3b = {'l246': dict(da3), 'l046': dict(da3, RR=0.6)}
    sn3 = dict(sn); sn3['RR'] = 0.55
    c3 = _checks(sn3, sd, da3b, 'rgbdv2')
    assert c3['RR_gt_DA3_l246'] and not c3['RR_gt_DA3_l046'] and not c3['RR_gt_both_DA3']
    assert not c3['all_required_and_regression_checks_pass']

def test_pose_hash_and_validation():
    T = np.eye(4); assert valid_T(T)
    assert pose_sha256(T) == pose_sha256(T.copy())
    assert len(pose_hash16(T)) == 16 and len(pose_sha256(T)) == 64
    T2 = np.eye(4); T2[0,0] = 2.0; assert not valid_T(T2)

def _selection_fixture():
    r = _row('multirep')
    n = len(r['sources'])
    Ts = []
    for i in range(n):
        T = np.eye(4); T[0, 3] = float(i) * 0.1
        Ts.append(T)
    Ts = np.stack(Ts, 0)
    r['candidate_ids'] = [f"p|{s}|r{rk}" for s, rk in zip(r['sources'], r['ranks'])]
    sel = dense_selection_from_row(r, '7scenes')
    j = sel['selected_pool_index']
    ctx = dict(meta=dict(dataset='7scenes', n_pairs=1, n_manifest=1,
                         binding_note='unit-fixture'),
               rows=[dict(pair_id='p', scene='s', row=r, Ts=Ts,
                          default_T=Ts[0], default_pool_index=0,
                          default_candidate_id=r['candidate_ids'][0],
                          default_source='anchor', default_rank=0,
                          default_pose_sha256=pose_sha256(Ts[0]))])
    saved = dict(
        pair_id='p', scene='s',
        pool_unique_indices=sel['pool_unique_indices'],
        pool_dense_indices=sel['pool_dense_indices'],
        n_pool_dense=len(sel['pool_dense_indices']),
        scores=sel['scores'],
        selected=dict(pool_index=int(j), candidate_id=r['candidate_ids'][j],
                      pose_sha256=pose_sha256(Ts[j]),
                      source=sel['selected_source'], rank=int(sel['selected_rank']),
                      score=float(sel['selected_score']), T=Ts[j].tolist()),
        default_selected=dict(pool_index=0, candidate_id=r['candidate_ids'][0],
                              pose_sha256=pose_sha256(Ts[0]), source='anchor',
                              rank=0, T=Ts[0].tolist()))
    sel_doc = dict(meta=dict(stage='phase1_densepool_selection', dataset='7scenes',
                             complete=True, subset=False, rule=RULE_SPEC, n_errors=0,
                             n=1, n_manifest=1, binding=ctx['meta']),
                   rows=[saved])
    return ctx, sel_doc, saved

def test_replay_rejects_rule_meta_and_non_int_fields():
    ctx, sel_doc, saved = _selection_fixture()
    assert _compare_rows_for_replay(sel_doc, ctx, '7scenes') == [saved]
    bad = copy.deepcopy(sel_doc); bad['meta']['rule']['weights'][0] = 99
    try: _compare_rows_for_replay(bad, ctx, '7scenes')
    except ValueError: pass
    else: raise AssertionError('tampered rule accepted')
    bad = copy.deepcopy(sel_doc); bad['meta']['n_errors'] = 1
    try: _compare_rows_for_replay(bad, ctx, '7scenes')
    except ValueError: pass
    else: raise AssertionError('n_errors accepted')
    bad = copy.deepcopy(sel_doc); bad['rows'][0]['pool_dense_indices'][0] = 0.0
    try: _compare_rows_for_replay(bad, ctx, '7scenes')
    except ValueError: pass
    else: raise AssertionError('float pool index accepted')
    bad = copy.deepcopy(sel_doc); bad['rows'][0]['selected']['pool_index'] = float(saved['selected']['pool_index'])
    try: _compare_rows_for_replay(bad, ctx, '7scenes')
    except ValueError: pass
    else: raise AssertionError('float selected pool index accepted')

def test_reference_loaders_for_all_dataset_branches():
    for ds in ('7scenes', 'scannet', 'rgbdv2'):
        spec = SPECS[ds]
        if ds == 'rgbdv2':
            dig = read_json(spec['evidence'])['meta']['proposal_file_sha256']
        else:
            dig = {k: sha256_file(v) for k, v in spec['proposal_files'].items()}
        ctx = dict(proposal_digests=dig)
        refs = _load_references(ds, spec, ctx)
        assert len(refs) == 6
        default_ref, da3_ref, ref_path, ref_sha, da3_path, da3_sha = refs
        assert set(SUMMARY_KEYS).issubset(default_ref.keys())
        if ds == 'rgbdv2':
            assert set(da3_ref.keys()) == {'l246', 'l046'}
            assert da3_path != ref_path and da3_sha != ref_sha
        else:
            assert set(SUMMARY_KEYS).issubset(da3_ref.keys())
            assert da3_path == ref_path and da3_sha == ref_sha
        assert Path(ref_path).exists() and Path(da3_path).exists()

def test_eval_result_writer_preserves_complete_dict():
    out_path = OUT / '_unit_test_result.json'
    out = dict(dataset='fixture', meta=dict(complete=True, wall_s=0.1), rows=[1, 2])
    outp = _write_result(str(out_path), out)
    loaded = json.loads(Path(outp).read_text())
    assert isinstance(loaded, dict) and loaded.get('meta', {}).get('complete') is True
    assert loaded.get('rows') == [1, 2]
    Path(outp).unlink()

def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in tests:
        fn(); print('PASS', fn.__name__)
    print('ALL PASS', len(tests))

if __name__ == '__main__':
    main()
