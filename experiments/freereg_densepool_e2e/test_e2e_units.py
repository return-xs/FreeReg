"""CPU unit tests for E2E-DensePool-Mdual inference/evaluation helpers."""
from __future__ import annotations
import copy, json, os, shutil, sys, time
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
EXP = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import experiments.freereg_densepool_e2e.e2e_common as EC
from experiments.freereg_densepool_e2e.e2e_common import (
    DATASETS, FILE_PREFIX, OUT, SELECTOR_ORDER, SELECTOR_WEIGHTS, K7,
    load_inference_manifest, parse_inputs, numeric_dedup, zscore_population,
    m_dual_select, valid_T, code_fingerprint, atomic_write_json, sha256_json,
    pair_fingerprints, pair_stat_fingerprint, validate_selection_fields,
)
from experiments.freereg_densepool_e2e.eval_e2e import (
    EVAL_SPECS, SUMMARY_KEYS, _checks, _delta, load_references,
    _validate_pose_before_gt,
)
from experiments.freereg_densepool_e2e.summarize_crossds import _close
from experiments.freereg_densepool_e2e.audit_equivalence import (
    _max_abs_strict, _independent_dedup,
)
from experiments.freereg_densepool_e2e.run_pose_e2e import (
    merge_poses, _validate_success_payload, pose_sha256, _run_task_pool,
)


def test_manifest_schemas_and_input_adapter():
    expected_counts = {'7scenes': 2629, 'scannet': 551, 'rgbdv2': 231}
    for ds in DATASETS:
        path, rows = load_inference_manifest(ds)
        assert len(rows) == expected_counts[ds]
        assert set(rows[0].keys()) == set(DATASETS[ds]['fields'])
        inp = parse_inputs(ds, rows[0])
        K = inp['K']
        assert K.shape == (3, 3) and np.isfinite(K).all() and K[0, 0] > 0 and K[1, 1] > 0
        if ds == '7scenes':
            assert np.allclose(K, K7)
        for k in ('da3', 'src_cache', 'tgt_cache', 'target_cloud'):
            assert inp['paths'][k].is_file(), (ds, k)


def test_numeric_dedup_and_se3_validation():
    T0 = np.eye(4); Tdup = np.eye(4); T1 = np.eye(4); T1[0, 3] = 0.3
    kept, dup = numeric_dedup([T0, Tdup, T1, Tdup.copy()])
    assert kept == [0, 2] and dup == [None, 0, None, 0]
    bad = np.eye(4); bad[0, 0] = 2.0
    assert not valid_T(bad)
    try:
        numeric_dedup([bad])
    except ValueError:
        pass
    else:
        raise AssertionError('invalid T accepted by dedup')


def test_zscore_and_mdual_manual_and_tie():
    assert np.allclose(zscore_population([5.0, 5.0, 5.0]), 0.0)
    z = zscore_population([1.0, 2.0, 3.0])
    assert np.allclose(z, [-1.224744871391589, 0.0, 1.224744871391589], atol=1e-12)
    base = [0.0, 1.0, 2.5, 4.0, 7.0]
    ch = {k: [float(x) for x in np.roll(base, j * 2)]
          for j, k in enumerate(SELECTOR_ORDER)}
    ch['raw_edge_cd'] = [0.0, 5.0, -1.0, 2.0, 1.0]
    ch['fill_edge_cd'] = [-2.0, 1.0, 4.0, 0.0, 3.0]
    bi, scores, zs = m_dual_select(ch)
    manual = np.zeros(5)
    for k, w in zip(SELECTOR_ORDER, SELECTOR_WEIGHTS):
        manual += float(w) * zscore_population(ch[k])
    assert np.allclose(scores, manual)
    assert bi == int(np.argmax(manual))
    # all constant channels -> all z=0 -> first index (anchor) wins tie
    flat = {k: [1.0, 1.0, 1.0] for k in SELECTOR_ORDER}
    bi2, sc2, z2 = m_dual_select(flat)
    assert bi2 == 0 and np.allclose(sc2, 0.0)
    # missing/short/nonfinite channels rejected
    bad = copy.deepcopy(ch); bad['rot'] = [1.0]
    try: m_dual_select(bad)
    except ValueError: pass
    else: raise AssertionError('bad channel length accepted')
    bad = copy.deepcopy(ch); bad['nn'][0] = float('nan')
    try: m_dual_select(bad)
    except ValueError: pass
    else: raise AssertionError('nonfinite channel accepted')


def test_reference_loader_and_checks():
    refs_ok = []
    for ds in ('7scenes', 'scannet', 'rgbdv2'):
        default_ref, da3_ref, ref_path, ref_sha, da3_path, da3_sha = load_references(ds)
        assert set(SUMMARY_KEYS).issubset(default_ref.keys())
        if ds == 'rgbdv2':
            assert set(da3_ref.keys()) == {'l246', 'l046'}
        else:
            assert set(SUMMARY_KEYS).issubset(da3_ref.keys())
        refs_ok.append(ds)
    assert len(refs_ok) == 3
    base = {k: 1.0 for k in SUMMARY_KEYS}
    base.update(n_valid_pairs=10, bad_pose_total=2, bad_pose_rate=0.2,
                RR=0.7, per_scene=[{'n_valid': 10}])
    ref = {k: base[k] for k in SUMMARY_KEYS}
    da3 = dict(ref, RR=0.6)
    c = _checks(base, base, da3, '7scenes')
    assert c['RR_gt_DA3'] and c['all_required_and_regression_checks_pass']
    worse = dict(base, RRE_median=base['RRE_median'] + 0.01)
    c2 = _checks(worse, base, da3, '7scenes')
    assert not c2['nonworse_default']['RRE_median'] and not c2['all_required_and_regression_checks_pass']
    da3b = {'l246': dict(ref, RR=0.6), 'l046': dict(ref, RR=0.75)}
    cand = dict(base, RR=0.7)
    c3 = _checks(cand, base, da3b, 'rgbdv2')
    assert c3['RR_gt_DA3_l246'] and not c3['RR_gt_DA3_l046'] and not c3['RR_gt_both_DA3']


def test_fingerprint_and_atomic_write():
    fp1, env = code_fingerprint()
    fp2, _ = code_fingerprint()
    assert fp1 == fp2 and len(fp1) == 64
    assert 'numpy' in env and 'code' in env and env['selector_weights'] == list(SELECTOR_WEIGHTS)
    p = OUT / '_unit_atomic.json'
    atomic_write_json(p, {'a': [1, 2], 'b': 'ok'})
    assert json.loads(p.read_text()) == {'a': [1, 2], 'b': 'ok'}
    p.unlink()


def test_merge_poses_complete_and_failure_semantics():
    _p, all_rows = load_inference_manifest('scannet')
    rows = all_rows[:2]
    manifest_sha = 'c' * 64
    d = OUT / '_unit_merge'
    if d.exists(): shutil.rmtree(d)
    rdir = d / 'pair_results' / 'scannet'; rdir.mkdir(parents=True)
    T = np.eye(4)
    def mkrec(row):
        fp = pair_fingerprints('scannet', row, manifest_sha)
        pid = row['pair_id']
        return dict(pair_id=pid, scene=row['scene'], status='ok', T=T.tolist(),
                    T_sha256=pose_sha256(T), selected_candidate_id=f'{pid}|anchor|r0',
                    selected_source='anchor', selected_rank=0, selected_index=0,
                    selected_score=0.0, pool_size_raw=13, pool_size_unique=13,
                    stream_counts=dict(anchor=1, d4=4, sp_raw=4, sp_filled=4),
                    fingerprint=fp)
    recs = {r['pair_id']: mkrec(r) for r in rows}
    for pid, rec in recs.items():
        atomic_write_json(rdir / f'{pid}.json', rec)
    outp, doc = merge_poses('scannet', rows, d, ROOT / 'x.json', manifest_sha, wall_s=1.0, debug=False)
    assert doc['meta']['complete'] is True and doc['meta']['n_success'] == 2
    # error row -> incomplete, explicit error fields preserved
    pid2 = rows[1]['pair_id']
    atomic_write_json(rdir / f'{pid2}.json', dict(pair_id=pid2, scene=rows[1]['scene'], status='error',
                                                   T=None, error_stage='anchor', error='boom', wall_s=0.5))
    outp, doc = merge_poses('scannet', rows, d, ROOT / 'x.json', manifest_sha, wall_s=1.0, debug=False)
    assert doc['meta']['complete'] is False and doc['meta']['n_errors'] == 1
    assert doc['rows'][1]['status'] == 'error' and doc['rows'][1]['error_stage'] == 'anchor'
    # missing file -> n_missing explicit
    (rdir / f'{pid2}.json').unlink()
    outp, doc = merge_poses('scannet', rows, d, ROOT / 'x.json', manifest_sha, wall_s=1.0, debug=False)
    assert doc['meta']['n_missing'] == 1 and doc['rows'][1]['status'] == 'missing'
    # extra pair file rejected
    atomic_write_json(rdir / 'extra.json', dict(pair_id='extra', status='ok', T=T.tolist()))
    try:
        merge_poses('scannet', rows, d, ROOT / 'x.json', manifest_sha, wall_s=1.0, debug=False)
    except ValueError:
        pass
    else:
        raise AssertionError('extra pair result file accepted')
    shutil.rmtree(d)



def test_fingerprint_includes_k_and_new_dependencies():
    fp0, env = code_fingerprint()
    assert 'experiments/freereg_biedge/edge_depth_v2.py' in env['code']
    assert 'experiments/freereg_biedge/baseline_fixes.py' in env['code']
    _p, rows = load_inference_manifest('scannet')
    row = rows[0]
    manifest_sha = 'a' * 64
    f1 = pair_fingerprints('scannet', row, manifest_sha)
    s1 = pair_stat_fingerprint('scannet', row, manifest_sha)
    assert len(f1['K_sha256']) == 64 and f1['K_sha256'] == s1['K_sha256']
    assert isinstance(f1['content_sha256'].get('intrinsics'), str)
    assert len(f1['content_sha256']['intrinsics']) == 64
    assert isinstance(s1['stat_fingerprint'], str) and len(s1['stat_fingerprint']) == 64
    orig = EC.np.loadtxt
    try:
        def fake_loadtxt(path, *a, **k):
            return orig(path, *a, **k) * 1.1
        EC.np.loadtxt = fake_loadtxt
        # preserve other np attributes; revert after fingerprint
        f2 = pair_fingerprints('scannet', row, manifest_sha)
        s2 = pair_stat_fingerprint('scannet', row, manifest_sha)
    finally:
        EC.np.loadtxt = orig
    assert f2['K_sha256'] != f1['K_sha256']
    assert f2['input_fingerprint'] != f1['input_fingerprint']
    assert s2['stat_fingerprint'] != s1['stat_fingerprint']


def test_merge_rejects_stale_fingerprint_and_temp_ignored():
    _p, rows = load_inference_manifest('scannet')
    row = rows[0]; pid = row['pair_id']; manifest_sha = 'b' * 64
    fp = pair_fingerprints('scannet', row, manifest_sha)
    d = OUT / '_unit_merge_e2e'
    if d.exists(): shutil.rmtree(d)
    rdir = d / 'pair_results' / 'scannet'; rdir.mkdir(parents=True)
    T = np.eye(4)
    rec = dict(pair_id=pid, scene=row['scene'], status='ok', T=T.tolist(),
               T_sha256=pose_sha256(T), selected_candidate_id=f'{pid}|anchor|r0',
               selected_source='anchor', selected_rank=0, selected_index=0,
               selected_score=0.0, pool_size_raw=13, pool_size_unique=13,
               stream_counts=dict(anchor=1, d4=4, sp_raw=4, sp_filled=4),
               fingerprint=fp)
    ok, why = _validate_success_payload(rec, row, fp, need_debug=False)
    assert ok, why
    atomic_write_json(rdir / f'{pid}.json', rec)
    atomic_write_json(rdir / f'{pid}.json.tmp999', {'x': 1})  # temp ignored
    outp, doc = merge_poses('scannet', [row], d, ROOT / 'm.json', manifest_sha,
                            limit=1, wall_s=0.0, debug=False)
    assert doc['meta']['n_success'] == 1 and doc['meta']['complete'] is False
    bad = copy.deepcopy(rec); bad['fingerprint']['input_fingerprint'] = '0' * 64
    atomic_write_json(rdir / f'{pid}.json', bad)
    try:
        merge_poses('scannet', [row], d, ROOT / 'm.json', manifest_sha,
                    limit=1, wall_s=0.0, debug=False)
    except ValueError:
        pass
    else:
        raise AssertionError('stale fingerprint result accepted by merge')
    shutil.rmtree(d)


def test_strict_finite_helpers_and_pose_binding_reject():
    for fn in (lambda: _close(float('nan'), 0.0, 'nan'),
               lambda: _close(0.0, float('inf'), 'inf'),
               lambda: _max_abs_strict([1.0, float('nan')], [1.0, 1.0], 'nan')):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError('nonfinite comparison accepted')
    for bad in ([np.eye(4), np.diag([2.0, 1.0, 1.0, 1.0])],):
        try:
            _independent_dedup(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid T accepted by audit dedup')
    p = OUT / '_unit_bad_pose.json'
    atomic_write_json(p, dict(meta=dict(dataset='rgbdv2', architecture='WRONG'),
                              rows=[]))
    try:
        _validate_pose_before_gt('rgbdv2', p)
    except ValueError:
        pass
    else:
        raise AssertionError('wrong architecture pose accepted')
    finally:
        if p.exists(): p.unlink()


def _crash_worker(dataset, row, manifest_sha, debug, code_fp, result_path):
    # Simulate a worker dying while writing a partial result; no IPC payload.
    Path(str(result_path) + '.tmp').write_text('{"partial":')
    os._exit(7)


def test_selection_schema_boundaries_and_worker_death_detection():
    pid = 'pair_x'
    base = dict(pair_id=pid, scene='s', selected_source='anchor', selected_rank=0,
                selected_candidate_id=f'{pid}|anchor|r0', selected_index=0,
                selected_score=0.0, pool_size_raw=13, pool_size_unique=12,
                stream_counts=dict(anchor=1, d4=4, sp_raw=4, sp_filled=4))
    assert validate_selection_fields(base, pid) is True
    bads = []
    b = copy.deepcopy(base); b['selected_index'] = 99999; bads.append(b)
    b = copy.deepcopy(base); b['selected_rank'] = 999; b['selected_candidate_id'] = f'{pid}|anchor|r999'; bads.append(b)
    b = copy.deepcopy(base); b['pool_size_raw'] = 1; b['pool_size_unique'] = 99; bads.append(b)
    b = copy.deepcopy(base); b['stream_counts']['anchor'] = True; bads.append(b)
    b = copy.deepcopy(base); b['stream_counts']['d4'] = 4.0; bads.append(b)
    b = copy.deepcopy(base); b['stream_counts']['sp_raw'] = '4'; bads.append(b)
    b = copy.deepcopy(base); b['pool_size_raw'] = 14; bads.append(b)
    for i, bad in enumerate(bads):
        try:
            validate_selection_fields(bad, pid)
        except ValueError:
            pass
        else:
            raise AssertionError(f'bad selection schema {i} accepted')
    d = OUT / '_unit_worker_death'
    if d.exists(): shutil.rmtree(d)
    rdir = d / 'pair_results' / 'scannet'; rdir.mkdir(parents=True)
    t0 = time.time()
    err, ndone = _run_task_pool('scannet', [{'pair_id': 'px', 'scene': 's'}], '0' * 64,
                                False, 1, rdir, worker_target=_crash_worker)
    elapsed = time.time() - t0
    assert err is not None and ndone == 0 and elapsed < 15.0, (err, ndone, elapsed)
    shutil.rmtree(d)


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in tests:
        fn(); print('PASS', fn.__name__)
    print('ALL PASS', len(tests))


if __name__ == '__main__':
    main()
