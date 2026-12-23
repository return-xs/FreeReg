"""Unit/regression tests for MVF-D4D5 clean architecture."""
import copy, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import experiments.freereg_mvf_d4d5.mvf_common as M


def test_zscore_ddof0_const_and_eps():
    z = M.zscore_pool([5.0, 5.0, 5.0], np.array([0, 1, 2]))
    assert np.allclose(z, 0.0)
    z2 = M.zscore_pool([1.0, 2.0, 3.0], np.array([0, 1, 2]))
    assert abs(z2.mean()) < 1e-12 and abs(z2.std(ddof=0) - 1.0) < 1e-12
    eps = M.ZSCORE_STD_EPS
    # std slightly below eps -> zeros; above -> finite standardized
    assert np.allclose(M.zscore_pool([0.0, 1e-13], np.array([0, 1])), 0.0)
    assert np.isfinite(M.zscore_pool([0.0, 1e-8], np.array([0, 1]))).all()


def test_four_family_formula_equals_expanded():
    ev, _p, _rows, _maps, _mp, _sha = M.load_validated_evidence('7scenes')
    for r in ev['rows'][:20]:
        assert M.verify_algebra_equivalence(r) < 1e-10
        out = M.compute_d5_mvf(r)
        assert len(out['scores']) == len(r['pool_unique_indices'])
        assert np.isfinite(out['scores']).all()


def test_full_equivalence_and_validation_both_datasets():
    for ds in ('7scenes', 'scannet'):
        ev, _p, rows, maps, _mp, _sha = M.load_validated_evidence(ds)
        ev_by = {r['pair_id']: r for r in ev['rows']}
        mism = 0; maxalg = 0.0
        for r in rows:
            er = ev_by[r['pair_id']]
            maxalg = max(maxalg, M.verify_algebra_equivalence(er))
            sel = M.select_row(er, maps)
            old = er['selections']['pool_unique']['M_dual']
            if sel['raw_pool_index'] != int(old['pool_index']) or sel['candidate_id'] != old['candidate_id']:
                mism += 1
        assert mism == 0
        assert maxalg < 1e-10


def test_reject_duplicate_evidence_pair():
    ev, _p, rows, maps, _mp, _sha = M.load_validated_evidence('scannet')
    bad = list(ev['rows'])
    bad[-1] = copy.deepcopy(bad[0])
    try:
        M.validate_evidence_rows(bad, rows, maps)
        raise AssertionError('expected duplicate pair rejection')
    except ValueError:
        pass


def test_reject_corrupt_row_contracts():
    ev, _p, rows, maps, _mp, _sha = M.load_validated_evidence('scannet')
    er = ev['rows'][0]; pid = er['pair_id']; scene = rows[0]['scene']
    # wrong candidate_id
    b = copy.deepcopy(er); b['candidate_ids'] = list(b['candidate_ids']); b['candidate_ids'][0] = 'bad'
    try:
        M.validate_evidence_row(b, maps, pid, scene, None); raise AssertionError('bad candidate_id accepted')
    except ValueError:
        pass
    # missing pose_hashes
    b = copy.deepcopy(er); b.pop('pose_hashes')
    try:
        M.validate_evidence_row(b, maps, pid, scene, None); raise AssertionError('missing hashes accepted')
    except ValueError:
        pass
    # float pool index
    b = copy.deepcopy(er); b['pool_unique_indices'] = list(b['pool_unique_indices']); b['pool_unique_indices'][0] = 0.5
    try:
        M.validate_evidence_row(b, maps, pid, scene, None); raise AssertionError('float pool index accepted')
    except ValueError:
        pass
    # non-contiguous / wrong pool order
    b = copy.deepcopy(er); b['pool_unique_indices'] = list(b['pool_unique_indices']); b['pool_unique_indices'][0], b['pool_unique_indices'][1] = b['pool_unique_indices'][1], b['pool_unique_indices'][0]
    try:
        M.validate_evidence_row(b, maps, pid, scene, None); raise AssertionError('bad pool order accepted')
    except ValueError:
        pass


def test_nan_rejected_and_tie_first():
    ev, _p, rows, maps, _mp, _sha = M.load_validated_evidence('scannet')
    er = copy.deepcopy(ev['rows'][0])
    b = copy.deepcopy(er); b['d5'] = list(b['d5']); b['d5'][int(b['pool_unique_indices'][0])] = float('nan')
    try:
        M.compute_d5_mvf(b); raise AssertionError('NaN accepted')
    except ValueError:
        pass
    # all channels constant over pool => zero scores => first pool candidate wins
    b = copy.deepcopy(er)
    n = len(er['d5'])
    for k in ('d5', 'rot', 'nn'):
        b[k] = [1.0] * n
    for k in ('raw', 'fill'):
        b[k] = {'normal_dot': [1.0] * n, 'edge_cd': [1.0] * n}
    sel = M.select_row(b, maps)
    assert sel['raw_pool_index'] == int(er['pool_unique_indices'][0])
    assert sel['pool_rank'] == 0


def test_views_and_weights():
    assert M.VIEWS['source'] == ('S_dense', 'S_cache')
    assert M.VIEWS['target'] == ('T_obs', 'T_fill')
    assert M.WEIGHTS == dict(E_D5=3.0, G=4.0, E_rot=2.0, E_nn=1.0)


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t(); print('PASS', t.__name__)
    print('ALL', len(tests), 'PASS')
