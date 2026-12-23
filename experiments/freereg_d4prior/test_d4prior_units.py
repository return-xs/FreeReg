"""Unit tests for D4-PriorFusion (no GT; fast representation/selection checks)."""
import copy, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import experiments.freereg_d4prior.d4prior_common as C
from experiments.freereg_swapview.structural_prior_proposal import correlation_peaks


def test_oriented_normals_and_weights():
    P = np.array([[0., 0., 2.], [0., 0., -2.], [1., 0., 0.]])
    N = np.array([[0., 0., 1.], [0., 0., 1.], [0., 0., 0.]])
    U = C._oriented_unit_normals(P, N)
    assert U.shape == (2, 3)
    assert np.allclose(U[0], [0, 0, -1])  # toward camera origin
    assert np.allclose(U[1], [0, 0, 1])   # -2 z: dot<0 already
    w = C._prior_local_weights(np.array([-1.0, 2.0, 3.0]))
    assert np.allclose(w, np.array([0.0, 0.4, 0.6]))
    try:
        C._prior_local_weights(np.zeros(3)); raise AssertionError('expected error')
    except C.StageError:
        pass


def test_correlation_translation_sign():
    rng = np.random.RandomState(0)
    Xs = rng.uniform(-1, 1, (250, 3))
    Ns = rng.normal(size=(250, 3)); Ns /= np.linalg.norm(Ns, axis=1, keepdims=True)
    R = Rot.from_rotvec([0.2, -0.3, 0.1]).as_matrix()
    t = np.array([0.4, -0.2, 0.3])
    Xt = Xs @ R.T + t; Nt = Ns @ R.T
    w = np.ones(250) / 250.0
    vals, peaks = correlation_peaks(R, Xs, w, Ns, Xt, w, Nt)
    assert len(peaks) > 0
    assert np.min(np.linalg.norm(peaks - t, axis=1)) < 1e-9


def test_random_prior_deterministic():
    X1 = C._random_prior_x(20, seed=7)
    X2 = C._random_prior_x(20, seed=7)
    assert X1.shape == (20, 6) and np.isfinite(X1).all()
    assert np.array_equal(X1, X2)
    assert np.all(np.abs(X1[:, :3]) <= np.pi + 1e-12)
    assert np.all(np.abs(X1[:, 3:]) <= 2.0 + 1e-12)


def test_dedup_and_d5_tie_order():
    I = np.eye(4)
    T2 = I.copy(); T2[0, 3] = 0.1
    Ts = [I, I.copy(), T2, T2.copy()]
    U, kept_idx = C._dedup_Ts(Ts)
    assert len(U) == 2 and kept_idx == [0, 2]
    # synthetic constant score? test real D5 selects first on exact duplicate
    rng = np.random.RandomState(3)
    P = rng.normal(size=(20, 3)); P[:, 2] = np.abs(P[:, 2]) + 1
    N = rng.normal(size=(20, 3)); N /= np.linalg.norm(N, axis=1, keepdims=True)
    w = np.ones(20) / 20
    Q = P.copy(); NQ = N.copy()
    T_out, meta = C.d5_select([I, I.copy()], P, N, w, Q, NQ, w)
    assert meta['n_candidates'] == 1 and meta['selected_index'] == 0
    assert np.array_equal(T_out, I)


def test_invalid_pose_rejected():
    try:
        C._dedup_Ts([np.ones((4, 4))]); raise AssertionError('expected invalid T')
    except C.StageError:
        pass


def test_manifest_loader_rejects_gt_fields():
    mp, rows = C.load_inference_manifest('7scenes')
    assert len(rows) == 2629 and set(rows[0]) == set(C.DATASETS['7scenes']['fields'])
    bad = dict(name='bad', dataset='7scenes_val', n_pairs=322, pairs=[])
    row0 = dict(rows[0])
    for i in range(322):
        r = dict(row0); r['pair_id'] = '../escape' if i == 0 else f'pair_ok_{i}'
        bad['pairs'].append(r)
    td = C.OUT / 'test_tmp_manifest.json'
    td.write_text(json.dumps(bad))
    try:
        try:
            C.load_inference_manifest('7scenes_val', td)
            raise AssertionError('expected unsafe pair_id rejection')
        except ValueError:
            pass
    finally:
        if td.exists(): td.unlink()
    try:
        C.load_inference_manifest('7scenes', C.ROOT / 'output/freereg_coarsepose/manifests/7scenes_val_subset300_overlap50.json')
        # wrong n_pairs (2629 expected, 322 actual) and/or forbidden fields
        raise AssertionError('expected rejection')
    except ValueError:
        pass
    mpv, rowsv = C.load_inference_manifest('7scenes_val')
    assert len(rowsv) == 322 and set(rowsv[0]) == set(C.DATASETS['7scenes_val']['fields'])
    mpd, rowsd = C.load_inference_manifest('7scenes_dev28')
    assert len(rowsd) == 28


def test_output_path_guard():
    p = C.ensure_output_path(C.OUT / 'smoke')
    assert str(p).startswith(str(C.OUT.resolve()))
    try:
        C.ensure_output_path(Path('/tmp/forbidden'))
        raise AssertionError('expected path rejection')
    except ValueError:
        pass


def test_runner_schema_validation():
    from experiments.freereg_d4prior import run_pose_d4prior as R
    mp, rows = C.load_inference_manifest('7scenes')
    row = rows[0]
    fp = C.pair_fingerprints('7scenes', row, C.sha256_file(mp))
    T = np.eye(4)
    rec = dict(pair_id=row['pair_id'], scene=row['scene'], status='ok', T=T,
               arm='D4_MAIN', selected_index=0, selected_score=0.1,
               n_candidates=3, fingerprint=fp, T_sha256=R.pose_sha256(T))
    ok, why = R._validate_success_payload(rec, row, fp, 'D4_MAIN')
    assert ok, why
    bad = copy.deepcopy(rec); bad['selected_index'] = 3
    ok2, why2 = R._validate_success_payload(bad, row, fp, 'D4_MAIN')
    assert not ok2
    bad2 = copy.deepcopy(rec); bad2['arm'] = 'D4_BASE'
    ok3, why3 = R._validate_success_payload(bad2, row, fp, 'D4_MAIN')
    assert not ok3


def test_all_arms_prior_modes_build_without_extra_fields():
    mp, rows = C.load_inference_manifest('7scenes')
    inp = C.parse_inputs('7scenes', rows[0])
    Ps, NPs, ws = C._load_struct_cache(inp['paths']['src_cache'], 'src')
    Pt, NPt, wt = C._load_struct_cache(inp['paths']['tgt_cache'], 'tgt')
    X, meta = C.build_prior_poses(Ps, NPs, ws, Pt, NPt, wt, 'D4_INIT_RAND')
    assert X.shape == (64 * 8, 6) and meta['kind'] == 'random'
    # lightweight normal/norot prior: only check shapes/determinism
    X1, m1 = C.build_prior_poses(Ps, NPs, ws, Pt, NPt, wt, 'D4_PRIOR_NOROT')
    assert X1.ndim == 2 and X1.shape[1] == 6 and np.isfinite(X1).all()
    X2, m2 = C.build_prior_poses(Ps, NPs, ws, Pt, NPt, wt, 'D4_PRIOR_NOFFT')
    assert X2.shape[0] == 64 * 8 and m2['translation_prior'] == 'random'
    assert np.isfinite(X2).all()


def test_normal_alignment_with_zero_normal():
    P = np.array([[0., 0., 2.], [0., 0., -2.], [1., 0., 0.]])
    N = np.array([[0., 0., 1.], [0., 0., 1.], [0., 0., 0.]])
    U, ok = C._oriented_unit_normals_full(P, N)
    assert U.shape == P.shape and ok.tolist() == [True, True, False]
    assert np.allclose(U[2], [0, 0, 0])


def test_user_goal_in_overall_gate():
    from experiments.freereg_d4prior import eval_d4prior as E
    new = {k: 1.0 for k in E.SUMMARY_KEYS}
    new.update(RR=0.53, RRE_mean=1.0, RRE_median=1.0, RTE_mean=1.0,
               RTE_median=1.0, bad_pose_rate=0.1, bad_pose_total=1,
               n_valid_pairs=10, per_scene=[{'n_valid': 1}])
    default = dict(new)
    da3 = dict(new); da3['RR'] = 0.5
    c = E._checks(new, default, da3, '7scenes')
    assert c['user_rr_goal_met'] is False
    assert c['all_required_and_regression_checks_pass'] is False
    new2 = dict(new); new2['RR'] = 0.5424
    c2 = E._checks(new2, default, da3, '7scenes')
    assert c2['user_rr_goal_met'] is True
    assert c2['all_required_and_regression_checks_pass'] is True


def test_merge_poses_smoke_roundtrip():
    from experiments.freereg_d4prior import run_pose_d4prior as R
    mp, rows = C.load_inference_manifest('7scenes_dev28')
    row = rows[0]
    msha = C.sha256_file(mp)
    fp = C.pair_fingerprints('7scenes_dev28', row, msha)
    td = C.OUT / 'test_tmp_merge'
    rdir = td / 'pair_results' / '7scenes_dev28' / 'D4_BASE'
    rdir.mkdir(parents=True, exist_ok=True)
    T = np.eye(4)
    rec = dict(pair_id=row['pair_id'], scene=row['scene'], status='ok', T=T,
               arm='D4_BASE', selected_index=0, selected_score=0.1,
               n_candidates=1, prior_meta={'kind': 'none'},
               n_prior_hypotheses=0, stage_timing_s={}, wall_s=0.1,
               fingerprint=fp, T_sha256=R.pose_sha256(T))
    C.atomic_write_json(rdir / f"{row['pair_id']}.json", rec)
    try:
        outp, doc = R.merge_poses('7scenes_dev28', rows[:1], td, mp, msha, 'D4_BASE',
                                  limit=1, allow_complete=False, n_reused=0,
                                  n_new=1, jobs=1)
        assert doc['meta']['subset'] is True and doc['meta']['complete'] is False
        assert len(doc['rows']) == 1 and doc['rows'][0]['status'] == 'ok'
        assert outp.name == 'dev28_D4_BASE_poses.json'
    finally:
        import shutil
        shutil.rmtree(td, ignore_errors=True)


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t(); print('PASS', t.__name__)
    print('ALL', len(tests), 'PASS')
