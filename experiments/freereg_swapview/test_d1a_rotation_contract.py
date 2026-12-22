"""Correctness and failure-path tests for D1-A selector/evaluator contracts."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview import d1a_rotation_selector as DS
from experiments.freereg_swapview import eval_full_d1a_rotation as EV
from experiments.freereg_swapview.swapview_common import load_manifest
from experiments.freereg_swapview.eval_full_representation_compare import (
    VARIANT_SPECS, invalid_metric, load_rows, summarize,
)


def _rand_rotation(rng):
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def t_rotation_formula_and_invariances():
    rng = np.random.RandomState(7)
    Ts = []
    for _ in range(4):
        T = np.eye(4); T[:3, :3] = _rand_rotation(rng); T[:3, 3] = rng.normal(size=3)
        Ts.append(T)
    ns = rng.normal(size=(20, 3)); ns /= np.linalg.norm(ns, axis=1, keepdims=True)
    nt = rng.normal(size=(17, 3)); nt /= np.linalg.norm(nt, axis=1, keepdims=True)
    ws = rng.uniform(0.1, 1.0, size=len(ns)); ws /= ws.sum()
    wt = rng.uniform(0.1, 1.0, size=len(nt)); wt /= wt.sum()
    got = DS.rotation_evidence_scores(Ts, ns, ws, nt, wt)
    ref = []
    for T in Ts:
        R = T[:3, :3]
        val = 0.0
        for k in DS.KERNEL_KAPPAS:
            s = 0.0
            for a in range(len(ns)):
                for b in range(len(nt)):
                    dot = float(np.dot(R @ ns[a], nt[b]))
                    s += ws[a] * wt[b] * np.exp(-k * (1.0 - dot * dot))
            val += s
        ref.append(val / len(DS.KERNEL_KAPPAS))
    err = float(np.max(np.abs(got - np.asarray(ref))))
    assert err < 1e-12, err
    # translation invariance
    Ts_t = [T.copy() for T in Ts]
    for T in Ts_t:
        T[:3, 3] = rng.normal(size=3) * 10
    got_t = DS.rotation_evidence_scores(Ts_t, ns, ws, nt, wt)
    assert float(np.max(np.abs(got_t - got))) < 1e-12
    # normal sign flip invariance (all source normals flipped)
    got_flip = DS.rotation_evidence_scores(Ts, -ns, ws, nt, wt)
    assert float(np.max(np.abs(got_flip - got))) < 1e-12
    # relative rotation sensitivity
    Ts_r = [T.copy() for T in Ts]
    Ts_r[0][:3, :3] = _rand_rotation(np.random.RandomState(99))
    got_r = DS.rotation_evidence_scores(Ts_r, ns, ws, nt, wt)
    assert abs(float(got_r[0] - got[0])) > 1e-8
    return dict(max_scalar_diff=err, translation_invariant=True,
                sign_flip_invariant=True, relative_rotation_sensitive=True)


def t_zscore_guard():
    z = DS.zscore_candidates([3.0, 3.0, 3.0])
    assert np.allclose(z, 0.0)
    z2 = DS.zscore_candidates([1.0, 2.0, 3.0])
    assert abs(float(z2.mean())) < 1e-12 and abs(float(z2.std()) - 1.0) < 1e-12
    return True


def t_signed_weights_guard_and_metadata():
    orig_paths = DS.paths
    orig_load = DS._load_normal_cache
    rng = np.random.RandomState(4)
    ns = rng.normal(size=(30, 3)); ns /= np.linalg.norm(ns, axis=1, keepdims=True)
    nt = rng.normal(size=(30, 3)); nt /= np.linalg.norm(nt, axis=1, keepdims=True)
    try:
        DS.paths = lambda dataset, row: dict(base=Path('/dummy_base'))

        def make_load(ws, wt):
            def fake_load(path):
                return (ns, ws) if '/src/' in str(path) else (nt, wt)
            return fake_load

        # near-cancelling signed weights -> guarded rejection
        ws_bad = np.array([1.0] * 15 + [-1.0 + 1e-14] * 15)
        wt_bad = np.array([1.0] * 15 + [-1.0 + 1e-14] * 15)
        DS._load_normal_cache = make_load(ws_bad, wt_bad)
        got_exc = False
        try:
            DS.load_rotation_normals('7scenes', dict(image_file='a.png', cloud_file='b.npy'))
        except ValueError as e:
            got_exc = 'near-zero' in str(e)
        assert got_exc
        # valid slightly signed weights -> accepted, metadata recorded
        ws_ok = np.array([1.0] * 29 + [0.999])
        wt_ok = np.array([1.0] * 30)
        DS._load_normal_cache = make_load(ws_ok, wt_ok)
        norm = DS.load_rotation_normals('7scenes', dict(image_file='a.png', cloud_file='b.npy'))
        assert abs(float(norm['ws'].sum()) - 1.0) < 1e-12
        res = DS.select_d1a_rotation_from_bank(
            [np.eye(4), np.eye(4)], [1.0, 2.0], norm)
        assert res['normal_weights_negative_source'] == 0
        assert res['normal_weights_negative_target'] == 0
        # synthetic signed negative weight accepted and counted
        ws_neg = np.array([1.0] * 29 + [-0.5])
        DS._load_normal_cache = make_load(ws_neg, wt_ok)
        norm2 = DS.load_rotation_normals('7scenes', dict(image_file='a.png', cloud_file='b.npy'))
        assert norm2['negative_weights_source'] > 0
        return dict(near_cancel_rejected=True, signed_negative_recorded=True,
                    abs_sum_ratio_source=float(norm2['signed_sum_abs_ratio_source']))
    finally:
        DS.paths = orig_paths
        DS._load_normal_cache = orig_load


def t_sp_contract_detection():
    sp_rows, _ = load_rows('output/freereg_swapview/structural_ind56_rep_dense_grid_raw.json', 'sp')
    pid = next(iter(sp_rows))
    srep, trep, proxy, ep = VARIANT_SPECS['dense_grid+raw']
    ok = EV._build_sp_contract([pid], sp_rows, srep, trep, proxy, ep, 10)
    assert ok == {}
    row = json.loads(json.dumps(sp_rows[pid]))
    row['candidates'][0]['rank'] = 3
    bad_rank = EV._build_sp_contract([pid], {pid: row}, srep, trep, proxy, ep, 10)
    assert pid in bad_rank
    row2 = json.loads(json.dumps(sp_rows[pid]))
    row2['candidates'][0]['score'] = float('nan')
    bad_score = EV._build_sp_contract([pid], {pid: row2}, srep, trep, proxy, ep, 10)
    assert pid in bad_score
    missing = EV._build_sp_contract([pid], {}, srep, trep, proxy, ep, 10)
    assert pid in missing
    return dict(valid_ok=True, bad_rank_detected=bad_rank[pid],
                bad_score_detected=bad_score[pid], missing_detected=missing[pid])


def t_failure_paths_no_crash():
    empty = EV._safe_summarize({}, [], {})
    c_t0, c_base, checks = EV._metric_checks(empty, empty, empty, 5, 5)
    assert not any(checks.values())
    d = EV._deltas_safe(empty, empty, empty)
    assert all(v is None for sec in d.values() for v in sec.values())
    # all-invalid combinations (RR present 0, continuous None)
    ids = ['a', 'b']; scenes = {'a': 's1', 'b': 's1'}
    bad = {p: invalid_metric('x') for p in ids}
    sb = summarize(bad, ids, scenes)
    c_t0b, c_baseb, checksb = EV._metric_checks(sb, sb, sb, 2, 2)
    assert not all(checksb.values())
    db = EV._deltas_safe(sb, sb, sb)
    assert db['d1a_minus_t0']['RRE_mean'] is None
    return dict(empty_summary_keys=sorted(empty.keys()),
                all_invalid_rr=sb['RR'], all_invalid_rre=sb['RRE_mean'],
                all_invalid_acceptance_checks_false=True, no_crash=True)


def t_d1a_failure_isolated_from_t0():
    man = load_manifest('7scenes')
    anc, _ = load_rows('output/freereg_coarsepose/7scenes/TF_GLOBAL_CONF_ADAP_V2.json', 'anchor')
    sp, _ = load_rows('output/freereg_swapview/structural_ind56_rep_dense_grid_raw.json', 'sp')
    pid = next(iter(sp))
    old_G = EV._G
    old_fn = EV.load_rotation_normals
    try:
        EV._G = dict(dataset='7scenes', man=man, anchor_rows=anc, sp_rows=sp)
        def boom(ds, row, base=None):
            raise RuntimeError('mock rotation channel failure')
        EV.load_rotation_normals = boom
        rec = EV._one_pair(pid)
        assert rec['ok_d5'] is True and rec['ok_d1a'] is False
        assert rec['d5_selection'] is not None and rec['d5_selection'].get('T') is not None
        assert 'mock rotation channel failure' in str(rec['d1a_error'])
        return dict(ok_d5=rec['ok_d5'], ok_d1a=rec['ok_d1a'],
                    d5_T_present=True, d1a_error=rec['d1a_error'])
    finally:
        EV._G = old_G
        EV.load_rotation_normals = old_fn


def t_approved_inputs_and_reference():
    ns = SimpleNamespace(
        pairs_file='output/freereg_swapview/independent_pairs.json',
        sp_candidates='output/freereg_swapview/structural_ind56_rep_dense_grid_raw.json',
        anchor_file='output/freereg_coarsepose/7scenes/TF_GLOBAL_CONF_ADAP_V2.json',
        reference_anchor_d5_json='output/freereg_swapview/anchor_d5_dev56.json',
        baseline_compare_json=None)
    fails, fp = EV._check_approved_inputs('7scenes_dev56_smoke', ns)
    assert fails == []
    ns_bad = SimpleNamespace(**vars(ns))
    ns_bad.reference_anchor_d5_json = 'output/freereg_swapview/full_eval_d1a_rotation_7s.json'
    fails_bad, _ = EV._check_approved_inputs('7scenes_dev56_smoke', ns_bad)
    assert any('sha256 mismatch' in x for x in fails_bad)
    ref, _ = EV._load_reference_t0(str(ROOT / ns.reference_anchor_d5_json))
    assert len(ref) == 56
    pid = next(iter(ref)); sel, met = ref[pid]
    assert EV._check_metric_equal(met, met)
    met_bad = dict(met); met_bad['RRE'] = float(met['RRE']) + 1e-3
    assert not EV._check_metric_equal(met_bad, met)
    return dict(approved_ok=True, wrong_hash_rejected=True,
                reference_rows=len(ref), metric_parity_detects_mismatch=True)



def t_joint_checker_detects_tampering():
    from experiments.freereg_swapview import check_d1a_joint_acceptance as JC
    # use smallest existing full? build synthetic meta with current code fingerprints
    import hashlib
    meta = dict(selector_contract=dict(JC.EXPECTED_CONTRACT), code_fingerprints={})
    for key, rel in [('d1a_rotation_selector', 'experiments/freereg_swapview/d1a_rotation_selector.py'),
                     ('anchor_d5_selector', 'experiments/freereg_swapview/anchor_d5_selector.py'),
                     ('eval_full_d1a_rotation', 'experiments/freereg_swapview/eval_full_d1a_rotation.py'),
                     ('structure_representations', 'experiments/freereg_swapview/structure_representations.py')]:
        meta['code_fingerprints'][key] = dict(sha256=hashlib.sha256((ROOT / rel).read_bytes()).hexdigest())
    good = JC._contract_problems(meta)
    assert good == []
    bad_lam = json.loads(json.dumps(meta)); bad_lam['selector_contract']['lambda_rot'] = 999.0
    p1 = JC._contract_problems(bad_lam)
    assert any('contract_mismatch:lambda_rot' in x for x in p1)
    bad_hash = json.loads(json.dumps(meta))
    bad_hash['code_fingerprints']['d1a_rotation_selector']['sha256'] = '0' * 64
    p2 = JC._contract_problems(bad_hash)
    assert any('code_fingerprint_mismatch:d1a_rotation_selector' in x for x in p2)
    return dict(good_no_problems=True, tampered_lambda_detected=p1,
                tampered_hash_detected=p2)


def t_val_confirmation_approved_inputs_and_cache_manifest():
    ns = SimpleNamespace(
        pairs_file='output/freereg_coarsepose/manifests/7scenes_val_subset300_overlap50.json',
        sp_candidates='output/freereg_swapview/val_confirm_sp_rep_dense_grid_raw.json',
        anchor_file='output/freereg_swapview/d1a_val_confirm/anchor_tf_global_v2_val.json',
        baseline_compare_json='output/freereg_swapview/d1a_val_confirm/compare_val_overlap50_agreement_v2_anchor.json',
        cache_manifest='output/freereg_swapview/d1a_val_confirm/cache_manifest.json',
        reference_anchor_d5_json=None)
    fails, fp = EV._check_approved_inputs('7scenes_val_confirmation', ns)
    assert fails == [], fails
    cf, cm = EV._verify_cache_manifest(ns.cache_manifest, 'output/freereg_swapview/d1a_val_confirm/base', 244, 246)
    assert cf == [] and cm['passed'] and cm['n_checked'] == 490, (cf, cm)
    ns_bad = SimpleNamespace(**vars(ns))
    ns_bad.sp_candidates = 'output/freereg_swapview/full_eval_d1a_rotation_7s.json'
    fails_bad, _ = EV._check_approved_inputs('7scenes_val_confirmation', ns_bad)
    assert any('sha256 mismatch' in x for x in fails_bad)
    return dict(val_inputs_approved=True, cache_manifest_passed=cm,
                wrong_val_sp_rejected=True)

def main():
    tests = [
        ('rotation_formula_and_invariances', t_rotation_formula_and_invariances),
        ('zscore_guard', t_zscore_guard),
        ('signed_weights_guard_and_metadata', t_signed_weights_guard_and_metadata),
        ('sp_contract_detection', t_sp_contract_detection),
        ('failure_paths_no_crash', t_failure_paths_no_crash),
        ('d1a_failure_isolated_from_t0', t_d1a_failure_isolated_from_t0),
        ('approved_inputs_and_reference', t_approved_inputs_and_reference),
        ('joint_checker_detects_tampering', t_joint_checker_detects_tampering),
        ('val_confirmation_approved_inputs_and_cache_manifest', t_val_confirmation_approved_inputs_and_cache_manifest),
    ]
    out = {}
    for name, fn in tests:
        out[name] = fn()
        print('PASS', name)
    out['all_passed'] = True
    p = ROOT / 'output/freereg_swapview/d1a_rotation_correctness_tests.json'
    json.dump(out, open(p, 'w'), indent=1)
    print('SAVED', p)


if __name__ == '__main__':
    main()
