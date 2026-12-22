"""Unit/regression tests for RGBDScenesV2 R0 contracts (synthetic only).

Covers whitelist isolation, fixed-denominator metrics/invalid handling,
unequal scene macro, pose direction, anchor/D4 worker dtype/params, strict
proposal binding (errors/reorder/pose swap/representation/row meta), frozen
bank/method replay, dedup/underfill/tie, empty-bank oracle denominator, and a
synthetic 231-pair end-to-end diagnosis loop (including T=None default).
"""
from __future__ import annotations
import json, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_rgbdv2.rgbdv2_common import (
    sanitized_row, pose_sha256, sha256_file,
)
from experiments.freereg_rgbdv2.rgbdv2_binding import (
    load_proposal_bundle, validate_selection_binding, EXPECTED_METHODS,
    EXPECTED_SP_REPS, _stream_ts, COMP_KEYS, SP_ALG_VERSION, SP_SYSTEM_VERSION,
    _check_sp_row_meta,
)
from experiments.freereg_swapview.structure_representations import source_branch_views
from experiments.freereg_rgbdv2.rgbdv2_provenance import (
    expected_tgt_cache_meta, verify_tgt_caches_for_rows, target_inputs_sha256,
)
from experiments.freereg_rgbdv2.eval_rgbdv2 import _summarize, _paired, _invalid_metric
from experiments.freereg_rgbdv2.diag_rgbdv2_r0 import _oracle_for_indices
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair, valid_T
from experiments.freereg_swapview.analyze_global_trajectory import _S4, _cand_metrics
from experiments.freereg_d1d.d1d_multievidence_selector import build_fixed_budget_bank
from experiments.freereg_multirep.multirep_diag import build_roundrobin_bank, pose_dedup_lists, select_candidate


def test_whitelist_and_pose_hash():
    row = dict(pair_id='p', scene='s', image_file='i.png', depth_file='d.png',
               cloud_file='c.npy', target_cloud='/x/c.npy', intrinsics='/x/K.txt',
               source_rgb='/x/i.png', source_depth_gt='/x/d.png',
               overlap=0.9, source_pose=[[0,0,0,0]], target_pose=[[0,0,0,0]],
               T_gt_c2i=[[0,0,0,0]], T_gt_i2c=[[0,0,0,0]], notes='x')
    s = sanitized_row(row)
    assert set(s) == {'pair_id','scene','image_file','cloud_file','target_cloud','intrinsics','source_rgb'}
    for k in ('overlap','source_pose','target_pose','source_depth_gt','depth_file','T_gt_c2i','T_gt_i2c','notes'):
        assert k not in s
    assert pose_sha256(np.eye(4)) == pose_sha256(np.eye(4))
    assert pose_sha256(np.eye(4)) != pose_sha256(np.diag([-1, -1, 1, 1]))


def _m(rr, rre, rte, pv=True, bad=None):
    if bad is None:
        bad = (not pv) or (rre >= 5.0) or (rte >= 0.1)
    return dict(RR=int(rr), RRE=rre, RTE=rte, pose_valid=bool(pv), bad_pose=bool(bad))


def test_macro_unequal_scenes_and_invalid():
    ids = ['a', 'b', 'c', 'd']  # 3 pairs in s1, 1 pair in s2
    scene = {'a': 's1', 'b': 's1', 'c': 's1', 'd': 's2'}
    sel = {'a': _m(1, 1.0, 0.01), 'b': _m(0, 5.0, 0.02),
           'c': _invalid_metric(), 'd': _m(1, 9.0, 0.0)}
    s = _summarize(sel, ids, scene)
    assert s['n'] == 4 and s['n_valid_pairs'] == 3 and s['n_invalid_pairs'] == 1
    assert abs(s['RR'] - (1.0 / 3 + 1.0) / 2) < 1e-12
    assert s['RRE_mean'] is not None and abs(s['RRE_mean'] - (3.0 + 9.0) / 2) < 1e-12
    assert s['IR'] is None and s['FMR'] is None
    allinv = {pid: _invalid_metric() for pid in ids}
    si = _summarize(allinv, ids, scene)
    assert si['RR'] == 0.0 and si['bad_pose_rate'] == 1.0
    assert si['n_valid_pairs'] == 0 and si['n_valid_scenes'] == 0
    assert si['RRE_mean'] is None and si['RTE_mean'] is None
    base = {pid: _m(0, 5.0, 0.2) for pid in ids}; base['a'] = _m(1, 1.0, 0.0)
    new = {pid: _m(1, 1.0, 0.0) for pid in ids}
    p = _paired(base, new, scene, ids)
    assert p['repairs_total'] == 3 and p['regressions_total'] == 0


def test_pose_direction_and_moment_metrics():
    rng = np.random.RandomState(0)
    Q = rng.randn(50, 3) * 0.3
    th = 0.2
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    T_gt = np.eye(4); T_gt[:3, :3] = R; T_gt[:3, 3] = [0.05, -0.02, 0.01]
    T_i2c = np.linalg.inv(T_gt)
    met = eval_ours_pair(T_i2c, T_gt, Q)
    T_est = np.linalg.inv(T_i2c)
    a = Q @ T_gt[:3, :3].T + T_gt[:3, 3]
    b = Q @ T_est[:3, :3].T + T_est[:3, 3]
    rmse = float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))
    assert valid_T(T_i2c) and met['pose_valid'] and met['RR'] == int(rmse < 0.1)
    assert abs(met['RRE'] - 0.0) < 1e-8 and abs(met['RTE']) < 1e-8
    m2 = _cand_metrics(np.asarray([T_i2c]), T_gt, _S4(Q))
    assert m2['RR'][0] == met['RR'] and abs(m2['RRE'][0] - met['RRE']) < 1e-8
    assert abs(m2['RTE'][0] - met['RTE']) < 1e-8
    bad = eval_ours_pair(T_gt, T_gt, Q)
    assert bad['RRE'] > 1.0


def _T(x, th=0.0):
    M = np.eye(4); c, s = np.cos(th), np.sin(th)
    M[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; M[:3, 3] = [x, 0.0, 0.0]
    return M.tolist()


def _write_synthetic_bundle(tmp, n_pairs=2, manifest_sha='a' * 64, all_identity=False,
                            manifest_path=None, target_sha='c' * 64):
    tmp = Path(tmp)
    ids = [f'p{i}' for i in range(n_pairs)]
    P = (lambda i, k: _T(0.0) if all_identity else _T(k + 0.1 * i))
    def sp_meta(k):
        srep, trep = EXPECTED_SP_REPS[k]
        return dict(algorithm_version=SP_ALG_VERSION,
                    input_mode=f'representation_split:{srep}+{trep}',
                    representation_system=SP_SYSTEM_VERSION,
                    source_representation=srep, proposal_source_representation=srep,
                    target_representation=trep, proxy_source_representation=srep,
                    source_proxy_contract='representation', rng_mode='independent',
                    rotation_opt=True, translation_prior='corr', control='none')
    ident = dict(da3_meta_sha256='b' * 64, base='/synthetic/base', target_inputs_sha256=target_sha)
    anchor = dict(dataset='rgbdv2', config='TF_GLOBAL',
                  solve_config={'seeds': [0, 1], 'stage2_top': 4},
                  target_dir='structural_cache/tgt_conf_adap_v2', complete=True,
                  inference_manifest_sha256=manifest_sha, **ident,
                  records=[dict(pair_id=p, scene='s', idx=i, T=P(i, 0.1), score=1.0, time_s=0.0, error=None)
                           for i, p in enumerate(ids)])
    d4 = dict(dataset='rgbdv2', seeds=[0, 1], stage2_top=4, n_cand_top=20, complete=True,
              inference_manifest_sha256=manifest_sha, **ident,
              rows=[dict(pair_id=p, scene='s', error=None, time_s=0.0, best_T=P(i, 0.1),
                         best_score=1.0, candidates=[dict(rank=0, score=1.0, T=P(i, 0.2)),
                                                     dict(rank=1, score=0.9, T=P(i, 0.3))], n_scored=2)
                    for i, p in enumerate(ids)])
    def sp_doc(k):
        srep, trep = EXPECTED_SP_REPS[k]
        return dict(meta=dict(dataset='rgbdv2', complete=True, n=len(ids),
                              source_representation=srep, target_representation=trep,
                              source_proxy_contract='representation', rng_mode='independent',
                              inference_manifest_sha256=manifest_sha, **ident),
                    rows=[dict(pair_id=p, scene='s', error=None, meta=sp_meta(k),
                               candidates=[dict(score=1.0, rank=j, T=P(i, 0.4 + 0.1 * j))
                                           for j in range(2)], refined_candidates=[])
                          for i, p in enumerate(ids)])
    pa = tmp / 'anchor.json'; pd4 = tmp / 'd4.json'; pr = tmp / 'sp_raw.json'
    pa.write_text(json.dumps(anchor)); pd4.write_text(json.dumps(d4)); pr.write_text(json.dumps(sp_doc('sp_raw')))
    sp_paths = {'sp_raw': str(pr), 'sp_filled': None, 'sp_point': None}
    if not all_identity:
        pf = tmp / 'sp_filled.json'; pf.write_text(json.dumps(sp_doc('sp_filled'))); sp_paths['sp_filled'] = str(pf)
    else:
        pf = tmp / 'sp_filled.json'; pf.write_text(json.dumps(sp_doc('sp_filled'))); sp_paths['sp_filled'] = str(pf)
    pp = tmp / 'sp_point.json'; pp.write_text(json.dumps(sp_doc('sp_point'))); sp_paths['sp_point'] = str(pp)
    bundle = load_proposal_bundle(pa, pd4, sp_paths, expected_ids=set(ids),
                                  require_complete=True, manifest_sha=manifest_sha)
    return ids, pa, pd4, sp_paths, bundle, dict(anchor=anchor, d4=d4,
                                                sp_raw=sp_doc('sp_raw'), sp_filled=sp_doc('sp_filled'),
                                                sp_point=sp_doc('sp_point'))


def _make_selection_doc(ids, bundle, manifest_sha='a' * 64, manifest_path='inference.json',
                        identity_channels=True, default_T_none_pid=None):
    rows = []
    for pid in ids:
        Ts = bundle['Ts'][pid]; specs = bundle['specs'][pid]; n = len(Ts)
        st = _stream_ts(Ts, specs)
        bank = build_fixed_budget_bank(st['anchor'], st['d4'], st['sp_raw'])
        cur = [int(i) for i in bank['bank_pool_indices']]
        pool, dup = pose_dedup_lists(specs, Ts)
        cids = bundle['candidate_ids'][pid]
        rr = build_roundrobin_bank(specs, Ts, candidate_ids=cids)
        rr_idx = [int(i) for i in rr['retained_indices']]
        # uniform channels -> frozen selection always picks first index 0
        rec = dict(d5=[1.0] * n, rot=[1.0] * n, nn=[1.0] * n,
                   raw={k: [1.0] * n for k in COMP_KEYS},
                   fill={k: [1.0] * n for k in COMP_KEYS})
        methods = {}
        for m in EXPECTED_METHODS:
            methods[m] = dict(T=Ts[0].tolist(), source=specs[0][0], rank=int(specs[0][1]),
                              pool_index=0)
        if default_T_none_pid is not None and pid == default_T_none_pid:
            methods['default'] = dict(T=None, source=specs[0][0], rank=int(specs[0][1]),
                                      pool_index=0)
        row = dict(pair_id=pid, scene='s', error=None,
                   specs=[[s, int(r)] for s, r in specs],
                   candidate_ids=cids,
                   candidate_pose_sha256=bundle['candidate_pose_sha256'][pid],
                   n_pool_raw=n, n_pool_unique=len(pool),
                   pool_unique_indices=[int(i) for i in pool],
                   duplicate_of_index=[None if x is None else int(x) for x in dup],
                   current_bank14=dict(retained_indices=cur, roles=list(bank['roles']),
                                       sources=list(bank['sources']),
                                       ranks=[int(x) for x in bank['ranks']],
                                       underfill=bool(bank['underfill']),
                                       duplicate_skipped=bank['duplicate_skipped']),
                   bank_b14_rr4=rr,
                   selections={}, methods=methods, channels=rec, timing={'total_sec': 0.01})
        rows.append(row)
    return dict(meta=dict(n=len(ids), n_manifest=231, complete=(len(ids) == 231),
                          subset=(len(ids) != 231), n_errors=0,
                          manifest=str(Path(manifest_path).resolve()),
                          inference_manifest_sha256=manifest_sha,
                          da3_meta_sha256=bundle['da3_meta_sha256'], base=bundle['base'],
                          target_inputs_sha256=bundle['target_inputs_sha256'],
                          proposal_files={k: str(v) for k, v in bundle['paths'].items()},
                          proposal_file_sha256=bundle['digests']),
                rows=rows)


def test_binding_accepts_and_rejects():
    base = ROOT / 'output/freereg_rgbdv2/unit_tests_tmp'
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(base)) as td:
        ids, pa, pd4, sp_paths, bundle, docs = _write_synthetic_bundle(td)
        sel_ok = _make_selection_doc(ids, bundle)
        rows, Ts = validate_selection_binding(sel_ok, bundle, 'a' * 64, require_complete=False,
                                              expected_ids=set(ids))
        assert set(rows) == set(ids) and len(Ts[ids[0]]) == 9
        # missing method tolerated by binding (evaluator keeps invalid denominator)
        sel_missing = _make_selection_doc(ids, bundle)
        del sel_missing['rows'][0]['methods']['default']
        validate_selection_binding(sel_missing, bundle, 'a' * 64, require_complete=False,
                                   expected_ids=set(ids))
        # modified pose in selection rejected
        sel = _make_selection_doc(ids, bundle)
        sel['rows'][0]['methods']['default']['T'] = np.diag([-1, -1, 1, 1]).tolist()
        try:
            validate_selection_binding(sel, bundle, 'a' * 64, require_complete=False, expected_ids=set(ids))
            raise AssertionError('pose tamper not rejected')
        except ValueError as e:
            assert 'pose' in str(e)
        # wrong frozen bank rejected (full pool substituted for B14)
        sel = _make_selection_doc(ids, bundle)
        sel['rows'][0]['current_bank14']['retained_indices'] = list(range(len(Ts[ids[0]])))
        try:
            validate_selection_binding(sel, bundle, 'a' * 64, require_complete=False, expected_ids=set(ids))
            raise AssertionError('bank drift not rejected')
        except ValueError as e:
            assert 'current_bank14' in str(e)
        # wrong method identity rejected (d5_pool copied to default; uniform channels pick 0 both,
        # so instead alter d5 channels so d5_pool argmax differs while default must stay 0)
        sel = _make_selection_doc(ids, bundle)
        ch_d5 = [0.0] * len(Ts[ids[0]]); ch_d5[2] = 5.0
        for row in sel['rows']:
            row['channels']['d5'] = list(ch_d5)
        try:
            validate_selection_binding(sel, bundle, 'a' * 64, require_complete=False, expected_ids=set(ids))
            raise AssertionError('method replay mismatch not rejected')
        except ValueError as e:
            assert 'selection mismatch' in str(e) or 'default' in str(e)
        # duplicate row / duplicate ID rejected on fresh valid base
        sel = _make_selection_doc(ids, bundle)
        sel['rows'].append(dict(sel['rows'][0])); sel['meta']['n'] = len(sel['rows'])
        try:
            validate_selection_binding(sel, bundle, 'a' * 64, require_complete=False, expected_ids=set(ids))
            raise AssertionError('duplicate row not rejected')
        except ValueError as e:
            assert 'duplicate' in str(e)
        # error row in proposal rejected
        d = json.loads(Path(pd4).read_text()); d['rows'][0]['error'] = 'boom'
        pd4e = Path(td) / 'd4_err.json'; pd4e.write_text(json.dumps(d))
        try:
            load_proposal_bundle(pa, pd4e, sp_paths, expected_ids=set(ids), require_complete=True, manifest_sha='a' * 64)
            raise AssertionError('proposal error row not rejected')
        except ValueError as e:
            assert 'row error' in str(e)
        # reordered candidate file rejected by selection digest
        d = json.loads(Path(pd4).read_text()); d['rows'][0]['candidates'] = list(reversed(d['rows'][0]['candidates']))
        for i, c in enumerate(d['rows'][0]['candidates']): c['rank'] = i
        pd4r = Path(td) / 'd4_reorder.json'; pd4r.write_text(json.dumps(d))
        bundle_r = load_proposal_bundle(pa, pd4r, sp_paths, expected_ids=set(ids), require_complete=True, manifest_sha='a' * 64)
        sel_reorder = _make_selection_doc(ids, bundle)
        try:
            validate_selection_binding(sel_reorder, bundle_r, 'a' * 64, require_complete=False, expected_ids=set(ids))
            raise AssertionError('reordered proposal not rejected')
        except ValueError as e:
            assert 'digest' in str(e)
        # changed pose with same digest assumption rejected via selection pose hash
        d = json.loads(Path(pd4).read_text()); d['rows'][0]['candidates'][0]['T'] = _T(0.123)
        pd4p = Path(td) / 'd4_pose.json'; pd4p.write_text(json.dumps(d))
        bundle_p = load_proposal_bundle(pa, pd4p, sp_paths, expected_ids=set(ids), require_complete=True, manifest_sha='a' * 64)
        sel_pose = _make_selection_doc(ids, bundle)
        try:
            validate_selection_binding(sel_pose, bundle_p, 'a' * 64, require_complete=False, expected_ids=set(ids))
            raise AssertionError('changed pose not rejected')
        except ValueError as e:
            assert 'digest' in str(e) or 'pose' in str(e)
        # exchanged sp representation label rejected
        d = json.loads(Path(sp_paths['sp_raw']).read_text())
        d['meta']['source_representation'] = 'point_cache_2500'
        pbad = Path(td) / 'sp_bad.json'; pbad.write_text(json.dumps(d))
        try:
            load_proposal_bundle(pa, pd4, {'sp_raw': str(pbad)}, expected_ids=set(ids), require_complete=True, manifest_sha='a' * 64)
            raise AssertionError('representation mismatch not rejected')
        except ValueError as e:
            assert 'representation' in str(e)
        # per-row SP meta mismatch (header valid) rejected
        d = json.loads(Path(sp_paths['sp_raw']).read_text())
        d['rows'][0]['meta']['rotation_opt'] = False
        pbad2 = Path(td) / 'sp_rowbad.json'; pbad2.write_text(json.dumps(d))
        try:
            load_proposal_bundle(pa, pd4, {'sp_raw': str(pbad2)}, expected_ids=set(ids), require_complete=True, manifest_sha='a' * 64)
            raise AssertionError('per-row SP config mismatch not rejected')
        except ValueError as e:
            assert 'per-row meta' in str(e)


def test_dedup_underfill_tie_empty_bank():
    T0 = np.eye(4); T1 = np.eye(4); T1[0, 3] = 0.5
    T2 = np.eye(4); T2[0, 3] = 0.5
    T3 = np.eye(4); T3[0, 3] = 1.0
    bank = build_fixed_budget_bank(T0, [T0, T1], [T2, T3])
    assert bank['bank_pool_indices'][0] == 0
    assert 1 not in bank['bank_pool_indices']
    assert bank['bank_pool_indices'] == [0, 3, 4]
    assert bank['underfill'] is True
    specs = [('anchor', 0), ('d4', 0), ('d4', 1), ('sp_raw', 0), ('sp_raw', 1)]
    Ts = [T0, T0, T1, T2, T3]
    pool, dup = pose_dedup_lists(specs, Ts)
    assert pool == [0, 2, 4]
    rr = build_roundrobin_bank(specs, Ts)
    assert rr['retained_indices'][0] == 0 and len(set(rr['retained_indices'])) == len(rr['retained_indices'])
    rec = dict(d5=[1] * 5, rot=[1] * 5, nn=[1] * 5,
               raw=dict(normal_dot=[1] * 5, edge_cd=[1] * 5),
               fill=dict(normal_dot=[1] * 5, edge_cd=[1] * 5))
    assert select_candidate(rec, [4, 2], 'M_raw_nd') == 4
    base = ROOT / 'output/freereg_rgbdv2/unit_tests_tmp'; base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(base)) as td:
        Qp = Path(td) / 'q.npy'; np.save(Qp, np.random.RandomState(1).randn(20, 3))
        ids = ['a', 'b', 'c']; man = {p: dict(pair_id=p, scene='s1' if p != 'c' else 's2',
                                             target_cloud=str(Qp),
                                             source_pose=np.eye(4).tolist(),
                                             target_pose=np.eye(4).tolist()) for p in ids}
        scene = {p: man[p]['scene'] for p in ids}
        Ts = {p: [np.eye(4)] for p in ids}
        o = _oracle_for_indices({}, Ts, man, ids, scene, lambda pid: [])
        assert o['n_pairs'] == 3 and o['n_empty_bank'] == 3
        assert o['oracle_RR1_scene_macro'] == 0.0
        assert o['per_scene_denominator'] == {'s1': 2, 's2': 1}


def test_anchor_d4_worker_contract_mocks():
    import experiments.freereg_rgbdv2.run_rgbdv2_anchor as RA
    import experiments.freereg_rgbdv2.run_rgbdv2_d4 as RD
    base = ROOT / 'output/freereg_rgbdv2/unit_tests_tmp'; base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(base)) as td:
        b = Path(td)
        for sub in ('structural_cache/src/s', 'structural_cache/tgt_conf_adap_v2/s'):
            (b / sub).mkdir(parents=True)
        rng = np.random.RandomState(0)
        P = (rng.randn(30, 3).astype(np.float32)); NP = P.copy(); wP = np.ones(30, np.float32); tr = np.zeros(30, np.float32)
        Q = P.copy(); NQ = P.copy(); wQ = wP.copy()
        np.savez(b / 'structural_cache/src/s/i.npz', P=P, NP=NP, wP=wP, tr=tr)
        np.savez(b / 'structural_cache/tgt_conf_adap_v2/s/c.npz', P=Q, NP=NQ, wP=wQ, tr=tr)
        row = dict(pair_id='p', scene='s', image_file='s/i.png', cloud_file='s/c.npy')
        cap = {}
        def fake_solve(P_, NP_, wP_, Q_, NQ_, wQ_, **kw):
            cap['dtypes'] = [x.dtype for x in (P_, NP_, wP_, Q_, NQ_, wQ_)]
            cap['kw'] = kw; return np.eye(4), 0.25, []
        old = RA.solve_continuous; RA.solve_continuous = fake_solve
        try:
            RA._init(b, (0, 1), 4)
            rec = RA._one(('p', 0, row))
            assert rec['error'] is None and rec['T'] is not None
            assert all(d == np.float32 for d in cap['dtypes'])
            assert cap['kw'] == {'seeds': (0, 1), 'stage2_top': 4}
        finally:
            RA.solve_continuous = old
        cap = {}
        old = RD.solve_continuous; RD.solve_continuous = fake_solve
        try:
            RD._init(b, (0, 1), 4, 20)
            rec = RD._one(('p', 0, row))
            assert rec['error'] is None and len(rec['candidates']) == 0
            assert all(d == np.float64 for d in cap['dtypes'])
            assert cap['kw'] == {'seeds': (0, 1), 'stage2_top': 4, 'n_cand_top': 20}
        finally:
            RD.solve_continuous = old


def test_diag_main_synthetic_231():
    base = ROOT / 'output/freereg_rgbdv2/unit_tests_tmp'
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(base)) as td:
        td = Path(td)
        inf = td / 'inference.json'
        inf.write_text(json.dumps({'name': 'synthetic', 'pairs': []}))
        manifest_sha = sha256_file(inf)
        ids = [f'p{i}' for i in range(231)]
        cloud = td / 'cloud.npy'; np.save(cloud, np.random.RandomState(2).randn(30, 3))
        Kp = td / 'K.txt'; K0 = np.array([[100., 0, 4], [0, 100., 5], [0, 0, 1]])
        np.savetxt(Kp, K0)
        gt_pairs = [dict(pair_id=p, scene=('s1' if i < 200 else 's2'),
                         target_cloud=str(cloud), cloud_file='cloud.npy',
                         intrinsics=str(Kp), source_pose=np.eye(4).tolist(),
                         target_pose=np.eye(4).tolist()) for i, p in enumerate(ids)]
        target_sha = target_inputs_sha256(gt_pairs)
        ids2, pa, pd4, sp_paths, bundle, docs = _write_synthetic_bundle(
            td, n_pairs=231, manifest_sha=manifest_sha, all_identity=True,
            manifest_path=str(inf), target_sha=target_sha)
        assert ids2 == ids
        sel = _make_selection_doc(ids, bundle, manifest_sha=manifest_sha,
                                  manifest_path=str(inf), default_T_none_pid='p0')
        sel_path = td / 'selection.json'; sel_path.write_text(json.dumps(sel))
        gt = td / 'gt.json'
        gt.write_text(json.dumps(dict(inference_manifest_sha256=manifest_sha, pairs=gt_pairs)))
        outp = td / 'diag.json'
        diag_cmd = [sys.executable, str(ROOT / 'experiments/freereg_rgbdv2/diag_rgbdv2_r0.py'),
                    '--manifest', str(gt), '--selection', str(sel_path), '--out', str(outp)]
        r = subprocess.run(diag_cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise AssertionError('diag subprocess failed: ' + r.stderr[-2000:])
        d = json.loads(outp.read_text())
        assert d['n'] == 231
        fa = d['failure_attribution']
        assert sum(v['total'] for v in fa.values()) == 231
        assert fa.get('success', {}).get('total', 0) == 230, fa
        assert fa.get('selection_gap', {}).get('total', 0) == 1, fa
        assert d['default_selected']['n_valid_pairs'] == 230
        assert d['default_selected']['RR'] > 0.99
        for k in ('identity', 'oracle', 'channel_diagnostics'):
            assert k in d
        assert 'raw_support_edge' in d['channel_diagnostics']
        assert 'fill_support_normal' in d['channel_diagnostics']
        # baseline Phase-2 eval succeeds on unchanged JSON/cloud/K
        ev_out = td / 'eval.json'
        eval_cmd = [sys.executable, str(ROOT / 'experiments/freereg_rgbdv2/eval_rgbdv2.py'),
                    '--manifest', str(gt), '--selection', str(sel_path), '--out', str(ev_out)]
        r = subprocess.run(eval_cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise AssertionError('eval subprocess failed: ' + r.stderr[-2000:])
        assert json.loads(ev_out.read_text())['n'] == 231
        # same-path cloud content change with JSON unchanged -> eval and diag reject
        np.save(cloud, np.random.RandomState(3).randn(30, 3))
        for cmd in (diag_cmd, eval_cmd):
            r = subprocess.run(cmd, capture_output=True, text=True)
            assert r.returncode != 0 and 'Phase-2 target inputs differ' in r.stderr, (cmd[1], r.returncode, r.stderr[-500:])
        # restore cloud, change K content same path -> reject
        np.save(cloud, np.random.RandomState(2).randn(30, 3))
        np.savetxt(Kp, K0 * 1.01)
        for cmd in (diag_cmd, eval_cmd):
            r = subprocess.run(cmd, capture_output=True, text=True)
            assert r.returncode != 0 and 'Phase-2 target inputs differ' in r.stderr, (cmd[1], r.returncode, r.stderr[-500:])


def _fake_dsrc(n=12):
    rng = np.random.RandomState(0)
    X = rng.randn(n, 3); N = rng.randn(n, 3); N /= np.linalg.norm(N, axis=1, keepdims=True)
    tr = np.abs(rng.randn(n, 3))
    vc = np.ones(n, bool)
    feat = dict(X=X, N=N, tangent_res=tr, Dc=np.ones(n))
    return dict(feat=feat, raw_edge=np.abs(rng.randn(n)) + 0.1,
                E_s=np.abs(rng.randn(n)), N_s=N, Dc_s=np.ones(n),
                vc=vc, vsrc=np.ones(n), meta=dict())


def test_source_branch_views_proxy_contract():
    """Validator must match actual frozen source_branch_views metadata (all 3 reps)."""
    dsrc = _fake_dsrc()
    for src_rep in ('dense_source_grid', 'point_cache_2500'):
        sv = source_branch_views(dsrc, src_rep, maxpts=8, seed=1,
                                 proxy_contract='representation')
        sm = sv['meta']
        assert sm['proxy_source_representation'] == src_rep, (src_rep, sm)
        for k, (es, et) in EXPECTED_SP_REPS.items():
            if es != src_rep:
                continue
            row_meta = dict(
                algorithm_version=SP_ALG_VERSION,
                input_mode=f'representation_split:{src_rep}+{et}',
                representation_system=SP_SYSTEM_VERSION,
                source_representation=src_rep,
                proposal_source_representation=sm['proposal_source_representation'],
                target_representation=et,
                proxy_source_representation=sm['proxy_source_representation'],
                source_proxy_contract=sm['source_proxy_contract'],
                rng_mode='independent', rotation_opt=True,
                translation_prior='corr', control='none')
            _check_sp_row_meta(row_meta, k, 'p0', src_rep, et)


def test_sp_provenance_and_expected_rejections():
    base = ROOT / 'output/freereg_rgbdv2/unit_tests_tmp'
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(base)) as td:
        ids, pa, pd4, sp_paths, bundle, docs = _write_synthetic_bundle(td)
        # expected arguments enforce da3/base/target identities
        for kw in (dict(expected_da3_meta_sha256='d' * 64),
                   dict(expected_base='/wrong/base'),
                   dict(expected_target_inputs_sha256='e' * 64)):
            try:
                load_proposal_bundle(pa, pd4, sp_paths, expected_ids=set(ids),
                                     require_complete=True, manifest_sha='a' * 64, **kw)
                raise AssertionError('expected mismatch not rejected')
            except ValueError:
                pass
        # SP per-stream missing/empty/wrong provenance fields rejected
        for spk in ('sp_raw', 'sp_filled', 'sp_point'):
            orig = json.loads(Path(sp_paths[spk]).read_text())
            for field in ('da3_meta_sha256', 'base', 'target_inputs_sha256'):
                for bad in (None, '', 'wrong_' + field):
                    d = json.loads(json.dumps(orig))
                    if bad is None:
                        d['meta'].pop(field, None)
                    else:
                        d['meta'][field] = bad
                    pbad = Path(td) / f'{spk}_{field}_{"none" if bad is None else ("empty" if bad=="" else "wrong")}.json'
                    pbad.write_text(json.dumps(d))
                    sp2 = dict(sp_paths); sp2[spk] = str(pbad)
                    try:
                        load_proposal_bundle(pa, pd4, sp2, expected_ids=set(ids), require_complete=True,
                                             manifest_sha='a' * 64,
                                             expected_da3_meta_sha256=bundle['da3_meta_sha256'],
                                             expected_base=bundle['base'],
                                             expected_target_inputs_sha256=bundle['target_inputs_sha256'])
                        raise AssertionError(f'{spk} {field} {bad!r} not rejected')
                    except ValueError:
                        pass
        # same-path target cloud change / old downstream rejected via target_inputs identity
        sel_old = _make_selection_doc(ids, bundle)
        sel_old['meta']['target_inputs_sha256'] = 'f' * 64
        try:
            validate_selection_binding(sel_old, bundle, 'a' * 64, require_complete=False,
                                       expected_ids=set(ids))
            raise AssertionError('selection target identity mismatch not rejected')
        except ValueError as e:
            assert 'target_inputs' in str(e)


def test_target_cache_provenance_rejects_stale():
    base = ROOT / 'output/freereg_rgbdv2/unit_tests_tmp'
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(base)) as td:
        b = Path(td)
        (b / 'structural_cache/tgt_conf_adap_v2').mkdir(parents=True)
        cloud = b / 'cloud.npy'; np.save(cloud, np.arange(30, dtype=np.float32).reshape(10, 3))
        Kp = b / 'K.txt'; np.savetxt(Kp, np.array([[100., 0, 4], [0, 100., 5], [0, 0, 1]]))
        row = dict(cloud_file='c.npy', target_cloud=str(cloud), intrinsics=str(Kp))
        K = np.loadtxt(Kp).reshape(3, 3)
        meta = expected_tgt_cache_meta(str(cloud), K)
        cache_p = b / 'structural_cache/tgt_conf_adap_v2/c.npz'
        np.savez(cache_p, P=np.ones((5, 3), np.float32), NP=np.ones((5, 3), np.float32),
                 wP=np.ones(5, np.float32), tr=np.zeros(5, np.float32),
                 meta_json=np.array(json.dumps(meta, sort_keys=True)))
        verify_tgt_caches_for_rows([row], base=b)
        # same path cloud content change invalidates old cache provenance
        np.save(cloud, np.arange(30, dtype=np.float32).reshape(10, 3) + 1.0)
        try:
            verify_tgt_caches_for_rows([row], base=b)
            raise AssertionError('stale target cache accepted after cloud change')
        except ValueError:
            pass
        # old cache with new cloud but regenerated refreshed meta passes; K change rejects
        meta2 = expected_tgt_cache_meta(str(cloud), K)
        np.savez(cache_p, P=np.ones((5, 3), np.float32), NP=np.ones((5, 3), np.float32),
                 wP=np.ones(5, np.float32), tr=np.zeros(5, np.float32),
                 meta_json=np.array(json.dumps(meta2, sort_keys=True)))
        verify_tgt_caches_for_rows([row], base=b)
        Kp2 = np.array([[101., 0, 4], [0, 101., 5], [0, 0, 1]])
        np.savetxt(Kp, Kp2)
        try:
            verify_tgt_caches_for_rows([row], base=b)
            raise AssertionError('stale target cache accepted after K change')
        except ValueError:
            pass


if __name__ == '__main__':
    tests = [test_whitelist_and_pose_hash, test_macro_unequal_scenes_and_invalid,
             test_pose_direction_and_moment_metrics, test_binding_accepts_and_rejects,
             test_dedup_underfill_tie_empty_bank, test_anchor_d4_worker_contract_mocks,
             test_diag_main_synthetic_231, test_source_branch_views_proxy_contract, test_sp_provenance_and_expected_rejections, test_target_cache_provenance_rejects_stale]
    for t in tests:
        t(); print('PASS', t.__name__)
    base = ROOT / 'output/freereg_rgbdv2/unit_tests_tmp'
    if base.exists(): shutil.rmtree(base)
    print('RGBD-v2 unit tests PASS %d/%d' % (len(tests), len(tests)))
