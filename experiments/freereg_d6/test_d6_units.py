"""Unit tests for R1 D6 source-view likelihood and selection binding."""
from __future__ import annotations
import json, shutil, sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_d6.d6_sourceview import (
    D6SourceViewObjective, D6_CONSTANTS, D6_FORMULA_VERSION, D6_METHODS, _valid_se3,
)
from experiments.freereg_d6.d6_binding import validate_d6_selection_binding
from experiments.freereg_rgbdv2.rgbdv2_binding import load_proposal_bundle, _stream_ts
from experiments.freereg_d1d.d1d_multievidence_selector import build_fixed_budget_bank
from experiments.freereg_rgbdv2.rgbdv2_common import pose_sha256, sha256_file


def _synthetic_fields(H=64, W=64, stride=4, seed=0):
    K = np.array([[80.0, 0.0, 32.0], [0.0, 80.0, 32.0], [0.0, 0.0, 1.0]])
    nH = (H + stride - 1) // stride; nW = (W + stride - 1) // stride
    rng = np.random.RandomState(seed)
    Dc = np.full((nH, nW), 2.0)
    vc = np.ones((nH, nW))
    Ns = np.zeros((nH, nW, 3)); Ns[..., 2] = -1.0
    # structured edge pattern on source coarse grid
    Es = np.zeros((nH, nW)); Es[:, nW // 3:2 * nW // 3] = 1.0
    yy, xx = np.meshgrid(np.arange(nH), np.arange(nW), indexing='ij')
    u = (xx + 0.25) * stride; v = (yy + 0.25) * stride
    X = np.stack([(u - K[0, 2]) * 2.0 / K[0, 0],
                  (v - K[1, 2]) * 2.0 / K[1, 1],
                  np.full_like(u, 2.0, dtype=float)], axis=-1).reshape(-1, 3)
    Nt = np.tile(np.array([[0.0, 0.0, -1.0]]), (len(X), 1))
    w = np.ones(len(X))
    fields = dict(E_s=Es, N_s=Ns, D_s_coarse=Dc, vc_s=vc, X_t=X, N_t=Nt, w_t=w)
    return fields, K, H, W


def _T(dx=0.0, dy=0.0, dz=0.0, rz=0.0):
    M = np.eye(4); M[0, 3] = dx; M[1, 3] = dy; M[2, 3] = dz
    c, s = np.cos(rz), np.sin(rz)
    M[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    return M


def test_d6_objective_math_and_ablations():
    fields, K, H, W = _synthetic_fields()
    obj = D6SourceViewObjective(fields, K, H, W, stride=4)
    good = _T()
    bad_z = _T(dz=0.5)
    behind = _T(dz=-0.2)   # inverse maps target plane from z=2 to z=2.2 (behind source surface z=2)
    bad_x = _T(dx=0.6)
    bad_r = _T(rz=0.5)
    Ts = np.stack([good, bad_z, behind, bad_x, bad_r])
    c = obj.score_components(Ts)
    assert np.isfinite(c['score']).all() and np.isfinite(c['S_vis']).all() and np.isfinite(c['S_edge']).all()
    assert np.all(c['S_edge'] >= 0.0) and np.all(c['S_edge'] <= 1.0)
    assert np.all(c['S_vis'] >= 0.0) and np.all(c['S_vis'] <= 1.0)
    assert c['score'][0] >= c['score'][1]
    assert c['score'][0] > c['score'][3] and c['score'][0] > c['score'][4]
    # primary equals pre-registered equal average
    assert np.allclose(c['score'], 0.5 * (c['S_vis'] + c['S_edge']))
    # point_only / edge_only exact
    assert np.allclose(obj.score_components(Ts, point_only=True)['score'], c['S_vis'])
    assert np.allclose(obj.score_components(Ts, edge_only=True)['score'], c['S_edge'])
    # batch vs single candidate consistency (all candidates, all 3 outputs)
    for i in range(len(Ts)):
        ci = obj.score_components(Ts[i:i + 1])
        for key in ('score', 'S_vis', 'S_edge'):
            assert abs(ci[key][0] - c[key][i]) < 1e-12, (i, key, ci[key][0], c[key][i])
    # no_occ removes occ<=1 factor => score >= primary; strictly greater for behind-surface candidate
    nocc = obj.score_components(Ts, no_occ=True)['score']
    assert np.all(nocc >= c['score'] - 1e-12)
    assert nocc[2] > c['score'][2] + 1e-6, (nocc[2], c['score'][2])
    # no_depth removes Kz and occ => higher for depth-mismatched translations
    nd = obj.score_components(Ts, no_depth=True)['score']
    assert np.all(nd >= c['score'] - 1e-12)
    assert nd[1] > c['score'][1] + 1e-6 and nd[2] > c['score'][2] + 1e-6
    # no_normal removes angular factor only and stays finite/in range
    nn = obj.score_components(Ts, no_normal=True)['score']
    assert np.isfinite(nn).all() and np.all(nn >= c['score'] - 1e-12)
    # zero weights -> finite zeros
    f0 = dict(fields); f0['w_t'] = np.zeros_like(fields['w_t'])
    z = D6SourceViewObjective(f0, K, H, W, stride=4).score_components(Ts)
    assert np.all(z['score'] == 0.0) and np.all(z['S_vis'] == 0.0) and np.all(z['S_edge'] == 0.0)
    # constant edge field -> zero edge contribution
    fc = dict(fields); fc['E_s'] = np.full_like(fields['E_s'], 0.7)
    ce = D6SourceViewObjective(fc, K, H, W, stride=4).score_components(Ts)
    assert np.all(ce['S_edge'] == 0.0) and np.allclose(ce['score'], 0.5 * ce['S_vis'])
    # invalid/nonfinite rejected, not silent zero
    try:
        obj.score_components(np.stack([np.eye(4), np.eye(4) + np.nan]))
        raise AssertionError('NaN candidate accepted')
    except ValueError:
        pass
    fbad = dict(fields); fbad['X_t'] = fields['X_t'].copy(); fbad['X_t'][0, 0] = np.nan
    try:
        D6SourceViewObjective(fbad, K, H, W, stride=4)
        raise AssertionError('nonfinite field accepted')
    except ValueError:
        pass


    # negative edge correlation is clipped to zero (non-negative edge evidence)
    nH = 16; nW = 16
    yy, xx = np.meshgrid(np.arange(nH), np.arange(nW), indexing='ij')
    Es_left = np.zeros((nH, nW)); Es_left[:, :nW // 2] = 1.0
    # target points in right half project to right half while source edge is left half
    u = (np.arange(nW // 2, nW) + 0.25) * 4; v = (np.arange(nH) + 0.25) * 4
    uu, vv = np.meshgrid(u, v, indexing='ij')
    Xr = np.stack([(uu.reshape(-1) - K[0, 2]) * 2.0 / K[0, 0],
                   (vv.reshape(-1) - K[1, 2]) * 2.0 / K[1, 1],
                   np.full(uu.size, 2.0)], axis=-1)
    fneg = dict(E_s=Es_left, N_s=fields['N_s'], D_s_coarse=fields['D_s_coarse'],
                vc_s=fields['vc_s'], X_t=Xr,
                N_t=np.tile(np.array([[0.0, 0.0, -1.0]]), (len(Xr), 1)),
                w_t=np.ones(len(Xr)))
    neg = D6SourceViewObjective(fneg, K, H, W, stride=4).score_components(Ts[:1])
    assert neg['S_edge'][0] == 0.0 and neg['score'][0] == 0.5 * neg['S_vis'][0]
    # den_n=0 -> ang=.2 depth fallback finite positive
    fz = dict(fields); fz['N_s'] = np.zeros_like(fields['N_s'])
    obj_z = D6SourceViewObjective(fz, K, H, W, stride=4)
    z0 = obj_z.score_components(Ts[:1])
    zn = obj_z.score_components(Ts[:1], no_normal=True)
    assert np.isfinite(z0['score'][0]) and z0['S_vis'][0] > 0.0
    assert np.allclose(z0['S_vis'], 0.2 * zn['S_vis'], rtol=0, atol=1e-12), (z0['S_vis'], zn['S_vis'])
    # empty target returns finite zeros
    fe = dict(fields); fe['X_t'] = np.zeros((0, 3)); fe['N_t'] = np.zeros((0, 3)); fe['w_t'] = np.zeros(0)
    zempty = D6SourceViewObjective(fe, K, H, W, stride=4).score_components(Ts[:1])
    assert np.all(zempty['score'] == 0.0)
    # masked normalized bilinear sampling manual check (small 2x2 coarse grid)
    fsm, Ksm, Hsm, Wsm = _synthetic_fields(H=8, W=8)
    obj_sm = D6SourceViewObjective(fsm, Ksm, Hsm, Wsm, stride=4)
    grid = np.array([[1.0, 2.0], [3.0, 4.0]])
    valid = np.ones((2, 2))
    val, den = obj_sm._sample_masked(grid, valid, np.array([[0.5]]), np.array([[0.5]]))
    assert abs(val[0, 0] - 2.5) < 1e-12 and abs(den[0, 0] - 1.0) < 1e-12
    valid2 = np.array([[1.0, 0.0], [0.0, 0.0]])
    val2, den2 = obj_sm._sample_masked(grid, valid2, np.array([[0.5]]), np.array([[0.5]]))
    assert abs(val2[0, 0] - 1.0) < 1e-12 and abs(den2[0, 0] - 0.25) < 1e-12
    # nonfinite / bad shape rejected before clipping/cleaning
    for key, badval in (('vc_s', np.nan), ('vc_s', np.inf), ('w_t', -np.inf)):
        fb = dict(fields); arr = np.array(fields[key], dtype=float, copy=True).reshape(-1)
        arr[0] = badval; fb[key] = arr.reshape(np.shape(fields[key]))
        try:
            D6SourceViewObjective(fb, K, H, W, stride=4)
            raise AssertionError(f'{key}={badval} accepted')
        except ValueError:
            pass
    fb = dict(fields); fb['D_s_coarse'] = np.zeros((3, 3))
    try:
        D6SourceViewObjective(fb, K, H, W, stride=4); raise AssertionError('bad D_s shape accepted')
    except ValueError:
        pass
    fb = dict(fields); fb['vc_s'] = np.zeros((3, 3))
    try:
        D6SourceViewObjective(fb, K, H, W, stride=4); raise AssertionError('bad vc shape accepted')
    except ValueError:
        pass
    # tilted source-normal regional match: matched region higher S_vis; no_normal & S_edge unchanged
    fA = dict(fields); fB = dict(fields)
    nH = fields['D_s_coarse'].shape[0]; nW = fields['D_s_coarse'].shape[1]
    # target normals vary by coarse column: left tilted +x, right tilted -x (unit)
    X0 = fields['X_t'].reshape(nH, nW, 3)
    Nt0 = np.zeros((nH, nW, 3)); Nt0[:, :nW // 2] = [0.6, 0.0, -0.8]; Nt0[:, nW // 2:] = [-0.6, 0.0, -0.8]
    # make source normals match target normals at identity projection (same grid locations)
    NsA = Nt0.copy(); NsB = Nt0[:, ::-1, :].copy()
    Nt_flat = Nt0.reshape(-1, 3)
    fA['N_s'] = NsA; fB['N_s'] = NsB; fA['N_t'] = Nt_flat; fB['N_t'] = Nt_flat
    oA = D6SourceViewObjective(fA, K, H, W, stride=4)
    oB = D6SourceViewObjective(fB, K, H, W, stride=4)
    id1 = Ts[:1]
    cA = oA.score_components(id1); cB = oB.score_components(id1)
    assert cA['S_vis'][0] > cB['S_vis'][0] + 1e-6, (cA['S_vis'][0], cB['S_vis'][0])
    assert abs(cA['S_edge'][0] - cB['S_edge'][0]) < 1e-12
    nA = oA.score_components(id1, no_normal=True); nB = oB.score_components(id1, no_normal=True)
    assert abs(nA['S_vis'][0] - nB['S_vis'][0]) < 1e-12
    # normals rotate with R_c2i only (rotation about x/y check via _project)
    thx = 0.3; thy = -0.2
    Rx = np.array([[1, 0, 0], [0, np.cos(thx), -np.sin(thx)], [0, np.sin(thx), np.cos(thx)]])
    Ry = np.array([[np.cos(thy), 0, np.sin(thy)], [0, 1, 0], [-np.sin(thy), 0, np.cos(thy)]])
    T_rot = np.eye(4); T_rot[:3, :3] = Ry @ Rx; T_rot[:3, 3] = [0.1, -0.2, 0.3]
    z_p, Nts_p, gx_p, gy_p, we_p = obj._project(T_rot[None])
    Rci = np.linalg.inv(T_rot[:3, :3])
    expN = fields['N_t'] @ Rci.T
    expN = expN / np.sqrt(np.sum(expN * expN, axis=1, keepdims=True) + obj.normal_eps ** 2)
    assert np.allclose(Nts_p[0], expN, atol=1e-12)
    # completely out-of-bounds target points -> zero support -> finite zero score
    foob = dict(fields); foob['X_t'] = fields['X_t'].copy(); foob['X_t'][:, 0] += 1000.0
    zoob = D6SourceViewObjective(foob, K, H, W, stride=4).score_components(Ts[:1])
    assert np.all(zoob['score'] == 0.0) and np.all(zoob['S_vis'] == 0.0) and np.all(zoob['S_edge'] == 0.0)


def _Tjson(x, rz=0.0):
    return _T(dx=x, rz=rz).tolist()


def _write_synthetic_bundle(tmp, n=2, manifest_sha='a' * 64):
    tmp = Path(tmp)
    ids = [f'p{i}' for i in range(n)]
    ident = dict(da3_meta_sha256='b' * 64, base='/synthetic/base', target_inputs_sha256='c' * 64)
    def sprow_meta(srep, trep):
        return dict(algorithm_version='structural_prior_v2_representation_split_20261219',
                    input_mode=f'representation_split:{srep}+{trep}',
                    representation_system='structure_representations_v2',
                    source_representation=srep, proposal_source_representation=srep,
                    target_representation=trep, proxy_source_representation=srep,
                    source_proxy_contract='representation', rng_mode='independent',
                    rotation_opt=True, translation_prior='corr', control='none')
    anchor = dict(dataset='rgbdv2', config='TF_GLOBAL',
                  solve_config={'seeds': [0, 1], 'stage2_top': 4},
                  target_dir='structural_cache/tgt_conf_adap_v2', complete=True,
                  inference_manifest_sha256=manifest_sha, **ident,
                  records=[dict(pair_id=p, scene='s', idx=i, T=_Tjson(0.1 * i), score=1.0,
                                time_s=0.0, error=None) for i, p in enumerate(ids)])
    d4 = dict(dataset='rgbdv2', seeds=[0, 1], stage2_top=4, n_cand_top=20, complete=True,
              inference_manifest_sha256=manifest_sha, **ident,
              rows=[dict(pair_id=p, scene='s', error=None, time_s=0.0, best_T=_Tjson(0.1 * i),
                         best_score=1.0, candidates=[dict(rank=0, score=1.0, T=_Tjson(0.2)),
                                                     dict(rank=1, score=0.9, T=_Tjson(0.3))], n_scored=2)
                    for i, p in enumerate(ids)])
    sp = dict(meta=dict(dataset='rgbdv2', complete=True, n=n,
                        source_representation='dense_source_grid', target_representation='raw_target_field',
                        source_proxy_contract='representation', rng_mode='independent',
                        inference_manifest_sha256=manifest_sha, **ident),
              rows=[dict(pair_id=p, scene='s', error=None,
                         meta=sprow_meta('dense_source_grid', 'raw_target_field'),
                         candidates=[dict(score=1.0, rank=j, T=_Tjson(0.4 + 0.1 * j))
                                     for j in range(2)], refined_candidates=[])
                    for i, p in enumerate(ids)])
    pa = tmp / 'anchor.json'; pd4 = tmp / 'd4.json'; ps = tmp / 'sp_raw.json'
    pa.write_text(json.dumps(anchor)); pd4.write_text(json.dumps(d4)); ps.write_text(json.dumps(sp))
    bundle = load_proposal_bundle(pa, pd4, {'sp_raw': str(ps)}, expected_ids=set(ids),
                                  require_complete=True, manifest_sha=manifest_sha)
    return ids, bundle


def _make_d6_selection(ids, bundle, manifest_sha='a' * 64):
    rows = []
    for pid in ids:
        Ts = bundle['Ts'][pid]; specs = bundle['specs'][pid]
        st = _stream_ts(Ts, specs)
        bank = build_fixed_budget_bank(st['anchor'], st['d4'], st['sp_raw'])
        idxs = [int(i) for i in bank['bank_pool_indices']]
        Ts_bank = [Ts[i] for i in idxs]
        n = len(idxs)
        # valid components in [0,1]: S_vis varies by candidate, S_edge zero
        Svis = [0.2] * n
        if n > 1:
            Svis[1] = 0.8
        Sedge = [0.0] * n
        primary = [0.5 * (a + b) for a, b in zip(Svis, Sedge)]
        score_map = {'d6_primary': primary, 'd6_point_only': Svis, 'd6_edge_only': Sedge}
        for m in D6_METHODS:
            if m in score_map:
                continue
            if m == 'fsv_full_fill_control':
                score_map[m] = [0.2] * n
            else:
                score_map[m] = [0.1 + 0.05 * i for i in range(n)]
        selected = {}
        for m in D6_METHODS:
            arr = np.asarray(score_map[m], float)
            pos = int(np.argmax(arr)); j = idxs[pos]
            selected[m] = dict(bank_pos=pos, pool_index=j,
                               T=np.asarray(Ts_bank[pos], float).tolist(),
                               pose_sha256=pose_sha256(Ts_bank[pos]),
                               source=specs[j][0], rank=int(specs[j][1]),
                               score=float(arr[pos]))
        rows.append(dict(
            pair_id=pid, scene='s', error=None,
            specs=[[s, int(r)] for s, r in specs],
            candidate_ids=bundle['candidate_ids'][pid],
            candidate_pose_sha256=bundle['candidate_pose_sha256'][pid],
            n_pool_raw=len(Ts), bank_indices=idxs,
            current_bank14=dict(retained_indices=idxs, roles=list(bank['roles']),
                                sources=list(bank['sources']),
                                ranks=[int(x) for x in bank['ranks']],
                                underfill=bool(bank['underfill']),
                                duplicate_skipped=bank['duplicate_skipped']),
            scores={m: [float(x) for x in score_map[m]] for m in D6_METHODS},
            components=dict(S_vis=[float(x) for x in Svis], S_edge=[float(x) for x in Sedge]),
            selected=selected, timing={'total_sec': 0.01}))
    meta = dict(protocol='RGBDV2-R1-D6-20261222', scheme='d6_r1', dataset='rgbdv2',
                formula_version=D6_FORMULA_VERSION, d6_constants=D6_CONSTANTS,
                methods=list(D6_METHODS), n=len(ids), n_manifest=231,
                subset=(len(ids) != 231), complete=(len(ids) == 231), n_errors=0,
                manifest='/synthetic/inference.json',
                inference_manifest_sha256=manifest_sha,
                da3_meta_sha256=bundle['da3_meta_sha256'], base=bundle['base'],
                target_inputs_sha256=bundle['target_inputs_sha256'],
                proposal_files={k: str(bundle['paths'][k]) for k in bundle['paths']},
                proposal_file_sha256=bundle['digests'], wall_s=0.1, jobs=1)
    return dict(meta=meta, rows=rows)


def test_d6_selection_binding_and_rejections():
    base = ROOT / 'output/freereg_d6/unit_tests_tmp'
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(base)) as td:
        ids, bundle = _write_synthetic_bundle(td)
        sel = _make_d6_selection(ids, bundle)
        rows, Ts = validate_d6_selection_binding(sel, bundle, 'a' * 64, require_complete=False,
                                                 expected_ids=set(ids))
        assert set(rows) == set(ids)
        # all-zero edge_only selects anchor-first bank position 0
        for r in rows.values():
            assert r['selected']['d6_edge_only']['bank_pos'] == 0
            assert r['selected']['d6_edge_only']['pool_index'] == 0
        # tamper argmax rejected (in-range 0.9 so range check does not mask argmax check)
        s = json.loads(json.dumps(sel)); s['rows'][0]['scores']['d6_primary'][0] = 0.9
        try:
            validate_d6_selection_binding(s, bundle, 'a' * 64, require_complete=False, expected_ids=set(ids))
            raise AssertionError('argmax tamper not rejected')
        except ValueError as e:
            assert 'argmax' in str(e), str(e)
        # tamper pose rejected
        s = json.loads(json.dumps(sel)); s['rows'][0]['selected']['d6_primary']['T'] = _Tjson(9.0)
        try:
            validate_d6_selection_binding(s, bundle, 'a' * 64, require_complete=False, expected_ids=set(ids))
            raise AssertionError('pose tamper not rejected')
        except ValueError:
            pass
        # tamper constants / target inputs rejected
        s = json.loads(json.dumps(sel)); s['meta']['d6_constants']['SIGMA_Z'] = 0.2
        try:
            validate_d6_selection_binding(s, bundle, 'a' * 64, require_complete=False, expected_ids=set(ids))
            raise AssertionError('constant tamper not rejected')
        except ValueError:
            pass
        s = json.loads(json.dumps(sel)); s['meta']['target_inputs_sha256'] = 'd' * 64
        try:
            validate_d6_selection_binding(s, bundle, 'a' * 64, require_complete=False, expected_ids=set(ids))
            raise AssertionError('target identity tamper not rejected')
        except ValueError:
            pass
        # missing method tolerated by binding (evaluator keeps invalid denominator)
        s = json.loads(json.dumps(sel))
        for r in s['rows']:
            r['selected'].pop('d6_raw', None); r['scores'].pop('d6_raw', None)
        validate_d6_selection_binding(s, bundle, 'a' * 64, require_complete=False, expected_ids=set(ids))


def test_d6_eval_helpers():
    from experiments.freereg_d6.eval_d6_rgbdv2 import _paired_decisions, _format_method_line
    from experiments.freereg_rgbdv2.eval_rgbdv2 import _invalid_metric, _summarize, _paired
    ids = ['a', 'b', 'c']
    scene = {'a': 's1', 'b': 's1', 'c': 's2'}
    met = {p: _invalid_metric() for p in ids}
    s = _summarize(met, ids, scene)
    s['paired_vs_r0_default'] = _paired(met, met, scene, ids)
    s['decision_compare_vs_r0_default'] = dict(changed_pairs=0)
    assert s['RR'] == 0.0 and s['RRE_mean'] is None and s['n_valid_pairs'] == 0
    line = _format_method_line('d6_primary', s)
    assert 'NA/NA' in line and 'bad_total 3/n=3' in line and 'changed 0' in line
    poses = {p: None for p in ids}
    d = _paired_decisions(poses, met, poses, met, ids, scene)
    assert d['both_missing_pairs'] == 3 and d['changed_pairs'] == 0


if __name__ == '__main__':
    tests = [test_d6_objective_math_and_ablations, test_d6_selection_binding_and_rejections, test_d6_eval_helpers]
    for t in tests:
        t(); print('PASS', t.__name__)
    base = ROOT / 'output/freereg_d6/unit_tests_tmp'
    if base.exists(): shutil.rmtree(base)
    print('D6 unit tests PASS %d/%d' % (len(tests), len(tests)))
