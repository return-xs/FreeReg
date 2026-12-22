"""QA for unified D1-D3 core and representation builders (canonical environment).

Checks:
- core_vs_direct_TF: compute_d1_d3_fields equals direct TF D1-D3 calls exactly.
- dense_raw_vs_legacy_fixed: new dense_source_grid+raw_target_field data/objective
  equals historical fixed builder exactly (same environment).
- point2500_filled_vs_legacy_d3cache: reports frozen-cache differences separately;
  exact equality to frozen cache is only expected when replaying that cache and is
  disclosed (caches may have been produced in another dependency environment).
Exits non-zero on any declared QA failure.
"""
from __future__ import annotations
import argparse, json, sys, traceback
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, paths, get_K
from experiments.freereg_swapview.fixed_field_proposal import build_fixed_source_data
from experiments.freereg_swapview.d3cache_proposal import build_d3cache_source_data
from experiments.freereg_swapview.structure_representations import (
    build_representation_inputs, environment_fingerprint, D1D3_IMPL,
)
from experiments.freereg_swapview.d1d3_core import compute_d1_d3_fields
from experiments.freereg_coarsepose import thresholdfree_features as TF
from scipy.spatial.transform import Rotation as Rot

def _md(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.shape != b.shape:
        return dict(shape_a=list(a.shape), shape_b=list(b.shape),
                    max_abs=None, mean_abs=None, finite=False)
    fin = bool(np.isfinite(a).all() and np.isfinite(b).all())
    if not fin:
        return dict(shape_a=list(a.shape), shape_b=list(b.shape),
                    max_abs=None, mean_abs=None, finite=False)
    d = np.abs(a - b)
    return dict(shape_a=list(a.shape), shape_b=list(b.shape),
                max_abs=float(d.max()) if d.size else 0.0,
                mean_abs=float(d.mean()) if d.size else 0.0, finite=True)

def _score_diff(o1, o2, seed=7):
    rng = np.random.RandomState(seed)
    T = np.tile(np.eye(4), (12, 1, 1))
    T[:, :3, :3] = Rot.random(12, random_state=rng).as_matrix()
    T[:, :3, 3] = rng.uniform(-1, 1, (12, 3))
    s1 = np.asarray(o1.score_batch_T(T), float)
    s2 = np.asarray(o2.score_batch_T(T), float)
    return dict(max_abs_score=float(np.max(np.abs(s1 - s2))) if s1.size else None,
                finite=bool(np.isfinite(s1).all() and np.isfinite(s2).all()))

def compare_one(pid, row, K):
    pp = paths('7scenes', row)
    Ds = np.load(pp['source_da3']).astype(np.float32)
    Q = np.load(pp['target_cloud']).astype(np.float64)
    H, W = Ds.shape
    out = {}
    # independent direct TF D1-D3 reference vs core
    feat_d, edge_d = compute_d1_d3_fields(Ds, K, stride=4)
    feat_tf = TF.local_features(Ds, K, stride=4)
    mix_tf = TF.plane_mixture(feat_tf, k_max=6)
    edge_tf = np.asarray(TF.continuous_edge_field(feat_tf, mix_tf)['edge_score'], np.float64)
    out['core_vs_direct_tf'] = dict(
        raw_edge=_md(edge_d, edge_tf), Dc=_md(feat_d['Dc'], feat_tf['Dc']),
        N=_md(feat_d['N'], feat_tf['N']), vc=_md(feat_d['vc'], feat_tf['vc']))
    # dense+raw new vs legacy fixed
    old_obj, old = build_fixed_source_data(Ds, Q, K, K, H, W)
    new_obj, new = build_representation_inputs(
        Ds, Q, K, H, W, source_rep='dense_source_grid', target_rep='raw_target_field')
    out['dense_raw_vs_legacy_fixed'] = dict(
        grid_E_s=_md(old_obj.E_s, new_obj.E_s), grid_N_s=_md(old_obj.N_s, new_obj.N_s),
        grid_logD_s=_md(old_obj.logD_s, new_obj.logD_s),
        grid_vc_s=_md(old_obj.vc_s, new_obj.vc_s),
        proposal_E_s=_md(old['E_s'][old['feat_s']['vc']], new['E_s'][new['feat_s']['vc']]),
        proposal_X=_md(old['feat_s']['X'][old['feat_s']['vc']], new['feat_s']['X'][new['feat_s']['vc']]),
        proposal_N=_md(old['feat_s']['N'][old['feat_s']['vc']], new['feat_s']['N'][new['feat_s']['vc']]),
        target_X=_md(old['X_t'], new['X_t']), target_N=_md(old['N_t'], new['N_t']),
        target_w=_md(old['w_t'], new['w_t']), target_pid=_md(old['pid_t'], new['pid_t']),
        score=_score_diff(old_obj, new_obj))
    # pointcache+filled new vs legacy cache loader (report difference, not tolerance)
    old_obj, old = build_d3cache_source_data(Ds, Q, K, H, W, row, '7scenes')
    new_obj, new = build_representation_inputs(
        Ds, Q, K, H, W, source_rep='point_cache_2500', target_rep='filled_target_field')
    rep = dict(
        grid_E_s=_md(old_obj.E_s, new_obj.E_s), grid_N_s=_md(old_obj.N_s, new_obj.N_s),
        grid_logD_s=_md(old_obj.logD_s, new_obj.logD_s),
        grid_vc_s=_md(old_obj.vc_s, new_obj.vc_s),
        proposal_E_s=_md(old['E_s'], new['E_s']),
        proposal_X=_md(old['feat_s']['X'], new['feat_s']['X']),
        proposal_N=_md(old['feat_s']['N'], new['feat_s']['N']),
        target_X=_md(old['X_t'], new['X_t']), target_N=_md(old['N_t'], new['N_t']),
        target_w=_md(old['w_t'], new['w_t']), score=_score_diff(old_obj, new_obj))
    # verify required leaves exist, non-empty expected shapes and finite in new rep
    req_shapes = dict(proposal_X=(2500, 3), proposal_N=(2500, 3), proposal_E_s=(2500,),
                      target_X=(2500, 3), target_N=(2500, 3), target_w=(2500,))
    contract_errors = []
    for k, shp in req_shapes.items():
        v = rep.get(k)
        if not isinstance(v, dict) or tuple(v.get('shape_a', ())) != shp or tuple(v.get('shape_b', ())) != shp:
            contract_errors.append('shape_' + k)
        elif not v.get('finite'):
            contract_errors.append('nonfinite_' + k)
    for k in ('grid_E_s', 'grid_N_s', 'grid_logD_s', 'grid_vc_s'):
        v = rep.get(k)
        if not isinstance(v, dict) or not v.get('finite') or v.get('max_abs') != 0.0:
            contract_errors.append('grid_core_' + k)
    sc = rep.get('score', {})
    if not isinstance(sc, dict) or not sc.get('finite') or sc.get('max_abs_score') is None or             not np.isfinite(sc['max_abs_score']):
        contract_errors.append('nonfinite_score')
    # exact equality only where legacy loaded the same floats and env; check with correct score key
    vals = [v for k, v in rep.items() if k != 'score']
    all_exact = all(v.get('finite') and v.get('max_abs') == 0.0 for v in vals) and         bool(sc.get('finite')) and sc.get('max_abs_score') == 0.0
    out['point2500_filled_vs_legacy_frozen_cache'] = dict(
        exact_equality=bool(all_exact), contract_ok=bool(len(contract_errors) == 0),
        contract_errors=contract_errors, fields=rep,
        note='frozen cache may come from a different dependency environment; new representation rebuild is canonical')
    # recursive finite check over all numeric leaves in rep
    def _finite_tree(x):
        if isinstance(x, dict):
            if 'finite' in x and x['finite'] is False:
                return False
            return all(_finite_tree(v) for v in x.values())
        if isinstance(x, (list, tuple)):
            return all(_finite_tree(v) for v in x)
        if isinstance(x, (int, float, np.floating, np.integer)) and not isinstance(x, bool):
            return bool(np.isfinite(float(x)))
        return True
    out['finite_ok'] = bool(_finite_tree(out)) and bool(len(contract_errors) == 0)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs-file', default='output/freereg_swapview/named6_pairs.json')
    ap.add_argument('--out', default='output/freereg_swapview/validate_representation_equivalence_v2.json')
    a = ap.parse_args()
    man = load_manifest('7scenes'); ids = [r['pair_id'] for r in json.load(open(ROOT / a.pairs_file))['pairs']]
    rows = []; failures = []
    for pid in ids:
        row = man[pid]; K = get_K('7scenes', row)
        try:
            rec = compare_one(pid, row, K); rec['pair_id'] = pid; rec['error'] = None
            core_bad = any(v.get('max_abs') != 0.0 or not v.get('finite', True)
                           for v in rec['core_vs_direct_tf'].values())
            dense_bad = any(v.get('max_abs') != 0.0 or not v.get('finite', True)
                            for k, v in rec['dense_raw_vs_legacy_fixed'].items()
                            if k != 'score')
            score_bad = rec['dense_raw_vs_legacy_fixed']['score'].get('max_abs_score') != 0.0 or \
                not rec['dense_raw_vs_legacy_fixed']['score'].get('finite', False)
            if not rec['finite_ok']:
                failures.append((pid, 'filled_contract_or_nonfinite'))
            if rec['point2500_filled_vs_legacy_frozen_cache'].get('contract_errors'):
                failures.append((pid, 'filled_contract:' + ','.join(
                    rec['point2500_filled_vs_legacy_frozen_cache']['contract_errors'][:3])))
            if core_bad:
                failures.append((pid, 'core_vs_direct_tf'))
            if dense_bad or score_bad:
                failures.append((pid, 'dense_raw_vs_legacy_fixed'))
        except Exception:
            rec = dict(pair_id=pid, error=traceback.format_exc())
            failures.append((pid, 'exception'))
        rows.append(rec)
        print(pid, 'err', rec['error'] is not None, flush=True)
    summary = dict(
        n=len(rows), n_error=int(sum(r['error'] is not None for r in rows)),
        failures=failures, passed=bool(len(failures) == 0),
        environment=environment_fingerprint(), d1d3_impl=D1D3_IMPL,
        criteria='core exact vs direct TF; dense+raw exact vs legacy fixed; all finite; '
                 'point2500+filled frozen-cache difference reported separately')
    out = dict(meta=dict(pairs_file=a.pairs_file, **summary), rows=rows)
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=1)
    print(json.dumps(summary, indent=1))
    print('saved', outp)
    raise SystemExit(0 if summary['passed'] else 1)

if __name__ == '__main__': main()
