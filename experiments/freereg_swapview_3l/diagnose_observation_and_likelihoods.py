"""Diagnostics for SwapView-3L revision (2026-12-23):
1) sparse coverage of native/swapped structural observations on example pair;
2) offline view-combination selection on existing dev56 diagnostic candidate pools.
Offline only; no method/default changes.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import (
    load_manifest, source_cloud_from_depth, render_raw_depth_ids)
from experiments.freereg_swapview_3l import swap3l_common as S
from experiments.freereg_swapview_3l.summarize_pilot import summarize_rows

PAIR_ID = 'pair_104ce87bf0204d87deb76839'


def sparse_diag():
    D = json.load(open(ROOT / 'output/freereg_swapview_3l/pilot_ind4_v3.json'))
    r = [x for x in D['rows'] if x['pair_id'] == PAIR_ID][0]
    T = np.asarray(r['selections']['Swap3L_full']['T'], float)
    row = load_manifest('7scenes')[PAIR_ID]
    eng = S.Swap3LEngine(row, '7scenes')
    obs_t2s = eng._swapped_target_in_source(T)
    obs_s2t = eng._swapped_source_in_target(T)
    total = ((eng.H + 3) // 4) * ((eng.W + 3) // 4)
    out = dict(pair_id=PAIR_ID, scene=row['scene'], H=eng.H, W=eng.W,
               stride=eng.stride, total_coarse_cells=int(total),
               source_full_cloud=int(len(eng.C_s)),
               target_cloud=int(len(eng.Q)), observations={})
    for name, ob in [('native_source', eng.obs_s), ('native_target_raw', eng.obs_t),
                     ('swap_target_to_source', obs_t2s), ('swap_source_to_target', obs_s2t)]:
        out['observations'][name] = dict(
            n_points=int(len(ob['X'])),
            coarse_coverage=float(len(ob['X']) / total),
            w_mean=float(ob['w'].mean()),
            w_positive_frac=float((ob['w'] > 0).mean()),
            meta={k: ob['meta'].get(k) for k in
                  ('support_frac', 'valid_coarse_frac', 'spacing_px',
                   'winner_id_unique', 'render_splat', 'render_radius_px')})
    Tinv = S._inv_se3(T)
    for name, cloud, K in [('raw_target_to_source', S._apply_T_points(eng.Q, Tinv), eng.K_s),
                           ('raw_source_to_target', S._apply_T_points(eng.C_s, T), eng.K_t)]:
        Dd, supp, sp, _win, _coll = render_raw_depth_ids(cloud, K, eng.H, eng.W, radius=eng.radius)
        out['renders_' + name] = dict(
            pixel_depth_nonzero=float((Dd > 0).mean()),
            pre_splat_support=float(supp.mean()),
            spacing_px=float(sp),
            coarse_depth_nonzero=float((Dd[::4, ::4] > 0).mean()))
    return out


def _candidates(r):
    arr = []
    for tags in ('initial', 'probes', 'checkpoints', 'refined'):
        arr.extend(r.get(tags, []))
    by = {}; order = []
    for x in arr:
        key = np.asarray(x['T'], float).tobytes()
        if key not in by:
            by[key] = x; order.append(key)
        elif 'metrics_offline' in x and 'metrics_offline' not in by[key]:
            by[key] = x
    return [by[k] for k in order]


def _score(rec, keys):
    reg = rec['result']['regimes']
    return sum(float(reg[a][k]) for a in ('sel', 'search') for k in keys if a in reg)


COMBOS = {
    'native': ('log_native',),
    'srcview': ('log_srcview',),
    'tgtview': ('log_tgtview',),
    'native+src': ('log_native', 'log_srcview'),
    'native+tgt': ('log_native', 'log_tgtview'),
    'src+tgt': ('log_srcview', 'log_tgtview'),
    'native+src+tgt': ('log_native', 'log_srcview', 'log_tgtview'),
}


def combo_diag():
    out = {}
    for fn in ('pilot_ind56_initial.json', 'pilot_ind4_v3.json', 'pilot_7scenes_diag_v3.json'):
        D = json.load(open(ROOT / 'output/freereg_swapview_3l' / fn))
        rows = D['rows']
        res = {}
        for name, keys in COMBOS.items():
            newrows = []
            for r in rows:
                cand = _candidates(r)
                vals = [_score(c, keys) for c in cand]
                finite = [v for v in vals if np.isfinite(v)]
                chosen = (cand[int(np.nanargmax(np.where(np.isfinite(vals), vals, -np.inf)))]
                          if finite else None)
                sel = ({'ablation': chosen['metrics_offline']}
                       if chosen is not None and 'metrics_offline' in chosen else {})
                newrows.append(dict(pair_id=r['pair_id'], scene=r['scene'],
                                    error=None, selected_metrics=sel))
            s = summarize_rows(newrows, expected_ids=[r['pair_id'] for r in rows],
                               baseline='ablation')
            m = s['methods'].get('ablation', {})
            res[name] = {k: m.get(k) for k in
                         ('RR', 'RRE_mean', 'RTE_mean', 'bad_pose')}
        out[fn] = dict(n=len(rows), combinations=res)
    return out


def cross_swap_proto():
    """Exploratory prototype for user's two-likelihood definition:
    A=srcview pcd field vs B_back=T^-1(tgtview rgb field), in source camera.
    Simple point-nearest/response sketch only; NOT the proposed fixed-grid field likelihood.
    GT used only to construct offline wrong-pose contrast.
    """
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation as Rot
    from experiments.freereg_swapview.swapview_common import T_gt_s2t
    D = json.load(open(ROOT / 'output/freereg_swapview_3l/pilot_ind4_v3.json'))
    man = load_manifest('7scenes')
    out = []
    for r in D['rows']:
        pid = r['pair_id']; row = man[pid]
        eng = S.Swap3LEngine(row, '7scenes')
        Tg = T_gt_s2t(row)
        Tw = Tg.copy(); Tw[:3, :3] = Tg[:3, :3] @ Rot.from_euler('y', 15.0, degrees=True).as_matrix()
        Tw[:3, 3] = Tg[:3, 3] + np.array([0.15, 0.0, 0.0])
        rec = dict(pair_id=pid, scene=row['scene'], poses={})
        for lab, T in (('gt', Tg), ('wrong', Tw)):
            A = eng._swapped_target_in_source(T)
            B = eng._swapped_source_in_target(T)
            Bx = S._apply_T_points(B['X'], S._inv_se3(T))
            d, j = cKDTree(Bx).query(A['X'])
            resp = np.exp(-0.5 * (d / 0.3) ** 2) * A['w'] * B['w'][j]
            rec['poses'][lab] = dict(median_NN_A_to_B=float(np.median(d)),
                                     mean_response=float(resp.mean()),
                                     n_A=int(len(A['X'])), n_B=int(len(B['X'])))
        rec['gt_response_gt_wrong'] = bool(
            rec['poses']['gt']['mean_response'] > rec['poses']['wrong']['mean_response'])
        out.append(rec)
    return out


def main():
    out = dict(pair_sparsity=sparse_diag(), view_combinations=combo_diag(),
               cross_swap_proto_4pairs=cross_swap_proto())
    outp = ROOT / 'output/freereg_swapview_3l/diagnose_20261223.json'
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=1)
    print('saved', outp)
    print(json.dumps(out, indent=1)[:2500])


if __name__ == '__main__':
    main()
