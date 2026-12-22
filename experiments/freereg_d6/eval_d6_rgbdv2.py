"""Phase-2 offline evaluator for R1 D6 vs frozen R0 default (same 231 pairs).

Reads R1 selection and R0 frozen selection + proposal bindings BEFORE loading
GT manifest; verifies D6 binding schema, R0 binding, shared manifest/inputs,
then loads GT manifest and evaluates fixed 231 denominator with AGENTS v2.
Missing/invalid method outputs remain invalid metrics in denominator.
"""
from __future__ import annotations
import argparse, json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_rgbdv2.rgbdv2_common import (
    load_gt_manifest, sha256_file, T_gt_c2i, MANIFEST, N_EXPECTED,
)
from experiments.freereg_rgbdv2.rgbdv2_binding import (
    load_proposal_bundle, validate_selection_binding,
)
from experiments.freereg_rgbdv2.rgbdv2_provenance import target_inputs_sha256
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair, valid_T
from experiments.freereg_rgbdv2.eval_rgbdv2 import _summarize, _paired, _invalid_metric, _valid_metric
from experiments.freereg_d6.d6_sourceview import D6_METHODS
from experiments.freereg_d6.d6_binding import validate_d6_selection_binding

R0_DEFAULT_FROZEN_RR = 0.6512031509949333


def _path_from_meta(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def _load_r1_binding(sel_path):
    sel_doc = json.load(open(sel_path))
    meta = sel_doc.get('meta') or {}
    if meta.get('complete') is not True or bool(meta.get('subset')) is not False:
        raise ValueError('R1 D6 selection not complete official output')
    if int(meta.get('n', -1)) != N_EXPECTED or int(meta.get('n_manifest', -1)) != N_EXPECTED:
        raise ValueError('R1 selection n/n_manifest must be 231')
    rows_raw = sel_doc.get('rows')
    if not isinstance(rows_raw, list) or len(rows_raw) != N_EXPECTED:
        raise ValueError('R1 selection must have 231 rows')
    ids = [r.get('pair_id') for r in rows_raw if isinstance(r, dict)]
    if len(ids) != N_EXPECTED or len(set(ids)) != N_EXPECTED:
        raise ValueError('R1 selection duplicate/malformed ids')
    manifest_sha = meta.get('inference_manifest_sha256')
    inf_path = _path_from_meta(meta.get('manifest', ''))
    if not inf_path.is_file() or sha256_file(inf_path) != manifest_sha:
        raise ValueError('R1 inference manifest digest mismatch')
    pfiles = meta.get('proposal_files') or {}
    pdig = meta.get('proposal_file_sha256') or {}
    if set(pfiles) != set(pdig):
        raise ValueError('R1 proposal files/digests keys mismatch')
    if not {'anchor', 'd4', 'sp_raw'}.issubset(pfiles):
        raise ValueError('R1 missing anchor/d4/sp_raw proposals')
    sp_paths = {k: (str(_path_from_meta(pfiles[k])) if pfiles.get(k) else None)
                for k in ('sp_raw', 'sp_filled', 'sp_point')}
    bundle = load_proposal_bundle(_path_from_meta(pfiles['anchor']), _path_from_meta(pfiles['d4']),
                                  sp_paths, expected_ids=set(ids), require_complete=True,
                                  manifest_sha=manifest_sha,
                                  expected_da3_meta_sha256=meta.get('da3_meta_sha256'),
                                  expected_base=meta.get('base'),
                                  expected_target_inputs_sha256=meta.get('target_inputs_sha256'))
    # bundle paths keys must equal meta proposal_files keys
    if set(bundle['paths']) != set(pfiles) or bundle['digests'] != pdig:
        raise ValueError('R1 proposal paths/digests mismatch meta')
    rows_by_id, Ts = validate_d6_selection_binding(sel_doc, bundle, manifest_sha,
                                                   require_complete=True, expected_ids=set(ids))
    return sel_doc, rows_by_id, manifest_sha


def _load_r0_binding(sel_path, r1_manifest_sha, r1_meta):
    sel_doc = json.load(open(sel_path))
    meta = sel_doc.get('meta') or {}
    if meta.get('complete') is not True or bool(meta.get('subset')) is not False:
        raise ValueError('R0 selection not complete official output')
    if int(meta.get('n', -1)) != N_EXPECTED or int(meta.get('n_manifest', -1)) != N_EXPECTED:
        raise ValueError('R0 selection n mismatch')
    if meta.get('inference_manifest_sha256') != r1_manifest_sha:
        raise ValueError('R0/R1 manifest digest mismatch')
    for k in ('da3_meta_sha256', 'base', 'target_inputs_sha256'):
        if meta.get(k) != r1_meta.get(k):
            raise ValueError(f'R0/R1 {k} mismatch')
    rows_raw = sel_doc.get('rows')
    ids = [r.get('pair_id') for r in rows_raw if isinstance(r, dict)]
    if len(ids) != N_EXPECTED or len(set(ids)) != N_EXPECTED:
        raise ValueError('R0 selection duplicate/malformed ids')
    pfiles = meta.get('proposal_files') or {}
    pdig = meta.get('proposal_file_sha256') or {}
    if set(pfiles) != set(pdig):
        raise ValueError('R0 proposal files/digests keys mismatch')
    sp_paths = {k: (str(_path_from_meta(pfiles[k])) if pfiles.get(k) else None)
                for k in ('sp_raw', 'sp_filled', 'sp_point')}
    bundle = load_proposal_bundle(_path_from_meta(pfiles['anchor']), _path_from_meta(pfiles['d4']),
                                  sp_paths, expected_ids=set(ids), require_complete=True,
                                  manifest_sha=r1_manifest_sha,
                                  expected_da3_meta_sha256=meta.get('da3_meta_sha256'),
                                  expected_base=meta.get('base'),
                                  expected_target_inputs_sha256=meta.get('target_inputs_sha256'))
    if bundle['digests'] != pdig:
        raise ValueError('R0 proposal digests mismatch meta')
    rows_by_id, _ = validate_selection_binding(sel_doc, bundle, r1_manifest_sha,
                                               require_complete=True, expected_ids=set(ids))
    for pid, r in rows_by_id.items():
        dm = (r.get('methods') or {}).get('default')
        if not isinstance(dm, dict) or dm.get('T') is None:
            raise ValueError(f'frozen R0 reference default missing for {pid}')
        if not valid_T(np.asarray(dm['T'], dtype=np.float64)):
            raise ValueError(f'frozen R0 reference default invalid T for {pid}')
    return sel_doc, rows_by_id


def _format_method_line(m, s):
    def f(x):
        return 'NA' if x is None else ('%.4f' % x)
    p = s['paired_vs_r0_default']
    return ('%-24s RR %.4f RRE %s/%s RTE %s/%s bad_total %d/n=%d valid %d | vs default rep/reg %d/%d changed %d' % (
        m, s['RR'], f(s['RRE_mean']), f(s['RRE_median']), f(s['RTE_mean']), f(s['RTE_median']),
        s['bad_pose_total'], s['n'], s['n_valid_pairs'],
        p['repairs_total'], p['regressions_total'],
        s['decision_compare_vs_r0_default']['changed_pairs']))


def _pose_compare(Ta, Tb):
    # None = both missing; False = one missing or different; True = equal
    if Ta is None and Tb is None:
        return None
    if Ta is None or Tb is None:
        return False
    try:
        A = np.asarray(Ta, float); B = np.asarray(Tb, float)
        return bool(A.shape == (4, 4) and B.shape == (4, 4) and
                    np.allclose(A, B, rtol=0.0, atol=1e-9))
    except Exception:
        return False


def _paired_decisions(pose_a, met_a, pose_b, met_b, pair_ids, scene_map):
    changed = 0; rep = 0; reg = 0; both_missing = 0
    per_scene = defaultdict(lambda: [0, 0, 0, 0, 0])
    for pid in pair_ids:
        sc = scene_map[pid]
        cmp = _pose_compare(pose_a.get(pid), pose_b.get(pid))
        if cmp is None:
            both_missing += 1
        ch = int(cmp is False)
        changed += ch
        rra = int(met_a[pid]['RR']) if _valid_metric(met_a[pid]) else 0
        rrb = int(met_b[pid]['RR']) if _valid_metric(met_b[pid]) else 0
        if cmp is None:
            per_scene[sc][4] += 1
        if ch:
            per_scene[sc][0] += 1
        if ch and rra == 0 and rrb == 1:
            rep += 1; per_scene[sc][1] += 1
        if ch and rra == 1 and rrb == 0:
            reg += 1; per_scene[sc][2] += 1
        per_scene[sc][3] += 1
    return dict(changed_pairs=int(changed), repairs=int(rep), regressions=int(reg),
                both_missing_pairs=int(both_missing), net_rr_delta_pairs=int(rep - reg),
                per_scene={sc: dict(changed=v[0], repairs=v[1], regressions=v[2], n=v[3],
                                    both_missing=v[4]) for sc, v in sorted(per_scene.items())})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=str(MANIFEST), help='GT manifest (loaded Phase-2 only)')
    ap.add_argument('--selection', default=str(ROOT / 'output/freereg_d6/rgbdv2_d6_selection_r1.json'))
    ap.add_argument('--r0-selection', default=str(ROOT / 'output/freereg_rgbdv2/rgbdv2_selection_r0.json'))
    ap.add_argument('--r0-eval', default=str(ROOT / 'output/freereg_rgbdv2/rgbdv2_eval_r0.json'))
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_d6/rgbdv2_d6_eval_r1.json'))
    a = ap.parse_args()
    sel_doc, r1_rows, manifest_sha = _load_r1_binding(a.selection)
    r1_meta = sel_doc['meta']
    r0_doc, r0_rows = _load_r0_binding(a.r0_selection, manifest_sha, r1_meta)
    r0_meta = r0_doc['meta']
    # shared frozen B14 prefix proposals and retained bank poses must match
    for k in ('anchor', 'd4', 'sp_raw'):
        if r1_meta['proposal_file_sha256'].get(k) != r0_meta['proposal_file_sha256'].get(k):
            raise ValueError(f'R0/R1 shared proposal digest mismatch for {k}')
    if set(r0_rows) != set(r1_rows):
        raise ValueError('R0/R1 selection pair sets differ')
    for pid in r1_rows:
        r1_bank = [int(i) for i in r1_rows[pid]['current_bank14']['retained_indices']]
        r0_bank = [int(i) for i in r0_rows[pid]['current_bank14']['retained_indices']]
        if r1_bank != r0_bank:
            raise ValueError(f'R0/R1 B14 bank indices differ {pid}')
        h0 = [r0_rows[pid]['candidate_pose_sha256'][i] for i in r0_bank]
        h1 = [r1_rows[pid]['candidate_pose_sha256'][i] for i in r1_bank]
        if h0 != h1:
            raise ValueError(f'R0/R1 B14 bank candidate pose hashes differ {pid}')
    # frozen R0 reference eval binding/value
    r0_eval_doc = json.load(open(a.r0_eval))
    r0_eval_binding = r0_eval_doc.get('binding') or {}
    if r0_eval_binding.get('inference_manifest_sha256') != manifest_sha:
        raise ValueError('frozen R0 eval manifest binding mismatch')
    if r0_eval_binding.get('proposal_file_sha256') != r0_meta['proposal_file_sha256']:
        raise ValueError('frozen R0 eval proposal binding mismatch')
    frozen_r0_default = (r0_eval_doc.get('methods') or {}).get('default') or {}
    if frozen_r0_default.get('RR') != R0_DEFAULT_FROZEN_RR:
        raise ValueError('frozen R0 eval default RR != pre-registered constant')
    # GT manifest LAST
    gt_doc = json.load(open(a.manifest))
    if gt_doc.get('inference_manifest_sha256') != manifest_sha:
        raise ValueError('GT manifest inference digest mismatch')
    man = load_gt_manifest(a.manifest)
    pair_ids = [r['pair_id'] for r in man]
    if set(pair_ids) != set(r1_rows) or len(pair_ids) != N_EXPECTED:
        raise ValueError('GT manifest pair set differs from R1 selection')
    if target_inputs_sha256(man) != r1_meta['target_inputs_sha256']:
        raise ValueError('Phase-2 target inputs differ from frozen R1 selection')
    scene_map = {r['pair_id']: r['scene'] for r in man}
    by_id = {r['pair_id']: r for r in man}
    methods = list(D6_METHODS) + ['r0_default']
    metrics = {m: {pid: _invalid_metric() for pid in pair_ids} for m in methods}
    poses = {m: {pid: None for pid in pair_ids} for m in methods}
    for pid in pair_ids:
        r = by_id[pid]
        T_gt = T_gt_c2i(r)
        Q = np.load(r['target_cloud']).astype(np.float64)
        # R0 default reference
        dm = (r0_rows[pid].get('methods') or {}).get('default')
        if isinstance(dm, dict) and dm.get('T') is not None:
            T = np.asarray(dm['T'], float)
            if valid_T(T):
                poses['r0_default'][pid] = T
                try:
                    met = eval_ours_pair(T, T_gt, Q)
                    if _valid_metric(met): metrics['r0_default'][pid] = met
                except Exception:
                    pass
        # R1 methods
        smap = r1_rows[pid].get('selected') or {}
        for m in D6_METHODS:
            item = smap.get(m)
            if not isinstance(item, dict) or item.get('T') is None:
                continue
            T = np.asarray(item['T'], float)
            if not valid_T(T):
                continue
            poses[m][pid] = T
            try:
                met = eval_ours_pair(T, T_gt, Q)
                if _valid_metric(met): metrics[m][pid] = met
            except Exception:
                pass
    summaries = {}
    for m in methods:
        s = _summarize(metrics[m], pair_ids, scene_map)
        s['paired_vs_r0_default'] = _paired(metrics['r0_default'], metrics[m], scene_map, pair_ids)
        s['decision_compare_vs_r0_default'] = _paired_decisions(
            poses['r0_default'], metrics['r0_default'], poses[m], metrics[m], pair_ids, scene_map)
        if m != 'd6_primary' and 'd6_primary' in metrics:
            s['paired_vs_d6_primary'] = _paired(metrics['d6_primary'], metrics[m], scene_map, pair_ids)
            s['decision_compare_vs_d6_primary'] = _paired_decisions(
                poses['d6_primary'], metrics['d6_primary'], poses[m], metrics[m], pair_ids, scene_map)
        summaries[m] = s
    r0_recomp_RR = summaries['r0_default']['RR']
    if summaries['r0_default']['n_valid_pairs'] != N_EXPECTED:
        raise ValueError('frozen R0 default reference not valid for all 231 pairs')
    if abs(float(r0_recomp_RR) - float(R0_DEFAULT_FROZEN_RR)) > 1e-12 or \
            abs(float(r0_recomp_RR) - float(frozen_r0_default['RR'])) > 1e-12:
        raise ValueError(f'frozen R0 default RR drift: {r0_recomp_RR} != {R0_DEFAULT_FROZEN_RR}')
    primary_pass = bool(summaries['d6_primary']['RR'] > R0_DEFAULT_FROZEN_RR)
    out = dict(dataset='rgbdv2', protocol='RGBDV2-R1-D6-20261222; AGENTS v2; fixed 231; exploratory after R0',
               n=N_EXPECTED, n_scenes=len(set(scene_map.values())),
               r0_reference=dict(frozen_eval=str(Path(a.r0_eval).resolve()),
                                 frozen_default_RR=R0_DEFAULT_FROZEN_RR,
                                 recomputed_default_RR=float(r0_recomp_RR),
                                 rr_match=bool(abs(float(r0_recomp_RR) - R0_DEFAULT_FROZEN_RR) <= 1e-12)),
               pre_registered=dict(threshold_R0_default_RR=R0_DEFAULT_FROZEN_RR,
                                   primary_pass=primary_pass),
               binding=dict(scheme='d6_r1', formula_version=r1_meta['formula_version'],
                            d6_constants=r1_meta['d6_constants'],
                            inference_manifest_sha256=manifest_sha,
                            da3_meta_sha256=r1_meta['da3_meta_sha256'],
                            base=r1_meta['base'],
                            target_inputs_sha256=r1_meta['target_inputs_sha256'],
                            r1_proposal_file_sha256=r1_meta['proposal_file_sha256'],
                            r0_selection=str(Path(a.r0_selection).resolve()),
                            r1_selection=str(Path(a.selection).resolve())),
               r1_selection_timing=dict(wall_s=r1_meta.get('wall_s'), jobs=r1_meta.get('jobs'),
                                        mean_row_total_sec=r1_meta.get('mean_row_total_sec'),
                                        env=r1_meta.get('env')),
               methods=summaries,
               primary_vs_r0_default=dict(
                   r0_default_RR=summaries['r0_default']['RR'],
                   d6_primary_RR=summaries['d6_primary']['RR'],
                   delta_RR=float(summaries['d6_primary']['RR'] - summaries['r0_default']['RR']),
                   r0_default_RRE=summaries['r0_default']['RRE_mean'],
                   d6_primary_RRE=summaries['d6_primary']['RRE_mean'],
                   r0_default_RTE=summaries['r0_default']['RTE_mean'],
                   d6_primary_RTE=summaries['d6_primary']['RTE_mean'],
                   r0_default_bad=summaries['r0_default']['bad_pose_total'],
                   d6_primary_bad=summaries['d6_primary']['bad_pose_total']),
               note='GT read only after R1/R0 binding validation; fixed denominator; missing methods stay invalid')
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_name(outp.name + '.tmp')
    json.dump(out, open(tmp, 'w'), indent=1, allow_nan=False); os.replace(tmp, outp)
    for m in ['r0_default'] + list(D6_METHODS):
        print(_format_method_line(m, summaries[m]))
    print('PRIMARY vs R0 default:', json.dumps(out['primary_vs_r0_default'], indent=1))
    print('saved', outp)


if __name__ == '__main__':
    main()
