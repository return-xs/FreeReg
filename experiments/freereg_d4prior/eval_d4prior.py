"""Independent offline evaluator for D4-PriorFusion pose files.

Consumes only pose JSON + GT manifest; never recomputes/search candidates.
Uses unified AGENTS v2 eval_ours_pair fixed-denominator scene-macro metrics.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, platform, sys, time
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.freereg_d4prior.d4prior_common import (
    DATASETS, FILE_PREFIX, OUT, D4PRIOR_VERSION, ARMS, read_json, to_builtin,
    atomic_write_json, ensure_output_path, sha256_file, sha256_json, valid_T,
    code_fingerprint, load_inference_manifest, pair_fingerprints,
)
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
from experiments.freereg_rgbdv2.eval_rgbdv2 import _summarize, _paired

DEFAULT_REPRO_TOL = 1e-6
NONWORSE_TOL = 1e-12
SUMMARY_KEYS = ('RR', 'RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median',
                'bad_pose_rate', 'bad_pose_total', 'n_valid_pairs')
FINITE_KEYS = ('RR', 'RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median', 'bad_pose_rate')
USER_GOALS = {'7scenes': 0.5424, 'scannet': 0.7324, 'rgbdv2': None}

EVAL_SPECS = {
    '7scenes': dict(
        n=2629,
        gt_manifest=ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json',
        gt_sha='70e33ed1608ab0aacf756a2212cbb32b04c16c0cd8776c2df6f2fc78b1cdee1e',
        inference_manifest=ROOT / 'output/freereg_d1d/inference_manifest_7s.json',
        inf_sha='853e56e5f5bb4e579e1d6672e12cb825d5f26b3960ec47fe78c7bc2a1ecbe787',
        ref_summary=ROOT / 'output/freereg_d1d/multirep_diagnosis_summary_7s_control.json',
        ref_sha='2bfe9902924086bddbb55366429cc36ec9abeffb4b03f9fa1b357334c1935be9',
        default_poses=ROOT / 'output/freereg_densepool/7s_selection.json',
        default_poses_sha='dfd3be6ea962c73330659ede68831cf351dd6f14ca23b014ada12c0c2913552d',
    ),
    'scannet': dict(
        n=551,
        gt_manifest=ROOT / 'output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json',
        gt_sha='c4d5acfb4b5203b108d84f1e08a5e1f6a834a2e89c402aa17add08f7b012331c',
        inference_manifest=ROOT / 'output/freereg_d1d/inference_manifest_scannet.json',
        inf_sha='4939de271e038229164f01b1e53d5caa80a3acdc78a75852bd3bf74cc882cdca',
        ref_summary=ROOT / 'output/freereg_d1d/multirep_diagnosis_summary_scannet.json',
        ref_sha='f7098e5a2785979cbd484e8fa205fda70e2fa904c0a304f26efb521c8801a461',
        default_poses=ROOT / 'output/freereg_densepool/sn_selection.json',
        default_poses_sha='9708e021d0fc03ed2e240ca39281c71d7ae4c173d286230ce2f5528e4fe1e468',
    ),
    'rgbdv2': dict(
        n=231,
        gt_manifest=ROOT / 'output/freereg_coarsepose/manifests/rgbdv2_test_matchable_overlap50.json',
        gt_sha='255f7297fbb77574e465db2c7497b6368ab4dfc9a5bea9603e59ba08cf287b76',
        inference_manifest=ROOT / 'output/freereg_coarsepose/manifests/rgbdv2_test_matchable_overlap50_inference.json',
        inf_sha='746329677c31f05c0aafe0db229f4d9cb23246489942863e69c2e1d10a80b785',
        default_ref=ROOT / 'output/freereg_rgbdv2/rgbdv2_eval_r0.json',
        default_ref_sha='a5dc29261275e7bc5a2bff5d9901ec5ae8afc509f2df814396b5442236585ab6',
        da3_ref=ROOT / 'output/freereg_rgbdv2_da3ref/rgbdv2_da3ref_eval.json',
        da3_ref_sha='9dc8468dbcd1c05d2a584181fdf94638764a55736206c62542c75659733a21a8',
        default_poses=ROOT / 'output/freereg_densepool/rgbdv2_selection.json',
        default_poses_sha='57dc130ec89c585403a5e511f94c849b18de979870e5251761189312d6b4372d',
    ),
    '7scenes_dev28': dict(
        n=28,
        gt_manifest=ROOT / 'output/freereg_d4prior/dev28_gt_manifest.json',
        gt_sha='7d10825a721a81b2e8c0bd970e6e72066e7bd5ccb77b80237b9e0cf7731133ff',
        inference_manifest=ROOT / 'output/freereg_d4prior/val322_dev28_inference_manifest.json',
        inf_sha='66fe1bef378bd77078044b2674dd1fc552ffe5ca97f196656a4d93e71dd1c64e',
        ref_summary=None, ref_sha=None, default_poses=None, default_poses_sha=None,
    ),
    '7scenes_val': dict(
        n=322,
        gt_manifest=ROOT / 'output/freereg_coarsepose/manifests/7scenes_val_subset300_overlap50.json',
        gt_sha='d2ce080917b13fd6905f40ec5e56806bbdb57f52ab069d6b4076e6d3123cfafe',
        inference_manifest=ROOT / 'output/freereg_d4prior/val322_inference_manifest.json',
        inf_sha='ee0c614940b84f0ff05bfda7f7fa7c660db1181dca6ce942283dc9dcb7f7da7d',
        ref_summary=None, ref_sha=None, default_poses=None, default_poses_sha=None,
    ),
}


def _check_sha(path, expected, label):
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f'{label}: pinned SHA mismatch {actual} != {expected}')
    return actual


def _finite(x):
    try:
        return x is not None and bool(np.isfinite(float(x)))
    except Exception:
        return False


def _validate_metrics_block(d, label):
    if not isinstance(d, dict):
        raise ValueError(f'{label}: missing')
    for k in FINITE_KEYS:
        if not _finite(d.get(k)):
            raise ValueError(f'{label}: missing/nonfinite {k}')
    for k in ('bad_pose_total', 'n_valid_pairs'):
        if d.get(k) is None:
            raise ValueError(f'{label}: missing {k}')


def load_references(dataset):
    spec = EVAL_SPECS[dataset]
    if dataset in ('7scenes_val', '7scenes_dev28'):
        return None, None, None, None, None, None
    if dataset in ('7scenes', 'scannet'):
        _check_sha(spec['ref_summary'], spec['ref_sha'], f'{dataset}.ref_summary')
        doc = read_json(spec['ref_summary'])
        if doc.get('dataset') != dataset or int(doc.get('n_pairs', -1)) != spec['n']:
            raise ValueError(f'{dataset}: reference summary dataset/n mismatch')
        default_ref = doc.get('default_reproduced'); da3_ref = doc.get('da3_reference')
        _validate_metrics_block(default_ref, f'{dataset}.default_ref')
        _validate_metrics_block(da3_ref, f'{dataset}.da3_ref')
        return ({k: default_ref.get(k) for k in SUMMARY_KEYS},
                {k: da3_ref.get(k) for k in SUMMARY_KEYS},
                str(spec['ref_summary']), spec['ref_sha'],
                str(spec['ref_summary']), spec['ref_sha'])
    _check_sha(spec['default_ref'], spec['default_ref_sha'], 'rgbdv2.default_ref')
    doc = read_json(spec['default_ref'])
    if doc.get('dataset') != 'rgbdv2' or int(doc.get('n', -1)) != spec['n']:
        raise ValueError('rgbdv2: default reference dataset/n mismatch')
    default_ref = doc.get('methods', {}).get('default')
    _validate_metrics_block(default_ref, 'rgbdv2.default_ref')
    _check_sha(spec['da3_ref'], spec['da3_ref_sha'], 'rgbdv2.da3_ref')
    d3 = read_json(spec['da3_ref'])
    if d3.get('dataset') != 'rgbdv2' or d3.get('meta', {}).get('complete') is not True:
        raise ValueError('rgbdv2: DA3 reference incomplete/mismatch')
    da3 = {}
    for key, src in (('l246', 'da3_prune_l246'), ('l046', 'da3_prune_l046')):
        v = d3.get('methods', {}).get(src)
        _validate_metrics_block(v, f'rgbdv2.da3.{key}')
        da3[key] = {k: v.get(k) for k in SUMMARY_KEYS}
    return ({k: default_ref.get(k) for k in SUMMARY_KEYS}, da3,
            str(spec['default_ref']), spec['default_ref_sha'],
            str(spec['da3_ref']), spec['da3_ref_sha'])


def _delta(new, ref):
    if ref is None:
        return None
    return {k: (None if new.get(k) is None or ref.get(k) is None
                else float(new[k]) - float(ref[k])) for k in SUMMARY_KEYS}


def _checks(new, default, da3, dataset):
    out = {}
    if default is not None:
        nw = {}
        for k in ('RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median',
                  'bad_pose_rate', 'bad_pose_total'):
            nw[k] = bool(new[k] is not None and default[k] is not None and
                         float(new[k]) <= float(default[k]) + NONWORSE_TOL)
        nw['n_valid_pairs'] = bool(int(new['n_valid_pairs']) >= int(default['n_valid_pairs']))
        out['nonworse_default'] = nw
        out['all_nonworse_default'] = bool(all(nw.values()))
    if da3 is not None:
        if dataset == 'rgbdv2':
            rr_l246 = bool(float(new['RR']) > float(da3['l246']['RR']))
            rr_l046 = bool(float(new['RR']) > float(da3['l046']['RR']))
            rr_ok = bool(rr_l246 and rr_l046)
            out['RR_gt_DA3_l246'] = rr_l246; out['RR_gt_DA3_l046'] = rr_l046
        else:
            rr_ok = bool(float(new['RR']) > float(da3['RR']))
        out['RR_gt_DA3'] = rr_ok
    else:
        rr_ok = True
    required = all(new.get(k) is not None for k in SUMMARY_KEYS)
    no_zero = all(int(s['n_valid']) > 0 for s in new['per_scene'])
    out['required_metrics_defined'] = bool(required)
    out['no_scene_without_valid_pose'] = bool(no_zero)
    goal = USER_GOALS.get(dataset)
    goal_ok = True
    if goal is not None:
        goal_ok = bool(float(new['RR']) >= float(goal) - NONWORSE_TOL)
        out['user_rr_goal_threshold'] = float(goal)
        out['user_rr_goal_met'] = goal_ok
    if default is not None and da3 is not None:
        out['all_required_and_regression_checks_pass'] = bool(
            rr_ok and out.get('all_nonworse_default', False) and required
            and no_zero and goal_ok)
    else:
        # No default/DA3 reference: this is a development split. Do NOT expose
        # a pass flag that could be mistaken for M1/M2 GO; only completeness.
        out['completeness_pass'] = bool(required and no_zero and goal_ok)
        out['all_required_and_regression_checks_pass'] = None
    return out


def _load_default_poses(dataset, spec, expected_ids):
    if spec.get('default_poses') is None:
        return None
    path = spec['default_poses']
    if not path.is_file():
        raise FileNotFoundError(f'default poses missing {path}')
    if sha256_file(path) != spec['default_poses_sha']:
        raise ValueError(f'{dataset}: default poses SHA mismatch')
    doc = read_json(path); rows = doc.get('rows')
    if not isinstance(rows, list) or len(rows) != len(expected_ids):
        raise ValueError(f'{dataset}: default poses rows length mismatch')
    out = {}
    for r in rows:
        pid = r.get('pair_id')
        if pid not in expected_ids or pid in out:
            raise ValueError(f'{dataset}: default poses pair mismatch {pid}')
        sel = r.get('default_selected') or {}
        T = np.asarray(sel.get('T'), dtype=np.float64)
        if not valid_T(T):
            raise ValueError(f'{dataset}: invalid default T {pid}')
        out[pid] = T
    if set(out) != set(expected_ids):
        raise ValueError(f'{dataset}: default poses missing pair IDs')
    return out


def _validate_pose_before_gt(dataset, pose_path):
    spec = EVAL_SPECS[dataset]
    pose_path = Path(pose_path)
    pose_doc = read_json(pose_path)
    pm = pose_doc.get('meta') or {}
    if pm.get('dataset') != dataset:
        raise ValueError(f'{dataset}: pose dataset mismatch')
    arch = pm.get('architecture'); ver = pm.get('architecture_version'); arm = pm.get('arm')
    allowed_combo = (
        (arch == 'D4-PriorFusion' and ver == D4PRIOR_VERSION and
         arm in tuple(a for a in ARMS if a != 'D4_FULL_FALLBACK')) or
        (arch == 'D4-PriorFusion-Full' and ver == D4PRIOR_VERSION and
         arm == 'D4_FULL_FALLBACK') or
        (arch == 'MVF-D4D5' and ver == 'mvf_d4d5_v1_20261222' and arm == 'MVF_MAIN')
    )
    if not allowed_combo:
        raise ValueError(f'{dataset}: invalid architecture/version/arm combination '
                         f'({arch!r},{ver!r},{arm!r})')
    if pm.get('inference_only') is not True or pm.get('gt_read') is not False:
        raise ValueError(f'{dataset}: pose meta isolation flags invalid')
    if pm.get('complete') is not True or pm.get('subset') is not False:
        raise ValueError(f'{dataset}: pose file not complete official output')
    if int(pm.get('n_manifest', -1)) != spec['n'] or int(pm.get('n_processed', -1)) != spec['n'] or \
            int(pm.get('n_success', -1)) != spec['n'] or int(pm.get('n_errors', -1)) != 0 or \
            int(pm.get('n_missing', -1)) != 0:
        raise ValueError(f'{dataset}: pose meta counts invalid/incomplete')
    code_fp, _ = code_fingerprint()
    if pm.get('code_fingerprint') != code_fp:
        raise ValueError(f'{dataset}: pose code_fingerprint != current code')
    if pm.get('manifest_sha256') != spec['inf_sha']:
        raise ValueError(f'{dataset}: pose manifest_sha256 mismatch fixed inference manifest')
    if Path(pm.get('manifest', '')).resolve() != spec['inference_manifest'].resolve():
        raise ValueError(f'{dataset}: pose manifest path mismatch')
    if arch == 'MVF-D4D5':
        ev_rel = pm.get('evidence_source'); ev_sha = pm.get('evidence_sha256')
        if not isinstance(ev_rel, str) or not Path(ev_rel).is_file():
            raise ValueError(f'{dataset}: MVF evidence_source missing')
        if sha256_file(Path(ev_rel)) != ev_sha:
            raise ValueError(f'{dataset}: MVF evidence SHA mismatch')
        from experiments.freereg_multirep.multirep_common import get_dataset_spec
        pspec = get_dataset_spec(dataset)
        prop_hashes = pm.get('proposal_hashes')
        if not isinstance(prop_hashes, dict) or set(prop_hashes) != set(pspec['proposal_files']):
            raise ValueError(f'{dataset}: MVF proposal_hashes keys mismatch')
        for k, (f, _key) in pspec['proposal_files'].items():
            if sha256_file(f) != prop_hashes[k]:
                raise ValueError(f'{dataset}: MVF proposal file SHA mismatch {k}')
    _path, inf_rows = load_inference_manifest(dataset)
    man_sha_for_fp = sha256_file(_path)
    if sha256_file(_path) != spec['inf_sha']:
        raise ValueError(f'{dataset}: current inference manifest SHA mismatch')
    inf_ids = [r['pair_id'] for r in inf_rows]
    pose_rows = pose_doc.get('rows')
    if not isinstance(pose_rows, list) or len(pose_rows) != spec['n']:
        raise ValueError(f'{dataset}: pose rows length mismatch')
    if [r.get('pair_id') for r in pose_rows] != inf_ids:
        raise ValueError(f'{dataset}: pose row IDs/order mismatch inference manifest')
    pose_by_id = {}; fp_pairs = []
    for r, ir in zip(pose_rows, inf_rows):
        pid = r['pair_id']
        if r.get('status') != 'ok':
            raise ValueError(f'{dataset}: non-ok pose row {pid}')
        if r.get('scene') != ir.get('scene'):
            raise ValueError(f'{dataset}: pose scene mismatch {pid}')
        if r.get('arm') != pm.get('arm'):
            raise ValueError(f'{dataset}: row arm mismatch {pid}')
        T = np.asarray(r.get('T'), dtype=np.float64)
        if not valid_T(T):
            raise ValueError(f'{dataset}: invalid output T {pid}')
        ifp = r.get('input_fingerprint')
        if not isinstance(ifp, str) or len(ifp) != 64:
            raise ValueError(f'{dataset}: missing/bad input_fingerprint {pid}')
        expected_input_fp = pair_fingerprints(dataset, ir, man_sha_for_fp)['input_fingerprint']
        if ifp != expected_input_fp:
            raise ValueError(f'{dataset}: row input_fingerprint mismatch actual inputs {pid}')
        if r.get('code_fingerprint') != code_fp:
            raise ValueError(f'{dataset}: row code_fingerprint mismatch {pid}')
        fp_pairs.append([pid, ifp]); pose_by_id[pid] = T
    if pm.get('row_fingerprints_sha256') != sha256_json(fp_pairs):
        raise ValueError(f'{dataset}: pose row_fingerprints_sha256 mismatch')
    return pose_doc, pose_path, pose_by_id, inf_rows, pm


def compute_eval_doc(dataset, pose_path=None):
    t0 = time.time()
    spec = EVAL_SPECS[dataset]
    if pose_path is None:
        prefix = FILE_PREFIX[dataset]
        pose_path = OUT / f'{prefix}_D4_MAIN_poses.json'
    pose_doc, pose_path, pose_by_id, inf_rows, pm = _validate_pose_before_gt(dataset, pose_path)
    _check_sha(spec['gt_manifest'], spec['gt_sha'], f'{dataset}.gt_manifest')
    _check_sha(spec['inference_manifest'], spec['inf_sha'], f'{dataset}.inference_manifest')
    gt_doc = read_json(spec['gt_manifest']); gt_rows = gt_doc.get('pairs')
    if not isinstance(gt_rows, list) or len(gt_rows) != spec['n']:
        raise ValueError(f'{dataset}: GT manifest n mismatch')
    ids = [r.get('pair_id') for r in gt_rows]
    if any(not isinstance(x, str) for x in ids) or len(set(ids)) != len(ids):
        raise ValueError(f'{dataset}: bad/duplicate GT pair IDs')
    inf_ids = [r['pair_id'] for r in inf_rows]
    if ids != inf_ids:
        raise ValueError(f'{dataset}: GT pair IDs/order mismatch fixed inference manifest')
    inf_scene = {r['pair_id']: r['scene'] for r in inf_rows}
    for gr in gt_rows:
        if gr.get('scene') != inf_scene[gr['pair_id']]:
            raise ValueError(f"{dataset}: GT scene mismatch {gr['pair_id']}")
    default_ref, da3_ref, ref_path, ref_sha, da3_path, da3_sha = load_references(dataset)
    default_poses = _load_default_poses(dataset, spec, set(ids))
    scene_map = {}; new_met = {}; def_met = {}; pair_out = []
    cloud_cache = {}
    for gr in gt_rows:
        pid = gr['pair_id']; scene_map[pid] = gr['scene']
        tc = gr['target_cloud']
        if tc not in cloud_cache:
            cloud_cache[tc] = np.load(tc).astype(np.float64)
        pcd = cloud_cache[tc]
        T_gt = np.linalg.inv(np.asarray(gr['source_pose'], dtype=np.float64)) @ \
            np.asarray(gr['target_pose'], dtype=np.float64)
        mn = eval_ours_pair(pose_by_id[pid], T_gt, pcd)
        new_met[pid] = mn
        if default_poses is not None:
            md = eval_ours_pair(default_poses[pid], T_gt, pcd)
            def_met[pid] = md
            pair_out.append(dict(pair_id=pid, scene=gr['scene'], new=to_builtin(mn),
                                 default=to_builtin(md)))
        else:
            pair_out.append(dict(pair_id=pid, scene=gr['scene'], new=to_builtin(mn)))
    new_sum = _summarize(new_met, ids, scene_map)
    repro = {}
    if default_poses is not None:
        def_sum = _summarize(def_met, ids, scene_map)
        for k in SUMMARY_KEYS:
            if new_sum.get(k) is None or def_sum.get(k) is None:
                raise ValueError(f'{dataset}: summary missing metric {k}')
            if default_ref is not None:
                d = abs(float(def_sum[k]) - float(default_ref[k]))
                repro[k] = float(d)
                if d > DEFAULT_REPRO_TOL:
                    raise ValueError(f'{dataset}: default reproduction mismatch {k}: {def_sum[k]} vs {default_ref[k]}')
        paired = _paired(def_met, new_met, scene_map, ids)
        ident_err = abs(float(paired['delta_RR_macro']) - (float(new_sum['RR']) - float(def_sum['RR'])))
        if ident_err > 1e-9:
            raise ValueError(f'{dataset}: paired RR identity mismatch {ident_err}')
    else:
        def_sum = None; paired = None; ident_err = None
    checks = _checks(new_sum, def_sum, da3_ref, dataset)
    deltas_da3 = (_delta(new_sum, da3_ref) if da3_ref is not None else None)
    if dataset == 'rgbdv2' and da3_ref is not None:
        deltas_da3 = {v: _delta(new_sum, da3_ref[v]) for v in ('l246', 'l046')}
    doc = dict(
        dataset=dataset,
        protocol=dict(n=spec['n'], fixed_denominator=spec['n'],
                      evaluator='eval_agreement_v2.eval_ours_pair(T_i2c, inv(source_pose)@target_pose, target_cloud)',
                      pose_only=True, IR='N/A', FMR='N/A', num_corr='N/A',
                      aggregation='per-scene mean/median then equal-weight scene macro; bad_pose_total summed; invalid pose keeps denominator',
                      paired_identity='delta_RR_macro = mean_s (repairs_s-regressions_s)/N_s'),
        method=new_sum, default=def_sum,
        default_reference=default_ref, da3_reference=da3_ref,
        deltas_vs_default=(_delta(new_sum, def_sum) if def_sum is not None else None),
        deltas_vs_da3=deltas_da3,
        paired_vs_default=paired,
        checks=checks,
        pairs=pair_out,
        meta=dict(complete=True, dataset=dataset,
                  pose_file=str(Path(pose_path).resolve()), pose_sha256=sha256_file(pose_path),
                  pose_code_fingerprint=pm['code_fingerprint'],
                  pose_manifest_sha256=pm['manifest_sha256'],
                  gt_manifest=str(spec['gt_manifest']), gt_manifest_sha256=spec['gt_sha'],
                  default_reference_path=ref_path, default_reference_sha256=ref_sha,
                  da3_reference_path=da3_path, da3_reference_sha256=da3_sha,
                  default_poses_path=(str(spec.get('default_poses')) if spec.get('default_poses') else None),
                  default_poses_sha256=spec.get('default_poses_sha'),
                  default_reproduction_tolerance=DEFAULT_REPRO_TOL,
                  default_reproduction_abs_diff=repro,
                  paired_identity_abs_error=ident_err,
                  nonworse_tolerance=NONWORSE_TOL,
                  arm=pm.get('arm'),
                  evaluator='eval_d4prior.py; independent of inference/candidates',
                  wall_s=float(time.time() - t0),
                  env=dict(platform=platform.platform(), cpu_count=os.cpu_count())),
    )
    return doc, str(pose_path)


def eval_one(dataset, pose_path=None, out_path=None):
    t0 = time.time()
    doc, pose_path = compute_eval_doc(dataset, pose_path)
    outp = ensure_output_path(out_path or (OUT / f'{FILE_PREFIX[dataset]}_{doc["meta"]["arm"]}_eval.json'))
    doc['meta']['wall_s'] = float(time.time() - t0)
    atomic_write_json(outp, to_builtin(doc), indent=1)
    m = doc['method']; c = doc['checks']
    print('DONE eval_d4prior', dataset, doc['meta']['arm'],
          'RR %.6f RRE %.4f/%.4f RTE %.4f/%.4f bad %d pass %s usergoal %s wall %.1fs' % (
              m['RR'], m['RRE_mean'], m['RRE_median'], m['RTE_mean'], m['RTE_median'],
              m['bad_pose_total'], c.get('all_required_and_regression_checks_pass'),
              c.get('user_rr_goal_met', None), doc['meta']['wall_s']), flush=True)
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(EVAL_SPECS))
    ap.add_argument('--poses', default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    eval_one(a.dataset, a.poses, a.out)


if __name__ == '__main__':
    main()
