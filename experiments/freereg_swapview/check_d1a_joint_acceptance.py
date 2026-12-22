"""Joint two-dataset formal acceptance + frozen method identity check for D1-A."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

ROOT = Path('/home/data/return/paper_exam/FreeReg')
EXPECTED_CONTRACT = dict(
    scorer_version='d1a_multiscale_normal_zadd_v1_20261220',
    d5_component_version='anchor_d5_common_tfglobal_v2_v2',
    kappas=[5.0, 10.0, 25.0, 50.0], lambda_rot=0.1,
    normal_subsample=300, subsample_seed=0,
    zscore_std_eps=1e-12, weight_cancel_eps=1e-12,
    extra_refinement=False, threshold=False, GT_in_selection=False,
)
CODE_KEYS = ['d1a_rotation_selector', 'anchor_d5_selector',
             'eval_full_d1a_rotation', 'structure_representations']


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()



def _contract_problems(meta):
    probs = []
    sc = meta.get('selector_contract') or {}
    for k, v in EXPECTED_CONTRACT.items():
        if sc.get(k) != v:
            probs.append(f'contract_mismatch:{k}={sc.get(k)!r}!={v!r}')
    cf = meta.get('code_fingerprints') or {}
    for key, rel in [('d1a_rotation_selector', 'experiments/freereg_swapview/d1a_rotation_selector.py'),
                     ('anchor_d5_selector', 'experiments/freereg_swapview/anchor_d5_selector.py'),
                     ('eval_full_d1a_rotation', 'experiments/freereg_swapview/eval_full_d1a_rotation.py'),
                     ('structure_representations', 'experiments/freereg_swapview/structure_representations.py')]:
        rec = cf.get(key) or {}
        try:
            cur = _sha(ROOT / rel)
        except Exception as e:
            cur = 'ERR:' + repr(e)
        if rec.get('sha256') != cur:
            probs.append(f'code_fingerprint_mismatch:{key}')
    return probs


def _check(path, expected_dataset, expected_n, expected_scenario):
    raw = Path(path)
    d = json.load(open(raw))
    m = d.get('meta', {})
    probs = []
    if m.get('dataset') != expected_dataset:
        probs.append('dataset_mismatch')
    if m.get('n') != expected_n:
        probs.append('n_mismatch')
    if m.get('approved_scenario') != expected_scenario:
        probs.append('scenario_mismatch')
    if m.get('full_mode') is not True:
        probs.append('not_full_mode')
    if m.get('evaluation_complete') is not True:
        probs.append('evaluation_not_complete')
    if m.get('n_eval_errors') != 0:
        probs.append('eval_errors')
    if m.get('n_contract_failures') != 0:
        probs.append('contract_failures')
    if m.get('n_d1a_selection_failures') != 0:
        probs.append('d1a_selection_failures')
    if m.get('baseline_compare_status') != 'passed':
        probs.append('baseline_protocol_not_passed')
    if not (m.get('historical_t0_check') or {}).get('passed'):
        probs.append('historical_t0_not_passed')
    if not (m.get('bank_membership_check') or {}).get('passed'):
        probs.append('bank_membership_not_passed')
    if m.get('metric_checks_pass') is not True:
        probs.append('metric_checks_not_passed')
    if m.get('approved_input_check_passed') is not True:
        probs.append('approved_input_check_not_passed')
    if not (d.get('acceptance') or {}).get('passed'):
        probs.append('acceptance_not_passed')
    if not (d.get('common_valid_sensitivity') or {}).get('passed'):
        probs.append('common_valid_sensitivity_not_passed')
    probs += _contract_problems(m)
    sc = m.get('selector_contract') or {}
    cf = m.get('code_fingerprints') or {}
    return dict(path=str(raw), dataset=expected_dataset, n=expected_n,
                problems=probs, passed=(len(probs) == 0),
                selector_contract=sc, code_fingerprints=cf,
                code_versions=m.get('code_versions'),
                environment=m.get('environment'),
                summary={k: {kk: v.get(kk) for kk in
                             ('n_valid_pairs', 'RR', 'RRE_mean', 'RRE_median',
                              'RTE_mean', 'RTE_median', 'bad_pose_total',
                              'RRE_lt5_count', 'RRE_lt10_count') if kk in v}
                         for k, v in (d.get('summary') or {}).items()},
                checks=d.get('checks'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--7s', dest='p7', default='output/freereg_swapview/full_eval_d1a_rotation_7s.json')
    ap.add_argument('--sn', dest='psn', default='output/freereg_swapview/full_eval_d1a_rotation_scannet.json')
    ap.add_argument('--out', default='output/freereg_swapview/d1a_rotation_joint_acceptance.json')
    a = ap.parse_args()
    r7 = _check(ROOT / a.p7, '7scenes', 2629, '7scenes_full')
    rs = _check(ROOT / a.psn, 'scannet', 551, 'scannet_full')
    cross = []
    if r7['selector_contract'] != rs['selector_contract']:
        cross.append('selector_contract_differs_between_reports')
    if r7['code_fingerprints'] != rs['code_fingerprints']:
        cross.append('code_fingerprints_differ_between_reports')
    if r7['code_versions'] != rs['code_versions']:
        cross.append('code_versions_differ_between_reports')
    if r7['environment'] != rs['environment']:
        cross.append('environment_differs_between_reports')
    joint = bool(r7['passed'] and rs['passed'] and len(cross) == 0)
    out = dict(joint_acceptance_pass=joint, cross_report_problems=cross,
               method_fingerprint=dict(selector_contract=r7['selector_contract'],
                                       code_fingerprints=r7['code_fingerprints'],
                                       code_versions=r7['code_versions'],
                                       environment=r7['environment']),
               seven=r7, scannet=rs)
    json.dump(out, open(ROOT / a.out, 'w'), indent=1)
    print(json.dumps(dict(joint_acceptance_pass=joint, cross_report_problems=cross,
                          seven_problems=r7['problems'], scannet_problems=rs['problems']), indent=1))
    raise SystemExit(0 if joint else 3)


if __name__ == '__main__':
    main()
