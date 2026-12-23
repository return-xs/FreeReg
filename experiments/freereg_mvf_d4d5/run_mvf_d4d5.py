"""Run MVF-D4D5 selection -> pose JSON -> AGENTS v2 eval."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.freereg_mvf_d4d5.mvf_common import write_pose_doc, MVF_ARM
from experiments.freereg_d4prior.eval_d4prior import compute_eval_doc
from experiments.freereg_d4prior.d4prior_common import atomic_write_json

OUT = ROOT / 'output/freereg_mvf_d4d5'
PREFIX = {'7scenes': '7s', 'scannet': 'sn'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['7scenes', 'scannet'])
    a = ap.parse_args()
    prefix = PREFIX[a.dataset]
    pose_path = OUT / 'formal' / f'{prefix}_{MVF_ARM}_poses.json'
    write_pose_doc(a.dataset, pose_path)
    doc, _ = compute_eval_doc(a.dataset, str(pose_path))
    c = doc['checks']
    required_keys = ('RR', 'RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median',
                     'bad_pose_rate', 'bad_pose_total', 'n_valid_pairs')
    metrics_complete = bool(all(doc['method'].get(k) is not None for k in required_keys) and
                            c.get('required_metrics_defined') and
                            c.get('no_scene_without_valid_pose'))
    doc['metrics_complete'] = metrics_complete
    out = OUT / f'{prefix}_{MVF_ARM}_eval.json'
    atomic_write_json(out, doc, indent=1)
    m = doc['method']
    ok = bool(metrics_complete and c.get('all_required_and_regression_checks_pass') and
              c.get('user_rr_goal_met'))
    print(f'EVAL MVF-D4D5 {a.dataset} RR {m["RR"]:.6f} RRE {m["RRE_mean"]:.4f}/{m["RRE_median"]:.4f} '
          f'RTE {m["RTE_mean"]:.4f}/{m["RTE_median"]:.4f} bad {m["bad_pose_total"]} '
          f'metrics_complete {metrics_complete} all_checks {c.get("all_required_and_regression_checks_pass")} '
          f'user_goal {c.get("user_rr_goal_met")} pass {ok} out={out}', flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
