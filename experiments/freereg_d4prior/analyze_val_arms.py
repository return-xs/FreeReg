"""Pre-registered M1 val322 six-arm comparison and cost gate (GT-only offline)."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.freereg_d4prior.d4prior_common import OUT, ARMS, read_json, atomic_write_json, to_builtin

VAL_ARMS = ('D4_BASE', 'D4_EXP', 'D4_INIT_RAND', 'D4_PRIOR_NOROT',
            'D4_PRIOR_NOFFT', 'D4_MAIN')
METRICS = ('RR', 'RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median',
           'bad_pose_rate', 'bad_pose_total', 'n_valid_pairs')
TOL = 1e-12


def _median_wall(pose_path):
    doc = read_json(pose_path)
    vals = []
    for r in doc.get('rows', []):
        if r.get('status') == 'ok' and r.get('wall_s') is not None:
            vals.append(float(r['wall_s']))
    if not vals:
        return None, 0
    return float(np.median(vals)), len(vals)


def main():
    arms = {}
    for arm in VAL_ARMS:
        ep = OUT / 'val322' / f'val322_{arm}_eval.json'
        pp = OUT / 'val322' / f'val322_{arm}_poses.json'
        if not ep.is_file() or not pp.is_file():
            raise FileNotFoundError(f'missing arm artifacts: {ep} / {pp}')
        d = read_json(ep)
        if d.get('dataset') != '7scenes_val' or d['meta'].get('complete') is not True:
            raise ValueError(f'{arm}: eval incomplete/bad dataset')
        if d['meta'].get('arm') != arm:
            raise ValueError(f'{arm}: eval arm mismatch {d["meta"].get("arm")}')
        if int(d['protocol']['n']) != 322 or len(d.get('pairs', [])) != 322:
            raise ValueError(f'{arm}: not 322 pairs')
        med_wall, n_wall = _median_wall(pp)
        arms[arm] = dict(eval_path=str(ep), pose_path=str(pp),
                         metrics={k: d['method'].get(k) for k in METRICS},
                         completeness_pass=(d['checks'].get('completeness_pass') is True),
                         checks=d['checks'],
                         median_wall_s=med_wall, n_wall=n_wall)

    def cmp(name, a, b):
        ma = arms[a]['metrics']; mb = arms[b]['metrics']
        return dict(
            label=f'{a}_vs_{b}',
            RR_delta=float(ma['RR']) - float(mb['RR']),
            RRE_mean_delta=float(ma['RRE_mean']) - float(mb['RRE_mean']),
            RRE_median_delta=float(ma['RRE_median']) - float(mb['RRE_median']),
            RTE_mean_delta=float(ma['RTE_mean']) - float(mb['RTE_mean']),
            RTE_median_delta=float(ma['RTE_median']) - float(mb['RTE_median']),
            bad_delta=int(ma['bad_pose_total']) - int(mb['bad_pose_total']),
            RR_strictly_higher=bool(float(ma['RR']) > float(mb['RR']) + TOL),
            RR_nonlower=bool(float(ma['RR']) >= float(mb['RR']) - TOL),
            RRE_mean_nonworse=bool(float(ma['RRE_mean']) <= float(mb['RRE_mean']) + TOL),
            RRE_median_nonworse=bool(float(ma['RRE_median']) <= float(mb['RRE_median']) + TOL),
            RTE_mean_nonworse=bool(float(ma['RTE_mean']) <= float(mb['RTE_mean']) + TOL),
            RTE_median_nonworse=bool(float(ma['RTE_median']) <= float(mb['RTE_median']) + TOL),
            bad_nonworse=bool(int(ma['bad_pose_total']) <= int(mb['bad_pose_total'])),
            any_error_strict_improve=bool(
                float(ma['RRE_mean']) < float(mb['RRE_mean']) - TOL or
                float(ma['RTE_mean']) < float(mb['RTE_mean']) - TOL),
        )

    c_main_rand = cmp('main_vs_rand', 'D4_MAIN', 'D4_INIT_RAND')
    c_main_base = cmp('main_vs_base', 'D4_MAIN', 'D4_BASE')
    c_main_exp = cmp('main_vs_exp', 'D4_MAIN', 'D4_EXP')
    c_main_norot = cmp('main_vs_norot', 'D4_MAIN', 'D4_PRIOR_NOROT')
    c_main_nofft = cmp('main_vs_nofft', 'D4_MAIN', 'D4_PRIOR_NOFFT')
    integrity_ok = all(arms[a]['completeness_pass'] for a in VAL_ARMS)
    cost_ok = None
    if arms['D4_MAIN']['median_wall_s'] is not None and arms['D4_EXP']['median_wall_s'] is not None:
        cost_ok = bool(arms['D4_MAIN']['median_wall_s'] <= 2.0 * arms['D4_EXP']['median_wall_s'])
    go_main_rand = bool(c_main_rand['RR_strictly_higher'] and
                        c_main_rand['RRE_mean_nonworse'] and c_main_rand['RRE_median_nonworse'] and
                        c_main_rand['RTE_mean_nonworse'] and c_main_rand['RTE_median_nonworse'] and
                        c_main_rand['bad_nonworse'])
    go_main_base = bool(c_main_base['RR_strictly_higher'] and
                        c_main_base['RRE_mean_nonworse'] and c_main_base['RRE_median_nonworse'] and
                        c_main_base['RTE_mean_nonworse'] and c_main_base['RTE_median_nonworse'] and
                        c_main_base['bad_nonworse'])
    go_main_exp = bool(c_main_exp['RR_nonlower'] and c_main_exp['any_error_strict_improve'])
    go = bool(integrity_ok and cost_ok is True and go_main_rand and go_main_base and go_main_exp)
    out = dict(
        dataset='7scenes_val', n=322, arms=arms,
        comparisons=dict(main_vs_init_rand=c_main_rand, main_vs_base=c_main_base,
                         main_vs_exp=c_main_exp, main_vs_norot=c_main_norot,
                         main_vs_nofft=c_main_nofft),
        integrity_ok=bool(integrity_ok), cost_gate_ok=cost_ok,
        cost_gate_rule='D4_MAIN median per-pair wall <= 2.0 x D4_EXP median per-pair wall',
        go_conditions=dict(main_vs_init_rand=go_main_rand,
                           main_vs_base=go_main_base,
                           main_vs_exp=go_main_exp),
        M1_GO=go,
        note='Pre-registered M1 GO/KILL; val322 development split, not independent blind confirmation.',
    )
    outp = OUT / 'val322_arm_comparison.json'
    atomic_write_json(outp, to_builtin(out))
    print('DONE val322 M1_GO=%s integrity=%s cost=%s main_vs_rand=%s main_vs_base=%s main_vs_exp=%s out=%s' % (
        go, integrity_ok, cost_ok, go_main_rand, go_main_base, go_main_exp, outp), flush=True)


if __name__ == '__main__':
    main()
