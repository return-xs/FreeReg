"""Compile EdgePX formal metrics JSONs into markdown tables."""
import json
from pathlib import Path

ROOT = Path('/home/data/return/paper_exam/FreeReg')
FORMAL = ROOT / 'output/freereg_edgepx/formal'
CFGS = ['EDGEPX_MAIN', 'EDGEPX_DA3ONLY', 'EDGEPX_SAM3ONLY', 'EDGEPX_2PT',
        'EDGEPX_BOTH', 'EDGEPX_NONORM', 'EDGEPX_CONTEXT', 'EDGEPX_NO_DIRREF']


def f(x, fmt='.3f'):
    return '—' if x is None else format(x, fmt)


def main():
    out = []
    for split in ['dev24', 'test24']:
        mp = FORMAL / f'{split}_EDGEPX_MAIN_metrics.json'
        if not mp.exists():
            continue
        m = json.load(open(mp))
        out.append(f'### {split} identity baseline\n')
        ident = m['identity']
        out.append(f"- RR={ident['RR']:.3f}, strict_RR={ident['strict_RR']:.3f}, "
                   f"RRE_mean={ident['RRE_mean']:.2f}°, RTE_mean={ident['RTE_mean']:.3f}m\n")
        out.append('\n| config | selector | nPose | IR | IN | FMR | IR_dir | IR_gtd | RR | RRE° | RTE m | FPS |')
        out.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for cfg in CFGS:
            p = FORMAL / f'{split}_{cfg}_metrics.json'
            if not p.exists():
                continue
            d = json.load(open(p))
            for sel in ['accepted', 'top_gate', 'top_inl']:
                a = d['selectors'][sel]
                out.append(f"| {cfg} | {sel} | {a['n_pose']} | {f(a['IR'])} | "
                           f"{f(a['IN'],'.2f')} | {f(a['FMR'])} | {f(a['IR_dir'])} | "
                           f"{f(a['IR_gt'])} | {f(a['RR'])} | {f(a['RRE_mean'],'.2f')} | "
                           f"{f(a['RTE_mean'],'.3f')} | {f(a['FPS'],'.3f')} |")
        out.append('')
    # timing breakdown for MAIN
    for split in ['dev24', 'test24']:
        p = FORMAL / f'{split}_EDGEPX_MAIN.json'
        if not p.exists():
            continue
        s = json.load(open(p))
        recs = [r for r in s['records'] if not r.get('error')]
        if not recs:
            continue
        keys = ['input_load_time_s', 'base_time_s', 'source_structure_time_s',
                'source_sampling_time_s', 'target_sampling_time_s',
                'witness_time_s', 'match_time_s', 'gate_eval_time_s',
                'worker_total_time_s']
        out.append(f'### {split} EDGEPX_MAIN timing breakdown (mean s over {len(recs)} records)\n')
        out.append('| component | mean s |')
        out.append('|---|---:|')
        for k in keys:
            vals = [r['timings'].get(k) for r in recs if r['timings'].get(k) is not None]
            if vals:
                out.append(f'| {k} | {sum(vals)/len(vals):.3f} |')
        out.append('')
        out.append(f"- errors={sum(1 for r in s['records'] if r.get('error'))}, "
                   f"complete={s.get('complete')}, isolation={s.get('isolation')}, "
                   f"n_hyp mean={sum(r['n_hyp_evaluated'] for r in recs)/len(recs):.1f}, "
                   f"npass mean={sum(r['n_gate_pass'] for r in recs)/len(recs):.2f}\n")
    txt = '\n'.join(out)
    (FORMAL / 'tables_edgepx.md').write_text(txt)
    print(txt)


if __name__ == '__main__':
    main()
