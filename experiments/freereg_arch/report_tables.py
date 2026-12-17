"""Print markdown tables from formal metrics JSON files."""
import json, sys
from pathlib import Path


def fmt(v, p=3):
    if v is None:
        return '-'
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int,)):
        return str(v)
    return f'{v:.{p}f}'


def main():
    for mp in sys.argv[1:]:
        d = json.load(open(mp))
        print(f"### {d.get('manifest_name')}")
        ib = d['identity_baseline']
        print(f"identity baseline: n={ib['n']} RR={fmt(ib['RR'])} "
              f"strict_RR={fmt(ib['strict_RR'])} RRE={fmt(ib['RRE_mean'],2)} "
              f"RTE={fmt(ib['RTE_mean'],3)}")
        if d.get('A_C_k1_equivalence'):
            e = d['A_C_k1_equivalence']
            print(f"A/C k1 equivalence: {e['equivalent']} "
                  f"(diff_pairs={len(e['diff_pairs'])}, reasons={e['reasons']})")
        print()
        print('| config | IR | IN | FMR | IR_dir | IR_gtd | RR | strict_RR | RRE | RTE | nPose | FPS | miss | err |')
        print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for c, s in d['summary'].items():
            print(f"| {c} | {fmt(s['IR'])} | {fmt(s['IN'],2)} | "
                  f"{fmt(s['FMR'],2)} | {fmt(s.get('IR_dir'))} | "
                  f"{fmt(s['IR_gt'])} | {fmt(s['RR'],2)} | "
                  f"{fmt(s['strict_RR'],2)} | {fmt(s['RRE_mean'],1)} | "
                  f"{fmt(s['RTE_mean'],3)} | {s['n_pose']} | "
                  f"{fmt(s['FPS'])} | {s['n_missing']} | {s['n_errors']} |")
        print()
        # per pair detail for working pairs
        print('#### per-pair non-abstain (A_dual1 / C_dual2 / B_rgb1)')
        cfgs = [c for c in ('A_dual1', 'C_dual2', 'B_rgb1') if c in d['summary']]
        if cfgs:
            pids = {p['pair_id'] for p in d['summary'][cfgs[0]]['pairs']
                    if not p.get('abstain')}
            for pid in sorted(pids):
                row = [pid]
                for c in cfgs:
                    p = [x for x in d['summary'][c]['pairs']
                         if x['pair_id'] == pid][0]
                    row.append(f"{c}: pose={not p['abstain']} "
                               f"rr={p['rr']} rre={fmt(p.get('rre'),1)} "
                               f"rte={fmt(p.get('rte'),2)} ir={fmt(p.get('ir'))} "
                               f"ir_gt={fmt(p.get('ir_gt'))} nout={p.get('n_out')}")
                print(' | '.join(row))
        print()


if __name__ == '__main__':
    main()
