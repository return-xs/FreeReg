"""Summarize formal sealed metrics: tables, paired deltas, block/gate stats."""
import argparse, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metrics', action='append', required=True)
    args = ap.parse_args()
    for mp in args.metrics:
        d = json.load(open(mp))
        print('=' * 80)
        print(d.get('manifest_name'), 'identity', {
            k: round(v, 3) if isinstance(v, float) else v
            for k, v in d['identity_baseline'].items()})
        if d.get('A_C_k1_equivalence'):
            print('A/C k1 equivalence:',
                  d['A_C_k1_equivalence']['equivalent'])
        print(f"{'config':22s} {'IR':>6s} {'IN':>5s} {'FMR':>5s} {'IRgtd':>6s} "
              f"{'RR':>5s} {'sRR':>5s} {'RRE':>6s} {'RTE':>6s} {'nP':>3s} "
              f"{'IRpos':>6s} {'FPS':>6s}")
        for c, s in d['summary'].items():
            def f(v, p=3):
                return '-' if v is None else f'{v:.{p}f}'
            print(f"{c:22s} {f(s['IR']):>6s} {f(s['IN'],2):>5s} "
                  f"{f(s['FMR'],2):>5s} {f(s['IR_gt']):>6s} "
                  f"{f(s['RR'],2):>5s} {f(s['strict_RR'],2):>5s} "
                  f"{f(s['RRE_mean'],1):>6s} {f(s['RTE_mean']):>6s} "
                  f"{s['n_pose']:3d} {f(s['IR_pos']):>6s} {f(s['FPS']):>6s}")
        # paired win/loss on RR and pose accuracy for chosen contrasts
        pairs = [('C_dual2', 'B_rgb2'), ('B_rgb2', 'B_rgb1'),
                 ('C_dual2', 'C_dual1'), ('B_adap2', 'B_rgb2'),
                 ('B_adap2', 'B_depth2'), ('A_dual1', 'A_nodedup'),
                 ('C_dual2', 'C_dual2_nodedup'), ('C_dual2', 'C_dual2_noacc'),
                 ('A_dual1', 'C_dual2'), ('C_dual2', 'C_dual2_bestbranch'),
                 ('C_dual2', 'C_dual2_reproposal')]
        print('paired contrasts (a vs b): rr_win/loss, rre_win/loss, '
              'ir_win/loss, posediff')
        for a, b in pairs:
            if a not in d['summary'] or b not in d['summary']:
                continue
            pa = {p['pair_id']: p for p in d['summary'][a]['pairs']}
            pb = {p['pair_id']: p for p in d['summary'][b]['pairs']}
            ids = [i for i in pa if i in pb]
            rr_w = sum(1 for i in ids if pa[i]['rr'] and not pb[i]['rr'])
            rr_l = sum(1 for i in ids if pb[i]['rr'] and not pa[i]['rr'])
            # lower rre better
            rw = rl = iw = il = 0
            for i in ids:
                ra, rb = pa[i].get('rre'), pb[i].get('rre')
                if ra is not None and rb is not None:
                    if ra < rb: rw += 1
                    elif rb < ra: rl += 1
                ia, ib = pa[i].get('ir', 0), pb[i].get('ir', 0)
                if ia > ib: iw += 1
                elif ib > ia: il += 1
            ndiff = sum(1 for i in ids
                        if pa[i]['rr'] != pb[i]['rr'])
            print(f'  {a:22s} vs {b:22s}: RR {rr_w}/{rr_l} '
                  f'(decided {ndiff}) | RRE {rw}/{rl} | IR {iw}/{il}')
        # block/gate stats from sealed
        sp = Path(d.get('manifest', '')).parent
        sealed_path = Path(mp).with_name('sealed_' + Path(mp).name.replace('metrics_', ''))
        if sealed_path.exists():
            sealed = json.load(open(sealed_path))
            stats = defaultdict(lambda: Counter())
            for pid, cfgs in sealed['results'].items():
                for c, rec in cfgs.items():
                    st = stats[c]
                    st['n_pairs'] += 1
                    for b in rec.get('blocks', []):
                        dec = b.get('decision')
                        st['block_' + str(dec)] += 1
                        if dec != 'accepted':
                            st['reject_' + str(b.get('reject_reason'))] += 1
                        mj = b.get('major')
                        if isinstance(mj, dict):
                            st['major_' + str(mj.get('major'))] += 1
                    if not rec.get('has_pose'):
                        st['abstain'] += 1
            print('sealed block stats (selected configs):')
            for c in ('A_dual1', 'C_dual2', 'B_rgb1', 'B_rgb2',
                      'B_depth2', 'B_adap2', 'C_dual2_noacc'):
                if c in stats:
                    print(' ', c, dict(stats[c].most_common(8)))


if __name__ == '__main__':
    main()
