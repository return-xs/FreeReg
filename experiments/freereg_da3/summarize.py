"""Compare DA3 arms with existing ZoeDepth baseline metrics and check stop rules."""
import argparse
import json
from pathlib import Path

BASE = {'3dmatch': 'output/freereg_scale_prune/dev-3dmatch/metrics.json',
        'kitti': 'output/freereg_scale_prune/dev-kitti/metrics.json',
        'scannet': 'output/freereg_scale_prune/dev-scannet/metrics.json'}
FAIL = {'3dmatch': [('sun3d-home_at-home_at_scan1_2013_jan_1', '18', '21')],
        'scannet': [('scene0030_02', '9', '10'), ('scene0208_00', '10', '11'),
                    ('scene0208_00', '18', '19'), ('scene0208_00', '26', '27')]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('output/freereg_da3'))
    ap.add_argument('--datasets', nargs='+', default=['3dmatch', 'kitti', 'scannet'])
    args = ap.parse_args()
    for ds in args.datasets:
        da3 = json.loads((args.root / f'dev-{ds}' / 'metrics.json').read_text())
        base = json.loads(Path(BASE[ds]).read_text())['summary']['original']
        print(f'== {ds}')
        for mode, key in (('da3_raw', 'da3'), ('da3_prune', 'da3_prune')):
            if key not in da3['summary']:
                continue
            row = da3['summary'][key]
            print(f"{mode:10s} IR {base['ir']:.3f}->{row['ir']:.3f} "
                  f"FMR {base['fmr']:.2f}->{row['fmr']:.2f} RR {base['rr']:.2f}->{row['rr']:.2f} "
                  f"RRE {base['rre_deg']:.2f}->{row['rre_deg']:.2f} RTE {base['rte_m']:.3f}->{row['rte_m']:.3f} "
                  f"correct {base['correct']}->{row['correct']}")
        old = {tuple(r['pair']): r for r in json.loads(Path(BASE[ds]).read_text())['samples']['original']}
        new = {tuple(r['pair']): r for r in da3['samples']['da3']}
        recovered = 0
        for key in FAIL.get(ds, []):
            if key in old and key in new:
                rec = (not old[key]['rr']) and new[key]['rr']
                recovered += int(rec)
                print('  fail-pair', key, 'rr', old[key]['rr'], '->', new[key]['rr'],
                      'IR %.3f->%.3f' % (old[key]['ir'], new[key]['ir']),
                      'RRE %.2f->%.2f' % (old[key]['rre_deg'], new[key]['rre_deg']),
                      'RTE %.3f->%.3f' % (old[key]['rte_m'], new[key]['rte_m']))
        print('  recovered failure pairs:', recovered)


if __name__ == '__main__':
    main()
