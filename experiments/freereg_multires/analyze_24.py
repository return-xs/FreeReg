"""24 对困难集的机制检查：多分辨率是否超过最佳固定档位。"""
import argparse
import json
from pathlib import Path

import numpy as np

FIX = ['orig', 'fix100', 'fix080', 'fix125']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--metrics', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    d = json.load(open(args.metrics))
    summary, rows = d['summary'], d['rows']
    lines = ['# 24 对困难集：多分辨率机制检查', '']
    verdict = {}
    for ds, arms in summary.items():
        lines += ['## %s' % ds, '',
                  '| 臂 | 成功 | top1正确率 | IR | FMR | 真对应数 | 边数 | 唯一率 | 覆盖 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for arm in FIX + ['multi', 'randres', 'union']:
            if arm not in arms:
                continue
            x = arms[arm]
            t1 = 'N/A' if x.get('top1') is None else '%.4f' % x['top1']
            lines.append('| %s | %d/%d | %s | %.3f | %.3f | %d | %d | %.3f | %.3f |'
                         % (arm, x['rr'], x['n'], t1, x['ir'], x['fmr'],
                            x['n_true'], x['n_edges'], x.get('n_unique_ratio', 0.0),
                            x.get('coverage', 0.0)))
        fixed = [arms[a] for a in FIX if a in arms and arms[a].get('top1') is not None]
        best = max(fixed, key=lambda x: (x['top1'], x['ir']))
        multi = arms.get('multi')
        if multi:
            verdict[ds] = dict(
                best_fixed_top1=best['top1'], multi_top1=multi['top1'],
                delta_top1=multi['top1'] - best['top1'],
                delta_ir=multi['ir'] - best['ir'],
                multi_vs_randres=multi['top1'] - arms.get('randres', {}).get('top1', 0.0),
                multi_vs_union=(None if arms.get('union', {}).get('top1') is None
                                else multi['top1'] - arms['union']['top1']),
                pass_top1=bool(multi['top1'] >= best['top1'] + 0.01),
                pass_ir=bool(multi['ir'] >= best['ir']))
        lines.append('')
    ok = all(v['pass_top1'] and v['pass_ir'] for v in verdict.values()) and len(verdict) == 2
    lines += ['## 判定', '',
              '| 数据 | 最佳固定 top1 | multi top1 | Δtop1 | ΔIR | vs randres | vs union | 过线 |',
              '|---|---:|---:|---:|---:|---:|---:|---|']
    for ds, v in verdict.items():
        vu = 'N/A' if v['multi_vs_union'] is None else '%+.4f' % v['multi_vs_union']
        lines.append('| %s | %.4f | %.4f | %+.4f | %+.3f | %+.4f | %s | %s |'
                     % (ds, v['best_fixed_top1'], v['multi_top1'], v['delta_top1'],
                        v['delta_ir'], v['multi_vs_randres'], vu,
                        '是' if (v['pass_top1'] and v['pass_ir']) else '否'))
    lines += ['', '**总判定：%s**（门槛：两库 top1 均 ≥ 最佳固定档位 +0.01，且 IR 不降）' % ('进入 60 对' if ok else '停止，不进入 60 对')]
    args.out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    (args.out.with_suffix('.json')).write_text(json.dumps(dict(verdict=verdict, ok=ok), indent=1) + '\n')


if __name__ == '__main__':
    main()
