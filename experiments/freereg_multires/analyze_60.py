"""60 对回归：多分辨率 vs 开发集选出的最佳固定档位 B*。"""
import argparse
import json
from pathlib import Path

ARMS = ['orig', 'fix100', 'fix080', 'fix125', 'multi', 'randres', 'union']


def _agg(rows, arm):
    x = [r[arm] for r in rows if arm in r]
    if not x:
        return None
    return dict(rr=int(sum(y['rr'] for y in x)), n=len(x),
                ir=float(sum(y['ir'] for y in x) / len(x)),
                top1=float(sum(y['top1'] for y in x) / len(x)),
                rre=float(sum(y['rre'] for y in x) / len(x)),
                rte=float(sum(y['rte'] for y in x) / len(x)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dev', type=Path, required=True)
    ap.add_argument('--conf', type=Path, required=True)
    ap.add_argument('--bstar', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    dev = json.load(open(args.dev))['rows']
    conf = json.load(open(args.conf))['rows']
    bstar = json.load(open(args.bstar))['chosen']
    lines = ['# 60 对回归：多分辨率 vs 最佳固定档位', '']
    verdict = {}
    for ds in sorted(bstar):
        b = bstar[ds]['arm']
        dsub = [r for r in dev if r['dataset'] == ds]
        csub = [r for r in conf if r['dataset'] == ds]
        allsub = dsub + csub
        lines += ['## %s（B* = %s, ζ=%.2f）' % (ds, b, bstar[ds]['zeta']), '',
                  '| 臂 | 开发成功 | 确认成功 | 合计 | IR(合计) | top1(合计) |',
                  '|---|---:|---:|---:|---:|---:|']
        for arm in ARMS:
            a_dev, a_conf, a_all = _agg(dsub, arm), _agg(csub, arm), _agg(allsub, arm)
            if a_all is None:
                continue
            lines.append('| %s | %d/%d | %d/%d | %d/%d | %.3f | %.3f |'
                         % (arm, a_dev['rr'] if a_dev else 0, a_dev['n'] if a_dev else 0,
                            a_conf['rr'] if a_conf else 0, a_conf['n'] if a_conf else 0,
                            a_all['rr'], a_all['n'], a_all['ir'], a_all['top1']))
        mb, m = _agg(allsub, b), _agg(allsub, 'multi')
        if mb and m:
            verdict[ds] = dict(b=b, b_rr=mb['rr'], multi_rr=m['rr'],
                               delta=m['rr'] - mb['rr'], n=m['n'],
                               vs_rand=m['rr'] - _agg(allsub, 'randres')['rr'],
                               vs_union=m['rr'] - _agg(allsub, 'union')['rr'])
        lines.append('')
    total_b = sum(v['b_rr'] for v in verdict.values())
    total_m = sum(v['multi_rr'] for v in verdict.values())
    total_n = sum(v['n'] for v in verdict.values())
    no_loss = all(v['delta'] >= 0 for v in verdict.values())
    not_worse = all(v['vs_rand'] >= 0 and v['vs_union'] >= 0 for v in verdict.values())
    ok = (total_m - total_b >= 2) and no_loss and not_worse
    lines += ['## 判定', '',
              '| 数据 | B* | B* 成功 | multi 成功 | Δ | vs randres | vs union |',
              '|---|---|---:|---:|---:|---:|---:|']
    for ds, v in verdict.items():
        lines.append('| %s | %s | %d/%d | %d/%d | %+d | %+d | %+d |'
                     % (ds, v['b'], v['b_rr'], v['n'], v['multi_rr'], v['n'],
                        v['delta'], v['vs_rand'], v['vs_union']))
    lines += ['', '合计：B* %d/%d，multi %d/%d，净增 %+d；各库无净损失=%s；不劣于随机/并集=%s'
              % (total_b, total_n, total_m, total_n, total_m - total_b, no_loss, not_worse),
              '', '**总判定：%s**' % ('进入下一轮（全量/场景隔离确认）' if ok else '停止，不进入全量')]
    args.out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    args.out.with_suffix('.json').write_text(json.dumps(dict(verdict=verdict, ok=ok), indent=1) + '\n')


if __name__ == '__main__':
    main()
