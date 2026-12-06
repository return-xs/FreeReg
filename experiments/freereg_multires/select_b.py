"""在开发集上选最佳固定档位 B*，并冻结到 JSON。

规则（先于结果写定）：按库分别选；3D-3D 成功对数为第一排序，平局看平均 IR，
再平局取 |ζ−1| 最小。只在开发集上使用；确认集结果不得参与。
"""
import argparse
import json
from pathlib import Path

FIX = {'fix100': 1.0, 'fix080': 0.8, 'fix125': 1.25}
SOLVER = '3d3d'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--metrics', type=Path, required=True,
                    help='development split metrics json')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    d = json.load(open(args.metrics))
    summary = d['summary']
    chosen = {}
    for ds, arms in summary.items():
        cands = [(a, arms[a]) for a in FIX if a in arms]
        if not cands:
            continue
        best = max(cands, key=lambda t: (t[1]['rr'], t[1]['ir'], -abs(FIX[t[0]] - 1.0)))
        chosen[ds] = dict(arm=best[0], zeta=FIX[best[0]],
                          rr=best[1]['rr'], ir=best[1]['ir'],
                          table={a: dict(rr=x['rr'], ir=x['ir']) for a, x in cands})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(solver=SOLVER, metric='rr>ir>|zeta-1|',
                                        splits='development only',
                                        chosen=chosen), indent=1) + '\n')
    print(args.out.read_text())


if __name__ == '__main__':
    main()
