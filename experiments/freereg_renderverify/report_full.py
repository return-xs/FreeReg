"""Render per-dataset comparison tables from the full-run metrics and picks.

Metrics come from `metrics.py` (official IR/FMR/RR/RRE/RTE, frozen denominators).
Per-pair flips relative to the FreeReg variant come from `evaluate.py`, which
stores the chosen arm/seed and its success for every selector.
"""
import argparse
import json
from pathlib import Path

METHODS = [('fr_s0', 'FreeReg 变体单次'), ('fuse_roma_s0', '融合 RoMa 单次'),
           ('fuse_eloftr_s0', '融合 EfficientLoFTR 单次'), ('sparse', '稀疏内点（自带分）'),
           ('sparse_fair', '稀疏内点（并集边）'), ('naive', '朴素深度分'),
           ('improved', '纯渲染分'), ('consensus', '跨来源共识'), ('combo', '组合分')]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--metrics', type=Path, required=True)
    ap.add_argument('--eval', type=Path, required=True)
    ap.add_argument('--picks-ok', type=Path, default=None,
                    help='picks_to_success output; supplies consensus/combo flips')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    met = json.loads(args.metrics.read_text())['by_dataset']
    ev = json.loads(args.eval.read_text())['rows']
    pok = json.loads(args.picks_ok.read_text()) if args.picks_ok else {}
    lines = []
    for ds in sorted(met):
        lines.append(f'## {ds}\n')
        lines.append('| 方法 | IR(所用边集) | IN(所用边集) | FMR | RR | RRE | RTE |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|')
        for key, name in METHODS:
            v = met[ds][key]
            lines.append('| %s | %.3f | %.1f | %.1f%% | %.1f%% (%d/%d) | %s | %s |' % (
                name, v['ir'], v['inl'] or 0.0, 100.0 * v['fmr'],
                100.0 * v['rr'] / v['n'], v['rr'], v['n'],
                '%.2f°' % v['rre'] if v['rre'] is not None else '—',
                '%.3f m' % v['rte'] if v['rte'] is not None else '—'))
        # flips of every selector relative to fr_s0
        # denominator = every pair of this dataset; a missing candidate is a
        # failure, exactly as in the metric table
        keys = [k for k, r in ev.items() if r['dataset'] == ds]
        keys += [k for k in pok if k.split('|')[0] == ds and k not in set(keys)]
        flips = {}
        for k in keys:
            base = ev.get(k, {}).get('methods', {}).get('fr_s0')
            base_ok = bool(base['rr']) if base is not None else False
            for key, _ in METHODS:
                if key == 'fr_s0':
                    continue
                if key in ('consensus', 'combo'):
                    ok = bool(pok.get(k, {}).get(key, False))
                else:
                    m = ev.get(k, {}).get('methods', {}).get(key)
                    ok = bool(m['rr']) if m is not None else False
                if ok != base_ok:
                    flips.setdefault(key, []).append(
                        ('+' if ok else '-') + k.split('|', 1)[1])
        lines.append('\n翻盘（相对 FreeReg 变体单次，正=救回，负=丢失）：\n')
        for key, name in METHODS:
            if key == 'fr_s0':
                continue
            f = flips.get(key, [])
            pos = [x for x in f if x.startswith('+')]
            neg = [x for x in f if x.startswith('-')]
            lines.append('- %s：净 %+d（+%d / -%d）%s' % (
                name, len(pos) - len(neg), len(pos), len(neg),
                ('；' + '，'.join(pos + neg)) if f else '；无'))
    args.out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
