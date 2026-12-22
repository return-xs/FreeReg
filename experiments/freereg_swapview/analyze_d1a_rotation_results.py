"""Post-hoc analysis of formal D1-A outputs: per-scene risk and switch diagnostics."""
from __future__ import annotations
import argparse, json, math
from collections import Counter
from pathlib import Path
import numpy as np


def _better(a, b, lower=False, eps=1e-12):
    if a is None or b is None:
        return 'na'
    if lower:
        return 'better' if a < b - eps else ('worse' if a > b + eps else 'tie')
    return 'better' if a > b + eps else ('worse' if a < b - eps else 'tie')


def analyze(path):
    d = json.load(open(path))
    rows = d['rows']
    sums = d['summary']
    names = ['d1a_rotation', 'anchor_d5_d5top1_t0', 'tf_global_v2_baseline']
    per_scene = {}
    scene_lists = {n: {s['scene']: s for s in sums[n]['per_scene']} for n in names}
    for sc in sorted(scene_lists[names[0]]):
        rec = {}
        for n in names:
            s = scene_lists[n][sc]
            rec[n] = {k: s[k] for k in ('n', 'n_valid', 'RR', 'RRE_mean', 'RRE_median',
                                        'RTE_mean', 'RTE_median', 'bad_pose',
                                        'RRE_lt5_count', 'RRE_lt10_count')}
        for ref in names[1:]:
            rec[f'delta_vs_{ref}'] = {
                'RR': rec['d1a_rotation']['RR'] - rec[ref]['RR'],
                'RRE_mean': rec['d1a_rotation']['RRE_mean'] - rec[ref]['RRE_mean'],
                'RRE_median': rec['d1a_rotation']['RRE_median'] - rec[ref]['RRE_median'],
                'RTE_mean': rec['d1a_rotation']['RTE_mean'] - rec[ref]['RTE_mean'],
                'RTE_median': rec['d1a_rotation']['RTE_median'] - rec[ref]['RTE_median'],
                'bad_pose': rec['d1a_rotation']['bad_pose'] - rec[ref]['bad_pose'],
            }
        per_scene[sc] = rec
    pair_stats = {}
    for ref in ('anchor_d5_d5top1_t0', 'tf_global_v2_baseline'):
        rr = Counter(); rre = Counter(); rte = Counter(); sw = Counter()
        switched = 0
        for r in rows:
            m = r['d1a_rotation']['metric']
            b = r[ref]['metric'] if isinstance(r[ref], dict) and 'metric' in r[ref] else r[ref]
            rr[_better(m.get('RR', 0), b.get('RR', 0))] += 1
            rre[_better(m.get('RRE'), b.get('RRE'), lower=True)] += 1
            rte[_better(m.get('RTE'), b.get('RTE'), lower=True)] += 1
            rec = r.get('selection') or {}
            da = rec.get('d1a_selection') or {}
            d5 = rec.get('d5_selection') or {}
            d1a_idx = da.get('selected_index')
            d5_idx = da.get('d5_top1_index', d5.get('selected_index'))
            if ref == 'anchor_d5_d5top1_t0':
                is_sw = (d1a_idx is not None and d5_idx is not None and int(d1a_idx) != int(d5_idx))
            else:
                is_sw = (d1a_idx is not None and int(d1a_idx) != 0)
            if is_sw:
                switched += 1
                sw['RR_' + _better(m.get('RR', 0), b.get('RR', 0))] += 1
                sw['RRE_' + _better(m.get('RRE'), b.get('RRE'), lower=True)] += 1
                sw['RTE_' + _better(m.get('RTE'), b.get('RTE'), lower=True)] += 1
        pair_stats[ref] = dict(RR=dict(rr), RRE=dict(rre), RTE=dict(rte),
                               n_switched=int(switched), switched=dict(sw))
    # worst scenes by RRE regression vs T0 and baseline
    worst_rre = {}
    for ref in ('anchor_d5_d5top1_t0', 'tf_global_v2_baseline'):
        worst_rre[ref] = sorted(
            [dict(scene=sc, delta_RRE_mean=v[f'delta_vs_{ref}']['RRE_mean'],
                  delta_RTE_mean=v[f'delta_vs_{ref}']['RTE_mean'],
                  delta_RR=v[f'delta_vs_{ref}']['RR'])
             for sc, v in per_scene.items()],
            key=lambda x: x['delta_RRE_mean'], reverse=True)[:10]
    return dict(input=str(path), meta=d['meta'], summary=d['summary'],
                checks=d.get('checks'), acceptance=d.get('acceptance'),
                deltas=d.get('deltas'), comparisons=d.get('comparisons'),
                selection_stats=d.get('selection_stats'), timing=d.get('timing'),
                common_valid_sensitivity=d.get('common_valid_sensitivity'),
                valid_pose_diagnostics=d.get('valid_pose_diagnostics'),
                per_scene=per_scene, pair_stats=pair_stats, worst_scene_rre=worst_rre)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = analyze(a.input)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1, allow_nan=False)
    print('saved', a.out)
