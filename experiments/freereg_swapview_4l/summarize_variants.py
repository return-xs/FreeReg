"""Aggregate frozen-pool crossswap variant control outputs (diagnostic table)."""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')


def _load_checked(paths):
    """Validate common IDs/scene/candidate contract before aggregating variants."""
    datas = []
    for p in paths:
        d = json.load(open(p))
        meta = d.get('meta') or {}
        if not isinstance(meta.get('ids'), list) or len(meta['ids']) == 0:
            raise ValueError(f'{p}: missing meta.ids')
        if not isinstance(meta.get('scene_by_id'), dict):
            raise ValueError(f'{p}: missing meta.scene_by_id')
        ids = list(meta['ids'])
        if meta.get('n') != len(ids):
            raise ValueError(f'{p}: meta.n != len(ids)')
        if len(set(ids)) != len(ids):
            raise ValueError(f'{p}: duplicate ids')
        if 'input' not in meta:
            raise ValueError(f'{p}: missing meta.input')
        sc = meta['scene_by_id']
        if set(sc.keys()) != set(ids):
            raise ValueError(f'{p}: scene_by_id keys != ids')
        if any(not isinstance(sc[pid], str) or sc[pid] == ''
               for pid in ids):
            raise ValueError(f'{p}: empty/non-string scene mapping')
        if len(d.get('rows', [])) != len(ids):
            raise ValueError(f'{p}: rows/ids length mismatch')
        if [r.get('pair_id') for r in d['rows']] != ids:
            raise ValueError(f'{p}: row order/ids mismatch')
        for r in d['rows']:
            if r.get('scene') != sc[r['pair_id']]:
                raise ValueError(f'{p}: row scene disagrees with mapping')
        datas.append((p, d))
    p0, d0 = datas[0]
    ids0 = list(d0['meta']['ids']); sc0 = d0['meta']['scene_by_id']
    inp0 = d0['meta'].get('input')
    ref = {}
    for r in d0['rows']:
        ref[r['pair_id']] = [(c.get('cand_id'), np.asarray(c['T'], float))
                             for c in r.get('candidates', [])]
    for p, d in datas[1:]:
        if list(d['meta']['ids']) != ids0:
            raise ValueError(f'{p}: ids differ from {p0}')
        if d['meta']['scene_by_id'] != sc0:
            raise ValueError(f'{p}: scene_by_id differs from {p0}')
        if d['meta'].get('input') != inp0:
            raise ValueError(f'{p}: input differs from {p0}')
        for r in d['rows']:
            cur = [(c.get('cand_id'), np.asarray(c['T'], float))
                   for c in r.get('candidates', [])]
            exp = ref[r['pair_id']]
            if len(cur) != len(exp):
                raise ValueError(f'{p}: candidate count differs for {r["pair_id"]}')
            for (ca, Ta), (cb, Tb) in zip(cur, exp):
                if ca != cb or not np.array_equal(Ta, Tb):
                    raise ValueError(f'{p}: candidate T/id differs for {r["pair_id"]}')
    return datas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glob', default='output/freereg_swapview_4l/variant_*.json')
    ap.add_argument('--exclude', default='smoke')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    paths = sorted(p for p in glob.glob(str(ROOT / a.glob))
                   if not (a.exclude and a.exclude in Path(p).name))
    if not paths:
        raise ValueError('no variant files found')
    datas = _load_checked(paths)
    rows = []
    for p, d in datas:
        cfg = d['meta']['cfg']
        s = d['summary']
        name = Path(p).stem.replace('variant_', '')
        base_orig = d['baseline_orig']
        base_f0 = d['baseline_f0_crossswap']
        rows.append(dict(name=name, cfg=cfg,
                         RR=s.get('RR'), RRE_mean=s.get('RRE_mean'),
                         RTE_mean=s.get('RTE_mean'), bad_pose=s.get('bad_pose'),
                         vs_orig=d.get('paired_vs_orig'),
                         vs_f0_crossswap=d.get('paired_vs_f0_crossswap'),
                         orig_RR=base_orig.get('RR'),
                         f0_cross_RR=base_f0.get('RR'),
                         n=d['meta']['n'], wall_s=d['meta']['wall_s']))
    rows.sort(key=lambda x: (-(x['RR'] or 0), x['name']))
    d0 = datas[0][1]
    n_candidates = sum(len(r.get('candidates', [])) for r in d0['rows'])
    out = dict(n_variants=len(rows), rows=rows,
               contract=dict(ids_checked=True, ids_unique=True, scene_map_complete=True,
                             rows_scene_checked=True, n_checked=True,
                             input_consistent=True, scenes_checked=True,
                             candidates_checked=True,
                             n_pairs=len(d0['meta']['ids']),
                             n_candidates=n_candidates,
                             common_input=d0['meta'].get('input')),
               note='diagnostic only; checked identical frozen pool/IDs/scene/candidate T; '
                    'GT offline metrics; no threshold/GT in inference selection; default unchanged')
    if a.out:
        outp = ROOT / a.out
        outp.parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(outp, 'w'), indent=1)
    for r in rows:
        print(f"{r['name']:20s} RR {r['RR']} RRE {r['RRE_mean']} "
              f"RTE {r['RTE_mean']} bad {r['bad_pose']} "
              f"vs_orig {r['vs_orig']} vs_f0 {r['vs_f0_crossswap']} wall {r['wall_s']:.1f}s")


if __name__ == '__main__':
    main()
