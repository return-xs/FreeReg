"""Prepare fixed pilot pair list for Instance Field discovery.

Protocol revision (before any SAM3/pilot inference; no results viewed):
- 7Scenes: canonical dev56 = output/freereg_swapview/independent_pairs.json (56).
- ScanNet: fixed rule string RULE='PICF-P1-20261220':
    sort scenes by md5(RULE+':'+scene), take first 16 scenes;
    within each scene sort pair_ids by md5(RULE+':'+pair_id), take 1 pair.
  => 16 distinct scenes, fixed denom, not outcome-selected.
GT poses/depths in manifest rows are NOT read by inference; only offline evaluator.
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import MAN7, MANSN
RULE = 'PICF-P1-20261220'


def h(s):
    return hashlib.md5(s.encode()).hexdigest()


def main():
    out = ROOT / 'output/freereg_instancefield'
    out.mkdir(parents=True, exist_ok=True)
    man7 = {r['pair_id']: r for r in json.load(open(MAN7))['pairs']}
    sn_all = json.load(open(MANSN))['pairs']
    dev = json.load(open(ROOT / 'output/freereg_swapview/independent_pairs.json'))['pairs']
    ids7 = [r['pair_id'] for r in dev]
    assert len(ids7) == 56 and len(set(ids7)) == 56
    missing = [p for p in ids7 if p not in man7]
    assert not missing, missing[:5]
    by_scene = defaultdict(list)
    for r in sn_all:
        by_scene[r['scene']].append(r)
    scenes_sorted = sorted(by_scene.keys(), key=lambda s: h(RULE + ':' + s))
    sn16 = []
    for sc in scenes_sorted[:16]:
        rs = sorted(by_scene[sc], key=lambda r: h(RULE + ':' + r['pair_id']))
        sn16.append(rs[0])
    assert len(sn16) == 16 and len(set(r['scene'] for r in sn16)) == 16
    rows = []
    for ds, rs in [('7scenes', [man7[p] for p in ids7]), ('scannet', sn16)]:
        for r in rs:
            rr = dict(r); rr['dataset'] = ds; rows.append(rr)
    payload = dict(rule=RULE,
                   selection_rule='7Scenes canonical dev56; ScanNet: md5(RULE:scene) first 16 scenes x md5(RULE:pair_id) first 1 pair each',
                   n=len(rows), n_7scenes=len(ids7), n_scannet=len(sn16), pairs=rows)
    json.dump(payload, open(out / 'pilot_pairs.json', 'w'), indent=1)
    print('wrote', out / 'pilot_pairs.json', 'n=', len(rows))
    print('7S scenes', dict(Counter(r['scene'] for r in rows if r['dataset'] == '7scenes')))
    print('SN scenes', dict(Counter(r['scene'] for r in rows if r['dataset'] == 'scannet')))


if __name__ == '__main__':
    main()
