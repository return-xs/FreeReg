"""Freeze the 48-pair discriminative set for the UniCorrn module-replacement pilot.

Per external review (2026-12-04):
  3DMatch 16 = 8 pool-missing + 8 baseline-success, >=4 scenes, redkitchen excluded
              (UniCorrn Stage2 pretraining overlap risk), prior 24/60 keys excluded.
  ScanNet 16 = 8 + 8, >=4 scenes, prior keys excluded.
  KITTI   16 = 4 per drive, stratified; no odometry.

Labels are only used for sampling and later scoring; the inference process never
reads them.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'experiments' / 'freereg_unicorrn'
EXCLUDE_SCENE = {'3dmatch': {'7-scenes-redkitchen'}}


def prior_keys():
    keys = set()
    for rel in ['output/freereg_utonia/pilot_24_corrected.json',
                'output/freereg_utonia/pilot_60_confirm.json',
                'output/freereg_structmatch/pilot_24_final.json']:
        p = ROOT / rel
        if p.is_file():
            for r in json.loads(p.read_text()).get('rows', []):
                if 'key' in r:
                    keys.add(r['key'])
    return keys


def load_rows():
    rows = []
    for rel in ['output/matchanything/three_expert_rows_disp.json',
                'output/matchanything/three_expert_rows_3d_disp.json']:
        rows += json.loads((ROOT / rel).read_text())
    return rows


def round_robin(pool, n, rng):
    """Take n rows, cycling scenes so at least 4 scenes are covered."""
    by_scene = defaultdict(list)
    for r in pool:
        by_scene[r['key'].split('|')[1]].append(r)
    for k in by_scene:
        rng.shuffle(by_scene[k])
    scenes = sorted(by_scene)
    out, i = [], 0
    while len(out) < n and scenes:
        scene = scenes[i % len(scenes)]
        if by_scene[scene]:
            out.append(by_scene[scene].pop())
        i += 1
        if all(not v for v in by_scene.values()):
            break
    return out


def main():
    rows = load_rows()
    excl = prior_keys()
    rng = np.random.default_rng(7)
    out = []
    for ds in ['3dmatch', 'scannet']:
        pool = [r for r in rows if r['ds'] == ds and r['key'] not in excl]
        pool = [r for r in pool if r['key'].split('|')[1] not in EXCLUDE_SCENE.get(ds, set())]
        missing = [r for r in pool if not any(r['ok'])]
        success = [r for r in pool if any(r['ok'])]
        for label, sub in [('pool_missing', missing), ('baseline_success', success)]:
            take = round_robin(sub, 8, rng)
            if len(take) < 8:
                raise SystemExit(f'{ds} {label}: only {len(take)}')
            out += [dict(ds=ds, key=r['key'], label=label) for r in take]
    # KITTI: 4 per drive, prefer a mix of success/failure if available.
    kitti = [r for r in rows if r['ds'] == 'kitti' and r['key'] not in excl]
    by_drive = defaultdict(list)
    for r in kitti:
        by_drive[r['key'].split('|')[1]].append(r)
    for drive in sorted(by_drive):
        pool = by_drive[drive]
        succ = [r for r in pool if any(r['ok'])]
        fail = [r for r in pool if not any(r['ok'])]
        take = []
        # 2 success + 2 failure when possible, else fill from the larger pool.
        for sub, n in [(succ, 2), (fail, 2)]:
            if len(sub) >= n:
                idx = rng.choice(len(sub), n, replace=False)
                take += [sub[i] for i in idx]
        rest = [r for r in pool if r not in take]
        while len(take) < 4 and rest:
            take.append(rest.pop(int(rng.integers(len(rest)))))
        out += [dict(ds='kitti', key=r['key'],
                     label='baseline_success' if any(r['ok']) else 'pool_missing')
                for r in take]
    (OUT / 'pairs_48.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    from collections import Counter
    print('total', len(out), Counter((x['ds'], x['label']) for x in out))
    print('3dmatch scenes', sorted({x['key'].split('|')[1] for x in out if x['ds'] == '3dmatch'}))
    print('scannet scenes', sorted({x['key'].split('|')[1] for x in out if x['ds'] == 'scannet'}))
    print('kitti drives', sorted({x['key'].split('|')[1] for x in out if x['ds'] == 'kitti'}))


if __name__ == '__main__':
    main()
