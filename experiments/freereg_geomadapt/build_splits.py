"""Freeze the diagnostic-72 pair list and the 7Scenes train/val splits.

Diagnostic list (per external review, 2026-12-04):
  3DMatch : 12 pool-missing + 12 engineering-baseline successes
  ScanNet : 12 pool-missing + 12 engineering-baseline successes
  KITTI-DC: 6 pairs from each of the 4 drives
  Exclude every key already used by the prior 24-pair and Utonia 60-pair pilots.

7Scenes (train chess/fire/heads/office, val pumpkin/stairs; redkitchen excluded):
  train 32 pairs/scene, val 16 pairs/scene, pairs sampled within a sequence with
  a fixed frame gap so overlap is high. Poses are camera-to-world.

Run once; the JSON files are the frozen protocol.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'experiments' / 'freereg_geomadapt' / 'splits'
SCENES_7S = Path('/home/data/return/paper_exam/datasets/7Scenes/data')
TRAIN_SCENES = ['chess', 'fire', 'heads', 'office']
VAL_SCENES = ['pumpkin', 'stairs']
GAP = [5, 10, 15]


def prior_keys():
    keys = set()
    for rel in ['output/freereg_utonia/pilot_24_corrected.json',
                'output/freereg_utonia/pilot_60_confirm.json',
                'output/freereg_structmatch/pilot_24_final.json']:
        p = ROOT / rel
        if not p.is_file():
            continue
        d = json.loads(p.read_text())
        for r in d.get('rows', []):
            if 'key' in r:
                keys.add(r['key'])
    return keys


def load_rows():
    rows = []
    for rel in ['output/matchanything/three_expert_rows_disp.json',
                'output/matchanything/three_expert_rows_3d_disp.json']:
        rows += json.loads((ROOT / rel).read_text())
    return rows


def sample_diagnostic(seed=0):
    rows = load_rows()
    excl = prior_keys()
    rng = np.random.default_rng(seed)
    out = []
    for ds in ['3dmatch', 'scannet']:
        ds_rows = [r for r in rows if r['ds'] == ds and r['key'] not in excl]
        missing = [r for r in ds_rows if not any(r['ok'])]
        success = [r for r in ds_rows if any(r['ok'])]
        for label, pool, n in [('pool_missing', missing, 12),
                               ('baseline_success', success, 12)]:
            if len(pool) < n:
                raise SystemExit(f'{ds} {label}: only {len(pool)} < {n}')
            pick = rng.choice(len(pool), n, replace=False)
            for i in pick:
                out.append(dict(ds=ds, key=pool[i]['key'], label=label))
    # KITTI: 6 per drive, keep both successes and failures if available.
    kitti = [r for r in rows if r['ds'] == 'kitti' and r['key'] not in excl]
    drives = {}
    for r in kitti:
        drive = r['key'].split('|')[1]
        drives.setdefault(drive, []).append(r)
    for drive in sorted(drives):
        pool = drives[drive]
        n = min(6, len(pool))
        pick = rng.choice(len(pool), n, replace=False)
        for i in pick:
            out.append(dict(ds='kitti', key=pool[i]['key'],
                            label='baseline_success' if any(pool[i]['ok']) else 'pool_missing'))
    return out


def list_frames(scene):
    base = SCENES_7S / scene
    frames = []
    for seq in sorted(base.glob('seq-*')):
        for col in sorted(seq.glob('color_*.png')):
            idx = col.stem.split('_')[-1]
            if (seq / f'depth_{idx}.png').is_file() and (seq / f'pose_{idx}.txt').is_file():
                frames.append(dict(seq=seq.name, idx=idx,
                                   color=str(col),
                                   depth=str(seq / f'depth_{idx}.png'),
                                   pose=str(seq / f'pose_{idx}.txt')))
    return frames


def sample_7scenes(scene, n, seed):
    frames = list_frames(scene)
    by_seq = {}
    for f in frames:
        by_seq.setdefault(f['seq'], []).append(f)
    rng = np.random.default_rng(seed)
    cand = []
    for seq, fs in sorted(by_seq.items()):
        fs = sorted(fs, key=lambda x: int(x['idx']))
        for a in range(len(fs)):
            for g in GAP:
                b = a + g
                if b < len(fs):
                    cand.append((fs[a], fs[b]))
    if len(cand) < n:
        raise SystemExit(f'{scene}: only {len(cand)} candidate pairs < {n}')
    pick = rng.choice(len(cand), n, replace=False)
    out = []
    for i in pick:
        s, t = cand[i]
        P = np.loadtxt(s['pose'])
        Q = np.loadtxt(t['pose'])
        T = np.linalg.inv(Q) @ P  # source camera -> target camera
        out.append(dict(scene=scene, source=s, target=t, gt=T.tolist()))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    diag = sample_diagnostic()
    (OUT / 'diagnostic_72.json').write_text(json.dumps(diag, ensure_ascii=False, indent=1))
    train, val = [], []
    for k, scene in enumerate(TRAIN_SCENES):
        train += sample_7scenes(scene, 32, 100 + k)
    for k, scene in enumerate(VAL_SCENES):
        val += sample_7scenes(scene, 16, 200 + k)
    (OUT / 'train_7scenes.json').write_text(json.dumps(train, ensure_ascii=False, indent=1))
    (OUT / 'val_7scenes.json').write_text(json.dumps(val, ensure_ascii=False, indent=1))
    from collections import Counter
    print('diagnostic', len(diag), Counter((d['ds'], d['label']) for d in diag))
    print('train', len(train), Counter(d['scene'] for d in train))
    print('val', len(val), Counter(d['scene'] for d in val))


if __name__ == '__main__':
    main()
