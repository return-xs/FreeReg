"""Screen evaluation manifests using the authoritative ScanNet overlap.txt.

Reference:
  /home/data/return/paper_exam/UniCorrn/data/datasets_generate_scripts/scannet/build_scannet.py
reads `data/scannet/<scene>/query/overlap.txt` directly as pair overlap
(`i j overlap`; builder uses source value unchanged).  The UniCorrn
`split_strict_trainval.py` and `curated_eval/README.md` use overlap >= 0.5 as
the standard evaluation threshold.

This offline screening script therefore reads the same overlap.txt values and
filters each FreeReg manifest to pairs with overlap >= 0.5.  It does NOT invent
a new overlap formula.  GT is used only for offline evaluation-set screening,
never for inference.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')


def read_overlap_table(scene: str):
    p = ROOT / 'data/scannet' / scene / 'query' / 'overlap.txt'
    if not p.exists():
        return {}, p
    arr = np.loadtxt(p)
    if arr.ndim == 1:
        arr = arr[None, :]
    d = {}
    for z in arr:
        a = int(round(float(z[0]))); b = int(round(float(z[1])))
        d[(a, b)] = float(z[2])
    return d, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--min_overlap', type=float, default=0.5)
    a = ap.parse_args()
    report = {}
    for split in ('dev24', 'test24'):
        src = ROOT / f'output/freereg_arch/manifests/scannet_{split}.json'
        man = json.load(open(src))
        kept = []; rows = []
        cache = {}
        for row in man['pairs']:
            sc = row['scene']
            if sc not in cache:
                cache[sc] = read_overlap_table(sc)
            d, ov_path = cache[sc]
            key = (int(row['src']), int(row['tgt']))
            ov = d.get(key)
            rows.append(dict(pair_id=row['pair_id'], overlap=ov,
                             overlap_source=str(ov_path)))
            if ov is not None and ov >= a.min_overlap:
                row2 = dict(row)
                row2['overlap'] = float(ov)
                row2['overlap_source'] = 'source_overlap_txt'
                kept.append(row2)
        report[split] = rows
        out = dict(name=f'scannet_{split}_overlap{int(a.min_overlap*100)}',
                   dataset='scannet',
                   source_depth_source=man.get('source_depth_source'),
                   overlap_source='data/scannet/<scene>/query/overlap.txt (UniCorrn ScanNet builder authority)',
                   overlap_min=a.min_overlap, pairs=kept)
        p = ROOT / f'output/freereg_arch/manifests/scannet_{split}_overlap50.json'
        json.dump(out, open(p, 'w'), indent=1)
        print(f'{split}: kept {len(kept)}/{len(man["pairs"])} pairs (overlap.txt >= {a.min_overlap}) -> {p}')
        for r in rows:
            ov = 'MISSING' if r['overlap'] is None else f"{r['overlap']:.4f}"
            print(f"  {r['pair_id']:24s} overlap.txt={ov}")
    json.dump(report, open(ROOT / 'output/freereg_coarsepose/thresholdfree/overlap_screen_source.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
