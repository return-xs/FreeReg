"""Turn eval_full selection indices into pose files for independent scoring."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CANDS = {'scannet': 'output/matchanything/full_cand.json',
         'kitti': 'output/matchanything/full_cand.json',
         '3dmatch': 'output/matchanything/full_cand_3dmatch.json',
         'kitti_odom00': 'output/matchanything/full_cand_kitti_odom2.json',
         'kitti_odom05': 'output/matchanything/full_cand_kitti_odom2.json',
         'kitti_odom07': 'output/matchanything/full_cand_kitti_odom2.json'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--eval', default='output/visitrim/full.json')
    ap.add_argument('--out-dir', default='output/visitrim/poses')
    ap.add_argument('--methods', default='hybrid,trim,fuse')
    args = ap.parse_args()
    doc = json.loads((ROOT / args.eval).read_text())
    cand = {ds: json.loads((ROOT / p).read_text()) for ds, p in CANDS.items()}
    out = {m: {} for m in args.methods.split(',')}
    for r in doc['rows']:
        key, ds = r['key'], r['ds']
        cs = cand[ds].get(key, {}).get('candidates', [])
        for m in out:
            i = r.get(f'{m}_idx')
            if i is None or i >= len(cs):
                continue
            out[m][key] = cs[i]['T']
    d = ROOT / args.out_dir
    d.mkdir(parents=True, exist_ok=True)
    for m, poses in out.items():
        (d / f'{m}.json').write_text(json.dumps(poses) + '\n')
        print(m, len(poses), d / f'{m}.json')


if __name__ == '__main__':
    main()
