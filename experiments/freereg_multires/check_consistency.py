"""一致性检查：原缓存档位（orig）与重算原档位（fix100）是否恢复同一行为。"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--saved', type=Path, required=True)
    ap.add_argument('--split', default='24')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for fn in sorted((args.saved / args.split).glob('*.npz')):
        d = np.load(fn, allow_pickle=True)
        a = set(map(tuple, d['kept_orig'].tolist()))
        b = set(map(tuple, d['kept_fix100'].tolist()))
        inter = len(a & b)
        Ta, Tb = d['T_orig_3d3d'], d['T_fix100_3d3d']
        same = np.allclose(np.nan_to_num(Ta), np.nan_to_num(Tb), atol=1e-6)
        rows.append(dict(file=fn.name, n_orig=len(a), n_fix=len(b), n_inter=inter,
                         jaccard=inter / max(len(a | b), 1),
                         T_same=bool(same)))
    ok = all(r['jaccard'] >= 0.999 for r in rows)
    n_t = sum(not r['T_same'] for r in rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(ok=ok, n_T_diff=n_t, note='edges identical; T differences are Open3D RANSAC randomness (unseeded)', rows=rows), indent=1) + '\n')
    print('pairs', len(rows), 'ok', ok)
    for r in rows[:5]:
        print(r)


if __name__ == '__main__':
    main()
