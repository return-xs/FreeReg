"""复现检查：诊断脚本的互选/剪枝/首选是否与上一轮保存结果一致。"""
import argparse
import json
from pathlib import Path

import numpy as np

from config import gen_config
from experiments.freereg_multires.diagnose_loststage import run_pair
from experiments.freereg_multires.pilot import stage_for


def _set(a):
    return set(map(tuple, np.asarray(a).tolist())) if len(a) else set()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--saved', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--pairs', nargs='+', default=['3dmatch-00', 'scannet-00'])
    ap.add_argument('--desc-cache', type=Path,
                    default=Path(__file__).resolve().parents[2] / 'output/freereg_multires/desc')
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    from experiments.freereg_multires.pilot import pairs_from_keys
    import json as _json
    keys = [r['key'] for r in _json.load(open(root / 'output/freereg_utonia/pilot_24_corrected.json'))['rows']]
    rows = []
    for name in args.pairs:
        ds, idx = name.rsplit('-', 1)
        cfg = gen_config(str(root / 'config' / (ds + '.yaml')))
        stage = root / stage_for(ds, '24')
        key = [k for k in keys if k.startswith(ds + '|')][int(idx)]
        pair = pairs_from_keys(cfg, [key])[0]
        d = np.load(args.saved / '24' / (name + '.npz'), allow_pickle=True)
        r = dict(pair=list(pair.key))
        fs = {}
        for arm in ('orig', 'multi'):
            f, valid, _ = run_pair(cfg, stage, pair, arm, args.desc_cache)
            fs[arm] = f
            r[arm] = dict(
                pps_match=_set(f['pps']) == _set(d['pps' if arm == 'orig' else 'pps_multi']),
                kept_match=_set(f['kept']) == _set(d['kept_orig' if arm == 'orig' else 'kept_multi']),
                top1_match=bool(np.array_equal(
                    f['fwd'], d['top1_k0' if arm == 'orig' else 'top1_min'])),
                n_pps=len(f['pps']), n_kept=len(f['kept']))
            v = valid
            r[arm]['inclusion'] = bool(np.all(f['prunec'][v] <= f['mutualc'][v]) and
                                       np.all(f['mutualc'][v] <= f['top1c'][v]) and
                                       np.all(f['top1c'][v] <= f['has'][v]))
            r[arm]['near_eq'] = bool(np.array_equal(f['near_m'][v], f['mutualc'][v]) and
                                     np.array_equal(f['near_k'][v], f['prunec'][v]))
        r['labels_same'] = bool(np.array_equal(fs['orig']['has'], fs['multi']['has']) and
                                np.array_equal(fs['orig']['ncorr'], fs['multi']['ncorr']))
        r['ok'] = all(r[a][k] for a in ('orig', 'multi')
                      for k in ('pps_match', 'kept_match', 'top1_match',
                                'inclusion', 'near_eq')) and r['labels_same']
        rows.append(r)
        print(name, 'ok', r['ok'], r)
    args.out.write_text(json.dumps(dict(ok=all(x['ok'] for x in rows), rows=rows),
                                   indent=1) + '\n')
    print('ALL OK', all(x['ok'] for x in rows))


if __name__ == '__main__':
    main()
