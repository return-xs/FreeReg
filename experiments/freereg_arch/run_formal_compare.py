"""Sealed multi-pair A/B/C architecture comparison runner (NO GT read).

Reads a raw-file manifest, loads pairs from raw inputs + precomputed offline
SAM3 masks / DA3 source depth, runs each config in the unified executor with
fixed total proposal budget, and writes sealed outputs (poses, fit-time
correspondences, block logs, timings).  GT is only read later by eval_formal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))


def _worker(args):
    row, cfg_items, view_ns = args
    # defer heavy imports inside worker
    from experiments.freereg_arch import data_io as DIO
    from experiments.freereg_arch.executor import UnifiedExecutor, _jsonify
    out = {}
    t_task = time.time()
    try:
        assets = DIO.load_pair_assets(row, view_ns=view_ns)
    except Exception as e:
        return row['pair_id'], {
            cname: dict(pair_id=row['pair_id'], scene=row['scene'],
                        src=row['src'], tgt=row['tgt'], config=cname,
                        error=f'{type(e).__name__}: {e}', T=None,
                        has_pose=False, correspondences=[], blocks=[],
                        pair_total_time_s=float(time.time() - t_task))
            for cname, _ in cfg_items}
    front = assets['input_load_time_s'] + assets['base_time_s']
    for cname, cfg in cfg_items:
        t0 = time.time()
        try:
            ex = UnifiedExecutor(assets, cfg)
            t_init = time.time() - t0
            res = ex.run()
            res = _jsonify(res)
            res['pair_id'] = row['pair_id']
            res['scene'] = row['scene']
            res['src'] = row['src']; res['tgt'] = row['tgt']
            res['config'] = cname
            res['frontend_time_s'] = float(front)
            res['init_time_s'] = float(t_init)
            res['pair_total_time_s'] = float(front + t_init +
                                             res['total_time_s'])
            res['input_stats'] = dict(
                raw_valid_frac=assets['raw_valid_frac'],
                raw_recon_valid_frac=assets['raw_recon_valid_frac'],
                raw_holdout_valid_frac=assets['raw_holdout_valid_frac'])
            res['source_depth_da3'] = row['source_depth_da3']
            res['input_hashes'] = row.get('hashes')
            out[cname] = res
        except Exception as e:
            out[cname] = dict(
                pair_id=row['pair_id'], scene=row['scene'],
                src=row['src'], tgt=row['tgt'], config=cname,
                error=f'{type(e).__name__}: {e}\n{traceback.format_exc()}',
                T=None, has_pose=False, correspondences=[], blocks=[],
                frontend_time_s=float(front),
                init_time_s=float(time.time() - t0),
                total_time_s=float(time.time() - t0),
                pair_total_time_s=float(time.time() - t_task),
                hashes=row.get('hashes'))
    return row['pair_id'], out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', action='append', required=True)
    ap.add_argument('--out-dir', default=str(ROOT / 'output/freereg_arch/formal'))
    ap.add_argument('--configs', default='all')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--view-ns', default='arch_p0')
    args = ap.parse_args()
    from experiments.freereg_arch.configs import BASE_CFG, CONFIGS
    if args.configs == 'all':
        names = list(CONFIGS.keys())
    else:
        names = [n for n in args.configs.split(',') if n]
    cfg_items = [(n, dict(BASE_CFG, **CONFIGS[n])) for n in names]
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for mp in args.manifest:
        man = json.load(open(mp))
        rows = man['pairs'][:args.limit] if args.limit else man['pairs']
        name = man['name']
        t0 = time.time()
        results = {}
        if args.workers <= 1:
            for r in rows:
                _, out = _worker((r, cfg_items, args.view_ns))
                for cn, rec in out.items():
                    results[f"{r['pair_id']}|{cn}"] = rec
        else:
            # avoid OMP oversubscription inside workers
            tasks = [(r, cfg_items, args.view_ns) for r in rows]
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(_worker, t) for t in tasks]
                for fut in as_completed(futs):
                    pid, out = fut.result()
                    for cn, rec in out.items():
                        results[f"{pid}|{cn}"] = rec
                    print('done', pid, 'configs', len(out),
                          'elapsed %.1fs' % (time.time() - t0), flush=True)
        # organize per pair -> config
        by_pair = {}
        for k, rec in results.items():
            by_pair.setdefault(rec['pair_id'], {})[rec['config']] = rec
        mod_dir = ROOT / 'experiments/freereg_arch'
        code_hashes = {}
        for fn in sorted(mod_dir.glob('*.py')):
            code_hashes[fn.name] = hashlib.md5(fn.read_bytes()).hexdigest()
        sealed = dict(
            manifest=mp, manifest_name=name, n_pairs=len(rows),
            manifest_md5=hashlib.md5(Path(mp).read_bytes()).hexdigest(),
            source_depth_source=man.get('source_depth_source'),
            code_hashes=code_hashes,
            configs={n: dict(cfg_items[i][1]) for i, (n, _) in
                     enumerate(cfg_items)},
            config_order=names,
            results=by_pair,
            total_wall_s=time.time() - t0,
            meta=dict(created=time.strftime('%Y-%m-%d %H:%M:%S'),
                      view_ns=args.view_ns,
                      n_pairs=len(rows)),
        )
        outp = out_dir / f'sealed_{name}.json'
        json.dump(sealed, open(outp, 'w'), ensure_ascii=False)
        print('saved', outp, 'pairs', len(by_pair), 'configs', len(names),
              'wall %.1fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
