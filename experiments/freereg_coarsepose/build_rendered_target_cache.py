"""Build density-normalized rendered target structural-field caches."""
from __future__ import annotations
import argparse, json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_coarsepose.target_rendered_field import build_rendered_target_field

def one(task):
    row, Kpath, base, out_sub, opt = task
    rel = row['cloud_file'].replace('.npy', '')
    out = Path(base) / 'structural_cache' / out_sub / (rel + '.npz')
    if out.is_file() and not opt.get('overwrite', False):
        return rel, 'skip'
    if not Kpath or not Path(Kpath).is_file():
        raise FileNotFoundError(f'missing target intrinsics for {rel}: {Kpath}')
    K = np.loadtxt(Kpath).reshape(3, 3)
    C = np.load(row['target_cloud'])
    P, NP, wP, tr, meta = build_rendered_target_field(
        C, K, opt['height'], opt['width'], radius=opt['radius'],
        conf_ratio=opt['conf_ratio'], conf_floor=opt['conf_floor'],
        stride=opt['stride'], maxpts=opt['maxpts'], seed=1)
    meta = dict(meta, K_path=str(Kpath), cloud=str(row['target_cloud']),
                height=opt['height'], width=opt['width'], conf_ratio=opt['conf_ratio'],
                out_subdir=out_sub)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, P=P.astype(np.float32), NP=NP.astype(np.float32),
             wP=wP.astype(np.float32), tr=tr.astype(np.float32),
             meta_json=np.array(json.dumps(meta)))
    return rel, len(P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--out_subdir', default='tgt_conf_adap')
    ap.add_argument('--ids', default=None)
    ap.add_argument('--height', type=int, default=480)
    ap.add_argument('--width', type=int, default=640)
    ap.add_argument('--radius', type=int, default=None)
    ap.add_argument('--conf_ratio', type=float, default=3.5)
    ap.add_argument('--conf_floor', type=float, default=0.5)
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--maxpts', type=int, default=2500)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    man = {p['pair_id']: p for p in json.load(open(ROOT / a.manifest))['pairs']}
    if a.ids:
        ids = [x.strip() for x in open(ROOT / a.ids) if x.strip()]
        rows = {man[i]['cloud_file']: man[i] for i in ids}
    else:
        rows = {p['cloud_file']: p for p in man.values()}
    opt = dict(height=a.height, width=a.width, radius=a.radius,
               conf_ratio=a.conf_ratio, conf_floor=a.conf_floor,
               stride=a.stride, maxpts=a.maxpts, overwrite=a.overwrite)
    tasks = []
    for rel, p in sorted(rows.items()):
        Kpath = p.get('intrinsics')
        if not Kpath and '7scenes' in a.manifest:
            Kpath = str(Path('/home/data/return/paper_exam/datasets/7Scenes/data') / p['scene'] / 'camera-intrinsics.txt')
        if not Kpath:
            raise ValueError(f'manifest row lacks target intrinsics: {rel}')
        tasks.append((p, Kpath, str(ROOT / a.base), a.out_subdir, opt))
    t0 = time.time(); done = 0
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for rel, st in pool.imap_unordered(one, tasks):
            done += 1
            if done % 100 == 0 or done == len(tasks):
                print(done, len(tasks), rel, st, f'{time.time()-t0:.1f}s', flush=True)
    print('DONE', len(tasks), f'{time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
