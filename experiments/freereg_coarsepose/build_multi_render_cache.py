"""Multi-scale rendered target structural fields (deduplicated union, no thresholds)."""
from __future__ import annotations
import argparse, json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_coarsepose.build_target_field_variants import render_variant, K7, H, W
from experiments.freereg_coarsepose.continuous_global import build_structural_cloud


def one(task):
    row, Kpath, base, out_sub, radii, maxpts, mode = task
    rel = row['cloud_file'].replace('.npy', '')
    out = Path(base) / 'structural_cache' / out_sub / (rel + '.npz')
    if out.is_file():
        return rel, 'skip'
    K = np.loadtxt(Kpath).reshape(3, 3) if Kpath else K7
    C = np.load(row['target_cloud'])
    Ps, Ns, Ws = [], [], []
    for i, rad in enumerate(radii):
        D, valid, dist = render_variant(C, K, radius=rad, fill=True, mode=mode)
        P, NP, wP, tr = build_structural_cloud(D, K, stride=4, maxpts=maxpts, seed=1 + i)
        Ps.append(P); Ns.append(NP); Ws.append(wP)
    P = np.concatenate(Ps); N = np.concatenate(Ns); w = np.concatenate(Ws)
    # deduplicate by quantized coordinate (1e-4 m), average normal/weight if duplicate
    key = np.round(P, 4)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    if len(cnt) < len(P):
        Pm = np.zeros((len(cnt), 3), np.float64); Nm = np.zeros((len(cnt), 3), np.float64)
        wm = np.zeros(len(cnt), np.float64)
        np.add.at(Pm, inv, P); np.add.at(Nm, inv, N)
        np.add.at(wm, inv, w)
        Pm /= cnt[:, None]; Nm /= cnt[:, None]; wm /= cnt
        Nm /= np.maximum(np.linalg.norm(Nm, axis=1, keepdims=True), 1e-9)
        P, N, w = Pm, Nm, wm
    if len(P) > maxpts:
        P, N, w = build_structural_cloud_like(P, N, w, maxpts, seed=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, P=P.astype(np.float32), NP=N.astype(np.float32),
             wP=w.astype(np.float32), tr=np.zeros(len(P), np.float32))
    return rel, len(P)


def build_structural_cloud_like(P, N, w, maxpts, seed=1):
    rs = np.random.RandomState(seed)
    ii = np.sort(rs.choice(len(P), min(maxpts, len(P)), replace=False))
    return P[ii], N[ii], w[ii]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--ids', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--out_subdir', required=True)
    ap.add_argument('--radii', default='1,2,3')
    ap.add_argument('--mode', default='rc')
    ap.add_argument('--maxpts', type=int, default=2500)
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    man = {p['pair_id']: p for p in json.load(open(ROOT / a.manifest))['pairs']}
    ids = [x.strip() for x in open(ROOT / a.ids) if x.strip()]
    rows = {}
    for i in ids:
        p = man[i]; rows[p['cloud_file']] = p
    radii = [int(x) for x in a.radii.split(',')]
    tasks = []
    for rel, p in sorted(rows.items()):
        Kpath = p.get('intrinsics') if 'scannet' in a.manifest else None
        tasks.append((p, Kpath, str(ROOT / a.base), a.out_subdir, radii, a.maxpts, a.mode))
    t0 = time.time(); done = 0
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for rel, st in pool.imap_unordered(one, tasks):
            done += 1
            if done % 20 == 0 or done == len(tasks):
                print(done, len(tasks), rel, st, f'{time.time()-t0:.1f}s', flush=True)
    print('DONE', len(tasks), radii, f'{time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
