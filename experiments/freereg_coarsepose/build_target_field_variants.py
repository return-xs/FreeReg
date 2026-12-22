"""Build target structural-field variants for cross-dataset design experiments."""
from __future__ import annotations
import argparse, json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_coarsepose.continuous_global import build_structural_cloud

K7 = np.array([[585.0, 0, 320.0], [0, 585.0, 240.0], [0, 0, 1.0]])
H, W = 480, 640


def render_variant(C, K, radius=2, fill=True, mode='rc'):
    C = np.asarray(C, np.float64)
    ok = np.isfinite(C).all(1) & (C[:, 2] > 0.0)
    C = C[ok]
    if len(C) < 4:
        raise ValueError('too few cloud points')
    z = C[:, 2]
    if mode == 'mesh':
        from scipy.interpolate import LinearNDInterpolator
        u0 = K[0, 0] * C[:, 0] / z + K[0, 2]
        v0 = K[1, 1] * C[:, 1] / z + K[1, 2]
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        interp = LinearNDInterpolator(np.stack([u0, v0], 1), z)
        Dm = interp(uu, vv).astype(np.float64)
        valid = np.isfinite(Dm)
        if not valid.any():
            raise ValueError('mesh interpolation no point in view')
        if fill:
            dist, inds = ndi.distance_transform_edt(~valid, return_distances=True, return_indices=True)
            Dm = np.where(valid, Dm, Dm[tuple(inds)]).astype(np.float32)
        else:
            Dm = np.where(valid, Dm, np.nan).astype(np.float32)
            dist = np.where(valid, 0.0, np.inf).astype(np.float32)
        return Dm, valid, dist.astype(np.float32)
    u = np.round(K[0, 0] * C[:, 0] / z + K[0, 2]).astype(np.int32)
    v = np.round(K[1, 1] * C[:, 1] / z + K[1, 2]).astype(np.int32)
    zbuf = np.full((H, W), np.inf, np.float64)
    offs = [(dy, dx) for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)
            if dy * dy + dx * dx <= radius * radius]
    for dy, dx in offs:
        vv = v + dy; uu = u + dx
        m = (vv >= 0) & (vv < H) & (uu >= 0) & (uu < W)
        if m.any():
            np.minimum.at(zbuf, (vv[m], uu[m]), z[m])
    valid = np.isfinite(zbuf)
    if not valid.any():
        raise ValueError('no cloud point in view')
    if not fill:
        return zbuf.astype(np.float32), valid, np.where(valid, 0.0, np.inf).astype(np.float32)
    dist, inds = ndi.distance_transform_edt(~valid, return_distances=True, return_indices=True)
    D = zbuf[tuple(inds)].astype(np.float32)
    if mode == 'median':
        # local median over a 3x3 window of observed splat values (fallback to nearest fill)
        zobs = np.where(valid, zbuf, np.nan)
        Dmed = ndi.generic_filter(zobs, np.nanmedian, size=3, mode='nearest')
        D = np.where(np.isfinite(Dmed), Dmed, D).astype(np.float32)
    return D, valid, dist.astype(np.float32)


def one(task):
    row, Kpath, base, out_sub, opt = task
    rel = row['cloud_file'].replace('.npy', '')
    out = Path(base) / 'structural_cache' / out_sub / (rel + '.npz')
    if out.is_file():
        return rel, 'skip'
    if Kpath:
        K = np.loadtxt(Kpath).reshape(3, 3)
    else:
        K = K7
    C = np.load(row['target_cloud'])
    D, valid, dist = render_variant(C, K, radius=opt['radius'], fill=opt['fill'], mode=opt['mode'])
    if opt.get('smooth_sigma', 0.0) > 0:
        D = ndi.gaussian_filter(D.astype(np.float32), float(opt['smooth_sigma']))
    P, NP, wP, tr = build_structural_cloud(D, K, stride=opt['stride'], maxpts=opt['maxpts'], seed=1)
    if opt['conf_sigma'] > 0 or opt['conf_adaptive'] or opt.get('conf_ratio', 0.0) > 0:
        z = np.maximum(P[:, 2], 1e-6)
        u = np.round(K[0, 0] * P[:, 0] / z + K[0, 2]).astype(int)
        v = np.round(K[1, 1] * P[:, 1] / z + K[1, 2]).astype(int)
        u = np.clip(u, 0, W - 1); v = np.clip(v, 0, H - 1)
        if opt.get('conf_ratio', 0.0) > 0:
            from scipy.spatial import cKDTree
            Cok = C[np.isfinite(C).all(1) & (C[:, 2] > 0)]
            zu = Cok[:, 2]
            uu = K[0, 0] * Cok[:, 0] / zu + K[0, 2]
            vv = K[1, 1] * Cok[:, 1] / zu + K[1, 2]
            inb = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            uvp = np.stack([uu[inb], vv[inb]], 1)
            if len(uvp) > 3:
                rs = np.random.RandomState(0)
                sub = uvp[rs.choice(len(uvp), min(len(uvp), 3000), replace=False)]
                uvtree = cKDTree(uvp)
                dd, _ = uvtree.query(sub, k=2)
                spacing = float(np.median(dd[:, 1]))
            else:
                spacing = 2.0
            sig = max(float(opt['conf_ratio']) * spacing, 1e-6)
        elif opt['conf_adaptive']:
            base = float(np.median(dist[~valid])) if (~valid).any() else 1.0
            sig = max(base, 1.0)
        else:
            sig = float(opt['conf_sigma'])
        conf = np.exp(-0.5 * (np.minimum(dist[v, u], 1e4) / sig) ** 2)
        wP = wP * (opt['conf_floor'] + (1.0 - opt['conf_floor']) * conf).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, P=P.astype(np.float32), NP=NP.astype(np.float32),
             wP=wP.astype(np.float32), tr=tr.astype(np.float32))
    return rel, int(len(P))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--ids', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--out_subdir', required=True)
    ap.add_argument('--radius', type=int, default=2)
    ap.add_argument('--fill', type=int, default=1)
    ap.add_argument('--mode', default='rc')
    ap.add_argument('--conf_sigma', type=float, default=0.0)
    ap.add_argument('--conf_adaptive', type=int, default=0)
    ap.add_argument('--conf_floor', type=float, default=0.0)
    ap.add_argument('--smooth_sigma', type=float, default=0.0)
    ap.add_argument('--conf_ratio', type=float, default=0.0)
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--maxpts', type=int, default=2500)
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    man = {p['pair_id']: p for p in json.load(open(ROOT / a.manifest))['pairs']}
    ids = [x.strip() for x in open(ROOT / a.ids) if x.strip()]
    rows = {}
    for i in ids:
        p = man[i]
        rows[p['cloud_file']] = p
    opt = dict(radius=a.radius, fill=bool(a.fill), mode=a.mode, conf_sigma=a.conf_sigma,
               conf_adaptive=a.conf_adaptive, conf_floor=a.conf_floor,
               smooth_sigma=a.smooth_sigma, conf_ratio=a.conf_ratio,
               stride=a.stride, maxpts=a.maxpts)
    tasks = []
    for rel, p in sorted(rows.items()):
        Kpath = p.get('intrinsics') if 'scannet' in a.manifest else None
        tasks.append((p, Kpath, str(ROOT / a.base), a.out_subdir, opt))
    t0 = time.time(); done = 0
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for rel, st in pool.imap_unordered(one, tasks):
            done += 1
            if done % 20 == 0 or done == len(tasks):
                print(done, len(tasks), rel, st, f'{time.time()-t0:.1f}s', flush=True)
    print('DONE', len(tasks), opt, f'{time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
