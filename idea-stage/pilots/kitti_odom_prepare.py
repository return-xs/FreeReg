"""Convert KITTI-Odometry sequences into per-sequence FreeReg datasets.

Each sequence gets its own dataset directory and config because the rectified
image size and intrinsics differ between sequences (00: 1241x376, f=718.856;
05/07: 1226x370, f=707.091).

Geometry (all in the color camera 2 frame):
  x0 = Tr @ p_velo                      (velodyne -> rectified cam0)
  X2 = x0 + t2,  t2 = K2^-1 P2[:,3]     (full P2 translation, ~6.3 cm)
  pixel = K2 X2 / z2                    (== full P2 projection of x0)
  pose2 = pose0 @ [I | -t2]             (cam2 -> world)
Depth is stored as z2 in 1/256 m (uint16); the dense map uses the same
multiscale fill as the rest of the benchmark. A single scan is used per frame
(--sweeps 0 means exactly frame i).

Output layout (one base per sequence, so configs stay exact):
  data/kitti_odom2_00/00/query/<k>.{color.png,depth.png,dense.depth.png,_pose.txt}
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from tools.dense import name2densefunc

CROP_TOP = 150
SCALE = 256.0


def read_calib(path):
    d = {}
    for line in Path(path).read_text().splitlines():
        if ':' not in line:
            continue
        key, val = line.split(':', 1)
        nums = np.array([float(x) for x in val.split()], np.float64)
        if key.startswith('P'):
            d[key] = nums.reshape(3, 4)
        elif key == 'Tr':
            d[key] = np.eye(4)
            d[key][:3] = nums.reshape(3, 4)
    return d


def read_poses(path):
    rows = np.loadtxt(path, ndmin=2)
    out = []
    for r in rows:
        T = np.eye(4)
        T[:3] = r.reshape(3, 4)
        out.append(T)
    return out


def accumulate(seq_dir, poses, Tr, P, i, sweeps, subsample=1):
    pose_i = poses[i]
    inv_i = np.linalg.inv(pose_i)
    us, vs, zs = [], [], []
    lo, hi = max(0, i - sweeps), min(len(poses), i + sweeps + 1)
    for j in range(lo, hi):
        fn = seq_dir / 'velodyne' / f'{j:06d}.npy'
        if not fn.is_file():
            fn = seq_dir / 'velodyne' / f'{j:06d}.bin'
            p = np.fromfile(fn, np.float32).reshape(-1, 4)[:, :3]
        else:
            p = np.load(fn)
        p = p.astype(np.float64)[::subsample]
        cam_j = p @ Tr[:3, :3].T + Tr[:3, 3]
        world = cam_j @ poses[j][:3, :3].T + poses[j][:3, 3]
        cam_i = world @ inv_i[:3, :3].T + inv_i[:3, 3]
        z = cam_i[:, 2]
        keep = (z > 0.2) & (z < 80)
        # full P2: homogeneous projection, keeps the cam0->cam2 baseline
        ph = np.concatenate([cam_i[keep], np.ones((int(keep.sum()), 1))], 1)
        pix = ph @ P.T
        zz = pix[:, 2]
        u = pix[:, 0] / zz
        v = pix[:, 1] / zz
        us.append(u)
        vs.append(v)
        zs.append(zz)
    return np.concatenate(us), np.concatenate(vs), np.concatenate(zs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default='/home/data/return/paper_exam/datasets/KITTI-Odometry/dataset')
    ap.add_argument('--out', default='data/kitti_odom2')
    ap.add_argument('--sequences', default='00,05,07')
    ap.add_argument('--num-frames', type=int, default=40)
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--sweeps', type=int, default=0,
                    help='0 = exactly frame i; n = also accumulate n neighbours')
    ap.add_argument('--subsample', type=int, default=1)
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out)
    stats = {}
    for seq in args.sequences.split(','):
        seq_dir = root / 'sequences' / seq
        calib = read_calib(seq_dir / 'calib.txt')
        Tr, P = calib['Tr'], calib['P2']
        K = P[:, :3]
        t2 = np.linalg.solve(K, P[:, 3])
        B = np.eye(4)
        B[:3, 3] = -t2
        poses = read_poses(root / 'poses' / (seq + '.txt'))
        with Image.open(seq_dir / 'image_2' / '000000.png') as im:
            W, H = im.size
        rows_out = H - CROP_TOP
        base = out / seq / seq / 'query'
        base.mkdir(parents=True, exist_ok=True)
        rows = []
        for k in range(args.num_frames):
            i = k * args.stride
            if i >= len(poses):
                break
            with Image.open(seq_dir / 'image_2' / f'{i:06d}.png') as im:
                rgb = im.convert('RGB').crop((0, CROP_TOP, W, H))
            rgb.save(base / f'{k}.color.png')
            u, v, z = accumulate(seq_dir, poses, Tr, P, i, args.sweeps, args.subsample)
            depth = np.zeros((rows_out, W), np.float64)
            ui = np.floor(u).astype(np.int64)
            vi = np.floor(v).astype(np.int64) - CROP_TOP
            ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < rows_out) & (z > 0)
            ui, vi, z = ui[ok], vi[ok], z[ok]
            order = np.argsort(-z)
            depth[vi[order], ui[order]] = z[order]
            raw = np.clip(np.round(depth * SCALE), 0, 65535).astype(np.uint16)
            Image.fromarray(raw).save(base / f'{k}.depth.png')
            dense = name2densefunc['multiscale'](depth.astype(np.float32))
            dense = np.clip(np.round(dense * SCALE), 0, 65535).astype(np.uint16)
            Image.fromarray(dense).save(base / f'{k}.dense.depth.png')
            np.savetxt(base / f'{k}_pose.txt', poses[i] @ B)
            rows.append(dict(k=k, raw=i, valid=float((depth > 0).mean()),
                             med=float(np.median(depth[depth > 0]))))
            if k % 10 == 0:
                print(seq, k, 'raw', i, 'valid %.3f' % rows[-1]['valid'], flush=True)
        stats[seq] = dict(frames=len(rows), width=W, height=rows_out,
                          fx=float(K[0, 0]), fy=float(K[1, 1]),
                          cx=float(K[0, 2]), cy=float(K[1, 2] - CROP_TOP),
                          t2=t2.tolist(),
                          valid_mean=float(np.mean([r['valid'] for r in rows])),
                          median_depth=float(np.median([r['med'] for r in rows])))
        print(seq, stats[seq], flush=True)
    (out / 'stats.json').write_text(json.dumps(stats, indent=1) + '\n')


if __name__ == '__main__':
    main()
