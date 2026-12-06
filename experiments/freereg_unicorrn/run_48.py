"""Extract frozen UniCorrn 256-d descriptors for the frozen 48-pair set.

Run in the Py3.11 ``return-unicorrn`` environment (UniCorrn deps). Cached FreeReg
features are read only for paths, keypoints, target depth and GT; the UniCorrn
forward never reads GT.

Output: output/freereg_unicorrn/desc/<ds>/<scene>__<q>__<t>.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments' / 'freereg_unicorrn'))

from config import gen_config  # noqa: E402
from feature_only import extract_descriptors, load_model, save_bundle  # noqa: E402

STAGE = {
    '3dmatch': ROOT / 'output/freereg_da3/strict-full-3dmatch',
    'scannet': ROOT / 'output/freereg_da3/strict-full-scannet',
    'kitti': ROOT / 'output/freereg_da3/strict-full-kitti',
}


def load_feat(stage, scene, frame):
    return torch.load(stage / scene / 'feat' / f'{frame}.feat.pth',
                      map_location='cpu', weights_only=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=str(ROOT / 'experiments' / 'freereg_unicorrn/pairs_48_screened.json'))
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_unicorrn/desc'))
    ap.add_argument('--unicorrn-root', default='/home/data/return/paper_exam/UniCorrn')
    ap.add_argument('--ckpt', default='/home/data/return/paper_exam/UniCorrn/pretrained_models/UniCorrn_Large_Stage2.pth')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--limit', type=int, default=-1)
    args = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    pairs = json.loads(Path(args.pairs).read_text())
    if args.limit > 0:
        pairs = pairs[:args.limit]
    model, ckpt_sha = load_model(args.unicorrn_root, args.ckpt, args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_bundle(out, model, ckpt_sha, extra=dict(pairs=args.pairs))
    def _sha(p):
        h = hashlib.sha256()
        with open(p, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
        return h.hexdigest()
    try:
        git = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:
        git = 'unknown'
    (out / 'run_meta.json').write_text(json.dumps(dict(
        ckpt_sha256=ckpt_sha, git=git,
        config_sha256=_sha(ROOT / 'config' / '3dmatch.yaml'),
        pairs_sha256=_sha(args.pairs), max_points=30000, grid_size=0.02,
        image_size=[384, 512], seed=0, entry='feature_only'), indent=1))

    for i, rec in enumerate(pairs):
        ds, scene, q, t = rec['key'].split('|')
        stage = STAGE[ds]
        s = load_feat(stage, scene, q)
        tt = load_feat(stage, scene, t)
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        K = np.asarray(cfg.meta.dpt_intrinsic, dtype=np.float32)
        src_uv = np.asarray(s['rgb_kpts_uv'], dtype=np.float32)
        tgt_xyz = np.asarray(tt['dpt_kpts_xyz'], dtype=np.float32)
        tgt_uv = np.asarray(tt['dpt_kpts_uv'], dtype=np.float32)
        desc_s, desc_t, meta = extract_descriptors(
            model, s['rgb_fn'], tt['dpt_fn'], K, tt['dpt_scale'],
            cfg.eval.mask.min, cfg.eval.mask.max, src_uv, tgt_xyz, args.device)
        dst = out / ds / f'{scene}__{q}__{t}.npz'
        dst.parent.mkdir(parents=True, exist_ok=True)
        desc_s = desc_s / (np.linalg.norm(desc_s, axis=-1, keepdims=True) + 1e-8)
        desc_t = desc_t / (np.linalg.norm(desc_t, axis=-1, keepdims=True) + 1e-8)
        np.savez(dst,
                 desc_s=desc_s.astype(np.float32), desc_t=desc_t.astype(np.float32),
                 src_uv=src_uv, tgt_uv=tgt_uv, tgt_xyz=tgt_xyz,
                 key=rec['key'], meta=json.dumps(meta))
        print(f'[{i+1}/{len(pairs)}] {rec["key"]} '
              f'src{desc_s.shape} tgt{desc_t.shape} -> {dst}', flush=True)


if __name__ == '__main__':
    main()
