"""Save/reload closure for the frozen UniCorrn feature entry.

Run twice in separate processes:
  python smoke_reload.py --pair '<key>' --out output/freereg_unicorrn/reload/run1.npz
  python smoke_reload.py --pair '<key>' --out output/freereg_unicorrn/reload/run2.npz \
      --compare output/freereg_unicorrn/reload/run1.npz

The second process rebuilds the model from the same checkpoint/config, re-runs
the same raw input, and compares descriptors. It does not read run1 descriptors
as input.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import random
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments' / 'freereg_unicorrn'))

from config import gen_config  # noqa: E402
from feature_only import extract_descriptors, load_model, save_bundle, sha256  # noqa: E402
from experiments.freereg_unicorrn.run_48 import STAGE, load_feat  # noqa: E402


def git_hash():
    try:
        return subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                                       text=True).strip()
    except Exception:
        return 'unknown'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--compare', default=None)
    ap.add_argument('--unicorrn-root', default='/home/data/return/paper_exam/UniCorrn')
    ap.add_argument('--ckpt', default='/home/data/return/paper_exam/UniCorrn/pretrained_models/UniCorrn_Large_Stage2.pth')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    ds, scene, q, t = args.pair.split('|')
    cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
    stage = STAGE[ds]
    s = load_feat(stage, scene, q)
    tt = load_feat(stage, scene, t)
    model, ckpt_sha = load_model(args.unicorrn_root, args.ckpt, args.device)
    desc_s, desc_t, meta = extract_descriptors(
        model, s['rgb_fn'], tt['dpt_fn'], np.asarray(cfg.meta.dpt_intrinsic, np.float32),
        tt['dpt_scale'], cfg.eval.mask.min, cfg.eval.mask.max,
        np.asarray(s['rgb_kpts_uv'], np.float32),
        np.asarray(tt['dpt_kpts_xyz'], np.float32), args.device)
    desc_s = desc_s / (np.linalg.norm(desc_s, axis=-1, keepdims=True) + 1e-8)
    desc_t = desc_t / (np.linalg.norm(desc_t, axis=-1, keepdims=True) + 1e-8)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, desc_s=desc_s.astype(np.float32), desc_t=desc_t.astype(np.float32),
             meta=json.dumps(meta))
    bundle = dict(ckpt=str(args.ckpt), ckpt_sha256=ckpt_sha, git=git_hash(),
                  config='configs/models/unicorrn_large_stage2.yml',
                  image_size=[384, 512], max_points=30000, grid_size=0.02,
                  seed=0, eval_mode=True, entry='feature_only',
                  pair=args.pair, meta=meta)
    (out.parent / 'bundle.json').write_text(json.dumps(bundle, ensure_ascii=False, indent=1))
    print('saved', out, desc_s.shape, desc_t.shape, 'ckpt', ckpt_sha[:16])

    if args.compare:
        ref = np.load(args.compare)
        for name in ('desc_s', 'desc_t'):
            a = np.asarray(ref[name], np.float32)
            b = desc_s if name == 'desc_s' else desc_t
            diff = np.abs(a - b)
            ok = bool(np.allclose(a, b, atol=1e-5, rtol=0))
            print(name, 'max_abs', float(diff.max()), 'mean_abs', float(diff.mean()),
                  'allclose_1e-5', ok)
            if not ok:
                raise SystemExit(f'reload mismatch: {name}')


if __name__ == '__main__':
    main()
