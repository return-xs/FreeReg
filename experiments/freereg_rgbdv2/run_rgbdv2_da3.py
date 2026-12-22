"""Run frozen DA3METRIC-LARGE source-depth precompute on RGBDScenesV2 test.

Must be executed in the DA3 Python environment (return-unicorrn). Reads the
GT-free DA3 job manifest (RGB + camera K only), converts raw depth as
z_m = focal_on_processed_grid * raw / 300, resizes back to RGB size, writes
float32 metres atomically, and persists per-output provenance (RGB/out SHA256,
K, model snapshot/weights, job manifest SHA) and stage timing. No sensor depth,
GT pose or target cloud is read.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
FROZEN_MODEL = 'depth-anything/DA3METRIC-LARGE'
PIPELINE_VERSION = 'rgbdv2_r0_20261221'


def _sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _model_identity(model_name):
    """Resolve a single local HF snapshot and hash actual config/weights files."""
    safe = model_name.replace('/', '--')
    model_dir = Path.home() / '.cache/huggingface/hub' / f'models--{safe}'
    snap_root = model_dir / 'snapshots'
    if not snap_root.is_dir():
        raise ValueError(f'missing HF snapshots dir {snap_root}')
    snaps = sorted([p for p in snap_root.iterdir() if p.is_dir()])
    ref_p = model_dir / 'refs' / 'main'
    ref = ref_p.read_text().strip() if ref_p.is_file() else None
    if ref:
        if ref not in [p.name for p in snaps]:
            raise ValueError(f'refs/main {ref} not in local snapshots')
        snapshot = snap_root / ref
    elif len(snaps) == 1:
        snapshot = snaps[0]
    else:
        raise ValueError(f'ambiguous snapshots ({len(snaps)}) and no refs/main for {model_name}')
    config_p = snapshot / 'config.json'
    weights_p = snapshot / 'model.safetensors'
    if not config_p.is_file() or not weights_p.is_file():
        raise ValueError(f'snapshot missing config/weights: {snapshot}')
    ident = dict(model=model_name, model_snapshot=snapshot.name,
                 model_snapshot_path=str(snapshot.resolve()),
                 model_config_sha256=_sha256_file(config_p),
                 model_weights_sha256=_sha256_file(weights_p),
                 da3_package_path=None, da3_git_commit=None)
    try:
        import depth_anything_3
        ident['da3_package_path'] = str(Path(depth_anything_3.__file__).resolve())
        code_root = Path(ident['da3_package_path']).resolve()
        for cand in [code_root] + list(code_root.parents):
            if (cand / '.git').exists():
                import subprocess
                r = subprocess.run(['git', '-C', str(cand), 'rev-parse', 'HEAD'],
                                   capture_output=True, text=True)
                if r.returncode == 0:
                    ident['da3_git_commit'] = r.stdout.strip()
                break
    except Exception:
        pass
    return ident, snapshot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=str(ROOT / 'output/freereg_coarsepose/rgbdv2/da3_jobs.json'))
    ap.add_argument('--model', default=FROZEN_MODEL)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out-meta', default=str(ROOT / 'output/freereg_coarsepose/rgbdv2/da3_meta.json'))
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    if args.model != FROZEN_MODEL:
        raise SystemExit(f'frozen R0 requires model {FROZEN_MODEL}, got {args.model}')
    if args.limit < 0:
        raise SystemExit('negative limit')
    import torch
    from PIL import Image
    from depth_anything_3.api import DepthAnything3
    manifest_path = Path(args.manifest)
    jobs_all = json.loads(manifest_path.read_text())
    jobs = jobs_all[:args.limit] if args.limit else jobs_all
    if not jobs:
        raise ValueError('empty DA3 job manifest')
    job_manifest_sha = _sha256_file(manifest_path)
    ident, snapshot_path = _model_identity(args.model)
    if not ident.get('model_snapshot_path') or not ident.get('model_weights_sha256'):
        raise ValueError(f'cannot resolve frozen model snapshot/weights for {args.model}: {ident}')
    wall0 = time.time()
    # load directly from the frozen absolute local snapshot (no remote revision drift)
    model = DepthAnything3.from_pretrained(str(snapshot_path)).to(args.device)
    model.eval()
    model_load_s = time.time() - wall0
    per = []
    for idx, job in enumerate(jobs):
        t0 = time.time()
        rgb = Path(job['rgb']); out = Path(job['out'])
        out.parent.mkdir(parents=True, exist_ok=True)
        K = np.asarray(job['intrinsics'], dtype=np.float32)
        if K.shape != (3, 3) or not np.isfinite(K).all():
            raise ValueError(f'bad K in DA3 job {idx}')
        rgb_sha = _sha256_file(rgb)
        with Image.open(rgb) as im:
            width, height = im.size
        pred = model.inference([str(rgb)], intrinsics=K[None])
        raw = np.asarray(pred.depth[0], dtype=np.float32)
        hp, wp = raw.shape
        fx, fy = float(K[0, 0]), float(K[1, 1])
        focal = 0.5 * (fx * wp / width + fy * hp / height)
        metric = raw * focal / 300.0
        metric = np.asarray(Image.fromarray(metric).resize((width, height), Image.BILINEAR),
                            dtype=np.float32)
        if metric.shape != (height, width) or not np.isfinite(metric).all() or not np.any(metric > 0):
            raise ValueError(f'bad DA3 depth output for {rgb}: shape={metric.shape}')
        tmp = out.with_name(out.name + f'.tmp{os.getpid()}.npy')
        np.save(tmp, metric); os.replace(tmp, out)
        out_sha = _sha256_file(out)
        rec = dict(idx=idx, rgb=str(rgb), rgb_sha256=rgb_sha, intrinsics=K.astype(float).tolist(),
                   out=str(out.resolve()), out_sha256=out_sha, shape=list(metric.shape),
                   processed=[int(hp), int(wp)], focal=float(focal), scale_formula='raw*focal/300',
                   model=args.model, model_commit=ident.get('model_snapshot'),
                   model_config_sha256=ident.get('model_config_sha256'),
                   model_weights_sha256=ident.get('model_weights_sha256'),
                   loaded_from=str(snapshot_path),
                   job_manifest_sha256=job_manifest_sha,
                   median=float(np.median(metric)), p05=float(np.percentile(metric, 5)),
                   p95=float(np.percentile(metric, 95)), sec=float(time.time() - t0))
        per.append(rec)
        print(json.dumps(rec), flush=True)
    gpu = None
    try:
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(torch.cuda.current_device())
    except Exception:
        pass
    full = bool(len(per) == len(jobs_all)) and not args.limit
    payload = dict(
        stage='da3_precompute', pipeline_version=PIPELINE_VERSION, **ident,
        model_loaded_from=str(snapshot_path), device=args.device, gpu=gpu, torch=str(torch.__version__),
        cuda_available=bool(torch.cuda.is_available()),
        manifest=str(manifest_path.resolve()), job_manifest_sha256=job_manifest_sha,
        n_jobs=len(per), n_manifest=len(jobs_all),
        subset=bool(args.limit and len(per) != len(jobs_all)),
        complete=bool(full or (args.limit > 0 and len(per) == len(jobs_all))),
        model_load_s=float(model_load_s), wall_s=float(time.time() - wall0),
        env=dict(platform=platform.platform(), cpu_count=os.cpu_count(),
                 CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
                 OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS'),
                 OPENBLAS_NUM_THREADS=os.environ.get('OPENBLAS_NUM_THREADS'),
                 MKL_NUM_THREADS=os.environ.get('MKL_NUM_THREADS')),
        jobs=per,
    )
    outp = Path(args.out_meta); outp.parent.mkdir(parents=True, exist_ok=True)
    tmpj = outp.with_name(outp.name + '.tmp')
    json.dump(payload, open(tmpj, 'w'), indent=1); os.replace(tmpj, outp)
    print('DONE DA3 n=%d wall=%.1fs meta=%s' % (len(per), payload['wall_s'], outp), flush=True)


if __name__ == '__main__':
    main()
