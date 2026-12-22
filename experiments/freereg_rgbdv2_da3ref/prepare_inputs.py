"""Phase-1 (GT-free): freeze target renders from target clouds + K and verify
DA3 source-depth provenance and exact parity with the frozen R0 render cache.

Reads only the whitelist inference manifest. No GT pose/sensor depth/overlap.
Writes output/freereg_rgbdv2_da3ref/phase1_inputs.json and target_depth/*.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np
import cv2

ROOT = Path('/home/data/return/paper_exam/FreeReg')
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP))
from common import (
    OUT, TARGET_DEPTH, INPUTS_META, R0_TARGET_DEPTH, INFERENCE_MANIFEST,
    R0_BASE, DA3_META, H, W, sha256_file, write_json, to_builtin, ensure_output_path,
)
from experiments.freereg_rgbdv2.rgbdv2_common import (
    load_inference_manifest, get_K, N_EXPECTED,
)
from experiments.freereg_rgbdv2.rgbdv2_provenance import verify_da3_provenance
from experiments.freereg_coarsepose.build_target_field_variants import render_variant


def _render_target(cloud_path, K):
    C = np.load(cloud_path).astype(np.float64)
    D, valid, dist = render_variant(C, K, radius=2, fill=True, mode='rc')
    D = np.asarray(D, np.float32)
    if D.shape != (H, W) or not np.isfinite(D).all() or not (D > 0).all():
        raise ValueError(f'bad rendered target depth for {cloud_path}: shape={D.shape}')
    P = np.clip(np.asarray(D, np.float64) * 1000.0, 1, 65535).astype(np.uint16)
    return D, P, int(valid.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=str(OUT))
    ap.add_argument('--check-r0', action='store_true', default=True)
    a = ap.parse_args()
    out_dir = ensure_output_path(a.out_dir)
    tdepth = out_dir / 'target_depth'
    meta_path = out_dir / 'phase1_inputs.json'
    if out_dir == OUT.resolve():
        tdepth = TARGET_DEPTH; meta_path = INPUTS_META
    t0 = time.time()
    rows = load_inference_manifest(INFERENCE_MANIFEST)
    if len(rows) != N_EXPECTED:
        raise ValueError('inference manifest size mismatch')
    # Validate full-manifest DA3 provenance before any subsetting/smoke use.
    prov, da3_meta_sha = verify_da3_provenance(rows)
    manifest_sha = sha256_file(INFERENCE_MANIFEST)

    # Unique source images and target clouds in deterministic order.
    src = {}
    tgt = {}
    for r in rows:
        src.setdefault(r['image_file'], r)
        tgt.setdefault(r['cloud_file'], r)
    if len(src) != 82 or len(tgt) != 82:
        raise ValueError(f'expected 82 unique images/clouds, got {len(src)}/{len(tgt)}')

    target_records = {}
    rmax_npy = 0.0; rmax_png = 0
    t_render0 = time.time()
    for rel in sorted(tgt):
        r = tgt[rel]
        K = get_K(r)
        if not np.isfinite(K).all():
            raise ValueError(f'bad K for {rel}')
        cloud_sha = sha256_file(r['target_cloud'])
        D, P, nvalid = _render_target(r['target_cloud'], K)
        npy_p = tdepth / rel.replace('.npy', '.depth.npy')
        png_p = tdepth / rel.replace('.npy', '.depth16.png')
        # Strict parity against frozen R0 target cache BEFORE publishing anything.
        if a.check_r0:
            rn = R0_TARGET_DEPTH / rel.replace('.npy', '.depth.npy')
            rp = R0_TARGET_DEPTH / rel.replace('.npy', '.depth16.png')
            if not rn.is_file() or not rp.is_file():
                raise FileNotFoundError(f'missing frozen R0 target depth for parity check: {rel}')
            OD = np.load(rn); OP = cv2.imread(str(rp), cv2.IMREAD_UNCHANGED)
            if OD.shape != D.shape or OP is None or OP.shape != P.shape:
                raise ValueError(f'R0 parity shape mismatch for {rel}')
            nd = float(np.max(np.abs(D.astype(np.float64) - OD.astype(np.float64))))
            pd = int(np.max(np.abs(P.astype(np.int64) - OP.astype(np.int64))))
            rmax_npy = max(rmax_npy, nd); rmax_png = max(rmax_png, pd)
            if nd != 0.0 or pd != 0:
                raise ValueError(f'R0 target depth parity mismatch for {rel}: npy={nd} png={pd}')
        else:
            nd = None; pd = None
        npy_p.parent.mkdir(parents=True, exist_ok=True); png_p.parent.mkdir(parents=True, exist_ok=True)
        ensure_output_path(npy_p, forbid_r0=True); ensure_output_path(png_p, forbid_r0=True)
        tmp_npy = npy_p.with_name(npy_p.name + f'.tmp{os.getpid()}.npy')
        tmp_png = png_p.with_name(png_p.name + f'.tmp{os.getpid()}.png')
        np.save(tmp_npy, D)
        if not cv2.imwrite(str(tmp_png), P):
            raise RuntimeError(f'cv2.imwrite failed for {tmp_png}')
        # verify written files before atomic publish
        D2 = np.load(tmp_npy); P2 = cv2.imread(str(tmp_png), cv2.IMREAD_UNCHANGED)
        if D2.shape != (H, W) or not np.array_equal(D2, D):
            raise RuntimeError(f'npy roundtrip mismatch {tmp_npy}')
        if P2 is None or P2.shape != (H, W) or not np.array_equal(P2, P):
            raise RuntimeError(f'png roundtrip mismatch {tmp_png}')
        os.replace(tmp_npy, npy_p); os.replace(tmp_png, png_p)

        target_records[rel] = dict(
            cloud_file=rel, target_cloud=r['target_cloud'], cloud_sha256=cloud_sha,
            intrinsics=r['intrinsics'], intrinsics_sha256=sha256_file(r['intrinsics']),
            K=K.tolist(), renderer='render_variant', radius=2, fill=True, mode='rc',
            H=H, W=W, valid_splats=nvalid, npy_path=str(npy_p), npy_sha256=sha256_file(npy_p),
            png_path=str(png_p), png_sha256=sha256_file(png_p),
            r0_parity_npy_max_abs=nd, r0_parity_png_max_abs=pd)
    render_sec = time.time() - t_render0

    source_records = {}
    for rel in sorted(src):
        r = src[rel]
        da3_p = (R0_BASE / 'da3' / rel.replace('.png', '.npy')).resolve()
        pkey = str(da3_p)
        if pkey not in prov:
            raise ValueError(f'DA3 provenance missing {rel}')
        p = prov[pkey]
        if not Path(r['source_rgb']).is_file() or sha256_file(r['source_rgb']) != p['rgb_sha256']:
            raise ValueError(f'RGB hash mismatch vs DA3 provenance for {rel}')
        if not da3_p.is_file() or sha256_file(da3_p) != p['out_sha256']:
            raise ValueError(f'DA3 output hash mismatch for {rel}')
        K = get_K(r)
        if not np.allclose(K, np.asarray(p['intrinsics'], float), atol=1e-6):
            raise ValueError(f'K mismatch vs DA3 provenance for {rel}')
        source_records[rel] = dict(
            image_file=rel, source_rgb=r['source_rgb'], source_rgb_sha256=p['rgb_sha256'],
            intrinsics=r['intrinsics'], intrinsics_sha256=sha256_file(r['intrinsics']),
            K=K.tolist(), da3_path=str(da3_p), da3_sha256=p['out_sha256'],
            da3_model=p['da3_model'], da3_model_commit=p['model_commit'],
            da3_model_snapshot_path=p['model_snapshot_path'],
            da3_model_config_sha256=p['model_config_sha256'],
            da3_model_weights_sha256=p['model_weights_sha256'])

    # rows provenance for Phase-1/Eval binding (all are inference fields only)
    row_records = [dict(pair_id=r['pair_id'], scene=r['scene'], image_file=r['image_file'],
                        cloud_file=r['cloud_file']) for r in rows]
    meta = dict(
        stage='phase1_inputs', complete=True,
        manifest=str(INFERENCE_MANIFEST), manifest_sha256=manifest_sha,
        da3_meta=str(DA3_META), da3_meta_sha256=da3_meta_sha,
        n_pairs=len(rows), n_unique_images=len(source_records),
        n_unique_clouds=len(target_records),
        renderer=dict(name='render_variant', radius=2, fill=True, mode='rc', H=H, W=W,
                      npy_dtype='float32', npy_units='metres', png_dtype='uint16', png_units='mm',
                      png_formula='clip(D*1000.0,1,65535).astype(uint16)',
                      r0_parity_max_abs_npy=rmax_npy, r0_parity_max_abs_png=rmax_png),
        sources=[source_records[k] for k in sorted(source_records)],
        targets=[target_records[k] for k in sorted(target_records)],
        rows=row_records,
        wall_s=float(time.time() - t0), target_render_s=float(render_sec),
        env=dict(platform=platform.platform(), cpu_count=os.cpu_count(),
                 python=sys.version.split()[0]),
    )
    if rmax_npy != 0.0 or rmax_png != 0:
        raise ValueError(f'R0 parity not exact: npy={rmax_npy}, png={rmax_png}')
    write_json(meta_path, to_builtin(meta))
    print('DONE phase1_inputs pairs=%d images=%d clouds=%d render=%.2fs wall=%.2fs r0_parity=0 meta=%s' %
          (len(rows), len(source_records), len(target_records), render_sec, meta['wall_s'], meta_path),
          flush=True)


if __name__ == '__main__':
    main()
