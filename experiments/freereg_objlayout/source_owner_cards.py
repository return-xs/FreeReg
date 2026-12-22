"""SSCOF M0 observation audit: source-side SAM3 raw owner map per source frame.

Runs frozen pretrained SAM3 inference only (no training/GT/labels) in conda
`return-unicorrn` on a low-utilization GPU. For each unique source frame:
  - frozen SAM3 raw `model.forward_grounding()` for the pre-registered 20
    generic prompts x 200 raw queries (no Sam3Processor score/0.5 filter,
    no NMS/top-k/area threshold);
  - interpolate raw mask logits to full (H,W), sigmoid, sample exact coarse
    D1-D3 grid (ys0=arange(0,H,4), xs0=arange(0,W,4));
  - per pixel owner = argmax over raw query slots of score_j * p_j(x)
    (winner-take-all; continuous scores, no threshold; exact tie kept in
    fixed query order);
  - save owner_map (int16) and best_weight (float32) for layout-card audit.
No target RGB/semantics; target cloud is not read here. Default method unchanged.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_instancefield.sam3_area_weight import (
    _raw_query, PROMPTS, STRIDE, SAM3_CKPT, SAM3_ROOT, BPE,
)

FORMULA_VERSION = 'sscof_owner_v1_20261221_fullinterp_exactgrid_argmax'
OWNER_QUERY_SLOTS = 4000
PER_PROMPT_SLOTS = OWNER_QUERY_SLOTS // len(PROMPTS)  # 200


def _slots_exact(x, expected):
    return isinstance(x, int) and not isinstance(x, bool) and x == int(expected)


def _cache_ok(fm, arrs, rgb_res, dpath):
    """Cache-reuse contract identical to probe consumption checks."""
    gs = fm.get('grid_shape')
    pp = fm.get('per_prompt')
    pp_ok = (isinstance(pp, list) and len(pp) == len(PROMPTS) and
             all(isinstance(x, (list, tuple)) and len(x) == 2 and
                 x[0] == PROMPTS[i] and _slots_exact(x[1], PER_PROMPT_SLOTS)
                 for i, x in enumerate(pp)))
    if not all(k in arrs for k in ('owner_map', 'best_weight', 'valid_src')):
        return False
    owner = np.asarray(arrs['owner_map']); best = np.asarray(arrs['best_weight']); vraw = np.asarray(arrs['valid_src'])
    if not (isinstance(gs, list) and len(gs) == 2 and
            all(isinstance(g, int) and not isinstance(g, bool) and g > 0 for g in gs)):
        return False
    gs_t = (gs[0], gs[1])
    if owner.shape != gs_t or best.shape != gs_t or vraw.shape != gs_t:
        return False
    if not (np.issubdtype(owner.dtype, np.integer) and np.issubdtype(vraw.dtype, np.integer)):
        return False
    return bool(fm.get('formula_version') == FORMULA_VERSION and
                fm.get('stride') == STRIDE and
                _slots_exact(fm.get('raw_query_slots'), OWNER_QUERY_SLOTS) and
                _slots_exact(fm.get('expected_query_slots'), OWNER_QUERY_SLOTS) and
                pp_ok and
                fm.get('source_rgb_resolved') == rgb_res and
                str(Path(fm.get('source_da3', '')).resolve()) == str(Path(dpath).resolve()) and
                fm.get('checkpoint') == str(SAM3_CKPT) and
                fm.get('prompts') == PROMPTS and
                fm.get('inference_mode') is True and
                np.isfinite(best).all() and (best >= 0).all() and
                np.isin(vraw, (0, 1)).all() and
                int(owner.min()) >= 0 and int(owner.max()) < OWNER_QUERY_SLOTS)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=str(ROOT / 'output/freereg_instancefield/pilot_pairs.json'))
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_objlayout/source_owner'))
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--gpu', default='0')
    args = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    sys.path.insert(0, str(SAM3_ROOT))
    torch.autocast('cuda', dtype=torch.bfloat16).__enter__()
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    pj = json.load(open(args.pairs))['pairs']
    frames = {}
    for r in pj:
        key = (r['dataset'], str(Path(r['source_rgb']).resolve()))
        if key not in frames:
            frames[key] = r
    todo = []
    out_root = Path(args.out)
    for key, r in sorted(frames.items()):
        ds, rgb_res = key
        digest = hashlib.sha1(rgb_res.encode()).hexdigest()[:16]
        out = out_root / ds / r['scene'] / digest
        dpath = ROOT / 'output/freereg_coarsepose' / ('7scenes' if ds == '7scenes' else 'scannet_2d3d') / 'da3' / r['image_file'].replace('.png', '.npy')
        ok = False
        if (out / 'owner.npz').exists() and (out / 'meta.json').exists():
            try:
                fm = json.load(open(out / 'meta.json'))
                z = np.load(out / 'owner.npz')
                arrs = {k: z[k] for k in z.files}
                ok = _cache_ok(fm, arrs, rgb_res, dpath)
            except Exception:
                ok = False
        if ok:
            continue
        todo.append((key, r, out))
    if args.limit:
        todo = todo[:int(args.limit)]
    print('unique frames', len(frames), 'todo', len(todo), flush=True)
    if not todo:
        return

    torch.cuda.synchronize()
    t0 = time.time()
    model = build_sam3_image_model(checkpoint_path=str(SAM3_CKPT), bpe_path=str(BPE), device='cuda')
    model.eval()
    processor = Sam3Processor(model, confidence_threshold=0.5)
    torch.cuda.synchronize()
    t_load = time.time() - t0
    print('SAM3 loaded %.2fs' % t_load, flush=True)

    for k, (key, r, out) in enumerate(todo):
        ds, rgb_res = key
        dpath = ROOT / 'output/freereg_coarsepose' / ('7scenes' if ds == '7scenes' else 'scannet_2d3d') / 'da3' / r['image_file'].replace('.png', '.npy')
        Ds = np.load(dpath).astype(np.float32)
        H, W = Ds.shape
        nH = (H + STRIDE - 1) // STRIDE
        nW = (W + STRIDE - 1) // STRIDE
        ys0 = np.arange(0, H, STRIDE); xs0 = np.arange(0, W, STRIDE)
        valid_src = np.isfinite(Ds[np.ix_(ys0, xs0)]) & (Ds[np.ix_(ys0, xs0)] > 0.0)
        ys_idx = torch.from_numpy(ys0.astype(np.int64)).to('cuda')
        xs_idx = torch.from_numpy(xs0.astype(np.int64)).to('cuda')
        img = Image.open(r['source_rgb']).convert('RGB')
        torch.cuda.synchronize()
        t1 = time.time()
        state = processor.set_image(img)
        owner = torch.full((nH, nW), -1, device='cuda', dtype=torch.int32)
        best = torch.full((nH, nW), float('-inf'), device='cuda', dtype=torch.float32)
        qbase = 0
        per_prompt = []
        for pi, prompt in enumerate(PROMPTS):
            scores, probs = _raw_query(model, processor, state, prompt, H, W, ys_idx, xs_idx, nH, nW)
            n = int(scores.numel())
            if n != PER_PROMPT_SLOTS:
                raise RuntimeError('SAM3 prompt %r raw query slots %d != expected %d' % (prompt, n, PER_PROMPT_SLOTS))
            # winner-take-all over all raw query slots of this prompt; no threshold
            w = scores[:, None, None] * probs
            mx, idx = w.max(dim=0)
            upd = mx > best
            owner = torch.where(upd, (qbase + idx).to(torch.int32), owner)
            best = torch.maximum(best, mx)
            qbase += n
            per_prompt.append((prompt, n))
            del scores, probs, w, mx, idx, upd
        torch.cuda.synchronize()
        t_infer = time.time() - t1
        if qbase != OWNER_QUERY_SLOTS:
            raise RuntimeError('SAM3 raw query slots %d != expected %d' % (qbase, OWNER_QUERY_SLOTS))
        if not torch.isfinite(best).all():
            raise RuntimeError('nonfinite best_weight')
        omin = int(owner.min().item()); omax = int(owner.max().item())
        if omin < 0 or omax >= OWNER_QUERY_SLOTS or omax > 32767:
            raise RuntimeError('owner id out of range [0,%d]: %d..%d' % (OWNER_QUERY_SLOTS, omin, omax))
        if list(owner.shape) != [nH, nW] or list(best.shape) != [nH, nW]:
            raise RuntimeError('owner/best shape mismatch')
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / 'owner.npz',
                            owner_map=owner.detach().cpu().numpy().astype(np.int16),
                            best_weight=best.detach().cpu().numpy().astype(np.float32),
                            valid_src=valid_src.astype(np.uint8))
        json.dump(dict(dataset=ds, scene=r['scene'], image_file=r['image_file'],
                       source_rgb=r['source_rgb'], source_rgb_resolved=rgb_res,
                       source_da3=str(dpath), shape=[int(H), int(W)],
                       grid_shape=[int(nH), int(nW)], stride=int(STRIDE),
                       formula_version=FORMULA_VERSION,
                       raw_forward_grounding=True, inference_mode=True,
                       postprocess_filter=False, checkpoint=str(SAM3_CKPT),
                       prompts=PROMPTS, raw_query_slots=int(qbase),
                       expected_query_slots=int(OWNER_QUERY_SLOTS),
                       per_prompt_slots=int(PER_PROMPT_SLOTS),
                       aggregation='owner=argmax_j(score_j*p_j) on exact source coarse grid; winner-take-all, no threshold; exact tie fixed query order',
                       per_prompt=per_prompt, t_load_s=round(float(t_load), 2),
                       t_infer_s=round(float(t_infer), 2),
                       note='frozen pretrained SAM3 raw inference; no GT/training; no project threshold'),
                  open(out / 'meta.json', 'w'), indent=1)
        print('[%d/%d] %s/%s infer=%.2fs owners=%d best_max=%.4g' % (
            k + 1, len(todo), ds, r['scene'], t_infer, int(owner.max().item()) + 1,
            float(best.max().item())), flush=True)
    print('done total %.1fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
