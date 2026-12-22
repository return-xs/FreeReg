"""Frozen SAM3 raw area-balanced source weight fields (IABEF, 2026-12-21).

Runs ONLY local pretrained SAM3 inference in conda `return-unicorrn` (no
training, no GT/labels, no target semantics). For each unique source frame:
  - raw `model.forward_grounding()` outputs all 20 fixed prompts × 200 raw
    queries with NO Sam3Processor score/0.5 filter, NO NMS/top-k/area threshold;
  - raw mask logits are interpolated to the source D1-D3 coarse grid
    (ceil(H/stride), ceil(W/stride)), then sigmoid (no query filtering);
  - per query k: soft area A_k = sum_{valid coarse x} m_k(x);
    r_k(x) = c_k * m_k(x) / (A_k + eps);
  - b_area(x) = max_k r_k(x), b_noarea(x) = max_k c_k m_k(x) (max idempotent
    for exact duplicate query; no sum over duplicate queries).
Coarse grid valid mask is from source DA3 depth at ys0=arange(0,H,stride),
xs0=arange(0,W,stride) (same grid as sorted structural source fields).
Saved fields are float32; normalization/mix is done in the CPU probe with the
same frozen delta/0.5 constants. No default method change.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
SAM3_ROOT = ROOT / 'research/sam3/sam3-main'
SAM3_CKPT = ROOT / 'research/sam3/sam3.pt'
BPE = SAM3_ROOT / 'sam3/assets/bpe_simple_vocab_16e6.txt.gz'
STRIDE = 4
EPS_AREA = 1e-6
FORMULA_VERSION = 'iabef_area_v2_20261221_fullinterp_exactgrid_a_plus_eps'
PROMPTS = [
    'wall', 'floor', 'ceiling', 'table', 'chair', 'desk', 'cabinet', 'shelf',
    'sofa', 'bed', 'door', 'window', 'monitor', 'tv', 'whiteboard', 'keyboard',
    'bottle', 'box', 'lamp', 'plant',
]


@torch.inference_mode()
def _raw_query(model, processor, state, prompt, H, W, ys_idx, xs_idx, nH, nW):
    """Return (scores [Q], probs_coarse [Q,nH,nW]) with NO filtering.

    Raw mask logits are interpolated to full image size (official semantics),
    sigmoid applied once, then sampled at exact structural coarse grid points
    ys0=arange(0,H,stride), xs0=arange(0,W,stride). This avoids the half-cell
    coordinate offset of interpolating directly to the coarse grid.
    """
    text_outputs = model.backbone.forward_text([prompt], device=processor.device)
    state['backbone_out'].update(text_outputs)
    if 'geometric_prompt' not in state:
        state['geometric_prompt'] = model._get_dummy_prompt()
    raw = model.forward_grounding(
        backbone_out=state['backbone_out'],
        find_input=processor.find_stage,
        geometric_prompt=state['geometric_prompt'],
        find_target=None)
    logits = raw['pred_logits'].detach().float()
    masks = raw['pred_masks'].detach().float()
    pres = raw['presence_logit_dec'].detach().float().sigmoid()
    while logits.ndim > 2 and logits.shape[0] == 1:
        logits = logits[0]
    if logits.ndim == 2 and logits.shape[-1] == 1:
        logits = logits[:, 0]
    elif logits.ndim == 2 and logits.shape[0] == 1:
        logits = logits[0]
    scores_base = logits.reshape(-1).sigmoid()
    pflat = pres.reshape(-1)
    if pflat.numel() == 1:
        scores = scores_base * pflat[0]
    elif pflat.numel() == scores_base.numel():
        scores = scores_base * pflat
    else:
        raise RuntimeError('presence shape %s vs logits %s' % (tuple(pres.shape), tuple(logits.shape)))
    while masks.ndim > 3 and masks.shape[0] == 1:
        masks = masks[0]
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    elif masks.ndim == 4 and masks.shape[0] == 1:
        masks = masks[0]
    if masks.ndim == 2:
        masks = masks[None]
    if masks.shape[0] != scores.numel():
        raise RuntimeError('SAM3 raw mask count %s vs scores %s' % (tuple(masks.shape), tuple(scores.shape)))
    # Official semantics: interpolate raw mask logits to full image first,
    # then sigmoid; finally sample exactly at structural coarse-grid points.
    if masks.shape[-2:] != (H, W):
        masks = torch.nn.functional.interpolate(
            masks[:, None], size=(H, W), mode='bilinear', align_corners=False)[:, 0]
    probs_full = torch.sigmoid(masks)
    probs = probs_full.index_select(1, ys_idx).index_select(2, xs_idx)
    return scores, probs


def prompt_area_weight(scores, probs, valid_t, eps=EPS_AREA):
    """Exact pre-registered prompt update: A_k=sum_valid m_k; r_k=c_k*m_k/(A_k+eps)."""
    A = (probs * valid_t[None, :, :]).sum(dim=(1, 2))
    r_q = scores[:, None, None] * probs / (A[:, None, None] + float(eps))
    b_area = r_q.amax(dim=0)
    b_noarea = (scores[:, None, None] * probs).amax(dim=0)
    return b_area, b_noarea, A


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=str(ROOT / 'output/freereg_instancefield/pilot_pairs.json'))
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_instancefield/area_fields'))
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--gpu', default='0')
    args = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    sys.path.insert(0, str(SAM3_ROOT))
    torch.autocast('cuda', dtype=torch.bfloat16).__enter__()
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    pj = json.load(open(args.pairs))['pairs']
    out_root = Path(args.out)
    frames = {}
    for r in pj:
        ds = r['dataset']
        rgb_res = str(Path(r['source_rgb']).resolve())
        key = (ds, rgb_res)
        if key not in frames:
            frames[key] = r
    todo = []
    for key, r in sorted(frames.items()):
        ds, rgb_res = key
        scene = r['scene']; imgf = r['image_file']
        digest = hashlib.sha1(rgb_res.encode()).hexdigest()[:16]
        out = out_root / ds / scene / digest
        dpath_exp = ROOT / 'output/freereg_coarsepose' / ('7scenes' if ds == '7scenes' else 'scannet_2d3d') / 'da3' / imgf.replace('.png', '.npy')
        ok = False
        if (out / 'area.npz').exists() and (out / 'meta.json').exists():
            try:
                fm0 = json.load(open(out / 'meta.json'))
                d = np.load(out / 'area.npz')
                ok = (fm0.get('formula_version') == FORMULA_VERSION and
                      fm0.get('stride') == STRIDE and
                      fm0.get('eps_area') == EPS_AREA and
                      fm0.get('source_rgb_resolved') == rgb_res and
                      str(Path(fm0.get('source_da3', '')).resolve()) == str(Path(dpath_exp).resolve()) and
                      fm0.get('checkpoint') == str(SAM3_CKPT) and
                      fm0.get('prompts') == PROMPTS and
                      fm0.get('inference_mode') is True and
                      'query_areas' in d.files and 'query_scores' in d.files)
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

    t0 = time.time()
    model = build_sam3_image_model(checkpoint_path=str(SAM3_CKPT),
                                   bpe_path=str(BPE), device='cuda')
    model.eval()
    processor = Sam3Processor(model, confidence_threshold=0.5)
    t_load = time.time() - t0
    print('SAM3 loaded %.2fs prompts=%d stride=%d' % (t_load, len(PROMPTS), STRIDE), flush=True)

    for k, (key, r, out) in enumerate(todo):
        ds, rgb_res = key
        scene = r['scene']; imgf = r['image_file']
        dpath = ROOT / 'output/freereg_coarsepose' / ('7scenes' if ds == '7scenes' else 'scannet_2d3d') / 'da3' / imgf.replace('.png', '.npy')
        Ds = np.load(dpath).astype(np.float32)
        H, W = Ds.shape
        nH = (H + STRIDE - 1) // STRIDE
        nW = (W + STRIDE - 1) // STRIDE
        ys0 = np.arange(0, H, STRIDE)
        xs0 = np.arange(0, W, STRIDE)
        assert len(ys0) == nH and len(xs0) == nW
        valid_src = np.isfinite(Ds[np.ix_(ys0, xs0)]) & (Ds[np.ix_(ys0, xs0)] > 0.0)
        valid_t = torch.from_numpy(valid_src).to('cuda')
        ys_idx = torch.from_numpy(ys0.astype(np.int64)).to('cuda')
        xs_idx = torch.from_numpy(xs0.astype(np.int64)).to('cuda')
        img = Image.open(r['source_rgb']).convert('RGB')
        t1 = time.time()
        state = processor.set_image(img)
        b_area = torch.zeros((nH, nW), device='cuda', dtype=torch.float32)
        b_noarea = torch.zeros((nH, nW), device='cuda', dtype=torch.float32)
        raw_shape_meta = None
        per_prompt = []
        areas_all = []
        scores_all = []
        total_queries = 0
        for prompt in PROMPTS:
            scores, probs = _raw_query(model, processor, state, prompt, H, W, ys_idx, xs_idx, nH, nW)
            if raw_shape_meta is None:
                raw_shape_meta = dict(scores=list(scores.shape), probs=list(probs.shape))
            n = int(scores.numel())
            if n == 0:
                per_prompt.append((prompt, 0, 0.0))
                continue
            # valid coarse-source soft area per query; exact pre-registered
            # denominator A_k + EPS_AREA (no clamp branch).
            b_area_p, b_noarea_p, A = prompt_area_weight(scores, probs, valid_t)
            b_area = torch.maximum(b_area, b_area_p)
            b_noarea = torch.maximum(b_noarea, b_noarea_p)
            total_queries += n
            per_prompt.append((prompt, n, float(A.sum().item())))
            areas_all.append(A.detach().cpu().numpy().astype(np.float32))
            scores_all.append(scores.detach().cpu().numpy().astype(np.float32))
            del probs, scores, A, b_area_p, b_noarea_p
        t_infer = time.time() - t1
        out.mkdir(parents=True, exist_ok=True)
        qa = np.concatenate(areas_all) if areas_all else np.zeros(0, np.float32)
        qs = np.concatenate(scores_all) if scores_all else np.zeros(0, np.float32)
        np.savez_compressed(out / 'area.npz',
                            b_area=b_area.detach().cpu().numpy().astype(np.float32),
                            b_noarea=b_noarea.detach().cpu().numpy().astype(np.float32),
                            valid_src=valid_src.astype(np.uint8),
                            query_areas=qa, query_scores=qs)
        json.dump(dict(dataset=ds, scene=scene, image_file=imgf, source_rgb=r['source_rgb'],
                       source_rgb_resolved=rgb_res, source_da3=str(dpath),
                       shape=[int(H), int(W)], grid_shape=[int(nH), int(nW)],
                       stride=int(STRIDE), eps_area=float(EPS_AREA),
                       model='local SAM3 research/sam3/sam3.pt', model_eval=True,
                       checkpoint=str(SAM3_CKPT), prompts=PROMPTS,
                       raw_forward_grounding=True, inference_mode=True,
                       formula_version=FORMULA_VERSION,
                       coordinate_alignment='interpolate raw logits to full (H,W), sigmoid, sample exact ys0=arange(0,H,stride), xs0=arange(0,W,stride)',
                       postprocess_filter=False, raw_shape_first=raw_shape_meta,
                       raw_query_count=int(total_queries),
                       raw_query_count_note='raw query slots, NOT instance count',
                       aggregation='raw mask logits interpolate to full (H,W), sigmoid, sample exact ys0=arange(0,H,stride),xs0=arange(0,W,stride); A_k=sum_valid m_k; r_k=c_k*m_k/(A_k+eps); b_area=max_k r_k; b_noarea=max_k c_k m_k; exact duplicate query max idempotent',
                       per_prompt=per_prompt, t_load_s=round(float(t_load), 2),
                       t_infer_s=round(float(t_infer), 2),
                       note='frozen pretrained SAM3 inference; no GT; no training; no project threshold'),
                  open(out / 'meta.json', 'w'), indent=1)
        print('[%d/%d] %s/%s/%s rawq=%d infer=%.2fs b_area_max=%.4g b_noarea_max=%.4g' % (
            k + 1, len(todo), ds, scene, Path(imgf).stem, total_queries, t_infer,
            float(b_area.max().item()), float(b_noarea.max().item())), flush=True)
    print('done total %.1fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
