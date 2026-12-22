"""Frozen SAM3 soft source instance field extraction for Instance Field pilot.

Runs ONLY pretrained SAM3 inference (no training, no GT, no labels). Uses all
raw model queries with confidence_threshold=0.0 and aggregates them continuously:
  M_s(x) = max_j score_j * p_j(x)                     (soft objectness/membership)
  B_s(x) = max_j score_j * ||grad_x p_j(x)||          (soft instance boundary)
No per-detection threshold/filter is applied in this project code; fixed generic
indoor prompt vocabulary is pre-registered below. Outputs to workspace disk.
Run in conda return-unicorrn on a low-utilization GPU (select via nvidia-smi).
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import torch
import numpy as np
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
SAM3_ROOT = ROOT / 'research/sam3/sam3-main'
SAM3_CKPT = ROOT / 'research/sam3/sam3.pt'
BPE = SAM3_ROOT / 'sam3/assets/bpe_simple_vocab_16e6.txt.gz'
PROMPTS = [
    'wall', 'floor', 'ceiling', 'table', 'chair', 'desk', 'cabinet', 'shelf',
    'sofa', 'bed', 'door', 'window', 'monitor', 'tv', 'whiteboard', 'keyboard',
    'bottle', 'box', 'lamp', 'plant',
]




def accumulate_soft_fields(M, GX, GY, BMAG, scores, probs):
    """Update soft fields with one batch of raw SAM3 queries (torch).

    M = max_j score_j * p_j
    Signed boundary vector (GX,GY) = score_j * grad p_j of the SINGLE query j
    maximizing score_j * |grad p_j| at each pixel (magnitude and direction from
    same query). Permutation- and duplicate-query-invariant.
    """
    wm = (scores[:, None, None] * probs).amax(dim=0)
    M = torch.maximum(M, wm)
    dx = torch.zeros_like(probs)
    dy = torch.zeros_like(probs)
    dx[:, :, :-1] = probs[:, :, 1:] - probs[:, :, :-1]
    dy[:, :-1, :] = probs[:, 1:, :] - probs[:, :-1, :]
    vx = scores[:, None, None] * dx
    vy = scores[:, None, None] * dy
    mag = torch.sqrt(vx * vx + vy * vy + 1e-18)
    max_idx = mag.argmax(dim=0)
    max_mag = torch.gather(mag, 0, max_idx.unsqueeze(0))[0]
    gx_sel = torch.gather(vx, 0, max_idx.unsqueeze(0))[0]
    gy_sel = torch.gather(vy, 0, max_idx.unsqueeze(0))[0]
    upd = max_mag > BMAG
    GX = torch.where(upd, gx_sel, GX)
    GY = torch.where(upd, gy_sel, GY)
    BMAG = torch.maximum(BMAG, max_mag)
    return M, GX, GY, BMAG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=str(ROOT / 'output/freereg_instancefield/pilot_pairs.json'))
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_instancefield/sam3_fields'))
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--gpu', default='0')
    args = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    sys.path.insert(0, str(SAM3_ROOT))
    torch.autocast('cuda', dtype=torch.bfloat16).__enter__()
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    pj = json.load(open(args.pairs))
    rows = pj['pairs']
    # unique source frames keyed by dataset + resolved source_rgb (prevents
    # basename collisions across sequences/scenes; see review MAJOR 1)
    out_root = Path(args.out)
    frames = {}
    for r in rows:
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
        if (out / 'fields.npz').exists() and (out / 'meta.json').exists():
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
    # Processor handles image transform / backbone only; we bypass its text-prompt
    # postprocessing (which applies confidence filtering + mask>0.5) and call
    # forward_grounding directly to retain all raw query logits/presence/masks.
    processor = Sam3Processor(model, confidence_threshold=0.5)
    t_load = time.time() - t0
    print('SAM3 loaded %.2fs prompts=%d' % (t_load, len(PROMPTS)), flush=True)

    @torch.inference_mode()
    def raw_query(state, prompt):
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
        # normalize batch/query dims without filtering any query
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
        # Official output semantics: interpolate raw mask logits first, then sigmoid.
        if masks.shape[-2:] != (H, W):
            masks = torch.nn.functional.interpolate(
                masks[:, None], size=(H, W), mode='bilinear', align_corners=False)[:, 0]
        probs = torch.sigmoid(masks)
        return scores, probs, dict(logits=list(logits.shape), masks=list(raw['pred_masks'].shape),
                                   presence=list(pres.shape))

    for k, (key, r, out) in enumerate(todo):
        ds, rgb_res = key
        scene = r['scene']; imgf = r['image_file']
        rgb_path = r['source_rgb']
        dpath = ROOT / 'output/freereg_coarsepose' / ('7scenes' if ds == '7scenes' else 'scannet_2d3d') / 'da3' / imgf.replace('.png', '.npy')
        Ds = np.load(dpath).astype(np.float32)
        H, W = Ds.shape
        img = Image.open(rgb_path).convert('RGB')
        t1 = time.time()
        state = processor.set_image(img)
        # Aggregate over all raw queries/prompts continuously (no threshold).
        M = torch.zeros((H, W), device='cuda', dtype=torch.float32)
        GX = torch.zeros((H, W), device='cuda', dtype=torch.float32)
        GY = torch.zeros((H, W), device='cuda', dtype=torch.float32)
        BMAG = torch.zeros((H, W), device='cuda', dtype=torch.float32)
        det_counts = []
        total_det = 0
        total_score = 0.0
        raw_shape_meta = None
        for prompt in PROMPTS:
            scores, probs, shape_meta = raw_query(state, prompt)
            if raw_shape_meta is None:
                raw_shape_meta = shape_meta
            n = int(scores.numel())
            if n == 0:
                det_counts.append((prompt, 0, 0.0))
                continue
            M, GX, GY, BMAG = accumulate_soft_fields(M, GX, GY, BMAG, scores, probs)
            total_det += n
            total_score += float(scores.sum().item())
            det_counts.append((prompt, n, float(scores.sum().item())))
            del probs, scores
        t_infer = time.time() - t1
        out.mkdir(parents=True, exist_ok=True)
        B = torch.sqrt(GX * GX + GY * GY)
        np.savez_compressed(out / 'fields.npz',
                            M_s=M.detach().cpu().numpy().astype(np.float16),
                            B_s=B.detach().cpu().numpy().astype(np.float16),
                            Gx_s=GX.detach().cpu().numpy().astype(np.float16),
                            Gy_s=GY.detach().cpu().numpy().astype(np.float16))
        json.dump(dict(dataset=ds, scene=scene, image_file=imgf, source_rgb=rgb_path,
                       source_rgb_resolved=rgb_res, source_da3=str(dpath), shape=[int(H), int(W)],
                       model='local SAM3 research/sam3/sam3.pt', model_eval=True,
                       checkpoint=str(SAM3_CKPT), prompts=PROMPTS,
                       raw_forward_grounding=True, inference_mode=True,
                       postprocess_filter=False, raw_shape_first=raw_shape_meta,
                       aggregation='M_s=max_j(score_j*p_j); signed boundary vector (Gx_s,Gy_s)=same max-magnitude query score_j*grad p_j; B_s=sqrt(Gx^2+Gy^2); raw logits interpolated then sigmoid, no query filter',
                       raw_query_count=int(total_det),
                       raw_query_count_note='raw query slots, NOT instance count',
                       score_sum=float(total_score),
                       per_prompt=det_counts,
                       t_load_s=round(float(t_load), 2),
                       t_infer_s=round(float(t_infer), 2),
                       note='pretrained frozen SAM3 inference via forward_grounding raw outputs; no GT; no training; no project threshold'),
                  open(out / 'meta.json', 'w'), indent=1)
        print('[%d/%d] %s/%s/%s rawq=%d infer=%.2fs Mmean=%.4f Bmean=%.4f rawshape=%s' % (
            k + 1, len(todo), ds, scene, Path(imgf).stem, total_det, t_infer,
            float(M.mean().item()), float(B.mean().item()), raw_shape_meta), flush=True)
    print('done total %.1fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
