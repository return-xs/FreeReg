"""Run local SAM3 with per-frame GPT key-structure prompts; save dedup masks.

Output: output/freereg_coarsepose/sam3/<scene>/<src>/{sam3_masks.npz,sam3_meta.json}
Dedup: sort by score desc, drop area<200, drop IoU or containment >0.6 vs kept.
"""
import argparse, json, time, sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
SAM3_ROOT = ROOT / 'research/sam3/sam3-main'
SAM3_CKPT = ROOT / 'research/sam3/sam3.pt'
BPE = SAM3_ROOT / 'sam3/assets/bpe_simple_vocab_16e6.txt.gz'
PROMPT_DIR = ROOT / 'output/freereg_coarsepose/gpt_prompts'
OUT = ROOT / 'output/freereg_coarsepose/sam3'


def dedup_masks(masks, dets):
    order = sorted(range(len(dets)), key=lambda i: -float(dets[i]['score']))
    keep = []
    for i in order:
        mi = masks[i]
        if int(mi.sum()) < 200:
            continue
        dup = False
        for j in keep:
            mj = masks[j]
            inter = int((mi & mj).sum())
            union = int((mi | mj).sum())
            if inter / max(union, 1) > 0.6 or inter / max(min(int(mi.sum()), int(mj.sum())), 1) > 0.6:
                dup = True; break
        if not dup:
            keep.append(int(i))
    keep = sorted(keep)
    return [masks[i] for i in keep], [dets[i] for i in keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', default='dev24,test24')
    ap.add_argument('--conf', type=float, default=0.35)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    frames = []
    seen = set()
    for split in args.splits.split(','):
        for row in json.load(open(ROOT / f'output/freereg_arch/manifests/scannet_{split}.json'))['pairs']:
            k = (row['scene'], row['src'])
            if k in seen: continue
            seen.add(k)
            frames.append((row['scene'], row['src'], row['source_rgb']))
    if args.limit: frames = frames[:args.limit]
    # skip cached
    todo = []
    for scene, src, rgb in frames:
        out = OUT / scene / src
        if (out / 'sam3_meta.json').exists() and (out / 'sam3_masks.npz').exists():
            continue
        todo.append((scene, src, rgb))
    print('total frames', len(frames), 'todo', len(todo), flush=True)
    if not todo:
        return
    sys.path.insert(0, str(SAM3_ROOT))
    import torch, cv2
    torch.autocast('cuda', dtype=torch.bfloat16).__enter__()
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    t0 = time.time()
    model = build_sam3_image_model(checkpoint_path=str(SAM3_CKPT),
                                   bpe_path=str(BPE), device='cuda')
    print('model loaded %.2fs' % (time.time() - t0), flush=True)
    processor = Sam3Processor(model)
    processor.confidence_threshold = args.conf
    for k, (scene, src, rgb) in enumerate(todo):
        tp = PROMPT_DIR / scene / f'{src}.json'
        if not tp.exists():
            print('missing prompt', tp); continue
        pj = json.load(open(tp))
        prompts = [str(p).strip() for p in pj.get('prompts', []) if str(p).strip()]
        out = OUT / scene / src; out.mkdir(parents=True, exist_ok=True)
        img = Image.open(rgb).convert('RGB')
        t1 = time.time()
        state = processor.set_image(img)
        t_img = time.time() - t1
        all_masks = []; all_meta = []
        t2 = time.time()
        for prompt in prompts:
            try:
                res = processor.set_text_prompt(state=state, prompt=prompt)
            except Exception as e:
                print(' prompt failed', scene, src, prompt, type(e).__name__, e, flush=True)
                continue
            masks = res['masks']; boxes = res['boxes']; scores = res['scores']
            if hasattr(masks, 'detach'):
                masks = masks.detach().float().cpu().numpy()
            else:
                masks = np.asarray(masks)
            if masks.ndim == 4:
                masks = masks[:, 0]
            boxes = boxes.detach().cpu().numpy() if hasattr(boxes, 'detach') else np.asarray(boxes)
            scores = scores.detach().float().cpu().numpy() if hasattr(scores, 'detach') else np.asarray(scores)
            for i in range(len(scores)):
                m = masks[i] > 0.5
                if m.sum() == 0: continue
                all_masks.append(m)
                all_meta.append(dict(i=len(all_meta), prompt=prompt,
                                     score=float(scores[i]),
                                     bbox=[float(v) for v in boxes[i]],
                                     area=int(m.sum())))
        t_inf = time.time() - t2
        if all_masks:
            kept_masks, kept_det = dedup_masks(all_masks, all_meta)
        else:
            kept_masks, kept_det = [], []
        for _ii, _dd in enumerate(kept_det):
            _dd['i'] = int(_ii)
        np.savez_compressed(out / 'sam3_masks.npz',
                            masks=np.stack(kept_masks) if kept_masks else np.zeros((0, img.height, img.width), bool))
        json.dump(dict(rgb=rgb, scene=scene, src=src, model='sam3',
                       checkpoint=str(SAM3_CKPT), shape=[img.height, img.width, 3],
                       prompts=prompts, gpt_fallback=bool(pj.get('fallback', False)),
                       gpt_model=pj.get('model'), conf=args.conf,
                       t_image_s=round(t_img, 2), t_prompts_s=round(t_inf, 2),
                       n_raw=len(all_meta), n=len(kept_det), detections=kept_det),
                  open(out / 'sam3_meta.json', 'w'), indent=1)
        print(f'[{k+1}/{len(todo)}] {scene}/{src} prompts={len(prompts)} raw={len(all_meta)} kept={len(kept_det)} dt={t_img+t_inf:.2f}s', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
