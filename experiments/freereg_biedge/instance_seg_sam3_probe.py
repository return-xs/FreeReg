"""SAM3 instance segmentation probe on pair1 RGB (training-free inference, local research/sam3)."""
import argparse, json, time, sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
SAM3_ROOT = ROOT / 'research/sam3/sam3-main'
SAM3_CKPT = ROOT / 'research/sam3/sam3.pt'
BPE = SAM3_ROOT / 'sam3/assets/bpe_simple_vocab_16e6.txt.gz'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_biedge/sam3_pair1'))
    ap.add_argument('--rgb', default=str(ROOT / 'data/scannet/scene0578_01/query/9.color.png'))
    ap.add_argument('--prompts', default='chair,bottle,monitor,tv,keyboard,mouse,table,dining table,whiteboard,desk')
    ap.add_argument('--conf', type=float, default=0.35)
    args = ap.parse_args()
    sys.path.insert(0, str(SAM3_ROOT))
    import torch
    torch.autocast('cuda', dtype=torch.bfloat16).__enter__()
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    img = Image.open(args.rgb).convert('RGB')
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = build_sam3_image_model(checkpoint_path=str(SAM3_CKPT),
                                   bpe_path=str(BPE), device='cuda')
    t_load = time.time() - t0
    processor = Sam3Processor(model)
    processor.confidence_threshold = args.conf
    t1 = time.time()
    state = processor.set_image(img)
    t_img = time.time() - t1
    prompts = [p.strip() for p in args.prompts.split(',') if p.strip()]
    all_masks = []
    all_meta = []
    t2 = time.time()
    for prompt in prompts:
        try:
            result = processor.set_text_prompt(state=state, prompt=prompt)
        except Exception as e:
            print('prompt failed', prompt, type(e).__name__, e)
            continue
        masks = result['masks']; boxes = result['boxes']; scores = result['scores']
        if hasattr(masks, 'detach'):
            masks = masks.detach().float().cpu().numpy()
        else:
            masks = np.asarray(masks)
        if masks.ndim == 4:
            masks = masks[:, 0]
        boxes = boxes.detach().cpu().numpy() if hasattr(boxes, 'detach') else np.asarray(boxes)
        scores = scores.detach().float().cpu().numpy() if hasattr(scores, 'detach') else np.asarray(scores)
        print('prompt', prompt, 'n', len(scores), 'scores', [round(float(s), 2) for s in scores])
        for i in range(len(scores)):
            m = masks[i] > 0.5
            if m.sum() == 0:
                continue
            all_masks.append(m)
            all_meta.append(dict(i=len(all_meta), prompt=prompt,
                                 score=float(scores[i]),
                                 bbox=[float(v) for v in boxes[i]],
                                 area=int(m.sum())))
    t_infer = time.time() - t2
    np.savez_compressed(out / 'sam3_masks.npz',
                        masks=np.stack(all_masks) if all_masks else np.zeros((0, img.height, img.width), bool))
    json.dump(dict(rgb=args.rgb, model='sam3', checkpoint=str(SAM3_CKPT),
                   shape=[img.height, img.width, 3], prompts=prompts,
                   conf=args.conf, t_load_s=round(t_load, 2),
                   t_image_s=round(t_img, 2), t_prompts_s=round(t_infer, 2),
                   n=len(all_meta), detections=all_meta),
              open(out / 'sam3_meta.json', 'w'), indent=1)
    print('load %.2fs image %.2fs prompts %.2fs total detections %d' % (
        t_load, t_img, t_infer, len(all_meta)))


if __name__ == '__main__':
    main()
