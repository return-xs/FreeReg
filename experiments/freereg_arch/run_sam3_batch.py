"""Run SAM3 text-prompt instance masks for every source frame in manifests.

Meant to run in conda env return-unicorrn (torch 2.7).  Fixed prompt list
matches the pair1 GPT key-edge list; inference only, no GT, no training.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
SAM3_ROOT = ROOT / 'research/sam3/sam3-main'
SAM3_CKPT = ROOT / 'research/sam3/sam3.pt'
BPE = SAM3_ROOT / 'sam3/assets/bpe_simple_vocab_16e6.txt.gz'
PROMPTS = ['table', 'wall', 'whiteboard', 'chair', 'computer desk',
           'monitor', 'floor', 'water bottle']
OUT = ROOT / 'output/freereg_arch/source_masks'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', action='append', required=True)
    ap.add_argument('--conf', type=float, default=0.35)
    args = ap.parse_args()
    items = []
    seen = set()
    for mp in args.manifest:
        for r in json.load(open(mp))['pairs']:
            key = (r['scene'], r['src'])
            if key not in seen:
                seen.add(key)
                items.append(r)
    print('unique source images', len(items), flush=True)
    sys.path.insert(0, str(SAM3_ROOT))
    import torch
    torch.autocast('cuda', dtype=torch.bfloat16).__enter__()
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    t0 = time.time()
    model = build_sam3_image_model(checkpoint_path=str(SAM3_CKPT),
                                   bpe_path=str(BPE), device='cuda')
    print('model loaded %.2fs' % (time.time() - t0), flush=True)
    processor = Sam3Processor(model)
    processor.confidence_threshold = args.conf
    for n, r in enumerate(items):
        outd = OUT / r['scene'] / r['src']
        outd.mkdir(parents=True, exist_ok=True)
        mp = outd / 'sam3_meta.json'
        if mp.exists() and (outd / 'sam3_masks.npz').exists():
            print('skip', r['scene'], r['src'], flush=True)
            continue
        img = Image.open(r['source_rgb']).convert('RGB')
        t1 = time.time()
        state = processor.set_image(img)
        masks_all, dets = [], []
        for prompt in PROMPTS:
            try:
                res = processor.set_text_prompt(state=state, prompt=prompt)
            except Exception as e:
                print('prompt fail', prompt, type(e).__name__, e, flush=True)
                continue
            ms = res['masks']; bx = res['boxes']; sc = res['scores']
            if hasattr(ms, 'detach'):
                ms = ms.detach().float().cpu().numpy()
            else:
                ms = np.asarray(ms)
            if ms.ndim == 4:
                ms = ms[:, 0]
            bx = bx.detach().cpu().numpy() if hasattr(bx, 'detach') else np.asarray(bx)
            sc = sc.detach().float().cpu().numpy() if hasattr(sc, 'detach') else np.asarray(sc)
            for i in range(len(sc)):
                m = ms[i] > 0.5
                if not m.any():
                    continue
                masks_all.append(m)
                dets.append(dict(i=len(dets), prompt=prompt, score=float(sc[i]),
                                 bbox=[float(v) for v in bx[i]], area=int(m.sum())))
        arr = np.stack(masks_all) if masks_all else np.zeros(
            (0, img.height, img.width), bool)
        np.savez_compressed(outd / 'sam3_masks.npz', masks=arr)
        json.dump(dict(rgb=r['source_rgb'], model='sam3', checkpoint=str(SAM3_CKPT),
                       shape=[img.height, img.width, 3], prompts=PROMPTS,
                       conf=args.conf, t_image_s=round(time.time() - t1, 2),
                       n=len(dets), detections=dets),
                  open(mp, 'w'), indent=1)
        print('done', n + 1, r['scene'], r['src'], 'dets', len(dets),
              '%.2fs' % (time.time() - t1), flush=True)


if __name__ == '__main__':
    main()
