"""Instance segmentation probe with torchvision Mask R-CNN (COCO pretrained).

Training-free inference only; used to inspect what instance boundaries can give
for key structural edges/corners on pair1 RGB.  No GT is used.
"""
import argparse, json, time, sys
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.transforms.functional import to_tensor

ROOT = Path('/home/data/return/paper_exam/FreeReg')

COCO_NAMES = MaskRCNN_ResNet50_FPN_Weights.DEFAULT.meta['categories']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_biedge/maskrcnn_pair1'))
    ap.add_argument('--rgb', default=str(ROOT / 'data/scannet/scene0578_01/query/9.color.png'))
    ap.add_argument('--score_thr', type=float, default=0.30)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rgb = np.array(Image.open(args.rgb).convert('RGB'))
    img = to_tensor(Image.fromarray(rgb)).to(args.device)
    t0 = time.time()
    w = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn(weights=w).to(args.device).eval()
    t_load = time.time() - t0
    t1 = time.time()
    with torch.no_grad():
        pred = model([img])[0]
    t_inf = time.time() - t1
    scores = pred['scores'].detach().cpu().numpy()
    labels = pred['labels'].detach().cpu().numpy()
    boxes = pred['boxes'].detach().cpu().numpy()
    masks = pred['masks'].detach().cpu().numpy()[:, 0]
    keep = scores >= args.score_thr
    scores, labels, boxes, masks = scores[keep], labels[keep], boxes[keep], masks[keep]
    order = np.argsort(-scores)
    scores, labels, boxes, masks = scores[order], labels[order], boxes[order], masks[order]
    # NMS/dedup similar masks (IoU > 0.85)
    kept = []
    for i in range(len(scores)):
        m = masks[i] > 0.5
        if m.sum() == 0:
            continue
        dup = False
        for j in kept:
            mj = masks[j] > 0.5
            inter = np.logical_and(m, mj).sum(); union = m.sum() + mj.sum() - inter
            if inter / max(union, 1) > 0.85:
                dup = True; break
        if not dup:
            kept.append(i)
    masks = masks[kept]; scores = scores[kept]; labels = labels[kept]; boxes = boxes[kept]
    masks_bool = masks > 0.5
    meta = []
    for i in range(len(scores)):
        cls = COCO_NAMES[int(labels[i])]
        meta.append(dict(i=i, label=int(labels[i]), name=cls,
                         score=float(scores[i]), area=int(masks_bool[i].sum()),
                         bbox=[float(v) for v in boxes[i]]))
    np.savez_compressed(out / 'maskrcnn_masks.npz', masks=masks_bool)
    json.dump(dict(rgb=args.rgb, shape=list(rgb.shape), model='maskrcnn_resnet50_fpn_coco',
                   t_load_s=round(t_load, 2), t_inf_s=round(t_inf, 2),
                   n=len(meta), detections=meta), open(out / 'maskrcnn_meta.json', 'w'), indent=1)
    print('load %.2fs infer %.2fs detections %d' % (t_load, t_inf, len(meta)))
    for m in meta[:40]:
        print('%2d %-14s score=%.2f area=%6d bbox=[%.0f,%.0f,%.0f,%.0f]' % (
            m['i'], m['name'], m['score'], m['area'], *m['bbox']))


if __name__ == '__main__':
    main()
