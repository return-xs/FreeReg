"""Generate ZoeDepth metric depth for unique 7Scenes source images (FreeReg raw source)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from config import gen_config
from tools.zoe.meta_dpt import single_dpt

def main():
    cfg = gen_config(str(ROOT / 'config/7scenes.yaml'))
    man = json.load(open(ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'))
    imgs = {}
    for p in man['pairs']:
        imgs[p['image_file']] = p['source_rgb']
    depthor = single_dpt(np.array(cfg.meta.rgb_intrinsic), cfg.zoe.zoe_type,
                         cfg.zoe.zoe_ck, cfg.zoe.config_version)
    out_root = ROOT / 'output/freereg_coarsepose/7scenes/zoe'
    for i, (rel, rgb) in enumerate(sorted(imgs.items())):
        out = out_root / rel.replace('.png', '.npy')
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.is_file():
            continue
        q = np.asarray(Image.open(rgb), dtype=np.float32) / 255.0
        d = depthor.run(q)
        np.save(out, np.asarray(d, dtype=np.float32))
        if i % 25 == 0:
            print(i, len(imgs), rel, np.asarray(d).shape, float(np.nanmin(d)), float(np.nanmax(d)), flush=True)
    print('DONE', len(imgs), flush=True)
if __name__ == '__main__': main()
