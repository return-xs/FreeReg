"""Run SAM 3 once per pair and save instance masks for the edge pipeline."""
import json, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, 'idea-stage/pilots')
import viz_steps as V

ROOT = '/home/data/return/paper_exam/datasets'
OUT = 'idea-stage/pilots/e5v2/masks'
VOCAB = {
    'mit_76_studyroom': ['trash can', 'plastic bag', 'door', 'whiteboard', 'wall', 'floor'],
    'hotel_umd': ['towel', 'ceiling light', 'door', 'wall', 'floor'],
    'brown_cogsci_1': ['chair', 'table', 'wall', 'floor'],
    'brown_cs_2': ['table', 'monitor', 'chair', 'door', 'wall', 'floor'],
    'scene0457_01': ['bed', 'cabinet', 'dresser', 'nightstand', 'wall', 'floor'],
}

def main():
    os.makedirs(OUT, exist_ok=True)
    proc = V.build_model()
    for pi, p in enumerate(json.load(open('idea-stage/pilots/hard7_pairs.json'))):
        base = f'{ROOT}/{p["ds"]}/data/{p["scene"]}'
        img = np.array(Image.open(f'{base}/{p["image"]}').convert('RGB'))
        inst = V.sam3_instances(proc, img, VOCAB.get(p['scene'], ['object', 'wall', 'floor']))
        masks = np.stack([it['mask'] for it in inst]) if inst else np.zeros((0, *img.shape[:2]), bool)
        np.savez_compressed(f'{OUT}/{pi}.npz', masks=masks,
                            classes=np.array([it['cls'] for it in inst]))
        print(pi, p['scene'], len(inst), [it['cls'] for it in inst], flush=True)

if __name__ == '__main__':
    main()
