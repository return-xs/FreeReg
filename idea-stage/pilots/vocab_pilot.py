"""Vocab pilot: how much does the SAM 3 text vocabulary matter?

Runs each hard pair with
  (a) the current per-scene fixed vocabulary (4-6 words),
  (b) a broad generic indoor vocabulary (~50 words),
and reports the number of object instances, their union pixel coverage, and the
classes that only the broad list finds.

This measures the recall side of stage 1 without any GT: if the fixed list
misses large parts of the scene, an LLM/large-vocabulary prompt is justified.
"""
import json
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, 'idea-stage/pilots')
import viz_steps as V  # noqa: E402

FIXED = {
    'mit_76_studyroom': ['trash can', 'plastic bag', 'door', 'whiteboard',
                         'wall', 'floor'],
    'hotel_umd': ['towel', 'ceiling light', 'door', 'wall', 'floor'],
    'brown_cogsci_1': ['chair', 'table', 'wall', 'floor'],
    'brown_cs_2': ['table', 'monitor', 'chair', 'door', 'wall', 'floor'],
    'scene0457_01': ['bed', 'cabinet', 'dresser', 'nightstand', 'wall',
                     'floor'],
}
BROAD = [
    'table', 'chair', 'sofa', 'bed', 'cabinet', 'dresser', 'nightstand',
    'shelf', 'bookshelf', 'desk', 'monitor', 'television', 'laptop', 'lamp',
    'ceiling light', 'door', 'window', 'curtain', 'rug', 'carpet', 'pillow',
    'blanket', 'towel', 'trash can', 'box', 'bag', 'plant', 'picture',
    'mirror', 'sink', 'refrigerator', 'oven', 'counter', 'whiteboard',
    'radiator', 'fan', 'clock', 'speaker', 'keyboard', 'backpack', 'bottle',
    'cup', 'wall', 'floor',
]

LLM = {
 "sun3d_gen_mit_76_studyroom_color_295": ["trash can","plastic bag","whiteboard","door","wall","floor","door frame","baseboard","wall corner","whiteboard frame","door handle","light switch","electrical outlet","ceiling"],
 "sun3d_gen_hotel_umd_color_435": ["towel","towel rack","wall","ceiling","ceiling light","floor","door","door frame","light fixture","baseboard","wall corner","ceiling corner","door handle","light switch"],
 "sun3d_gen_brown_cogsci_1_color_264": ["chair","chair back","table","tabletop","table leg","wall","floor","baseboard","wall corner","chair leg","armrest","door","door frame","electrical outlet"],
 "sun3d_gen_brown_cs_2_color_395": ["table","monitor","chair","chair back","wall","floor","door","tabletop","monitor stand","table leg","wall corner","baseboard","door frame","electrical outlet"],
 "sun3d_gen_hotel_umd_color_409": ["wall","floor","door","door frame","wall corner","baseboard","door handle","ceiling","ceiling corner","light switch","electrical outlet","threshold","door hinge"],
 "scannet_gen_scene0457_01_color_023": ["bed","wall","floor","cabinet","nightstand","mattress","bed frame","bed corner","wall corner","baseboard","cabinet door","cabinet handle","electrical outlet","ceiling"],
 "scannet_gen_scene0457_01_color_022": ["cabinet","bed","wall","floor","nightstand","cabinet door","cabinet handle","mattress","bed frame","wall corner","baseboard","cabinet corner","electrical outlet","ceiling"],
}

STRUCT = {'wall', 'floor', 'ceiling', 'whiteboard', 'window', 'curtain'}


def coverage(inst, H, W):
    m = np.zeros((H, W), bool)
    for it in inst:
        if it['cls'] in STRUCT:
            continue
        m |= it['mask']
    return float(m.sum()) / (H * W)


def run(proc, img, vocab):
    inst = V.sam3_instances(proc, img, vocab)
    return inst


def main():
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    proc = V.build_model()
    rows = []
    for p in pairs:
        img, K, cloud, T = V.load_pair(p)
        H, W = img.shape[:2]
        tag = f"{p['ds']}_{p['scene']}_{p['image'].replace('.png', '')}"
        fx = run(proc, img, FIXED.get(p['scene'], ['object', 'wall', 'floor']))
        br = run(proc, img, BROAD)
        lm = run(proc, img, LLM.get(tag, BROAD))
        uni_vocab = sorted(set(FIXED.get(p['scene'], []) + BROAD +
                               LLM.get(tag, [])))
        un = run(proc, img, uni_vocab)
        fx_cls = {it['cls'] for it in fx}
        br_obj = [it for it in br if it['cls'] not in STRUCT]
        new = sorted({it['cls'] for it in br_obj} - fx_cls)
        rows.append(dict(tag=tag,
                         fixed=dict(n=len(fx), cov=coverage(fx, H, W),
                                    classes=sorted(fx_cls)),
                         broad=dict(n=len(br), cov=coverage(br, H, W),
                                    obj=len(br_obj),
                                    classes=sorted({i['cls'] for i in br_obj})),
                         new_classes=new,
                         llm=dict(n=len(lm), cov=coverage(lm, H, W),
                                  obj=sum(1 for i in lm if i['cls'] not in STRUCT),
                                  classes=sorted({i['cls'] for i in lm
                                                  if i['cls'] not in STRUCT})),
                         llm_new=sorted({i['cls'] for i in lm
                                         if i['cls'] not in STRUCT} - fx_cls),
                         union=dict(n=len(un), cov=coverage(un, H, W),
                                    obj=sum(1 for i in un if i['cls'] not in STRUCT)),
                         union_vocab=len(uni_vocab)))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open('idea-stage/pilots/vocab_pilot.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
