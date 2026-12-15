"""Normalise the LLM instance lists to English noun phrases, then score them.

Why: the prompt is Chinese, so both models often answer in Chinese
(DeepSeek: '门/地毯/墙壁'; GPT: '蓝色垃圾桶'), and SAM 3's text encoder fires
on English. Comparing raw lists would measure the answer language, not the
content. Here we
  1. recover labels from a non-JSON draft when the model ignored the format,
  2. translate every non-English label to an English noun phrase with the same
     model (JSON only),
  3. feed the English list to SAM 3 and measure non-structural coverage.
"""
import json
import re
import sys

import numpy as np

sys.path.insert(0, 'idea-stage/pilots')
import viz_steps as V  # noqa: E402
import llm_vocab_compare as L  # noqa: E402

STRUCT = L.STRUCT


def extract_labels(raw):
    out = []
    for pat in (r'"label"\s*:\s*"([^"]+)"', r'"category"\s*:\s*"([^"]+)"',
                r'"类别"\s*:\s*"([^"]+)"', r'"name"\s*:\s*"([^"]+)"'):
        out += re.findall(pat, raw)
    return list(dict.fromkeys(out))


def to_english(model, items):
    if not items:
        return []
    if all(all(ord(ch) < 128 for ch in x) for x in items):
        return items
    prompt = ('把这些名词短语翻译成英文、保持名词短语形式，只输出 JSON，'
              '格式 {"instances": [...]}，不要解释：\n' + json.dumps(items,
                                                              ensure_ascii=False))
    txt, err = L.ask_text(model, prompt)
    if not txt:
        return items
    got = L.parse_instances(txt)
    return got or items


def coverage(inst, H, W):
    m = np.zeros((H, W), bool)
    for it in inst:
        if it['cls'] in STRUCT:
            continue
        m |= it['mask']
    return float(m.sum()) / (H * W)


def main():
    d = json.load(open('idea-stage/pilots/vocab_llm_image.json'))
    proc = V.build_model()
    pairs = {f"{p['ds']}_{p['scene']}_{p['image'].replace('.png', '')}": p
             for p in json.load(open('idea-stage/pilots/hard7_pairs.json'))}
    rows = []
    for r in d:
        tag = r['tag']
        img, K, cloud, T = V.load_pair(pairs[tag])
        H, W = img.shape[:2]
        out = dict(tag=tag)
        for model in L.MODELS:
            info = r[model]
            insts = info.get('instances') or extract_labels(info.get('raw', ''))
            insts = [x.strip().lower() for x in insts if x.strip()]
            insts = list(dict.fromkeys(insts))
            insts_en = to_english(model, insts)
            n_masks, cov = 0, 0.0
            if insts_en:
                seg = V.sam3_instances(proc, img, insts_en)
                n_masks, cov = len(seg), coverage(seg, H, W)
            out[model] = dict(instances_orig=insts, instances_en=insts_en,
                              n_masks=n_masks, coverage=cov)
            print(tag, model, len(insts), '->', len(insts_en), 'en; masks',
                  n_masks, 'cov', round(cov, 3), flush=True)
        uni = list(dict.fromkeys(
            out['deepseek-v4.1-flash']['instances_en'] +
            out['gpt-5.6-luna']['instances_en']))
        if uni:
            seg = V.sam3_instances(proc, img, uni)
            out['union'] = dict(instances_en=uni, n_masks=len(seg),
                                coverage=coverage(seg, H, W))
            print(tag, 'union', len(uni), 'masks', len(seg), 'cov',
                  round(out['union']['coverage'], 3), flush=True)
        rows.append(out)
    json.dump(rows, open('idea-stage/pilots/vocab_llm_image_en.json', 'w'),
              indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
