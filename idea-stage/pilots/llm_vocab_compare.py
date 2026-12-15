"""Compare image-grounded instance vocabularies from DeepSeek and GPT.

Same prompt for both models, same image (the actual RGB frame, not the scene
name):

  "你是一个计算机视觉专家，现在你需要识别图像中有哪些实例，并返回一个json。
   格式为 {instances: []}"

Then each returned list is fed to SAM 3 as text prompts, and we measure
non-structural pixel coverage, so the comparison is not just wording but what
the downstream segmenter can actually fire on.

Outputs `idea-stage/pilots/vocab_llm_image.json` and a summary table.
"""
import base64
import io
import json
import re
import sys
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

sys.path.insert(0, 'idea-stage/pilots')
import viz_steps as V  # noqa: E402

URL = 'http://10.86.178.45:9090/v1/messages'
KEY = ('sk-7d9e06134357cd2cdc9a28d6147b7ec48487625e06b5a7a1c7911796c8eff7cf')
PROMPT = ('你是一个计算机视觉专家，现在你需要识别图像中有哪些实例，并返回一个json。'
          '格式为 {instances: []}')
MODELS = ['deepseek-v4.1-flash', 'gpt-5.6-luna']
STRUCT = {'wall', 'floor', 'ceiling', 'whiteboard', 'window', 'curtain'}


def ask(model, img):
    im = Image.fromarray(img).convert('RGB')
    im.thumbnail((1000, 1000))
    buf = io.BytesIO()
    im.save(buf, format='JPEG', quality=90)
    b = base64.b64encode(buf.getvalue()).decode()
    body = {'model': model, 'max_tokens': 1200, 'messages': [{
        'role': 'user',
        'content': [{'type': 'image',
                     'source': {'type': 'base64', 'media_type': 'image/jpeg',
                                'data': b}},
                    {'type': 'text', 'text': PROMPT}]}]}
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(),
        headers={'x-api-key': KEY, 'anthropic-version': '2023-06-01',
                 'content-type': 'application/json'})
    try:
        r = urllib.request.urlopen(req, timeout=120)
        d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return None, 'HTTP %s %s' % (e.code, e.read().decode()[:200])
    texts = [c.get('text', '') for c in d.get('content', [])
             if c.get('type') == 'text']
    txt = '\n'.join(t for t in texts if t).strip()
    if not txt:
        return None, 'no text block'
    return txt, None


def ask_text(model, prompt, max_tokens=800):
    body = {'model': model, 'max_tokens': max_tokens,
            'messages': [{'role': 'user', 'content': prompt}]}
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(),
        headers={'x-api-key': KEY, 'anthropic-version': '2023-06-01',
                 'content-type': 'application/json'})
    try:
        r = urllib.request.urlopen(req, timeout=120)
        d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return None, 'HTTP %s' % e.code
    texts = [c.get('text', '') for c in d.get('content', [])
             if c.get('type') == 'text']
    return '\n'.join(t for t in texts if t).strip(), None


def parse_instances(txt):
    t = txt
    t = re.sub(r'```(?:json)?', '', t)
    m = re.search(r'\{[^{}]*"instances"\s*:\s*\[[^\]]*\][^{}]*\}', t, re.S)
    if not m:
        m = re.search(r'\{.*\}', t, re.S)
    if not m:
        return []
    try:
        d = json.loads(m.group(0))
    except Exception:
        return []
    out = d.get('instances', [])
    res = []
    for x in out:
        if isinstance(x, str):
            res.append(x.strip().lower())
        elif isinstance(x, dict):
            for k in ('name', 'label', 'class', 'instance', 'type'):
                if k in x and isinstance(x[k], str):
                    res.append(x[k].strip().lower())
                    break
    return [r for r in res if r]


def coverage(inst, H, W):
    m = np.zeros((H, W), bool)
    for it in inst:
        if it['cls'] in STRUCT:
            continue
        m |= it['mask']
    return float(m.sum()) / (H * W)


def main():
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    proc = V.build_model()
    rows = []
    for p in pairs:
        img, K, cloud, T = V.load_pair(p)
        H, W = img.shape[:2]
        tag = f"{p['ds']}_{p['scene']}_{p['image'].replace('.png', '')}"
        row = dict(tag=tag)
        for model in MODELS:
            txt, err = ask(model, img)
            insts = parse_instances(txt) if txt else []
            row[model] = dict(raw=(txt or '')[:1500], err=err,
                              instances=insts)
            if insts:
                seg = V.sam3_instances(proc, img, insts)
                row[model]['n_masks'] = len(seg)
                row[model]['coverage'] = coverage(seg, H, W)
            else:
                row[model]['n_masks'] = 0
                row[model]['coverage'] = 0.0
            print(tag, model, 'n_inst', len(insts), 'masks',
                  row[model]['n_masks'], 'cov',
                  round(row[model]['coverage'], 3), flush=True)
        rows.append(row)
    json.dump(rows, open('idea-stage/pilots/vocab_llm_image.json', 'w'),
              indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
