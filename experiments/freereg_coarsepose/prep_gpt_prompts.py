"""GPT vision prompt-list generation for SAM3 key-structure edges (cached per source frame).

Calls the local OpenAI-compatible endpoint from /home/data/return/paper_exam/openai.sh
(question: which key structural edges are in this image; output open-vocabulary
SAM3 text prompt JSON array). Cache: output/freereg_coarsepose/gpt_prompts/<scene>/<src>.json
"""
import os, sys, json, io, base64, time, re, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
OUT = ROOT / 'output/freereg_coarsepose/gpt_prompts'
FALLBACK = ['table', 'wall', 'whiteboard', 'chair', 'computer desk', 'monitor', 'floor', 'water bottle']
QUESTION = (
    "这张图中能分割出什么关键结构边缘？给我一个提示词表。"
    "请只输出 JSON 数组，每个元素是一个简短英文名词短语（适合作为 SAM3 开放词表分割的 text prompt），"
    "只保留在场景中形成明显结构边界/外轮廓/折棱的主要物体或结构面（如 table, wall, whiteboard, chair, computer desk, monitor, floor, water bottle 等），"
    "忽略细小纹理、电线、插座、踢脚线等稀疏点云中不可见或无结构意义的细节；不要解释，不要重复，数量 5-20 个，按结构重要性排序。"
)


def _parse_prompts(text):
    if not text:
        return []
    t = text.strip()
    m = re.search(r'\[.*\]', t, re.S)
    if m:
        t = m.group(0)
    try:
        arr = json.loads(t)
        if isinstance(arr, list):
            out = []
            for x in arr:
                if isinstance(x, str) and x.strip():
                    x = x.strip().strip('"\'')
                    if x and x not in out:
                        out.append(x)
            return out[:20]
    except Exception:
        pass
    # fallback: quoted phrases
    out = []
    for x in re.findall(r'["\']([^"\']{2,40})["\']', text):
        x = x.strip()
        if x and x not in out:
            out.append(x)
    return out[:20]


def call_one(args):
    scene, src, rgb, model, key, base = args
    out_path = OUT / scene / f'{src}.json'
    if out_path.exists():
        try:
            d = json.load(open(out_path))
            if d.get('prompts') and not d.get('fallback'):
                return scene, src, d.get('prompts'), 'cached'
        except Exception:
            pass
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(rgb).convert('RGB')
    im = img.copy(); im.thumbnail((1024, 1024))
    buf = io.BytesIO(); im.save(buf, format='JPEG', quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()
    payload = {'model': model, 'input': [{'role': 'user', 'content': [
        {'type': 'input_text', 'text': QUESTION},
        {'type': 'input_image', 'image_url': f'data:image/jpeg;base64,{b64}'}]}],
        'max_output_tokens': 500}
    last_err = None; text = None
    for attempt in range(3):
        try:
            r = requests.post(f'{base}/responses', headers={
                'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'},
                json=payload, timeout=120)
            if r.status_code != 200:
                last_err = f'status {r.status_code}: {r.text[:200]}'
                time.sleep(2 + attempt * 2); continue
            data = r.json()
            text = data.get('output_text')
            if text is None:
                parts = []
                for item in data.get('output', []):
                    for c in item.get('content', []):
                        if c.get('type') in ('output_text', 'text'):
                            parts.append(c.get('text', ''))
                text = '\n'.join(parts)
            prompts = _parse_prompts(text)
            if prompts:
                d = dict(scene=scene, src=src, rgb=rgb, model=model,
                         question=QUESTION, prompts=prompts, raw_text=text,
                         fallback=False, created_at=time.time())
                json.dump(d, open(out_path, 'w'), ensure_ascii=False, indent=1)
                return scene, src, prompts, 'ok'
            last_err = 'empty prompts'
        except Exception as e:
            last_err = f'{type(e).__name__}: {e}'
        time.sleep(2 + attempt * 2)
    # fallback only after retries; clearly marked
    # no hardcoded fallback prompt list in formal flow; record failure explicitly
    d = dict(scene=scene, src=src, rgb=rgb, model=model, prompts=[],
             fallback=True, error=str(last_err), created_at=time.time())
    json.dump(d, open(out_path, 'w'), ensure_ascii=False, indent=1)
    return scene, src, [], f'error:{last_err}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', default='dev24,test24')
    ap.add_argument('--model', default='gpt-6-astra')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    key = os.environ.get('OPENAI_API_KEY') or os.environ.get('ANTHROPIC_AUTH_TOKEN')
    base = os.environ.get('OPENAI_BASE_URL') or (os.environ.get('ANTHROPIC_BASE_URL', '').rstrip('/') + '/v1')
    if not key or not base:
        raise SystemExit('missing API key/base; source /home/data/return/paper_exam/openai.sh first')
    tasks = []
    seen = set()
    for split in args.splits.split(','):
        mp = ROOT / f'output/freereg_arch/manifests/scannet_{split}.json'
        for row in json.load(open(mp))['pairs']:
            k = (row['scene'], row['src'])
            if k in seen: continue
            seen.add(k)
            tasks.append((row['scene'], row['src'], row['source_rgb'], args.model, key, base))
    print('unique source frames:', len(tasks), 'workers', args.workers, flush=True)
    stats = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(call_one, t) for t in tasks]
        for fut in as_completed(futs):
            scene, src, prompts, status = fut.result()
            stats[status.split(':')[0]] = stats.get(status.split(':')[0], 0) + 1
            print(scene, src, status, prompts, flush=True)
    print('done', stats)


if __name__ == '__main__':
    main()
