"""Ask a vision LLM for a SAM3 prompt list for pair1 RGB.

Uses the same OpenAI Responses API style as /home/data/return/paper_exam/llm.py;
credentials/base URL come from sourcing /home/data/return/paper_exam/openai.sh
(OPENAI_API_KEY <- ANTHROPIC_AUTH_TOKEN, OPENAI_BASE_URL <- ANTHROPIC_BASE_URL/v1).
"""
import base64, io, json, os, sys
from pathlib import Path
import requests
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
IMG = ROOT / 'data/scannet/scene0578_01/query/9.color.png'
OUT = ROOT / 'output/freereg_biedge/gpt_prompt_list'
OUT.mkdir(parents=True, exist_ok=True)

def main():
    key = os.environ.get('OPENAI_API_KEY') or os.environ.get('ANTHROPIC_AUTH_TOKEN')
    base = os.environ.get('OPENAI_BASE_URL') or (os.environ.get('ANTHROPIC_BASE_URL','').rstrip('/') + '/v1')
    model = sys.argv[1] if len(sys.argv) > 1 else 'gpt-5.2'
    mode = sys.argv[2] if len(sys.argv) > 2 else 'objects'
    if not key or not base:
        raise SystemExit('missing API key/base URL; source /home/data/return/paper_exam/openai.sh first')
    im = Image.open(IMG).convert('RGB')
    # resize for API transport (keep aspect); vision model still sees the room
    im_small = im.copy(); im_small.thumbnail((1280, 1280))
    buf = io.BytesIO(); im_small.save(buf, format='JPEG', quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode()
    if mode == 'edges':
        question = ("这张图中能分割出什么关键结构边缘？给我一个提示词表。"
                    "请只输出 JSON 数组，每个元素是一个简短英文名词短语（适合作为 SAM3 开放词表分割的 text prompt），"
                    "只保留在场景中形成明显结构边界/外轮廓/折棱的主要物体或结构面（如 table, chair, bottle, monitor, whiteboard, desk 等），"
                    "忽略细小纹理、电线、插座、踢脚线等稀疏点云中不可见或无结构意义的细节；不要解释，不要重复，数量 5-20 个，按结构重要性排序。")
    else:
        question = ("这张图中能分割出什么？给我一个提示词表。"
                    "请只输出 JSON 数组，每个元素是一个简短英文名词短语（适合作为 SAM3 开放词表分割的 text prompt），"
                    "覆盖图中所有可见的物体、家具、设备、人物没有则忽略，以及明显的可分割部件（如 keyboard, mouse, bottle, chair, monitor, desk, table, whiteboard 等）。"
                    "不要解释，不要重复，数量 15-35 个，按场景中显著性从高到低排序。")
    payload = {
        'model': model,
        'input': [{'role': 'user', 'content': [
            {'type': 'input_text', 'text': question},
            {'type': 'input_image', 'image_url': f'data:image/jpeg;base64,{b64}'},
        ]}],
        'max_output_tokens': 800,
    }
    r = requests.post(f'{base}/responses', headers={
        'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'},
        json=payload, timeout=180)
    print('status', r.status_code, flush=True)
    data = r.json()
    json.dump(data, open(OUT / f'response_{model}_{mode}.json', 'w'), ensure_ascii=False, indent=1)
    text = data.get('output_text')
    if text is None:
        # Responses API raw output fallback
        parts = []
        for item in data.get('output', []):
            for c in item.get('content', []):
                if c.get('type') in ('output_text', 'text'):
                    parts.append(c.get('text', ''))
        text = '\n'.join(parts)
    print('TEXT:\n', text, flush=True)
    (OUT / f'response_{model}_{mode}.txt').write_text(text or '', encoding='utf-8')

if __name__ == '__main__':
    main()
