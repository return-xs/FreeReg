"""SNAP text-prompted segmentation on target dense depth point cloud (training-free).

Uses GPT key-structure-edge prompts + open-vocab scene terms via CLIP ViT-B/32
text encoder (open_clip, local weights) to label SNAP mask text tokens.
"""
import sys, time, types, importlib, json, argparse
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
SNAP_DIR = Path('/home/data/return/paper_exam/SNAP')
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(SNAP_DIR)); sys.path.insert(0, str(ROOT))
pkg = types.ModuleType('snapds'); pkg.__path__ = [str(SNAP_DIR / 'datasets')]
sys.modules['snapds'] = pkg
DemoDatset = importlib.import_module('snapds.demo').DemoDatset
from src.snap import SNAP as SnapModel
from experiments.freereg_biedge.baseline_fixes import load_camera_intrinsics
from experiments.freereg_edgecorner import e0c_edge_corner_2x2 as M

def all_to_device(obj, device):
    if isinstance(obj, torch.Tensor): return obj.to(device)
    if isinstance(obj, dict): return {k: all_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list): return [all_to_device(v, device) for v in obj]
    return obj

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--depth', default='dense', choices=['raw', 'dense'])
    ap.add_argument('--grid_size', type=float, default=0.02)
    ap.add_argument('--n_prompts', type=int, default=0)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_biedge/snap_text_pair1'))
    ap.add_argument('--vocab_file', default=str(ROOT / 'output/freereg_biedge/gpt_prompt_list/response_gpt-6-astra_edges.txt'))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    gpt_key = json.loads(Path(args.vocab_file).read_text().strip())
    # combine GPT key-edge vocabulary + open-vocab scene terms (same scene registration)
    open_vocab = ['table', 'chair', 'bottle', 'water bottle', 'monitor', 'computer monitor', 'tv',
                  'whiteboard', 'computer desk', 'desk', 'floor', 'wall', 'keyboard', 'mouse',
                  'ceiling', 'window', 'door', 'cabinet', 'shelf', 'laptop', 'paper', 'outlet',
                  'cable', 'baseboard']
    vocab = []
    for w in list(gpt_key) + open_vocab:
        if w not in vocab:
            vocab.append(w)
    e, scene, src, tgt, Ds, Dt, Ls, Lt, rgb = M.load_pair(1)
    Ks, Kt = load_camera_intrinsics(scene, src, tgt, rgb.shape, Dt.shape)
    if args.depth == 'dense':
        D_src = np.array(Image.open(ROOT / 'data/scannet/scene0578_01/query/10.dense.depth.png')).astype(np.float32) / 1000
        D_src[D_src < 0.05] = 0
    else:
        D_src = np.array(Image.open(ROOT / 'data/scannet/scene0578_01/query/10.depth.png')).astype(np.float32) / 1000
    ys, xs = np.nonzero(D_src > 0); z = D_src[ys, xs]
    X = np.stack([(xs - Kt[0, 2]) / Kt[0, 0] * z,
                  (ys - Kt[1, 2]) / Kt[1, 1] * z, z], 1).astype(np.float32)
    shift = np.array([(X[:,0].min()+X[:,0].max())/2,
                      (X[:,1].min()+X[:,1].max())/2, X[:,2].min()], np.float32)
    ds = DemoDatset(domain='Indoor', grid_size=args.grid_size)
    data = ds.process_data(X)
    dev = 'cuda:0'; t0 = time.time()
    model = SnapModel(num_points=1, num_merge_blocks=1, use_pdnorm=True, return_mid_points=True).to(dev)
    ck = torch.load(SNAP_DIR / 'SNAP_C.pth', map_location='cpu')
    model.load_state_dict(ck['model'], strict=False); model.eval()
    data = all_to_device(data, dev)
    with torch.no_grad():
        data = model.run_input_encoder(data)
        pf, mf = model.run_backbone(data)
    t_backbone = time.time() - t0
    prompts = mf['coord'].cpu().numpy()
    if args.n_prompts > 0 and args.n_prompts < len(prompts):
        idxp = np.linspace(0, len(prompts) - 1, args.n_prompts).astype(int)
        prompts = prompts[idxp]
    masks, scores, tokens = [], [], []
    t1 = time.time()
    for k in range(len(prompts)):
        data_dict = data.copy()
        data_dict['point'] = torch.from_numpy(prompts[k:k+1][None, :, :]).float().to(dev)
        data_dict['point_offset'] = [1]
        with torch.no_grad():
            logits, text_out, iou, _, _, _, _ = model.run_mask_decoder(pf, data_dict)
        m = logits[0].sigmoid().squeeze().cpu().numpy() > 0.5
        if m.sum() < 20:
            continue
        masks.append(m)
        scores.append(float(iou[0].reshape(-1)[0].cpu().numpy()))
        tok = text_out[0].detach().float().cpu().numpy().reshape(-1)
        tokens.append(tok)
    t_seg = time.time() - t1
    masks = np.stack(masks) if masks else np.zeros((0, pf['coord'].shape[0]), bool)
    scores = np.array(scores); tokens = np.stack(tokens) if tokens else np.zeros((0, 512))
    print('grid', pf['coord'].shape[0], 'mid', mf['coord'].shape[0], 'prompts', len(prompts),
          'masks', len(masks), 'backbone %.2fs seg %.2fs' % (t_backbone, t_seg), flush=True)
    # CLIP text encoder
    import open_clip
    t2 = time.time()
    clip_model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai', device='cpu')
    clip_model.eval()
    tok_fn = open_clip.tokenize
    texts = [f'segment {w}' for w in vocab]
    with torch.no_grad():
        tf = clip_model.encode_text(tok_fn(texts)).float()
        tf = F.normalize(tf, p=2, dim=-1)
        mt = F.normalize(torch.from_numpy(tokens).float(), p=2, dim=-1)
        sim = (mt @ tf.T).numpy()  # (n_masks, n_vocab)
    t_clip = time.time() - t2
    best = sim.argmax(1); best_score = sim.max(1)
    print('CLIP loaded/encoded %.2fs; top labels/score distribution:' % t_clip, flush=True)
    for th in [0.2, 0.25, 0.3]:
        print('  sim>=%.2f count %d' % (th, int((best_score >= th).sum())))
    # keep text-confident masks, dedup by IoU>0.6 / containment
    order = np.argsort(-(best_score * np.maximum(scores, 0.1)))
    kept = []
    for i in order:
        if best_score[i] < args.conf:
            continue
        mi = masks[i]
        dup = False
        for j in kept:
            mj = masks[j]
            inter = (mi & mj).sum(); union = (mi | mj).sum()
            if inter / max(union, 1) > 0.6 or inter / max(min(mi.sum(), mj.sum()), 1) > 0.7:
                dup = True; break
        if not dup:
            kept.append(int(i))
    # map sampled grid coords back to pixels
    from scipy.spatial import cKDTree
    orig_tree = cKDTree(X)
    sampled_xyz = pf['coord'].cpu().numpy() + shift
    _dd, _ii = orig_tree.query(sampled_xyz, k=1)
    py = ys[_ii]; px = xs[_ii]
    keep_masks = masks[kept] if kept else np.zeros((0, masks.shape[1]), bool)
    keep_scores = scores[kept] if kept else np.zeros(0)
    keep_best = best[kept] if kept else np.zeros(0, int)
    keep_best_score = best_score[kept] if kept else np.zeros(0)
    np.savez_compressed(out / 'snap_text_masks.npz',
                        masks=keep_masks, scores=keep_scores,
                        best_label=keep_best, best_label_score=keep_best_score,
                        sampled_px_y=py, sampled_px_x=px,
                        sampled_coord=sampled_xyz,
                        text_tokens=tokens, vocab=np.array(vocab),
                        sim=sim)
    meta = dict(depth=args.depth, grid_size=args.grid_size, n_grid=int(pf['coord'].shape[0]),
                n_mid=int(mf['coord'].shape[0]), n_prompts=len(prompts),
                n_masks=len(masks), n_kept=len(kept), conf=args.conf,
                t_backbone_s=round(t_backbone, 2), t_seg_s=round(t_seg, 2),
                t_clip_s=round(t_clip, 2),
                vocab=vocab,
                kept=[dict(i=int(k), label=vocab[int(best[k])],
                            label_score=float(best_score[k]), iou=float(scores[k]),
                            area=int(masks[k].sum())) for k in kept])
    json.dump(meta, open(out / 'snap_text_meta.json', 'w'), indent=1)
    for k in kept:
        print('  kept mask %3d: %-18s sim=%.2f iou=%.2f area=%d' % (
            k, vocab[int(best[k])], best_score[k], scores[k], masks[k].sum()))

if __name__ == '__main__':
    main()
