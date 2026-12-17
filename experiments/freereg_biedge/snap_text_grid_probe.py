"""SNAP text-prompt probe with uniform grid prompts + CLIP text vocab."""
import sys, time, types, importlib, json, argparse
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
SNAP_DIR = Path('/home/data/return/paper_exam/SNAP'); ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(SNAP_DIR)); sys.path.insert(0, str(ROOT))
pkg = types.ModuleType('snapds'); pkg.__path__ = [str(SNAP_DIR / 'datasets')]; sys.modules['snapds'] = pkg
from snapds.demo import DemoDatset
from src.snap import SNAP as SnapModel
from experiments.freereg_biedge.baseline_fixes import load_camera_intrinsics
from experiments.freereg_edgecorner import e0c_edge_corner_2x2 as M
from experiments.freereg_biedge import edge_depth_v2 as E

def to_dev(o, d):
    if isinstance(o, torch.Tensor): return o.to(d)
    if isinstance(o, dict): return {k: to_dev(v, d) for k, v in o.items()}
    if isinstance(o, list): return [to_dev(v, d) for v in o]
    return o

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_prompts', type=int, default=512)
    ap.add_argument('--grid_size', type=float, default=0.02)
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_biedge/snap_text_grid_pair1'))
    ap.add_argument('--vocab_file', default=str(ROOT / 'output/freereg_biedge/gpt_prompt_list/response_gpt-6-astra_edges.txt'))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    gpt_key = json.loads(Path(args.vocab_file).read_text().strip())
    open_vocab = ['table', 'chair', 'bottle', 'water bottle', 'monitor', 'computer monitor', 'tv',
                  'whiteboard', 'computer desk', 'desk', 'floor', 'wall', 'keyboard', 'mouse',
                  'ceiling', 'window', 'door', 'cabinet', 'shelf', 'laptop', 'paper', 'outlet',
                  'cable', 'baseboard', 'screen', 'chair backrest']
    vocab = []
    for w in list(gpt_key) + open_vocab:
        if w not in vocab: vocab.append(w)
    e, scene, src, tgt, Ds, Dt, Ls, Lt, rgb = M.load_pair(1)
    Ks, Kt = load_camera_intrinsics(scene, src, tgt, rgb.shape, Dt.shape)
    D = np.array(Image.open(ROOT / 'data/scannet/scene0578_01/query/10.dense.depth.png')).astype(np.float32) / 1000
    D[D < 0.05] = 0
    ys, xs = np.nonzero(D > 0); z = D[ys, xs]
    X = np.stack([(xs - Kt[0, 2]) / Kt[0, 0] * z,
                  (ys - Kt[1, 2]) / Kt[1, 1] * z, z], 1).astype(np.float32)
    Nrm, _pl, _sup, _X = E.moment_normals_valid(D, D > 0, Kt, 25)
    normals = Nrm[ys, xs].astype(np.float32)
    shift = np.array([(X[:, 0].min() + X[:, 0].max()) / 2,
                      (X[:, 1].min() + X[:, 1].max()) / 2, X[:, 2].min()], np.float32)
    ds = DemoDatset(domain='Indoor', grid_size=args.grid_size)
    data = ds.process_data(X, normal=normals)
    dev = 'cuda:0'; t0 = time.time()
    model = SnapModel(num_points=1, num_merge_blocks=1, use_pdnorm=True, return_mid_points=True).to(dev)
    ck = torch.load(SNAP_DIR / 'SNAP_C.pth', map_location='cpu')
    model.load_state_dict(ck['model'], strict=False); model.eval()
    data = to_dev(data, dev)
    with torch.no_grad():
        data = model.run_input_encoder(data)
        pf, mf = model.run_backbone(data)
    t_backbone = time.time() - t0
    # uniform grid prompts: take points at regular stride of pf coordinates (deterministic, spatially spread by sorting)
    gcoord = pf['coord'].cpu().numpy()
    # sort by grid index (x then y then z) to get spatial spread, pick uniform stride
    order = np.lexsort((gcoord[:, 2], gcoord[:, 1], gcoord[:, 0]))
    n_grid = len(gcoord)
    n_prompts = min(args.n_prompts, n_grid)
    idxp = order[np.linspace(0, n_grid - 1, n_prompts).astype(int)]
    prompts = gcoord[idxp]
    masks, scores, tokens = [], [], []
    t1 = time.time()
    for k in range(len(prompts)):
        dd = data.copy()
        dd['point'] = torch.from_numpy(prompts[k:k+1][None, :, :]).float().to(dev)
        dd['point_offset'] = [1]
        with torch.no_grad():
            logits, text_out, iou, _, _, _, _ = model.run_mask_decoder(pf, dd)
        m = logits[0].sigmoid().squeeze().cpu().numpy() > 0.5
        if m.sum() < 10: continue
        masks.append(m); scores.append(float(iou[0].reshape(-1)[0].cpu().numpy()))
        tokens.append(text_out[0].detach().float().cpu().numpy().reshape(-1))
    t_seg = time.time() - t1
    masks = np.stack(masks); scores = np.array(scores); tokens = np.stack(tokens)
    print('grid', n_grid, 'prompts', len(prompts), 'masks', len(masks),
          'backbone %.2fs seg %.2fs' % (t_backbone, t_seg), flush=True)
    import open_clip
    t2 = time.time()
    clip_model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai', device='cpu')
    clip_model.eval()
    with torch.no_grad():
        tf = F.normalize(clip_model.encode_text(open_clip.tokenize([f'segment {w}' for w in vocab])).float(), p=2, dim=-1)
        mt = F.normalize(torch.from_numpy(tokens).float(), p=2, dim=-1)
        sim = (mt @ tf.T).numpy()
    t_clip = time.time() - t2
    best = sim.argmax(1); best_score = sim.max(1)
    # map grid coords to original pixels
    from scipy.spatial import cKDTree
    shift_pts = pf['coord'].cpu().numpy() + shift
    _dd, _ii = cKDTree(X).query(shift_pts, k=1)
    py = ys[_ii]; px = xs[_ii]
    # top masks per vocab term by text similarity * iou, with NMS within each term
    picks = {}
    for vi, term in enumerate(vocab):
        cand = np.argsort(-(sim[:, vi] * np.maximum(scores, 0.1)))
        sel = []
        for i in cand[:min(len(cand), 100)]:
            if sim[i, vi] < 0.18: break
            mi = masks[i]
            if mi.sum() < 20: continue
            dup = False
            for j in sel:
                mj = masks[j]
                inter = (mi & mj).sum(); union = (mi | mj).sum()
                if inter / max(union, 1) > 0.7 or inter / max(min(mi.sum(), mj.sum()), 1) > 0.8:
                    dup = True; break
            if not dup: sel.append(int(i))
            if len(sel) >= 3: break
        picks[term] = sel
    np.savez_compressed(out / 'snap_text_grid.npz',
                        masks=masks, scores=scores, tokens=tokens, vocab=np.array(vocab),
                        sim=sim, sampled_px_y=py, sampled_px_x=px,
                        prompt_coord=prompts)
    json.dump(dict(n_grid=n_grid, n_prompts=len(prompts), n_masks=len(masks),
                   t_backbone_s=round(t_backbone, 2), t_seg_s=round(t_seg, 2),
                   t_clip_s=round(t_clip, 2), vocab=vocab, picks=picks,
                   masks=[dict(i=i, label=vocab[int(best[i])], sim=float(best_score[i]),
                               iou=float(scores[i]), area=int(masks[i].sum()))
                          for i in range(len(masks))]),
              open(out / 'snap_text_grid_meta.json', 'w'), indent=1)
    for term in gpt_key:
        print(term, 'picks', [(i, round(float(sim[i, vocab.index(term)]), 2), int(masks[i].sum())) for i in picks.get(term, [])])

if __name__ == '__main__':
    main()
