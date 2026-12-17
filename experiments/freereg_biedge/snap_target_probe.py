"""SNAP point-cloud segmentation probe on pair1 target raw sparse cloud (training-free)."""
import sys, time, types, importlib, json, argparse
from pathlib import Path
import numpy as np, torch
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
    ap.add_argument('--n_prompts', type=int, default=0)
    ap.add_argument('--grid_size', type=float, default=0.02)
    ap.add_argument('--score_thr', type=float, default=0.35)
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_biedge/snap_pair1_raw'))
    ap.add_argument('--depth', default='raw', choices=['raw', 'dense'])
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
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
    ds = DemoDatset(domain='Indoor', grid_size=args.grid_size)
    shift = np.array([(X[:,0].min()+X[:,0].max())/2,
                      (X[:,1].min()+X[:,1].max())/2, X[:,2].min()], np.float32)
    data = ds.process_data(X)
    # map grid-sampled coords (after CenterShift) back to original pixels
    from scipy.spatial import cKDTree
    orig_tree = cKDTree(X)
    _d, _i = orig_tree.query(data['coord'].numpy() + shift, k=1)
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
    print('grid pts', pf['coord'].shape[0], 'mid pts', prompts.shape[0], 'backbone %.2fs' % t_backbone)
    # choose evenly spaced prompt subset (deterministic) or all
    if args.n_prompts > 0 and args.n_prompts < len(prompts):
        idxp = np.linspace(0, len(prompts) - 1, args.n_prompts).astype(int)
        prompts = prompts[idxp]
    masks, scores = [], []
    t1 = time.time()
    for k in range(len(prompts)):
        data_dict = data.copy()
        data_dict['point'] = torch.from_numpy(prompts[k:k+1][None, :, :]).float().to(dev)
        data_dict['point_offset'] = [1]
        with torch.no_grad():
            logits, _, iou, _, _, _, _ = model.run_mask_decoder(pf, data_dict)
        m = logits[0].sigmoid().squeeze().cpu().numpy() > 0.5
        if m.sum() < 10:
            continue
        masks.append(m)
        scores.append(float(iou[0].reshape(-1)[0].cpu().numpy()))
    t_seg = time.time() - t1
    masks = np.stack(masks) if masks else np.zeros((0, pf['coord'].shape[0]), bool)
    scores = np.array(scores)
    print('prompts', len(prompts), 'masks', len(masks), 'seg %.2fs (%.3fs/prompt)' % (t_seg, t_seg / max(len(prompts), 1)))
    print('score quantiles', np.quantile(scores, [0, .25, .5, .75, 1]) if len(scores) else None)
    # keep score>=thr and dedup IoU>0.8
    order = np.argsort(-scores); keep = []
    for i in order:
        if scores[i] < args.score_thr: continue
        dup = False
        for j in keep:
            inter = (masks[i] & masks[j]).sum(); union = (masks[i] | masks[j]).sum()
            if inter / max(union, 1) > 0.8: dup = True; break
        if not dup: keep.append(int(i))
    masks_k = masks[keep] if keep else np.zeros((0, pf['coord'].shape[0]), bool)
    scores_k = scores[keep]
    # map sampled grid coords to original pixel coords
    sampled_xyz_centered = pf['coord'].cpu().numpy()
    sampled_xyz = sampled_xyz_centered + shift
    _dd, _ii = orig_tree.query(sampled_xyz, k=1)
    sampled_px_y = ys[_ii]; sampled_px_x = xs[_ii]
    np.savez_compressed(out / 'snap_masks.npz',
                        masks=masks_k, scores=scores_k,
                        sampled_coord=sampled_xyz,
                        sampled_coord_centered=sampled_xyz_centered,
                        shift=shift,
                        sampled_px_y=sampled_px_y, sampled_px_x=sampled_px_x,
                        prompt_coord=prompts,
                        mid_coord=mf['coord'].cpu().numpy())
    json.dump(dict(depth=args.depth, grid_size=args.grid_size, n_grid=int(pf['coord'].shape[0]),
                   n_mid=int(mf['coord'].shape[0]), n_prompts=len(prompts),
                   n_masks_raw=len(masks), n_masks_kept=len(masks_k),
                   score_thr=args.score_thr, t_backbone_s=round(t_backbone, 2),
                   t_seg_s=round(t_seg, 2)),
              open(out / 'snap_meta.json', 'w'), indent=1)
    print('kept', len(masks_k), 'areas', [int(x.sum()) for x in masks_k])

if __name__ == '__main__':
    main()
