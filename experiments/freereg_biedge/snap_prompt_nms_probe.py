"""Compare SNAP point-prompt sampling strategies and mask NMS on dense target depth cloud."""
import sys, time, types, importlib, json, argparse
from pathlib import Path
import numpy as np, torch
from PIL import Image
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
SNAP_DIR = Path('/home/data/return/paper_exam/SNAP'); ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(SNAP_DIR)); sys.path.insert(0, str(ROOT))
pkg = types.ModuleType('snapds'); pkg.__path__ = [str(SNAP_DIR / 'datasets')]; sys.modules['snapds'] = pkg
from snapds.demo import DemoDatset
from src.snap import SNAP as SnapModel
from experiments.freereg_biedge.baseline_fixes import load_camera_intrinsics
from experiments.freereg_biedge import edge_depth_v2 as E
from experiments.freereg_edgecorner import e0c_edge_corner_2x2 as M

def to_dev(o, d):
    if isinstance(o, torch.Tensor): return o.to(d)
    if isinstance(o, dict): return {k: to_dev(v, d) for k, v in o.items()}
    if isinstance(o, list): return [to_dev(v, d) for v in o]
    return o

def fps(points, k, seed=0):
    n = len(points)
    if k >= n: return np.arange(n)
    rng = np.random.default_rng(seed)
    idx = np.zeros(k, int); idx[0] = rng.integers(n)
    d = np.linalg.norm(points - points[idx[0]], axis=1)
    for i in range(1, k):
        idx[i] = int(np.argmax(d))
        d = np.minimum(d, np.linalg.norm(points - points[idx[i]], axis=1))
    return idx

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_biedge/snap_prompt_nms_pair1'))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    e, scene, src, tgt, Ds, Dt, Ls, Lt, rgb = M.load_pair(1)
    Ks, Kt = load_camera_intrinsics(scene, src, tgt, rgb.shape, Dt.shape)
    raw = np.array(Image.open(ROOT / 'data/scannet/scene0578_01/query/10.depth.png')).astype(np.float32) / 1000
    H, W = Dt.shape
    ys, xs = np.nonzero(Dt > 0); z = Dt[ys, xs]
    X = np.stack([(xs - Kt[0, 2]) / Kt[0, 0] * z, (ys - Kt[1, 2]) / Kt[1, 1] * z, z], 1).astype(np.float32)
    Nrm, _pl, _sup, _X = E.moment_normals_valid(Dt, Dt > 0, Kt, 25)
    normals = Nrm[ys, xs].astype(np.float32)
    shift = np.array([(X[:, 0].min() + X[:, 0].max()) / 2,
                      (X[:, 1].min() + X[:, 1].max()) / 2, X[:, 2].min()], np.float32)
    ds = DemoDatset(domain='Indoor', grid_size=0.02)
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
    gcoord = pf['coord'].cpu().numpy()          # centered
    mid = mf['coord'].cpu().numpy()             # centered mid points
    # map grid coords to pixels for later
    shift_pts = gcoord + shift
    _dd, _ii = cKDTree(X).query(shift_pts, k=1)
    py = ys[_ii]; px = xs[_ii]
    # raw 3D tree & jump map
    ry, rx = np.nonzero(raw > 0); rz = raw[ry, rx]
    R = np.stack([(rx - Kt[0, 2]) / Kt[0, 0] * rz, (ry - Kt[1, 2]) / Kt[1, 1] * rz, rz], 1).astype(np.float32)
    rtree = cKDTree(R)
    jump = (np.abs(ndi.sobel(Dt, axis=1)) + np.abs(ndi.sobel(Dt, axis=0))) > 0.08
    # prompt samplers (all in centered coords)
    rng = np.random.default_rng(0)
    # interior prompt: grid points away from depth discontinuity in image (erode jump map)
    dist_edge = ndi.distance_transform_edt(~ndi.binary_dilation(jump, iterations=2))
    interior_idx = np.where(dist_edge[py, px] >= 6)[0]
    if len(interior_idx) > 512:
        interior_idx = interior_idx[np.linspace(0, len(interior_idx) - 1, 512).astype(int)]
    samplers = {
        'mid': mid,
        'grid512': gcoord[np.linspace(0, len(gcoord) - 1, 512).astype(int)],
        'fps512': gcoord[fps(gcoord, 512, seed=0)],
        'random512': gcoord[rng.choice(len(gcoord), 512, replace=False)],
        'interior': gcoord[interior_idx],
    }
    results = {}
    for name, prompts in samplers.items():
        t1 = time.time()
        masks, scores = [], []
        for k in range(len(prompts)):
            dd = data.copy()
            dd['point'] = torch.from_numpy(prompts[k:k+1][None, :, :]).float().to(dev)
            dd['point_offset'] = [1]
            with torch.no_grad():
                logits, text_out, iou, _, _, _, _ = model.run_mask_decoder(pf, dd)
            m = logits[0].sigmoid().squeeze().cpu().numpy() > 0.5
            if m.sum() < 10: continue
            masks.append(m); scores.append(float(iou[0].reshape(-1)[0].cpu().numpy()))
        tseg = time.time() - t1
        masks = np.stack(masks); scores = np.array(scores)
        # cluster consensus masks (IoU>=0.5)
        tg = torch.from_numpy(masks.astype(np.float32)).to(dev)
        areas = tg.sum(1).cpu().numpy(); inter = (tg @ tg.T).cpu().numpy()
        iou = inter / np.maximum(areas[:, None] + areas[None, :] - inter, 1)
        elig = np.where(scores >= 0.30)[0]
        if len(elig) == 0:
            results[name] = dict(n_prompts=len(prompts), n_masks=len(masks), n_clusters=0,
                                 t_seg=round(tseg, 2), stable=0); continue
        adj = csr_matrix(iou[np.ix_(elig, elig)] >= 0.5)
        nc, lab = connected_components(adj)
        clusters = []
        for c in range(nc):
            ids = elig[lab == c]
            rep = int(ids[np.argmax(scores[ids])])
            clusters.append(dict(rep=rep, support=int(len(ids)), iou=float(scores[rep]),
                                 area=int(masks[rep].sum())))
        # NMS on cluster reps: sort by support*iou, suppress IoU>0.5 or containment>0.7
        reps = sorted(clusters, key=lambda r: -(r['support'] * r['iou']))
        kept = []
        for r in reps:
            mi = masks[r['rep']]; mi_area = mi.sum()
            dup = False
            for q in kept:
                mj = masks[q['rep']]; mj_area = mj.sum()
                inter2 = (mi & mj).sum(); union2 = mi_area + mj_area - inter2
                if inter2 / max(union2, 1) > 0.5 or inter2 / max(min(mi_area, mj_area), 1) > 0.7:
                    dup = True; break
            if not dup: kept.append(r)
        # geometry + raw validation of NMS reps (rasterize via nearest grid point)
        tree2 = cKDTree(np.stack([px, py], 1).astype(float))
        ay, ax = np.nonzero(Dt > 0)
        dd2, nn = tree2.query(np.stack([ax, ay], 1).astype(float), k=1)
        for rec in kept:
            i = rec['rep']
            mk = masks[i][nn] & (dd2 <= 3.0)
            img = np.zeros((H, W), bool); img[ay[mk], ax[mk]] = True
            img = ndi.binary_closing(img, iterations=2); img = ndi.binary_fill_holes(img)
            rec['pix'] = int(img.sum())
            if img.sum() < 100:
                rec.update(ncomp=99, largest=0.0, jump_bd=0.0, raw_bd_frac=0.0, stable=False); continue
            clab, ncomp = ndi.label(img, np.ones((3, 3)))
            sizes = ndi.sum(img, clab, range(1, ncomp + 1)) if ncomp else np.array([0])
            rec['ncomp'] = int(ncomp); rec['largest'] = float(sizes.max() / max(img.sum(), 1))
            bd = img & ~ndi.binary_erosion(img, iterations=1)
            by, bx = np.nonzero(bd)
            B = np.stack([(bx - Kt[0, 2]) / Kt[0, 0] * Dt[by, bx],
                          (by - Kt[1, 2]) / Kt[1, 1] * Dt[by, bx], Dt[by, bx]], 1).astype(np.float32)
            d, _ = rtree.query(B, k=1)
            rec['raw_bd_frac'] = float((d <= 0.05).mean()) if len(d) else 0.0
            rec['jump_bd'] = float(jump[by, bx].mean()) if len(by) else 0.0
            rec['stable'] = bool(rec['support'] >= 3 and rec['ncomp'] <= 4 and
                                 rec['largest'] >= 0.85 and 500 <= rec['pix'] <= 60000 and
                                 rec['jump_bd'] >= 0.15 and rec['raw_bd_frac'] >= 0.5)
        nstab = sum(int(k.get('stable', False)) for k in kept)
        results[name] = dict(n_prompts=len(prompts), n_masks=len(masks), n_clusters=int(nc),
                             n_nms=len(kept), n_stable=nstab, t_seg=round(tseg, 2),
                             clusters=clusters[:12], nms=kept[:20])
        print(name, 'prompts', len(prompts), 'masks', len(masks), 'clusters', nc,
              'NMS', len(kept), 'stable', nstab, 't %.2fs' % tseg, flush=True)
        np.savez_compressed(out / f'{name}_nms_masks.npz',
                            masks=np.stack([masks[k['rep']] for k in kept]) if kept else np.zeros((0, masks.shape[1]), bool),
                            reps=np.array([k['rep'] for k in kept]),
                            support=np.array([k['support'] for k in kept]),
                            iou=np.array([k['iou'] for k in kept]),
                            px=px, py=py)
    json.dump(results, open(out / 'prompt_nms_compare.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
