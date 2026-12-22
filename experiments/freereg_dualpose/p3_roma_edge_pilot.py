"""P3 feasibility pilot: can frozen MatchAnything-RoMa find correspondences between
source and target D1-D3 structural EDGE maps (edge-depth images)?

Both inputs are D1-D3 continuous edge maps (source DA3 depth; target rendered cloud
depth), converted to grayscale images. Pose is solved with the same corrected
threshold-free robust solver + original target ID anchors as P2b fixed.
Inference inputs: source RGB is NOT used here (only edge maps from allowed depth
fields); GT only for offline v2 evaluation.
"""
from __future__ import annotations
import argparse, contextlib, json, sys, time, types
from pathlib import Path
import numpy as np, cv2, torch
from PIL import Image
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
BASE = ROOT / 'output/freereg_coarsepose/7scenes'; OUT = ROOT / 'output/freereg_dualpose'
MAN = ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'
K = np.array([[585.0, 0, 320.0], [0, 585.0, 240.0], [0, 0, 1.0]], np.float64)

# same compatibility shims as p2b
import pytorch_lightning as pl
if not hasattr(pl, 'profiler'):
    _m = types.ModuleType('pytorch_lightning.profiler')
    class SimpleProfiler:
        def start(self, *a, **k): pass
        def stop(self, *a, **k): pass
        def summary(self, *a, **k): return ''
    class PassThroughProfiler(SimpleProfiler):
        def profile(self, name): return contextlib.nullcontext()
    class PyTorchProfiler(PassThroughProfiler): pass
    _m.SimpleProfiler = SimpleProfiler; _m.PassThroughProfiler = PassThroughProfiler; _m.PyTorchProfiler = PyTorchProfiler
    sys.modules['pytorch_lightning.profiler'] = _m; pl.profiler = _m
_orig_load = torch.load
def _load(*a, **k):
    k.setdefault('weights_only', False); return _orig_load(*a, **k)
torch.load = _load

from imcui.hloc.matchers.matchanything import MatchAnything
from experiments.freereg_dualpose.p2b_roma_thresholdfree_pilot import render_depth_ids, robust_pose_solver
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair, eval_freereg_pair

def as_tensor(img): return torch.from_numpy(img).permute(2, 0, 1).float()[None] / 255.

def edge_to_image(edge):
    # edge is coarse D1 grid (stride=2), values in [0,1]
    e = cv2.resize(np.asarray(edge, np.float32), (640, 480), interpolation=cv2.INTER_LINEAR)
    u = np.clip(e * 255.0, 0, 255).astype(np.uint8)
    return np.stack([u, u, u], -1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--budget', type=int, default=5000)
    ap.add_argument('--sigma', type=float, default=16.0)
    ap.add_argument('--triplets', type=int, default=256)
    ap.add_argument('--steps', type=int, default=250)
    ap.add_argument('--out', default=str(OUT / 'p3_roma_edge_pilot.json'))
    ap.add_argument('--corr-out', default=str(OUT / 'p3_roma_edge_corr.npz'))
    args = ap.parse_args()
    man = {p['pair_id']: p for p in json.load(open(MAN))['pairs']}
    cmp = {r['pair_id']: r for r in json.load(open(BASE / 'compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json'))['pairs']}
    emeta = json.load(open(OUT / 'edge_maps_pilot_meta.json'))
    emaps = np.load(OUT / 'edge_maps_pilot.npz')
    pids = emeta['pids']
    if args.limit: pids = pids[:args.limit]
    model = MatchAnything(dict(model_name='matchanything_roma', img_resize=832, match_threshold=0.001))
    mm = model.net; roma = mm.model
    assert bool(roma.symmetric) and bool(mm.resize_by_stretch), 'edge pilot assumes symmetric/stretch RoMa'
    dev = next(roma.parameters()).device
    print('model loaded; pids', len(pids), 'dev', dev, flush=True)
    out = []; corr = {}; depth_cache = {}; id_cache = {}
    for i, pid in enumerate(pids):
        p = man[pid]; t0 = time.perf_counter()
        src_img = edge_to_image(emaps['src__' + p['image_file']])
        tgt_img = edge_to_image(emaps['tgt__' + p['cloud_file']])
        pcd = np.load(p['target_cloud']).astype(np.float64)
        if p['cloud_file'] not in id_cache:
            id_cache[p['cloud_file']] = render_depth_ids(pcd, K, H=480, W=640, radius=2)
        _, idmap, support = id_cache[p['cloud_file']]
        x0 = as_tensor(src_img); x1 = as_tensor(tgt_img)
        t0f = time.perf_counter()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            warp, cert = roma.self_inference_time_match(x0[0].to(dev), x1[0].to(dev),
                                                        resize_by_stretch=mm.resize_by_stretch,
                                                        norm_img=mm.norm_image)
        torch.cuda.synchronize(); dt_fwd = time.perf_counter() - t0f
        Hw, W2, _ = warp.shape; Wg = W2 // 2
        wq = warp[:, :Wg, :].detach().float().cpu().numpy().astype(np.float64)
        cq = cert[:, :Wg].detach().float().cpu().numpy().astype(np.float64)
        Hs, Ws = src_img.shape[:2]; Ht, Wt = tgt_img.shape[:2]
        flat_q = wq.reshape(-1, 4); flat_c = np.maximum(cq.reshape(-1), 0.0)
        fp = flat_c.astype(np.float64); ssum = fp.sum()
        if not np.isfinite(ssum) or ssum <= 0:
            u0 = np.zeros((0, 2)); u1 = np.zeros((0, 2)); w = np.zeros(0); c = np.zeros(0)
        else:
            fp = fp / ssum; rng = np.random.RandomState(0)
            k = min(int(args.budget), len(fp))
            nz = int(np.count_nonzero(fp > 0))
            sel = rng.choice(len(fp), size=k, replace=(nz < k), p=fp)
            q = flat_q[sel]; c = flat_c[sel]; w = np.ones(len(sel), np.float64)
            u0 = np.stack([(q[:, 0] + 1) * 0.5 * Ws, (q[:, 1] + 1) * 0.5 * Hs], -1)
            u1 = np.stack([(q[:, 2] + 1) * 0.5 * Wt, (q[:, 3] + 1) * 0.5 * Ht], -1)
        inb = ((u0[:, 0] >= 0) & (u0[:, 0] < Ws) & (u0[:, 1] >= 0) & (u0[:, 1] < Hs) &
               (u1[:, 0] >= 0) & (u1[:, 0] < Wt) & (u1[:, 1] >= 0) & (u1[:, 1] < Ht))
        ui = np.round(u1).astype(int) if len(u1) else np.zeros((0, 2), int)
        if len(ui):
            ui[:, 0] = np.clip(ui[:, 0], 0, Wt - 1); ui[:, 1] = np.clip(ui[:, 1], 0, Ht - 1)
            ids = idmap[ui[:, 1], ui[:, 0]]
        else:
            ids = np.zeros(0, int)
        valid = inb & (ids >= 0) & np.isfinite(u0).all(1) & np.isfinite(u1).all(1)
        u0v = u0[valid]; u1v = u1[valid]; wv = w[valid] if len(w) else np.zeros(0); Xv = pcd[ids[valid]]
        t0s = time.perf_counter()
        T_est, sinfo = robust_pose_solver(u0v, Xv, wv, K, Hs, Ws, n_triplets=args.triplets, n_keep=8,
                                          refine_steps=args.steps, sigma=args.sigma, seed=0)
        dt_sol = time.perf_counter() - t0s
        T_gt = np.linalg.inv(np.asarray(p['source_pose'], float)) @ np.asarray(p['target_pose'], float)
        if T_est is not None:
            metrics = eval_ours_pair(np.linalg.inv(T_est), T_gt, pcd)
            Dg = cv2.imread(p['source_depth_gt'], -1)
            if Dg.ndim == 3: Dg = Dg[:, :, 0]
            Dg = Dg.astype(np.float64) / 1000.0
            pps = np.stack([np.arange(len(u0v)), np.arange(len(u0v))], 1) if len(u0v) >= 4 else np.zeros((0, 2), int)
            fm = eval_freereg_pair(pps, u0v, Xv, Dg, K, T_gt, pcd) if len(u0v) >= 4 else None
        else:
            metrics = dict(RR=0, pose_valid=False, RRE=None, RTE=None, bad_pose=True); fm = None
        row = dict(pair_id=pid, scene=p['scene'], index=i, n_query=int(len(u0v)), n_support=int(support.sum()),
                   seconds_fwd=float(dt_fwd), seconds_solver=float(dt_sol), solver=sinfo,
                   T_est_cloud2img=(T_est.tolist() if T_est is not None else None),
                   metrics_pose=metrics, metrics_corr=fm,
                   raw_RR=int(cmp[pid]['raw']['RR']), ours_RR=int(cmp[pid]['ours']['RR']))
        out.append(row)
        corr[pid] = np.stack([u0v[:, 0], u0v[:, 1], u1v[:, 0], u1v[:, 1]], 1).astype(np.float32) if len(u0v) else np.zeros((0, 4), np.float32)
        print(i, pid[:14], p['scene'], 'n', len(u0v), 'RR', metrics.get('RR'),
              'RRE', (round(metrics['RRE'], 2) if metrics.get('RRE') is not None else None),
              'RTE', (round(metrics['RTE'], 3) if metrics.get('RTE') is not None else None),
              'raw', row['raw_RR'], 'ours', row['ours_RR'], f'fwd={dt_fwd:.2f}s sol={dt_sol:.2f}s', flush=True)
        json.dump(out, open(args.out, 'w'), indent=1)
    np.savez_compressed(args.corr_out, **corr)
    print('saved', args.out, args.corr_out, flush=True)

if __name__ == '__main__':
    main()
