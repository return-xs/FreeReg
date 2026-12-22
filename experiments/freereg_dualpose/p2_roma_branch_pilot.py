"""P2 pilot: frozen MatchAnything-RoMa as an independent Branch B on fixed 7Scenes pairs.

Inference inputs only: source RGB + target cloud rendered depth (from target cloud
at known target K; no GT pose/depth, no FreeReg branch/features/cache). GT is read
only after pose estimation for offline v2 evaluation.

Fixed sample (pre-registered in idea-stage/DUALPOSE_RESEARCH_PLAN_20261218.md):
- 6 user-named failure pairs: c91d, 55d, 698, be727, cf3b, 0b88
- 2 pairs per scene (14) selected by deterministic md5(pair_id) hash, excluding
  the 6 named pairs (so category distribution is not cherry-picked).
No threshold-based confidence filtering: use all fixed-budget MatchAnything outputs.
"""
from __future__ import annotations
import argparse, contextlib, hashlib, json, sys, time, types
from pathlib import Path
import numpy as np, cv2, torch
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
BASE = ROOT / 'output/freereg_coarsepose/7scenes'
MAN = ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'
OUT = ROOT / 'output/freereg_dualpose'
K = np.array([[585.0, 0, 320.0], [0, 585.0, 240.0], [0, 0, 1.0]], np.float64)
NAMED = ['pair_c91d4984432b707a10e2ba56', 'pair_55d58e2b3d7148e951dbb0a9',
         'pair_698034788292ca6efe14467b', 'pair_be727188231b449cb025af91',
         'pair_cf3b829139d15150eaf92128', 'pair_0b88beee9b95a9b70944da30']

# compatibility shims for old Lightning / PL expected by MatchAnything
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
from experiments.freereg_coarsepose.eval_agreement_v2 import pnp_ransac, valid_T, rmse_points, rre_rte, eval_ours_pair, eval_freereg_pair

def load_rgb(path): return np.array(Image.open(path).convert('RGB'))
def render_depth_from_npy(path):
    d = np.load(path).astype(np.float64)
    valid = d[d > 0]
    lo, hi = np.percentile(valid, [2, 98])
    dn = np.clip((d - lo) / (hi - lo + 1e-6), 0, 1) * 255
    return np.stack([dn] * 3, -1).astype(np.uint8)
def as_tensor(img): return torch.from_numpy(img).permute(2, 0, 1).float()[None] / 255.
def backproject_uv(uv, d, K):
    return np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * d,
                     (uv[:, 1] - K[1, 2]) / K[1, 1] * d, d], 1)

def sample_pairs(man):
    ids = [p['pair_id'] for p in man]
    by_scene = {}
    for p in man: by_scene.setdefault(p['scene'], []).append(p['pair_id'])
    extra = []
    for sc in sorted(by_scene):
        cand = sorted([pid for pid in by_scene[sc] if pid not in NAMED], key=lambda x: hashlib.md5(x.encode()).hexdigest())
        extra.extend(cand[:2])
    return NAMED + extra

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--model', default='matchanything_roma', choices=['matchanything_roma', 'matchanything_eloftr'])
    ap.add_argument('--img-resize', type=int, default=832)
    ap.add_argument('--out', default=str(OUT / 'p2_roma_pilot.json'))
    ap.add_argument('--corr-out', default=str(OUT / 'p2_roma_corr.npz'))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    man = {p['pair_id']: p for p in json.load(open(MAN))['pairs']}
    # raw compare for diagnostics (RR labels only; no FreeReg feature/cache read)
    cmp = {r['pair_id']: r for r in json.load(open(BASE / 'compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json'))['pairs']}
    model = MatchAnything(dict(model_name=args.model, img_resize=args.img_resize, match_threshold=0.001))
    print('model loaded', args.model, flush=True)
    pids = sample_pairs(list(man.values()))
    if args.limit: pids = pids[:args.limit]
    out = []; corr_store = {}
    for i, pid in enumerate(pids):
        p = man[pid]
        src = load_rgb(p['source_rgb'])
        dpath = BASE / 'target_depth' / p['cloud_file'].replace('.npy', '.depth.npy')
        Dt = np.load(dpath).astype(np.float64)
        tgt = render_depth_from_npy(dpath)
        # both are 640x480; resize source if needed to target shape (none here)
        sx = sy = 1.0
        if src.shape[:2] != tgt.shape[:2]:
            h, w = tgt.shape[:2]; sy, sx = src.shape[0] / h, src.shape[1] / w
            src = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
        t0 = time.perf_counter()
        with torch.no_grad():
            o = model({'image0': as_tensor(src), 'image1': as_tensor(tgt)})
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        uv0 = o['keypoints0'].numpy().astype(np.float64) * np.array([sx, sy], np.float64)
        uv1 = o['keypoints1'].numpy().astype(np.float64)
        conf = o['mconf'].numpy().astype(np.float32)
        H, W = Dt.shape
        inb = (uv0[:, 0] >= 0) & (uv0[:, 0] < W) & (uv0[:, 1] >= 0) & (uv0[:, 1] < H) & (uv1[:, 0] >= 0) & (uv1[:, 0] < W) & (uv1[:, 1] >= 0) & (uv1[:, 1] < H)
        uv0i = np.round(uv0[inb]).astype(int); uv1i = np.round(uv1[inb]).astype(int)
        z = Dt[uv1i[:, 1], uv1i[:, 0]]
        ok = np.isfinite(z) & (z > 0)
        u0 = uv0[inb][ok]; u1 = uv1[inb][ok]; c = conf[inb][ok]
        xyz_t = backproject_uv(u1, z[ok], K)
        # PnP v2 solver: image pixels = source u0; 3D = target cloud-camera points; T_est cloud->image
        T_est, inliers = (None, None)
        if len(u0) >= 4:
            T_est, inliers = pnp_ransac(xyz_t, u0, K)
        # GT only for offline evaluation
        T_gt = np.linalg.inv(np.asarray(p['source_pose'], float)) @ np.asarray(p['target_pose'], float)
        pcd = np.load(p['target_cloud']).astype(np.float64)
        if T_est is not None:
            metrics = eval_ours_pair(np.linalg.inv(T_est), T_gt, pcd)
            # also IR/FMR via eval_freereg_pair-compatible wrapper (target points as xyz_t; uv source u0)
            # construct dummy index arrays: u_src=u0, xyz_t; pps identity
            pps = np.stack([np.arange(len(u0)), np.arange(len(u0))], 1) if len(u0) else np.zeros((0, 2), int)
            Dg = cv2.imread(p['source_depth_gt'], -1)
            if Dg.ndim == 3: Dg = Dg[:, :, 0]
            Dg = Dg.astype(np.float64) / 1000.0
            fm = eval_freereg_pair(pps, u0, xyz_t, Dg, K, T_gt, pcd) if len(u0) >= 4 else None
        else:
            metrics = dict(RR=0, pose_valid=False, RRE=None, RTE=None, bad_pose=True)
            fm = None
        row = dict(pair_id=pid, scene=p['scene'], index=i, n_out=int(len(uv0)), n_valid_geom=int(len(u0)),
                   seconds=float(dt), n_inliers_pnp=(int(len(inliers)) if inliers is not None else None),
                   conf_median=float(np.median(c)) if len(c) else None,
                   T_est_cloud2img=(T_est.tolist() if T_est is not None else None),
                   metrics_pose=metrics, metrics_corr=fm,
                   raw_RR=int(cmp[pid]['raw']['RR']), ours_RR=int(cmp[pid]['ours']['RR']))
        out.append(row)
        corr_store[pid] = np.stack([u0[:, 0], u0[:, 1], u1[:, 0], u1[:, 1], c], 1).astype(np.float32) if len(u0) else np.zeros((0, 5), np.float32)
        print(i, pid[:14], p['scene'], 'n', len(u0), 'inl', row['n_inliers_pnp'], 'RR', metrics.get('RR'), 'RRE', metrics.get('RRE'), 'RTE', metrics.get('RTE'), 'rawRR', row['raw_RR'], 'oursRR', row['ours_RR'], f'{dt:.2f}s', flush=True)
        json.dump(out, open(args.out, 'w'), indent=1)
    np.savez_compressed(args.corr_out, **corr_store)
    print('saved', args.out, args.corr_out, flush=True)

if __name__ == '__main__':
    main()
