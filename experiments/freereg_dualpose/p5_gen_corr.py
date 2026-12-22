"""P5 correspondence generation (raw RoMa dense readout; fixed budget; fit/verif split).

Run in return-unicorn env:
  PYTHONPATH="output/matchanything_deps:/home/data/return/paper_exam/MatchAnything:$PWD" \
  CUDA_VISIBLE_DEVICES=0 /mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python ...
Inputs: allowed source RGB / source DA3 edge map; target cloud rendered depth /
target edge map; no GT/annotations; no FreeReg features/branch/cache.
"""
from __future__ import annotations
import argparse, contextlib, json, sys, time, types
from pathlib import Path
import numpy as np, cv2, torch
from PIL import Image
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_dualpose.p5_common import (get_pairs90, get_K, paths, render_depth_ids,
    raw_dense_forward, sample_dense_corr, split_folds, OUT, sigmoid_np)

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
H, W = 480, 640

def load_rgb(path): return np.array(Image.open(path).convert('RGB'))
def depth_image(d):
    d = np.asarray(d, np.float64); valid = d[d > 0]
    if valid.size == 0: return np.zeros((H, W, 3), np.uint8), 0.0, 0.0
    lo, hi = np.percentile(valid, [2, 98])
    dn = np.clip((d - lo) / (hi - lo + 1e-6), 0, 1) * 255
    return np.stack([dn.astype(np.uint8)] * 3, -1), float(lo), float(hi)

def edge_image(e):
    e = cv2.resize(np.asarray(e, np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    u = np.clip(e * 255.0, 0, 255).astype(np.uint8)
    return np.stack([u, u, u], -1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--budget', type=int, default=5000)
    ap.add_argument('--outdir', default=str(OUT / 'p5_corr'))
    a = ap.parse_args()
    pairs = get_pairs90()
    if a.limit: pairs = pairs[:a.limit]
    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    emaps = np.load(OUT / 'p5_edge_maps.npz')
    model = MatchAnything(dict(model_name='matchanything_roma', img_resize=832, match_threshold=0.001))
    mm = model.net; roma = mm.model
    assert bool(roma.symmetric) and bool(mm.resize_by_stretch)
    dev = next(roma.parameters()).device
    print('model loaded', dev, 'n_pairs', len(pairs), flush=True)
    idx = []
    for n, p in enumerate(pairs):
        ds = p['dataset']; pid = p['pair_id']; pp = paths(ds, p); K = get_K(ds, p)
        t0 = time.time()
        src = load_rgb(pp['source_rgb'])
        pcd = np.load(pp['target_cloud']).astype(np.float64)
        depth, idmap, support = render_depth_ids(pcd, K, H=H, W=W, radius=2)
        tgt_depth_img, lo, hi = depth_image(depth)
        eB_s = edge_image(emaps[f"{ds}|src|{p['image_file']}"])
        eB_t = edge_image(emaps[f"{ds}|tgt|{p['cloud_file']}"])
        t0f = time.perf_counter()
        bres = raw_dense_forward(roma, src, tgt_depth_img, dev)
        bf = time.perf_counter() - t0f
        t0f = time.perf_counter()
        cres = raw_dense_forward(roma, eB_s, eB_t, dev)
        cf = time.perf_counter() - t0f
        cB = sample_dense_corr(bres, bres, (src.shape[0], src.shape[1]), (H, W), idmap, budget=a.budget, seed=0)
        cC = sample_dense_corr(cres, cres, (H, W), (H, W), idmap, budget=a.budget, seed=0)
        foldB, foldC, sstats = split_folds(cB, cC, pid)
        fn = outdir / f"{ds}__{pid}.npz"
        np.savez_compressed(fn,
            qid_B=cB['qid'], u0_B=cB['u0'], u1_B=cB['u1'], wcert_B=cB['wcert'], tid_B=cB['target_id'], valid_B=cB['valid'], fold_B=foldB,
            qid_C=cC['qid'], u0_C=cC['u0'], u1_C=cC['u1'], wcert_C=cC['wcert'], tid_C=cC['target_id'], valid_C=cC['valid'], fold_C=foldC,
            sel_B=cB['sel'], sel_C=cC['sel'])
        rec = dict(dataset=ds, pair_id=pid, scene=p['scene'], block=p['block'], file=str(fn),
                   split=sstats, sec_B=bf, sec_C=cf, sec_total=time.time()-t0,
                   null_B=int(cB['null_out'].sum()), null_C=int(cC['null_out'].sum()),
                   grid_B=list(bres['grid_hw']), grid_C=list(cres['grid_hw']),
                   cert_B_mean=float(sigmoid_np(bres['cert_ab']).mean()), cert_C_mean=float(sigmoid_np(cres['cert_ab']).mean()),
                   depth_lo=lo, depth_hi=hi, K=K.tolist(), n_support=int(support.sum()))
        idx.append(rec)
        print(n, ds, pid[:12], p['scene'], 'validB', sstats['n_valid_B'], 'validC', sstats['n_valid_C'],
              'fit', sstats['fit_n'], 'ver', sstats['verif_n'], 'maxcomp', sstats['max_comp'],
              f'fwdB={bf:.2f}s fwdC={cf:.2f}s tot={time.time()-t0:.2f}s', flush=True)
        json.dump(idx, open(outdir / 'index.json', 'w'), indent=1)
    print('DONE', len(idx), flush=True)

if __name__ == '__main__':
    main()
