"""Precompute FreeReg per-pair diffusion-feature PCA caches on CPU for 7Scenes.

Replicates tools/controlnet/diff_feature/basic.py: capture.pca_feats + merge_feat
(normalize columns -> center -> covariance -> top-128 eigenvectors per layer,
then resize each layer to largest spatial map and concat along channels).
Uses symmetric eigh instead of general eig (same eigenvectors up to sign; mutual
NN distances invariant to sign flips).
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse, json, sys, time, traceback, multiprocessing as mp
from pathlib import Path
import numpy as np, torch
import torchvision.transforms as tvtf
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from config import gen_config

BASE = ROOT / 'output/freereg_coarsepose/scannet_2d3d'
CFG = gen_config(str(ROOT / 'config/scannet_2d3d.yaml'))
CHECK = list(CFG.feat.cn.check_layers)
PCA_DIM = int(CFG.feat.cn.pca_dim)

def pca_cpu(flatten, n_components):
    X = flatten / torch.norm(flatten, dim=0, keepdim=True)
    c = X.shape[0]
    X = X.reshape(c, -1).T
    mean = X.mean(0)
    X = X - mean
    cov = X.T @ X / X.shape[0]
    evals, evecs = torch.linalg.eigh(cov)
    idx = torch.argsort(evals, descending=True)
    proj = evecs[:, idx[:n_components]]
    return (X @ proj).T

def _one(task):
    torch.set_num_threads(1)
    p, out_path = task
    if out_path.is_file():
        return p['pair_id'], 'skip'
    try:
        sp = BASE / 'feat_raw' / p['image_file'].replace('.png', '.feat.pth')
        tp = BASE / 'feat_target' / p['cloud_file'].replace('.npy', '.feat.pth')
        if not (sp.is_file() and tp.is_file()):
            return p['pair_id'], 'missing_feat'
        s = torch.load(sp, map_location='cpu')
        t = torch.load(tp, map_location='cpu')
        ps, pt = [], []
        for layer in CHECK:
            sf = s['rgb_df_f'][layer]; tf = t['dpt_df_f'][layer]
            c = sf.shape[0]
            ns = sf.shape[1] * sf.shape[2]
            flatten = torch.cat([sf.reshape(c, -1), tf.reshape(c, -1)], dim=1)
            feat = pca_cpu(flatten, PCA_DIM)
            ps.append(feat[:, :ns].reshape(PCA_DIM, *sf.shape[1:]))
            pt.append(feat[:, ns:].reshape(PCA_DIM, *tf.shape[1:]))
        H = max(x.shape[1] for x in ps); W = max(x.shape[2] for x in ps)
        resize = tvtf.Resize(size=(H, W))
        fs = torch.cat([resize(x) for x in ps], dim=0)
        ft = torch.cat([resize(x) for x in pt], dim=0)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix('.tmp')
        torch.save({'sf': fs, 'tf': ft}, tmp)
        os.replace(tmp, out_path)
        return p['pair_id'], 'ok'
    except Exception:
        return p['pair_id'], traceback.format_exc()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default='output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json')
    ap.add_argument('--jobs', type=int, default=48)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    man = json.load(open(ROOT / a.manifest)); pairs = man['pairs']
    idxs = list(range(len(pairs)))
    if a.start: idxs = idxs[a.start:]
    if a.limit: idxs = idxs[:a.limit]
    tasks = []
    for i in idxs:
        p = pairs[i]
        # collision-free cache key: full pair_id (stage1 passes sid=pair_id, tid='x')
        seq_dir = (BASE / 'feat_raw' / Path(p['image_file'])).parent
        seq_pca = seq_dir.parent / (seq_dir.name + '_pca')
        outp = seq_pca / 'rgb_df-dpt_df' / f"{p['pair_id']}-x.pth"
        tasks.append((p, outp))
    t0 = time.time(); counts = {'ok':0,'skip':0,'missing_feat':0,'err':0}
    with mp.get_context('fork').Pool(a.jobs) as pool:
        for n, (pid, st) in enumerate(pool.imap_unordered(_one, tasks), 1):
            if st in counts: counts[st] += 1
            else:
                counts['err'] += 1
                print('ERR', pid, str(st)[-400:], flush=True)
            if n % 200 == 0 or n == len(tasks):
                print(n, len(tasks), counts, f'{time.time()-t0:.1f}s', flush=True)
    print('DONE', counts, f'{time.time()-t0:.1f}s')

if __name__ == '__main__': main()
