"""Stage 1 (GPU): FreeReg raw and DA3+prune feature matching for 7Scenes.

Reuses the exact original pipeline_match modules (RGB/DPT diffusion features
mixed with FCGF geometric features, PCA per pair, mutual NN matching). For the
DA3+prune variant also applies scale_prune tau=0.3 seed=2929 exactly as in
idea-stage/pilots/strict_original_prune.py. Solves poses later on CPU in
run_7scenes_freereg_solve.py.
"""
from __future__ import annotations
import argparse, json, sys, time, traceback
from pathlib import Path
import numpy as np, torch
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from config import gen_config
from pipeline.gen_match import pipeline_match
from experiments.freereg_scale_prune.scale_prune import prune_edges

BASE = ROOT / 'output/freereg_coarsepose/scannet_2d3d'
RGB = ['rgb_df', 'rgb_gf']
DPT = ['dpt_df', 'dpt_gf']

def load_feat(path):
    it = torch.load(path, map_location='cpu')
    it['to_fn'] = str(path)
    return it

def safe_fuse(pm, feats, item, typ):
    return pm.feature_merge_on_kpts(
        [x.clone() if torch.is_tensor(x) else x for x in feats], item, typ)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default='output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json')
    ap.add_argument('--out', default='output/freereg_coarsepose/scannet_2d3d/freereg_match_pps.pkl')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    cfg = gen_config(str(ROOT / 'config/scannet_2d3d.yaml'))
    pm = pipeline_match(cfg, RGB, DPT, 'se3', [1, 1])
    man = json.load(open(ROOT / a.manifest))
    pairs = man['pairs']
    idxs = list(range(len(pairs)))
    if a.start:
        idxs = idxs[a.start:]
    if a.limit:
        idxs = idxs[:a.limit]
    outp = ROOT / a.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if a.resume and outp.exists():
        import pickle
        done = pickle.load(open(outp, 'rb'))
    t0 = time.time()
    for n, idx in enumerate(idxs):
        p = pairs[idx]
        pid = p['pair_id']
        if pid in done:
            continue
        try:
            s_raw = load_feat(BASE / 'feat_raw' / p['image_file'].replace('.png', '.feat.pth'))
            s_da3 = load_feat(BASE / 'feat_da3' / p['image_file'].replace('.png', '.feat.pth'))
            titem = load_feat(BASE / 'feat_target' / p['cloud_file'].replace('.npy', '.feat.pth'))
            # unique per-pair PCA cache key (avoids target-seq collisions)
            sf, tf = pm.feature_pca_and_aggregate(s_raw, titem, pid, 'x')
            tf_f = safe_fuse(pm, tf, titem, 'dpt')
            sf_raw = safe_fuse(pm, [sf[0], s_raw['rgb_gf_f']], s_raw, 'rgb')
            sf_da3 = safe_fuse(pm, [sf[0], s_da3['rgb_gf_f']], s_da3, 'rgb')
            pps_raw = pm.feature_match(s_raw, titem, *[sf_raw, tf_f])
            pps_da3 = pm.feature_match(s_da3, titem, *[sf_da3, tf_f])
            kept, _, stats = prune_edges(pps_da3, s_da3['rgb_kpts_xyz'], titem['dpt_kpts_xyz'],
                                         tau=0.3, seed=2929)
            done[pid] = dict(pps_raw=pps_raw.astype(np.int32), pps_da3=pps_da3.astype(np.int32),
                             kept=kept.astype(np.int32), prune=stats,
                             time_s=float(time.time() - t0))
            if (n + 1) % 20 == 0:
                print(n + 1, len(idxs), pid, len(pps_raw), len(pps_da3), len(kept), flush=True)
            if (n + 1) % 200 == 0:
                import pickle
                pickle.dump(done, open(outp, 'wb'))
        except Exception:
            print('ERR', pid, traceback.format_exc(), flush=True)
            raise
    import pickle
    pickle.dump(done, open(outp, 'wb'))
    print('DONE', len(done), 'wall', round(time.time() - t0, 1), flush=True)

if __name__ == '__main__': main()
