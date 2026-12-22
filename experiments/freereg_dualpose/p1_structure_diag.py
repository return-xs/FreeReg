"""P1 offline diagnostics for DUALPOSE research plan.

Computes (a) structural reliability / plane-mixture features for source DA3 depth
and target cloud rendered depth, (b) per-pair correlations with raw-only vs both RR,
and (c) union-oracle ceiling using existing TF_GLOBAL and FreeReg raw poses as a
diagnostic proxy (NOT method input; no FreeReg branch/features/caches in method).
No training, no method inference, GT only for offline evaluation/attribution.
"""
from __future__ import annotations
import json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
BASE = ROOT / 'output/freereg_coarsepose/7scenes'
OUT = ROOT / 'output/freereg_dualpose'
K = np.array([[585., 0., 320.], [0., 585., 240.], [0., 0., 1.]], np.float32)

def feat_one(args):
    key, path = args
    from experiments.freereg_coarsepose.thresholdfree_features import local_features, plane_mixture
    D = np.load(path).astype(np.float32)
    valid = np.isfinite(D) & (D > 0)
    if valid.sum() < 100:
        return key, None
    # coarse grid at stride=4 for speed/comparability with structural caches (max ~2500 pts)
    ft = local_features(D, K, stride=4)
    mix = plane_mixture(ft, k_max=6, n_fit_max=2500, iters=14)
    pi = np.asarray(mix['pi'], float)
    ent = np.asarray(mix['entropy'], float)
    trmap = ft['tangent_res'][ft['vc']]
    # local normal coherence on valid coarse grid
    vc = ft['vc']; Nc = ft['N']; H, W = vc.shape
    nds = []
    for dy, dx in ((1, 0), (0, 1)):
        m = vc[:H-dy, :W-dx] & vc[dy:, dx:]
        if m.any():
            nds.append((1.0 - np.abs(np.sum(Nc[:H-dy, :W-dx][m] * Nc[dy:, dx:][m], -1))))
    nd = np.concatenate(nds) if nds else np.zeros(0)
    return key, dict(
        K=int(mix['K']),
        pi_max=float(pi.max()) if len(pi) else 0.0,
        pi_top3=float(np.sort(pi)[-3:].sum()) if len(pi) else 0.0,
        pi_entropy_norm=float(-(pi * np.log(np.maximum(pi, 1e-12))).sum() / max(np.log(max(len(pi), 2)), 1e-9)) if len(pi) else 0.0,
        entropy_mean=float(ent.mean()) if len(ent) else 0.0,
        entropy_med=float(np.median(ent)) if len(ent) else 0.0,
        tr_med=float(np.median(trmap)) if len(trmap) else 0.0,
        tr_q90=float(np.quantile(trmap, .9)) if len(trmap) else 0.0,
        tr_mean=float(trmap.mean()) if len(trmap) else 0.0,
        ncc_mean=float(nd.mean()) if len(nd) else 0.0,
        ncc_q90=float(np.quantile(nd, .9)) if len(nd) else 0.0,
        valid_frac=float(valid.mean()),
        nvalid=int(valid.sum()),
    )

def main():
    man = json.load(open(ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'))['pairs']
    cmp = {r['pair_id']: r for r in json.load(open(BASE / 'compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json'))['pairs']}
    src_files = sorted({p['image_file'] for p in man})
    tgt_files = sorted({p['cloud_file'] for p in man})
    jobs_src = [(f, str(BASE / 'da3' / f.replace('.png', '.npy'))) for f in src_files]
    jobs_tgt = [(f, str(BASE / 'target_depth' / f.replace('.npy', '.depth.npy'))) for f in tgt_files]
    t0 = time.time()
    with mp.Pool(24) as pool:
        src_rows = dict(pool.map(feat_one, jobs_src, chunksize=4))
        tgt_rows = dict(pool.map(feat_one, jobs_tgt, chunksize=4))
    print('features done', len(src_rows), len(tgt_rows), 'wall', round(time.time()-t0, 1), flush=True)
    pair_rows = []
    for p in man:
        pid = p['pair_id']; c = cmp[pid]
        a, b = int(c['raw']['RR']), int(c['ours']['RR'])
        cat = 'rawonly' if (a == 1 and b == 0) else 'both' if (a == 1 and b == 1) else 'oursonly' if (a == 0 and b == 1) else 'neither'
        pair_rows.append(dict(pair_id=pid, scene=p['scene'], overlap=float(p['overlap']), cat=cat,
                              ours_RR=b, raw_RR=a,
                              src=src_rows.get(p['image_file']), tgt=tgt_rows.get(p['cloud_file'])))
    def med(vals):
        vals = [v for v in vals if v is not None]
        return float(np.median(vals)) if vals else None
    def summarize(rows):
        out = {}
        for side in ['src', 'tgt']:
            for k in ['K', 'pi_max', 'pi_top3', 'pi_entropy_norm', 'entropy_mean', 'entropy_med', 'tr_med', 'tr_q90', 'tr_mean', 'ncc_mean', 'ncc_q90', 'valid_frac']:
                v = [r[side][k] for r in rows if r[side] is not None]
                out[f'{side}.{k}'] = float(np.mean(v)) if k in ('K',) and v else med(v)
        return out
    cats = ['rawonly', 'both', 'oursonly', 'neither']
    summary = {c: dict(n=int(sum(r['cat'] == c for r in pair_rows)), medians=summarize([r for r in pair_rows if r['cat'] == c])) for c in cats}
    # AUC rawonly vs both, overall and within scene
    sel = [r for r in pair_rows if r['cat'] in ('rawonly', 'both')]
    y = np.array([r['cat'] == 'rawonly' for r in sel], int)
    aucs = {}
    for side in ['src', 'tgt']:
        for k in ['K', 'pi_max', 'pi_top3', 'pi_entropy_norm', 'entropy_mean', 'entropy_med', 'tr_med', 'tr_q90', 'tr_mean', 'ncc_mean', 'ncc_q90', 'valid_frac']:
            vals = np.array([r[side][k] for r in sel], float)
            aucs[f'{side}.{k}'] = float(roc_auc_score(y, vals))
    scene_aucs = {}
    for sc in sorted({r['scene'] for r in sel}):
        s = [r for r in sel if r['scene'] == sc]
        yy = np.array([r['cat'] == 'rawonly' for r in s], int)
        if len(set(yy)) < 2:
            continue
        scene_aucs[sc] = {'n_rawonly': int(yy.sum()), 'n_both': int(len(yy) - yy.sum())}
        for side in ['src', 'tgt']:
            for k in ['K', 'pi_max', 'pi_top3', 'pi_entropy_norm', 'tr_med', 'tr_q90', 'ncc_mean', 'ncc_q90']:
                vals = [r[side][k] for r in s]
                if len(set(vals)) > 1:
                    scene_aucs[sc][f'{side}.{k}'] = float(roc_auc_score(yy, vals))
    # selected pairs
    sel_ids = ['pair_c91d4984432b707a10e2ba56', 'pair_55d58e2b3d7148e951dbb0a9', 'pair_698034788292ca6efe14467b',
               'pair_be727188231b449cb025af91', 'pair_cf3b829139d15150eaf92128', 'pair_0b88beee9b95a9b70944da30']
    selected = {r['pair_id']: r for r in pair_rows if r['pair_id'] in sel_ids}
    # union ceiling proxy using raw as branch-B proxy (diagnostic only)
    per_scene = {}
    for sc in sorted({r['scene'] for r in pair_rows}):
        s = [r for r in pair_rows if r['scene'] == sc]
        raw = float(np.mean([r['raw_RR'] for r in s]))
        ours = float(np.mean([r['ours_RR'] for r in s]))
        union = float(np.mean([int(r['raw_RR'] or r['ours_RR']) for r in s]))
        per_scene[sc] = dict(n=len(s), raw=raw, ours=ours, union=union)
    union = dict(per_scene=per_scene,
                 macro_raw=float(np.mean([v['raw'] for v in per_scene.values()])),
                 macro_ours=float(np.mean([v['ours'] for v in per_scene.values()])),
                 macro_union=float(np.mean([v['union'] for v in per_scene.values()])),
                 micro_union=float(np.mean([int(r['raw_RR'] or r['ours_RR']) for r in pair_rows])))
    OUT.mkdir(exist_ok=True)
    json.dump(dict(summary=summary, auc_rawonly_vs_both=aucs, scene_aucs=scene_aucs,
                   selected=selected, union=union, pairs=pair_rows),
              open(OUT / 'p1_structure.json', 'w'), indent=1)
    print(json.dumps(dict(union=union, auc=aucs), indent=1))
if __name__ == '__main__':
    main()
