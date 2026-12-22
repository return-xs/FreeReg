"""Offline descriptive test of the premise: are texture-rich scenes where the
structure field fails? Uses source RGB texture proxies and frozen formal D1-D
rows only; no inference/selection/GT in any method path."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.stats import rankdata

ROOT = Path('/home/data/return/paper_exam/FreeReg')


def proxy(rgb_path):
    im = np.asarray(Image.open(rgb_path).convert('L'), dtype=np.float32)
    gx = im[:, 1:] - im[:, :-1]; gy = im[1:, :] - im[:-1, :]
    g = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)
    hist = np.histogram(im, bins=32, range=(0, 256))[0].astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    return dict(grad_mean=float(g.mean()), grad_std=float(g.std()), intensity_std=float(im.std()), entropy=ent)


def auc_score(scores, labels):
    s = np.asarray(scores, float); y = np.asarray(labels, int)
    if not (y == 1).any() or not (y == 0).any():
        return None
    pos = s[y == 1]; neg = s[y == 0]
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 3 or np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return None
    ra = rankdata(a); rb = rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def partial_spearman(x, y, z):
    """Standard partial Spearman: residualize ranks on covariates z (1D or 2D)."""
    x = np.asarray(x, float); y = np.asarray(y, float); z = np.asarray(z, float)
    rx = rankdata(x); ry = rankdata(y)
    if z.ndim == 1:
        A = np.stack([np.ones_like(z), z], 1)
    else:
        A = np.column_stack([np.ones(len(z)), z])
    if np.std(rx) <= 1e-12 or np.std(ry) <= 1e-12:
        return None
    bx, *_ = np.linalg.lstsq(A, rx, rcond=None)
    by, *_ = np.linalg.lstsq(A, ry, rcond=None)
    ex = rx - A @ bx; ey = ry - A @ by
    if np.std(ex) <= 1e-12 or np.std(ey) <= 1e-12:
        return None
    return float(np.corrcoef(ex, ey)[0, 1])


def design_scene_overlap(scenes, overlap):
    scs = sorted(set(scenes))
    cols = [np.asarray(overlap, float)]
    for sc in scs[1:]:
        cols.append(np.array([1.0 if s == sc else 0.0 for s in scenes]))
    return np.column_stack(cols)


def eval_ds(ds, manifest, formal):
    man = {r['pair_id']: r for r in json.load(open(manifest))['pairs']}
    rows = json.load(open(formal))['rows']
    cache = {}
    recs = []
    for r in rows:
        pid = r['pair_id']; row = man[pid]
        rgb = row['source_rgb']
        if rgb not in cache:
            cache[rgb] = proxy(rgb)
        tx = cache[rgb]
        sel = int(r['branches']['new_multiev']['metric']['RR'])
        oc = r['proposal_coverage']['new_bank_14']; oracle = int(oc['oracle_RR1'])
        recs.append(dict(pair_id=pid, scene=r['scene'], selected_RR=sel, oracle_RR1=oracle,
                         selection_failure=int(oracle == 1 and sel == 0),
                         overlap=float(row.get('overlap', 0.0)), **tx))
    out = dict(dataset=ds, n_pairs=len(recs), n_unique_source=len(cache))
    for key in ('grad_mean', 'grad_std', 'intensity_std', 'entropy'):
        vals = np.array([x[key] for x in recs], float)
        sel = np.array([x['selected_RR'] for x in recs], int)
        oracle = np.array([x['oracle_RR1'] for x in recs], int)
        sf = np.array([x['selection_failure'] for x in recs], int)
        ov = np.array([x['overlap'] for x in recs], float)
        m = oracle == 1
        rec = dict(
            mean=float(vals.mean()), median=float(np.median(vals)),
            auc_texture_predict_selected_RR=auc_score(vals, sel),
            auc_texture_predict_oracle_RR1=auc_score(vals, oracle),
            spearman_texture_vs_selected_RR=spearman(vals, sel),
            spearman_texture_vs_oracle=spearman(vals, oracle),
            partial_spearman_texture_vs_selected_RR_given_overlap=partial_spearman(vals, sel, ov),
            partial_spearman_texture_vs_selected_RR_given_scene_overlap=partial_spearman(
                vals, sel, design_scene_overlap([x['scene'] for x in recs], ov)),
            auc_texture_predict_selection_failure_given_oracle=auc_score(vals[m], sf[m]),
            partial_spearman_texture_vs_selection_failure_given_oracle_overlap=partial_spearman(vals[m], sf[m], ov[m]),
            partial_spearman_texture_vs_selection_failure_given_scene_overlap=partial_spearman(
                vals[m], sf[m], design_scene_overlap([x['scene'] for x in recs if x['oracle_RR1'] == 1], ov[m])))
        # scene-internal association
        sc_sr = []; sc_auc = []; sc_sf_auc = []
        for sc in sorted(set(x['scene'] for x in recs)):
            sub = [x for x in recs if x['scene'] == sc]
            if len(sub) < 4: continue
            sv = np.array([x[key] for x in sub]); ss = np.array([x['selected_RR'] for x in sub])
            so = np.array([x['oracle_RR1'] for x in sub]); sfv = np.array([x['selection_failure'] for x in sub])
            sp = spearman(sv, ss)
            if sp is not None: sc_sr.append(sp)
            a = auc_score(sv, ss)
            if a is not None: sc_auc.append(a)
            if so.sum() > 0:
                a2 = auc_score(sv[so == 1], sfv[so == 1])
                if a2 is not None: sc_sf_auc.append(a2)
        rec['within_scene_spearman_texture_vs_selected_RR_mean'] = float(np.mean(sc_sr)) if sc_sr else None
        rec['within_scene_spearman_n_scenes'] = len(sc_sr)
        rec['within_scene_auc_texture_vs_selected_RR_mean'] = float(np.mean(sc_auc)) if sc_auc else None
        rec['within_scene_auc_texture_vs_selection_failure_mean'] = float(np.mean(sc_sf_auc)) if sc_sf_auc else None
        qs = np.quantile(vals, np.linspace(0, 1, 6))
        bins = np.clip(np.searchsorted(qs[1:-1], vals, side='right'), 0, 4)
        rec['quintiles'] = [dict(bin=i, n=int((bins == i).sum()),
                                 selected_RR=float(sel[bins == i].mean()) if (bins == i).any() else None,
                                 oracle_RR1=float(oracle[bins == i].mean()) if (bins == i).any() else None,
                                 selection_failure_given_oracle=float(sf[m & (bins == i)].mean()) if (m & (bins == i)).any() else None)
                            for i in range(5)]
        out[key] = rec
    per_scene = {}
    for sc in sorted(set(x['scene'] for x in recs)):
        sub = [x for x in recs if x['scene'] == sc]
        per_scene[sc] = dict(n=len(sub),
                             grad_mean=float(np.mean([x['grad_mean'] for x in sub])),
                             entropy=float(np.mean([x['entropy'] for x in sub])),
                             selected_RR=float(np.mean([x['selected_RR'] for x in sub])),
                             oracle_RR1=float(np.mean([x['oracle_RR1'] for x in sub])))
    out['per_scene'] = per_scene
    out['rows'] = recs
    return out


def main():
    out = {}
    for ds, man, formal in [
        ('7scenes', ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json',
         ROOT / 'output/freereg_swapview/full_eval_d1d_7s.json'),
        ('scannet', ROOT / 'output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json',
         ROOT / 'output/freereg_swapview/full_eval_d1d_scannet.json')]:
        out[ds] = eval_ds(ds, man, formal)
    # pilot SAM3 count relation (if pilot results exist)
    p = ROOT / 'output/freereg_instancefield/pilot_results.json'
    if p.exists():
        pr = json.load(open(p))['rows']
        for ds in ('7scenes', 'scannet'):
            sub = [r for r in pr if r['dataset'] == ds]
            if sub:
                cnt = np.array([r['sam3']['raw_query_count'] for r in sub], float)
                sel = np.array([r['selected_RR'] for r in sub], int)
                orc = np.array([r['oracle'] for r in sub], int)
                out.setdefault('pilot_sam3_count', {})[ds] = dict(
                    n=len(sub), mean_count=float(cnt.mean()),
                    auc_count_selected_RR=auc_score(cnt, sel),
                    auc_count_oracle_RR1=auc_score(cnt, orc),
                    note='raw_query_count is number of raw SAM3 query slots (200/prompt), NOT instance count; proxy only')
    outp = ROOT / 'output/freereg_instancefield/texture_premise_diag.json'
    json.dump(out, open(outp, 'w'), indent=1)
    print('SAVED', outp)
    for ds in ('7scenes', 'scannet'):
        o = out[ds]
        print('\n', ds, 'n', o['n_pairs'], 'unique source', o['n_unique_source'])
        for k in ('grad_mean', 'entropy'):
            print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in o[k].items() if kk != 'quintiles'})
            print(' quintiles', [(b['n'], round(b['selected_RR'], 3) if b['selected_RR'] is not None else None,
                                  round(b['selection_failure_given_oracle'], 3) if b['selection_failure_given_oracle'] is not None else None) for b in o[k]['quintiles']])


if __name__ == '__main__':
    main()
