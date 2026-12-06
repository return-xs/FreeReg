"""IR / FMR / RR / RRE / RTE for every selector, using the benchmark's own scoring.

Each method's chosen candidate is resolved to its evidence source, the source's
correspondences are rebuilt (FreeReg edges, tau=0.2 edges, matcher edges, or the
fused union), and `freereg_anchor.benchmark.scores` computes the official
metrics: IR = share of correspondences whose GT-projected 3D distance is below
the dataset threshold; FMR = IR > 0.05; RR = RRE/RTE within thresholds; RRE/RTE
are reported over successful pairs only (and over all pairs with a pose).
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from experiments.freereg_anchor import benchmark
from experiments.freereg_da3.pose_fix import enable as enable_pose_fix
from experiments.freereg_geometry_fusion.pilot import RGB, DEPTH, select_pairs
from experiments.freereg_renderverify.candidates import matcher_edges
from experiments.freereg_scale_prune.scale_prune import prune_edges
from pipeline.gen_match import pipeline_match
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'output/freereg_da3/strict-{split}-{ds}'


def _read_depth(path, scale):
    from PIL import Image
    return np.array(Image.open(path)).astype(np.float64) / float(scale)


def _pair_depths(pair, cfg):
    qpath = pair.path(pair.query, '.color.gtd.png')
    tpath = pair.path(pair.target, '.depth.gtd.png')
    suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
    if not qpath.is_file():
        qpath = pair.path(pair.query, suffix)
    if not tpath.is_file():
        tpath = pair.path(pair.target, suffix)
    return _read_depth(qpath, cfg.meta.dpt_scale), _read_depth(tpath, cfg.meta.dpt_scale)


def _backproject(uv, z, K):
    return np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * z,
                     (uv[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)


def ir_of(uv, tuv, qa, ta, gt, cfg):
    """Official IR/IN on the given correspondence set.

    IR is the fraction of matches whose GT-projected 3D distance is below the
    dataset threshold; IN is the number of such inliers. Both are evaluated
    only on matches where both GT depth maps are valid.
    """
    za = qa[uv[:, 1], uv[:, 0]]
    zb = ta[tuv[:, 1], tuv[:, 0]]
    lo, hi = cfg.eval.mask.min, cfg.eval.mask.max
    ok = (za > lo) & (za < hi) & (zb > lo) & (zb < hi)
    if not ok.any():
        return 0.0, 0
    a = _backproject(uv[ok], za[ok], np.asarray(cfg.meta.rgb_intrinsic, float))
    b = _backproject(tuv[ok], zb[ok], np.asarray(cfg.meta.dpt_intrinsic, float))
    fitted = a @ gt[:3, :3].T + gt[:3, 3]
    inl = np.linalg.norm(fitted - b, axis=1) < cfg.eval.ir.thres
    return float(inl.mean()), int(inl.sum())


def _in_bounds(uv, w, h):
    return ((uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h))


def load_feats(split, ds, scene, q, t):
    stage = ROOT / STAGE.format(split=split, ds=ds)
    s = torch.load(stage / scene / 'feat' / (q + '.feat.pth'), map_location='cpu')
    t_ = torch.load(stage / scene / 'feat' / (t + '.feat.pth'), map_location='cpu')
    for it, fr in ((s, q), (t_, t)):
        it['to_fn'] = str(stage / scene / 'feat' / (fr + '.feat.pth'))
    return s, t_


def tau_edges(cfg, s, t, pair, tau=0.2):
    pm = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    sf, tf = pm.feature_pca_and_aggregate(s, t, pair.query, pair.target)
    fused = [pm.feature_merge_on_kpts(sf, s, 'rgb'),
             pm.feature_merge_on_kpts(tf, t, 'dpt')]
    pps = pm.feature_match(s, t, *fused)
    kept, _, _ = prune_edges(pps, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'], tau=tau, seed=2929)
    su = np.asarray(s['rgb_kpts_uv'])[kept[:, 0]].astype(float)
    tu = np.asarray(t['dpt_kpts_uv'])[kept[:, 1]].astype(float)
    return su, tu


def method_edges(src, arm, cfg, pair, rec, cache, tuned, feats):
    """Return (source uv, target uv) of the correspondences actually solved on.

    `src` is the effective evidence source saved with the candidate: a fused
    solve that fell back to FreeReg edges has src='fr', so its IR is measured
    on the FreeReg edges, not on a reconstructed union.
    """
    if src in ('fr',):
        return np.asarray(rec['su'], float), np.asarray(rec['tu'], float)
    if src.startswith('fr_tau'):
        tau = float(src[6:])
        # caches built for the full run already store the tau=0.2 edges
        if abs(tau - 0.2) < 1e-9 and rec.get('su02') is not None:
            return np.asarray(rec['su02'], float), np.asarray(rec['tu02'], float)
        s, t = feats
        return tau_edges(cfg, s, t, pair, tau=tau)
    if src in ('roma', 'eloftr'):
        name = src
        p = tuned[name]
        u0, u1, _, _ = matcher_edges(cache[name], name, p['conf'], p['cap'])
        return u0, u1
    if src.startswith('fuse_'):
        name = arm[5:]
        p = tuned[name]
        u0, u1, _, _ = matcher_edges(cache[name], name, p['conf'], p['cap'])
        su = np.asarray(rec['su'], float)
        tu = np.asarray(rec['tu'], float)
        return np.vstack([su, u0]), np.vstack([tu, u1])
    raise ValueError('unknown source ' + src)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['tune', 'holdout', 'novel', 'full'], required=True)
    ap.add_argument('--candidates', type=Path, required=True)
    ap.add_argument('--eval', type=Path, required=True,
                    help='rv_eval_*_fix2.json (picks for sparse/naive/improved/baselines)')
    ap.add_argument('--picks', type=Path, required=True,
                    help='rv_picks_*.json (picks for render/consensus/combo)')
    ap.add_argument('--methods', default='',
                    help='comma list; default is the full benchmark set')
    ap.add_argument('--datasets', default='scannet,kitti',
                    help='datasets in the frozen full-pair denominator')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cache-roma', type=Path, default=None)
    ap.add_argument('--cache-eloftr', type=Path, default=None)
    args = ap.parse_args()
    enable_pose_fix()
    from experiments.freereg_roma_fuse.pipeline import CONFIG as TUNED
    cand = json.loads(args.candidates.read_text())
    from experiments.freereg_renderverify import pairset
    if args.split == 'full' and pairset.MANIFEST.is_file():
        m = pairset.load()
        keep = set(args.datasets.split(','))
        cand = {k: v for k, v in cand.items() if v['dataset'] in keep}
        cand = pairset.fill_missing(cand, m, [ds for ds in keep if ds in m])
    ev = json.loads(args.eval.read_text())['rows']
    picks = json.loads(args.picks.read_text())
    caches = {}
    for name, override in (('roma', args.cache_roma), ('eloftr', args.cache_eloftr)):
        path = override or (ROOT / f'output/matchanything/strict_{args.split}_cache_{name}.pkl')
        with open(path, 'rb') as f:
            caches[name] = pickle.load(f)
    pairs = {}
    for ds in args.datasets.split(','):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        for p in select_pairs(cfg, args.split):
            pairs[(ds, p.scene.name, p.key[1], p.key[2])] = (p, cfg)
    if args.methods:
        methods = args.methods.split(',')
    else:
        methods = ['fr_s0', 'fuse_roma_s0', 'fuse_eloftr_s0', 'sparse', 'sparse_fair',
                   'naive', 'improved', 'render', 'consensus', 'combo']
    rows = {m: [] for m in methods}
    mismatch = 0
    for key, rec in cand.items():
        ds, scene, q, t = key.split('|')
        p, cfg = pairs[(ds, scene, q, t)]
        # locate the cache record for this pair
        if not rec['candidates']:
            for m_ in methods:
                rows[m_].append(dict(ds=ds, ir=0.0, inl=0, fmr=False, rr=False,
                                     rre_deg=None, rte_m=None, missing=True))
            continue
        by_pair = {n: {(ds, tuple(r['pair'])): r for r in caches[n][ds]} for n in caches}
        rr_cache = {n: by_pair[n][(ds, (scene, q, t))] for n in caches}
        feats = None
        qa = ta = None
        for m in methods:
            src = None
            if m in ev[key]['methods']:
                src = ev[key]['methods'][m]
            elif key in picks and m in picks[key]:
                src = picks[key][m]
            if src is None:
                rows[m].append(dict(ds=ds, ir=0.0, inl=0, fmr=False, rr=False,
                                    rre_deg=None, rte_m=None, missing=True))
                continue
            arm, seed = src['arm'], int(src['seed'])
            hit = [c for c in rec['candidates'] if c['arm'] == arm and c['seed'] == seed]
            if not hit:
                rows[m].append(dict(ds=ds, ir=0.0, inl=0, fmr=False, rr=False,
                                    rre_deg=None, rte_m=None, missing=True))
                continue
            T = np.asarray(hit[0]['T'], np.float64)
            eff = hit[0].get('src', arm)
            if eff.startswith('fr_tau') and feats is None:
                feats = load_feats(args.split, ds, scene, q, t)
            uv, tuv = method_edges(eff, arm, cfg, p, rr_cache['roma'], rr_cache, TUNED, feats)
            uv = np.round(uv).astype(int)
            tuv = np.round(tuv).astype(int)
            w, h = cfg.meta.rgb_size
            dw, dh = cfg.meta.dpt_size
            ok = _in_bounds(uv, w, h) & _in_bounds(tuv, dw, dh)
            uv, tuv = uv[ok], tuv[ok]
            if qa is None:
                qa, ta = _pair_depths(p, cfg)
            gt = benchmark.ground_truth(p, cfg)
            ir, inl = ir_of(uv, tuv, qa, ta, gt, cfg)
            rre_, rte_ = compute_T_err(gt, T)
            rr_ = bool(rre_ < cfg.eval.rr.r_thres and rte_ < cfg.eval.rr.t_thres)
            row = dict(ir=ir, inl=inl, fmr=bool(ir > 0.05), rr=rr_,
                       rre_deg=float(rre_), rte_m=float(rte_))
            row['ds'] = ds
            if m in ('sparse', 'sparse_fair', 'naive', 'improved', 'fr_s0'):
                if bool(row['rr']) != bool(ev[key]['methods'][m]['rr']):
                    mismatch += 1
            rows[m].append(row)
    summary = {}
    for m in methods:
        sub = rows[m]
        got = [r for r in sub if r['rre_deg'] is not None]
        ok = [r for r in sub if r['rr']]
        posed_ir = [r for r in sub if not r.get('missing')]
        summary[m] = dict(
            n=len(sub), ir=float(np.mean([r['ir'] for r in sub])),
            inl=float(np.mean([r['inl'] for r in posed_ir])) if posed_ir else None,
            fmr=float(np.mean([bool(r['fmr']) for r in sub])),
            ir_present=float(np.mean([r['ir'] for r in posed_ir])) if posed_ir else None,
            fmr_present=float(np.mean([bool(r['fmr']) for r in posed_ir])) if posed_ir else None,
            n_present=len(posed_ir),
            rr=len(ok),
            rre=float(np.mean([r['rre_deg'] for r in ok])) if ok else 0.0,
            rte=float(np.mean([r['rte_m'] for r in ok])) if ok else 0.0,
            rre_all=float(np.mean([r['rre_deg'] for r in got])) if got else 0.0,
            rte_all=float(np.mean([r['rte_m'] for r in got])) if got else 0.0,
            posed=len(got))
    by_ds = {}
    for m in methods:
        for ds in sorted({r['ds'] for r in rows[m]}):
            sub = [r for r in rows[m] if r['ds'] == ds]
            ok = [r for r in sub if r['rr']]
            posed = [r for r in sub if not r.get('missing')]
            by_ds.setdefault(ds, {})[m] = dict(
                n=len(sub), ir=float(np.mean([r['ir'] for r in sub])),
                inl=float(np.mean([r['inl'] for r in posed])) if posed else None,
                fmr=float(np.mean([bool(r['fmr']) for r in sub])),
                ir_present=float(np.mean([r['ir'] for r in posed])) if posed else None,
                fmr_present=float(np.mean([bool(r['fmr']) for r in posed])) if posed else None,
                rr=len(ok),
                rre=float(np.mean([r['rre_deg'] for r in ok])) if ok else None,
                rte=float(np.mean([r['rte_m'] for r in ok])) if ok else None)
    print('RR mismatches vs evaluate.py:', mismatch)
    for m in methods:
        s = summary[m]
        print('%-16s IR %.3f FMR %.3f RR %2d/%d RRE %.2f RTE %.3f' %
              (m, s['ir'], s['fmr'], s['rr'], s['n'], s['rre'], s['rte']))
    args.out.write_text(json.dumps(dict(all=summary, by_dataset=by_ds), indent=1) + '\n')
    for ds in by_ds:
        print('--', ds)
        for m in methods:
            v = by_ds[ds][m]
            print('%-16s IR %.3f (present %.3f) IN %.1f FMR %.3f RR %2d/%d RRE %s RTE %s' %
                  (m, v['ir'], v['ir_present'] or 0, v['inl'] or 0, v['fmr'], v['rr'], v['n'],
                   '%.2f' % v['rre'] if v['rre'] is not None else '--',
                   '%.3f' % v['rte'] if v['rte'] is not None else '--'))


if __name__ == '__main__':
    main()
