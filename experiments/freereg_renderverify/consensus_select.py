"""Consensus-based selection over saved pose hypotheses.

A pose supported by several independent evidence sources (FreeReg edges at two
pruning levels, RoMa, EfficientLoFTR, and their fusions) is more likely correct
than one supported only by repeated seeds of a single source. This script
compares, on exactly the same candidates:
  render      - lowest render score (frozen baseline)
  consensus   - largest neighbourhood support (distinct sources), tie-break render
  combo       - render score minus alpha * log(1 + distinct-source support)
  combo_all   - the previous variant that counted every neighbour (kept for
                comparison; it lets several seeds of one source vote repeatedly)

Ground truth is used only for statistics and the oracle diagnostic. The chosen
pose of each pair is written separately so an independent process can load and
evaluate it (selection -> save -> load -> evaluate).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from experiments.freereg_anchor import benchmark
from experiments.freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from experiments.freereg_geometry_fusion.pilot import select_pairs
from experiments.freereg_renderverify.render_score import improved_score, load_cloud
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]


def pose_dist(Ta, Tb):
    D = np.linalg.inv(Ta) @ Tb
    ang = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
    tr = np.linalg.norm(D[:3, 3])
    return ang, tr


def support(cs, ang, trans):
    """Per-candidate support.

    sup_src: 1 for the candidate's own source plus one for every OTHER source
             that has at least one neighbour inside the pose threshold. Repeated
             seeds of one source, and duplicated entries, therefore cannot add
             votes; only cross-source agreement does.
    sup_all: raw neighbour count (previous definition).
    """
    n = len(cs)
    sup_src = np.zeros(n, int)
    sup_all = np.zeros(n, int)
    for i in range(n):
        srcs = set()
        for j in range(n):
            if i == j:
                continue
            a, d = pose_dist(cs[i]['T'], cs[j]['T'])
            if a < ang and d < trans:
                sup_all[i] += 1
                srcs.add(cs[j]['src'])
        srcs.discard(cs[i]['src'])
        sup_src[i] = 1 + len(srcs)
    return sup_src, sup_all


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['tune', 'holdout', 'novel', 'full'], required=True)
    ap.add_argument('--candidates', type=Path, required=True)
    ap.add_argument('--ang', type=float, default=5.0)
    ap.add_argument('--trans', type=float, default=0.10)
    ap.add_argument('--alpha', type=float, default=0.02)
    ap.add_argument('--alphas', default='', help='comma list; overrides --alpha')
    ap.add_argument('--arms', default='', help='comma list of candidate arms to keep')
    ap.add_argument('--datasets', default='scannet,kitti',
                    help='datasets in the frozen full-pair denominator')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--selfcheck-dup', action='store_true',
                    help='check that duplicating every candidate leaves the pick unchanged')
    ap.add_argument('--out-picks', type=Path, default=None,
                    help='per-pair arm/seed chosen by every selector')
    ap.add_argument('--out-poses', type=Path, default=None,
                    help='write the combo selection (T matrices) for independent evaluation')
    args = ap.parse_args()
    enable_pose_fix()
    cand = json.loads(args.candidates.read_text())
    from experiments.freereg_renderverify import pairset
    if args.split == 'full' and pairset.MANIFEST.is_file():
        m = pairset.load()
        keep = set(args.datasets.split(','))
        cand = {k: v for k, v in cand.items() if v['dataset'] in keep}
        cand = pairset.fill_missing(cand, m, [ds for ds in keep if ds in m])
    pairs = {}
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        for p in select_pairs(cfg, args.split):
            pairs[(ds, p.scene.name, p.key[1], p.key[2])] = (p, cfg)
    alphas = ([float(a) for a in args.alphas.split(',')] if args.alphas
              else [args.alpha])
    if args.alpha not in alphas:          # keep report and exported pose on the same rule
        alphas = alphas + [args.alpha]
    combos = ['combo' if len(alphas) == 1 else f'combo{a:g}' for a in alphas]
    methods = ('render', 'consensus', *combos, 'combo_all', 'oracle')
    res = {k: [] for k in methods}
    pose_out = {}
    picks_out = {}
    dup_changed = 0
    for key, rec in cand.items():
        ds = rec['dataset']
        if not rec['candidates']:
            for k in methods:
                res[k].append(dict(ok=False, rre=float('nan'), rte=float('nan')))
            continue
        p, cfg = pairs[(ds, rec['pair'][0], rec['pair'][1], rec['pair'][2])]
        gt = benchmark.ground_truth(p, cfg)
        rr = (cfg.eval.rr.r_thres, cfg.eval.rr.t_thres)
        stage = ROOT / f'output/freereg_da3/strict-{args.split}-{ds}'
        q = torch.load(stage / p.scene.name / 'feat' / (p.query + '.feat.pth'), map_location='cpu')
        t = torch.load(stage / p.scene.name / 'feat' / (p.target + '.feat.pth'), map_location='cpu')
        zs = np.load(q['zoe_fn']).astype(np.float64)
        K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
        Kt = np.asarray(cfg.meta.dpt_intrinsic, np.float64)
        dpt_fn = t['dpt_fn'].replace('.dense.depth.png', '.depth.png')
        cloud = load_cloud(dpt_fn, Kt, cfg.meta.dpt_scale)
        keep_arms = set(args.arms.split(',')) if args.arms else None
        cs = []
        for c in rec['candidates']:
            if keep_arms is not None and c['arm'] not in keep_arms:
                continue
            T = np.asarray(c['T'])
            if not valid_pose(T):
                continue
            rre, rte = compute_T_err(gt, T)
            sc = improved_score(T, cloud, K, zs, grid=2, tiles=4, margin=0.10,
                                viol_w=0.0, visible_only=False)['score']
            cs.append(dict(T=T, arm=c['arm'], seed=c['seed'],
                           src=c.get('src', c['arm']),
                           fallback=bool(c.get('fallback', False)),
                           render=sc, ok=bool(rre < rr[0] and rte < rr[1]),
                           rre=float(rre), rte=float(rte)))
        n = len(cs)
        if n == 0:
            for k in methods:
                res[k].append(dict(ok=False, rre=float('nan'), rte=float('nan')))
            continue
        sup_src, sup_all = support(cs, args.ang, args.trans)
        for i, c in enumerate(cs):
            c['sup_src'] = int(sup_src[i])
            c['sup_all'] = int(sup_all[i])
        pick_render = int(np.argmin([c['render'] for c in cs]))
        best_sup = sup_src.max()
        tie = [i for i in range(n) if sup_src[i] == best_sup]
        pick_cons = min(tie, key=lambda i: cs[i]['render'])
        picks = dict(render=pick_render, consensus=pick_cons)
        for a, name in zip(alphas, combos):
            score = [c['render'] - a * np.log1p(c['sup_src']) for c in cs]
            picks[name] = int(np.argmin(score))
        score_final = [c['render'] - args.alpha * np.log1p(c['sup_src']) for c in cs]
        pick_final = int(np.argmin(score_final))
        score_all = [c['render'] - alphas[0] * np.log1p(c['sup_all']) for c in cs]
        picks['combo_all'] = int(np.argmin(score_all))
        if args.selfcheck_dup:
            cs2 = cs + [dict(c) for c in cs]
            s2, _ = support(cs2, args.ang, args.trans)
            sc2 = [c['render'] - alphas[0] * np.log1p(s2[i]) for i, c in enumerate(cs2)]
            if int(np.argmin(sc2[:n])) != picks[combos[0]]:
                dup_changed += 1
        for k, idx in picks.items():
            res[k].append(cs[idx])
        okc = [c for c in cs if c['ok']]
        res['oracle'].append(min(okc, key=lambda c: c['render']) if okc
                             else dict(ok=False, rre=float('nan'), rte=float('nan')))
        if args.out_picks is not None:
            picks_out[key] = {k: dict(arm=cs[i]['arm'], seed=int(cs[i]['seed']),
                                      src=cs[i]['src']) for k, i in picks.items()}
        if args.out_poses is not None:
            best = cs[pick_final]
            pose_out[key] = dict(pair=rec['pair'], dataset=ds,
                                 T=np.asarray(best['T']).tolist(),
                                 arm=best['arm'], src=best['src'], seed=best['seed'],
                                 render=best['render'], sup_src=best['sup_src'])
        print(p.key, 'n', n, 'src_sup', best_sup,
              {k: (cs[i]['arm'], cs[i]['seed'], cs[i]['ok']) for k, i in picks.items()},
              flush=True)
    summary = {}
    for k in methods:
        ok = [x for x in res[k] if x['ok']]
        summary[k] = dict(rr=len(ok), n=len(res[k]),
                          rre=float(np.mean([x['rre'] for x in ok])) if ok else 0.0,
                          rte=float(np.mean([x['rte'] for x in ok])) if ok else 0.0)
    args.out.write_text(json.dumps(dict(summary=summary, params=dict(
        ang=args.ang, trans=args.trans, alphas=alphas,
        support='distinct-source for combo, raw neighbours for combo_all')),
        indent=1) + '\n')
    if args.out_picks is not None:
        args.out_picks.write_text(json.dumps(picks_out, indent=1) + '\n')
    if args.out_poses is not None:
        args.out_poses.write_text(json.dumps(pose_out, indent=1) + '\n')
    if args.selfcheck_dup:
        print('duplicate-insertion check: pairs whose pick changed =', dup_changed,
              '/', len(res['render']))
    print(summary)


if __name__ == '__main__':
    main()
