"""Independent scorer: label audited candidates with dataset truth, compare support.

Reads only candidate indices/scores/supports from audit.py's output, plus the
dataset's evaluation depth and pose. Never feeds truth back into the audit.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from experiments.freereg_anchor import benchmark
from pipeline.gen_eval import pipeline_eval
from pipeline.gen_match import pipeline_match
from .cohorts import ROOT

RGB, DEPTH = ['rgb_df', 'rgb_gf'], ['dpt_df', 'dpt_gf']
KS = (5, 10, 20)


def load_frame(stage, scene, frame):
    fn = stage / scene / 'feat' / (frame + '.feat.pth')
    item = torch.load(fn, map_location='cpu')
    item['to_fn'] = str(fn)
    return item


def label_pair(record, cfg):
    pair = {p.key: p for p in benchmark.pairs(cfg)}[
        (record['scene'], record['query'], record['target'])]
    stage = ROOT / record['stage']
    s = load_frame(stage, pair.scene.name, pair.query)
    t = load_frame(stage, pair.scene.name, pair.target)
    suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
    for item, frame, side, label in ((s, pair.query, 'rgb', '.color.gtd.png'),
                                     (t, pair.target, 'dpt', '.depth.gtd.png')):
        fn = pair.path(frame, label)
        item[side + '_gtd'] = benchmark.read_depth(
            fn if fn.is_file() else pair.path(frame, suffix), cfg.meta.dpt_scale)
    scorer = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
    src_xyz, src_eval = scorer.eval_mask('rgb', s)
    dst_xyz, dst_eval = scorer.eval_mask('dpt', t)
    gt = benchmark.ground_truth(pair, cfg)
    predicted = src_xyz @ gt[:3, :3].T + gt[:3, 3]
    thres = cfg.eval.ir.thres
    base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    tmask = base.match_mask('dpt', t)
    if len(base.match_mask('rgb', s)) != s['rgb_kpts_uv'].shape[0]:
        raise ValueError('source mask is not the identity here')
    if len(tmask) != record['n_tgt_eligible']:
        raise ValueError('target eligibility differs from the audit')
    return src_eval, dst_eval, predicted, dst_xyz, tmask, thres


def compare(record, src_eval, dst_eval, predicted, dst_xyz, tmask, thres, band):
    rows = {k: dict(evaluable=0, unevaluable=0, coverage_fail=0, unambiguous=0,
                    comparisons=0, wins=0, losses=0, ties=0,
                    perm_wins=0, perm_losses=0, perm_ties=0,
                    swappable=0, swappable_wins=0, swappable_losses=0,
                    band_candidates=0,
                    true_support=0.0, false_support=0.0, zero_support=0, candidates=0)
            for k in KS}
    for query in record['queries']:
        i = query['i']
        labels = {}
        for cand in query['top']:
            j = tmask[cand['j']]
            if src_eval[i] and dst_eval[j]:
                labels[cand['j']] = bool(
                    np.linalg.norm(predicted[i] - dst_xyz[j]) < thres)
        if not src_eval[i]:
            for k in KS:
                rows[k]['unevaluable'] += 1
            continue
        for k in KS:
            row = rows[k]
            row['evaluable'] += 1
            cands = [c for c in query['top'][:k] if c['j'] in labels]
            trues = [c for c in cands if labels[c['j']]]
            if not trues:
                row['coverage_fail'] += 1
                continue
            t_star = min(trues, key=lambda c: c['score'])
            band_false = [c for c in cands
                          if not labels[c['j']] and c['score'] <= band * t_star['score']]
            if not band_false:
                row['unambiguous'] += 1
                continue
            f_star = min(band_false, key=lambda c: c['score'])
            row['band_candidates'] += len(band_false)
            row['comparisons'] += 1
            row['candidates'] += 1
            row['true_support'] += t_star['support']
            row['false_support'] += f_star['support']
            row['zero_support'] += int(t_star['support'] == 0 and f_star['support'] == 0)
            if t_star['support'] > f_star['support']:
                row['wins'] += 1
            elif t_star['support'] < f_star['support']:
                row['losses'] += 1
            else:
                row['ties'] += 1
            if t_star['support_perm'] > f_star['support_perm']:
                row['perm_wins'] += 1
            elif t_star['support_perm'] < f_star['support_perm']:
                row['perm_losses'] += 1
            else:
                row['perm_ties'] += 1
            if f_star['score'] < t_star['score']:
                row['swappable'] += 1
                if t_star['support'] > f_star['support']:
                    row['swappable_wins'] += 1
                elif t_star['support'] < f_star['support']:
                    row['swappable_losses'] += 1
    return rows


def decision(row):
    decided = row['wins'] + row['losses']
    perm_decided = row['perm_wins'] + row['perm_losses']
    if row['comparisons'] < 20:
        return 'insufficient'
    win = row['wins'] / decided if decided else 0.5
    # Undefined (too few decided) permutation comparisons must stay neutral, not 0.
    perm = row['perm_wins'] / perm_decided if perm_decided >= 20 else 0.5
    if row['wins'] > row['losses'] and win - perm >= 0.10:
        return 'discriminative'
    return 'not_discriminative'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--audit', type=Path, required=True, help='directory with candidates.json')
    args = ap.parse_args()
    data = json.loads((args.audit / 'candidates.json').read_text())
    band = data['score_band']
    per_pair, scenes = [], {}
    for record in data['pairs']:
        cfg = gen_config(str(ROOT / 'config' / (record['dataset'] + '.yaml')))
        rows = compare(record, *label_pair(record, cfg), band)
        per_pair.append(dict(dataset=record['dataset'], scene=record['scene'],
                             query=record['query'], target=record['target'], by_k=rows))
        for k in KS:
            key = (record['dataset'], record['scene'], k)
            agg = scenes.setdefault(key, {name: 0 for name in rows[k]})
            for name, value in rows[k].items():
                agg[name] += value
    summary = []
    for (dataset, scene, k), row in sorted(scenes.items()):
        summary.append(dict(dataset=dataset, scene=scene, k=k, **row,
                            perm_decided=row['perm_wins'] + row['perm_losses'],
                            decision=decision(row)))
    result = dict(cohort=data['cohort'], score_band=band, k_neigh=data['pairs'][0]['k_neigh'],
                  summary=summary, samples=per_pair)
    (args.audit / 'metrics.json').write_text(json.dumps(result, indent=1) + '\n')
    for row in summary:
        if row['k'] != 10:
            continue
        decided = row['wins'] + row['losses']
        perm_decided = row['perm_wins'] + row['perm_losses']
        print(f"{row['dataset']:8s} {row['scene']:40s} K=10 "
              f"eval={row['evaluable']:4d} cover_fail={row['coverage_fail']:4d} "
              f"cmp={row['comparisons']:4d} W/L/T={row['wins']}/{row['losses']}/{row['ties']} "
              f"win={(row['wins']/decided if decided else float('nan')):.3f} "
              f"perm_win={(row['perm_wins']/perm_decided if perm_decided else float('nan')):.3f} "
              f"swap={row['swappable']} swapW={row['swappable_wins']} "
              f"-> {row['decision']}")


if __name__ == '__main__':
    main()
