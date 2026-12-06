"""Diagnose the fixed 5 deg / 0.10 m cross-source support rule.

Uses only cached candidate poses and score dumps; GT `ok` is used for evaluation,
never inside the support score. Compares:
  fixed   : rot < 5 deg, trans < 0.10 m
  scaled  : rot < 5 deg, trans < 0.10 m * max(1, median_depth/2)
  soft    : Gaussian kernel with the scaled bandwidth, source-level max
  softmed : Gaussian kernel with per-pair median pairwise bandwidth
Also runs the frozen hybrid selector with each support variant.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from freereg_hybrid_weight.hybrid import DEFAULT, hybrid_pick  # noqa: E402

ROWS = {
    'scannet+kitti': 'output/matchanything/three_expert_rows_disp.json',
    '3dmatch': 'output/matchanything/three_expert_rows_3d_disp.json',
}
CANDS = {
    'scannet+kitti': 'output/matchanything/full_cand.json',
    '3dmatch': 'output/matchanything/full_cand_3dmatch.json',
}


def rot_deg(R):
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def pairwise(Ts):
    n = len(Ts)
    r = np.zeros((n, n), np.float64)
    t = np.zeros((n, n), np.float64)
    inv = [np.linalg.inv(T) for T in Ts]
    for i in range(n):
        for j in range(i + 1, n):
            D = inv[i] @ Ts[j]
            r[i, j] = r[j, i] = rot_deg(D[:3, :3])
            t[i, j] = t[j, i] = float(np.linalg.norm(D[:3, 3]))
    return r, t


def support_hard(r, t, src, rot_th, trans_th):
    n = len(src)
    out = np.ones(n, np.int64)
    for i in range(n):
        ss = set()
        for j in range(n):
            if i == j or src[j] == src[i]:
                continue
            if r[i, j] < rot_th and t[i, j] < trans_th:
                ss.add(src[j])
        out[i] = 1 + len(ss)
    return out


def support_soft(r, t, src, sr, st):
    n = len(src)
    out = np.ones(n, np.float64)
    for i in range(n):
        per = {}
        for j in range(n):
            if i == j or src[j] == src[i]:
                continue
            w = np.exp(-0.5 * (r[i, j] / sr) ** 2 - 0.5 * (t[i, j] / st) ** 2)
            per[src[j]] = max(per.get(src[j], 0.0), float(w))
        out[i] = 1.0 + sum(per.values())
    return out


def auc(score, label):
    score = np.asarray(score, float)
    label = np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind='mergesort')
    ranks = np.empty(len(allv), float)
    ranks[order] = np.arange(len(allv))
    s = allv[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) - 1) / 2.0) / (len(pos) * len(neg)))


def run(rows, cand):
    per = []
    for row in rows:
        key = row['key']
        rec = cand.get(key)
        if not rec or not rec['candidates']:
            continue
        Ts = [np.asarray(c['T'], float) for c in rec['candidates']]
        src = [str(c.get('src', c['arm'])) for c in rec['candidates']]
        ok = np.asarray(row['ok'], bool)
        if len(Ts) < 3:
            continue
        r, t = pairwise(Ts)
        depth = float(np.exp(row['log_depth']))
        scale = max(1.0, depth / 2.0)
        sup = {
            'fixed': support_hard(r, t, src, 5.0, 0.10),
            'scaled': support_hard(r, t, src, 5.0, 0.10 * scale),
            'soft': support_soft(r, t, src, 5.0, 0.10 * scale),
        }
        # data-driven bandwidth: median positive pairwise distance, floored
        rr = r[np.triu_indices(len(Ts), 1)]
        tt = t[np.triu_indices(len(Ts), 1)]
        sr = max(float(np.median(rr)), 1.0)
        st = max(float(np.median(tt)), 0.02)
        sup['softmed'] = support_soft(r, t, src, sr, st)
        rec_out = dict(key=key, ds=row['ds'], ok=ok.tolist(), sup=sup,
                       src=src, scale=scale)
        per.append(rec_out)
    return per


def summarize(per):
    out = {}
    for ds in sorted(set(x['ds'] for x in per)) + ['ALL']:
        S = per if ds == 'ALL' else [x for x in per if x['ds'] == ds]
        if not S:
            continue
        labels = np.concatenate([x['ok'] for x in S])
        rec = {}
        for name in ('fixed', 'scaled', 'soft', 'softmed'):
            score = np.concatenate([x['sup'][name] for x in S])
            rec[name] = dict(
                auc=auc(score, labels),
                correct_support2=float(np.mean([np.mean(np.asarray(x['sup'][name])[np.asarray(x['ok'])] >= 2)
                                                for x in S if np.asarray(x['ok']).any()])),
                top1=float(np.mean([int(np.asarray(x['ok'])[int(np.argmax(x['sup'][name]))])
                                    for x in S])),
            )
        out[ds] = dict(pairs=len(S), candidates=int(len(labels)),
                       true=int(labels.sum()), variants=rec)
    return out


def selector_summary(rows, cand):
    out = {}
    for ds in sorted(set(r['ds'] for r in rows)) + ['ALL']:
        R = [r for r in rows if ds == 'ALL' or r['ds'] == ds]
        res = {k: 0 for k in ('fixed', 'scaled', 'soft', 'softmed')}
        n = 0
        for row in R:
            rec = cand.get(row['key'])
            if not rec or not rec['candidates']:
                continue
            Ts = [np.asarray(c['T'], float) for c in rec['candidates']]
            src = [str(c.get('src', c['arm'])) for c in rec['candidates']]
            ok = np.asarray(row['ok'], bool)
            if len(Ts) < 3:
                continue
            r, t = pairwise(Ts)
            depth = float(np.exp(row['log_depth']))
            scale = max(1.0, depth / 2.0)
            variants = {
                'fixed': support_hard(r, t, src, 5.0, 0.10),
                'scaled': support_hard(r, t, src, 5.0, 0.10 * scale),
                'soft': support_soft(r, t, src, 5.0, 0.10 * scale),
            }
            rr = r[np.triu_indices(len(Ts), 1)]
            tt = t[np.triu_indices(len(Ts), 1)]
            variants['softmed'] = support_soft(r, t, src, max(float(np.median(rr)), 1.0),
                                               max(float(np.median(tt)), 0.02))
            n += 1
            for k, s in variants.items():
                row2 = dict(row)
                row2['sup'] = np.asarray(s, float).tolist()
                j, _ = hybrid_pick(row2, dict(DEFAULT, support_w=0.02))
                res[k] += int(ok[j])
        out[ds] = dict(pairs=n, success=res)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='output/freereg_hybrid_weight/pose_support_diag.json')
    args = ap.parse_args()
    payload = {}
    all_per = []
    for name, rows_path in ROWS.items():
        rows = json.loads((ROOT / rows_path).read_text())
        cand = json.loads((ROOT / CANDS[name]).read_text())
        per = run(rows, cand)
        all_per += per
        payload[name] = dict(diagnostic=summarize(per),
                             selector=selector_summary(rows, cand))
    payload['selector_all'] = selector_summary(
        json.loads((ROOT / ROWS['scannet+kitti']).read_text())
        + json.loads((ROOT / ROWS['3dmatch']).read_text()),
        {**json.loads((ROOT / CANDS['scannet+kitti']).read_text()),
         **json.loads((ROOT / CANDS['3dmatch']).read_text())})
    payload['diagnostic_all'] = summarize(all_per)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1) + '\n')
    print(json.dumps(payload, indent=1))


if __name__ == '__main__':
    main()
