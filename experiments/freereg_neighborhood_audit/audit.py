"""Read-only audit: original candidate scores plus UV-neighborhood support.

No ground truth, no pose, no label is read or written here. The original
matcher, keypoint set, depth-valid candidate mask and squared-distance score
are reproduced exactly; the only addition is the count of nearby original
mutual edges around each stored candidate.

Training: none. This imports the original ``pipeline`` unchanged.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from experiments.freereg_anchor import benchmark
from pipeline.gen_match import pipeline_match
from .cohorts import COHORTS, ROOT, assert_original_failures

RGB, DEPTH = ['rgb_df', 'rgb_gf'], ['dpt_df', 'dpt_gf']
K_NEIGH = 8        # neighbors per side, frozen
K_STORE = 20       # store enough for the predeclared K=5/10/20 readout
SCORE_BAND = 1.2   # frozen ambiguity band; applied only in evaluate.py
SEED = 20261130


def load_frame(stage, scene, frame):
    fn = stage / scene / 'feat' / (frame + '.feat.pth')
    item = torch.load(fn, map_location='cpu')
    # feature_pca_and_aggregate resolves the shared per-pair PCA cache from here
    item['to_fn'] = str(fn)
    return item


def squared_distances(a, b):
    parts = []
    for lo in range(0, a.shape[0], 32):
        diff = a[lo:lo + 32, None, :] - b[None, :, :]
        parts.append(diff.pow(2).sum(-1))
    return torch.cat(parts)


def mutual_edges(scores):
    nn_t = scores.argmin(1)
    nn_s = scores.argmin(0)
    return nn_t, nn_s[nn_t] == torch.arange(scores.shape[0])


def knn_uv(uv, k):
    d = torch.cdist(torch.as_tensor(uv, dtype=torch.float32),
                    torch.as_tensor(uv, dtype=torch.float32))
    d.fill_diagonal_(float('inf'))
    return d.topk(min(k, len(uv) - 1), largest=False).indices.numpy()


def support(edges, src_nn, tgt_nn, i, j, k2):
    total = 0
    for ii in src_nn[i]:
        if ii == i:
            continue
        for jj in tgt_nn[j]:
            if jj == j:
                continue
            total += (int(ii), int(jj)) in edges
    return total / k2


def audit_pair(cfg, stage, pair, seed):
    base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    s = load_frame(stage, pair.scene.name, pair.query)
    t = load_frame(stage, pair.scene.name, pair.target)
    sf, tf = base.feature_pca_and_aggregate(s, t, pair.query, pair.target)
    fused = [base.feature_merge_on_kpts(sf, s, 'rgb'),
             base.feature_merge_on_kpts(tf, t, 'dpt')]
    smask = base.match_mask('rgb', s)
    tmask = base.match_mask('dpt', t)
    src_feat, tgt_feat = fused[0][smask], fused[1][tmask]
    if len(smask) != s['rgb_kpts_uv'].shape[0] or np.any(smask != np.arange(len(smask))):
        raise ValueError('expected the identity source mask for this diagnostic')

    scores = squared_distances(src_feat, tgt_feat)
    nn_t, mutual = mutual_edges(scores)
    edges = {(int(i), int(nn_t[i])) for i in np.where(mutual.numpy())[0]}

    # Reproduction check against the untouched original matcher.
    pps = base.feature_match(s, t, *fused)
    original = set(map(tuple, pps.tolist()))
    if original != {(i, int(tmask[j])) for i, j in edges}:
        raise ValueError('mutual edges differ from the original matcher')

    src_nn = knn_uv(s['rgb_kpts_uv'], K_NEIGH)
    tgt_nn = knn_uv(t['dpt_kpts_uv'][tmask], K_NEIGH)
    k2 = float(min(K_NEIGH, len(smask) - 1) * min(K_NEIGH, len(tmask) - 1))
    if k2 <= 0:
        raise ValueError('empty neighborhood')
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(tmask))
    edges_perm = {(int(i), int(perm[j])) for i, j in edges}

    top = scores.topk(K_STORE, dim=1, largest=False)
    queries = []
    for i in range(scores.shape[0]):
        row = []
        for j, d in zip(top.indices[i].tolist(), top.values[i].tolist()):
            row.append(dict(j=int(j), score=float(d),
                            support=support(edges, src_nn, tgt_nn, i, j, k2),
                            support_perm=support(edges_perm, src_nn, tgt_nn, i, j, k2)))
        queries.append(dict(i=i, top=row))
    return dict(scene=pair.scene.name, query=pair.query, target=pair.target,
                n_src=int(len(smask)), n_tgt_eligible=int(len(tmask)),
                n_mutual=len(edges), k_neigh=K_NEIGH, k_store=K_STORE,
                queries=queries)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cohort', choices=sorted(COHORTS), required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out = args.out.resolve()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)

    records = []
    for dataset, stage, metrics, keys in COHORTS[args.cohort]:
        assert_original_failures(ROOT / metrics, keys)
        cfg = gen_config(str(ROOT / 'config' / (dataset + '.yaml')))
        index = {p.key: p for p in benchmark.pairs(cfg)}
        for scene, query, target in keys:
            pair = index[(scene, query, target)]
            record = audit_pair(cfg, ROOT / stage, pair, SEED)
            record.update(dataset=dataset, stage=stage, source_metrics=metrics)
            records.append(record)
            print(f"{dataset} {scene} {query}->{target}: "
                  f"{record['n_mutual']} mutual edges", flush=True)
    (args.out / 'candidates.json').write_text(json.dumps(dict(
        cohort=args.cohort, score_band=SCORE_BAND, seed=SEED,
        pairs=records), separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
