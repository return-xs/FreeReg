"""Parity audit: Anchor-D5 selector scores equal direct TF-Global D5 composite scoring.

No GT is read. For dev56 pairs this compares score_candidates_d5 against a direct
reconstruction of continuous_global.solve_continuous's D5 formula using the same
declared representation caches and the same explicit constants.
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest
from experiments.freereg_swapview.anchor_d5_selector import (
    D5_OBJ_SEARCH, D5_OBJ_SEL, D5_SEARCH_WEIGHT, D5_SG, D5_ST,
    make_d5_objectives, score_candidates_d5, candidate_rotvec_translation,
)
from experiments.freereg_coarsepose.continuous_global import ContinuousObjective

man = load_manifest('7scenes')
ids = [r['pair_id'] for r in json.load(open(ROOT / 'output/freereg_swapview/independent_pairs.json'))['pairs']]
sp_rows = {r['pair_id']: r for r in json.load(open(ROOT / 'output/freereg_swapview/structural_ind56_rep_dense_grid_raw.json'))['rows']}
anc = {r['pair_id']: r for r in json.load(open(ROOT / 'output/freereg_coarsepose/7scenes/TF_GLOBAL_CONF_ADAP_V2.json'))['records']}
max_diff = 0.0; checked = 0
for pid in ids:
    row = man[pid]
    Ts = [np.asarray(anc[pid]['T'], float)] + [np.asarray(c['T'], float) for c in sp_rows[pid]['candidates']]
    res = score_candidates_d5(Ts[0], Ts[1:], include_anchor=True, include_sp=True,
                              dataset='7scenes', row=row)
    # independent direct reconstruction on same pair / same caches / explicit constants
    base = ROOT / 'output/freereg_coarsepose/7scenes'
    zs = np.load(base / 'structural_cache/src' / row['image_file'].replace('.png', '.npz'))
    zt = np.load(base / 'structural_cache/tgt_conf_adap_v2' / row['cloud_file'].replace('.npy', '.npz'))
    Ps, NPs, wPs = zs['P'].astype(float), zs['NP'].astype(float), zs['wP'].astype(float)
    Pt, NPt, wPt = zt['P'].astype(float), zt['NP'].astype(float), zt['wP'].astype(float)
    obj_search = ContinuousObjective(Ps, NPs, wPs, Pt, NPt, wPt, n_eval=350, w_exp=1.0, w_floor=0.3)
    obj_sel = ContinuousObjective(Ps, NPs, wPs, Pt, NPt, wPt, n_eval=400, w_exp=2.0, w_floor=0.0)
    X = candidate_rotvec_translation(Ts)
    manual = obj_sel.score_batch(X, sg=0.15, st=0.40) + 0.05 * obj_search.score_batch(X, sg=0.15, st=0.40)
    # also scalar score parity for first candidate
    x = X[0]
    scalar = obj_sel.score(x, sg=0.15, st=0.40) + 0.05 * obj_search.score(x, sg=0.15, st=0.40)
    diff = max(float(np.max(np.abs(np.asarray(res['candidate_scores']) - manual))),
               abs(scalar - manual[0]))
    max_diff = max(max_diff, diff); checked += 1
out = dict(passed=bool(max_diff <= 1e-10), checked_pairs=checked,
           max_abs_score_diff=max_diff, constants=dict(D5_OBJ_SEARCH=D5_OBJ_SEARCH,
           D5_OBJ_SEL=D5_OBJ_SEL, D5_SEARCH_WEIGHT=D5_SEARCH_WEIGHT, D5_SG=D5_SG, D5_ST=D5_ST),
           note='direct reconstruction of solve_continuous D5 formula; no GT read')
json.dump(out, open(ROOT / 'output/freereg_swapview/anchor_d5_parity_dev56.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
raise SystemExit(0 if out['passed'] else 1)
