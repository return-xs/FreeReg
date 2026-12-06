"""Frozen strict pipeline: depth condition image + matcher + weighted fusion.

Composes already-tested modules with the tuned parameters from
``tuned_config.json``. The matching front-end lives in
``freereg_matchanything/extract.py`` (ROMA raw confidence by default).
"""

import json
from pathlib import Path

import numpy as np

from experiments.freereg_fuse2match.fuse import build_weights, cross_source_support, fuse_solve
from experiments.freereg_matchanything.edges import build_fused
from experiments.freereg_pnp_hier.solve import refine_stages_weighted

CONFIG = json.loads((Path(__file__).parent / 'tuned_config.json').read_text())


def run_pair(cfg, stage, pair, idx, matches, dataset, matcher='roma',
             cap=None, conf=None):
    """Return (T_source_to_target, selected_mask, fused_edges).

    T is None when the weighted solve could not produce a pose. The mask marks
    the union edges whose reprojection error under T is below 5 px.
    """
    p = CONFIG[matcher]
    cap = int(cap or p['cap'])
    conf = float(conf or p['conf'])
    e = build_fused(cfg, stage, pair, idx, matches, dataset,
                    cap=cap, conf_th=conf, geometry='measured')
    K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
    support = cross_source_support(e['su'], e['tu'], e['u0'], e['u1'],
                                   r_src=p['r_src'], r_tgt=p['r_tgt'])
    uv, tu, w, src = build_weights(e['su'], e['tu'], e['u0'], e['u1'],
                                   e['conf'], support,
                                   bonus=p['bonus'], penalty=p['penalty'],
                                   budget=p['budget'],
                                   support_gamma=p['support_gamma'],
                                   support_floor=0.0)
    T, info = fuse_solve(e['su'], e['tu'], e['tx'], e['u0'], e['u1'], e['Xma'],
                         e['conf'], K, thresh=20.0, iters=p['iters'],
                         seed=p['seed'], weighted=True, stages=(10.0, 5.0),
                         bonus=p['bonus'], penalty=p['penalty'],
                         budget=p['budget'], r_src=p['r_src'], r_tgt=p['r_tgt'],
                         support_gamma=p['support_gamma'],
                         weighted_refine=p['weighted_refine'])
    if T is None:
        return None, np.zeros(len(uv), bool), e
    from experiments.freereg_pnp_hier.solve import reproj_errors
    Tts = np.linalg.inv(T)
    rv, _ = _rodrigues(Tts[:3, :3])
    err = reproj_errors(uv, e['X'], K, rv, Tts[:3, 3])
    return T, err < 5.0, e


def _rodrigues(R):
    import cv2
    return cv2.Rodrigues(R)
