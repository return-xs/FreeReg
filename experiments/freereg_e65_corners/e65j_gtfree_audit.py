"""E65j: where do GT pose and annotations enter the best chain?

Two coarse inits, same fine stage (frozen scale + 13px normals + point-to-plane
ICP, inverse-uncertainty weights):

  A  E14.build('render')  -> the cloud depth is rendered at the GT pose; the
                             image nodes are lifted with that depth.  ORACLE.
  B  E14.build('da3')     -> DA3 monocular depth (+fill); no GT in the depth,
                             but the element nodes are still human clicks.

Both still use ann_image()/cloud_nodes().  The fine stage itself calls no GT;
it inherits the init.  GT is otherwise used only by pose_err (evaluation).
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, '/home/data/return/paper_exam/MatchAnything')

from experiments.freereg_elemgraph import e14_mit76 as E14, e14_match as M  # noqa: E402
from experiments.freereg_multiedge.common import load_pair  # noqa: E402
from experiments.freereg_multiedge.structedge import da3_normals  # noqa: E402
from experiments.freereg_e65_corners.e65g_fine_ablation import (  # noqa: E402
    render, icp_point_plane, pose_err)

CODES = ['LB', 'RB', 'LW', 'RW', 'WC']


def run(mode):
    P = load_pair(0)
    cloud, K, D, T = P['cloud'], P['K'], P['da3'], P['T']
    ni, nc, _, _, _ = E14.build(mode, 0)
    # current DA3 lift turns the image LB quad into aspect 0.23, which the
    # default quad-aspect gate (|log ratio| < 0.8) rejects outright.  For this
    # audit only, keep the type gate and drop the aspect gate so the run can
    # proceed; the coarse error then reflects the depth, not a silent no-match.
    orig = M._types_ok
    if mode == 'da3':
        M._types_ok = lambda a, b: a['type'] == b['type']
    try:
        asg = M.match(ni, nc, CODES)
    finally:
        M._types_ok = orig
    if asg is None:
        return dict(mode=mode, coarse=None, note='no type-preserving assignment')
    s0, R0, t0 = E14.fit_nodes(ni, nc, asg, CODES)
    rre0, rte0 = pose_err(T, R0, t0, s0)
    Dc = render(cloud, s0, R0, t0, K)
    ok = (Dc > 0) & (D > 0)
    s_fr = float(np.exp(np.median(np.log(D[ok]) - np.log(Dc[ok]))))
    Dm = D / s_fr
    Nm, _, _ = da3_normals(Dm, K, win=13)
    w = 1.0 / np.maximum(cloud[:, 2], 0.3) ** 2
    Rf, tf = icp_point_plane(cloud, s0, R0, t0, Dm, Nm, K, iters=6, weights=w)
    rre1, rte1 = pose_err(T, Rf, tf, s0)
    return dict(mode=mode, coarse=[round(rre0, 2), round(rte0, 3)],
                s=round(s_fr, 4), fine=[round(rre1, 2), round(rte1, 3)],
                n_common=int(ok.sum()),
                img_aspect={c: None if ni[c].get('aspect') is None
                            else round(ni[c]['aspect'], 2) for c in CODES})


if __name__ == '__main__':
    out = [run('render'), run('da3')]
    print(json.dumps(out, indent=1))
    with open('experiments/freereg_e65_corners/e65j_gtfree_audit.json', 'w') as f:
        json.dump(out, f, indent=1)
