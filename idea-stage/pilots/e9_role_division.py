"""E9 role division: coarse cross-attention features MATCH, fine features
LOCALISE.  No concatenation: the coarse descriptor proposes correspondences;
the fine feature map only searches a small window around the proposed target
point.  Compared against plain matching (all-coarse) on the same views.

Motivation (from FreeReg's code, pipeline/gen_match.py):
  FreeReg concatenates ControlNet layers only after per-keypoint L2 norm +
  per-layer weights (+ PCA for some feature types).  Naive concatenation of
  heterogeneous layers is not what it does.  Here the layers get different
  ROLES instead of sharing one descriptor.
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, 'idea-stage/pilots')
from experiments.freereg_matchanything.extract import MatchAnything  # noqa: E402
from e8_pnp_probe import sample_feats, l2, pose_err  # noqa: E402
from e9_ablation import target_gray, assoc_3d, pnp, rot_axis  # noqa: E402


def backbone_feats(net, g0, g1):
    with torch.no_grad():
        ret = net.backbone(torch.cat([g0, g1], 0))
        c0, c1 = ret['feats_c'].split(1)
        c0, c1 = net.loftr_coarse(c0, c1, None, None)
        x2_0, x2_1 = ret['feats_x2'].split(1)

        def chn(p):
            return p / (p.norm(dim=0, keepdim=True) + 1e-6)
        return chn(c0[0]), chn(c1[0]), chn(x2_0[0]), chn(x2_1[0])


def match_coarse(F0, F1, src_uv, tgt_uv, ratio=0.92):
    F0n, F1n = l2(F0), l2(F1)
    sim = F0n @ F1n.T
    nn01 = sim.argmax(1)
    nn10 = sim.argmax(0)
    best = sim.max(1)
    second = np.sort(sim, 1)[:, -2]
    ok = (nn10[nn01] == np.arange(len(nn01))) & ((1 - best) < ratio * (1 - second))
    return src_uv[ok], nn01[ok]


def refine_fine(fine0, fine1, src_uv, tgt_uv, H, W, win=2, stride=4):
    """Search a +-win fine-cell window in the target around each proposal."""
    f0 = fine0[None]
    f1 = fine1[None]
    n = len(src_uv)
    out = tgt_uv.copy()
    if n == 0:
        return out
    Fs = sample_feats(fine0, src_uv, H, W)          # (N,C)
    Fs = Fs / (Fs.norm(dim=1, keepdim=True) + 1e-6)
    for k in range(n):
        u, v = tgt_uv[k]
        best, bu, bv = -1e9, u, v
        for du in range(-win, win + 1):
            for dv in range(-win, win + 1):
                uu = u + du * stride
                vv = v + dv * stride
                if uu < 0 or vv < 0 or uu >= W or vv >= H:
                    continue
                Ft = sample_feats(fine1, np.array([[uu, vv]], float), H, W)[0]
                Ft = Ft / (Ft.norm() + 1e-6)
                s = float((Fs[k] * Ft).sum())
                if s > best:
                    best, bu, bv = s, uu, vv
        out[k] = [bu, bv]
    return out


def run_view(net, d, Tc, name):
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    e_img = d['edge_img']; edge = d['cloud_edge']
    src_g = img.mean(2)
    dr, tgt_g = target_gray(cloud, K, Tc, H, W)
    Xe = cloud[edge]
    Y = Xe @ Tc[:3, :3].T + Tc[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / z + K[0, 2]
    v = K[1, 1] * Y[:, 1] / z + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    ok &= np.isfinite(dr[vi, ui]) & ~(z > dr[vi, ui] + 0.03)
    tgt_uv = np.stack([u[ok], v[ok]], 1)
    ys, xs = np.nonzero(e_img)
    src_uv = np.stack([xs, ys], 1).astype(float)
    rng = np.random.default_rng(0)
    if len(src_uv) > 2500:
        src_uv = src_uv[rng.choice(len(src_uv), 2500, replace=False)]
    g0 = torch.from_numpy(src_g)[None, None].float().cuda() / 255.
    g1 = torch.from_numpy(tgt_g)[None, None].float().cuda() / 255.
    c0, c1, f0, f1 = backbone_feats(net, g0, g1)
    F0 = sample_feats(c0, src_uv, H, W).cpu().numpy()
    F1 = sample_feats(c1, tgt_uv, H, W).cpu().numpy()
    suv, tidx = match_coarse(F0, F1, src_uv, tgt_uv)
    base = dict(view=name, nmatch=int(len(suv)))
    if len(suv) < 6:
        return base, base
    t_uv = tgt_uv[tidx]
    # role division: fine map only refines within the proposal window
    t_ref = refine_fine(f0, f1, suv, t_uv, H, W, win=2, stride=4)
    rows = []
    for tag, tu in (('coarse_only', t_uv), ('coarse+fine', t_ref)):
        Xw = assoc_3d(tu[:, 0], tu[:, 1], cloud, K, Tc, dr, H, W)
        r = pnp(Xw, suv, K, T) or dict(inliers=0)
        r = {k: v for k, v in r.items() if k != 'nmatch'}
        rows.append(dict(view=name, method=tag, nmatch=int(len(suv)), **r))
    return rows


def main():
    pi = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    model = MatchAnything(dict(model_name='matchanything_eloftr', img_resize=832,
                               match_threshold=0.001))
    net = model.net; net.eval()
    T = d['T']
    views = [('gt', T)]
    for ax, axis in (('x', (1, 0, 0)), ('y', (0, 1, 0))):
        Rc = rot_axis(axis, 5)
        Tc = np.eye(4); Tc[:3, :3] = Rc @ T[:3, :3]; Tc[:3, 3] = Rc @ T[:3, 3]
        views.append((f'rot{ax}5', Tc))
    Tc = T.copy(); Tc[0, 3] += 0.1; views.append(('t0_0.1', Tc))
    rows = []
    for name, Tc in views:
        rows.append(run_view(net, d, Tc, name))
        print(json.dumps(rows[-1], default=float), flush=True)
    json.dump(rows, open(f'idea-stage/pilots/e9_role_division_pair{pi}.json', 'w'),
              indent=2, default=float)


if __name__ == '__main__':
    main()
