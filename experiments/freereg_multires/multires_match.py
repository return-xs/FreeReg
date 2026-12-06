"""多分辨率源侧几何描述子的匹配规则（按第二轮评审修正）。

主规则（距离表）：对每个原始源关键点 i 与目标点 j，先取三档描述子距离的最小值
``D(i,j) = min_k d(i,k,j)``，再在这张“原始关键点×目标点”的距离表上做双向互选；
保留取得最小值的档位仅用于解释，不再做事后折叠。这样保留原关键点身份与互选语义。

对照：
- ``random_res``：每个源关键点按固定种子随机选一档，使用该档的真实描述子，再做原互选。
- ``union``：各档分别互选后按 (i,j) 去重合并，作为“普通多分辨率集成”对照。
"""
import numpy as np
import torch
import torch.nn.functional as F

from utils.utils import nn_match

_NN = nn_match(nn_max_n=500)


def _norm(x):
    return x / (torch.norm(x, dim=-1, keepdim=True) + 1e-5)


def merged_source(base, sf, s, desc_k):
    """固定分辨率臂：用原 ``feature_merge_on_kpts`` 得到源侧 160 维特征。"""
    return base.feature_merge_on_kpts([sf[0], torch.from_numpy(np.asarray(desc_k, np.float32))],
                                      s, 'rgb')


def _df_on_kpts(feat_map, uv, h, w):
    f = F.interpolate(feat_map[None], (h, w), mode='bilinear', align_corners=True)[0]
    return f[:, uv[:, 1], uv[:, 0]].T


def _features(base, sf, tf, s, t, desc):
    w_s, h_s = base.cfg.meta.rgb_size
    w_t, h_t = base.cfg.meta.dpt_size
    uv_s, uv_t = s['rgb_kpts_uv'], t['dpt_kpts_uv']
    w0, w1 = float(base.weight[0]), float(base.weight[1])
    df_s = _norm(_df_on_kpts(sf[0], uv_s, h_s, w_s)) * w0
    df_t = _norm(_df_on_kpts(tf[0], uv_t, h_t, w_t)) * w0
    gf_t = _norm(torch.from_numpy(np.asarray(t['dpt_gf_f'], np.float32))) * w1
    src = [_norm(torch.from_numpy(np.asarray(desc[k], np.float32))) * w1
           for k in range(desc.shape[0])]
    return torch.cat([df_t, gf_t], -1), [torch.cat([df_s, g], -1) for g in src]


def _mutual(D):
    """D: N×M 距离表（已 mask 的目标列）。返回 forward、reverse、互选掩码。"""
    fwd = D.argmin(1)
    rev = D.argmin(0)
    node = torch.arange(D.shape[0], device=D.device)
    mutual = rev[fwd] == node
    return fwd, mutual


def distance_table(base, sf, tf, s, t, desc):
    """D(i,j)=min_k d(i,k,j)，再在原关键点×目标点上做双向互选。"""
    F1, Fs = _features(base, sf, tf, s, t, desc)
    tmask = base.match_mask('dpt', t)
    F1m = F1[tmask].cuda()
    D = None
    kbest = None
    for k, F0 in enumerate(Fs):
        d = _NN.pdist(F0.cuda(), F1m, dist_type='SquareL2')
        if D is None:
            D, kbest = d, torch.zeros(d.shape, dtype=torch.int8, device=d.device)
        else:
            better = d < D
            D = torch.where(better, d, D)
            kbest = torch.where(better, torch.full_like(kbest, k), kbest)
    fwd, mutual = _mutual(D)
    fwd = fwd.cpu().numpy()
    mutual = mutual.cpu().numpy()
    kbest = kbest.cpu().numpy()
    pps = np.array([[i, int(tmask[fwd[i]])] for i in np.where(mutual)[0]],
                   dtype=np.int32).reshape(-1, 2)
    ks = np.array([int(kbest[i, fwd[i]]) for i in np.where(mutual)[0]], dtype=np.int32)
    return pps, ks, dict(n_nodes=int(D.shape[0] * D.shape[1]),
                         n_mutual=int(mutual.sum()),
                         n_after_collapse=int(len(pps)))


def random_res(base, sf, tf, s, t, desc, seed=20261205):
    """每个源关键点随机选一档真实描述子，再做原互选。"""
    F1, Fs = _features(base, sf, tf, s, t, desc)
    tmask = base.match_mask('dpt', t)
    F1m = F1[tmask].cuda()
    K = desc.shape[0]
    N = Fs[0].shape[0]
    rng = np.random.RandomState(seed)
    pick = rng.randint(0, K, size=N)
    F0 = torch.stack([Fs[int(pick[i])][i] for i in range(N)], 0).cuda()
    D = _NN.pdist(F0, F1m, dist_type='SquareL2')
    fwd, mutual = _mutual(D)
    fwd = fwd.cpu().numpy()
    mutual = mutual.cpu().numpy()
    pps = np.array([[i, int(tmask[fwd[i]])] for i in np.where(mutual)[0]],
                   dtype=np.int32).reshape(-1, 2)
    return pps, pick.astype(np.int32), dict(n_mutual=int(mutual.sum()))


def union(base, sf, tf, s, t, desc):
    """各档分别互选，按 (i,j) 去重合并。"""
    F1, Fs = _features(base, sf, tf, s, t, desc)
    tmask = base.match_mask('dpt', t)
    F1m = F1[tmask].cuda()
    seen = set()
    for F0 in Fs:
        D = _NN.pdist(F0.cuda(), F1m, dist_type='SquareL2')
        fwd, mutual = _mutual(D)
        fwd = fwd.cpu().numpy()
        for i in np.where(mutual.cpu().numpy())[0]:
            seen.add((int(i), int(tmask[fwd[i]])))
    pps = np.array(sorted(seen), dtype=np.int32).reshape(-1, 2)
    return pps, dict(n_after_union=int(len(pps)))


def top1(base, sf, tf, s, t, desc):
    """每档与距离表规则的 top-1 目标索引（不读真值），供评分进程算排名指标。"""
    F1, Fs = _features(base, sf, tf, s, t, desc)
    tmask = base.match_mask('dpt', t)
    F1m = F1[tmask].cuda()
    out = {}
    D = None
    for k, F0 in enumerate(Fs):
        d = _NN.pdist(F0.cuda(), F1m, dist_type='SquareL2')
        out['top1_k%d' % k] = tmask[d.argmin(1).cpu().numpy()]
        D = d if D is None else torch.minimum(D, d)
    out['top1_min'] = tmask[D.argmin(1).cpu().numpy()]
    return out
