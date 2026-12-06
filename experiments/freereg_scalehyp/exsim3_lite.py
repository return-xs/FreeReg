"""Ex-Sim(3)-Reg 的冻结实现（只做对应选择，不做位姿求解）。

输入是 FreeReg 原双向互选得到的 2D-3D 对应：源图像素 ``uv``、源侧 DA3 深度抬升点
``src_xyz``、目标实测三维点 ``tgt_xyz``。这里只实现 Ex-Sim(3)-Reg 的
"尺度假设族 + 一阶/二阶扩展兼容图 + 候选并集"，位姿与二维重投影判内点由调用方
（``pilot.py``）用 FreeReg 原求解器完成，避免把求解器差异混进选择阶段。

冻结参数（见 idea-stage/EXSIM3_TRANSFER_BRIEF_20261205.md）：
- 尺度假设数 K = 21，搜索区间为粗尺度 s0 的 ±15%；
- 一阶兼容阈值为数据集原 ``reg.ransac.zoe_ird``（室内 0.2 m，KITTI 4 m）；
- 每个假设保留得分前 50% 的边；
- 不足 6 条边或尺度估计退化时原样回退，不改变输入。

全部运算为 numpy，固定输入下逐位可复现；没有学习参数、没有真值。
"""
import numpy as np

K_HYP = 21
DELTA = 0.15
KEEP_RATIO = 0.5
MIN_EDGES = 6
RATIO_MIN = 0.2
RATIO_MAX = 5.0


def _pdist(x):
    diff = x[:, None, :] - x[None, :, :]
    return np.linalg.norm(diff, axis=-1)


def coarse_scale(ratio, valid, bins=400):
    """对数距离比直方图的峰值；失败时回退到有效比值的中位数。"""
    r = ratio[valid]
    r = r[(r > RATIO_MIN) & (r < RATIO_MAX)]
    if r.size < 8:
        return float(np.median(r)) if r.size else 1.0, dict(n_valid=int(r.size), mode='median')
    logr = np.log(r)
    hist, edges = np.histogram(logr, bins=bins)
    peak = int(np.argmax(hist))
    s0 = float(np.exp(0.5 * (edges[peak] + edges[peak + 1])))
    return s0, dict(n_valid=int(r.size), mode='hist', peak_count=int(hist[peak]))


def scale_hypotheses(s0, k=K_HYP, delta=DELTA):
    return s0 * np.linspace(1.0 - delta, 1.0 + delta, k)


def build_fog_sog(ratio, valid, zeta, d_thr, dq, dp):
    """一阶 + 二阶扩展兼容图（论文 Eq. 5/6 的绝对距离阈值形式）。

    ``ratio``/``dq``/``dp`` 都是 E×E 矩阵；返回 float 邻接矩阵。
    """
    fog = valid & (np.abs(dp - zeta * dq) <= d_thr)
    np.fill_diagonal(fog, False)
    fog = np.logical_or(fog, fog.T)
    w = fog.astype(np.float32)
    sog = w * (w @ w)
    np.fill_diagonal(sog, 0.0)
    return w, sog


def select_candidates(uv, src_xyz, tgt_xyz, edges, d_thr, keep_ratio=KEEP_RATIO,
                      k=K_HYP, delta=DELTA, seed=0):
    """返回（并集源点、并集目标点、并集边号、每点尺度、统计）。

    ``edges`` 是 E×2 的索引，指向 ``src_xyz``/``tgt_xyz`` 的原始关键点。
    返回值里的 ``union_edges`` 仍指向原始 ``edges``，便于调用方回查。
    """
    edges = np.asarray(edges, dtype=np.int64)
    n = len(edges)
    stats = dict(n_edges=n, n_union=0, s0=1.0, hypotheses=0, fallback=None,
                 mean_keep=0.0)
    if n < MIN_EDGES:
        stats['fallback'] = 'too_few_edges'
        return None, stats

    q = np.asarray(src_xyz, dtype=np.float64)[edges[:, 0]]
    p = np.asarray(tgt_xyz, dtype=np.float64)[edges[:, 1]]
    dq = _pdist(q)
    dp = _pdist(p)
    valid = (dq > 1e-9) & (dp > 1e-9)
    np.fill_diagonal(valid, False)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(valid, dp / dq, np.nan)
    valid &= np.isfinite(ratio)

    if valid.sum() < 2:
        stats['fallback'] = 'no_valid_ratio'
        return None, stats

    s0, cs = coarse_scale(ratio, valid)
    stats.update(s0=s0, coarse=cs)
    if not np.isfinite(s0) or s0 <= 0:
        stats['fallback'] = 'bad_scale'
        return None, stats

    rng = np.random.RandomState(seed)
    tie = rng.permutation(n).astype(np.float64) / max(n, 1)
    src_u, tgt_u, edge_u, zeta_u = [], [], [], []
    keeps = []
    for zeta in scale_hypotheses(s0, k, delta):
        w, sog = build_fog_sog(ratio, valid, float(zeta), d_thr, dq, dp)
        score = sog.sum(1).astype(np.float64)
        if score.max() <= 0:
            score = w.sum(1).astype(np.float64)
        if score.max() <= 0:
            continue
        order = np.argsort(-(score + 1e-9 * tie), kind='stable')
        m = max(MIN_EDGES, int(np.ceil(keep_ratio * n)))
        keep = order[:m]
        keeps.append(keep)
        src_u.append(float(zeta) * q[keep])
        tgt_u.append(p[keep])
        edge_u.append(keep)
        zeta_u.append(np.full(len(keep), float(zeta)))

    if not keeps:
        stats['fallback'] = 'no_hypothesis_with_edges'
        return None, stats

    src_u = np.concatenate(src_u)
    tgt_u = np.concatenate(tgt_u)
    edge_u = np.concatenate(edge_u)
    zeta_u = np.concatenate(zeta_u)
    stats.update(n_union=int(len(src_u)), hypotheses=len(keeps),
                 mean_keep=float(np.mean([len(k_) for k_ in keeps])))
    return dict(src=src_u, tgt=tgt_u, edges=edge_u, zeta=zeta_u), stats


def reprojection_inliers(T_src_to_tgt, uv, tgt_xyz, edges, intrinsic, px):
    """按论文 Eq. 1：把目标点投回源图像，误差 ≤ px 像素的边判为内点。

    ``T_src_to_tgt`` 是源→目标的 4×4；投回源图像要用它的逆。
    返回（内点布尔掩码、像素误差数组）。
    """
    edges = np.asarray(edges, dtype=np.int64)
    p = np.asarray(tgt_xyz, dtype=np.float64)[edges[:, 1]]
    T_ts = np.linalg.inv(np.asarray(T_src_to_tgt, dtype=np.float64))
    R, t = T_ts[:3, :3], T_ts[:3, 3]
    p_cam = p @ R.T + t
    z = p_cam[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        uv_pred = (np.asarray(intrinsic, dtype=np.float64) @ p_cam.T).T
        uv_pred = uv_pred[:, :2] / uv_pred[:, 2:3]
    uv_e = np.asarray(uv, dtype=np.float64)[edges[:, 0]]
    err = np.linalg.norm(uv_pred - uv_e, axis=1)
    ok = np.isfinite(err) & (z > 1e-6)
    err = np.where(ok, err, np.inf)
    return err <= px, err
