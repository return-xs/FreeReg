"""在完整源点云上重算多分辨率冻结 FCGF 描述子。

只改源侧几何描述子的分辨率：``v_k = v / zeta_k`` 与“点云乘 zeta_k、体素不变”
等价（FCGF 的输入是 ``floor(pc / v)``），但这里不缩放点云坐标，也不改关键点
三维坐标。描述子按原 ``feature_transfer_xyz`` 的最近邻逻辑回填到同一批关键点。

缓存键：``<cache>/<scene>/<frame>.npz``，内容为 ``zetas`` 与 ``desc``（K×N×32），
以及 ``kpts_xyz`` 的哈希，避免帧换了而缓存没换。
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from utils.utils import dpt_3d_convert, nn_match
from tools.fcgf.fcgf_feat import fcgf_extractor

ZETAS = (1.0, 1.25, 0.8)
_NN = nn_match(nn_max_n=-1)
_EXTRACTORS = {}


def source_cloud(cfg, depth):
    """按原 ``pipeline/gen_feat.spconv_feature_extract(zoe=True)`` 的过滤重建源点云。"""
    conv = dpt_3d_convert()
    uv, d, pc = conv.proj_depth(
        depth, intrinsic=np.array(cfg.meta.rgb_intrinsic), extrinsic=np.eye(4),
        depth_unit=1, filter_edge=cfg.proj.filter_edge,
        window_s=cfg.proj.win_length, max_range=cfg.proj.max_range_inwin,
        filter_far=cfg.proj.filter_far, far_thres=cfg.proj.far_thres,
        filter_near=cfg.proj.filter_near, near_thres=cfg.proj.near_thres,
        return_uv=True)
    mask = (d < cfg.eval.mask.max) & (d > cfg.eval.mask.min)
    return pc[mask]


def _extractor(cfg, zeta):
    key = (cfg.feat.fcgf.pth, float(zeta))
    if key not in _EXTRACTORS:
        _EXTRACTORS[key] = fcgf_extractor(
            pth=cfg.feat.fcgf.pth, vs=float(cfg.feat.fcgf.vs) / float(zeta))
    return _EXTRACTORS[key]


def transfer(kpts_xyz, points, feats):
    idx, _ = _NN.find_nn_gpu(
        torch.from_numpy(np.asarray(kpts_xyz, np.float32)),
        torch.from_numpy(np.asarray(points, np.float32)),
        nn_max_n=-1, return_distance=True, dist_type='SquareL2')
    return np.asarray(feats)[idx.numpy()].astype(np.float32)


def _hash(arr):
    return hashlib.sha1(np.ascontiguousarray(arr, np.float32).tobytes()).hexdigest()


def extract_frame(cfg, depth, kpts_xyz, cache_dir=None, scene='', frame='',
                  zetas=ZETAS):
    """返回 (zetas, desc)，desc 形状 K×N×32。有缓存则直接读。"""
    zetas = tuple(float(z) for z in zetas)
    tag = _hash(kpts_xyz)
    if cache_dir is not None:
        fn = Path(cache_dir) / scene / (frame + '.npz')
        if fn.is_file():
            try:
                d = np.load(fn)
                if (list(d['zetas']) == list(zetas)) and str(d['tag']) == tag:
                    return d['zetas'], d['desc']
            except Exception:
                pass
    pc = source_cloud(cfg, depth)
    out = []
    for zeta in zetas:
        inds, feat = _extractor(cfg, zeta).run(pc, numpy=True)
        out.append(transfer(kpts_xyz, pc[inds], feat))
    desc = np.stack(out)
    if cache_dir is not None:
        fn = Path(cache_dir) / scene / (frame + '.npz')
        fn.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(fn, zetas=np.array(zetas), desc=desc,
                            tag=np.array(tag))
    return np.array(zetas), desc
