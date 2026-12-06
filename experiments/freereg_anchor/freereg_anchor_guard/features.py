"""Frozen FreeReg feature extraction with a fixed number of forward passes."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

from .matching import Descriptors

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MIDAS = ROOT.parents[1] / 'MiDaS'


@dataclass(frozen=True)
class FeatureConfig:
    grid_stride: int = 12              # pixels at diffusion input resolution
    tile_side: int = 6                 # grid cells per region
    max_cloud_points: int = 18000      # deterministic cap before sparse encoding
    max_cloud_tokens: int = 8192       # geometry-only fine candidates
    diffusion_resolution: int = 384   # shorter side; divisible by 64
    disable_diffusion: bool = False

    def __post_init__(self):
        if min(self.grid_stride, self.tile_side, self.max_cloud_points, self.max_cloud_tokens) < 1:
            raise ValueError('Feature budgets must be positive')
        if self.diffusion_resolution < 64 or self.diffusion_resolution % 64:
            raise ValueError('Diffusion resolution must be a positive multiple of 64')


@dataclass
class Extraction:
    query: Descriptors
    target: Descriptors
    image_uv: np.ndarray
    target_ids: np.ndarray
    branch: str
    native_uv: np.ndarray = None
    fine: object = None


@dataclass
class FineFeatures:
    query_depth: np.ndarray
    K: np.ndarray
    target_xyz: np.ndarray
    q_geometry: object
    t_geometry: object
    q_layers: tuple
    t_layers: tuple
    target_shape: tuple
    query_depth_range: tuple

    def sample(self, uv, target_uv, target_ids):
        lo, hi = self.query_depth_range
        z = self.query_depth[uv[:, 1], uv[:, 0]]
        valid = np.isfinite(z) & (z > lo) & (z < hi)
        qgeo = np.zeros((len(uv), self.q_geometry.dim), dtype=np.float32)
        qgeo[valid] = self.q_geometry.sample(backproject(uv[valid], z[valid], self.K))
        q, t = [qgeo], [self.t_geometry.sample(self.target_xyz[target_ids])]
        if self.q_layers:
            q.append(_feature_at_pixels(self.q_layers, uv, self.query_depth.shape))
            t.append(_feature_at_pixels(self.t_layers, target_uv, self.target_shape))
        return q, t


class GeometrySamples:
    def __init__(self, points, features, distance, dim):
        self.tree = cKDTree(points) if len(points) else None
        self.features = features
        self.distance = distance
        self.dim = dim

    def sample(self, xyz):
        out = np.zeros((len(xyz), self.dim), dtype=np.float32)
        if self.tree is not None and len(xyz):
            dist, idx = self.tree.query(xyz, distance_upper_bound=self.distance)
            good = np.isfinite(dist)
            out[good] = self.features[idx[good]]
        return out


def backproject(uv, z, K):
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(K).T
    return (rays * z[:, None]).astype(np.float32)


def depth_cloud(depth, K):
    v, u = np.where(np.isfinite(depth) & (depth > 0))
    index = np.full(depth.shape, -1, dtype=np.int64)
    index[v, u] = np.arange(len(v))
    xyz = backproject(np.column_stack((u, v)), depth[v, u], K)
    return xyz, index


def _subsample(n, limit):
    return np.arange(min(n, limit)) * n // max(1, min(n, limit))


def _ref(path):
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def _require(path):
    if not path.is_file():
        raise FileNotFoundError('Required local FreeReg asset: ' + str(path))
    return str(path)


def _frozen(model, device):
    return model.to(device).eval().requires_grad_(False)


class FixedDiffusion:
    def __init__(self, cfg, feature_cfg, device, clip_dir=None):
        # The checkpoint is the existing FreeReg model, not an upstream matching model.
        from omegaconf import OmegaConf
        from tools.controlnet.cldm.model import load_state_dict
        from tools.controlnet.ldm.util import instantiate_from_config
        base = _ref(cfg.ckpts.basic)
        sd = _require(base / cfg.ckpts.sd_ckpt)
        cn = _require(base / cfg.ckpts.cn_ckpt)
        model_cfg = OmegaConf.load(_require(base / cfg.ckpts.yaml)).model
        if clip_dir is None:
            # Prefer the installed local snapshot when HF_HOME points at a different cache.
            cache = Path.home() / '.cache/huggingface/hub/models--openai--clip-vit-large-patch14'
            ref = cache / 'refs/main'
            if ref.is_file():
                candidate = cache / 'snapshots' / ref.read_text().strip()
                if (candidate / 'config.json').is_file() and (candidate / 'model.safetensors').is_file():
                    clip_dir = candidate
        if clip_dir is not None:
            _require(Path(clip_dir) / 'config.json')
            model_cfg.params.cond_stage_config.params = {'version': str(clip_dir)}
        self.model = instantiate_from_config(model_cfg).cpu()
        base_sd = load_state_dict(sd)
        first = self.model.load_state_dict(base_sd, strict=False)
        del base_sd
        control_sd = load_state_dict(cn)
        last = self.model.load_state_dict(control_sd, strict=False)
        del control_sd
        missing = set(first.missing_keys) & set(last.missing_keys)
        missing = [k for k in missing if k.startswith(('model.diffusion_model.', 'first_stage_model.', 'control_model.'))]
        if missing:
            raise RuntimeError('Incomplete FreeReg diffusion weights: ' + ', '.join(sorted(missing)[:5]))
        self.device = device
        _frozen(self.model, device)
        self.model.cond_stage_model.device = str(device)
        self.resolution = feature_cfg.diffusion_resolution
        if not 0 <= cfg.step < self.model.num_timesteps or cfg.seed < 0:
            raise ValueError('Frozen diffusion requires a valid fixed timestep and nonnegative seed')
        self.step = torch.tensor([cfg.step], device=device)
        self.seed = cfg.seed
        self.layers = tuple(cfg.check_layers)
        with torch.no_grad():
            self.context = self.model.get_learned_conditioning([cfg.prompt + ', best quality'])

    def _image(self, pixels):
        h, w = pixels.shape[:2]
        ratio = self.resolution / min(h, w)
        rh = max(64, round(h * ratio / 64) * 64)
        rw = max(64, min(round(w * ratio / 64), int(2.5 * rh // 64)) * 64)
        resized = cv2.resize(pixels, (rw, rh), interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
        return torch.from_numpy(resized).to(self.device).float().permute(2, 0, 1)[None] / 255

    @torch.no_grad()
    def forward(self, rgb, depth=None):
        # RGB is the frozen VAE posterior mode. For the depth-only branch there
        # is no RGB latent, so a fixed noise latent is conditioned on sensor depth.
        # This is NOT the original FreeReg depth branch (which runs DDIM first).
        if depth is None:
            image = self._image(rgb)
            z = self.model.encode_first_stage(2 * image - 1).mode()
            z = z * self.model.scale_factor
            hint = None
        else:
            valid = np.isfinite(depth) & (depth > 0)
            if not valid.any():
                return None
            lo, hi = np.percentile(depth[valid], [2, 85])
            d = np.zeros(depth.shape, dtype=np.uint8)
            d[valid] = np.clip((hi - depth[valid]) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
            hint = self._image(np.repeat(d[..., None], 3, axis=2))
            z = hint.new_zeros((1, 4, hint.shape[2] // 8, hint.shape[3] // 8))
        rng = torch.Generator(device=self.device).manual_seed(self.seed)
        noise = torch.randn(z.shape, dtype=z.dtype, device=self.device, generator=rng)
        latent = noise if hint is not None else self.model.q_sample(z, self.step, noise=noise)
        control = (self.model.control_model(x=latent, hint=hint, timesteps=self.step, context=self.context)
                   if hint is not None else None)
        _, features = self.model.model.diffusion_model(x=latent, timesteps=self.step, context=self.context,
                                                        control=control, per_layers=True)
        return tuple(features[i][0] for i in self.layers)


def _midas_zoe(cfg, device, midas_path):
    from tools.zoe.zoedepth.models.base_models.midas import MidasCore
    from tools.zoe.zoedepth.models.model_io import load_wts
    from tools.zoe.zoedepth.models.zoedepth.zoedepth_v1 import ZoeDepth
    from tools.zoe.zoedepth.models.zoedepth_nk.zoedepth_nk_v1 import ZoeDepthNK
    from tools.zoe.zoedepth.utils.config import get_config
    checkpoint = _require(_ref(cfg.zoe_ck))
    _require(Path(midas_path) / 'hubconf.py')
    conf = dict(get_config(cfg.zoe_type, 'infer') if cfg.config_version in (None, 'None') else
                get_config(cfg.zoe_type, 'infer', config_version=cfg.config_version))
    midas_type = conf.pop('midas_model_type', 'DPT_BEiT_L_384')
    for k in ('pretrained_resource', 'use_pretrained_midas', 'train_midas', 'freeze_midas_bn'):
        conf.pop(k, None)
    if 'img_size' in conf:
        conf = MidasCore.parse_img_size(conf)
    # Zoe checkpoint already includes the MiDaS backbone. Build definition only.
    backbone = torch.hub.load(str(midas_path), midas_type, source='local', pretrained=False)
    core = MidasCore(backbone, trainable=False, fetch_features=True, freeze_bn=True,
                     keep_aspect_ratio=conf.get('force_keep_ar', False),
                     img_size=conf.get('img_size', (384, 384)), do_resize=conf.get('do_resize', True))
    core.set_output_channels(midas_type)
    model = (ZoeDepthNK if cfg.zoe_type == 'zoedepth_nk' else ZoeDepth)(core, **conf)
    return _frozen(load_wts(model, checkpoint), device)


def _grid(hw, stride, resolution):
    h, w = hw
    ny = max(2, round(resolution * h / min(h, w) / stride))
    nx = max(2, round(min(2.5 * ny, resolution * w / min(h, w) / stride))) if w >= h else max(2, round(resolution / stride))
    u, v = np.meshgrid((np.arange(nx) + 0.5) * w / nx - 0.5,
                       (np.arange(ny) + 0.5) * h / ny - 0.5)
    return np.stack((u, v), axis=-1)


def _pixels(uv, shape):
    uv = np.rint(uv).astype(np.int64)
    return uv[:, 0].clip(0, shape[1] - 1), uv[:, 1].clip(0, shape[0] - 1)


def _feature_at_pixels(layers, uv, shape):
    # Pixel centers follow the same resize convention as the model input.
    loc = 2 * (uv + 0.5) / np.array([shape[1], shape[0]]) - 1
    grid = torch.as_tensor(loc, dtype=layers[0].dtype, device=layers[0].device)[None, :, None, :]
    samples = [torch.nn.functional.grid_sample(f[None], grid, mode='bilinear',
                padding_mode='border', align_corners=False)[0, :, :, 0].T for f in layers]
    return torch.cat([torch.nn.functional.normalize(f, dim=1) for f in samples], dim=1).cpu().numpy()


class FrozenFeatures:
    def __init__(self, cfg, feature_cfg, device='cuda', midas_path=DEFAULT_MIDAS, clip_dir=None):
        from tools.fcgf.fcgf_feat import fcgf_extractor
        self.cfg, self.options, self.device = cfg, feature_cfg, torch.device(device)
        self.zoe = _midas_zoe(cfg.zoe, self.device, midas_path)
        self.fcgf = fcgf_extractor(_require(_ref(cfg.feat.fcgf.pth)), cfg.feat.fcgf.vs)
        self.fcgf.device = self.device
        _frozen(self.fcgf.model, self.device)
        self.clip_dir = clip_dir
        self.diffusion = None

    def _geometry(self, xyz):
        xyz = np.asarray(xyz, dtype=np.float32)
        ids = _subsample(len(xyz), self.options.max_cloud_points)
        if not len(ids):
            # All FreeReg FCGF checkpoints use the network's advertised final feature count.
            return ids, np.empty((0, 0), dtype=np.float32)
        import MinkowskiEngine as ME
        sample = xyz[ids]
        voxels = np.floor(sample / self.fcgf.voxel_size).astype(np.int32)
        _, representative = np.unique(voxels, axis=0, return_index=True)
        coords = voxels[representative]
        values = np.ones((len(coords), 1), dtype=np.float32)
        batch_coords, batch_feats = ME.utils.sparse_collate([coords], [values])
        sparse = ME.SparseTensor(batch_feats.to(self.device), coordinates=batch_coords.to(self.device))
        out = self.fcgf.model(sparse)
        # Sparse-convolution outputs are keyed by coordinates, not array order.
        keys = {tuple(k): i for i, k in enumerate(coords)}
        returned = out.C.cpu().numpy()
        index = np.array([keys[tuple(k[1:])] for k in returned], dtype=np.int64)
        feat = torch.nn.functional.normalize(out.F, dim=1).cpu().numpy()
        return ids[representative[index]], feat

    @staticmethod
    def _transfer(xyz, pts, feat, distance):
        if not len(pts):
            return np.zeros((len(xyz), feat.shape[1]), dtype=np.float32)
        dist, nn = cKDTree(pts).query(xyz, distance_upper_bound=distance)
        ok = np.isfinite(dist)
        out = np.zeros((len(xyz), feat.shape[1]), dtype=np.float32)
        out[ok] = feat[nn[ok]]
        return out

    @torch.no_grad()
    def extract(self, rgb, K, xyz, native_depth=None, native_ids=None):
        cfg, opt = self.cfg, self.options
        use_native = native_depth is not None
        use_diffusion = use_native and not opt.disable_diffusion
        if use_diffusion and self.diffusion is None:
            self.diffusion = FixedDiffusion(cfg.feat.cn, opt, self.device, self.clip_dir)
        pseudo = self.zoe.infer_pil(Image.fromarray(rgb), with_flip_aug=False)
        Q, _ = depth_cloud(np.where((pseudo > cfg.eval.mask.min) & (pseudo < cfg.eval.mask.max), pseudo, 0), K)
        qgrid = _grid(rgb.shape[:2], opt.grid_stride, opt.diffusion_resolution)
        quv = qgrid.reshape(-1, 2)
        qu, qv = _pixels(quv, rgb.shape)
        quv = np.column_stack((qu, qv))
        z = pseudo[qv, qu]
        qvalid = np.isfinite(z) & (z > cfg.eval.mask.min) & (z < cfg.eval.mask.max)
        qxyz = backproject(quv[qvalid], z[qvalid], K)
        tgt_keep = np.flatnonzero(np.isfinite(xyz).all(axis=1))
        # Match using the same FCGF checkpoint on both sides.
        qi, qf = self._geometry(Q)
        ti, tf = self._geometry(xyz[tgt_keep])
        ti = tgt_keep[ti]
        c = max(qf.shape[1], tf.shape[1])
        qgeo = np.zeros((len(quv), c), dtype=np.float32)
        if c and len(qi):
            qgeo[qvalid] = self._transfer(qxyz, Q[qi], qf, min(cfg.feat.fcgf.trans_thres, 3 * cfg.feat.fcgf.vs))
        qq = np.indices(qgrid.shape[:2]).reshape(2, -1).T // opt.tile_side
        qblocks = [qgeo]
        fine, tuv = None, None
        if use_native:
            if native_ids is None or native_ids.shape != native_depth.shape:
                raise ValueError('Native depth requires a same-size index map into observed XYZ')
            if (native_ids < -1).any() or (native_ids >= len(xyz)).any():
                raise ValueError('Invalid point index in native projection')
            tgrid = _grid(native_depth.shape, opt.grid_stride, opt.diffusion_resolution)
            # Choose an actual observation in each cell, not interpolated depth.
            vv, uu = np.where((native_ids >= 0) & np.isfinite(native_depth) &
                              (native_depth > cfg.match.dpt_mask.min) & (native_depth < cfg.match.dpt_mask.max))
            ny, nx = tgrid.shape[:2]
            gy = np.minimum((vv * ny) // native_depth.shape[0], ny - 1)
            gx = np.minimum((uu * nx) // native_depth.shape[1], nx - 1)
            cell = gy * nx + gx
            d2 = (uu - tgrid[gy, gx, 0]) ** 2 + (vv - tgrid[gy, gx, 1]) ** 2
            ordered = np.lexsort((uu, vv, d2, cell))
            _, first = np.unique(cell[ordered], return_index=True)
            sel = ordered[first]
            ids = native_ids[vv[sel], uu[sel]]
            good = np.isfinite(xyz[ids]).all(axis=1)
            sel, ids = sel[good], ids[good]
            _, first_id = np.unique(ids, return_index=True)
            sel, ids = sel[np.sort(first_id)], ids[np.sort(first_id)]
            target_groups = np.column_stack((gy[sel], gx[sel])) // opt.tile_side
            max_transfer = min(cfg.feat.fcgf.trans_thres, 3 * cfg.feat.fcgf.vs)
            tg = GeometrySamples(xyz[ti], tf, max_transfer, c)
            tblocks = [tg.sample(xyz[ids])]
            tuv = np.column_stack((uu[sel], vv[sel]))
            fl, dl = (), ()
            if use_diffusion and len(ids):
                fl = self.diffusion.forward(rgb)
                dl = self.diffusion.forward(None, native_depth)
                qblocks.append(_feature_at_pixels(fl, quv, rgb.shape[:2]))
                tblocks.append(_feature_at_pixels(dl, tuv, native_depth.shape))
            if len(ids):
                qg = GeometrySamples(Q[qi], qf, max_transfer, c)
                fine = FineFeatures(pseudo, K, xyz, qg, tg, fl, dl, native_depth.shape,
                                    (cfg.eval.mask.min, cfg.eval.mask.max))
            branch = 'native_frozen_diffusion_geometry' if use_diffusion and len(ids) else 'native_geometry'
        else:
            geometry_keep = _subsample(len(ti), opt.max_cloud_tokens)
            ids, tf = ti[geometry_keep], tf[geometry_keep]
            target_groups = np.floor(xyz[ids] / (opt.tile_side * cfg.feat.fcgf.vs)).astype(np.int64)
            tblocks = [tf if len(ti) else np.zeros((0, c), dtype=np.float32)]
            branch = 'unorganized_geometry'
        if not c:
            qblocks[0] = np.zeros((len(quv), 1), dtype=np.float32)
            tblocks[0] = np.zeros((len(ids), 1), dtype=np.float32)
            if fine is not None:
                fine.q_geometry.dim = fine.t_geometry.dim = 1
        return Extraction(Descriptors(qq, tuple(qblocks)), Descriptors(target_groups, tuple(tblocks)),
                          quv, ids, branch, tuv, fine)
