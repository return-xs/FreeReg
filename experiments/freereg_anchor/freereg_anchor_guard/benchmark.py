"""Read-only adapters for original FreeReg splits. Ground truth is scoring-only."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .features import depth_cloud, backproject


@dataclass(frozen=True)
class Pair:
    scene: Path
    query: str
    target: str

    @property
    def key(self):
        return (self.scene.name, self.query, self.target)

    def path(self, frame, suffix):
        return self.scene / 'query' / (frame + suffix)


def pairs(cfg):
    for scene in sorted(Path(cfg.meta.base).iterdir()):
        q = scene / 'query'
        if not q.is_dir():
            continue
        if cfg.meta.pair_type == 'overlap':
            rows = np.loadtxt(q / 'overlap.txt', ndmin=2)
            for i, j, overlap in rows:
                if overlap > cfg.meta.overlap_pair:
                    yield Pair(scene, str(int(i)), str(int(j)))
        elif cfg.meta.pair_type == 'seq':
            frames = len(list(q.glob('*.color.png')))
            for i in range(frames - cfg.meta.seq_n_pair):
                for offset in range(1, cfg.meta.seq_n_pair):
                    yield Pair(scene, str(i), str(i + offset))
        else:
            raise ValueError('Unknown FreeReg pairing protocol')


def read_depth(path, scale):
    with Image.open(path) as im:
        return np.asarray(im, dtype=np.float32) / scale


def load_inputs(pair, cfg):
    with Image.open(pair.path(pair.query, '.color.png')) as im:
        rgb = np.asarray(im.convert('RGB'))
    depth = read_depth(pair.path(pair.target, '.depth.png'), cfg.meta.dpt_scale)
    if rgb.shape[:2][::-1] != tuple(cfg.meta.rgb_size) or depth.shape[::-1] != tuple(cfg.meta.dpt_size):
        raise ValueError('Raw input dimensions do not match benchmark intrinsics: ' + str(pair.key))
    Krgb, Kdpt = np.array(cfg.meta.rgb_intrinsic), np.array(cfg.meta.dpt_intrinsic)
    xyz, native_ids = depth_cloud(depth, Kdpt)
    return rgb, Krgb, xyz, depth, native_ids


def ground_truth(pair, cfg):
    # Original FreeReg convention: query RGB coordinates -> target depth frame.
    T = np.linalg.solve(np.loadtxt(pair.path(pair.target, '_pose.txt')),
                        np.loadtxt(pair.path(pair.query, '_pose.txt')))
    if cfg.name == 'kitti':
        T[:3, :3] = T[:3, :3][np.ix_([0, 2, 1], [0, 2, 1])]
        T[:3, 3] = T[[2, 1, 0], 3] * [1, -1, 1]
    return T


def _metric_matches(pair, cfg, uv, target_uv):
    qpath = pair.path(pair.query, '.color.gtd.png')
    tpath = pair.path(pair.target, '.depth.gtd.png')
    if not qpath.is_file():
        qpath = pair.path(pair.query, '.dense.depth.png' if cfg.meta.densify else '.depth.png')
    if not tpath.is_file():
        tpath = pair.path(pair.target, '.dense.depth.png' if cfg.meta.densify else '.depth.png')
    a = read_depth(qpath, cfg.meta.dpt_scale)
    b = read_depth(tpath, cfg.meta.dpt_scale)
    za, zb = a[uv[:, 1], uv[:, 0]], b[target_uv[:, 1], target_uv[:, 0]]
    lo, hi = cfg.eval.mask.min, cfg.eval.mask.max
    ok = (za > lo) & (za < hi) & (zb > lo) & (zb < hi)
    return (backproject(uv[ok], za[ok], np.asarray(cfg.meta.rgb_intrinsic)),
            backproject(target_uv[ok], zb[ok], np.asarray(cfg.meta.dpt_intrinsic)))


def scores(pair, cfg, transform, uv, target_uv):
    Tgt = ground_truth(pair, cfg)
    a, b = _metric_matches(pair, cfg, uv, target_uv)
    if len(a):
        fitted = a @ Tgt[:3, :3].T + Tgt[:3, 3]
        ir = float((np.linalg.norm(fitted - b, axis=1) < cfg.eval.ir.thres).mean())
    else:
        ir = 0.0  # The original code converts no matches into a fake zero residual.
    re = te = None
    if transform is not None:
        T = np.linalg.inv(transform)
        c = (np.trace(Tgt[:3, :3].T @ T[:3, :3]) - 1) * 0.5
        re = float(np.rad2deg(np.arccos(np.clip(c, -1, 1))))
        te = float(np.linalg.norm(Tgt[:3, 3] - T[:3, 3]))
    return {'ir': ir, 'fmr': ir > 0.05, 'rr': re is not None and re < cfg.eval.rr.r_thres and te < cfg.eval.rr.t_thres,
            'rre_deg': re, 'rte_m': te, 'matched_with_gt': len(a)}


def score_saved(pair, cfg, path, min_gain, min_margin):
    # Use the same prediction artifact for independent evaluation; no model is loaded.
    depth = read_depth(pair.path(pair.target, '.depth.png'), cfg.meta.dpt_scale)
    v, u = np.where(np.isfinite(depth) & (depth > 0))
    with np.load(path, allow_pickle=False) as saved:
        ids, uv, T = saved['point_ids'], saved['uv'], saved['transform']
        if ids.ndim != 1 or ids.dtype.kind not in 'iu' or (ids < 0).any() or (ids >= len(u)).any():
            raise ValueError('Saved point ID not in original target point cloud')
        w, h = cfg.meta.rgb_size
        if uv.shape != (len(ids), 2) or uv.dtype.kind not in 'iu' or (uv < 0).any() or (uv >= [w, h]).any():
            raise ValueError('Saved RGB pixel outside original image')
        if T.shape not in ((4, 4), (0, 4, 4)) or not np.isfinite(T).all():
            raise ValueError('Invalid prediction transform')
        geo, diff, mask = (saved[k] for k in ('geometry_score', 'diffusion_score', 'evidence'))
        expected = np.isfinite(geo).astype(np.uint8) + 2 * np.isfinite(diff).astype(np.uint8)
        if (geo.shape != ids.shape or diff.shape != ids.shape or mask.shape != ids.shape
                or not np.array_equal(mask, expected) or (mask == 0).any()
                or np.isinf(geo).any() or np.isinf(diff).any()):
            raise ValueError('Saved evidence types do not agree with modality scores')
        if len(np.unique(ids)) != len(ids) or len(np.unique(uv, axis=0)) != len(uv):
            raise ValueError('Saved correspondences are not one-to-one')
        target_uv = np.column_stack((u[ids], v[ids]))
        row = scores(pair, cfg, T if T.shape == (4, 4) else None, uv, target_uv)
        old_uv, old_ids, moved = (saved[k] for k in ('base_uv','base_point_ids','moved'))
        if (old_uv.shape != uv.shape or old_ids.shape != ids.shape or moved.shape != ids.shape
                or moved.dtype.kind != 'b' or old_uv.dtype.kind not in 'iu' or old_ids.dtype.kind not in 'iu'
                or (old_uv < 0).any() or (old_uv >= [w,h]).any() or (old_ids < 0).any()
                or (old_ids >= len(u)).any() or len(np.unique(old_ids)) != len(old_ids)
                or len(np.unique(old_uv, axis=0)) != len(old_uv)):
            raise ValueError('Invalid or changed count of saved coarse correspondences')
        if not np.array_equal(moved, ((old_uv != uv).any(axis=1) | (old_ids != ids))):
            raise ValueError('Movement flag does not agree with coordinates')
        # An accepted movement may not steal an endpoint of another coarse match.
        for i in np.flatnonzero(moved):
            if ((old_uv == uv[i]).all(axis=1) & (np.arange(len(ids)) != i)).any() or (
                    (old_ids == ids[i]) & (np.arange(len(ids)) != i)).any():
                raise ValueError('A movement stole another coarse endpoint')
        old_score = saved['old_local_scores'][moved]
        new_score = np.column_stack((geo,diff))[moved]
        old_margin = saved['old_local_margins'][moved]
        new_margin = saved['new_local_margins'][moved]
        available = np.isfinite(new_score)
        gain = np.nansum(new_score-old_score, axis=1) / available.sum(axis=1)
        if (not np.array_equal(np.isfinite(old_score), available)
                or np.any(old_score[available] > new_score[available] + 1e-6)
                or not np.allclose(gain, saved['local_gain'][moved], atol=1e-6)
                or np.any(gain < min_gain-1e-6) or not np.isfinite(old_margin).all()
                or not np.isfinite(new_margin).all() or np.any(new_margin < min_margin-1e-6)
                or np.any(new_margin < old_margin-1e-6)):
            raise ValueError('Saved movement did not pass the same-evidence local guard')
        K = np.asarray(cfg.meta.rgb_intrinsic)
        Kd = np.asarray(cfg.meta.dpt_intrinsic)
        truth = np.linalg.inv(ground_truth(pair, cfg))

        def close(pix, indices):
            y, x = v[indices], u[indices]
            xyz = backproject(np.column_stack((x,y)), depth[y,x], Kd)
            points = xyz @ truth[:3,:3].T + truth[:3,3]
            front = points[:,2] > 1e-6
            projected = points[front] @ K.T
            residual = np.linalg.norm(projected[:,:2] / projected[:,2:] - pix[front], axis=1)
            close = np.zeros(len(pix), dtype=bool)
            close[front] = residual <= 12
            return close

        was, now = close(old_uv, old_ids), close(uv, ids)
        row.update(gt_reprojection_le12=int(now.sum()), coarse_gt_reprojection_le12=int(was.sum()),
                   rescued=int((~was & now).sum()), harmed=int((was & ~now).sum()),
                   moved_correct_before_after=int((was & now & moved).sum()),
                   moved_wrong_before_after=int((~was & ~now & moved).sum()), moved=int(moved.sum()))
        return row


def aggregate(rows):
    result = {'pairs': len(rows)}
    for k in ('ir', 'fmr', 'rr', 'rre_deg', 'rte_m'):
        valid = [row[k] for row in rows if row[k] is not None]
        result[k] = float(np.mean(valid)) if valid else None
        if k in ('rre_deg', 'rte_m'):
            result[k + '_n'] = len(valid)
            success = [row[k] for row in rows if row['rr']]
            result[k + '_success'] = float(np.mean(success)) if success else None
    result['failed_to_output'] = sum(row['rre_deg'] is None for row in rows)
    return result
