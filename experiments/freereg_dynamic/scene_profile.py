"""Scene profiler: inference-time cues used to route evidence sources.

Everything here is available before any ground truth: monocular depth
statistics, measured-depth validity, candidate geometry, and raw render /
sparse scores of the hypotheses.
"""
import numpy as np


def depth_stats(src_depth):
    z = src_depth[np.isfinite(src_depth) & (src_depth > 0)]
    if z.size == 0:
        # no usable monocular depth: treat as the far regime (sparse evidence)
        return dict(log_depth=float('inf'), depth_p95=0.0)
    return dict(log_depth=float(np.log(np.median(z) + 1e-6)),
                depth_p95=float(np.percentile(z, 95)))


def source_stats(sensor_depth):
    return dict(target_valid=float((sensor_depth > 0).mean()))


def candidate_stats(renders, sparses, support):
    rb = int(np.argmin(renders))
    sb = int(np.argmax(sparses))
    return dict(render_best=float(renders[rb]), sparse_best=float(sparses[sb]),
                render_pick=rb, sparse_pick=sb,
                sup_best=int(max(support)) if len(support) else 0)


def margin(scores, best, poses, ang=5.0, trans=0.10, larger=False):
    """Gap between the chosen hypothesis and the best *different* hypothesis."""
    vals = []
    for i in range(len(scores)):
        if i == best:
            continue
        D = np.linalg.inv(poses[best]) @ poses[i]
        a = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
        if a < ang and np.linalg.norm(D[:3, 3]) < trans:
            continue
        vals.append(scores[i])
    if not vals:
        return 0.0
    return float(scores[best] - max(vals)) if larger else float(min(vals) - scores[best])


def fair_sparse_scores(poses, su, tu, u0, u1, tx, Xma, K, th=5.0):
    """Inlier count of each pose on ONE common union edge set.

    Candidate-level `sparse` in the candidate files is computed on each arm's
    own edges, which is not comparable across arms; this is the unified-edge
    version used for the sparse expert.
    """
    uv = np.vstack([su, u0]) if len(u0) else np.asarray(su, float)
    X = np.vstack([tx, Xma]) if len(u0) else np.asarray(tx, float)
    out = []
    for T in poses:
        Ti = np.linalg.inv(T)
        Xs = X @ Ti[:3, :3].T + Ti[:3, 3]
        z = Xs[:, 2]
        ok = z > 1e-3
        u = np.stack([Xs[:, 0] / np.maximum(z, 1e-9) * K[0, 0] + K[0, 2],
                      Xs[:, 1] / np.maximum(z, 1e-9) * K[1, 1] + K[1, 2]], 1)
        err = np.linalg.norm(u - uv, axis=1)
        out.append(int(np.sum((err < th) & ok)))
    return out


def fair_sparse_inliers(poses, su, tu, u0, u1, tx, Xma, K, th=5.0):
    """Like fair_sparse_scores but also returns the inlier correspondences."""
    uv = np.vstack([su, u0]) if len(u0) else np.asarray(su, float)
    X = np.vstack([tx, Xma]) if len(u0) else np.asarray(tx, float)
    counts, inls = [], []
    for T in poses:
        Ti = np.linalg.inv(T)
        Xs = X @ Ti[:3, :3].T + Ti[:3, 3]
        z = Xs[:, 2]
        ok = z > 1e-3
        u = np.stack([Xs[:, 0] / np.maximum(z, 1e-9) * K[0, 0] + K[0, 2],
                      Xs[:, 1] / np.maximum(z, 1e-9) * K[1, 1] + K[1, 2]], 1)
        err = np.linalg.norm(u - uv, axis=1)
        m = (err < th) & ok
        counts.append(int(m.sum()))
        inls.append((uv[m], X[m]))
    return counts, inls
