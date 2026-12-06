"""Training-free evidence router.

The full-dataset study found that no per-pair classifier beats the best fixed
selector inside a domain, while a scene-regime switch captures the indoor /
outdoor split (render consistency indoors, sparse inlier mass outdoors). This
module therefore routes on a *measured scene regime* rather than on dataset
identity:

  regime = "near"  if log(median monocular depth) < depth_threshold
  regime = "far"   otherwise

Inside the near regime the render score is used; inside the far regime the
sparse inlier mass is used. A second gate can override the render choice when
no hypothesis explains the depth at all (render_best > quality_threshold),
which is the signature of unreliable monocular depth.

Thresholds live in `router.json`; they are calibrated on development scenes
only (no test-scene data), and there is no learned parameter beyond these two
scalars.
"""
import json
from pathlib import Path

DEFAULTS = dict(depth_threshold=1.2, render_quality_threshold=0.14,
                quality_gate=False)


class DynamicRouter:
    def __init__(self, config=None):
        cfg = dict(DEFAULTS)
        if config is not None:
            cfg.update(config)
        self.cfg = cfg

    @classmethod
    def from_file(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def route(self, profile):
        """Return 'render' or 'sparse' for one pair."""
        if self.cfg.get('quality_gate') and \
                profile['render_best'] > self.cfg['render_quality_threshold']:
            return 'sparse'
        if profile['log_depth'] < self.cfg['depth_threshold']:
            return 'render'
        return 'sparse'

    def choose(self, profile, render_pick, sparse_pick):
        return render_pick if self.route(profile) == 'render' else sparse_pick
