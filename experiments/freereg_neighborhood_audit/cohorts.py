"""Frozen cohorts for the read-only neighborhood-support diagnostic.

Pair keys are copied from the stored original-arm metrics of the exact runs that
produced them; ``audit.py`` re-checks that each pair is an original failure in
those metrics before reading any feature.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PRIMARY = [
    ('3dmatch', 'output/freereg_geometry_fusion/development-3dmatch',
     'output/freereg_evidence_fusion/rank-3dmatch/metrics.json',
     [('sun3d-home_at-home_at_scan1_2013_jan_1', '18', '21')]),
    ('scannet', 'output/freereg_geometry_fusion/development-edge-scannet',
     'output/freereg_evidence_fusion/rank-scannet/metrics.json',
     [('scene0030_02', '9', '10'),
      ('scene0208_00', '10', '11'),
      ('scene0208_00', '18', '19'),
      ('scene0208_00', '26', '27')]),
]

SECONDARY = [
    ('kitti', 'output/freereg_depthlatent/heldout-kitti/original',
     'output/freereg_depthlatent/heldout-kitti/direct-shared/metrics.json',
     [('2011_09_26_drive_0079_sync', '2', '5'),
      ('2011_09_26_drive_0079_sync', '3', '6')]),
]

COHORTS = {'primary': PRIMARY, 'secondary': SECONDARY}


def assert_original_failures(metrics_path, keys):
    """Each pair must be an original-arm registration failure in that run."""
    import json
    rows = json.loads(Path(metrics_path).read_text())['samples']['original']
    failed = {tuple(r['pair']) for r in rows if not r['rr']}
    missing = [k for k in keys if tuple(k) not in failed]
    if missing:
        raise ValueError(f'not original failures in {metrics_path}: {missing}')
