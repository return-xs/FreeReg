"""Independent development and holdout scenes for fusion-hyperparameter tuning.

These ScanNet scenes are disjoint from:
  - old development/confirmation: 0030, 0057, 0146, 0197, 0208, 0223
  - previous novel confirmation: 0224, 0229, 0231, 0262, 0286, 0335, 0353,
    0457, 0575, 0676
  - smoke: 0025
So they are genuinely unused in this project's tuning history.

scene0406_02 is dropped because data/scannet/scene0406_02/query/19.dense.depth.png
is truncated in the local copy (PIL: image file is truncated).
"""

TUNE_SCENES = {
    '3dmatch': [],
    'kitti': [],
    'scannet': [
        'scene0265_02',
        'scene0309_00',
        'scene0334_02',
        'scene0474_01',
        'scene0477_01',
        'scene0493_01',
        'scene0569_00',
    ],
}

HOLDOUT_SCENES = {
    '3dmatch': [],
    'kitti': [],
    'scannet': [
        'scene0578_01',
        'scene0588_02',
        'scene0642_02',
        'scene0661_00',
        'scene0694_00',
        'scene0701_01',
    ],
}

PAIRS_PER_SCENE = 4
