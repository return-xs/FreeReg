"""Frozen novel-scene protocol for the strict RoMa fusion confirmation.

These scenes were not used in the development or reuse sets, nor in any earlier
pilot (checked against refine-logs/ and research-wiki/). The list is frozen
before running the confirmation; do not add scenes after seeing results.

KITTI: all four downloaded sequences have already been used somewhere in the
project, so there is no novel KITTI sequence available locally; the strict
combo is confirmed on 3DMatch and ScanNet only.
"""

NOVEL_SCENES = {
    '3dmatch': [
        'sun3d-mit_lab_hj-lab_hj_tea_nov_2_2012_scan1_erika',
    ],
    'kitti': [],
    'scannet': [
        'scene0224_00',
        'scene0229_01',
        'scene0231_01',
        'scene0262_01',
        'scene0286_02',
        'scene0335_02',
        'scene0353_00',
        'scene0457_01',
        'scene0575_02',
        'scene0676_01',
    ],
}

PAIRS_PER_SCENE = 4
