"""Build raw-file manifests (no pickle cache, no GT) for inference/eval.

Dev regression = 24 previously-used adjacent pairs (6 scenes x 4 pairs).
Test (fresh)   = 6 unseen scenes x 4 pairs with pre-specified frame gap 5,
                 scene names chosen deterministically by sorted index.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path('/home/data/return/paper_exam/FreeReg')
DATA = ROOT / 'data/scannet'
OUT = ROOT / 'output/freereg_arch/manifests'
# Verified DA3 metric depth (Depth-Anything-3 DA3METRIC-LARGE, offline
# precompute script experiments/freereg_da3/precompute_da3.py); NOT the legacy
# Zoe/FreeReg path data/scannet/*/eval/query/*.depth.gen.npy.
DA3_ROOT = ROOT / 'output/freereg_da3/strict-full-scannet'


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()

DEV_SCENES = ['scene0578_01', 'scene0588_02', 'scene0642_02',
              'scene0661_00', 'scene0694_00', 'scene0701_01']
DEV_PAIRS = [('0', '1'), ('9', '10'), ('18', '19'), ('28', '29')]

TEST_SCENES = ['scene0025_01', 'scene0030_02', 'scene0057_01',
               'scene0146_02', 'scene0197_01', 'scene0208_00']
TEST_PAIRS = [('0', '5'), ('5', '10'), ('10', '15'), ('15', '20')]


def make_manifest(scenes, pairs):
    rows = []
    for sc in scenes:
        for src, tgt in pairs:
            base = DATA / sc
            row = dict(
                pair_id=f'{sc}:{src}->{tgt}', scene=sc, src=src, tgt=tgt,
                source_rgb=str(base / 'query' / f'{src}.color.png'),
                source_depth_da3=str(DA3_ROOT / sc / 'zoe' /
                                     f'{src}.depth.gen.npy'),
                target_raw_depth=str(base / 'query' / f'{tgt}.depth.png'),
                source_pix_calib=str(base / 'query' / 'rgb_intrinsic.txt'),
                target_pix_calib=str(base / 'query' / 'dpt_intrinsic.txt'),
                source_gtd=str(base / 'query' / f'{src}.color.gtd.png'),
                target_gtd=str(base / 'query' / f'{tgt}.depth.gtd.png'),
                source_pose=str(base / 'query' / f'{src}_pose.txt'),
                target_pose=str(base / 'query' / f'{tgt}_pose.txt'),
            )
            for k in ('source_rgb', 'source_depth_da3', 'target_raw_depth',
                      'source_pix_calib', 'target_pix_calib', 'source_gtd',
                      'target_gtd', 'source_pose', 'target_pose'):
                if not Path(row[k]).exists():
                    raise FileNotFoundError(row[k])
            row['hashes'] = {
                k: _md5(row[k]) for k in
                ('source_rgb', 'source_depth_da3', 'target_raw_depth')}
            row['source_depth_model'] = 'DA3METRIC-LARGE'
            row['source_depth_precompute'] = ('experiments/freereg_da3/'
                                              'precompute_da3.py')
            rows.append(row)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = make_manifest(DEV_SCENES, DEV_PAIRS)
    test = make_manifest(TEST_SCENES, TEST_PAIRS)
    json.dump(dict(name='scannet_dev24', dataset='scannet',
                   source_depth_source=str(DA3_ROOT), pairs=dev),
              open(OUT / 'scannet_dev24.json', 'w'), indent=1)
    json.dump(dict(name='scannet_test24', dataset='scannet',
                   source_depth_source=str(DA3_ROOT), pairs=test),
              open(OUT / 'scannet_test24.json', 'w'), indent=1)
    print('dev', len(dev), 'test', len(test))


if __name__ == '__main__':
    main()
