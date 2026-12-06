"""Read independent scores and verify that A exactly reproduces v3's saved coarse pairs."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def concise(data):
    metrics = data['summary']
    keys = ('pairs', 'ir', 'fmr', 'rr', 'rre_deg', 'rte_m', 'rre_deg_n', 'failed_to_output',
            'total_median_s', 'total_p90_s', 'matching_median_s')
    result = {k: metrics[k] for k in keys}
    rows = data['pairs']
    for k in ('matches', 'moved', 'rescued', 'harmed', 'coarse_gt_reprojection_le12', 'gt_reprojection_le12',
              'moved_correct_before_after', 'moved_wrong_before_after'):
        result[k] = sum(row[k] for row in rows)
    result['examined'] = sum(row['diagnostics']['matching']['examined'] for row in rows)
    result['accepted'] = result['pairs'] - result['failed_to_output']
    result['registration_successes'] = sum(row['rr'] for row in rows)
    result['pairs_at_least_8_within_12px'] = sum(row['gt_reprojection_le12'] >= 8 for row in rows)
    assert result['gt_reprojection_le12'] == result['coarse_gt_reprojection_le12'] + result['rescued'] - result['harmed']
    assert result['moved'] == sum(result[k] for k in ('rescued','harmed','moved_correct_before_after','moved_wrong_before_after'))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--smoke-only', action='store_true')
    args = p.parse_args()
    expected = {'3dmatch':(584, 'sun3d-home_md-home_md_scan9_2012_sep_30'),
                'kitti':(198, '2011_09_26_drive_0079_sync'), 'scannet':(219, 'scene0057_01')}
    result = {}
    for ds,(start,scene) in expected.items():
        smoke = read(args.root/f'smoke-{ds}/metrics.json')
        assert smoke['dataset']==ds and len(smoke['pairs'])==2
        result[ds] = {'smoke':concise(smoke)}
        if args.smoke_only:
            continue
        paths = {mode:args.root/f'heldout-{mode}-{ds}' for mode in ('A','guard')}
        scores = {k:read(d/'metrics.json') for k,d in paths.items()}
        for k,d in paths.items():
            manifest=read(d/'manifest.json')
            assert manifest['start']==start and manifest['limit']==12 and scores[k]['dataset']==ds
            assert manifest['fine']['coarse_only']==(k=='A')
            assert manifest['guard']['min_local_gain']==0.015
        a,b = (scores[k]['pairs'] for k in ('A','guard'))
        assert len(a)==len(b)==12
        assert {x['pair'][0] for x in a}=={scene} and scene not in {x['pair'][0] for x in smoke['pairs']}
        for left,right in zip(a,b):
            assert left['pair']==right['pair'] and left['matches']==right['matches']
            assert left['gt_reprojection_le12']==right['coarse_gt_reprojection_le12']
            with np.load(paths['A']/left['file'],allow_pickle=False) as x, np.load(paths['guard']/right['file'],allow_pickle=False) as y:
                assert np.array_equal(x['uv'],y['base_uv'])
                assert np.array_equal(x['point_ids'],y['base_point_ids'])
                if not y['moved'].any():
                    assert np.array_equal(x['transform'],y['transform'])
        result[ds].update({k:concise(v) for k,v in scores.items()})
    dst=args.root/('smoke_summary.json' if args.smoke_only else 'comparison.json')
    with dst.open('x') as f:
        f.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for ds,row in result.items():
        for k,r in row.items():
            print(ds,k,'pairs',r['pairs'],'poses',r['accepted'],'RR pass',r['registration_successes'],
                  'moves',r['moved'],'rescued/harmed',r['rescued'],r['harmed'],
                  '12px',r['gt_reprojection_le12'],'/',r['matches'],
                  'IR/FMR',round(100*r['ir'],2),round(100*r['fmr'],2),
                  'in-memory median ms',round(1000*r['total_median_s'],1))


if __name__=='__main__':
    main()
