"""Run the frozen D1-D evaluator on the approved ScanNet 551-pair split.

This wrapper does not change selection or evaluation logic. It registers the
frozen approved ScanNet scenario (exact input file sha256 fingerprints) in the
existing evaluator's APPROVED_INPUTS table and then invokes its main entry point
unchanged. The original 7Scenes evaluator remains byte-identical to the one
used for the archived 7Scenes formal result.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))

from experiments.freereg_d1d import eval_full_d1d as E

E.APPROVED_INPUTS['scannet_full'] = dict(
    dataset='scannet', n=551, smoke=False, files={
        'pairs_file': (
            'output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json',
            'c4d5acfb4b5203b108d84f1e08a5e1f6a834a2e89c402aa17add08f7b012331c'),
        'sp_candidates': (
            'output/freereg_swapview/structural_full_scannet551_rep_dense_grid_raw.json',
            '0a43dd351f7d539f8809141c5ea463ddd56b876934f900dbf52c05d74cdf8671'),
        'd4_candidates': (
            'output/freereg_swapview/tf_candidates_scannet551.json',
            '62a41d408e1952277f92b55dd6a7ca3200d1b1fb94779988a77f108ec4193c71'),
        'anchor_file': (
            'output/freereg_coarsepose/scannet_2d3d/TF_GLOBAL_CONF_ADAP_V2.json',
            '05be392d35676f302192f9996c2139e1e3739e12207d88da544af2a7c77ab546'),
        'baseline_compare_json': (
            'output/freereg_coarsepose/scannet_2d3d/compare_scannet_test_overlap50_agreement_v2_conf_adap_v2.json',
            'ff49c9550f04b4ebc1a9d73b0c6f7fe61b3ddcbcc0b376fa17a4cd757c4bc3cd'),
        'reference_anchor_d5_json': (
            'output/freereg_swapview/full_eval_anchor_d5_scannet_anchor_d4_sp.json',
            'bc7432bcb9d3fa482a7f9ed678cd6819e64f74036791d0d7c7311fdf365fc2ef'),
        'reference_d1a_json': (
            'output/freereg_swapview/full_eval_d1a_rotation_scannet.json',
            '24f7a7fbce9c51afa184bbc4f51817d257f2f908070863cca76fadaf3c3c0358'),
    })

_SCANNET_D4_PATH = str(
    (ROOT / 'output/freereg_swapview/tf_candidates_scannet551.json').resolve())
_ORIG_LOAD_ROWS = E.load_rows


def _load_rows_adapter(path, name):
    """Preserve rows; for the approved ScanNet D4 file only, fill metadata n.

    The frozen 7Scenes evaluator expects top-level ``n`` in D4 metadata. The
    frozen ScanNet D4 JSON has 551 rows but omits top-level ``n``; this adapter
    copies metadata with ``n=len(rows)`` only for that exact approved path.
    Hash/duplicate-ID/manifest-membership/candidate checks are unchanged.
    """
    rows, meta = _ORIG_LOAD_ROWS(path, name)
    p = Path(path)
    p_abs = p if p.is_absolute() else (ROOT / p)
    if str(p_abs.resolve()) == _SCANNET_D4_PATH:
        meta = dict(meta)
        if meta.get('n') is None:
            meta['n'] = len(rows)
        if int(meta['n']) != len(rows):
            raise SystemExit(
                f'ScanNet D4 row count mismatch: n={meta["n"]} rows={len(rows)}')
    return rows, meta


E.load_rows = _load_rows_adapter

if __name__ == '__main__':
    E.main()
