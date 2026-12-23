"""Protocol-consistent scene macro summaries for SwapView-3L pilot JSONs.

- RR: scene mean over fixed denominator (invalid/missing pose = RR 0), then
  equal-weight macro across scenes.
- RRE/RTE: per-scene mean & median over pose-valid pairs, then equal-weight
  macro across scenes; invalid pairs still counted in bad_pose.
- Also reports pair-level W/L/T vs native_D5_top1.
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
import numpy as np


def invalid_metrics():
    return dict(RR=0, pose_valid=False, RRE=None, RTE=None, bad_pose=True)


def summarize_rows(rows, expected_ids=None, scene_by_id=None, baseline='native_D5_top1'):
    """Fixed-denominator protocol summary; error/missing rows are failures."""
    scene_by_id = dict(scene_by_id or {})
    provided = {r.get('pair_id'): r for r in rows}
    for r in rows:
        if r.get('pair_id') is not None and r.get('scene') is not None:
            scene_by_id.setdefault(r.get('pair_id'), r.get('scene'))
    if expected_ids is None:
        expected_ids = [r.get('pair_id') for r in rows]
    expected_ids = list(expected_ids)
    error_ids = []
    norm_rows = []
    for pid in expected_ids:
        r = provided.get(pid)
        if r is None:
            r = dict(pair_id=pid, scene=scene_by_id.get(pid, '__missing__'),
                     error='missing_row', selected_metrics={})
        if r.get('error') is not None:
            error_ids.append(pid)
        norm_rows.append(r)
    rows = norm_rows
    if not rows:
        return dict(n=0, n_errors=0, error='no expected rows')
    scenes = sorted({r.get('scene', '__missing__') for r in rows})
    methods = []
    for r in rows:
        for k in (r.get('selected_metrics') or {}).keys():
            if k not in methods:
                methods.append(k)
    if not methods:
        methods = [baseline]
    out = dict(n=len(rows), n_errors=len(error_ids), error_ids=error_ids,
               n_scenes=len(scenes), scenes=scenes, methods={})
    for m in methods:
        per_scene = []
        for sc in scenes:
            sub = [r for r in rows if r.get('scene', '__missing__') == sc]
            ms = []
            for r in sub:
                x = None if r.get('error') is not None else (r.get('selected_metrics') or {}).get(m)
                ms.append(invalid_metrics() if x is None else x)
            rr = [int(float(x.get('RR', 0))) for x in ms]
            bad = [bool(x.get('bad_pose', True)) for x in ms]
            pose = [x for x in ms if x.get('pose_valid') and
                    x.get('RRE') is not None and x.get('RTE') is not None and
                    np.isfinite(x['RRE']) and np.isfinite(x['RTE'])]
            rre = [float(x['RRE']) for x in pose]
            rte = [float(x['RTE']) for x in pose]
            per_scene.append(dict(
                scene=sc, n=len(sub), n_pose_valid=len(pose),
                RR=float(np.mean(rr)), bad_pose=int(sum(bad)),
                bad_rate=float(np.mean(bad)),
                RRE_mean=float(np.mean(rre)) if rre else None,
                RRE_median=float(np.median(rre)) if rre else None,
                RTE_mean=float(np.mean(rte)) if rte else None,
                RTE_median=float(np.median(rte)) if rte else None))
        def macro(key):
            vals = [s[key] for s in per_scene if s[key] is not None]
            return float(np.mean(vals)) if vals else None
        out['methods'][m] = dict(
            RR=macro('RR'), bad_pose=int(sum(s['bad_pose'] for s in per_scene)),
            bad_rate=macro('bad_rate'),
            RRE_mean=macro('RRE_mean'), RRE_median=macro('RRE_median'),
            RTE_mean=macro('RTE_mean'), RTE_median=macro('RTE_median'),
            per_scene=per_scene)
    if baseline in methods:
        for m in methods:
            w = l = t = 0
            for r in rows:
                if r.get('error') is not None:
                    ra = rb = 0
                else:
                    a = (r.get('selected_metrics') or {}).get(m) or invalid_metrics()
                    b = (r.get('selected_metrics') or {}).get(baseline) or invalid_metrics()
                    ra = int(float(a.get('RR', 0))); rb = int(float(b.get('RR', 0)))
                if ra > rb: w += 1
                elif ra < rb: l += 1
                else: t += 1
            out['methods'][m]['vs_%s' % baseline] = dict(W=w, L=l, T=t)
    return out


def summarize_file(path, baseline='native_D5_top1'):
    d = json.load(open(path))
    rows = d.get('rows', [])
    meta = d.get('meta', {})
    expected_ids = meta.get('ids')
    if expected_ids is None:
        expected_ids = [r.get('pair_id') for r in rows]
    # scene mapping for missing rows: use row scenes, else load manifest if named
    scene_by_id = {r.get('pair_id'): r.get('scene') for r in rows if r.get('scene') is not None}
    missing_scene = any(pid not in scene_by_id for pid in expected_ids)
    if missing_scene and meta.get('dataset'):
        try:
            from experiments.freereg_swapview.swapview_common import load_manifest
            man = load_manifest(meta['dataset'])
            for pid in expected_ids:
                if pid in man:
                    scene_by_id[pid] = man[pid].get('scene')
        except Exception:
            pass
    out = summarize_rows(rows, expected_ids=expected_ids, scene_by_id=scene_by_id,
                         baseline=baseline)
    out['wall_s'] = meta.get('wall_s')
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    res = {}
    for p in a.paths:
        res[Path(p).name] = summarize_file(p)
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == '__main__':
    main()
