"""Verified actual cost/FPS report for RGBDScenesV2 R0 (GT-free artifacts only).

Verifies selection binding, default-method verification/match/selection SHA,
DA3/cache provenance, proposal contracts, and complete cold-build runtime
records bound to current inputs. Publishes:
- selector-only FPS (full R0 and actual default-only run);
- cache-amortized marginal FPS (proposals + selection, caches already built);
- end-to-end first-build FPS only if a complete cold-build record exists for
  every stage bound to the current manifest/inputs/DA3 provenance (otherwise
  reports unavailable, never substitutes partial rebuild or all-hit timing).
Walls are actual concurrent stage wall clocks; no per-pair sums/estimates.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_rgbdv2.rgbdv2_common import (
    BASE, INFERENCE_MANIFEST, DA3_JOBS, load_inference_manifest, sha256_file,
    hash_inputs, N_EXPECTED,
)
from experiments.freereg_rgbdv2.rgbdv2_binding import (
    load_proposal_bundle, validate_selection_binding,
)
from experiments.freereg_rgbdv2.rgbdv2_provenance import (
    verify_da3_provenance, verify_src_caches_for_rows, verify_tgt_caches_for_rows,
    target_inputs_sha256,
)


def _runtime(stage):
    p = BASE / 'runtime' / f'{stage}.json'
    if not p.is_file():
        return []
    d = json.load(open(p))
    return d if isinstance(d, list) else d.get('runs', [])


def _proposal_meta(path):
    d = json.load(open(path))
    m = d.get('meta') or d
    wall = m.get('wall_s') if 'wall_s' in m else d.get('wall_s')
    if wall is None:
        raise ValueError(f'proposal missing wall_s: {path}')
    return dict(wall_s=float(wall), jobs=(m.get('jobs') if 'jobs' in m else d.get('jobs')),
                n=(m.get('n') if 'n' in m else d.get('n')),
                env=(m.get('env') if 'env' in m else d.get('env')),
                path=str(path))


def _cold_record(runs, stage, expected_n, manifest_sha, extra):
    """Full cold build record (built==n_tasks, hits==0, complete, matching inputs)."""
    cands = []
    for r in runs:
        if r.get('complete') is not True:
            continue
        if int(r.get('hits', -1)) != 0 or int(r.get('built', -1)) != expected_n:
            continue
        if int(r.get('n_tasks', -1)) != expected_n:
            continue
        if r.get('inference_manifest_sha256') != manifest_sha:
            continue
        if any(r.get(k) != v for k, v in extra.items()):
            continue
        cands.append(r)
    return cands[-1] if cands else None


def _stage_record(sel, default_doc, sel_path, default_path, manifest_sha, rows, prov_map, da3_meta_sha, target_sha):
    # selection verified before call
    sel_meta = sel['meta']; dm = default_doc['meta']
    if dm.get('complete') is not True or dm.get('subset') is True:
        raise ValueError('default-only artifact not complete official output')
    if int(dm.get('n', -1)) != N_EXPECTED or int(dm.get('n_errors', 1)) != 0:
        raise ValueError('default-only artifact incomplete/errors')
    if int(dm.get('n_manifest', -1)) != N_EXPECTED:
        raise ValueError('default-only n_manifest mismatch')
    if dm.get('default_match_full_selection') is not True or dm.get('default_match_mismatches') != 0:
        raise ValueError('default-only did not verify match to full selection')
    if dm.get('verified_selection_sha256') != sha256_file(sel_path):
        raise ValueError('default-only verification bound to different selection file')
    if dm.get('inference_manifest_sha256') != manifest_sha:
        raise ValueError('default-only manifest digest mismatch')
    if dm.get('da3_meta_sha256') != da3_meta_sha:
        raise ValueError('default-only da3_meta_sha256 mismatch current verified DA3')
    if dm.get('base') != str(BASE.resolve()):
        raise ValueError('default-only base mismatch')
    if dm.get('target_inputs_sha256') != target_sha:
        raise ValueError('default-only target_inputs_sha256 mismatch current inputs')
    dsp = dm.get('proposal_file_sha256') or {}
    for k in ('anchor', 'd4', 'sp_raw'):
        if dsp.get(k) != sel_meta['proposal_file_sha256'].get(k):
            raise ValueError(f'default-only {k} proposal digest mismatch')
    drow_ids = [r.get('pair_id') for r in default_doc.get('rows', [])]
    if len(drow_ids) != N_EXPECTED or len(set(drow_ids)) != N_EXPECTED or \
            set(drow_ids) != {r['pair_id'] for r in rows}:
        raise ValueError('default-only pair ids mismatch')
    if any(r.get('error') is not None for r in default_doc.get('rows', [])):
        raise ValueError('default-only has errored rows')
    # proposal artifacts (verified against selection meta digests)
    pfiles = sel_meta['proposal_files']; digests = sel_meta['proposal_file_sha256']
    props = {}
    for k in ('anchor', 'd4', 'sp_raw', 'sp_filled', 'sp_point'):
        p = Path(pfiles[k])
        if sha256_file(p) != digests.get(k):
            raise ValueError(f'proposal {k} digest mismatch cost report')
        props[k] = _proposal_meta(p)
    # runtime cold build identities
    uniq_img = sorted({r['image_file'] for r in rows})
    uniq_cloud = sorted({r['target_cloud'] for r in rows})
    cur_target_sha = target_sha
    K_by_da3 = {str((BASE / 'da3' / r['image_file'].replace('.png', '.npy')).resolve()): r['intrinsics']
                for r in rows}
    cur_src_sha = hash_inputs([[str((BASE / 'da3' / img.replace('.png', '.npy')).resolve()),
                                prov_map[str((BASE / 'da3' / img.replace('.png', '.npy')).resolve())]['out_sha256'],
                                K_by_da3[str((BASE / 'da3' / img.replace('.png', '.npy')).resolve())],
                                sha256_file(K_by_da3[str((BASE / 'da3' / img.replace('.png', '.npy')).resolve())])]
                               for img in uniq_img])
    da3_jobs_sha = sha256_file(DA3_JOBS)
    da3_meta_sha = sha256_file(BASE / 'da3_meta.json')
    stages = {}
    stage_specs = {
        'jobs': None,
        'target_depth': dict(inputs_sha256=cur_target_sha),
        'cache_src': dict(inputs_sha256=cur_src_sha, da3_meta_sha256=da3_meta_sha),
        'cache_tgt': dict(inputs_sha256=cur_target_sha),
    }
    for stage in ('jobs', 'target_depth', 'cache_src', 'cache_tgt'):
        runs = _runtime(stage)
        if stage == 'jobs':
            cold = None
            for r in runs:
                if r.get('complete') is True and r.get('inference_manifest_sha256') == manifest_sha and \
                        r.get('job_manifest_sha256') == da3_jobs_sha and int(r.get('n_jobs', -1)) == len(uniq_img):
                    cold = r
        else:
            cold = _cold_record(runs, stage, len(uniq_img) if stage == 'cache_src' else len(uniq_cloud),
                                manifest_sha, stage_specs[stage])
        stages[stage] = dict(cold_build_record=cold, n_runs=len(runs),
                             run_history=[dict(wall_s=r.get('wall_s'), hits=r.get('hits'),
                                               built=r.get('built'), complete=r.get('complete'),
                                               timestamp=r.get('timestamp')) for r in runs])
    missing = [k for k, v in stages.items() if v['cold_build_record'] is None]
    cold_wall = None
    if not missing:
        cold_wall = float(stages['jobs']['cold_build_record']['wall_s']) + \
            float(stages['target_depth']['cold_build_record']['wall_s']) + \
            float(stages['cache_src']['cold_build_record']['wall_s']) + \
            float(stages['cache_tgt']['cold_build_record']['wall_s'])
    da3_wall = float(json.load(open(BASE / 'da3_meta.json'))['wall_s'])
    sel_wall = float(sel_meta['wall_s'])
    def_wall = float(dm['wall_s'])
    prop_full = sum(props[k]['wall_s'] for k in ('anchor', 'd4', 'sp_raw', 'sp_filled', 'sp_point'))
    prop_def = sum(props[k]['wall_s'] for k in ('anchor', 'd4', 'sp_raw'))
    def fps(w):
        return (float(N_EXPECTED) / float(w)) if w and w > 0 else None
    cache_total = (da3_wall + cold_wall) if cold_wall is not None else None
    end_full = (cache_total + prop_full + sel_wall) if cache_total is not None else None
    marg_full = prop_full + sel_wall
    end_def = (cache_total + prop_def + def_wall) if cache_total is not None else None
    marg_def = prop_def + def_wall
    da3_meta = json.load(open(BASE / 'da3_meta.json'))
    return dict(
        dataset='rgbdv2', n_pairs=N_EXPECTED, unique_source_images=len(uniq_img),
        unique_target_clouds=len(uniq_cloud),
        note=('verified GT-free artifacts; actual stage wall clocks under concurrent jobs; '
              'end-to-end first-build published only from complete cold-build records bound to '
              'current manifest/inputs/DA3 provenance; no per-pair sums or estimates.'),
        verification=dict(
            selection_complete=True, default_match_full_selection=True,
            verified_selection_sha256=sha256_file(sel_path),
            default_artifact_sha256=sha256_file(default_path),
            inference_manifest_sha256=manifest_sha,
            proposal_file_sha256=digests,
            da3_meta_sha256=da3_meta_sha),
        selector_only=dict(
            full_r0_selector=dict(wall_s=sel_wall, fps=fps(sel_wall), jobs=sel_meta.get('jobs'),
                                  platform=sel_meta.get('platform'), env=sel_meta.get('env')),
            default_method=dict(wall_s=def_wall, fps=fps(def_wall), jobs=dm.get('jobs'),
                                platform=dm.get('platform'), env=dm.get('env'),
                                default_match_full_selection=True)),
        cache_build=dict(
            da3=dict(wall_s=da3_wall, gpu=da3_meta.get('gpu'), device=da3_meta.get('device'),
                     model=da3_meta.get('model'), model_snapshot=da3_meta.get('model_snapshot'),
                     model_weights_sha256=da3_meta.get('model_weights_sha256'),
                     model_load_s=da3_meta.get('model_load_s'), n_jobs=da3_meta.get('n_jobs'),
                     env=da3_meta.get('env')),
            stages=stages,
            cold_build_available=bool(not missing),
            cold_missing_stages=missing,
            cold_stages_wall_s=cold_wall,
            total_first_build_wall_s=cache_total),
        proposals=dict(per_file=props, full_r0_wall_s=prop_full,
                       default_method_wall_s=prop_def),
        aggregate=dict(
            end_to_end_first_build_full_wall_s=end_full,
            end_to_end_first_build_full_fps=fps(end_full),
            cache_amortized_marginal_full_wall_s=marg_full,
            cache_amortized_marginal_full_fps=fps(marg_full),
            end_to_end_first_build_default_wall_s=end_def,
            end_to_end_first_build_default_fps=fps(end_def),
            cache_amortized_marginal_default_wall_s=marg_def,
            cache_amortized_marginal_default_fps=fps(marg_def)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selection', default=str(ROOT / 'output/freereg_rgbdv2/rgbdv2_selection_r0.json'))
    ap.add_argument('--default-only', default=str(ROOT / 'output/freereg_rgbdv2/rgbdv2_default_method_r0.json'))
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_rgbdv2/rgbdv2_cost_r0.json'))
    a = ap.parse_args()
    rows = load_inference_manifest()
    manifest_sha = sha256_file(INFERENCE_MANIFEST)
    sel_path = Path(a.selection).resolve(); def_path = Path(a.default_only).resolve()
    sel = json.load(open(sel_path)); sm = sel.get('meta') or {}
    if sm.get('complete') is not True or sm.get('subset') is not False or int(sm.get('n', -1)) != N_EXPECTED:
        raise ValueError('selection not complete official 231 output')
    ids = [r['pair_id'] for r in rows]
    if sm.get('inference_manifest_sha256') != manifest_sha:
        raise ValueError('selection manifest digest mismatch')
    pfiles = sm['proposal_files']
    sp_paths = {k: (str(Path(pfiles[k]).resolve()) if pfiles.get(k) else None)
                for k in ('sp_raw', 'sp_filled', 'sp_point')}
    bundle = load_proposal_bundle(Path(pfiles['anchor']).resolve(), Path(pfiles['d4']).resolve(),
                                  sp_paths, expected_ids=set(ids), require_complete=True,
                                  manifest_sha=manifest_sha)
    if bundle['digests'] != sm.get('proposal_file_sha256'):
        raise ValueError('selection proposal digests mismatch actual files')
    # DA3 + cache provenance (hashes model files/depth inputs + K content)
    prov_map, da3_meta_sha = verify_da3_provenance(rows)
    verify_src_caches_for_rows(rows, prov_map, base=BASE)
    verify_tgt_caches_for_rows(rows, base=BASE)
    target_sha = target_inputs_sha256(rows)
    bundle = load_proposal_bundle(Path(pfiles['anchor']).resolve(), Path(pfiles['d4']).resolve(),
                                  sp_paths, expected_ids=set(ids), require_complete=True,
                                  manifest_sha=manifest_sha,
                                  expected_da3_meta_sha256=da3_meta_sha,
                                  expected_base=str(BASE.resolve()),
                                  expected_target_inputs_sha256=target_sha)
    validate_selection_binding(sel, bundle, manifest_sha, require_complete=True,
                               expected_ids=set(ids))
    default_doc = json.load(open(def_path))
    out = _stage_record(sel, default_doc, sel_path, def_path, manifest_sha, rows, prov_map, da3_meta_sha, target_sha)
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_name(outp.name + '.tmp')
    json.dump(out, open(tmp, 'w'), indent=1, allow_nan=False); os.replace(tmp, outp)
    print(json.dumps(out['aggregate'], indent=1))
    print('selector-only full %.2fs (%.3f pairs/s); default %.2fs (%.3f pairs/s)' % (
        out['selector_only']['full_r0_selector']['wall_s'],
        out['selector_only']['full_r0_selector']['fps'],
        out['selector_only']['default_method']['wall_s'],
        out['selector_only']['default_method']['fps']))
    print('cold_build_available', out['cache_build']['cold_build_available'],
          'missing', out['cache_build']['cold_missing_stages'])
    print('saved', outp)


if __name__ == '__main__':
    main()
