"""Reconstruct D4-PriorFusion-Full fallback pose files from frozen GT-free multirep selections."""
from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.freereg_d4prior.d4prior_common import (
    OUT, D4PRIOR_VERSION, load_inference_manifest, pair_fingerprints,
    code_fingerprint, sha256_file, sha256_json, atomic_write_json, valid_T, read_json,
)
from experiments.freereg_multirep.multirep_common import (
    get_dataset_spec, load_proposal_rows, pose_hash,
)


def _find_T(maps, pid, source, rank):
    if source == 'anchor':
        return np.asarray(maps['anchor'][pid]['T'], dtype=np.float64)
    row = maps[source][pid]
    cs = row.get('candidates') or []
    for c in cs:
        if int(c.get('rank', -1)) == int(rank):
            return np.asarray(c['T'], dtype=np.float64)
    if 0 <= int(rank) < len(cs):
        return np.asarray(cs[int(rank)]['T'], dtype=np.float64)
    raise ValueError(f'{pid}: missing candidate source={source} rank={rank}')


def build_for_dataset(dataset):
    spec = get_dataset_spec(dataset)
    manifest_path, rows = load_inference_manifest(dataset)
    original_manifest_sha = sha256_file(spec['manifest'])
    evidence_path = (OUT / f'fallback_evidence_{dataset}.json')
    if dataset == '7scenes':
        # use the re-verified control evidence if present; else original
        cand = ROOT / 'output/freereg_d1d/multirep_evidence_7s_control.json'
        src = cand if cand.is_file() else ROOT / 'output/freereg_d1d/multirep_evidence_7s.json'
    else:
        src = ROOT / 'output/freereg_d1d/multirep_evidence_scannet.json'
    ev = read_json(src)
    if ev.get('meta', {}).get('dataset') != dataset:
        raise ValueError('evidence dataset mismatch')
    ev_by = {r['pair_id']: r for r in ev['rows']}
    maps = load_proposal_rows(dataset)
    code_fp, _ = code_fingerprint()
    out_rows = []; fp_pairs = []
    for r in rows:
        pid = r['pair_id']
        e = ev_by.get(pid)
        if e is None:
            raise ValueError(f'{dataset}: missing evidence row {pid}')
        sel = e['selections']['pool_unique']['M_dual']
        src_name = sel['source']; rank = int(sel['rank'])
        T = _find_T(maps, pid, src_name, rank)
        if not valid_T(T):
            raise ValueError(f'{dataset}: invalid fallback T {pid}')
        ph = pose_hash(T)
        if sel.get('pose_hash') and ph != sel['pose_hash']:
            raise ValueError(f'{dataset}: pose hash mismatch {pid}')
        fpr = pair_fingerprints(dataset, r, sha256_file(manifest_path))
        out_rows.append(dict(
            pair_id=pid, scene=r.get('scene'), status='ok', T=T.tolist(),
            arm='D4_FULL_FALLBACK', selected_index=int(sel.get('pool_index', -1)),
            selected_source=src_name, selected_rank=rank,
            selected_candidate_id=sel.get('candidate_id'),
            selected_score=None, n_candidates=int(e.get('n_pool_unique', 0)),
            input_fingerprint=fpr['input_fingerprint'],
            code_fingerprint=code_fp,
        ))
        fp_pairs.append([pid, fpr['input_fingerprint']])
    n = len(rows)
    meta = dict(
        architecture='D4-PriorFusion-Full', architecture_version=D4PRIOR_VERSION,
        arm='D4_FULL_FALLBACK', dataset=dataset,
        manifest=str(Path(manifest_path).resolve()), manifest_sha256=sha256_file(manifest_path),
        n_manifest=n, n_selected=n, n_processed=n, n_success=n, n_errors=0, n_missing=0,
        complete=True, subset=False, allow_complete=True, inference_only=True, gt_read=False,
        code_fingerprint=code_fp, row_fingerprints_sha256=sha256_json(fp_pairs),
        wall_s=0.0, n_reused=0, n_new=0, jobs=0,
        fallback=dict(reason='D4-PriorFusion two-field/D5-only M1 NO-GO',
                      evidence_source=str(src), evidence_sha256=sha256_file(src),
                      selection='pool_unique x M_dual',
                      proposal_files={k: str(v[0]) for k, v in spec['proposal_files'].items()},
                      gt_free_selection=True),
    )
    doc = dict(meta=meta, rows=out_rows)
    outp = OUT / 'formal' / f'{ {"7scenes":"7s","scannet":"sn"}[dataset] }_D4_FULL_FALLBACK_poses.json'
    atomic_write_json(outp, doc, indent=1)
    print(f'WROTE fallback poses {dataset} n={n} out={outp}', flush=True)
    return outp


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    for ds in (['7scenes', 'scannet'] if mode == 'all' else [mode]):
        build_for_dataset(ds)


if __name__ == '__main__':
    main()
