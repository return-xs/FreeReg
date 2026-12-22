"""Offline builder for whitelisted inference-only manifests (no GT pose fields).

Reads the frozen evaluation manifest ONLY here/offline and writes a separate
whitelisted artifact used by Phase-1 scoring and evidence reuse:
  pair_id, scene (identity/statistics only), image_file, cloud_file,
  target_cloud, intrinsics (ScanNet only).
No GT poses/depths/metrics are copied. The full GT manifest is read only by
the offline metrics cache builder and Phase-2 evaluator.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_multirep.multirep_common import (
    get_dataset_spec, sha256_file, index_unique_pair_rows,
    load_inference_manifest, INFERENCE_MANIFEST_FIELDS,
)


def build_manifest(dataset):
    spec = get_dataset_spec(dataset)
    rows = json.load(open(spec['manifest']))['pairs']
    src_index = index_unique_pair_rows(rows, source=f'{dataset}:manifest')
    if len(src_index) != int(spec['n_pairs']):
        raise ValueError(f'{dataset}: manifest pair count mismatch')
    pairs = []
    for r in rows:
        rec = {k: r[k] for k in INFERENCE_MANIFEST_FIELDS if k in r}
        pairs.append(rec)
    out = dict(
        meta=dict(protocol='MULTIREP-INFERENCE-MANIFEST-20261221', dataset=dataset,
                  n=len(pairs), fields=list(INFERENCE_MANIFEST_FIELDS),
                  source_manifest=str(spec['manifest']),
                  source_manifest_sha256=sha256_file(spec['manifest'])['sha256'],
                  note='Phase-1/reuse whitelist only: identity + input paths + intrinsics; '
                       'no GT poses/depths/metrics; generated offline from frozen manifest'),
        pairs=pairs)
    # Validate the written contract (rejects forbidden/extra fields) before writing.
    # Local import avoids loading GT manifest in Phase-1; here only validates whitelist.
    out_path = Path(spec['inference_manifest'])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(out_path, 'w'), allow_nan=False)
    load_inference_manifest(dataset)  # read-back contract validation (no GT manifest read)
    return out_path, len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=('7scenes', 'scannet', 'all'), default='all')
    a = ap.parse_args()
    dss = ('7scenes', 'scannet') if a.dataset == 'all' else (a.dataset,)
    for ds in dss:
        p, n = build_manifest(ds)
        print('wrote', p, 'dataset', ds, 'pairs', n, flush=True)


if __name__ == '__main__':
    main()
