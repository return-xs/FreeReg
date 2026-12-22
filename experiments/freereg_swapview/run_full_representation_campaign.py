"""Resumable full 7Scenes/ScanNet representation-vs-TF-Global-V2 campaign.

Generates full-D4 candidates for 7Scenes (ScanNet D4 already exists), generates
three representation variants for each dataset, and runs the audited full
comparison evaluator.  All heavy work is chunked and resumable: completed chunk
JSON files are reused on restart.  No training/GT is used in candidate generation.
"""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
PYTHON = '/mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python'
OUT = ROOT / 'output/freereg_swapview'
CAMP = OUT / 'full_campaign'
CHUNK_SIZE = 64
JOBS = 16

DATASETS = {
    '7scenes': dict(
        pairs='output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json',
        d4='output/freereg_swapview/tf_candidates_7s_full.json',
        d4_exists=None,
        baseline='output/freereg_coarsepose/7scenes/TF_GLOBAL_CONF_ADAP_V2.json',
        baseline_compare='output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json',
        eval_out='output/freereg_swapview/full_eval_7s_rep3_vs_tfglobal.json',
        eval_log='tmp/full_campaign_logs/eval_7s.log'),
    'scannet': dict(
        pairs='output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json',
        d4='output/freereg_swapview/tf_candidates_scannet551.json',
        d4_exists='output/freereg_swapview/tf_candidates_scannet551.json',
        baseline='output/freereg_coarsepose/scannet_2d3d/TF_GLOBAL_CONF_ADAP_V2.json',
        baseline_compare='output/freereg_coarsepose/scannet_2d3d/compare_scannet_test_overlap50_agreement_v2_conf_adap_v2.json',
        eval_out='output/freereg_swapview/full_eval_scannet_rep3_vs_tfglobal.json',
        eval_log='tmp/full_campaign_logs/eval_scannet.log'),
}
VARIANTS = [
    ('dense_grid+raw', 'dense_source_grid', 'raw_target_field', 'structural_full_{ds}_rep_dense_grid_raw.json'),
    ('dense_grid+filled', 'dense_source_grid', 'filled_target_field', 'structural_full_{ds}_rep_dense_grid_filled.json'),
    ('point2500+raw', 'point_cache_2500', 'raw_target_field', 'structural_full_{ds}_rep_point2500_raw.json'),
]
for ds in DATASETS:
    if ds == 'scannet':
        DATASETS[ds]['d4'] = 'output/freereg_swapview/tf_candidates_scannet551.json'


def log(msg):
    print(time.strftime('[%Y-%m-%d %H:%M:%S]'), msg, flush=True)


def canonical_pairs(pairs_path):
    d = json.load(open(ROOT / pairs_path))
    return d['pairs']


def chunks_for(ds):
    d = DATASETS[ds]
    pairs = canonical_pairs(d['pairs'])
    cdir = CAMP / 'manifests' / ds
    cdir.mkdir(parents=True, exist_ok=True)
    chunks = []
    for i in range(0, len(pairs), CHUNK_SIZE):
        sub = pairs[i:i + CHUNK_SIZE]
        p = cdir / f'chunk_{i // CHUNK_SIZE:03d}.json'
        if not p.is_file():
            tmp = p.with_suffix('.tmp')
            json.dump({'pairs': sub}, open(tmp, 'w'))
            os.replace(tmp, p)
        chunks.append((i // CHUNK_SIZE, p, len(sub)))
    return chunks


def chunk_valid(path, n_expected):
    if not path.is_file():
        return False
    try:
        d = json.load(open(path))
        rows = d.get('rows')
        if not isinstance(rows, list) or len(rows) != n_expected:
            return False
        return all(isinstance(r, dict) and 'pair_id' in r for r in rows)
    except Exception:
        return False


def run_cmd(cmd, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'a') as lf:
        lf.write('\n$ ' + ' '.join(map(str, cmd)) + '\n'); lf.flush()
        rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT)
    return rc


def merge_chunks(task_key, chunks, out_path, kind, ds, variant=None):
    rows_by_id = {}
    first_meta = None
    for idx, cpath, n_expected in chunks:
        cpath_out = CAMP / 'chunks_out' / task_key / f'chunk_{idx:03d}.json'
        if not cpath_out.is_file():
            raise RuntimeError(f'missing chunk output {cpath_out}')
        d = json.load(open(cpath_out))
        rows = d.get('rows')
        if not isinstance(rows, list) or len(rows) != n_expected:
            raise RuntimeError(f'chunk {cpath_out} row count mismatch: {len(rows) if isinstance(rows,list) else None} vs {n_expected}')
        if first_meta is None:
            first_meta = d
        for r in rows:
            pid = r.get('pair_id')
            if pid in rows_by_id:
                raise RuntimeError(f'duplicate pair_id in chunks: {pid}')
            rows_by_id[pid] = r
    pairs = canonical_pairs(DATASETS[ds]['pairs'])
    ids = [p['pair_id'] for p in pairs]
    missing = [p for p in ids if p not in rows_by_id]
    if missing:
        raise RuntimeError(f'missing {len(missing)} pairs in merged output, first={missing[:5]}')
    rows = [rows_by_id[p] for p in ids]
    n_err = sum(bool(r.get('error')) for r in rows)
    if kind == 'd4':
        meta = {k: v for k, v in first_meta.items() if k not in ('rows', 'records')}
        meta['n'] = len(rows)
        meta['merged_from_chunks'] = len(chunks)
        top = dict(meta, rows=rows)
    else:
        base_meta = dict(first_meta.get('meta', {}))
        base_meta['n'] = len(rows)
        base_meta['jobs'] = JOBS
        base_meta['merged_from_chunks'] = len(chunks)
        base_meta['full_campaign_dataset'] = ds
        top = dict(meta=base_meta, rows=rows)
    outp = ROOT / out_path
    outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_suffix('.tmp.json')
    json.dump(top, open(tmp, 'w'), indent=1)
    os.replace(tmp, outp)
    log(f'MERGED {out_path} rows={len(rows)} errors={n_err}')
    return outp


def final_valid(path, ids):
    p = ROOT / path
    if not p.is_file():
        return False
    try:
        d = json.load(open(p))
        rows = d.get('rows')
        if not isinstance(rows, list) or len(rows) != len(ids):
            return False
        if {r.get('pair_id') for r in rows} != set(ids):
            return False
        return True
    except Exception:
        return False


def run_chunked_task(ds, task_key, out_rel, build_cmd):
    ids = [p['pair_id'] for p in canonical_pairs(DATASETS[ds]['pairs'])]
    if final_valid(out_rel, ids):
        log(f'SKIP completed final {out_rel}')
        return
    chunks = chunks_for(ds)
    outdir = CAMP / 'chunks_out' / task_key
    outdir.mkdir(parents=True, exist_ok=True)
    for idx, cpath, n_expected in chunks:
        c_out = outdir / f'chunk_{idx:03d}.json'
        if chunk_valid(c_out, n_expected):
            continue
        cmd = build_cmd(ds, cpath, c_out)
        log(f'RUN {task_key} chunk {idx+1}/{len(chunks)} n={n_expected} -> {c_out.name}')
        t0 = time.time()
        rc = run_cmd(cmd, CAMP / 'logs' / f'{task_key}.log')
        if rc != 0:
            log(f'RETRY {task_key} chunk {idx} rc={rc}')
            rc = run_cmd(cmd, CAMP / 'logs' / f'{task_key}.log')
        if rc != 0 and not chunk_valid(c_out, n_expected):
            raise RuntimeError(f'{task_key} chunk {idx} failed rc={rc}')
        log(f'DONE {task_key} chunk {idx} {time.time()-t0:.1f}s rows={len(json.load(open(c_out)).get("rows", [])) if c_out.is_file() else 0}')
    kind = 'd4' if task_key.startswith('d4_') else 'sp'
    merge_chunks(task_key, chunks, out_rel, kind, ds)


def d4_cmd(ds, cpath, c_out):
    return [PYTHON, str(ROOT / 'experiments/freereg_swapview/export_tf_candidates.py'),
            '--dataset', ds, '--pairs-file', str(cpath), '--out', str(c_out),
            '--jobs', str(JOBS), '--seeds', '0,1']


def sp_cmd(ds, srep, trep):
    def build(ds_, cpath, c_out):
        return [PYTHON, str(ROOT / 'experiments/freereg_swapview/run_structural_prior.py'),
                '--dataset', ds_, '--pairs-file', str(cpath), '--out', str(c_out),
                '--jobs', str(JOBS), '--source-rep', srep, '--target-rep', trep,
                '--source-proxy-contract', 'representation', '--rng-mode', 'independent']
    return build


def check_environment():
    log('PY=' + PYTHON + ' jobs/chunk=' + str(JOBS) + '/' + str(CHUNK_SIZE))
    log('env=' + json.dumps({k: os.environ.get(k) for k in
                            ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}))
    out = subprocess.check_output([PYTHON, '-c', 'import sys,numpy,scipy,cv2;print(sys.version.split()[0],numpy.__version__,scipy.__version__,cv2.__version__)']).decode().strip()
    log('versions=' + out)


def main():
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    CAMP.mkdir(parents=True, exist_ok=True)
    check_environment()
    # 1) D4 7Scenes full (ScanNet D4 already exists)
    ds = '7scenes'
    run_chunked_task(ds, 'd4_7scenes_full', DATASETS[ds]['d4'], d4_cmd)
    # 2) Representation variants full on both datasets
    for ds in ('7scenes', 'scannet'):
        for tag, srep, trep, out_tpl in VARIANTS:
            out_rel = 'output/freereg_swapview/' + out_tpl.format(ds=('7s' if ds == '7scenes' else 'scannet551'))
            key = f'sp_{ds}_{tag.replace("+", "_")}'
            run_chunked_task(ds, key, out_rel, sp_cmd(ds, srep, trep))
    # 3) Full comparison evaluators
    for ds in ('7scenes', 'scannet'):
        d = DATASETS[ds]
        out_rel = d['eval_out']
        out_path = ROOT / out_rel
        if out_path.is_file():
            try:
                old = json.load(open(out_path))
                if old.get('meta', {}).get('evaluation_complete'):
                    log(f'SKIP evaluator completed {out_rel}')
                    continue
            except Exception:
                pass
        tag_paths = []
        for tag, srep, trep, out_tpl in VARIANTS:
            p = OUT / out_tpl.format(ds=('7s' if ds == '7scenes' else 'scannet551'))
            tag_paths.append(f'{tag}={p.relative_to(ROOT)}')
        cmd = [PYTHON, str(ROOT / 'experiments/freereg_swapview/eval_full_representation_compare.py'),
               '--dataset', ds, '--pairs-file', d['pairs'], '--d4-candidates', d['d4']]
        for t in tag_paths:
            cmd += ['--variant', t]
        cmd += ['--baseline-file', d['baseline'],
                '--baseline-compare-json', d['baseline_compare'],
                '--out', out_rel]
        log('RUN EVAL ' + ds)
        rc = run_cmd(cmd, ROOT / d['eval_log'])
        log(f'EVAL {ds} rc={rc} out={out_rel}')
    log('CAMPAIGN_COMPLETE')
    print('CAMPAIGN_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
