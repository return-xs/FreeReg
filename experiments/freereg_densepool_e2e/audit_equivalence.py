"""Audit end-to-end E2E-DensePool-Mdual outputs against old frozen artifacts.

Audit-only tool (never imported by inference or evaluator). Old artifacts are
read only here. Smoke mode compares fixed pairs' four streams, independent
dedup, 7 channels, zscores, M_dual scores, selected candidate and original pose.
Full mode compares all final poses against old densepool selections.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
EXP = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.freereg_densepool_e2e.e2e_common import (
    FILE_PREFIX, OUT, read_json, to_builtin, atomic_write_json,
    SELECTOR_ORDER, SELECTOR_WEIGHTS, valid_T, sha256_file, zscore_population,
)
from experiments.freereg_densepool_e2e.eval_e2e import EVAL_SPECS, _validate_pose_before_gt

SMOKE_PAIRS = {
    '7scenes': ['pair_00173341d8e99c58917f79f7', 'pair_001a2da673f0c26e01123091'],
    'scannet': ['pair_00362836d9eaff74b4c4b4f9', 'pair_00abe111544e7f123c8f59e2'],
    'rgbdv2': ['pair_00bfc305c037c8a7b9df1f7c', 'pair_01782277873f8e8ad650fd58'],
}
EVIDENCE_PATHS = {
    '7scenes': ROOT / 'output/freereg_d1d/multirep_evidence_7s_control.json',
    'scannet': ROOT / 'output/freereg_d1d/multirep_evidence_scannet.json',
    'rgbdv2': ROOT / 'output/freereg_rgbdv2/rgbdv2_selection_r0.json',
}
EVIDENCE_SHA = {
    '7scenes': '0bce677d47e459cf843e65916a408ceb3d0be8bb70d040d1716f3a17dedbff11',
    'scannet': '508623122b9ea6be9841579f6f7fde54edc58b283f89a018376cb2f27f5bf6ec',
    'rgbdv2': '61391d68c15cff4a1d45aad528fc203d7e65ea242ee7ec8ea0a6ff2501a3c129',
}
ALLOWED = ('anchor', 'd4', 'sp_raw', 'sp_filled')


def _require(cond, msg):
    if not cond:
        raise ValueError(msg)


def _max_abs_strict(a, b, label):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f'{label}: shape mismatch {a.shape} vs {b.shape}')
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError(f'{label}: nonfinite values')
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def _independent_dedup(Ts, atol=1e-9):
    kept = []; kept_T = []; dup = []
    for i, T in enumerate(Ts):
        T = np.asarray(T, dtype=np.float64)
        if not valid_T(T):
            raise ValueError(f'dedup: invalid T at {i}')
        hit = None
        for k, j in enumerate(kept):
            if np.allclose(T, kept_T[k], rtol=0.0, atol=float(atol)):
                hit = int(j); break
        if hit is None:
            kept.append(i); kept_T.append(T); dup.append(None)
        else:
            dup.append(hit)
    return kept, dup


class OldData:
    def __init__(self, dataset):
        self.ds = dataset
        self.sel_path = EVAL_SPECS[dataset]['default_poses']
        _require(sha256_file(self.sel_path) == EVAL_SPECS[dataset]['default_poses_sha'],
                 f'{dataset}: old selection SHA mismatch')
        self.sel_doc = read_json(self.sel_path)
        self.sel_rows = {}
        for r in self.sel_doc.get('rows', []):
            _require(r.get('pair_id') not in self.sel_rows, f'{dataset}: duplicate old selection pair')
            self.sel_rows[r['pair_id']] = r
        self.ev_path = EVIDENCE_PATHS[dataset]
        _require(sha256_file(self.ev_path) == EVIDENCE_SHA[dataset],
                 f'{dataset}: old evidence SHA mismatch')
        ev_doc = read_json(self.ev_path)
        self.ev_rows = {}
        for r in ev_doc.get('rows', []):
            _require(r.get('pair_id') not in self.ev_rows, f'{dataset}: duplicate old evidence pair')
            self.ev_rows[r['pair_id']] = r
        binding = self.sel_doc.get('meta', {}).get('binding') or {}
        pf = binding.get('proposal_files') or {}
        pd = binding.get('proposal_file_sha256') or {}
        self.maps = {}
        self.proposal_shas = {}
        for src in ALLOWED:
            _require(src in pf and src in pd, f'{dataset}: old binding missing proposal {src}')
            path = Path(pf[src])
            _require(sha256_file(path) == pd[src], f'{dataset}: old proposal SHA mismatch {src}')
            self.proposal_shas[src] = pd[src]
            key = 'records' if src == 'anchor' else 'rows'
            doc = read_json(path)
            mp = {}
            for r in doc.get(key, []):
                _require(r.get('pair_id') not in mp, f'{dataset}: duplicate proposal pair {src}')
                mp[r['pair_id']] = r
            self.maps[src] = mp

    def candidate_T_map(self, pid):
        out = {}
        ar = self.maps['anchor'][pid]
        out[f'{pid}|anchor|r0'] = np.asarray(ar['T'], dtype=np.float64)
        for src in ('d4', 'sp_raw', 'sp_filled'):
            cs = self.maps[src][pid].get('candidates')
            _require(isinstance(cs, list), f'old proposal candidates missing {src} {pid}')
            for i, c in enumerate(cs):
                out[f'{pid}|{src}|r{i}'] = np.asarray(c['T'], dtype=np.float64)
        return out


def _old_channel(ev, dataset, name, idx):
    c = ev['channels'] if dataset == 'rgbdv2' else ev
    if name == 'd5': v = c['d5'][idx]
    elif name == 'rot': v = c['rot'][idx]
    elif name == 'nn': v = c['nn'][idx]
    else:
        comp, key = name.split('_', 1)
        v = c[comp][key][idx]
    v = float(v)
    _require(np.isfinite(v), f'old channel nonfinite {name} {idx}')
    return v


def compare_one(dataset, old, pid, new_rec, tolp=1e-6, tolc=1e-6):
    errs = []
    if new_rec.get('status') != 'ok' or not isinstance(new_rec.get('debug'), dict):
        return dict(pair_id=pid, ok=False, errors=['missing ok debug record'], max_diffs={})
    dbg = new_rec['debug']
    ev = old.ev_rows[pid]
    sel = old.sel_rows[pid]
    # validate new debug basic finite/shape
    raw_specs = dbg.get('raw_specs')
    raw_ids = dbg.get('raw_ids')
    raw_Ts = dbg.get('raw_Ts')
    _require(isinstance(raw_specs, list) and isinstance(raw_ids, list) and isinstance(raw_Ts, list),
             f'{pid}: malformed raw debug')
    _require(len(raw_specs) == len(raw_ids) == len(raw_Ts), f'{pid}: raw debug len mismatch')
    raw_Ts = [np.asarray(T, float) for T in raw_Ts]
    for i, T in enumerate(raw_Ts):
        _require(valid_T(T), f'{pid}: new raw invalid/nonfinite T at {i}')
    # independent dedup check on new raw_Ts
    kept_ind, dup_ind = _independent_dedup(raw_Ts)
    if [int(x) for x in dbg.get('kept_indices', [])] != kept_ind:
        errs.append('debug kept_indices mismatch independent dedup')
    if [None if x is None else int(x) for x in dbg.get('dup_of', [])] != dup_ind:
        errs.append('debug dup_of mismatch independent dedup')
    exp_specs = [raw_specs[i] for i in kept_ind]
    if dbg.get('specs') != exp_specs:
        errs.append('debug specs mismatch independent dedup')
    exp_ids = [raw_ids[i] for i in kept_ind]
    if dbg.get('candidate_ids') != exp_ids:
        errs.append('debug candidate_ids mismatch independent dedup')
    # validate all unique debug Ts (finite, SE3) and alignment with raw_Ts[kept]
    dbg_Ts_raw = dbg.get('Ts', [])
    if not isinstance(dbg_Ts_raw, list) or len(dbg_Ts_raw) != len(kept_ind):
        errs.append(f'debug Ts length mismatch {len(dbg_Ts_raw) if isinstance(dbg_Ts_raw, list) else None} vs {len(kept_ind)}')
        dbg_Ts = []
    else:
        dbg_Ts = []
        for k, Traw in enumerate(dbg_Ts_raw):
            try:
                Tarr = np.asarray(Traw, dtype=np.float64)
            except Exception as e:
                errs.append(f'debug Ts[{k}] nonnumeric: {e}'); continue
            if not valid_T(Tarr):
                errs.append(f'debug Ts[{k}] invalid/nonfinite SE3'); continue
            dbg_Ts.append(Tarr)
        if len(dbg_Ts) == len(kept_ind):
            try:
                utd = _max_abs_strict(np.stack(dbg_Ts), np.stack([raw_Ts[i] for i in kept_ind]), 'unique Ts')
                if utd > tolp:
                    errs.append(f'debug Ts mismatch raw_Ts[kept_indices] diff={utd}')
            except ValueError as e:
                errs.append(str(e))
    # old allowed/raw stream & dedup
    if dataset == 'rgbdv2':
        specs_old = [[s, int(r)] for s, r in ev['specs']]
    else:
        specs_old = [[s, int(r)] for s, r in zip(ev['sources'], ev['ranks'])]
    old_ids = [f'{pid}|{s}|r{r}' for s, r in specs_old]
    allowed_pos = [i for i, (s, _) in enumerate(specs_old) if s in ALLOWED]
    exp_raw_ids = [old_ids[i] for i in allowed_pos]
    if raw_ids != exp_raw_ids:
        errs.append(f'raw_ids mismatch vs old allowed streams len={len(raw_ids)}/{len(exp_raw_ids)}')
    old_pu = [int(x) for x in ev['pool_unique_indices']]
    old_dense_idx = [i for i in old_pu if specs_old[i][0] in ALLOWED]
    exp_unique_ids = [old_ids[i] for i in old_dense_idx]
    if dbg.get('candidate_ids') != exp_unique_ids:
        errs.append('unique candidate_ids mismatch old pool_dense')
    old_T_map = old.candidate_T_map(pid)
    tmap_diff = 0.0
    if len(raw_ids) == len(raw_Ts):
        for k, id_ in enumerate(raw_ids):
            if id_ not in old_T_map:
                errs.append(f'missing old raw candidate T {id_}'); continue
            try:
                d = _max_abs_strict(raw_Ts[k], old_T_map[id_], f'raw T {id_}')
            except ValueError as e:
                errs.append(str(e)); continue
            tmap_diff = max(tmap_diff, d)
            if d > tolp:
                errs.append(f'raw candidate T mismatch {id_} diff={d}')
    # channels for new unique candidates
    new_ids = dbg.get('candidate_ids', [])
    new_ch = dbg.get('channels', {})
    old_ch = {}
    ch_diff = 0.0
    id_to_oldpos = {old_ids[i]: i for i in old_dense_idx}
    for name in SELECTOR_ORDER:
        nv = np.asarray(new_ch.get(name, []), dtype=np.float64)
        if len(nv) != len(new_ids) or not np.isfinite(nv).all():
            errs.append(f'new channel malformed/nonfinite {name}'); continue
        ov = []
        for id_ in new_ids:
            if id_ not in id_to_oldpos:
                errs.append(f'new id not in old dense {id_}'); continue
            try:
                ov.append(_old_channel(ev, dataset, name, id_to_oldpos[id_]))
            except Exception as e:
                errs.append(f'old channel error {name}: {e}')
        ov = np.asarray(ov, dtype=np.float64)
        if len(ov) != len(nv):
            continue
        old_ch[name] = ov
        try:
            d = _max_abs_strict(nv, ov, f'channel {name}')
        except ValueError as e:
            errs.append(str(e)); continue
        ch_diff = max(ch_diff, d)
        if d > tolc:
            errs.append(f'channel {name} max diff {d}')
    # independently recompute zscores/scores from new channels and compare debug + old
    sc_diff = None
    z_diff = None
    if len(old_ch) == len(SELECTOR_ORDER) and len(new_ids) > 0:
        new_z = {}; old_z = {}
        for name in SELECTOR_ORDER:
            new_z[name] = zscore_population(np.asarray(new_ch[name], dtype=np.float64))
            old_z[name] = zscore_population(old_ch[name])
        dbg_z = dbg.get('zscores', {})
        for name in SELECTOR_ORDER:
            if name not in dbg_z or len(dbg_z[name]) != len(new_ids):
                errs.append(f'debug zscore missing {name}'); continue
            try:
                d = _max_abs_strict(dbg_z[name], new_z[name], f'debug z {name}')
            except ValueError as e:
                errs.append(str(e)); continue
            z_diff = d if z_diff is None else max(z_diff, d)
            if d > 1e-6:
                errs.append(f'debug zscore mismatch {name} diff={d}')
        new_scores = np.zeros(len(new_ids), dtype=np.float64)
        old_scores = np.zeros(len(new_ids), dtype=np.float64)
        for name, w in zip(SELECTOR_ORDER, SELECTOR_WEIGHTS):
            new_scores += float(w) * new_z[name]
            old_scores += float(w) * old_z[name]
        try:
            sc_new_dbg = _max_abs_strict(dbg.get('scores', []), new_scores, 'new scores')
            sc_old = _max_abs_strict(new_scores, old_scores, 'old scores')
            sc_diff = max(sc_new_dbg, sc_old)
            if sc_diff > 1e-9:
                errs.append(f'scores max diff {sc_diff}')
        except ValueError as e:
            errs.append(str(e))
        if int(np.argmax(new_scores)) != dbg.get('selected_index'):
            errs.append('debug selected_index != argmax(new scores)')
        # new record fields consistent with debug/argmax/T/score
        bi = int(np.argmax(new_scores))
        if new_rec.get('selected_index') != bi:
            errs.append(f"record selected_index {new_rec.get('selected_index')} != argmax {bi}")
        if new_rec.get('selected_candidate_id') != new_ids[bi]:
            errs.append('record selected id != argmax candidate id')
        if dbg.get('selected_candidate_id') != new_ids[bi]:
            errs.append('debug selected id != argmax candidate id')
        if new_rec.get('selected_source') != exp_specs[bi][0] or int(new_rec.get('selected_rank', -1)) != int(exp_specs[bi][1]):
            errs.append('record selected source/rank != argmax specs')
        try:
            sdiff = abs(float(new_rec.get('selected_score')) - float(new_scores[bi]))
            if not np.isfinite(sdiff) or sdiff > 1e-9:
                errs.append(f'record selected_score != argmax score diff={sdiff}')
        except Exception as e:
            errs.append(f'record selected_score invalid: {e}')
        if len(dbg_Ts) == len(kept_ind):
            try:
                td = _max_abs_strict(np.asarray(new_rec.get('T'), float), dbg_Ts[bi], 'record T vs debug Ts argmax')
                if td > tolp:
                    errs.append(f'record T != debug Ts[argmax] diff={td}')
                rd = _max_abs_strict(np.asarray(new_rec.get('T'), float), raw_Ts[kept_ind[bi]], 'record T vs raw_Ts[kept[argmax]]')
                if rd > tolp:
                    errs.append(f'record T != raw_Ts[kept[argmax]] diff={rd}')
            except Exception as e:
                errs.append(str(e))
    else:
        errs.append('missing/partial channels for score recompute')
    # selected vs old selection
    old_sel = sel.get('selected') or {}
    if new_rec.get('selected_candidate_id') != old_sel.get('candidate_id'):
        errs.append(f"selected id mismatch {new_rec.get('selected_candidate_id')} vs {old_sel.get('candidate_id')}")
    if new_rec.get('selected_source') != old_sel.get('source') or int(new_rec.get('selected_rank', -1)) != int(old_sel.get('rank', -2)):
        errs.append('selected source/rank mismatch')
    try:
        sel_t_diff = _max_abs_strict(new_rec.get('T'), np.asarray(old_sel.get('T'), dtype=np.float64), 'selected T')
        if sel_t_diff > tolp:
            errs.append(f'selected T mismatch {sel_t_diff}')
    except ValueError as e:
        errs.append(str(e)); sel_t_diff = None
    return dict(pair_id=pid, ok=not errs, errors=errs,
                max_diffs=dict(candidate_T=float(tmap_diff), channels=float(ch_diff),
                               zscores=(None if z_diff is None else float(z_diff)),
                               scores=(None if sc_diff is None else float(sc_diff)),
                               selected_T=(None if sel_t_diff is None else float(sel_t_diff))),
                new_selected_id=new_rec.get('selected_candidate_id'),
                old_selected_id=old_sel.get('candidate_id'),
                n_unique=len(new_ids), n_raw=len(raw_ids))


def run_smoke(smoke_dir, out_path):
    report = {'datasets': {}, 'all_ok': True}
    for ds in SMOKE_PAIRS:
        old = OldData(ds)
        rows = []
        for pid in SMOKE_PAIRS[ds]:
            p = smoke_dir / 'pair_results' / ds / f'{pid}.json'
            if not p.is_file():
                rows.append(dict(pair_id=pid, ok=False, errors=['missing smoke result']))
            else:
                try:
                    rows.append(compare_one(ds, old, pid, read_json(p)))
                except Exception as e:
                    rows.append(dict(pair_id=pid, ok=False, errors=[f'exception: {e!r}']))
        ok = all(r['ok'] for r in rows)
        report['datasets'][ds] = dict(ok=ok, rows=rows)
        report['all_ok'] = report['all_ok'] and ok
        print(f"AUDIT {ds} ok={ok} " + ' | '.join(
            f"{r['pair_id']} ok={r['ok']} errs={len(r.get('errors', []))}" for r in rows), flush=True)
    outp = Path(out_path); outp.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(outp, to_builtin(report))
    print('AUDIT saved', outp, 'all_ok=', report['all_ok'], flush=True)
    return report['all_ok']


def run_full(out_path):
    report = {'datasets': {}, 'all_ok': True}
    for ds in ('7scenes', 'scannet', 'rgbdv2'):
        spec = EVAL_SPECS[ds]
        pose_path = OUT / f'{FILE_PREFIX[ds]}_poses.json'
        try:
            pose_doc, pose_path, pose_by_id, inf_rows, pm = _validate_pose_before_gt(ds, pose_path)
        except Exception as e:
            report['datasets'][ds] = dict(ok=False, error=f'pose validation failed: {e}')
            report['all_ok'] = False
            print(f'FULL AUDIT {ds} ok=False error={e}', flush=True)
            continue
        if sha256_file(spec['default_poses']) != spec['default_poses_sha']:
            report['datasets'][ds] = dict(ok=False, error='old selection SHA mismatch')
            report['all_ok'] = False; continue
        sel_doc = read_json(spec['default_poses'])
        smeta = sel_doc.get('meta') or {}
        srows = sel_doc.get('rows')
        if smeta.get('dataset') != ds or int(smeta.get('n', -1)) != spec['n'] or \
                smeta.get('complete') is not True or smeta.get('subset', False) is not False or \
                not isinstance(srows, list) or len(srows) != spec['n']:
            report['datasets'][ds] = dict(ok=False, error='old selection meta/rows invalid')
            report['all_ok'] = False; continue
        old_rows = {}
        dup = []
        for r in srows:
            pid = r.get('pair_id') if isinstance(r, dict) else None
            if not isinstance(pid, str) or pid in old_rows:
                dup.append(pid); continue
            old_rows[pid] = r
        if dup:
            report['datasets'][ds] = dict(ok=False, error=f'old selection duplicate IDs {dup[:5]}')
            report['all_ok'] = False; continue
        inf_ids = [r['pair_id'] for r in inf_rows]
        if [r.get('pair_id') for r in srows] != inf_ids:
            report['datasets'][ds] = dict(ok=False, error='old selection IDs/order mismatch inference manifest')
            report['all_ok'] = False; continue
        new_rows = {r['pair_id']: r for r in pose_doc['rows']}
        changed = []; max_t = 0.0
        for pid in inf_ids:
            nr = new_rows[pid]; orow = old_rows[pid]
            osel = orow.get('selected')
            if not isinstance(osel, dict) or not isinstance(osel.get('T'), list):
                changed.append(dict(pair_id=pid, reason='old selected malformed')); continue
            oid = osel.get('candidate_id'); nid = nr.get('selected_candidate_id')
            try:
                old_T = np.asarray(osel.get('T'), dtype=np.float64)
                if not valid_T(old_T):
                    raise ValueError('old selected T invalid/nonfinite')
                d = _max_abs_strict(nr.get('T'), old_T, f'{ds} {pid}')
            except Exception as e:
                changed.append(dict(pair_id=pid, reason=str(e))); continue
            max_t = max(max_t, d)
            if oid != nid or d > 1e-6:
                changed.append(dict(pair_id=pid, old_id=oid, new_id=nid, T_diff=d))
        ok = not changed
        report['datasets'][ds] = dict(ok=ok, n_pairs=spec['n'], n_changed=len(changed),
                                      max_T_diff=float(max_t), changed=changed)
        report['all_ok'] = report['all_ok'] and ok
        print(f'FULL AUDIT {ds} ok={ok} n={spec["n"]} changed={len(changed)} max_T_diff={max_t:.3g}', flush=True)
    outp = Path(out_path); outp.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(outp, to_builtin(report))
    print('FULL AUDIT saved', outp, 'all_ok=', report['all_ok'], flush=True)
    return report['all_ok']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke-dir', default=str(OUT / 'smoke'))
    ap.add_argument('--out', default=None)
    ap.add_argument('--full', action='store_true')
    a = ap.parse_args()
    out_default = OUT / ('equivalence_full.json' if a.full else 'equivalence_smoke.json')
    outp = a.out or str(out_default)
    ok = run_full(outp) if a.full else run_smoke(Path(a.smoke_dir), outp)
    if not ok:
        sys.exit(1)


if __name__ == '__main__':
    main()
