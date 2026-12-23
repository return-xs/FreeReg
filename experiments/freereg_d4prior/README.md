# freereg_d4prior — D4-PriorFusion experiment

Training-free end-to-end single-pose architecture:
- only two original structural caches: source `structural_cache/src` (`point_cache_2500`) and target `structural_cache/tgt_conf_adap_v2` (`filled_target_field`);
- SP normal-prior rotations + normal-conditioned FFT translation peaks are used ONLY to initialize D4 Stage-1 DE population slots (`INIT_PRIOR_SLOTS=30`); no SP branch/subpool/quota/ICP;
- D4 searches `seeds=(0,1,2,3)` × `sigmas=(.20,.12)` with `ContinuousObjective`, weighted ICP/Umeyama proposal refine, Stage2 top4; full dedup candidate pool (no `n_cand_top=20` cut);
- D5 frozen composite likelihood `s_sel + 0.05*s_search` (`sg=.15,st=.40`) is the sole final selector; output original `T_i2c` unchanged.

Run (from repo root, return-freereg):
```bash
python experiments/freereg_d4prior/test_d4prior_units.py
python experiments/freereg_d4prior/run_pose_d4prior.py --dataset 7scenes --arm D4_BASE --out-dir output/freereg_d4prior/smoke --limit 2 --jobs 2
python experiments/freereg_d4prior/run_pose_d4prior.py --dataset 7scenes --arm D4_MAIN --jobs 32
python experiments/freereg_d4prior/eval_d4prior.py --dataset 7scenes
python experiments/freereg_d4prior/summarize_crossds.py
```
Arms: `D4_BASE`, `D4_EXP`, `D4_INIT_RAND`, `D4_PRIOR_NOROT`, `D4_PRIOR_NOFFT`, `D4_MAIN`.
Val manifests: `output/freereg_d4prior/val322_inference_manifest.json` (dataset `7scenes_val`, 322 pairs) and `val322_dev28_inference_manifest.json` (`7scenes_dev28`, 28 fixed pairs).
Evaluation is separate `eval_d4prior.py`; GT never read in inference. Default `config/d1d_default.yaml` unchanged.
