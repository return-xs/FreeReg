# freereg_rgbdv2 — RGBDScenesV2 test R0（GT-free 推理/选择 + Phase-2 离线评测）

计划：`idea-stage/RGBDV2_NATURAL_RR_PLAN_20261221.md`（v2，设计评审 ACCEPT WITH FIXES 已修入）。
流程图：`idea-stage/figures/rgbdv2_natural_flow.png`（`draw_rgbdv2_natural_flow.py`）。
协议：AGENTS v2，固定 231 对（497 raw -> 468 curated -> overlap>=0.5 231；82 图/82 云；scenes 11/12/13/14=20/41/73/97）；pose-only IR/FMR=N/A；RR=target cloud RMSE<0.1m；RRE>=5°或RTE>=0.1m或无效为 bad；无效 pair 保留在分母（RR=0,bad=true,pose_valid=false,RRE/RTE=null）；每 scene 宏平均；无有效 scene 时 RRE/RTE macro 在有效 scene 上求并报告 `n_valid_scenes`。
约定：`T_gt_c2i = inv(image_pose) @ cloud_pose`（cloud→image）；`T_gt_i2c = inv(T_gt_c2i)`；所有候选 `T` 为 **T_i2c/image→cloud**，evaluator 内部取逆得到 cloud→image `T_est`。

## 数据隔离与绑定
- 离线 builder 写两份 manifest：
  - 严格白名单 inference manifest：`output/freereg_coarsepose/manifests/rgbdv2_test_matchable_overlap50_inference.json`，仅 `pair_id,scene,image_file,cloud_file,target_cloud,intrinsics,source_rgb`；**所有 Phase-1 脚本（prep/runners/selection）只读它**。
  - 完整 GT manifest：`output/freereg_coarsepose/manifests/rgbdv2_test_matchable_overlap50.json`（含 poses/depth paths/overlap/T_gt_c2i/T_gt_i2c/inference_manifest_sha256）；**只在 Phase-2 evaluator/diag 完成 selection+proposal binding 校验后加载**。
- Phase-1 selection meta 保存 `inference_manifest_sha256`、`proposal_file_sha256`、`complete/subset/n_manifest`；每行保存 `specs`、`candidate_ids`、`candidate_pose_sha256`。Phase-2 binding 验证文件摘要、提案契约、候选顺序/姿态哈希、methods `pool_index` 与姿态一致性、bank 索引；不通过则拒绝。缺失 method 视为 invalid 保留分母；重复/额外/契约错误直接拒绝。
- 提案文件 `complete=True` 只对完整 231 对且零错误成立；`--limit` smoke 一律 `complete=False`。

## 目录/产物
- inference cache 根：`output/freereg_coarsepose/rgbdv2/`
  - `da3/<image>.npy`（82 唯一源图 DA3METRIC-LARGE 米制深度，raw*focal/300 后恢复原图尺寸）
  - `da3_meta.json`（DA3 阶段耗时/硬件/逐图统计）
  - `target_depth/<cloud>.depth.npy/.depth16.png`（z-buffer radius2 + fill）
  - `structural_cache/src/<image>.npz`（build_structural_cloud stride4 maxpts2500 seed1；含 meta_json 来源校验）
  - `structural_cache/tgt_conf_adap_v2/<cloud>.npz`（build_rendered_target_field conf_ratio3.5 conf_floor0.5 stride4 maxpts2500 seed1；含 meta_json）
  - `runtime/*.json`（各 prep 阶段 wall/jobs/hits/built/env）
- 提案：
  - anchor：`output/freereg_coarsepose/rgbdv2/TF_GLOBAL_CONF_ADAP_V2.json`（`run_rgbdv2_anchor.py`，npz 原 dtype float32 + solve_continuous seeds=(0,1),stage2_top=4）
  - D4：`output/freereg_swapview/tf_candidates_rgbdv2.json`（`run_rgbdv2_d4.py`，float64 + solve_continuous seeds=(0,1),stage2_top=4,n_cand_top=20）
  - SP 三表示：`output/freereg_swapview/structural_full_rgbdv2_rep_{dense_grid_raw,dense_grid_filled,point2500_raw}.json`（`run_rgbdv2_sp.py`）
- Phase-1 选择：`output/freereg_rgbdv2/rgbdv2_selection_r0.json`（`select_rgbdv2.py`）
- Phase-2 评测/诊断：`output/freereg_rgbdv2/rgbdv2_eval_r0.json`（`eval_rgbdv2.py`）、`output/freereg_rgbdv2/rgbdv2_diag_r0.json`（`diag_rgbdv2_r0.py`）

## 执行顺序（先代码评审通过）
```bash
PY=/mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python
DA3PY=/mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python
$PY experiments/freereg_rgbdv2/test_rgbdv2_units.py
$PY experiments/freereg_rgbdv2/build_rgbdv2_manifest.py
$PY experiments/freereg_rgbdv2/prep_rgbdv2_caches.py --stage jobs
CUDA_VISIBLE_DEVICES=<least-busy> $DA3PY experiments/freereg_rgbdv2/run_rgbdv2_da3.py \
  --manifest output/freereg_coarsepose/rgbdv2/da3_jobs.json \
  --model depth-anything/DA3METRIC-LARGE --device cuda
$PY experiments/freereg_rgbdv2/prep_rgbdv2_caches.py --stage target_depth --jobs 16
$PY experiments/freereg_rgbdv2/prep_rgbdv2_caches.py --stage caches --jobs 16
$PY experiments/freereg_rgbdv2/run_rgbdv2_anchor.py --jobs 12
$PY experiments/freereg_rgbdv2/run_rgbdv2_d4.py --jobs 12
$PY experiments/freereg_rgbdv2/run_rgbdv2_sp.py --source-rep dense_source_grid --target-rep raw_target_field \
  --out output/freereg_swapview/structural_full_rgbdv2_rep_dense_grid_raw.json --jobs 16
$PY experiments/freereg_rgbdv2/run_rgbdv2_sp.py --source-rep dense_source_grid --target-rep filled_target_field \
  --out output/freereg_swapview/structural_full_rgbdv2_rep_dense_grid_filled.json --jobs 16
$PY experiments/freereg_rgbdv2/run_rgbdv2_sp.py --source-rep point_cache_2500 --target-rep raw_target_field \
  --out output/freereg_swapview/structural_full_rgbdv2_rep_point2500_raw.json --jobs 16
$PY experiments/freereg_rgbdv2/select_rgbdv2.py \
  --anchor output/freereg_coarsepose/rgbdv2/TF_GLOBAL_CONF_ADAP_V2.json \
  --d4 output/freereg_swapview/tf_candidates_rgbdv2.json \
  --sp-raw output/freereg_swapview/structural_full_rgbdv2_rep_dense_grid_raw.json \
  --sp-filled output/freereg_swapview/structural_full_rgbdv2_rep_dense_grid_filled.json \
  --sp-point output/freereg_swapview/structural_full_rgbdv2_rep_point2500_raw.json \
  --out output/freereg_rgbdv2/rgbdv2_selection_r0.json --jobs 16
# Phase-2 GT only after selection 落盘（evaluator 用 selection meta 绑定的提案路径）
$PY experiments/freereg_rgbdv2/eval_rgbdv2.py \
  --selection output/freereg_rgbdv2/rgbdv2_selection_r0.json \
  --out output/freereg_rgbdv2/rgbdv2_eval_r0.json
$PY experiments/freereg_rgbdv2/diag_rgbdv2_r0.py \
  --selection output/freereg_rgbdv2/rgbdv2_selection_r0.json \
  --out output/freereg_rgbdv2/rgbdv2_diag_r0.json
# actual separate default-method run (GT-free; verifies default poses match full selection)
$PY experiments/freereg_rgbdv2/run_rgbdv2_default_method.py \
  --anchor output/freereg_coarsepose/rgbdv2/TF_GLOBAL_CONF_ADAP_V2.json \
  --d4 output/freereg_swapview/tf_candidates_rgbdv2.json \
  --sp-raw output/freereg_swapview/structural_full_rgbdv2_rep_dense_grid_raw.json \
  --selection output/freereg_rgbdv2/rgbdv2_selection_r0.json \
  --out output/freereg_rgbdv2/rgbdv2_default_method_r0.json --jobs 16
$PY experiments/freereg_rgbdv2/report_rgbdv2_cost.py \
  --selection output/freereg_rgbdv2/rgbdv2_selection_r0.json \
  --default-only output/freereg_rgbdv2/rgbdv2_default_method_r0.json \
  --out output/freereg_rgbdv2/rgbdv2_cost_r0.json
```
DA3 provenance (`da3_meta.json`) binds job manifest digest, model snapshot/weights blob, per-RGB/out SHA256, K and conversion; `prep --stage caches` refuses caches without valid provenance. Runtime stage logs `runtime/*.json` are append-only histories preserving first-build and reuse/hit runs.
Smoke：runner 可 `--limit 2`；selection 必须 `--limit 2 --smoke-subset`（meta `complete=false`，官方 evaluator 会拒绝）；不得把 subset 当正式结果。
