# freereg_multirep — StructBank-MEV-MR（多表示提案池 + 跨目标场证据）

研究动机：用户停止实例场研究，回到 StructBank-MEV 优化架构，目标在统一 AGENTS v2、7Scenes test 2629 固定 manifest 下 RR 超过 FreeReg DA3 (`da3_prune`) 0.5165937，同时 RRE/RTE/bad 不劣于 D1-D default。无训练、无 GT 进选择、无硬阈值、不删样本；默认 `config/d1d_default.yaml` 未改。

## 文件
- `pipeline/`：从项目根复制，满足实验目录结构要求。
- `multirep_common.py`：GT-free 冻结 proposal 路径/候选顺序/pose_hash/唯一 pair_id 校验 + 白名单推理 manifest 加载。
- `build_inference_manifests.py`：离线生成 Phase-1/reuse 白名单推理 manifest（仅身份/路径/intrinsics，无 GT pose 字段）`output/freereg_d1d/inference_manifest_{7s,scannet}.json`。
- `build_allrep_metrics.py`：离线 GT-only 候选指标缓存 `output/freereg_d1d/allrep_candidate_metrics_7s.json`（dict(meta, rows)，带 provenance；不进入选择）。
- `multirep_diag.py`：Phase1 无 GT 评分+保存三集合×六公式选择；Phase2 才加载 GT-only metrics 并严格 join/evaluate。
- `test_multirep_units.py`：19 项 CPU 单测（候选/去重/bank 4-3-3-3/等权 dual_avg/geomx2 公式/非连续 pool/跨流重复 membership/provenance/严格列长度/无效指标/paired 恒等式/ScanNet refs/reuse refresh 旧 6×3 保持与截断拒绝）。
- 后续对照：`idea-stage/MULTIREP_CONTROL_SCANNET_PLAN_20261221.md`、`idea-stage/figures/multirep_control_scannet_flow.png`（`M_raw5_geomx2 = 3zD5 + 8z_raw.normal_dot + 4z_raw.edge_cd + 2z_rot + 1z_nn`；ScanNet full 551 待评测）。
- 后续对照结果：`idea-stage/D1E_CONTROL_SCANNET_RESULTS_20261221.md`；7S `M_raw5_geomx2` pool RR .528249/RRE 7.660692/RTE .188736/bad1679，M_dual .542424/6.298839/.169255/1639（geom12 paired 91/49, RRE −1.3619°, RTE −.0195m, bad −40）；ScanNet 551 default 复现后 primary pool_unique×M_dual RR .732451/RRE 4.605133/RTE .129975/bad .399161/224/valid551，vs default ΔRR +.024512/ΔRRE −.072996/ΔRTE −.012258/Δbad −29；ScanNet geomx2 RR .740977 略高但 RRE 5.0481 劣于 default，screen False；全部 7×3 与三参考差值在结果文档/JSON；默认未改。
- 计划/图/结果：`idea-stage/MULTIREP_BANK_EVIDENCE_PLAN_20261221.md`、`idea-stage/figures/multirep_evidence_flow.png`、`idea-stage/D1E_MULTIREP_RESULTS_20261221.md`；候选配置 `config/d1d_multirep_v1.yaml`。

## 新架构（候选默认 config/d1d_multirep_v1.yaml）
`pool_unique`（anchor+D4+SP raw/filled/point2500 冻结候选按原顺序数值去重保留首次）+ 连续证据 `M_dual = 3zD5 + 4z_raw.normal_dot + 4z_fill.normal_dot + 2z_raw.edge_cd + 2z_fill.edge_cd + 2z_rot + 1z_nn`（候选集合内 population zscore）；argmax 选原候选 T，无精修/训练/阈值/GT。

## 7Scenes full 2629 结果（探索性诊断，2026-12-21）
| 方法 | RR | RRE mean/med | RTE mean/med | bad total/rate | valid |
|---|---|---|---|---|---|
| DA3 da3_prune | .516594 | 7.6434/5.2846 | .21664/.16297 | 1729/.71388 | 2629 |
| D1-D default | .464192 | 6.3995/4.4861 | .19097/.15522 | 1832/.73010 | 2629 |
| **StructBank-MEV-MR (pool_unique×M_dual)** | **.542424** | **6.2988/4.2270** | **.16926/.13006** | **1639/.67258** | **2629** |
| bank_b14_rr4×M_dual（对照也达标） | .518662 | 6.3893/4.2814 | .17441/.13416 | 1655/.67896 | 2629 |

paired vs default repairs/regressions 307/87；oracle pool RR1 .7515（current .6442）；默认逐对通道/T/指标/汇总精确复现（≤1e-9）；provenance/join 全部通过。诚实披露：`M_dual` 为预注册次要加权变体（主等权 M_dual_avg .4872 未达标）；7S full 探索性筛查非独立确认；ScanNet/val322 待迁移复核；默认未改；selection-stage 24-worker wall 956.52s（2.75 pair/s，非端到端 FPS）。

## 复现
```bash
# 离线 GT 指标缓存（仅 evaluator，不进入选择）
PYTHONPATH=. python -m experiments.freereg_multirep.build_allrep_metrics --jobs 16
# 7S full Phase1+Phase2
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   python -B -m experiments.freereg_multirep.multirep_diag --jobs 24 --limit 0   --out-evidence output/freereg_d1d/multirep_evidence_7s.json   --out-summary output/freereg_d1d/multirep_diagnosis_summary.json
PYTHONPATH=. python experiments/freereg_multirep/test_multirep_units.py  # 19/19 PASS
# 7S control（复用 GT-free evidence 重算全部 7 公式选择，落盘后再 eval）
# ScanNet full 551：--dataset scannet --jobs 24（GT-only cache 由 build_allrep_metrics --dataset scannet 生成）
```


## 后续对照/ScanNet 复现
```bash
# 离线白名单推理 manifest（无 GT pose）与 GT-only 指标缓存
PYTHONPATH=. python -m experiments.freereg_multirep.build_inference_manifests --dataset all
PYTHONPATH=. python -m experiments.freereg_multirep.build_allrep_metrics --dataset 7scenes --jobs 24
PYTHONPATH=. python -m experiments.freereg_multirep.build_allrep_metrics --dataset scannet --jobs 24
# 7S control：复用 GT-free evidence，默认写 *_7s_control.json
PYTHONPATH=. python -m experiments.freereg_multirep.multirep_diag --dataset 7scenes --reuse-evidence output/freereg_d1d/multirep_evidence_7s.json
# ScanNet full 551（Phase1 保存 evidence 后才 Phase2 加载 GT metrics）
PYTHONPATH=. python -m experiments.freereg_multirep.multirep_diag --dataset scannet --jobs 24
```
