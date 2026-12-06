# 严格深度条件图 + RoMa + 加权匹配级融合（冻结配置）

日期：2026-12-01。状态：已完成评审后修复与严格输入重调；**成功率无稳定提升，holdout 上精度稳定下降，不作唯一默认**。

## 最终版结果（严格输入：目标帧不读 RGB）

| 数据 | 方法 | 成功 | 平均旋转 | 平均平移 |
|---|---|---:|---:|---:|
| tune 28 对（开发） | FreeReg+剪枝 | 27/28 | 3.96° | 0.151 m |
| | RoMa 融合（种子 0/1/2） | 28/27/27 | 3.09° | 0.129 m |
| | EfficientLoFTR 融合 | 27/28/26 | 3.37° | 0.145 m |
| holdout 24 对（冻结） | FreeReg+剪枝 | 24/24 | 3.35° | 0.140 m |
| | **RoMa 融合** | **24/24**（三种子） | **2.68°** | **0.107 m** |
| | **EfficientLoFTR 融合** | **24/24**（三种子） | **3.19°** | **0.128 m** |
| 参考 44 对（历史） | FreeReg+剪枝 | 41/44 | 3.66° | 0.127 m |
| | RoMa 融合 | 41/41/41 | 3.49° | 0.118 m |
| | EfficientLoFTR 融合 | 41/41/40 | 3.55° | 0.121 m |

结论：holdout 上两种融合都成功 24/24，误差低于 FreeReg；成功率没有稳定提升（种子方差 1–2 对），参考集与 FreeReg 持平。冻结参数见 [`tuned_config.json`](tuned_config.json)，完整记录见 [`EXPERIMENT_RESULTS_20261201_retune_strict.md`](../refine-logs/EXPERIMENT_RESULTS_20261201_retune_strict.md)。

## 组合

```
源 RGB ──────────────────────────────┐
                                     ▼
目标实测深度 ──2–85 分位/取反/缩放──► 深度条件图 ──MatchAnything-RoMa──► MA 对应
      │                                                              │
      └──────────────► 目标实测三维点 ◄──────────────────────────────┘
                                     │
源 RGB ──FreeReg 冻结特征──► 互最近邻──► τ=0.3 剪枝──► FreeReg 对应
                                     │
                    跨源支持 + 置信度 + 源预算 加权 ──► 加权 RANSAC
                                     │
                    层次精修 20→10→5 ──► 位姿 ──► IR / RR / RRE / RTE
```

- 目标图像：只由目标实测深度得到，**不读目标 RGB，不运行 ControlNet 图像生成**。用的是 ControlNet 的深度归一化与尺寸变换，直接作为匹配器的目标图像。
- 匹配器：`matchanything_roma`，conf≥0.05，按目标像素去重，按置信度取前 500。
- 融合：MA 边权重 = 置信度 × 跨源支持奖惩（源 12 px、目标 15 px 内存在任意一条 FreeReg 边则 ×1.5，否则 ×0.7），MA 总权重不超过 FreeReg 总权重；按权重采样 6 点 EPNP 假设，按权重内点质量选最优。
- 位姿：20 px 初值，然后 10 px、5 px 逐级重选 + LM；目标几何一律用目标实测深度反投影。
- 真值只用于评分。

冻结参数见 [`config.json`](config.json)。本目录的 [`pipeline.py`](pipeline.py) 是组合入口；底层代码：`freereg_fuse2match/fuse.py`、`freereg_pnp_hier/solve.py`、`freereg_matchanything/{gen_depth_condition.py,extract.py,edges.py}`、`idea-stage/pilots/fuse2match_pilot.py`。

## 未见场景协议

- 3DMatch：`sun3d-mit_lab_hj-lab_hj_tea_nov_2_2012_scan1_erika`，4 对（0→1、9→10、21→22、36→37）。
- ScanNet：`scene0224_00`、`scene0229_01`、`scene0231_01`、`scene0262_01`、`scene0286_02`、`scene0335_02`、`scene0353_00`、`scene0457_01`、`scene0575_02`、`scene0676_01`，每场景 4 对，共 40 对。
- KITTI：本地 4 个序列在历史实验中都出现过，没有未参与研究的驾驶序列，本协议不覆盖 KITTI。
- 这些场景在 `refine-logs/` 与 `research-wiki/` 中均未出现；列表在任何新场景结果产生前冻结于 [`novel.py`](novel.py)。
- 不在新场景上改任何参数；失败对只做诊断，不为凑成功率调规则。

## 复现命令

```bash
# 1. FreeReg 特征（3DMatch/ScanNet）
PYTHONPATH="$PWD/output/freereg_anchor/runtime-py38:$PWD" python -m experiments.freereg_da3.pilot \
  infer --dataset 3dmatch --split novel --out output/freereg_da3/novel-3dmatch
PYTHONPATH="$PWD/output/freereg_anchor/runtime-py38:$PWD" python -m experiments.freereg_da3.pilot \
  infer --dataset scannet --split novel --out output/freereg_da3/novel-scannet

# 2. 深度条件图
PYTHONPATH="$PWD/output/freereg_anchor/runtime-py38:$PWD" python experiments/freereg_matchanything/gen_depth_condition.py \
  --split novel --out output/matchanything/cnd_novel

# 3. RoMa 对应（py3.11）
PYTHONPATH=$PWD/output/matchanything_deps:/home/data/return/paper_exam/MatchAnything:$PWD \
  /mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python experiments/freereg_matchanything/extract.py \
  --split novel --out output/matchanything/novel_cnd_roma \
  --target-image output/matchanything/cnd_novel --model matchanything_roma

# 4. 冻结融合
PYTHONPATH="$PWD/output/freereg_anchor/runtime-py38:$PWD" python idea-stage/pilots/fuse2match_pilot.py \
  --split novel --matches output/matchanything/novel_cnd_roma --geometry measured \
  --out output/matchanything/novel_fuse_roma.json
```

对照臂：FreeReg+剪枝（`fr_hier`）、同池无权（`union`）、仅预算（`fuse_budget_only`）、EfficientLoFTR 加权（同一脚本换匹配目录）。目标 RGB 辅助参照单列，不混入严格设置。
