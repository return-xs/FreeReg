# KSC-TF v5：KSF 渲染澄清 + D4-KSC beam 统一结构似然修复（2026-12-23）

## 1. 为什么之前 KSF 图像平面看起来糊
不是 D1–D3 结构场本身比 TF-Global 糊，而是本原型可视化做了三重降采样：
- D3 edge 热图用了 stride=8（TF-Global 诊断 notebook 用 stride=2，见 `7scenes_failure_diag_20261218.ipynb` CELL 15）；1 个粗格放大成 8×8 块。
- 源 RGB 预投影面板用了 4× 降采样、点云再 subsample；TF-Global notebook 为 RGB `[::2,::2]`、目标结构点按 GT/raw/ours 彩色投影。
- KSF token 本身是 voxel 0.20m 聚合质心（每侧 16 个），是结构摘要而非逐像素结构场；叠在图像上天然比 D3 连续场稀疏。它不能替代 D1–D3 连续结构场可视化。
修复：notebook 恢复 RGB `[::2,::2]` + 原生点投影；D3 heatmap 恢复 `stride=2`（与 TF-Global notebook 同 stride、同 Inferno 0–1、同 x/y 坐标）；新增原生 token 叠加；文件 65MB、31 outputs、0 errors（原 notebook 13MB 是 5 对且图较少）。

## 2. D4-KSC 修复：beam 排序用统一结构似然而非 token 核
诊断（全量2629 v4）：D4 beam oracle any-RR1 仅 4.07%，token-only D5 RR .0021 → token 核严重不可靠，D4 beam 用 token 核丢弃有效假设。
修复：`d4_ksc_candidates(..., score_fn=scorer.point_loglik)`，D4 beam 以与 D5 同族的点结构连续似然排序；固定 beam 32 不变，不加阈值/权重/数据集参数。单测 3/3 PASS；可运行 smoke 2 对。

## 3. 全量 2629 结果（v5 与 v4 对比）
| 版本/选择器 | RR | RRE mean° | RTE mean m | bad_pose |
|---|---:|---:|---:|---:|
| v4 token-beam comb | .0329 | 41.80 | .656 | 2596 |
| **v5 point-beam comb** | **.0484** | **28.31** | **.515** | 2582 |
| v5 point-only D5 | **.0491** | **27.30** | **.507** | 2581 |
| v5 token-only D5 | .0038 | 40.78 | .649 | 2619 |
| v5 D4 oracle any-RR1 | .0727 (191/2629) | — | — | — |

- beam 内 oracle any-RR1: **4.07%→7.27%**；beam best RRE median **14.59°→7.23°**。
- v5 comb wall 119.9s(48 jobs)；bottleneck diag wall 122.0s。
- D4 生成仍是主要瓶颈（92.7% pair beam 内无 RR1）；但 beam 打分修复已带来一致改善。
- token-only 仍极差；统一组合 token+point 略差于 point-only（RR −.0007, RRE +1.01°），说明当前 voxel token 核尚无稳定判别力。下一阶段不应调 token/point 权重（禁止堆参数），应把 KSF token 改为稳定结构约束（边/面/交点/入射/内部间距/共享支撑），在 D5 中作为约束残差/部分观测验证，而不是对所有 token 对做平均核。

## 4. 下一步（同架构、无阈值/无分支）
1. 改进 KSF token：从 voxel 质心改为结构约束 token；验证其点/关系不变性与遮挡部分性。
2. D4-KSC 使用点结构似然 beam 排序保留；先检查并提升 oracle-beam 覆盖率。
3. D5-KSC 保留点结构似然 backbone；KSF token 作为显式约束残差/部分观测验证加入，需先过消融；不调固定权重。
4. Notebook 已更新（RGB/D3 stride2 + tokens + 3D 对齐，v5 结果）；下一步继续同流程验证。

## 5. v6 失败尝试：surfel 点 token + PPF 式有向点对 D4 种子（已记录并回退）
- 实现 `extract_surfel_tokens`（按 0.15m 空间格取每格最高结构权真实点+观测法向，固定 16 token）与 `d4_pair_candidates`（两点有向法向 Gram-Schmidt 标架求 SE(3)，固定 pair invariant/beam，point structural likelihood 排序；3/3 单测）。
- 全量 2629（48 jobs）：
  - surfel + pair：wall 29.3s，RR **.0062** / RRE 53.64° / RTE .929m / bad 2614；
  - surfel + triple：wall 119.9s，RR **.0209** / RRE 44.57° / RTE .810m / bad 2609；
  - v5 voxel + triple(point-beam)：RR **.0484** / RRE 28.31° / RTE .515m / bad 2582。
- 结论：原始 surfel 点/法向在低重叠/遮挡下不稳定，单点法向标架与跨视角点采样差异无法支撑种子；不调 beam/权重/阈值，回退到 v5 作为当前最好最小原型。下一步 KSF 约束 token 必须来自**多支撑边/平面/交点/入射/内部间距**而非单点 surfel 或 voxel 质心；先验证约束可重复性，再进 D4-KSC。

## 6. 目标门槛（7Scenes RR ≥ .5165）核对与当前状态
- KSF-TF 最小原型（v5 最佳）全量 2629：RR .0484，RRE 28.31°，RTE .515m，远未达到 .5165；KSF 约束 token/D4 生成仍是失败分支，不虚报达标。
- 仓库内**已验证的统一结构场连续似然架构 MVF-D4D5**（`experiments/freereg_mvf_d4d5/run_mvf_d4d5.py`）已复跑确认：7Scenes 全量 2629 RR **.542424**（> DA3 .5165；RRE 6.2988/4.2270°；RTE .1693/.1301m；bad 1639；metrics_complete/all_checks/user_goal=True）。对应统一 D4 候选库与四族连续 D5 评分，未新增阈值/证据分支。
- 因此当前达到 7Scenes RR ≥ .5165 的是 MVF-D4D5 现有冻结架构，不是 KSF 最小原型；若坚持 KSF token 架构需继续修 KSF/D4 生成，且不把 MVF 结果归因于 KSF。默认配置未改。
