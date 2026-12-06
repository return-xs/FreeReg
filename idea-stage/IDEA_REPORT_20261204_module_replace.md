# Idea Discovery 报告：模块替换——冻结 UniCorrn 描述子替换 FreeReg 特征生成

**方向**：不做训练；按 AGENTS.md 方案一/方案三，整体替换 baseline 的“SD1.5/ControlNet 扩散特征 + FCGF + 拼接”，换成冻结 UniCorrn 原始 Stage2 的图像/点云/联合编码 + 两侧 256 维描述子头；保留原互选/剪枝/求解。
**日期**：2026-12-04
**Pipeline**：research-lit → idea-creator → novelty-check → research-review → research-refine-pipeline
**外部评审**：gpt-6-astra（推理强度 max），同一线程 `01a23ffa-5b75-7522-a9c5-cf39963ab9cf` 多轮。

## Executive Summary

用户明确否决训练式适配器，要求“大胆换模块”。GPT 审计后选定 **UniCorrn**：它本身是 2D/3D 统一对应 Transformer（CVPR 2026），有现成的图像编码器、点云编码器、联合编码模块和两侧 256 维描述子头，可以整体替换 FreeReg 的特征生成，且不需要训练。本轮只做 48 对判别小试：A=FreeReg 变体单次（ScanNet 4660 对 RR=84.7%），B=只换 UniCorrn 描述子，C=B+固定等权共享白化，Aw=A+同白化。小试结果决定是否进入全量；不把 48 对成功率外推整库。

## 研究动机

冻结推理链上的评分、剪枝、种子、免对应搜索四条线都阴性；选择器（三专家/动态权重/部分 OT/结构谱匹配）也阴性；免训练表示替换（Utonia 几何分支、生成伪 RGB）同样阴性。算子层诊断把瓶颈收窄为：室内约 490 对候选池缺失，是真/假边不可分（AUC 0.55/0.66）的结果；24 对同口径已有 726 条真互选边，但假边占 78%，RANSAC 形成错误共识。

这些失败都在原 baseline 组件内部做小改。用户要求改为整体替换组件：根据瓶颈，参考近期论文模型，替换 ControlNet/FCGF/互选匹配/求解中的至少一个，在替换后的模型上再做免训练适配。

## Literature Landscape

| 候选 | 替换的组件 | 本机权重 | 是否训练 | 结论 |
|---|---|---|---|---|
| UniCorrn（CVPR 2026） | ControlNet+FCGF+互选整条特征/匹配链 | 原始 Stage2 2.3G | 否 | **主选**：有配套 256 维描述子头与 2D/3D 联合编码 |
| VGGT（CVPR 2025） | 匹配+求解（camera token / track head） | 4.7G | 否 | 备选：目标侧需深度渲染图，分布外；实测 2 图 0.84 s/6.35 GB |
| DINOv2 ViT-L/14 | ControlNet 图像特征 | 1.2G | 否 | 不选：仍缺目标点云到同一描述子空间的桥 |
| DA3 | ZoeDepth | HF cache | 否 | 已试，门槛未过，不能重复计贡献 |
| Utonia | FCGF | tiny 已下 | 否 | 已试阴性，不重复 |
| LitePT/GLASS/FlashVGGT | — | 无可用权重 | 需训练 | 不能零样本用 |
| PointVGGT/MASt3R/SD3/FLUX | — | 未就绪 | — | 接口/权重不具备两小时启动条件 |

## Ranked Ideas

1. **UniCorrn 特征替换（主选）**：冻结原始 Stage2；取两侧 256 维描述子；跳过查询解码/坐标回归；同关键点/同互选/同剪枝/同求解；C 臂加固定等权白化。
2. **VGGT 备选**：用 camera token 直接回归相对位姿，或用 track head 在源 RGB 与目标深度渲染图之间追踪查询点；需先证明深度渲染图输入能产生有效几何关系。
3. **DINOv2 图像特征替换**：改动最小，但也最接近“在原 baseline 上小改”，不作为主选。

## Novelty Verification

- UniCorrn 是 CVPR 2026 的 2D/3D 统一对应 Transformer；本轮是**拆用其冻结描述子头**，不是复现其完整坐标回归，也不是提出新算法。
- 与已判死路线的区分：Utonia 只换几何分支；伪 RGB 生成需要目标纹理；RoMa/MatchAnything 是第二匹配源融合；本轮是整体替换特征生成。
- 污染边界：原始 Stage2 训练数据含 7Scenes/3DMatch；3DMatch 的 redkitchen 已排除；其他交集待核查；全量报告必须单列已暴露场景，不能称整库零样本。
- “本项目不训练”不等于“模型从未接受配准监督”，论文表述必须公开。

## External Critical Review

- 一审（训练式适配器）：用户否决；GPT 撤回，认定“冻结骨干+训练小适配器”仍是训练，且仍是小改。
- 二审（模块替换）：GPT 选 UniCorrn，要求只加载原始 Stage2、不跑坐标回归、用 FreeReg 原关键点、目标描述子在预定目标点上取样、不传真值。
- 三审（方案）：REVISE——成功控制组要按 A 臂筛、空匹配 IR/IN/FMR=0、点云 grid_coord 先用米制算、PNG 补反投影/米制坐标、白化两侧等权、评分用真值几何。
- 四审（代码）：REVISE——A 臂要与用户指定的“变体单次”一致、IR 不能用预测源 xyz、评分用剪枝后边、白化等权、提取端去真值、描述子归一化 float32、严格加载、重载闭环、场景轮转筛控制。
- 五审（结果）：**ACCEPT NEGATIVE & MOVE TO BUFFER-X**。接受“UniCorrn 描述子直接替换”的停止结论；重载 1e-5 未通过需与性能阴性命名单列；共同成功集误差按 A 与对照臂同一交集重算；下一步转 BUFFER-X（冻结局部几何编码替换 FCGF，保留扩散分支）。
- 关档证据：`experiments/freereg_unicorrn/PAIR_REVISIONS.md`（v0/v1/v2 清单修订与哈希）、`output/freereg_unicorrn/eval_48.json`、`refine-logs/EXPERIMENT_RESULTS_20261204_unicorrn_pilot.md`。

## Refined Proposal

- 提案：`refine-logs/FINAL_PROPOSAL_20261204_unicorrn.md`
- 计划/图：`idea-stage/figures/unicorrn_replace_20261204.png`
- 代码：`experiments/freereg_unicorrn/`（完整 `pipeline/` 快照 + `feature_only.py`、`run_48.py`、`eval_free.py`、`screen_a.py`、`smoke_reload.py`）
- 数据：`experiments/freereg_unicorrn/pairs_48_screened.json`（3DMatch/ScanNet 各 8 池缺失 + 8 A 稳定成功；KITTI 16）

## 当前结果与下一步

- 特征-only 入口已跑通 48 对（每对 1408×256）。
- 48 对结果：3DMatch A 8/8/8、B 8/8/8、C 7/8/8；ScanNet A 8/8/7、B 6/6/6、C 5/4/5；KITTI A 16/16/14、B 0/0/0、C 1/1/1。
- B/C 净增全负，KITTI 灾难性退化；预声明门槛全部未过 → **UniCorrn 描述子替换阴性停止，不进入全量**。结果见 `refine-logs/EXPERIMENT_RESULTS_20261204_unicorrn_pilot.md`。
- 下一步：**BUFFER-X（ICCV 2025）冻结局部几何编码替换 FCGF，保留扩散分支**；备选是 UniCorrn 原生查询解码/坐标回归替换互选。方案见 `refine-logs/FINAL_PROPOSAL_20261204_bufferx.md`；本机尚无 BUFFER-X 代码/权重，需先拉取官方仓库与公开检查点，固定版本/哈希；建 `experiments/freereg_bufferx/` 并复制完整 `pipeline/`；先三库各 1 对做“冻结加载→前向→保存→独立重载→同输入推理”冒烟，再冻结 48 对做 A/B/C 三臂（A 原基线、B 仅输入适配、C 替换 BUFFER-X 局部描述子），每臂 seed 0/1/2。不再调 UniCorrn 描述子。
