# FINAL PROPOSAL（当前）：BUFFER-X 冻结局部描述子机制诊断（2026-12-04）

> 本文件是当前 canonical proposal；历史 UniCorrn 版本见 `FINAL_PROPOSAL_20261204_unicorrn.md`，Utonia 版本见 `FINAL_PROPOSAL_20261204_utonia_archive.md`。详细协议见 `EXPERIMENT_PLAN_20261204_bufferx_v2.md`；评审回执见 `.aris/traces/idea-discovery/bufferx-direction-20261204/review1.md`、`review2.md`、`review3.md`。**36 对结果已出：本固定迁移配置阴性，停止，不进入 48 对/全量；结果见 `EXPERIMENT_RESULTS_20261204_bufferx_diag.md`。**

## Problem Anchor

FreeReg 的候选池缺失与真假边不可分（旧口径 AUC 0.55/0.66）可能来自**编码前的输入条件不一致**：固定体素化、邻域支持与特征转移让单目伪点云和目标点云的局部表示不可比。前序评分/剪枝/种子/搜索/选边/整条特征链替换均已阴性，但“尺度/密度是根因”尚未被证明。

## Method Thesis

保留 FreeReg 的关键点、扩散特征、融合权重、互选、剪枝与求解，只改几何分支：

- B：只把 FCGF 的体素策略换成 BUFFER-X 共享自适应 `v`；
- C：完整 BUFFER-X 输入处理（两级体素、密度感知中间尺度半径、patch 尺度归一化 + PCA 局部参考轴）+ 冻结 Mini-SpinNet 32 维描述子，关键点直接输出；
- C-fixed：同权重固定体素/半径（3DMatch Desc → 0.02 m/0.3 m；KITTI Desc → 0.05 m/3.0 m）；
- C-zero / C-shuffle：排除“减少几何干扰”与“多一个 32 维分支”的解释。

## 本轮贡献边界

这不是新算法，也不是论文级方法；它是**机制诊断**：判断“输入条件归一化 + 冻结局部描述子”能否改善真实对应排名，并把改善传递到固定后端。通过只代表值得进入 48 对/全量；不通过只否定本固定迁移配置。

## Evidence Plan

- 36 对：室内各 12 历史困难 + 4 按场景预先选的控制；KITTI 4；另 3 对冒烟不参与门槛。
- 主标签：源实测深度 + 目标关键点 + 真值位姿；次标签：缓存预测源点 + 真值位姿。真值只在独立评分进程。
- 指标：top-1/top-16 真对应、固定候选 AUC、互选/剪枝后 IR/IN/FMR；RR/RRE/RTE 与端到端速度不在本轮。
- 门槛：室内融合后 top-1 各 +≥5 点、top-16 不降；收益跨≥2 场景且去掉最大贡献场景后仍成立；C 稳定胜 C-zero/C-shuffle；KITTI/控制不得重复净退。

## 资产与合规

- 官方代码 commit `07dd9be`；两份 Desc 权重 SHA256 已固定。
- `experiments/freereg_bufferx/` 含完整 `pipeline/` 快照、官方模型子集、torch shim、36 对清单、提取/评测/重载/算子检查脚本。
- 3 对冒烟与两进程重载已跑通（max_abs=0）；36 对等待 review 3 放行。
- 不训练、不微调；`model.eval()` + `torch.no_grad()`。

## 停止/升级

- 36 对通过 → 才讨论 48 对与全量；仍不得宣称“根因已证明/描述子单独收益/官方实现完全一致/整条系统干净零样本”。
- 36 对阴性 → 停止本固定迁移配置；备选为冻结 UniCorrn 原生查询解码/坐标回归路径（需另立计划与评审）。
