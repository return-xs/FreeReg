# freereg_structmatch（方案阶段，尚未实现）

本目录对应 2026-12-04 第二轮方案：用**结构感知选边**（稀疏谱图匹配 / IsoRank 式传播）从候选边里选一对一子集。

**当前状态（阴性，停止）**：已按规约复制 `pipeline/` 并跑了 `pilot.py` 的 24 对“真结构 vs 打乱结构”诊断。结果 C 3/24、B 3/24、S 3/24、D/R 4/24（三次重复）；真结构无增量；GPT 最终复审 ABANDON，允许停止，**未过门槛，不建正式实现**。本目录保留 `pilot.py` 作阴性复现，不再加 `spectral_match.py`/`driver.py`。

## 计划文件

| 文件 | 作用 |
|---|---|
| `pilot.py` | 只读诊断：闭环真值选边；下一步真结构 vs 打乱结构 |
| `spectral_match.py` | 正式实现时：候选边图、3D 距离亲和、幂迭代、一对一选择、回退 |
| `driver.py` | 正式实现时：三库/三臂驱动，保存边、位姿、结构统计 |
| `README.md` | 本文件 |

## 不改

特征、PCA、0.5/0.5 权重、DA3 深度、τ=0.3 剪枝、RANSAC/PnP、三专家选择。

## 设计要点

- 候选边：每源描述子 top-k（k=8/16）；与 B 臂同一候选集。
- 亲和：源/目标三维距离一致性，`W(e,e')=exp(-(|d_s - s·d_t|/σ)^2)`，只在源点空间邻域内连边。
- 选边：稀疏 `W` 幂迭代 20–50 次；按置信度做**一对一**选择（每源/每目标最多一条），输出二值边。
- 兼容：一对一输出能过现有 `prune_edges`；多对一需要单独改剪枝，本方案暂不做。
- 回退：图太小、不收敛、边数越界时回退互选。
- 无训练、无新权重、无梯度。

## 前置证据

- 24 对：A 3/24、BF 7、BP 12、B 18、C 18、D 23、E 7、cost-only OT 5。
- 代价 AUC：3DMatch 0.546、ScanNet 0.660；top-1 精度 9.5%/20.2%。

## 关联

- 方案：[`idea-stage/IDEA_REPORT.md`](../idea-stage/IDEA_REPORT.md)
- 提案：[`refine-logs/FINAL_PROPOSAL.md`](../refine-logs/FINAL_PROPOSAL.md)
- 计划：[`refine-logs/EXPERIMENT_PLAN.md`](../refine-logs/EXPERIMENT_PLAN.md)
- 图：[`idea-stage/figures/plan3_structure_20261204.png`](../idea-stage/figures/plan3_structure_20261204.png)
- 文献：[`research-wiki/lit/structure-matching/README.md`](../research-wiki/lit/structure-matching/README.md)
