# EXPERIMENT PLAN（第二轮迭代）：结构感知选边

日期：2026-12-04。前置：cost-only OT 24 对小试 5/24，已按门槛停止。

## Phase 0：前置诊断（已完成）

- 逐边追踪 + 理想补回（24 对）：A 3/24、BF 只删假 7/24、BP 补被剪真 12/24、B 18/24、C 18/24、D 23/24、E 7/24。
- 代价可分性：AUC 0.546/0.660；top-1 精度 9.5%/20.2%；k=16 召回 16.5%/24.9%。
- cost-only OT：5/24 → 停止；瓶颈是边集质量（假边+被剪真边），不是单独多对一。
- 产出：`output/idea_pilots/reinsert_ot_12.json`、`output/idea_pilots/cost_auc_12.json`。

## Phase 1：24 对结构方法小试（0.5–1 天，CPU）

**目标**：在无真值、同一候选集、同一求解器、同一预算下，看结构选边能否把 C 从 A 3/24 拉到 ≥9/24。

- 样本：与 Phase 0 相同的 24 对（3DMatch 12、ScanNet 12，固定种子）。
- 候选集：每源描述子 top-k=16；与 B 臂相同。
- 方法：稀疏亲和矩阵 + 幂迭代（20/50 次）；k∈{8,16}、σ∈{0.1,0.2,0.5}、邻域 r∈{0.3,0.5 m}；**输出一对一**（每源/每目标最多一条），保证能过原剪枝；只跑小网格，不要全量调参。
- 对照：A 当前、B ratio、C 谱匹配、C-random（同边数随机）、C-degree（按度选边）、OT（已跑）。
- 主指标：恢复成功数（20°/0.5 m）；次指标：边精度/召回、耗时。
- 判定：C ≥9/24 才进入实现；C ≤ B 即停；C-random/C-degree 接近 C 说明只是“边多/度大”，不是结构。若一对一约束导致 C 明显低于多对一版本，说明收益依赖多对一；此时必须先把“允许共享端点的剪枝”作为 B 臂的改动，不能藏在 C 里。
- 产出：`output/idea_pilots/structure_pilot_24.json`、`refine-logs/EXPERIMENT_RESULTS_20261204_structure_pilot.md`。

## Phase 1b：GW 备选（仅当谱方法 <9/24）

- 子采样 512–1024 个关键点；熵正则 GW（Sinkhorn）或非平衡 GW；得到软对应后映射回全量 keypoints，生成边。
- 同一 24 对、同一求解器；门槛同上。
- 若两种结构方法都 <9/24，停止，结论改为“瓶颈在描述子/重叠，不在分配算子”。

## Phase 2：实现与 smoke（1–2 天）

- 小试通过后，`cp -r pipeline experiments/freereg_structmatch/`；新增 `spectral_match.py`、`driver.py`、`README.md`。
- 三库各两对真实输入：候选边 → 亲和 → 幂迭代 → 选边 → 剪枝 → 位姿 → 保存。
- 闭环：另起进程读回预测独立评分；断言无学习参数、参数/边数写入预测；回退分支单独 smoke。
- 单元测试：合成刚体 + 尺度、全外点、图退化、边数越界回退。

## Phase 3：开发集 A/B/C（2–3 天）

- 数据：`output/freereg_da3/` 的 development 划分（每库约 32 对）+ 池缺失子集 64 对/库。
- 三臂 A/B/C + C-random/C-degree/C-OT/C-GW/C-equal-budget/只换分配/多 seed。
- 主指标：池上界；次指标：RR/IR/IN/FMR/RRE/RTE、边精度/召回、耗时、回退率。
- 门槛：池上界 3DMatch/ScanNet 各 +≥20；KITTI 不降 >1；C > B；边精度不低 10 点；≤3× FreeReg。

## Phase 4：全量与确认（2–3 天）

- 全量：3DMatch 1210、KITTI-DC 342、ScanNet 4660；Odom 324 回归。
- 固定 pair 清单；缺失按失败；逐场景救回/弄丢；配对区间；确认集只跑一次。
- 产出：`output/freereg_structmatch/full/`、`refine-logs/EXPERIMENT_RESULTS_20261204_structure_full.md`。

## 预算

- Phase 1 纯 CPU，24 对 × 小网格，预计 <1 小时。
- Phase 2–4 特征沿用缓存；结构块目标 ≤100 ms/对；全量 CPU 数小时（32 进程）。

## 停止条件

- Phase 1 C <9/24，且 GW <9/24 → 停止结构方向，报告“分配算子不是主瓶颈”。
- C ≤ B 或 C-random 接近 C → 停止，说明只是边多/度大。
- 全量池上界未过门槛、最终下降、速度 >3×、回退率 >30% → 停止。
- 与 SC² 的区别说不清 → 先补文献与对照，不进入实现。

## 复现入口（小试，不建全量目录）

```bash
cd /home/data/return/paper_exam/FreeReg
PYTHONPATH=. python idea-stage/pilots/structure_pilot.py --pairs 24 --out output/idea_pilots/structure_pilot_24.json
```
