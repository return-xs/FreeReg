# EXPERIMENT PLAN：部分/非平衡 OT 替换互选（2026-12-04）

## 0. 原则

- 先只读诊断，再小试，再开发集，再全量；任何阶段不允许边看全量边调参。
- 参数只在开发集折外选；确认集/留出集只跑一次。
- 固定 pair 清单；缺失候选按失败计；报告救回、弄丢与按场景分布。
- 产物写在当前工作目录下（`output/freereg_partialot/...`、`logs/`），不写 `/tmp` 或系统盘。
- GPU 先用 `nvidia-smi` 选最空闲的卡；OT 本身 CPU 可跑，特征提取才用 GPU。

## Phase 0：拆分诊断 + 理想补回（只读，已完成 2026-12-04）

**问题**：rank 0 的真对应，有多少被“互选”丢掉，多少被“τ=0.3 剪枝”丢掉？

- 样本：3DMatch 12 对 + ScanNet 12 对池缺失对（与 rank 诊断同一批，固定种子）。
- 做法：对每个 rank 0 真对，检查目标侧最近源是否等于该源点；不等于 = 互选丢；等于但未进 `prune_edges` 输出 = 剪枝丢；进输出 = 保留。
- 产出：`output/idea_pilots/reinsert_12.json`；24 对结果：A 3/24、B 18/24、C 8/24、D 23/24、E 7/24。
- 判定：B 18/24、D 23/24 证明“被丢掉的真实对应可用”；B/D 是理想上界，不证明 OT 能找到。方案动机成立，进入 Phase 0.5。
- 脚本：`idea-stage/pilots/reinsert_diag.py`。

## Phase 0.5：代价可分性诊断（只读，0.5 天）

**问题**：正确对应的代价是否真的低于错误对应，还是只是排名噪声？

- 样本：与 Phase 0 相同的 24 对。
- 做法：对每条 top-k 候选边，用真值标真/假；计算正确/错误边的代价分布、AUC、top-1 精确率；再做随机排序对照。
- 结果（2026-12-04，24 对）：3DMatch AUC 0.546（top-1 精度 9.5%，k=16 召回 16.5%）；ScanNet AUC 0.660（20.2%，24.9%）。
- 判定：**代价可分性不满足 AUC ≥0.7 的前提**，cost-only OT 不能直接进入全量实现。只允许做 24 对 C 臂小试；若 C < B/2（<9/24），停止 OT，转结构感知分配（图匹配/GW）。
- 产出：`output/idea_pilots/cost_auc_12.json`。

## Phase 1：实现与 smoke（1–2 天）

1. `cp -r pipeline experiments/freereg_partialot/`，只改匹配算子；新增 `experiments/freereg_partialot/partial_ot.py`、`driver.py`、`README.md`。
2. 实现 `partial_ot_assign(C, k, eps, lam, iters, delta)`，返回边、质量、dustbin 统计；纯 NumPy/PyTorch CPU，无学习参数。
3. 单元测试：
   - 合成多对一：两个源对应同一目标，OT 应保留两条；
   - 全外点：所有边进 dustbin，返回空并触发回退；
   - 尺度不变：C 乘常数后边不变（归一化生效）；
   - 回退：不收敛/边数越界时与互选输出一致。
4. 三库各两对真实输入 smoke：特征 → 代价 → OT → 边 → 位姿 → 保存。
5. **闭环检查**：另起进程读回预测，独立评分；断言保存的 OT 参数（k/ε/λ/边数/有效质量）与评测加载一致；断言无梯度、无优化器、无可学习参数。
6. 回退分支 smoke：构造全外点输入，确认回退互选且不崩。
7. 产出：`output/freereg_partialot/smoke-{ds}/`、`logs/smoke-*.log`、`EXPERIMENT_RESULTS_20261204_smoke.md`。

## Phase 2：开发集 A/B/C（2–3 天）

- 数据：沿用 `output/freereg_da3/` 的 development 划分（每库约 32 对），另加池缺失子集（3DMatch 143、ScanNet 347 中固定抽样 64 对/库）。
- 三臂 A/B/C + 补充 C-random / C-balanced / C-equal-budget。
- 每对 3 个 RANSAC 种子；OT 确定性，种子只影响求解。
- 主指标：池上界（新边集能否产生成功阈值内的候选）；次指标：边精度/召回、每对耗时。
- 参数选择：k∈{8,16,32}、ε∈{0.03,0.05,0.1}、λ∈{0.25,0.5,1.0}，只在开发集折外选一组；确认集不用。
- 产出：`output/freereg_partialot/dev/`、`refine-logs/EXPERIMENT_RESULTS_20261204_dev.md`。
- 门槛：见 proposal；KITTI 池上界只有 341/342，门槛是“不下降超过 1 对”，不是 +20。**C 必须先过 24 对小试（C ≥9/24）才允许进入开发集；否则转结构感知分配。**

## Phase 3：全量六项指标（2–3 天）

- 数据：3DMatch 1210、KITTI-DC 342、ScanNet 4660；KITTI-Odometry 324 作为回归。
- 对比 A/B/C（只跑通过 Phase 2 的 C 配置）；固定 pair 清单。
- 指标：IR、IN、FMR、RR、RRE、RTE；另报池上界、边精度/召回、每对耗时、OT 块耗时。
- 统计：按场景分组报告救回/弄丢；不把相邻帧当独立样本；不主张显著性 unless 配对区间跨零。
- 产出：`output/freereg_partialot/full/`、`refine-logs/EXPERIMENT_RESULTS_20261204_full.md`。

## Phase 4：确认与留出（1 天）

- 在未参与参数选择的 confirmation/holdout 场景上冻结跑一次；只报结果，不调参。
- 若确认集下降，回退默认，记录阴性；不靠事后调参救。

## 预算与速度

- OT 块目标 ≤100 ms/对（k=16、50 次迭代、CPU）；端到端 ≤3× 原版 FreeReg。
- 特征提取沿用现有缓存；不新增 GPU 训练。
- 全量 6,500 对 × 3 臂，预计 CPU 数小时；按 32 进程并行。

## 停止条件

- Phase 0 B <10/24 → 停止，重新评估动机；Phase 0.5 AUC <0.7 → 不做 cost-only OT 全量，只允许 24 对小试；C <9/24 → 转结构感知分配。
- Phase 2 C ≤ B 或池上界未过门槛 → 停止 OT，保留 B 的工程结论。
- 边精度低 >10 点、最终成功下降、速度超 3× → 停止。
- dustbin 退化（有效质量 <10%）且调 λ 一次无效 → 停止。

## 复现入口（实现后）

```bash
cd /home/data/return/paper_exam/FreeReg
# Phase 0
PYTHONPATH=. python experiments/freereg_partialot/diag_split.py --out output/freereg_partialot/phase0_split.json
# smoke
PYTHONPATH=. python experiments/freereg_partialot/driver.py --split smoke --arm C --out output/freereg_partialot/smoke
# dev
PYTHONPATH=. python experiments/freereg_partialot/driver.py --split development --arm A,B,C --out output/freereg_partialot/dev
# full
PYTHONPATH=. python experiments/freereg_partialot/driver.py --split full --arm A,B,C --out output/freereg_partialot/full
```
