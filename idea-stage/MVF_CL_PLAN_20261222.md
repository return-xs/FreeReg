# MVF-CL 方向修正（2026-12-22）：把稠密结构场纳入同一个连续似然 D4/D5，去掉固定权重 zscore 通道

> **已作废（2026-12-22）**：用户澄清原意是互换相机视角（`K_s` / `K_t`）观察两侧数据得到的 3 个似然，而不是泛化 `Φ` 多视图。请以 `SWAPVIEW_3L_PLAN_20261222.md` 为准；本文件仅保留历史草稿。

## 0. 研究动机（用户批评）
用户：
> "原本的 D4 能根据连续似然，针对两个稀疏结构场解出几个候选位姿，为什么现在再添加了两个稠密结构场，就不使用连续似然了？另外，原本的 D5 使用似然复合分数，也是比较优雅的方式，现在你计算分数，还是给了固定权重，这不优雅。"

这两个批评成立：
1. 当前 D4-PriorFusion / MVF-D4D5 中，`ContinuousObjective` 仍只在稀疏规范视图 `(S_cache,T_fill)` 上使用；两个稠密视图 `(S_dense,T_obs)`、`(S_dense,T_fill)` 沿用的是历史 `FixedSourceViewObjective` 的提案代理/分量通道，没有进入同一个 D4 连续似然搜索、精修与 D5 选择。
2. 当前 MVF-D4D5 的四族 `3 z(E_D5)+4G+2 z(E_rot)+1 z(E_nn)` 只是把旧 7 通道 `M_dual` 做了等价重命名；固定权重 + 池内 zscore 仍不优雅。原 D5 的优雅在于 `s_sel(T)+0.05 s_search(T)` 是同一连续似然在不同锐度/鲁棒温度下的复合，而非手设通道权重。

## 1. 新方向：MVF-CL（Multi-View Continuous Likelihood）
目标：**允许额外结构场；所有结构场视图都进入同一连续似然；D4 用它搜索/精修，D5 用它做选择/稳定两尺度复合；无 zscore、无 per-channel 固定权重、无私有代理评分分支。**

### 1.1 统一视图与似然定义
对每个已声明视图 `v ∈ {sparse_canonical, dense_obs, dense_fill}` 定义同一核族的连续结构似然 `L_v(T)`：
- 输入：源/目标结构点、法向、连续边缘/置信权重（来自 D1–D3）。
- 核：与原 `ContinuousObjective` 同型的有限支撑连续 Welsch 核（法向/切向残差 + 法向对齐；权重 w_exp/floor 为原 D5 参数）或已有 dense-view 投影连续核；所有项都是归一化加权平均/支持概率，不含硬阈值分类。
- 视图归一化：每个视图按自身有效支持质量/权重和归一化为可比的 `L_v(T)∈[0,1]`；稠密视图用稠密结构场的加权积分（固定 grid stride/预算），稀疏视图用 2500 缓存加权样本；不以每 pair zscore 或手工通道权重拼接。
- 多视图似然：`L_MV(T) = (1/|V|) Σ_v L_v(T)`（等权似然平均；或 log-likelihood 平均，二者预注册择一）；无 per-channel 权重。

### 1.2 D4：在统一多视图连续似然上搜索/精修
- 候选初始化仍可来自既有连续多起点/结构先验（法向/FFT 仅作 initialization，不再作为独立 proxy 打分分支）。
- DE/Stage1、加权 ICP/Umeyama 提案精修、Stage2 全部以 `L_MV(T)` 或其 search 温度版为**唯一评分目标**；稠密视图不是只供 SP 代理或 M_dual 通道，而是同一似然中的视图项。
- 计算上可采用固定粗到细预算（dense view 先粗网格/采样再精化），但仍用同一连续似然；不引入阈值门控/数据集条件。

### 1.3 D5：回到原 D5 的似然复合结构
```text
D5_MV_CL(T) = L_MV^sel(T) + λ * L_MV^search(T),   λ = 0.05
```
- `L_MV^sel`：锐度选择温度（对应原 `n_eval=400,w_exp=2,w_floor=0` 等族参数）；
- `L_MV^search`：稳定搜索温度（对应原 `n_eval=350,w_exp=1,w_floor=.3`）；
- 两尺度使用相同多视图连续似然定义；仅保留原 D5 的单一 λ。
- argmax 输出候选原始 T；无 zscore、无 3,4,2,1 通道权重、无 M_dual。

## 2. 探索性诊断与风险
现有冻结 evidence 上做只读诊断（不作最终结论）显示：直接把 `D5 + α*mean(raw.score, fill.score)` 这类粗略线性叠加，7S/SN RR 均低于旧 M_dual（例如 7S D5-only .340，简单 dense-score 叠加在测试过的 α 上最高约 .442，而旧 M_dual .542；SN 最高约 .630–.698 vs .732）。这说明“连续似然化”不是把已有 score 简单相加；必须真正统一核/温度/支持归一化，并可能在候选搜索阶段即使用统一似然。该诊断不能排除 MVF-CL，只否定粗糙线性相加。

## 3. 预注册验证计划（待用户批准后）
- Pilot：固定开发集（7S val322 或固定子集）+ 7S/SN固定 test 离线复验；对比：
  1. 当前 MVF-D4D5 / 旧 M_dual 基线（目标 .5424/.7324）；
  2. D5 仅改连续复合似然（不改 D4）；
  3. D4 refinement 使用 L_MV（稠密视图连续似然）；
  4. 完整 L_MV 搜索+选择。
- 指标：统一 AGENTS v2（RR、RRE/RTE mean/median、bad_pose、valid、固定分母）；无 GT 进推理；无 per-channel zscore/权重；对照必须如实报告胜负。
- KILL：若多视图连续似然在固定预算下不能接近/超过旧基线，或必须重新引入 zscore 通道权重才能保持目标，则说明该连续似然化在当前表示下不可行，不调权重硬凑；继续保留旧基线或重新设计。
- 诚实声明：当前已写出的 MVF-D4D5 四族公式只是旧 M_dual 的代数重写，不应被当作本方向完成；D4 稠密场连续似然化与 D5 纯似然复合尚未实现，也尚未有达标签证。

## 4. 代码/验证边界
- 现有 `experiments/freereg_mvf_d4d5` 只是候选契约/D5 等价重写验证；新方向需要新建/复制实验目录，先设计并实现统一 dense+sparse likelihood，再运行 pilot。
- 不允许训练、阈值分类、GT进推理；沿用 return-freereg 与固定 manifest/evaluator。
