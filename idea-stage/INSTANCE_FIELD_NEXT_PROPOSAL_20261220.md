# 实例场后续提案草案（2026-12-20）：从有向遮挡所有权失败转向“实例相关深度误差场”

> **2026-12-21 更新**：本文件 ⑥ ICEF 已被用户以“太麻烦、动机很奇怪”否决，不再作为待实现路线；新方向见 `INSTANCE_FIELD_DIRECTION_REVISION_20261221.md`（IABEF，Codex 评审 ACCEPT WITH FIXES）。以下 ⑥ 内容仅保留历史/前置记录。

## 0. 状态与动机重述
- 用户问题：结构场在纹理多、实例多场景可能不适用，能否构建“实例场”刚好补结构场弱势。
- 已完成：文献调研（24篇初检 + 13篇 novelty 对标）、Codex brainstorm/查新/计划评审、**Pilot 1 ② 有向遮挡所有权**（72 对，7S dev56 + SN16 distinct scenes）——按预注册 kill criteria 判 **NO-GO**：directed 不优于 undirected/DA3-only/shuffled，候选级 AUC .567/.406 vs combined .869/.897，融合/条件残差无增量；纹理前提 full 2629/551 在 scene 内不支持“纹理多→结构场失效”，实例多未有效度量（SAM3 raw query 恒 4000 非实例数）。结果见 `idea-stage/INSTANCE_FIELD_PILOT_RESULTS_20261220.md`。
- 本文件是**候选下一步提案草案**，不修改冻结默认 StructBank-MEV；只有在下一次独立计划/流程图/外部评审后才实现与运行。

## 1. 下一步主候选：⑥ 实例相关深度误差场（Instance-Correlated Depth Error Field, ICEF）
### 1.1 机制假设（与结构场互补的点不同）
当前验证头 `D5`、`normal_dot`、`edge_cd` 以密集像素/点残差求和或相关，隐含把同一物体/区域的密集残差当独立证据；若 DA3 深度/表面误差在实例内强相关，则一个大物体上的系统偏差会被重复计票，扭曲候选排序（与诊断中 D5 在 7S selection miss 加权负贡献最大、score gap 大一致）。ICEF 把源实例场用作**误差相关结构**而非目标实例身份：
- Source instance field：冻结 SAM3 raw queries 的软 mask/概率（无项目阈值）；连续构造每像素/粗格点的实例分组特征向量 `a(x)`（低秩软成员/软聚类责任；可保存为固定秩特征场，不要求硬实例编号）。
- Target：无色点云几何场只提供候选位姿下的深度/表面残差 `r(T)`；不恢复 target 实例、不使用 target RGB/标签。
- 统计模型：`r(T) = A(T) b + ε, b~N(0,τ²I), ε~N(0,Σ0(T))` → `Σ(T)=Σ0(T)+τ²A(T)A(T)^T`；Gaussian marginal score `E(T) = -0.5 r^T Σ^{-1} r -0.5 log|Σ|`（Woodbury/固定秩；`Σ0,τ` 必须预注册固定，不得按数据集调参；log det/常数项必须证明不改变排序或正确计入）。
- 进入位置：冻结 bank 的验证/选择头新增连续通道（先离线评价候选排序；不改 proposal/默认）。不输出 per-instance 自由平移/缩放/位姿修改。
### 1.2 与既有文献的边界（强制）
- 低秩相关误差/随机效应/解析边际似然是标准 GP/混合模型（Rasmussen GPML；COMO/DeepFactors），**不能作为新算法首创**。
- DepthCov (CVPR2023) 已研究深度协方差函数与概率位姿/几何推断；必须引用并区分：本文用**冻结源实例成员场**作为误差相关分组，在 training-free 单帧 RGB→无色点云 global 6DoF 候选排序中检验是否比普通空间/伪分组更有解释力。
- 仅打乱实例编号没有意义（`AΠ(AΠ)^T=AA^T`）；负对照必须是**空间分区/面积或边界复杂度匹配的伪分组/同对角方差独立噪声**。
### 1.3 最小 Pilot 2 设计（待评审）
- **样本**：沿用固定 72 对（7S dev56 + SN RULE PICF-P1-20261220 16 distinct scenes）作机制 pilot；最终确认必须另用全量 7S 2629 / SN 551 固定 manifest，不按结果换样/删分母。
- **前提离线诊断（GT 只用于 evaluator）**：用 source GT depth 与 DA3 depth 在相同像素/粗格点上计算 log-depth error `e=log D_DA3 - log D_GT`；比较 SAM3 软实例分组（真实）与匹配面积/边界复杂度的空间伪分组/SLIC 伪分组的组内相关/方差解释率（ICC/variance explained）；若真实实例分组不高于伪分组/空间分组，直接 kill ⑥前提，不改运行候选评分。
- **候选级评价**：冻结 14-slot bank；比较 (a) 独立噪声 Σ0,(b) 真实实例相关 Σreal,(c) 空间分区相关 Σspatial,(d) 实例匹配伪分组 Σpseudo,(e) 现有 combined/D5/normal_dot/edge_cd/rot/nn；统一观察集/支持质量与共同分母（不按候选可见性删不同观测；按固定源支撑质量平权）；指标 per dataset scene-macro RR/RRE/RTE/bad_pose、within-pair AUC 逐 scene（NA披露）、paired repairs/regressions + bootstrap CI、控制旧通道+supports 的 offline conditional residual（解释性，不拟合selector）。
- **预注册冻结常数**：软分组构造、rank、`τ/Σ0`、残差定义、缺失/遮挡支持处理、固定采样种子；**不根据 pilot 结果调参**。所有 SAM3/DA3/打分/计时记录；非端到端 FPS 诚实披露。
- **Kill criteria**：真实实例相关不优于匹配伪分组/空间分区；收益来自全局降权/方差膨胀吞掉错误位姿（如放宽 scale/temperature）；必须按数据集调 τ/Σ0；候选级增量在控制现有通道后消失；或 RRE/RTE/bad_pose 明显恶化。任一触发即停止该机制主张。
- **成功后的下一步**：若前提与候选增益同时成立，再设计全量 7S2629/SN551 预注册实验与固定权重融合通道；仍不改默认直至完整验收。
### 1.4 备选路线（不同时启动，记录待选）
- **④ 对象布局复合势 proposal**：针对 generation coverage 34.20/14.95pp；需源对象软密度 `ρ_k` 与目标全云密度 `ρ_t` 的共同 SE(3) 非加性复合势（带均匀污染项 `log[π+(1-π)r_k(T)]`），必须证明不可由整场密度或线性对象聚合重写、真实分区优于伪分区、14槽/等搜索预算。需先完成对象软密度表示及形式化；成本高（~60s+/pair）。
- **① 无身份分区—扩散关系场**：`C_s=Σ a_j p_j p_j^T` vs target 几何扩散核 `H_t=exp(-tL_t)`；先解决接触对象/遮挡断裂导致同实例≠几何连通的问题；否则只是 GW/关系匹配换核（Spectral GW 先例）。
- **native SAM3 semantic_seg/PCM**：本地 segmentation head 有 `semantic_seg` 输出；可做只读接口探针，核验未训练冻结 semantic path 能否提供连续 concept/region field（不以 UNVEIL 训练为由排除，但不把其训练适配当零样本）。
- 若 ⑥/④/① 都阴性：应如实报告“实例场在该输入不对称、training-free 单帧无色目标条件下未找到可证伪增益”，并把下一步留在诊断选出的结构/证据聚合主问题（不缩窄研究问题、不为了立项强行改默认）。

## 2. 需记录的对标与命名边界
- ② 已失败：directed instance-boundary depth order 有 Rotter 2022/Calib-Anything/EdgeCalib/PHOSA/P2ORM 先例；本 pilot 结果也不能救。
- ⑥ 对标：DepthCov/COMO/DeepFactors/GP low-rank；新意假设仅在于实例分组误差相关性在不对称 RGB→无色云全局选择中的增量证据；不宣称方法首创。
- ④ 对标：G2IA（source mask frustum+DBSCAN shape/layout re-ranking，learned）、PROSE（双侧 RGB+VLM）、高阶梯形匹配/Aldoma 联合验证；必须证明真正对象间耦合与不可分性。
- ① 对标：Spectral GW/GW clustering/functional maps；需物理可观测关系论证。

## 3. 不修改默认与诚实披露
- `config/d1d_default.yaml`、StructBank-MEV selector/evaluator 指纹未变。
- 本文件是草案；等待外部 research-review verdict 后更新 `refine-logs/FINAL_PROPOSAL.md`/`EXPERIMENT_PLAN.md` 与 research contract。


## 4. Research-review（thread `01a293e5-0c34-74b0-b789-9d1e176002c6`）要求的 ⑥ 精确前置（在候选选择实验前必须完成）
1. **保存真正的软实例关系**：逐 query 低分辨率软 membership（现有 M_s/B_s/Gx/Gy 无法恢复）；4000 query 不能当 4000 独立实例偏置。开跑前检查 query 置换、复制、prompt 重复、重叠 mask 重复计票。
2. **先做离线误差机制检验，再做注册**：用 source DA3 与 GT-depth 的 log-depth 残差，检验真实软分组是否解释空间距离、源深度/法向之外的相关性；GT 只进入该诊断，不能据此选方差/分组尺度/提示词；按 scene/source frame 聚合统计；若真实实例关系不胜空间/几何对照则停止 ⑥，无需候选实现。
3. **固定边际方差，只改变相关结构**：`diag(C)=1`，`Σ_ρ=σ²[(1−ρ)I+ρC]`，`ρ∈{0,1/2}`；`ρ=0` 对角基座，`ρ=1/2` 唯一预注册主变体；`σ` 统一冻结不按数据集/GT 调；`Δℓ_corr(T)=log p_{Σ_{1/2}}(r_T) − log p_{σ²I}(r_T)`（区分相关性与噪声放大）。固定源协方差/观测维数时 `logdet Σ` 对候选是常数，不能防实例偏置吸收错误位姿；必须用修正后真实小旋转/小平移与 bank 错误位姿检验。
4. **完整对照集**（共用残差、采样、支持、融合）：同边际方差对角模型、全局共同偏置模型、空间平滑分组、DA3 几何分组、像素行置换 `P C P^T`（单位对角 C 行置换保存对角线/trace/rank/谱；置换 mask 列对 `AA^T` 无效）。另需当前控制 bug 修复后的 near/far 合成单位测试。
5. **缺失观测模型是候选实验前硬性 NO-GO 条件**：`Δℓ_corr` 可正可负；空支持设为0仍可能超过负分候选，固定分母/z-score 不解决。必须先冻结统一缺失/coverage 数学处理（所有变体共用），通过空支持/删点压力测试，不能用 GT 调罚项常数；未解决前 ⑥ 候选选择实验仍 NO-GO。
6. **任务完整性**：72 对开发筛查保留 14 候选/全 pair，不只挑 selection miss/实例丰富样本；主要终点 selected RR、repairs/regressions、全部 pose-valid pair 的 RRE/RTE、bad_pose，AUC 辅助；两个数据集方向一致且真实实例相对空间/几何/行置换对照有增量才继续；只允许一次预注册、按 source/scene 尽量隔离的复核，不调 ρ/不挑场景。④ 维持 14 槽/等时间/真联合项；① 后置。
7. **避免过度表述**：② 7S AUC .5669 不是 chance；directed 略高于 shuffled 但无可靠选择增量；in-sample OLS residual 仅未发现线性增量，不证明所有非线性信息不存在；纹理结果只撤回确定性动机表述，不证明纹理毫无影响，也不证明全局由 scene 组成造成。
