# D1-A 最小验证实验计划：冻结 bank 内多尺度法向取向连续评价（2026-12-20）

## 研究动机与问题
7Scenes 当前 Anchor-D5 dense_grid+raw 只切换 44/2629 对，RRE mean 7.743°/baseline 8.279°；离线冻结候选 bank 分析显示：选中 RRE≥5° 的 1132 对中 801 对存在严格 Pareto 改进候选（RRE 更低、RTE≤选中、RR≥选中），但候选 D5 分数与 −RRE 的 pair 内 Spearman 仅 .224，与 −RTE .466；D5 目标并不是旋转质量的充分评价。方向一 D1-A 要求：在冻结 bank 内选原始完整位姿，不改变输出、不硬筛选、无 GT、无训练、无质量阈值分类，用连续旋转敏感证据在不劣化 RR/RTE 前提下优化 RRE。

## 方法（冻结实现，常数固定披露）
- 输入：Anchor-D5 dense_grid+raw 冻结候选 bank = anchor（TF-Global V2 默认分支冻结 top1，非 GT）+ SP 13 槽（合法 underfill；全量 7S 2616 对 14 候选、9 对 13、3 对 12、1 对 11；SN 全部 14 槽最多；契约保持不变）。
- 证据通道：
  1. **D5 通道**：冻结 TF-Global D5 composite 分数 `S_D5(T_i)`（同 `anchor_d5_selector.score_candidates_d5` 公式：源 point_cache_2500 + 目标 filled_target_field；obj_sel n_eval400/w_exp2/w_floor0 + 0.05*obj_search n_eval350/w_exp1/w_floor.3；sg=.15/st=.40），对候选逐一对齐同一网格/单位。D5 分数只作选择评价，不修改输出。
  2. **旋转证据通道（无 GT，仅源/目标结构法向取向分布）**：源/目标法向来自 D1–D3 结构缓存（`structural_cache/src/<image>.npz` 与 `tgt_conf_adap_v2/<cloud>.npz`），单位化后按 cache 权重 wP；单个 `RandomState(0)` 先抽源侧至多300个、再抽目标侧至多300个 normals（cache signed 权重按和归一化）。对候选完整位姿 `T_i=(R_i,t_i)` 使用其原始旋转 `R_i`（不改位姿），不依赖候选平移：
     `dot = (R_i n_s)·n_t`；
     `E_rot(T_i) = mean_{κ∈{5,10,25,50}} Σ_{a,b} w_a v_b exp(-κ(1 - dot_ab^2))`
     多尺度核等权平均，固定 κ 集合表示角度尺度，不按数据集调整；不使用 GT/位姿标签/阈值分类。仅用相对旋转敏感、平移/法向符号不变的法向分布，不依赖候选平移；平移/RR 风险由 D5 通道并行线性权衡。
- **冻结选择规则**：对每个 pair 的候选 bank（含 anchor 与 SP 顺序）计算 `z_D5=(S_D5−mean)/std`、`z_rot=(E_rot−mean)/std`（population std；std≤1e-12 时置 0，数值保护非质量分类）；`S_i = z_D5_i + λ z_rot_i`，冻结 `λ=0.1`（多尺度法向证据的固定小权重；不按数据集调参）；`argmax`（并列取候选顺序首个，anchor 优先；输出原始 `T_i`，不精修、不修改位姿）。无 GT/训练/硬阈值/槽位票数/候选生成。
- 说明（选择偏差诚实披露）：在正式冻结前，我们用已提取的候选特征在 7Scenes/ScanNet 全量冻结池上扫描过规则族（zadd/reladd/logadd/hinge 等）与权重，找到 5 条满足双数据集符号不等式的规则；随后选定最简多尺度等权核 + λ=0.1 作为冻结主方法。因此**全量正式结果仍带探索性选择偏差，不是独立无偏确认**（正式评测用于统一协议、实现校验与报告；dev56 是 full 7S 子集，更非独立）；后续不再在全量结果上调参。探索还披露：D5 分数与 E_rot 均在 pair 候选内 z 标准化，anchor 始终在 bank 中，E_rot 不含候选平移/不读 GT。

## 模型/推理流程图
`idea-stage/figures/d1a_rotation_flow.png`（生成脚本 `figures/draw_d1a_rotation_flow.py`），包含源/目标结构缓存→（D5 冻结评分分支 + 法向取向多尺度核分支）→zscore 组合→argmax→输出原候选 T→离线评测；训练-free，无 GT 进推理。

## 实现与产物
- 代码：`experiments/freereg_swapview/d1a_rotation_selector.py`、`experiments/freereg_swapview/eval_full_d1a_rotation.py`
- 输出：`output/freereg_swapview/full_eval_d1a_rotation_{7s,scannet}.json`、`d1a_rotation_dev56.json`；日志同名 `.log`
- 验收（相对当前冻结 Anchor-D5 T0；全量固定分母、AGENTS v2、baseline protocol 通过）：`ΔRR≥0`、`ΔRRE_mean<0`、`ΔRRE_median<0`、`ΔRTE_mean≤0`、`ΔRTE_median≤0`（两数据集同时）；有效 pose 数量不减少、无异常/非法；同时报告相对 TF-Global V2 baseline 的不弱化与 RRE<5/<10、bad、逐 scene 风险、运行时间（选择评分归档分量，非端到端 FPS）。任一主项不满足或需数据集特异调参即按失败处理，不硬凑。

## 本轮边界
- 仅验证方向一 D1-A；D1-D/S2 暂不启动；不训练、不改 D1–D3/候选 bank、不改 P0 数据、不读 GT 推理；GT 仅离线隔离评测；先完成单元/契约验证与 smoke 再全量；结果与限制如实记录并同步 `IDEA_REPORT`/`TRACKER`/`实验树`。
