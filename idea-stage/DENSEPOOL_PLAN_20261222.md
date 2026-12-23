# 跨数据集统一架构：密集源场一致候选池 × M_dual（pool_dense × M_dual）计划（2026-12-22）

## 0. 研究动机与目标
用户指出 R1 D6 是针对 RGBD-v2 诊断设计的单数据集方案，不能代表泛化架构；要求在 **同一套 training-free 架构** 下，使 7Scenes test（2629）、ScanNet test（551）、RGBDScenesV2 test（231）三套固定 manifest 同时满足：
- **RR > FreeReg DA3+prune B** 在各数据集契约下（7S/SN 已有冻结参考；RGBD-v2 由 `output/freereg_rgbdv2_da3ref/rgbdv2_da3ref_eval.json` 两个预注册层级变体参考，要求超过两者 RR）；
- **其他指标不劣化**：RRE mean/median、RTE mean/median、bad_pose rate/total、valid 不劣于各数据集冻结 D1-D default（并同时报告相对 FreeReg DA3 差值）；
- 推理/选择无 GT/传感器深度/标注/overlap；无硬阈值分类/删样本/训练/精修；固定 manifest 分母；不改 `config/d1d_default.yaml`；无数据集特异条件分支。

跨数据集冻结证据诊断发现：该候选池的固定选择器 `M_dual` 在 7S/SN 已达标；RGBD-v2 上 `pool_unique × M_dual` 的 RR .723227 虽超过冻结 DA3 两个变体，但 RRE mean 5.929679 > default 5.424865、median 2.858592 > default 2.821367，不满足非劣。冻结候选流中 anchor/D4 是 **TF-Global 基座**（实际读取 point_cache_2500 + filled target field / tgt_conf_adap_v2，不是 dense_source_grid）；SP 扩展流中 `sp_raw = dense_source_grid+raw_target_field`、`sp_filled = dense_source_grid+filled_target_field`、`sp_point = point_cache_2500+raw_target_field`。本架构保留 TF-Global 基座 anchor/D4，将附加 SP 提案限定为 dense-source 的 raw/filled 两路（因此准确名称为 **TF-Global 基座 + dense-source 双目标场 SP 扩展池 × M_dual**；`pool_dense` 仅作为该池的兼容代号，其中 dense 只限定 SP 扩展部分）。所有候选的评分仍使用同一冻结 raw/fill 评分场；当前离线收益只能暂解释为 **候选流组成（去除 sp_point 流）及池内标准化共同改变的效果**，不能证明“全池同源表示一致性”的因果机制。使用同一冻结 `M_dual` 公式（不新增权重/阈值），探索性离线检查三数据集全部指标通过；RGBD DA3 正式参考现为 `da3_prune_l246 RR .626161`、`da3_prune_l046 RR .633046`，通过判据为 `RR > max(...)=.633046`。本实验进行正式的 Phase-1 GT-free 选择与 Phase-2 统一评测；架构由三套 test 冻结证据筛查得到，属探索性/迁移诊断，非独立盲确认。

## 1. 架构定义（代号与公式）
- **pool_dense（兼容代号）**：保留 TF-Global 基座 anchor/D4；附加 SP 流限定 `sp_raw`/`sp_filled`（两路均为 dense_source_grid）；在冻结 `pool_unique` 候选序列中仅保留 source ∈ {anchor, d4, sp_raw, sp_filled}。继承 `pool_unique` 的 numeric dedup（rtol=0, atol=1e-9，首次出现）与候选顺序；再按原顺序过滤。冻结流顺序固定为 anchor → d4 → sp_raw → sp_filled → sp_point（sp_point 总在最后），因此先 dedup 后过滤与先过滤再 dedup 等价；实现中显式断言流序列与等价性。实际候选数：7S 35–40、SN 37–40、RGBD-v2 37–39 /对。
- **M_dual**（与 D1E 冻结公式完全相同，无改动）：
  `3*z(D5) + 4*z(raw.normal_dot) + 4*z(fill.normal_dot) + 2*z(raw.edge_cd) + 2*z(fill.edge_cd) + 2*z(rot) + 1*z(nn)`
  其中每个通道在当前候选集合内做 population zscore（ddof=0；std≤1e-12 -> 全 0）；`argmax` 取第一个最大（anchor-first tie）；输出原始候选 `T` 不变。
- 跨数据集一致：同一 allowed source 集合、同一 M_dual 权重/顺序/选池规则；不读取 dataset/scene 做分支；不扩新提案，不调用新模型。

## 2. Phase-1（GT-free）选择
- 输入来源（均为已冻结、无 GT 推理侧产物）：
  - 7S：`output/freereg_d1d/multirep_evidence_7s_control.json` 及冻结 proposal 文件；
  - SN：`output/freereg_d1d/multirep_evidence_scannet.json` 及冻结 proposal 文件；
  - RGBD-v2：`output/freereg_rgbdv2/rgbdv2_selection_r0.json` 及冻结 anchor/D4/SP proposal 文件。
- **Phase-1 无 GT 执行绑定清单**：7S/SN 旧 evidence meta 没有 proposal 文件摘要；本实验在 Phase-1 直接对冻结 proposal 文件、evidence JSON、白名单 inference manifest 计算 SHA，写入 selection meta（固定 evidence SHA、proposal SHA、inference manifest SHA、候选流顺序、selector_version）；不读取含 GT 指标的 diagnosis summary/old evaluation archives。写明这是本次补建的执行绑定。
- 绑定校验：白名单 manifest SHA/ID 集合与 evidence meta 一致；从 proposal 文件重建完整 ordered identities、numeric dedup（rtol=0, atol=1e-9，首次出现）与 duplicate map，并逐 pair 校验 evidence 保存的 `pool_unique_indices`/duplicate 关系、sources/ranks 与 candidate ids/pose hashes（身份重复与位姿重复分开处理，正常重复位姿不报错）；只要求本方法 7 个通道 `d5, raw.normal_dot, fill.normal_dot, raw.edge_cd, fill.edge_cd, rot, nn` 各为长度 = 原始候选数的有限一维数组（不要求 7S/SN 独有组件如 `edge_term/depth_term/score`）；不得读取 GT manifest/pose/sensor depth/overlap；任何缺失/重复/额外/非有限/不一致 fail。
- 对每 pair：过滤出 `pool_dense_indices`（保存原始池索引）；切片 7 通道后用 float64 重算 `M_dual` 与 pool 内 population zscore（ddof=0；std<=1e-12 -> 0）；`argmax` 取首个最大（anchor-first，不使用近似并列容差）；最终池索引 `indices[argmax(scores)]`；保存 `pool_dense_indices`、每候选 M_dual score、选中 `pool_index/candidate_id/pose_hash/source/rank/T`、默认对照 `default_selected`（7S/SN 原 `selections.current_bank14.M_raw5` 身份取回原 T；RGBD 原 R0 `selections.current_bank14.M_raw5`/`methods.default` 对应原 T）；输出 selection JSON（`complete=true` 仅全 manifest 零错误）。
- 输出：`output/freereg_densepool/{7s,sn,rgbdv2}_selection.json`。

## 3. Phase-2（GT-only）统一评测
- `eval_densepool.py` 在加载 GT 前先完整验证 selection 绑定并**重放**确定性规则：manifest/proposal/evidence SHA、逐 pair 7 通道重算 zscore/M_dual、选池索引、选中 ID/source/rank/pose_hash/原始 T/分数逐项核对；缺失/额外 pair、重复 ID、非有限通道、错位/hash 错误一律产物失败。
- 之后加载各数据集 GT manifest；将选中原始 T（image→cloud）按统一契约 `eval_ours_pair(T_i2c, inv(source_pose) @ target_pose, target_cloud)` 调用（函数内部取逆，不重复取逆）；pose-only IR/FMR/num_corr=N/A；固定 manifest 分母；无效姿态保留分母 RR=0/bad=true/valid=false/RRE=RTE=null；RRE/RTE 覆盖所有 pose-valid 场景内均值/中位数后跨场景等权宏平均；bad rate 逐场景均值宏平均、bad total 求和；不将宏平均目标升级为逐 scene 非劣。
- default paired 重建固定为：7S/SN 读取 `selections.current_bank14.M_raw5` 原身份取回原 T；RGBD 读取 R0 selection 的 default 原身份取回 T 并与 R0 default summary 复核；使用同一 evaluator 复核冻结 default summary；不得把 default 放入新池重新标准化。配对恒等式 `ΔRR_macro = (1/S) Σ_s (repairs_s - regressions_s)/N_s`，逐 scene 报告 tradeoff。
- 输出每数据集 summary、per-scene、per-pair；与冻结 default（7S `RR .464192/RRE 6.399527/RTE .190966/bad 1832`；SN `RR .707939/RRE 4.678130/RTE .142233/bad 253`；RGBD `RR .651203/RRE 5.424865/RTE .154768/bad 121`）与 DA3 参考（7S `.516594`；SN `.621788`；RGBD 两个变体 `.626161/.633046`）计算全部差值。**strict gate 显式合取**（不复用旧 `screen_pass` 名称）：RR 严格 > DA3 指定目标（RGBD 同时报告两个变体并要求 >两者即 >max）；RRE mean/median、RTE mean/median、bad_pose rate/total 不增；valid 不减；必需指标均定义且无零有效姿态场景；逐场景 tradeoff 单列；相对 DA3 报告全部可比较指标差值，pose-only IR/FMR 差值为 N/A。浮点非劣比较容差固定为 1e-12，不能影响 RR 严格大于关系。
- 输出：`output/freereg_densepool/{7s,sn,rgbdv2}_eval.json` 及汇总 `output/freereg_densepool/cross_dataset_summary.json`。

## 4. 评审、隔离、合规与限制
- **冻结后探索性声明**：本架构由三套 test 及其既有评测反馈共同筛查确定，本次为冻结后的探索性三数据集复核，非独立盲确认；逐 pair 选择不使用 GT，不代表架构设计未使用 test 反馈。只锁定一个主架构；保留已尝试方案清单与 `pool_unique×M_dual` 失败对照（RGBD-v2 RRE mean 5.929679 > default 5.424865；median 2.858592 > default 2.821367）。
- **范围/成本真实含义**：历史 TF-Global 含 DE 搜索与 ICP refinement，SP 候选含 pattern refinement；本实验只是缓存重选，**重选阶段无新增精修、原 T 不变**，不能称完整方法无精修或纯前馈。成本至少分列：缓存重选吞吐、历史 proposal/evidence 构建成本（7S SP_raw 归档均值~60.85s/pair，SN~78.93s/pair；历史 worker 耗时不等同当前端到端 wall）、首次构建成本及硬件/并发；缺少完整计时标记未测；GT 指标/PnP 评估单列，DA3 基线的 PnP 位姿估计时间计入其推理成本。
- 新目录 `experiments/freereg_densepool/`（复制 `pipeline/`；脚本 `densepool_common.py/run_selection.py/eval_densepool.py/test_units.py`）。
- 设计评审（Codex gpt-6-astra max，含研究动机）→ 修复；代码评审 → 修复；CPU 单测；Phase-1/Phase-2 隔离：选择必须先无 GT 写入并绑定，评测再读 GT。
- 所有产物在 `/home/data/return/paper_exam/FreeReg/output/freereg_densepool/`；无训练/阈值/删样本/精修；默认配置不改。
- 限制声明：架构由三套 test 冻结证据筛查得到，非独立盲确认；逐场景 tradeoff 与多重比较偏差需如实报告；不声称统计显著或任意新数据集泛化证明。

## 5. 流程图
见 `idea-stage/figures/densepool_flow.png`（脚本 `draw_densepool_flow.py`）。

## 6. 执行结果（2026-12-22）
已完成正式三数据集 Phase-1 GT-free 选择、Phase-2 统一评测、汇总校验；`cross_dataset_summary.json` `all_three_pass=True`。完整指指标/差值/配对修复/成本/披露见 `idea-stage/DENSEPOOL_RESULTS_20261222.md`；产物在 `output/freereg_densepool/`；代码评审 round1/2 REJECT → round3 ACCEPT（session `01a29bd6-b9ec-7ed2-b85b-1f995b41cb3b`）；单测 9/9 PASS；默认配置未改；探索性非盲确认。
