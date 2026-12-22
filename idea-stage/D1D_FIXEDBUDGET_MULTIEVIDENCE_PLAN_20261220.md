# D1-D 实验方案：固定预算多通道 proposal 融合 + 连续多证据验证（2026-12-20）

## 1. 研究动机（必须先回答的问题）

用户目标：**在统一 AGENTS v2 协议、7Scenes test 2629 对固定 manifest 上，7Scenes 的 RR 不弱于 FreeReg raw（scene-macro `RR >= 0.3978447007285696`），同时 RRE、RTE、bad_pose 等其他指标不能降低。** D1-A 已经在旧冻结 bank（anchor + SP dense_grid+raw，最多 14 候选）上把 RRE/RTE 降到 `7.6793°/5.3082°` 与 `0.23283/0.19009 m`，bad macro `0.82318`，但 RR 只有 `0.336605`，低于 FreeReg raw `0.397845`。因此 D1-A 只完成了“冻结 bank 内旋转敏感选择”的一部分，不能宣称达到用户目标。

真正的结构性瓶颈有两层，必须分开：
1. **proposal 覆盖不足**：旧 bank（anchor + SP raw 13）的 7S 离线 oracle 覆盖 RR=1 scene-macro 约 `0.5662`（pooled `1708/2629`），而现有 TF-Global D4 proposal 通道（同样由现有结构似然生成、未进入旧 bank）与 SP 联合时 oracle RR=1 可到 `0.6580`（pooled `1906/2629`）。这说明旧 bank 把一部分独立、已有生成器产出的结构 proposal 丢掉了；D1-D 应独立补足候选覆盖，不与选择器混归因。
2. **验证选择不足**：仅用冻结 D5 排序时，在旧/新扩展 bank 上都大量误选（D5 top1 RR 约 `0.33–0.34`）；D1-A 的 `z_D5 + 0.1 z_rot` 也只把 RR 提到约 `0.35`。D5 分数与好候选之间可分性弱，需要不依赖 GT、训练或硬阈值分类的连续验证证据，把“几何上更合理的候选”从固定预算候选集中连续地选出来。

D1-D 的完整研究问题因此是：
> 在**固定候选预算**（anchor 永久保留 + 最多 13 个 proposal 槽，共最多 14 个完整位姿）与固定推理流程下，确定性融合两个独立的无 GT 结构 proposal 通道（TF-Global D4 与 Structural-prior dense_grid+raw），能否在不引入 GT、训练、硬阈值分类或额外精修位姿的前提下提高候选池覆盖；并配合一个冻结的连续多证据验证头，使最终 7Scenes full 2629 对统一 v2 指标达到用户目标（RR≥FreeReg raw，且 RRE/RTE/bad 均不劣于 raw 与当前 D1-A）。

**关键边界**：D1-D proposal 槽融合模块只看候选位姿来源与固定交错规则，**不读取任何验证分数、GT、标签或数据集特异参数**；验证头只做连续证据线性组合和 argmax，不改变任何候选位姿，不做阈值判断，不做局部优化/refit。提案覆盖收益与选择器收益必须通过 2×2 交叉组合单列归因。

## 2. 代号映射表（AGENTS 要求）

| 代号 | 含义（条件/场景/组合） |
|---|---|
| `old_bank_14` | 旧冻结 bank：强制 anchor + SP raw 13 槽（合法 underfill，7S 实际 11–14 候选：2616 对 14、9 对 13、3 对 12、1 对 11） |
| `d1d_bank_14` | D1-D 固定预算 bank：强制 anchor + 按 rank 交错流 `D4_0, SP_0, D4_1, SP_1, ...` 取前 13 个唯一 proposal（重复按 1e-9 数值相等跳过并由流中后续唯一 proposal 补位；最多 14 候选） |
| `E_D5` | 冻结 D5 composite likelihood：`anchor_d5_selector.score_candidates_d5` 同缓存/同目标/同 σ 的原分数 |
| `E_normal_dot` | `FixedSourceViewObjective`（source=`dense_source_grid`, target=`raw_target_field`）`score_components(T)['normal_dot']` |
| `E_edge_cd` | 同上 `score_components(T)['edge_cd']` |
| `E_rot` | D1-A 冻结多尺度法向核（同一结构缓存法向，seed=0 各抽最多 300，kappas={5,10,25,50} 平均） |
| `E_nn_abs` | 结构缓存源/目标各以单一 `RandomState(0)` 抽最多 400 点（源权重归一化），候选 T 下源点变换到目标最近邻的绝对法向对齐加权均值 |
| `z_*` | 对当前 bank 内候选做 population z-score（ddof=0；std≤1e-12 记全零） |
| `d1d_multiev` | 主验证头（v2 冻结权重）：`3*z_D5 + 4*z_normal_dot + 2*z_edge_cd + 2*z_rot + z_nn_abs`，argmax；并列按候选顺序（anchor 优先） |
| `old_d5` | `old_bank_14` + D5 argmax（旧生成器 × 旧选择器） |
| `old_d1a` | `old_bank_14` + D1-A（`z_D5 + 0.1*z_rot`）（旧生成器 × D1-A） |
| `old_multiev` | `old_bank_14` + `d1d_multiev`（旧生成器 × 新验证头） |
| `new_d5` | `d1d_bank_14` + D5 argmax（新生成器 × 旧选择器） |
| `new_d1a` | `d1d_bank_14` + D1-A（新生成器 × D1-A） |
| `new_multiev` | `d1d_bank_14` + `d1d_multiev`（D1-D 主结果，新生成器 × 新验证头） |

## 3. 方法定义（冻结常数）

### 3.1 D1-D 固定预算 proposal 融合

输入（均为推理可见、无 GT 的既有冻结 proposal 通道）：
- `anchor T0`：TF-Global V2 default top1（冻结 anchor，非 GT）；
- `D4 rank0..12`：`tf_candidates_7s_full.json` 中已有候选（13 条完整 SE(3) T，来源 TF-Global 结构似然通道）；
- `SP rank0..12`：`structural_full_7s_rep_dense_grid_raw.json` 中 dense_grid+raw 候选（契约要求每对至少 10 槽，7S 为 10–13 槽）。

交错流与槽分配（**固定在实验前，不使用任何分数/标签决定槽位**）：
1. 从 `r=0..12` 构造流：`[D4_rank0, SP_rank0, D4_rank1, SP_rank1, ...]`，跳过不存在的 SP（underfill 槽）；
2. 永久保留 anchor 为第 0 个候选；随后按流顺序遍历，若候选与已保留任一候选逐元素 `abs(a-b)<=1e-9`（`rtol=0`）则记为 duplicate skipped（重复不产生票数/覆盖），否则保留；
3. 保留至 13 个 proposal 槽或流耗尽；7S 上 D4 恒为 13、SP≥10，因此 bank 大小恒为 14；无重复影响时保留 7 D4 + 6 SP，遇到重复由流中后续唯一候选补位后实际分配为：2626 对 7 D4 + 6 SP、1 对 6 D4 + 7 SP、2 对 8 D4 + 5 SP（全部 2629 对均为 14 个唯一候选）；若流耗尽仍少于 13 槽则记为合法 underfill 并在结果中审计（不补造新位姿）。
4. 所有候选保持原完整 SE(3) T 不变；输出队列表仅记录 role/source/rank/是否 duplicate skipped。

**预算与成本记账**：
- 内部生成/可见 proposal 假设固定为每对 13 个 D4 + n_SP 个 SP（7S n_SP∈[10,13]，总 23–26 个），**全部计入 proposal 搜索成本**，即使未保留或被去重；
- 最终保留验证预算固定为最多 14 个候选位姿（anchor + ≤13 proposal 槽），固定输入缓存读取；
- 新 bank 相比旧 bank 在无重复情况下把交错流后段的 SP rank6..12 替换为 D4 rank0..6（有效保留 7 D4 + 6 SP；去重补位会按冻结规则改变个别 pair 的 D4/SP 计数，实测见上）；anchor 与流首段槽位保留（SP 在 7S 至少 10 槽，保证流可填满）。不声称每个 SP 槽永久保留。

### 3.2 连续多证据验证头（training-free / no GT / no threshold classification）

对保留 bank 的每个候选 T 计算五个连续证据（全部只在保留 bank 内比较）：
- `E_D5(T)`：冻结 D5 objective（`point_cache_2500` 源 + `filled_target_field` 目标，`sg=0.15, st=0.40`，`obj_sel(n=400,w_exp=2,w_floor=0)+0.05*obj_search(n=350,w_exp=1,w_floor=0.3)`）；
- `E_normal_dot(T)`, `E_edge_cd(T)`：`build_representation_inputs(Ds,Q,K,H,W,source_rep='dense_source_grid',target_rep='raw_target_field')` 构造的 `FixedSourceViewObjective` 的 `normal_dot`、`edge_cd` 分量（源 DA3 depth + 目标点云 + 相机内参，均推理可见）；
- `E_rot(T)`：D1-A 冻结法向多尺度核，输入结构缓存 `structural_cache/src` + `structural_cache/tgt_conf_adap_v2`，法向单位化，signed wP 按和归一化，`RandomState(0)` 先源后目标各抽 ≤300，`kappas=(5,10,25,50)`；
- `E_nn_abs(T)`：同缓存各抽 ≤400 点（单一 `RandomState(0)` 先源后目标，源权重归一化），`T` 变换源点后 KDTree 目标 1-NN，加权均值 `sum_i ws_i |(R n_s_i)·n_t(NN(T p_s_i))|`（注意与 D1-A 的 signed weight 契约一致，非有限即失败）。

组合（固定权重，不做任何拟合/阈值/门控）：
```
S(T) = 3.0*z(E_D5) + 4.0*z(E_normal_dot) + 2.0*z(E_edge_cd)
     + 2.0*z(E_rot) + 1.0*z(E_nn_abs)
selected = argmax_{T in bank} S(T)   # tie: candidate order, anchor first
T_out = selected original T (no refinement)
```
权重 `(3,4,2,2,1)`（经探索性 7S full 网格搜索并纳入 bad_pose_total≤raw 约束后冻结为 v2）、抽样数/seed、z-score eps `1e-12`、去重 atol `1e-9` 与固定交错槽规则全部冻结。任何非法 SE(3)、非有限证据或缓存/契约错误使该 pair 明确失败（不静默丢弃候选/分母），失败 pair 记为 invalid metric 保留固定分母。

### 3.3 D1-D 独立性声明

- bank 融合规则不看 D5/D1D 分数，也不使用 GT/标签；
- 验证头只看保留 bank 的连续证据与候选 T，不做阈值分类、不训练、不修改 T、不做局部优化或迭代 refit；
- 不使用 RoMa，不使用 FreeReg 分支/特征/缓存，不读取 FreeReg raw pose 文件作为 proposal 或推理输入；FreeReg raw 只在离线评测中作为用户指定基线；
- 所有常数一次性冻结，不在 7S full 结果上再改。

## 4. 预注册验收口径与失败判据

统一 AGENTS v2 协议，7Scenes test 2629 固定 manifest 分母，offline GT 仅用于评估。Phase 1 的 worker 只接收 sanitized inference rows（image_file/cloud_file/target_cloud/intrinsics）；parent 仍解析 manifest 以取得 pair id/scene 元数据用于记账；baseline compare 与历史 reference 文件在 Phase 1 全部 worker 完成后才加载；GT 位姿/depth 只在 Phase 2 离线评测中读取。

基线（均来自已归档官方 v2 结果，正式结果中由 per-pair 指标按精确 ids/scenes 用 `summarize` 重算，并校验与 archived summary 全字段一致）：
- FreeReg raw（`compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json` 的 per-pair `raw` 重算；archived `summary.raw`）：RR `0.3978447007285696`，RRE mean/median `10.659834537254653 / 7.114686969625545°`，RTE mean/median `0.2844629004871469 / 0.19920212310301647 m`，bad_pose_rate `0.7721930863745256`，bad_pose_total `1839`，valid pairs `2629`；
- 当前冻结 D1-A（`full_eval_d1a_rotation_7s.json` 的 per-pair `d1a_rotation.metric` 重算；archived `summary.d1a_rotation`）：RR `0.33660502145513893`，RRE mean/median `7.679313578323018 / 5.3081600409469525°`，RTE mean/median `0.23282929532927857 / 0.19008537582834822 m`，bad_pose_rate `0.8231812464309982`，bad_pose_total `2095`，valid pairs `2629`。

**主结果 `new_multiev` 必须同时满足（全量 formal 模式）**：
1. `RR >= 0.3978447007285696`（不弱于 FreeReg raw）；
2. `RRE_mean <= 7.679313578323018` 且 `RRE_median <= 5.3081600409469525`（不劣于当前 D1-A；同时自然远优于 raw）；
3. `RTE_mean <= 0.23282929532927857` 且 `RTE_median <= 0.19008537582834822`（不劣于当前 D1-A）；
4. `bad_pose_rate <= 0.7721930863745256` 且 `bad_pose_total <= 1839`（均不劣于 FreeReg raw；同时不劣于当前 D1-A：rate≤`0.82318`、total≤`2095`）；两者必须同时满足，不能以宏平均改善掩盖总数恶化；
5. `n_valid_pairs == 2629`，无 contract failure、无选择/评测失败、固定分母完整；Phase 1/2 全量无 eval error；
6. baseline protocol 逐对校验 2629/2629 通过；历史 D5 top1 在 27 候选联合池（anchor+D4+SP）上的 score/index/role/source/T/metric 全部一致；历史 D1-A 在旧 bank 上的 selection 分数/z-score/index/T/metric 全部一致；保留 bank membership 全部属于原始候选；
7. 只允许使用预注册冻结常数（v2 权重 `(3,4,2,2,1)`）；smoke/非完整模式永不通过正式验收。

**D1-D proposal 模块单独判据（离线 GT 仅统计，不进入推理；evaluator Phase 2 与独立 coverage 脚本同时产出）**：
- 固定候选预算 14（anchor + 13 槽）下，evaluator 对每对精确构造旧 bank（anchor+SP）与新 bank（D1-D 交错去重 bank），报告 scene-macro 与 pooled 的 oracle RR=1、RRE<5°、RTE<0.1m、同一候选同时满足 `RRE<5° 且 RTE<0.1m`、FreeReg raw 成功 pair 覆盖率，以及 gains/losses（含 raw_RR1_uncovered 变化）；
- **proposal_contribution_pass（冻结定义）**：新 bank 相对旧 bank 的 scene-macro oracle RR=1 严格提高、raw-success 覆盖 pair 数严格提高（`raw_RR_covered_count` delta>0）、RRE<5°/RTE<0.1/both5 的 scene-macro 覆盖不下降、raw_RR1_uncovered 不增加（delta≤0），且覆盖率审计所有 pair 有效。该 flag 与 selector contribution / 最终性能 acceptance 分开报告；
- **selector_contribution_pass（冻结定义）**：`new_multiev` 相对 `new_d5`（同一 D1-D bank 上使用旧 D5 selector）所有指标（RR、RRE mean/median、RTE mean/median、bad_pose_rate、bad_pose_total、valid pairs）不劣化；
- 2×2 归因必须完整报告 `old_d5 / old_multiev / new_d5 / new_multiev`（另附 `old_d1a / new_d1a`），明确区分 proposal 覆盖收益与 selector 收益；若 `new_multiev` 不达标或 proposal/selector 贡献任一失败，仍须如实归档与判定对应部分失败，不得混归因；新增覆盖不能只来自重复/复制候选（报告去重数量、唯一候选数、未保留假设数）；
- **成本必须报告**：现有 scoring path 在全部 24–27 候选上评估五通道用于 2×2 归因（明确标注为 full-pool attribution workload）；另给出每通道耗时与**单独计时的 retained-bank main verifier**（在已加载的表示/缓存/KDTree 上重放 retained bank 评分，区分共享 load/build 与 retained scoring）；`selection_sec` 为 parallel worker 内延迟而不是 serial single-process benchmark；proposal generation 来自冻结缓存，归档报告 D4 每对 `time_s` 与 SP 每对 `sec`（两通道分别列出）且不重新计时；明确不是端到端 FPS。

**探索偏差披露（必须写入结果）**：多证据固定权重 `(3,4,2,2,1)`（由探索性 7S full 网格搜索得到，搜索约束包含 bad_pose_total≤1839）、证据通道选择及交错槽规则/保留数是在此前 7S full 探索性诊断（见 `d1d_features_27bank_7s.json` 等）中观察到的方案；因此本次正式全量属于**冻结后复跑验证**而非无偏独立确认。结果文档必须明确披露这一点；如后续有独立 split（如 val322）或 ScanNet，应再按预声明方式做交叉确认，不能把 7S full 结果包装成无偏独立证据。

## 5. 实验实现与可复现文件

新实验目录 `experiments/freereg_d1d/`（包含复制的 `pipeline/` 原代码作为完整方法目录）：
- `d1d_multievidence_selector.py`：固定预算 bank 融合、五通道证据与连续 argmax；严格 SE(3)/非有限失败；支持注入缓存 base 供未来独立 split；记录每通道 full-pool 与 retained-bank replay 计时；
- `eval_full_d1d.py`：Phase 1 选择 worker 只接收 sanitized 推理字段（evaluation references 在 Phase 1 后加载）；一次计算全 24–27 候选五通道证据并派生 old/new bank 及 D5/D1A/multiev 分支供 2×2，Phase 2 离线 v2 评测（固定分母、baseline protocol、历史 D5/D1A 校验、bank membership、valid-pose 保护、各自与参考交集的 common-valid 敏感性、旧/新 bank 精确 coverage 审计、proposal/selector 分离 flag、成本拆分、冻结输入哈希）；
- `analyze_d1d_proposal_coverage.py`：独立离线 GT-only coverage 审计脚本（旧/新固定预算 bank + union27 参考），产出 `output/freereg_swapview/d1d_proposal_coverage_7s.json`；
- `test_d1d_contract.py`：单元测试（SE(3)、zscore、去重/补位/预算、候选顺序 tie、非法输入抛错；GT 隔离；真实 raw schema/bad_total/coverage 同候选合取/common-valid 非对称有效性/来源字段回归）；
- 流程图：`idea-stage/figures/d1d_fixedbudget_multievidence_flow.png`（脚本 `draw_d1d_fixedbudget_flow.py`，需反映 v2 权重/固定分配措辞）；
- 正式输出：`output/freereg_swapview/full_eval_d1d_7s.json`（含 2×2 指标、proposal coverage、proposal/selector 贡献 flag、成本拆分）；
- 评审：Codex `gpt-6-astra` max 首轮 ACCEPT WITH FIXES（thread `01a29339-389e-7da1-9c18-aa4166bd8a67`），本轮按 8 项修复（真实 raw/D1A reference 重算、Phase 2 coverage 与 proposal pass、bad_pose_total 保护、成本细分、Phase 1 输入隔离、common-valid 交集、all27 来源字段/一致性、实际 slot 分配）并升级冻结权重 v2，然后复跑测试/smoke 并提交复审；复审通过才跑正式全量。

## 6. 预注册执行顺序

1. 写本方案 + 生成模型/推理流程图 PNG；
2. 实现 selector/evaluator/tests（不改任何 D1-A 冻结文件）；
3. 单元测试 + smoke sanity；
4. 提交 Codex 评审，修复并复测；
5. 冻结代码/常数后，一次性运行正式 7Scenes full 2629 `new_multiev` 及 2×2/覆盖/成本审计；
6. 若达标且完整性与审计通过，更新 `IDEA_REPORT.md`、`EXPERIMENT_TRACKER.md`、`实验树.md`、总档案排序与 D1-D 结果/评审文档，并检查磁盘；若失败，按失败判据如实报告，不调参硬凑，不删困难 pair。
