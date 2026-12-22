# 粗位姿候选契约重构：TF-Global 默认锚点 + 公共 D5 连续似然选择（2026-12-20）

## 研究动机

全量 7Scenes/ScanNet 实验表明：SP 候选 + `rot_cluster10` rotation-only 槽位共识在 RRE<5 覆盖上略升，但 RR/RTE/bad 明显退化（7S RR .284–.285 vs TF V2 .329；SN RR .424–.447 vs .619）。根因在**候选契约与选择头**而非 D1–D3 结构场：

1. SP 候选按固定源视角 proxy 生成，D4 候选按 TF-Global D5 composite 生成，二者打分尺度/语义不可比；旧选择头完全忽略平移、只看旋转槽位；
2. 同旋转多槽（refinement/init 重复）按槽计票，错误旋转簇可压过正确候选；
3. 选中的 SP 候选常低 RRE 但平移错误；当被选比例为 ~50% 时，RR 从基线明显下降；
4. 选择结果没有把默认 TF-Global V2 粗位姿作为安全锚点，导致任何错误切换都直接损伤 RR/RTE。

目标：回到粗位姿选择/候选契约本身，定义统一的**默认锚点 + 公共 D5 全 6DoF 连续似然评分 + argmax 选择**契约；不训练、无 GT、无硬阈值分类、不加新的平移精化，并在全量 7Scenes/ScanNet 上使 RR、RRE、RTE 不弱于 TF-Global V2 默认配置（同时报告 RRE<5/<10、median、bad、RTE median）。

## 候选契约（冻结）

输入同一 pair 的源 DA3 depth / target cloud 及既有结构场：

- **锚点候选 A**：TF-Global V2 默认粗位姿 top1（默认分支输出；全量评测中读取冻结默认输出 `TF_GLOBAL_CONF_ADAP_V2.json` 的 `T`，它不是 GT；在真实系统里由默认分支运行产生）。A 必须永久保留在候选集合中，顺序第一（并列时优先保留默认锚点）。
- **提议候选 P**：Structural-prior v2 representation 分支输出（本轮主配置 `dense_grid+raw`，13 槽；合法 underfill 按实际槽数）的完整 pose 集合；每个候选须为有效 4×4 SE(3)，记录 rank/group/来源；不同槽不再作为投票票数。
- （可选消融）D4 13 槽候选可加入候选 bank，用同一公共评分重打分；主契约不依赖它们，避免用同一默认方法的环境变体混入。

**公共评分契约（完全复用冻结 TF-Global D5 composite，无新超参）**：
- 结构表示读取 D5 分支声明的 `point_cache_2500` 源与 `filled_target_field` 目标（`structural_cache/src/<image>.npz`、`structural_cache/tgt_conf_adap_v2/<cloud>.npz`），与 TF-Global D5 相同；
- `obj_sel = ContinuousObjective(Ps,NPs,wPs, Pt,NPt,wPt, n_eval=400, w_exp=2.0, w_floor=0.0)`
- `obj_search = ContinuousObjective(..., n_eval=350, w_exp=1.0, w_floor=0.3)`
- 对每个候选 `T_s2t`，令 `x=[rotvec(T[:3,:3]), T[:3,3]]`，公共分数
  \[
  S_{D5}(T) = \mathrm{obj\_sel.score}(x) + 0.05\,\mathrm{obj\_search.score}(x)
  \]
  默认 `sg=0.15, st=0.40`，与 TF-Global `solve_continuous` 的 D5 打分相同。
- 该分数包含完整旋转+平移几何似然；对候选逐个独立评分，不按槽求和、不做 rotation-only 共识、不设阈值分类。

**选择契约**：
\[
T_{\mathrm{out}} = \arg\max_{T \in \{A\}\cup P} S_{D5}(T)
\]
并列时按候选顺序取最先（锚点优先）；输出选中的原始 T，不做额外平移精化/不修改候选。无 GT/无训练/无阈值分类；每对记录全部候选得分、有效位、选中来源/index、分数与运行时间。若 A 分数最高则输出与默认配置相同位姿。候选无效/缺失时保留固定分母并标记该对 invalid（不静默缩池；合法 underfill 记录）。

## 架构改动对比旧配置

| 项目 | 旧 `rot_cluster10`（SP+D4） | 新默认锚点 + 公共 D5 契约（Anchor-D5） |
|---|---|---|
| 候选组成 | D4 13 + SP 13 | TF-Global default top1 锚点 + SP 13（可选 D4 消融） |
| 每候选评分 | 仅旋转两两角度与槽位 Gaussian 和 | 冻结 TF-Global D5 full 6DoF 连续似然（旋转+平移） |
| 槽位重复影响 | 重复计票，错误簇可放大 | 逐候选 max，重复槽无票数增益 |
| 安全锚点 | 无 | 必须有默认 TF-Global V2 粗位姿 A |
| 输出 | 选中槽位原 T（常平移错误） | argmax 候选原 T（含锚点兜底） |
| 新增超参数 | σ=10° | 无（全部取自冻结 TF-Global D5 默认） |

## 实验设计与验收

- **数据**：dev56（56 对，7 scene×8，开发诊断）与全量 7Scenes test 2629 对/7 scene、ScanNet test 551 对/31 scene（固定 manifest 分母；不删 pair）。
- **对比基线**：冻结 `TF_GLOBAL_CONF_ADAP_V2.json` 在同 evaluator 中重算，并用 `compare_*_conf_adap_v2.json` 全量逐对校验协议（全量模式必须 2629/2629、551/551 passed）。
- **主方法配置**：`Anchor-D5` on `dense_grid+raw` SP 候选（13 槽，实际 10–13）；候选池来自已冻结全量 SP 文件，不重新训练/不生成新候选。
- **消融/诊断**（同代码同环境）：
  1. `anchor-only`：只输出锚点（应逐对等于 TF-Global V2 baseline，验证协议与锚点身份）；
  2. `SP-only D5 max`（去锚点，仅 SP 候选）：诊断锚点安全作用；
  3. `anchor+SP D5 max`（主方法）；
  4. 可选 `anchor+D4+SP D5 max`：检查 D4 候选加入是否进一步改善；
  5. 记录每对锚点被选/SP 被选次数、分数差、选中来源与全部候选得分。
- **成功判据（全量两数据集都必须满足）**：
  - `evaluation_complete=True`、`n_eval_errors=0`、baseline protocol passed、0 contract failures；
  - 主要指标 RR ≥ TF-Global V2 baseline RR；
  - RRE mean ≤ baseline RRE mean 且 RRE median ≤ baseline RRE median（RRE 不弱于基线）；
  - RTE mean ≤ baseline RTE mean（RTE 不弱于基线）；
  - 同时报告 RRE<5/<10、bad、RTE median；不调任何新参数。
- **诚实性/限制**：锚点是默认分支输出（非 GT）；输入候选池是既有冻结表示的全量候选；全量 7Scenes 含 dev56 的 56 对；结果报告需披露 anchor 读取（默认分支已在系统内）及不使用 GT 进入选择；计时只报选择评分/归档分量，不称端到端 FPS；D4/SP 底层无训练、无 RoMa、无 FreeReg 缓存；P0 相机链仍未闭合；dev56 探索与全量确认分开说明。

## 文件与产物

- 方案/图：本文件、`idea-stage/figures/anchor_d5_flow.png`
- 代码：`experiments/freereg_swapview/anchor_d5_selector.py`、`eval_full_anchor_d5.py`
- 诊断/结果：`output/freereg_swapview/full_eval_anchor_d5_{7s,scannet}.json`、`anchor_d5_dev56.json`；文档 `idea-stage/ANCHOR_D5_COARSE_CONTRACT_RESULTS_20261220.md`


## 正式执行结果（2026-12-20）

- 全量 7Scenes(2629)/ScanNet(551) 已在冻结代码上完成；主配置 `Anchor-D5 dense_grid+raw` 与另外两个 SP representation 的 RR/RRE mean/median/RTE mean/median 全部不弱于 TF-Global V2，`evaluation_complete=True`, 0 eval errors, baseline protocol passed；详见 `ANCHOR_D5_COARSE_CONTRACT_RESULTS_20261220.md`、`output/freereg_swapview/full_eval_anchor_d5_{7s,scannet}.json`、`anchor_d5_full_checks.json`。
- 消融：anchor-only identity 7S/SN/dev56 all True 且指标等于 baseline；SP-only 全面退化；Anchor+D4+SP 扩展进一步改善；同环境 current-top1 锚点敏感性见结果文档限制 §2（低于 archive 基线，已披露）。
- 外部评审（`gpt-6-luna` max，thread `01a29158-630e-76b0-8d6d-bc65a485abdb`，ACCEPT WITH FIXES）后完成修复：严格 SE(3)/非有限分数失败、acceptance_pass 独立、anchor-only CLI、anchor meta/指纹与 MIN_SP_SLOTS=10、D5 parity 校验（56 对 max diff 1.39e-17）、原子写；所有正式 run 重跑，详见 `ANCHOR_D5_REVIEW_20261220.md`。
