# Anchor-D5 粗姿候选契约外部评审与修复记录（2026-12-20）

## 评审路由与身份

- 目标 reviewer：Cross-model Codex MCP `gpt-6-astra`，reasoning max。
- 实际可用性：本机 Codex ChatGPT 账号对 `gpt-6-astra`、`gpt-6.1-sol`、`gpt-6.2-sol`、`gpt-5.2`、`gpt-5.2-codex`、`gpt-5.1-codex-max` 返回 `model is not supported when using Codex with a ChatGPT account`；`~/.codex/models_cache.json` 列出的可用模型为 `gpt-6-luna`、`gpt-5.6-terra`、`gpt-5.6-luna`、`gpt-reserve`。本次改用同族可用最高模型 **`gpt-6-luna`，reasoning max**，通过 `mcp__codex__codex` 提交，实际返回 identity/threadId：`01a29158-630e-76b0-8d6d-bc65a485abdb`。此替换是工具可用性所限，明确记录，不声称是 `gpt-6-astra`。
- 提交内容：计划 `ANCHOR_D5_COARSE_CONTRACT_PLAN_20261220.md`、流程图 `figures/anchor_d5_flow.png`（脚本 `draw_anchor_d5_flow.py`）、代码 `experiments/freereg_swapview/anchor_d5_selector.py`、`eval_full_anchor_d5.py`、`structure_representations.py` 目标场构造语义，以及正式全量主结果/消融/敏感性数字；含“研究动机”、失败诊断、候选契约与 GT/训练约束。

## 评审结论

**ACCEPT WITH FIXES**。评审确认：
- 研究动机与候选契约成立，针对旧选择头忽略平移、槽位投票放大错误簇、无可比评分与无安全锚点；
- 默认分支冻结输出作为锚点 **不构成 GT 泄漏**（只要它由输入产生、未用评测 GT 筛选），GT 只在离线算指标；但方法应定位为 **baseline-anchored reranker**，不能宣传为独立于 TF-Global 的新配准器；主配置 SP 切换 44/2629、8/551 对，收益继承锚点为主，需披露。
- `build_target_filled_representation(Q,K,H,W)` 只使用目标点云/内参/D1–D3，不依赖 anchor、候选 T 或 GT；
- 选择路径没有显式 GT 读取；tie-break anchor 优先、`--no-anchor`/`--include-d4` 语义基本正确；无训练/无阈值分类/无数据特判/含研究动机声明；`solve_continuous` 的 D5 组合公式与 selector 常量一致。

## 评审发现与逐项修复

| 严重度 | 评审发现 | 修复（最终代码） |
|---|---|---|
| MAJOR | 锚点 archive 只由外部信任；`_anchor_meta` 被丢弃，未验证默认配置/版本/指纹 | `eval_full_anchor_d5.py`：验证 anchor meta `config=='TF_GLOBAL'`、`target_dir=='structural_cache/tgt_conf_adap_v2'`、`complete=True`、`n_pairs==记录数`；记录 `anchor_meta` 与 anchor/SP/D4/baseline-compare 的 sha256/bytes；写入结果 meta 与 `anchor_d5_full_checks.json`；anchor 仍来自冻结默认输出（不新增 pin，不隐藏来源）。 |
| CRITICAL | 非有限候选分数被 `-inf` 静默排除，可能仍选其他候选/产生 NaN | `anchor_d5_selector.py`：任一候选 SE(3) 或 D5 分量/总分非有限直接 `raise`，该 pair 失败，绝不静默缩池；输出前不再做 NaN 替换。 |
| MAJOR | selector 未自行验证 SP/D4 候选 SE(3) | selector 内统一 `_valid_se3(T)`（4×4、finite、齐次行、正交、det≈1）；所有 bank 候选统一验证；unified candidate invalid 则失败。 |
| MAJOR | `evaluation_complete` 不等于成功验收；metric 非法分支未加入 eval_errors | `eval_full_anchor_d5.py`：`valid_metric=False` 现在追加 `eval_errors`；新增独立 `acceptance_pass=all(checks)` 与 `acceptance_failed_checks` 写入 meta/top-level/print；`evaluation_complete` 仅表示完整执行/协议/契约门控，与验收分离。 |
| MAJOR | 计划承诺 anchor-only 消融但 CLI 不可运行 | 新增 `--anchor-only`（仅 anchor 候选，不需要 SP 文件；冲突校验）；主/扩展/消融均检查 `anchor_only_identity_ok`（逐对精确等于 archive T）；新增全量/ dev56 anchor-only 结果，identity 全 True、指标逐项等于 baseline。 |
| MAJOR | D5 parity 未逐候选校验 | 新增 `experiments/freereg_swapview/validate_anchor_d5_parity.py`，对 dev56 56 对全部候选直接重建 `ContinuousObjective` D5 公式（显式 n_eval/w_exp/w_floor、sg=.15、st=.40、+0.05）并对比 selector 分数：`passed=True, max_abs_score_diff=1.3878e-17`；输出 `anchor_d5_parity_dev56.json`。 |
| MAJOR | SP underfill 合法范围未强制 | 在 evaluator 增加固定契约 `MIN_SP_SLOTS=10`（基于全量 10–13 合法槽位观察，不改阈值分类）；低于 10 槽记 contract failure；不删 pair/不缩分母；结果 0 contract failure。 |
| MINOR | 文档/流程图存在性未在评审中核验；worker 冗余参数；结果写文件非原子 | PNG 已生成并在本记录/结果文档引用；清理 worker `manifest_path` 冗余参数；结果 JSON 改同目录 `.tmp` + `os.replace` 原子写；selector 显式传 `sg/st`。 |

## 修复后复跑

全部主配置/扩展/消融/anchor-only 在最终代码（`D5_SCORER_VERSION=anchor_d5_common_tfglobal_v2_v2`）上重跑：
- 主配置 7S/SN、另两个 SP representation、Anchor+D4+SP、anchor-only：`evaluation_complete=True`, `n_eval_errors=0`, `baseline_compare_status=passed`, `contract_failures=0`, `acceptance_pass=True`；指标与修复前完全一致（非有限检查/SE(3) 检查/原子写不影响有效候选结果）。
- SP-only 消融：`evaluation_complete=True`（运行完整），`acceptance_pass=False`（五项 non-weaker 全 false），按预期标记为失败消融。
- anchor-only：7S/SN/dev56 `anchor_only_identity_ok=True`，RR/RRE/RTE/bad/lt5/lt10 与 TF-Global V2 baseline 完全一致，证明锚点身份与 baseline 协议。
- 汇总 `output/freereg_swapview/anchor_d5_full_checks.json` 记录 14 个 run（含 dev56 主与 anchor-only）的完整门控与 acceptance 状态。

## 遗留披露（不要求放弃方向，但论文必须写）

1. 方法定位为 default-branch-anchored reranker，不是独立新配准器；SP 选择比例低（44/2629 7S、8/551 SN）；收益主要来自少数 SP 替换且依靠锚点保底。
2. archive 锚点冻结输出与当前 py3.8 重跑 D4 候选存在环境差；同环境 current-top1 锚点敏感性低于 archive 基线（见结果文档 §2）。正式对比表对应冻结默认分支输出作为锚点，必须同页披露。
3. 相机链 P0 未闭合、proxy≠D3；dev56 是 full7S 子集非独立确认；计时仅选择器评分归档分量，不宣称端到端 FPS。
4. D5 parity 仅在 dev56 56 对/全部候选上校验；全量同一代码路径与同常量，未对 2629×14 逐候选重复 parity（运行自检选点/缓存形状/有限性已覆盖）。


## 用户重新登录 Codex 后的 gpt-6-astra max 复评（最终）

- 状态：用户重新登录 Codex 后，`mcp__codex__codex` with `model='gpt-6-astra', model_reasoning_effort='max'` 已可用；对最终修复版（含 n_pairs 必需校验与 v2 重跑）提交 delta 评审（只读小文件，含 `ANCHOR_D5_REVIEW`、代码、`anchor_d5_parity_dev56.json`、`anchor_d5_full_checks.json`）。
- 返回 threadId：`01a29168-323b-7ab1-a799-ca493cecb1f8`。
- 最终 verdict：**ACCEPT**。
- 评审要点：未发现影响本次正式结果的关键 bug；修复与汇总一致；必须保留 reranker 定位、低 SP 切换率、archive/current 环境差与非端到端计时披露；锚点仅保证 **D5 分数不下降**，不能宣称逐对或跨环境真实指标不退化；所审增量满足无训练、GT 不参与选择、冻结参数、连续评分+argmax；SE(3) 数值容差和槽数合法性检查不属于位姿质量阈值分类；全量分母与 RR/RRE/RTE 要求均保留、没有收窄研究问题；parity 与 anchor-only identity 通过，`anchor_d5_full_checks.json` 支持两数据集相对冻结默认基线的既定指标验收（实测结论、非普适保证）。
- 说明：此前最初尝试 `gpt-6-astra` 被账号 model gate 拒绝，先使用同族可用 `gpt-6-luna` max 获得 ACCEPT WITH FIXES 并完成全部修复；重新登录后已由 `gpt-6-astra` max 复评 ACCEPT，最终身份与结论以本节为准。
