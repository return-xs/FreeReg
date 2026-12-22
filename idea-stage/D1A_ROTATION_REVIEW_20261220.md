# D1-A 评审与修复记录（2026-12-20）

## 研究动机
Anchor-D5 冻结候选 bank 在 7Scenes 只切换 44/2629 对、RRE 7.743°（相对 TF-Global V2 8.279° 改善有限）；D5 对候选旋转质量区分弱。方向一 D1-A 要求在冻结 anchor+SP bank 内只选原始完整 T、不改输出、不硬筛选、无 GT/无训练/无阈值分类，在 RR/RTE 不劣化前提下优化 RRE。提出多尺度法向取向证据：缓存法向单位化、seed0 子样300、κ={5,10,25,50} 等权核 `E_rot`，候选内 zscore 组合 `z_D5+0.1 z_rot`，argmax original T。

## 第一轮评审（`gpt-6-astra` max；thread `01a2923c-08f9-7ee1-a806-0fd427ce7a92`）
- Verdict: **REJECT**（可保留建模，不能放行正式全量验收）。
- 关键问题：
  1. CRITICAL：在 7S/SN 全量冻结特征上扫规则族/权重（450 组合、5 条通过规则）并选 λ=0.1，属探索性选择偏差；同数据复跑不能作独立泛化确认。要求完整归档搜索空间/全部结果/五条规则/选择过程，并需要真正未参与规则选择的确认证据。
  2. MAJOR：`acceptance_pass` 未包含 complete/full-mode/protocol；契约失败可能 acceptance true。
  3. MAJOR：D1-A 新通道失败会抹掉有效 T0，破坏对照有效位姿组成。
  4. MAJOR：已识别 SP 契约失败未传播为 pair invalid。
  5. MAJOR：全失败/空指标会在保存诊断前崩溃。
  6. MAJOR：冻结 bank 身份未校验（variant/input hashes/reference T0/cache/code versions）。
  - MINOR：signed 权重语义/数值病态检查、RNG 顺序与核不变性描述、PNG 依赖边。

## 修复（工程项 v2）
- 探索归档：`archive_d1a_rule_search.py` 完整重算 450 组合输出 `output/freereg_swapview/d1a_rotation_exploration/all_rule_search_results.json`；复制脚本/日志/特征文件（sha256 记录）；文档明确全量 7S/SN 为探索性、非确认性。
- 独立确认：`D1A_VAL_CONFIRMATION_PLAN_20261220.md` + `figures/d1a_val_confirmation_flow.png` + `run_d1a_val_confirm.py`；7Scenes val322 与 test 2629 pair/image/cloud 零交集，GT-free 构建 caches/新 TF-Global V2 anchor/SP，冻结 selector 单次评测；验收同时包含 vs T0 与 vs new baseline 非劣化；预先固定通过/失败/错误表述。
- Evaluator v2：`metric_checks_pass` 与 `acceptance_pass` 分离（full+complete+protocol+historical/bank+metric checks）；joint checker `check_d1a_joint_acceptance.py` 校验两报告 selector_contract/代码 hash/环境一致；D5/T0 与 D1A 分支隔离；SP 契约失败置 invalid metric 保留固定分母；空指标安全（checks false, delta null）；固定 dense_grid+raw、approved input sha256/历史 T0 分数/index/T/metric 校验与 bank 成员校验；输出 valid loss IDs/逐 scene/共同有效敏感性；signed 权重 near-cancel guard 与 metadata；single RandomState(0) 顺序与核描述修正；PNG 补真实依赖边；单元测试 `test_d1a_rotation_contract.py` 全通过（含 tamper-detection/分支隔离/坏契约/空失败路径/批准输入哈希）。
- 7S/SN 正式输出：evaluator v2 重跑结果与探索数值一致，`evaluation_complete=True`, 0 eval errors, 0 contract failures, baseline protocol passed, historical T0 & bank checks passed, common-valid passed, acceptance_pass=true（见结果文档）。

## 第二轮评审（delta，thread 同上）
- Verdict: **ACCEPT WITH FIXES**：认可研究动机与单次 val 确认方案；确认上一轮 2–6 与 minor 项已修复；指出剩余：
  1. MAJOR val322 尚未真正接入 evaluator/manifest/cache base、baseline protocol 检查与历史参照表述；
  2. MAJOR 联合验收未校验共同 method fingerprint；当时 full/dev56 报告 hash 与最新文件不匹配；缓存 builder 版本差异与跳过已有文件问题；
  3. MAJOR val 计划弱化 vs baseline 验收（已修为与 T0 同样非劣条件）；
  - MINOR 全 invalid 测试传错对象、归档 bad_pose_rate 定义含 RR==0、val 流程图缺依赖边/anchor metadata stage2_top 不一致。
- 修复中：val evaluator wiring（manifest/cache base/approved hashes/cache manifest/cache base 校验/optional T0 reference）、joint fingerprint checker、归档 bad_pose 修正、测试修正、val 图重画、anchor meta 统一、冻结文件 hash；待 val 单次评测后复评。

## 第二轮剩余项修复与 val 确认结果
- val 接入（MAJOR1）：`APPROVED_INPUTS` 增加 `7scenes_val_confirmation`（322 对，noncanonical manifest 允许、require_reference_t0=False、require_baseline_compare=True）；evaluator 支持 val pairs/独立 cache_base（`make_d5_objectives(base=)`、`load_rotation_normals(base=)`）、`--cache-manifest/--cache-base` 与 490 文件 sha256 校验；独立用官方 `eval_agreement_v2.eval_ours_pair` 生成 val baseline compare JSON 并做 protocol 检查；明确 val 无历史 T0 参照来源为 same-bank D5 top1（状态 `not_applicable_new_split`）。
- method identity/联合验收（MAJOR2）：`check_d1a_joint_acceptance.py` 校验两份报告 selector_contract（lambda/kappa/subsample/versions 等 exact）、code_fingerprints 与当前文件 hash 一致、两报告间 contract/代码/版本/环境相同；tamper 测试通过。最终代码冻结后 7S/SN/dev56 重跑，输出 hash 与当前文件一致；joint_acceptance_pass=True。缓存 builder 对已有文件做 keys/shape/finite 验证；cache_manifest 记录参数/环境/文件哈希；历史 test archive 与当前 builder 的 wP 差异与来源不确定性已在计划/结果披露，不称字节级同实现。
- baseline 验收（MAJOR3）：val 计划与 evaluator 均要求 vs 新 baseline 的 RR/RRE mean+median/RTE mean+median 非劣与 valid 保护；实际结果全部 checks true。
- minor：全 invalid 测试对象修正；归档 bad_pose 改为 RRE>=5 或 RTE>=0.1；val 图依赖边重画；anchor metadata `stage2_top=4` 统一；val 计划披露 tfopt_dev 历史用途；测试新增 val approved input/cache manifest/tamper 检查全通过。
- val 正式结果（单次）：evaluation_complete=True, 0 eval/contract/D1A failures, baseline protocol passed (322/322), bank membership passed, common-valid 322/322 passed, acceptance_pass=True, failed_checks=[]；D1-A vs T0 ΔRR +.005054、ΔRRE −.047701/−.084010°、ΔRTE −.001140/−.000601 m、bad −2；vs baseline ΔRR +.006934、ΔRRE −.920105/−.095936°、ΔRTE −.013360/−.002122 m、bad −5；anchor310/SP12 vs T0 317/5，switches9（7 RRE better/2 worse, RR 2/0）；最坏 scene redkitchen ΔRRE +.014607°/ΔRTE +.000399m。结论按预声明：冻结 D1-A 在未参与规则选择的 7S val322 上单次独立确认通过；7S test2629/SN test551 仍为探索性，不称已独立确认 ScanNet/双数据集。详见 `D1A_VAL_CONFIRMATION_RESULTS_20261220.md`。

## 第三轮最终复核（val 结果提交后）
- Verdict: **ACCEPT**（thread 同上）：研究动机成立；未发现阻断结论的 CRITICAL/MAJOR；认可冻结 D1-A 在未参与规则选择的 7Scenes val322 上通过单次预声明验收，以及限定边界表述。
- 独立复核：9 项功能测试通过（失败隔离/空指标/契约/身份篡改）；490 缓存 hash 全部一致；smoke/7S/SN/val 四份报告 selector_contract、code_fingerprints、版本、环境一致且匹配当前文件；val manifest/cache base 独立、baseline protocol 322/322、T0 无历史参照状态明确；644 次 T0/D1-A 输出均精确为原 bank 成员，组合分数/argmax 一致；固定分母、scene 宏平均、共同 valid 与 switch 统计一致；无 GT 评分、无训练、无质量阈值分类、原 T 输出契约保持成立。
- 剩余非阻断 MINOR（未改冻结代码/不重跑正式 val）：(1) val 计划当时“历史 T0 参考”旧措辞与 evaluator 通用 `t0_reference` 文案仍偏历史参照；结果与结构化状态明确为同 bank 重算 T0、val 无历史参照；(2) cache_manifest 有参数/环境/产物 hash 但无 builder 源码 hash，已有缓存复用检查未核对 `tr` 形状（本次 val 缓存为全新构建且 490 文件 hash 已锁）；已追加事后审计 `output/freereg_swapview/d1a_val_confirm/cache_builder_source_audit_POSTHOC.json` 且不改冻结产物，不声称完整归档生成器版本；(3) val 流程图已重画准确依赖边并在底部明确 vs T0 RRE strictly improved；(4) 测试返回字段文案已改为总验收检查不通过。均不影响已接受的冻结 val 结论；保留原冻结结果未重跑。
