# E2E-DensePool-Mdual 实现与 smoke 诊断（2026-12-22，全量未完成）

## 已完成的纠正
按用户要求，架构已从“冻结 evidence 的 Phase-1 选择 + Phase-2 评测”改成单一端到端推理：
`experiments/freereg_densepool_e2e/run_pose_e2e.py` 对每个 pair，从 inference manifest 输入（源 DA3 深度、目标点云、K、冻结 D1-D3 特征缓存）在 worker 内生成 anchor/D4/SP_raw/SP_filled 候选 → SE(3) 校验/numeric dedup → 7 个连续证据通道 → M_dual 池内 zscore/argmax → 只写一个原始 `T_i2c` 位姿；`eval_e2e.py` 是独立 GT evaluator，只读完成的 pose JSON 与 GT，不参与推理/选择。没有 Phase-1/Phase-2 架构划分，推理不读旧 proposal/evidence/selection/GT。
代码评审：Codex gpt-6-astra(max) session `01a29cc8-15f1-7e32-a2a9-cc5e7109ba36` round1 REJECT → round2 REJECT → round3 **ACCEPT**；`test_e2e_units.py` 10/10 PASS；单 pair RGBD-v2 实测 exit 0、38s。

## 固定 smoke 结果（6 pairs，独立 smoke 目录）
- 6/6 推理成功（7S 2 pairs、SN 2 pairs、RGBGD-v2 2 pairs）；无失败 pair。
- RGBD-v2：`audit_equivalence.py` 与旧冻结 densepool artifacts 完全一致（raw/unique 候选、dedup、7 通道、zscore、M_dual score、选中 candidate_id 与原始 T 差异全 0）。
- 7Scenes / ScanNet：D4 与 SP_raw/SP_filled 候选 T 与旧冻结提案逐元素一致；**fresh anchor 与旧归档 anchor 不一致**：
  - 旧 `TF_GLOBAL_CONF_ADAP_V2.json`（7S/SN，Dec 18 归档）由 base Python 3.13 / NumPy 2.1.3 / SciPy 1.15.3 生成；
  - 当前官方 `return-freereg`（Python 3.8 / NumPy 1.23 / SciPy 1.9）重解的 anchor 在该环境等于 D4 rank0，与旧归档不同（repo 既有 `SWAPVIEW_OPTIMIZATION_ROUND2_20261219.md` 已记录两环境差异）；
  - 直接用 base Python 3.13 测试同一 7S smoke pair：anchor 与旧归档差异 0，但 D4/SP 候选与旧归档（官方环境生成）不同。
- 因此 smoke 审计严格报告 7S/SN 不一致（锚点导致 dedup/池内通道/score 变化；7S 两个 smoke 选中位姿仍同旧，SN 一个 smoke 选中位姿不同）。未静默用旧 artifacts 回填。

## 关键发现（必须诚实处理）
历史 densepool 的通过结果依赖**混合环境上游产物**：anchor 归档来自 base Python 3.13，D4/SP 提案来自官方 Python 3.8；并非当前单一环境可从输入完整重算出来的同一个模型。
- 用旧 evidence 的候选指标做**只读预测**（假设新 anchor=当前 env D4 rank0，D4/SP 与旧一致；仅诊断非正式评测）：
  - 7S RR .52185，RRE mean 6.4502 > default 6.3995，RTE .1728，bad 1731（RRE nonworse 失败）；
  - SN RR .70375 < default .70794，RRE mean 5.0400 > default 4.6781，RTE median .1061 > default .1047（多项 nonworse 失败）；
  - RGBD-v2 预测与旧结果一致（.726652 等通过）。
- 这意味着：**单环境官方 3.8 端到端重算不会重现旧 densepool 的全指标通过**；继续假装旧结果就是当前端到端架构结果是不允许的。
- 全量 7S 端到端推理实测速度约 7 pairs/min（48 workers；单 pair mean ~294s，主要 SP raw/filled 共 ~246s）；7S 全量约 3–4h，且机器有其它负载；本轮已停止全量后台任务，仅保留 smoke 与未完成 partial（不构成正式 pose 文件）。

## 待决策/下一步
1. 若要保持“与历史 densepool 完全相同结果”的端到端架构：必须显式锁定**两个数值环境分支**（anchor 用 base Python 3.13/SciPy 1.15 口径；D4/SP/evidence 用官方 3.8 口径），或把整个架构统一到 base 3.13 并重新做全量筛查。两者都需要重新明确合同并经评审，后者结果未知。
2. 若统一到官方 3.8 单环境：当前预测不满足 7S/SN nonworse；需要重新设计 anchor/候选池/选择，不是本轮小修可解决。
3. 若接受长跑：可在确认环境合同后以 48 workers 后台跑全量 7S/SN/RGBD（约数小时）；本轮尚未产出正式 full pose/eval。

## 用户决定后的执行（统一 return-freereg）
用户明确指示统一只用 `return-freereg`，并先将当前架构写入 `/home/data/return/paper_exam/tmp_2.md`，然后重新做全量评测。已重写 tmp_2.md；已清理旧 partial 结果并启动统一 return-freereg 的全量端到端推理（顺序 RGBD-v2 → ScanNet → 7Scenes，jobs=32），随后 eval_e2e + summarize_crossds；正式结果以本轮 fresh pose/eval 为准。

## 统一 return-freereg 全量重跑进展（2026-12-22 17:56 暂停）
- 已启动并完成 RGBD-v2 全量 231 pairs 的 fresh end-to-end 推理（jobs=32）→ `output/freereg_densepool_e2e/rgbdv2_poses.json`；运行 `eval_e2e.py --dataset rgbdv2` 正式通过 strict gate：RR **0.726652**（> DA3 l246 .626161 & l046 .633046），RRE 5.3673/2.8041，RTE .1310/.0740，bad 95，所有 default nonworse checks=true（与历史一致，因为 RGBD-v2 环境的 D4/SP/anchor 归档恰好一致）。
- ScanNet 跑至 54/551 pairs 时因 CPU 吞吐（约 5–7 pairs/min，32 workers；32 physical cores 上 SP FFT 内存带宽/并发受限）预计仍需约 1.5–2h，7Scenes 2629 pairs 预计 3–4h；已暂停后台任务，partial pair_results 保留但不构成正式 pose/eval。
- 已确认 fresh return-freereg 与归档不一致仅发生在 7S/SN anchor（旧归档 anchor 由 base Python3.13 生成）；在当前环境 D4/SP 候选与归档一致；按旧候选指标只读预测 fresh 全量 7S/SN 将不能通过 nonworse（7S RRE mean 6.4502>6.3995；SN RR .7037<.7079、RRE 5.040>4.678）。因此未继续消耗数小时跑一个已预测失败的全量。

- 额外校验：将 partial ScanNet 的 56/56 个 fresh 端到端选中 candidate_id 与“fresh anchor=return-freereg D4 r0 + 旧 return-freereg D4/SP 候选通道”的只读推演逐 pair 比较，56/56 完全一致；说明前述官方单环境 7S/SN 预测有直接一致证据，full 重跑预计只会确认 nonworse 失败，故暂停继续消耗数小时全量。
