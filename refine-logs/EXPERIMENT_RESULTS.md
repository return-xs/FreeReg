# FreeReg 冻结前馈首版：真实输入闭环结果

**结论：模型加载、冻结推理、保存与另进程评分都跑完；6 对没有一对通过位姿验收，未启动全量。** 每库只取现有协议前 2 对，不能把下表当作正式基准精度。无训练，原版 FreeReg 权重均在本地。

| 数据集 | 帧对 | 内点率 | 特征匹配召回 | 配准召回 | 输出位姿数 | 纯推理中位耗时 |
|---|---:|---:|---:|---:|---:|---:|
| [3DMatch](../output/freereg_anchor/m0-3dmatch-try2/metrics.json) | 2 | 26.2% | 50% | 0% | 0 | 0.472 秒 |
| [KITTI-DC](../output/freereg_anchor/m0-kitti-try2/metrics.json) | 2 | 43.8% | 100% | 0% | 0 | 0.954 秒 |
| [ScanNet](../output/freereg_anchor/m0-scannet-try2/metrics.json) | 2 | 60.4% | 100% | 0% | 0 | 0.475 秒 |

旋转和平移误差没有有效预测可统计。耗时在 GPU 2 上测得，含特征提取、匹配、求解，不含读盘、反投影、权重加载和评分；没有与原 FreeReg 同机重测，不能判断是否在三倍预算内。目标来自原始观测深度反投影，不使用补密结果。

## 为什么没输出位姿

2 对配对数少于门槛（6 与 7 对），另 4 对送入单次线性求解后被重投影验收拒绝。用原数据集真值**事后**投影保存的真实点，离线核对 12 像素内的配对数量：3DMatch 3/25、0/6；KITTI-DC 3/30、4/33；ScanNet 0/14、1/7。6 对即使在真值位姿下都不足 8 条。基准内点率使用各库较宽的米制距离阈值，与单张图上的 12 像素验收衡量不同，不能把前者当成可用的精确对应。以上不证明求解器在有外点时没有问题，但不能只放宽求解门槛来宣称修好。

## DeepSeek Flash 评审与决策

上线前第一轮 `BLOCK`，要求补方向与失败计分证据；回归测试确认后返回 `GO_SMOKE`。看完真实结果后明确建议不跑全量，先改匹配前端。评审提到的随机采样不符合首版约束，不采用。后续完整链改版应优先改善区域候选与精确像素定位，保留冻结权重、无需外参以及单次位姿链路。不把真值用于阈值选择或推理。

运行轨迹见 [`output/freereg_anchor/`](../output/freereg_anchor/) 中三个 `m0-*-try2` 的 `manifest.json`、预测归档、`metrics.json` 及对应日志。最初启动在 Python 3.8 导入 `prometheus_client` 0.25 时失败，改用项目输出目录安装的 0.20.0 后，三库真实运行全部完成；共享环境未修改。

## Anchor v2：分证据候选和真正局部定位

实现 [`experiments/freereg_anchor_fine/`](../freereg_anchor_fine/README.md) 保持旧版与求解器不动。方案 A 只按同证据取候选、比较分差；方案 B 追加原图局部细查和目标深度同面真实点。原区域图和深度特征输入均未改变。真实六对完成保存→另进程评分，选出 9 个粗格外 RGB 像素、10 个不在粗列表的真实点；仍 0/6 位姿。8 项回归通过。

按[预定计划](EXPERIMENT_PLAN.md)在另外三个场景/序列、每库 12 个相同帧对，运行了 v1/A/B 共 108 次配准尝试。下表是**各方案相同 36 对**的结果：

| 版本 | 配准通过 | 事后真值重投影 12 像素内 / 选出对应 | 各库内点率（3DMatch / KITTI-DC / ScanNet） | 各库特征召回 | 各库推理中位耗时 |
|---|---:|---:|---|---|---|
| v1 | 0/36 | 36 / 390 | 45.90% / 7.66% / 32.30% | 75.0% / 25.0% / 75.0% | 408 / 949 / 427 ms |
| A 同证据候选 | 0/36 | 36 / 403 | 45.62% / 7.66% / 32.30% | 75.0% / 25.0% / 75.0% | 426 / 970 / 437 ms |
| B 加局部精配 | 0/36 | 29 / 306 | 26.91% / 8.76% / 33.49% | 66.7% / 25.0% / 66.7% | 572 / 1084 / 580 ms |

没有有效位姿可用于旋转/平移误差统计。真值只用于独立打分；12 像素诊断和上表米制内点率不是同一件事。B 实际选出 92 个粗格外 RGB 像素、89 个不在粗列表的真实点（按帧对计数），但准确对应总数由 36 降到 29，没有一对在 12 像素内达到 8 条。精定位能移动端点，不代表移动方向正确。A 保留更多候选，但准确对应数没变。B 的总延迟较 v1 多约 0.14–0.16 秒；这是同一输入口径的 Anchor 比较，不是与原 FreeReg 的速度比。

**决策：不替换默认，不启动全量，也不扩大区域。** DeepSeek Flash 结果复评同意保留为可选实现；下一次若推进，应先判断窗口内的描述子峰值是否真有区分力，例如只允许双向都支持且优于粗点、没有跨深度边界的高可信移动，否则保留原点；不能说这些外点一定都错。本轮没有改深度输入、恢复多步扩散、放宽位姿门槛或训练。留出每库只有一个场景，不外推为全基准。

[机器可读结果](../output/freereg_anchor/fine-v2-nov29/comparison.json) · [运行脚本](run_anchor_v2_holdout.sh) · [评审记录](../.aris/traces/experiment-bridge/2026-11-29-anchor-v2/reviews.md)。


## Anchor v3：保留粗配对的真实样本对照

冻结模型使用本地已授权的 MiDaS 源码与已有权重。原先六对全部运行、保存、另进程评分；0/6 输出位姿。共 115 条粗配对，3 条局部替换均在 KITTI-DC，两端按真值投影仍错，准确配对保持 11 条。

预留集每库 12 对，与此前场景不重叠；同帧对、同输入、同卡对比 `--coarse-only`（v2-A 等价路径）与 v3。逐条核对两边保存的粗配对完全一致；没有替换的帧对，保存的位姿也完全一致（这批为空）。

| 数据集 | 两版配准通过（各 12 对） | 12 像素内正确对应（两版相同） | v3 移动 / 救回 / 改坏 | 两版内点率 / 特征匹配召回（相同） | 粗配对 → v3 中位耗时 |
|---|---:|---:|---:|---:|---:|
| 3DMatch | 0/12 | 16 / 173 | 2 / 0 / 0 | 26.80% / 58.33% | 433 → 460 ms |
| KITTI-DC | 0/12 | 27 / 273 | 11 / 0 / 0 | 26.30% / 100.00% | 951 → 967 ms |
| ScanNet | 0/12 | 1 / 68 | 0 / 0 / 0 | 5.95% / 16.67% | 465 → 481 ms |
| 合计 | **0/36** | **44 / 514** | **13 / 0 / 0** | — | — |

13 条移动中，2 条本来在 12 像素内且移动后仍在，11 条前后都在阈值外；按连续像素误差逐条复查，9 条下降、4 条上升，但没有一条跨过 12 像素门槛。只有 1 对达到至少 8 条准确配对，但两版都未输出位姿；没有旋转或平移误差可报告。中位时延增加约 15–27 ms，范围为内存输入到模型输出，不含模型载入、读盘反投影和评分；未与原版 Freereg 同口径测时。

**决定：保留为可选实现，不替换默认，不启动全量。** DeepSeek Flash 复评同意不扩量。结论只限现有冻结特征、门限和这批预留帧对：分数升高不是可靠的像素误差改善证据。没有扩大区域/窗口、改深度输入、训练、加入位姿反馈或多步扩散。无现成证据表明放宽门限会改善配准。

[逐库汇总](../output/freereg_anchor/guard-v3-nov29/comparison.json) · [原六对](../output/freereg_anchor/guard-v3-nov29/smoke_summary.json) · [预留运行脚本](run_anchor_v3_holdout.sh) · [新模型](../freereg_anchor_guard/README.md)。


---

## 2026-12-21 IABEF 实例面积平衡证据场 pilot（协议 PICF-IABEF-20261221；NO-GO）
- 研究动机：结构评分按可见样本累积证据，区域面积与位姿判别力未必一致；检验源侧实例面积再权能否在冻结几何与选择流程下，提供超过对象性权及空间伪权重的稳定增量。
- 实现/评审：`experiments/freereg_instancefield/{sam3_area_weight,iabef_probe,test_iabef_units,test_sam3_area_units,test_iabef_mask_stress_units}.py`；流程图 `idea-stage/figures/instance_measure_field_flow.png`；Codex 代码评审 round1 REJECT (`01a2966b-...`)、round2 ACCEPT WITH FIXES (`01a29677-...`) 并全部落实；单测 5+2+1 PASS，smoke 通过；SAM3 63 帧 v2 对齐提取 52.4s；probe 72 对 157.43s（non-control 121.26s，1.684s/pair）。
- 主结果（per-dataset scene-macro）：7S primary `combined_replace_normal_dot_area` RR .5000/RRE 5.267°/RTE .1790m/bad .7143/40/AUC .8792 vs uniform .5000/5.232°/.1735m/.7143/40/.8685（ΔRR 0 CI[−.0536,+.0536]，rep/reg 1/1）；vs spatial .5000/5.092°/.1681m/.6786/38/.8761（ΔRR 0，rep/reg 1/1）。SN primary .6875/3.012°/.1083m/.4375/7/.8568 vs uniform .5625/10.591°/.2131m/.5000/8/.8972（ΔRR +.125 CI[0,+.3125]，rep/reg 2/0）但 vs spatial .6875/10.345°/.2034m/.3750/6/.9308（ΔRR 0，rep/reg 1/1；空间对照 bad/AUC 更好）。fixed-denom area vs uniform fixed RR差 0（7S .4464 vs .4464；SN .3125 vs .3125）；单通道/无面积 objectness 无一致增量。
- 判定：预注册 KILL 条件触发（7S ΔRR=0/方向不一致；primary 未胜空间对照；GO 要求两数据集>0且全部对照+CI下界>0），**IABEF 机制 NO-GO**；默认 `config/d1d_default.yaml` / StructBank-MEV 未改；不调参/不换样本/不宣称有效或首创。详细表/paired CI/stress/GT obs/成本见 `idea-stage/INSTANCE_FIELD_IABEF_RESULTS_20261221.md`；JSON `output/freereg_instancefield/iabef_results.json`。


---

## 2026-12-21 SSCOF M0 关键物体布局观察审计（固定72对；朴素构建 NO-GO）
- 研究动机：用户接受无色目标点云难提取对应几何形体，要求先实验寻找构建“关键物体布局”观察的思路。本 M0 审计最朴素构建（源 SAM3 raw owner-cell 卡 vs 源几何对照；目标无色点云 kmeans K16/32/64/seed1 与 voxel32 卡；对称最近质心布局距离）的可重复性、GT vs near/far 控制与冻结14槽 bank 诊断，不训练/不部署默认/不提出新公式。
- 实现/评审/成本：`experiments/freereg_objlayout/{source_owner_cards,objlayout_probe,test_objlayout_units}.py`；Codex round1 REJECT `01a2978b-9a38-7d32-90b8-286fb5ca3a77` → round2 REJECT `01a29794-369b-7b31-a9be-56ebe6696b1f` → round3 ACCEPT WITH FIXES `01a2979e-0244-7c12-beb4-ab3a06bc43f1`（2 MINOR 已修，单测 10/10 PASS）。冻结 SAM3 63 帧 owner 缓存 97.6s（GPU0，仅推理）；smoke 2 对 0.77s；全量 72 对 8.83s（72×20 组合全 ok，无跳过/空云）。默认 `config/d1d_default.yaml` 冻结未改。
- 主结果（scene-macro）：7S 基线 mean RR .5000；20 组合 selected RR .1429–.2500（中位 .2143；rep/reg 0–2/14–21）；主源 `sam3_top16__kmeans32` RR .2321/RRE 10.595°/RTE .2720 m/bad 49/AUC .5143/rep-reg 1/16/top1 .3291；最佳并列 .2500（geo_top32__kmeans16/kmeans64/voxel32、sam3_top32__kmeans32）。SN 基线 .5625；20 组合 RR .2500–.5000（中位 .3750；rep/reg 0–2/2–5）；主源 `sam3_top16__kmeans32` RR .5000/RRE 6.003°/RTE .2372/bad 11/AUC .7905/rep-reg 2/3/top1 .6667；最高 .5000 多个组合。
- 控制/稳定性：GT vs near control 距离差 7S −.0007 / SN −.0005（尺度 ~.07–.09；winNear .588/.635），vs far −.0140/−.0170；seed argmin 一致率 .580(n224)/.594(n64)；SAM3 vs 几何源配对 7S 490 ties/33 wins/37 losses（−.0071），SN 130/17/13（+.025）。源 top-mass 卡多为大片背景/非物体（extent 0.5–0.9m），目标 kmeans 卡 extent 0.16–0.23m，尺度/拓扑不匹配。
- 判定：**朴素布局卡构建 NO-GO**（不进入 M1；仅否证实现，不否证 SSCOF 架构）。诊断：source top-mass 非关键物体；目标无承载/重力/占据结构只是空间块；对称最近质心对 ±3°/±5cm 近位姿不敏感；缺部分可见对应/解释账本。下一步回到 A/B 观察层（承载面/重力/占据峰对象级卡）并先验证近位姿敏感性；其余稳定性检查（深度扰动/mask split-merge/重复节点计票）待完成。详见 `idea-stage/SSCOF_M0_LAYOUT_AUDIT_RESULTS_20261221.md`；JSON `output/freereg_objlayout/m0_layout_audit.json`。


---

## 2026-12-21 StructBank-MEV-MR 多表示提案池 + 跨目标场证据（7S full 2629；目标达成，探索性）
- 研究动机：停止实例场，回到 StructBank-MEV 优化；目标 RR > FreeReg DA3 (`da3_prune`) .5165937284327083 且 RRE/RTE/bad 不劣于 D1-D default（6.3995271398 / .1909663102）；无训练/GT 不进选择/无阈值/不改默认。
- 架构：`pool_unique`（anchor+D4+SP raw/filled/point2500 冻结候选按原顺序数值去重、保留首次；raw 48–53/unique 47–53） + `M_dual=3zD5+4zraw.nd+4zfill.nd+2zraw.edge+2zfill.edge+2zrot+1znn`（当前候选集合内 population zscore；argmax 原始 T，无精修）。
- 结果：**RR .542424 > DA3 .516594；RRE mean/med 6.2988/4.2270 ≤ default 6.3995/4.4861；RTE mean/med .16926/.13006 ≤ default .19097/.15522；bad .67258/1639 ≤ default .73010/1832；valid 2629**；paired vs default repairs/regressions 307/87；全部 7 场景 RR 提升；checks 全 True / other_metrics_nonworse=True。bank_b14_rr4×M_dual 也达标（.518662/6.3893/.17441），主等权 M_dual_avg .4872 未达标。
- 完整性：2629 对；默认 M_raw5 在 current_bank14 逐对复现通道/T max diff 0、指标 ≤2.80e-12、汇总 ≤5.33e-14；Phase1 无 GT 评分+保存全部选择，Phase2 才加载 GT-only metrics 严格 join；provenance/JSON strict 通过；oracle pool RR1 .7515 vs current .6442（added250/lost0）。
- 评审/成本/披露：设计 `01a297fe-...` ACCEPT WITH FIXES；代码 round1/2 REJECT→round3 ACCEPT WITH FIXES（无 blocking；`output/freereg_d1d/multirep_*_codex.md`）；单测 11/11；Phase1 956.52s/24 workers（2.75 pair/s selection-stage，非端到端 FPS），Phase2 5.70s；默认未改（候选配置 `config/d1d_multirep_v1.yaml`）；7S full 探索性非独立确认；M_dual 为预注册次要加权变体，存在多重比较/探索偏差；ScanNet/val322 未复核。详情 `idea-stage/D1E_MULTIREP_RESULTS_20261221.md`；输出 `output/freereg_d1d/{allrep_candidate_metrics_7s.json,multirep_evidence_7s.json,multirep_diagnosis_summary.json}`。


## 2026-12-21 StructBank-MEV-MR 后续对照：M_raw5_geomx2 + ScanNet full 551（控制归因与迁移诊断）
- 研究动机：7S 达标公式 M_dual 是次要加权变体（FixedSourceView geom 总权重 12，raw/fill 各半）；补同 geom 权重 12 的纯 raw 对照 `M_raw5_geomx2=3zD5+8zraw.normal_dot+4zraw.edge_cd+2zrot+1znn` 并与主等权对照 `M_dual_avg` 构成四格；同时按 AGENTS v2 固定 manifest 评测 ScanNet full 551。不训练/无 GT 进选择/无硬阈值/不调参/不改默认。
- 7S control（复用 GT-free Phase1 evidence；旧 6×3 指标 max diff 0、默认 parity ≤2.80e-12，所有选择写盘后 Phase2）：pool_unique 四格：`M_raw5` RR .477217/RRE 6.002418/RTE .180763/bad 1798；`M_dual_avg` .487151/5.826886/.175239/1785；`M_raw5_geomx2` .528249/7.660692/.188736/1679（screen/nonworse=False）；`M_dual` .542424/6.298839/.169255/1639（True/True）。同 geom 权重 12 主比较 `M_dual` vs `M_raw5_geomx2`：RR +.014174（paired 91/49）、RRE mean −1.361853°、RTE mean −.019481m、bad −40；`M_raw5→geomx2` RR +.051032（230/56）但 RRE +1.658275°；`M_dual_avg→M_dual` RR +.055272（250/49）、RRE +.471953°、bad −146；全部 7×3 与完整差值见文档/JSON。7S `M_dual` vs default 7 场景 RR 全升，RRE 5 升 2 降（chess/heads），RTE 6 升 1 降（heads）。
- ScanNet full 551：default 复现 RR .707939268 / RRE 4.678129521 / RTE .142232930 / bad .447170/253；全部 7×3 已报告。primary `pool_unique × M_dual`：RR .732451 / RRE mean 4.605133 (med 2.456057) / RTE mean .129975 (med .097330) / bad .399161/224 / valid 551；vs default ΔRR +.024512、ΔRREmean −.072996、ΔRTEmean −.012258、Δbad −29；vs DA3 ΔRR +.110664、ΔRRE −.249743、ΔRTE −.051526、Δbad −106；vs raw ΔRR +.207811、ΔRRE −1.988556、ΔRTE −.107343、Δbad −133；所有 checks/screen_pass/other_metrics_nonworse=True。ScanNet pool_unique `M_raw5` .744575、`M_raw5_geomx2` .740977 的 RR 高于 M_dual，但 RRE mean 5.0672/5.0481 > default 4.6781，故 screen=False/nonworse=False；`M_dual_avg` .729637、`bank_b14_rr4×M_dual` .712775、`current_bank14×M_dual` .719837 也 screen/nonworse=True。四格 paired geomx2→dual：RR −.008525（9/14）、RRE mean −.442975°、RTE mean −.006342m、bad −4。覆盖 pool_unique oracle RR1 .885571 vs current .828979（added29/lost0）；per-scene M_dual vs default RR 12升/13平/6降、RRE 21/1/9、RTE 23/1/7。
- 完整性/成本/披露：白名单推理 manifest 无 GT pose（Phase1/reuse 只读；完整 manifest 仅 Phase2 校验）；重复 pair_id 加载拒绝；无效位姿 schema 允许 RR0/null/null；pose_hash 重复允许；所有 JSON strict/provenance/join/paired 恒等通过；7S reuse validation+refresh 61.56s（非端到端 FPS，Phase2 6.99s），ScanNet Phase1 194.42s/24 workers（per-pair mean 7.97s，约 2.83 pair/s selection-stage，非端到端 FPS，Phase2 1.62s）。设计 `01a298a2-...` ACCEPT WITH FIXES；代码 round1 `01a298aa-...` REJECT→全修，round2 `01a298b5-...` ACCEPT WITH FIXES（仅1 MINOR文档已修）；单测 19/19；ScanNet smoke 2对/5.5s。限制：M_dual 为 7S 后选定/次要预注册变体，7S control 与 ScanNet 均探索性/迁移诊断非独立确认；不同 pair 可能收益损失抵消，不做统计显著声明；D5/候选池含 filled，归因仅 FixedSourceView 配比；pool 50–53 候选与 default 14 槽非同计算预算；默认未改。详情 `idea-stage/D1E_CONTROL_SCANNET_RESULTS_20261221.md`；输出 `output/freereg_d1d/{inference_manifest_{7s,scannet}.json,allrep_candidate_metrics_{7s,scannet}.json,multirep_evidence_7s_control.json,multirep_diagnosis_summary_7s_control.json,multirep_evidence_scannet.json,multirep_diagnosis_summary_scannet.json}`。
