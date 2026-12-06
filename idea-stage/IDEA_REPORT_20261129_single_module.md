# FreeReg：从原版开始，只改一个模块

**2026-11-29 · 工程试验完成初步对照，不替换默认。** 原版特征、深度输入与位姿求解全保留，只让匹配距离考虑两边候选是否有竞争。缓存重放中正确配对增多，但平均内点率都下降，配准成败没有一致改善。没有训练或新增权重。上一轮 63 篇的逐篇模块卡和原规划完整保留在[历史报告](IDEA_REPORT_20261129_pre_single_module.md)。

## Literature Landscape

本轮复用 [63 篇本地模块库](../research-wiki/library-2026.md)，已有报告记录 57 份全文、6 个官方摘要；没有重新逐篇提取。原试验主要受多处同时修改干扰，因此按接入点区分：**改变候选竞争**（COG）、**压缩候选搜索**（FlashVGGT、WovenAnchor）、**改变特征分布**（SFA-DIFT、RePack、LitePT、Utonia、Invaria）、**改变配准求解**（π²）。这轮只做第一类。原 Anchor 留出 0/36；同六对的诊断表明旧版过滤扔掉了真匹配，但区域、特征、过滤、求解器的单项因果尚未确认。

| 论文 | 对本轮的用途 | 核对范围 |
|---|---|---|
| Che 等，COG（CVPR 2026） | 预测置信度并用最优传输处理竞争。本轮只借竞争动机，不移植任何原模块或权重 | [官方全文](https://openaccess.thecvf.com/content/CVPR2026/papers/Che_COG_Confidence-aware_Optimal_Geometric_Correspondence_for_Unsupervised_Single-reference_Novel_Object_CVPR_2026_paper.pdf)、本地论文库 |
| Conneau 等，Word Translation Without Parallel Data（ICLR 2018） | 双侧局部缩放，减少许多查询偏向同一个候选；本轮对应的是原平方距离版，不另做余弦归一化 | [arXiv](https://arxiv.org/abs/1710.04087)，助手验证通过 |
| Wang 等，FreeReg（ICLR 2024） | 同任务原始冻结特征与配准流程；仓库原代码使用平方距离双向互选 | [arXiv](https://arxiv.org/abs/2310.03420)，助手验证通过 |
| Li 等，2D3D-MATR（ICCV 2023） | 同任务的学习式多尺度粗细匹配，不是此处的无训练距离替换 | [arXiv](https://arxiv.org/abs/2308.05667)，助手验证通过 |
| An 等，Hg-I2P（CVPR 2026） | 异构区域图与投影一致性；这轮均不使用 | [官方论文集](https://openaccess.thecvf.com/content/CVPR2026/html/An_Hg-I2P_Bridging_Modalities_for_Generalizable_Image-to-Point-Cloud_Registration_via_Heterogeneous_Graphs_CVPR_2026_paper.html)、本地论文库 |
| Wu 等，Diff-Reg v2（2025 预印本）／SparseGraph-I2P（2026 预印本） | 分别作为双向打分和近期候选筛选近邻；不从摘要推断其与本方法等价 | [Diff-Reg](https://arxiv.org/abs/2503.04127) · [SparseGraph-I2P](https://arxiv.org/abs/2611.04591)，助手验证书目，通过不代表已核实全部算法细节 |

来源：本地模块卡、WebSearch、书目验证接口。宽泛 arXiv 查询超时；Gemini CLI/MCP 未发现。五条书目验证 [明细](../.aris/verify-papers/single-module/verified.json)；对应条目存入 [研究知识库](../research-wiki/index.md)。

## Ranked Ideas

按本轮单变量的可解释性排序，不是经外部排名认证。Codex 双模型候选生成不可用，以下是执行者对既有模块库的取舍，没有把其余想法说成失败。

1. **已试验：距离依候选竞争调整。** 保留原融合描述子和双向互选，两端各算对侧最近十个候选的平均平方距离，用其平均值修正候选边的原距离。只替换距离打分。同接口、无需权重、容易测出是否确实多找到了正确对应。
2. 对既有互选边做分差拒配（COG 动机）。只会删边，首版诊断已有真匹配被过滤；暂不叠加。
3. 用双向 softmax 取代原匹配打分（LoFTR／Diff-Reg 近邻）。需固定温度并承担全候选归一化，暂不试。
4. 仅平滑冻结扩散特征层（SFA-DIFT）。必须区分低频对齐与深度边缘丢失，可能掩盖匹配问题。
5. 仅替换同源两侧几何编码器（LitePT／Utonia）。权重和跨域适配需另外验证。
6. 仅用局部尺度校准几何描述子输入（Invaria）。改变的是特征分布，不混入当前打分实验。
7. 仅改候选搜索的空间压缩（FlashVGGT／WovenAnchor）。先要测候选覆盖损失，暂不继承 Anchor。
8. 只改原配对的位姿估计（π² 启发）。能隔离求解但不能回答正确配对是否足够，本轮暂缓。

### 实测：缓存重放，原版 → 改版

| 数据 / 次数 | 正确配对数 | 平均内点率 | 特征匹配召回 | 配准成功 | 平均旋转误差 | 平均平移误差 |
|---|---:|---:|---:|---:|---:|---:|
| 3DMatch · 原复现缓存 2 对 | 338 → 541 | 78.46% → 71.51% | 100% → 100% | 2/2 → 2/2 | 5.68° → 6.10° | 0.237 → 0.247 m |
| KITTI-DC · 原复现缓存 2 对 | 420 → 933 | 69.33% → 68.41% | 100% → 100% | 2/2 → 2/2 | 4.78° → 3.42° | 2.370 → 1.989 m |
| ScanNet · 原复现缓存 2 对 | 669 → 890 | 94.24% → 87.21% | 100% → 100% | 2/2 → 2/2 | 7.16° → 7.08° | 0.274 → 0.271 m |
| KITTI-DC · 历史缓存留出 12 对 | 1,283 → 2,915 | 48.23% → 46.41% | 100% → 100% | 11/12 → 9/12 | 4.28° → 4.71° | 2.029 → 2.411 m |
| ScanNet · 历史缓存留出 12 对 | 776 → 1,192 | 27.06% → 23.41% | 100% → 100% | 3/12 → 6/12 | 11.46° → 7.49° | 1.068 → 0.913 m |

两个留出窗口各来自一个场景/序列。全部 24 对的正确数量都增加，但新增错配也更多；KITTI-DC 的可评分对应总数 2,448→5,955，ScanNet 2,609→4,822。比较是同一融合特征、同一原始评测阈值；配准的随机求解不可用当前 Open3D 固定种子。3DMatch 留出旧缓存缺第 2 层，未给结果。新鲜输入闭环被本地 MiDaS 执行权限拦截；三库前两对的缓存来自先前实际运行过的原版，不能冒称本轮从原图重跑。无端到端时长或三倍速度约束的证据。预测及逐对指标在 [`output/freereg_csls/`](../output/freereg_csls/)。

## Novelty Verification

局部缩放是已知技术；本轮是迁移到 FreeReg 原距离的工程对照，不把公式或没有检索到的近邻写成创新。COG 用最优传输，LoFTR 用双向 softmax，Hg-I2P 用区域图与投影一致性；并不因此推断从未有人将局部缩放用于图像到点云。配置的 Codex 路由未返回有效会话（指定模型要求更新客户端，后备调用断连）；未获得独立查新收据。

## External Critical Review

项目要求的 **DeepSeek Flash** 在实施前给出「谨慎进行工程小试」：两臂共用特征，只切换代价，分别保存并用同一评分程序读回；不要把少数样本当作泛化，也不要只看内点率或只看正确数。关于额外截断臂的建议未采纳，因为那会增加第二项变化。读到留出结果后，独立会话明确建议**不替换原默认**。该评审不等于独立查新、也没有给出正向方法验收。见[返回身份和会话记录](../.aris/traces/idea-discovery/freereg-single-module-20261129/review-receipts.md)。

## Refined Proposal

- [方案和实际模型图](../refine-logs/FINAL_PROPOSAL.md)
- [实验计划](../refine-logs/EXPERIMENT_PLAN.md) · [进度](../refine-logs/EXPERIMENT_TRACKER.md)
- [实现入口](../freereg_csls/gen_match.py) · [实验树](../实验树.md)
- 维持原默认；不启动全量、不叠第二个模块。获得 MiDaS 执行许可后，首先才能从真实输入补齐三库冒烟和 3DMatch 留出缺口。

<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:START -->
## Evidence Gate
**Status:** BLOCKED

The workflow is not complete. Required stage evidence is missing:
- BLOCKED: novelty-check review evidence missing (status=done)
- BLOCKED: research-review review evidence missing (status=done)
<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:END -->
