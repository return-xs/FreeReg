# FreeReg 三个优化方向：免训练文献检索与候选排序

**日期：2026-11-30。范围：只检索与设计，不运行实验、不修改模型。** 上一轮一步深度特征方案已停止，实验报告保留为[历史文档](IDEA_REPORT_20261129_depthlatent_final.md)。本轮回原版 FreeReg，围绕特征融合与匹配精度、相对位置表达、配对到位姿寻找可迁移方法。

## Literature Landscape

本轮把已有论文与新增检索按“能否不增加配准任务训练而迁移”分组，结果如下。

### 筛选原则与覆盖

先读项目已有的[63 篇模块库](../research-wiki/library-2026.md)，再补传统几何与近期图像到点云工作。筛选不是看论文是否自称“前馈”或“零样本”，而是看**拟借用的计算本身是否还需要配准任务训练**。原冻结权重可以使用；需要新置信头、跨模态适配网络或任务监督的，不作为免训练方案。

两组只读提取覆盖 16/16 个冻结条目：本地近邻 8/8、传统几何 8/8；随后另补近期直接近邻。没有重读无关论文全文。来源为本地官方全文/摘要、arXiv 元数据、Crossref DOI 和网页检索；Gemini 不可用。部分本地论文的书目接口重查仍是 pending，但其官方全文与摘要已在原模块库核验。

网页返回的若干 arXiv 编号经元数据核对属于无关论文，未采用；LPM、GMS 最终使用 Crossref 核验的 DOI。误写入知识库的一条无关 GMS 记录已移除并改为 DOI 条目。核验见[主核验](../.aris/verify-papers/freereg-geometry/verified-corrected.json)、[DOI 补充](../.aris/verify-papers/freereg-geometry/verified-secondary.json)和[近期论文](../.aris/verify-papers/freereg-geometry/verified-recent.json)。

### 按可迁移性分类

| 文献与状态 | 原方法 | 对 FreeReg 的实际意义 |
|---|---|---|
| [SC²-PCR](https://arxiv.org/abs/2203.14453)，CVPR 2022，✅ arXiv | 二阶空间兼容性找可靠种子，扩展一致集合并加权 SVD | 无需学习兼容计算；可筛原配对，但要求伪三维与实测三维近似满足同一刚体关系 |
| [SparseGraph-I2P](https://arxiv.org/abs/2611.04591)，2026 预印本，✅ arXiv | 粗图使用深度引导一阶/二阶兼容；传感器深度下用 SC² 谱支持排序并一次 EPnP；单目深度先校准再筛选 | **最直接的近邻**。说明“SC² + 位姿求解”不能作为我们的新算法；不能从几何步骤推断整篇无需训练 |
| [ROBIN](https://arxiv.org/abs/2011.03659)，ICRA 2021，✅ arXiv | 用问题特定不变量建兼容图，最大团或 k-core 筛错配 | 无需训练；关键是找到对 FreeReg 深度误差仍成立的不变量 |
| [MAC](https://arxiv.org/abs/2305.10854)，CVPR 2023，✅ arXiv | 从多个最大团生成三维位姿假设 | 无需训练 MAC 本身；后端更重，且仍是三维刚体假设 |
| [TEASER++](https://arxiv.org/abs/2001.07715)，✅ arXiv | 截断最小二乘与尺度、旋转、平移分解求解 | 稳健后端备选，不自动解决单目伪三维非刚体误差；不能称为一次网络前向 |
| [GMOR](https://arxiv.org/abs/2508.17427)，2025 预印本，✅ arXiv | 旋转轴搜索与确定性范围查询求几何最大重叠 | 无学习描述的新后端备选；实现复杂，迁移风险高于融合掩码 |
| [PPF](https://doi.org/10.1109/CVPR.2010.5540108)，CVPR 2010，✅ Crossref | 用法向、点间距离及角度构造点对特征 | 提供局部、旋转平移不变的相对几何；依赖可靠法向和采样密度 |
| [RoPS](https://doi.org/10.1007/s11263-013-0627-y)，IJCV 2013，✅ Crossref | 局部参考系内旋转并投影邻域，汇总分布统计 | 免训练局部三维描述子；可替换几何分支，但不是直接比较全局坐标的编码 |
| [AdaLAM](https://arxiv.org/abs/2006.04250)、[LPM](https://doi.org/10.1007/s11263-018-1117-z)、[GMS](https://doi.org/10.1109/CVPR.2017.445)，✅ | 手工图像邻域、局部结构或运动统计过滤 | 无需学习；证据来自图像匹配，跨传感器邻域是否可比尚未证明 |
| [ZoeDepth](https://arxiv.org/abs/2302.12288)，✅ arXiv | 用深度分箱概率和中心得到米制深度 | 原代码已经计算概率期望；可另取熵/方差作可靠性线索，但不是校准误差，也不是新深度模型 |
| [LitePT / PointROPE](../research-wiki/pdf-library/CVPR2026/cvpr-213-w71_9tus/paper.pdf)，官方全文第 5 页 | 将三维坐标分轴做无参数旋转位置编码，作用于局部点云注意力 | **不能直接用作 FreeReg 跨坐标系描述子**；无参数不等于能融入冻结网络，也不等于旋转不变 |
| Hg-I2P、COG、FUSER、STELLAR、WovenAnchor、DPA-I2P、Mask 2D-3D | 学习图、置信度、注意力、因子分解或跨模态适配 | 机制相关，但训练依赖明显，不作为免训练即插即用证据 |

本地近邻的逐篇抽取与官方链接保存在[冻结证据](../.aris/verify-papers/freereg-geometry/local.json)，传统方法见[外部证据](../.aris/verify-papers/freereg-geometry/external.json)。检索得到的相关论文元数据已进入[研究知识库](../research-wiki/index.md)，未额外下载 PDF。

## Ranked Ideas

排序依据是免训练可行性、与原版问题的对应程度及迁移风险，不是实验结果。

### 方向一：特征融合与匹配精度

1. **A：几何缺失硬掩码 + 有效分支重归一化——最低风险工程首选。** 只在双方几何描述子都有效时加入几何距离；否则只算扩散距离，并按实际参与的分支恢复总权重。原支撑距离阈值不变，不引入置信头或软门控。双方缺失时不再获得“零向量相等”的假奖励，单边缺失时也不再承受固定惩罚。它是通用工程基线，不是新算法。
2. **B：局部邻域一致性加权融合。** 分别比较扩散与几何邻域，以局部结构支持调权。比 A 灵活，但跨模态邻域不可比、邻域大小和权重映射都带来调参风险；不与 A 叠加。
3. **I：AdaLAM/LPM/GMS 式局部过滤。** 免训练，但原证据是图像到图像匹配。只有证明图像伪三维与点云邻域确实可比较后才值得前移。

### 方向二：相对位置表达

1. **L：PPF/RoPS 手工局部描述子——最值得保留的位置表达备选。** 它们表达局部表面关系，而不是未对齐全局坐标；可直接推理。最大风险是单目伪深度的法向与邻域噪声可能让“旋转不变”失去实际辨识度。需要替换两侧几何描述子，不能只换一边。
2. **C：二阶空间兼容——用于匹配后的相对几何，而非特征内部位置编码。** 正确配对之间的距离与方向应共同支持一个刚体关系。它可成为很有信息量的对照，但直接近邻 SparseGraph-I2P 已覆盖相近机制，不能作为创新主线。
3. **J：PointROPE——不建议直接接入。** 它适合点云注意力内部，不适合直接比较配准前的全局坐标；给冻结扩散/几何网络添加从未见过的编码通道也没有可靠依据。

### 方向三：从配对到位姿

1. **C：SC² 兼容筛选后保留原带尺度求解——最直接的对照。** 只替换随机一致性假设的来源，不顺便换 EPnP、MAC 或 TEASER++。最大风险是单目深度局部畸变破坏兼容假设；新增计算和内存也可能影响速度。由于 SparseGraph-I2P，定位为工程对照。
2. **E：固定 dg 的全部特征与配对，只换已有的二维像素—三维点 PnP。** 用于单独判断伪三维坐标是否伤害末端。它是诊断性消融，不是新方法；比较时须避免把“是否做两次精修”混入求解器差异。
3. **F/G/H：ROBIN、MAC、TEASER++。** 均可作为独立免训练筛选或后端，但不与 C 叠加。ROBIN 依赖合适不变量，MAC 更重，TEASER++ 仍需要三维点近似刚体关系。
4. **GMOR。** 是较新的无学习稳健后端候选，但旋转搜索、范围查询和尺度处理都比 A/C 复杂，不作为首选。
5. **K：ZoeDepth 分箱概率作权重。** 概率已在原网络中，读取不增加任务训练；但熵/方差未校准，不能直接当位姿置信度。只保留探索价值，不建议首先使用。

### 明确不重复或无效的方案

- 直接深度隐变量一步取特征、CSLS 距离重标定、Anchor 多模块组合：已有负向或混杂结果，不重复。
- “把 ZoeDepth 深度改成概率期望”：原代码已经这样做，候选无效。
- 训练式 Hg-I2P、COG、FUSER、STELLAR、WovenAnchor 等：不能去掉训练后直接宣称继承原效果。

## Novelty Verification

- **A**：属于缺失证据下的常规距离计算修正；未找到精确同 FreeReg 设置的具名论文，但这不足以支持算法创新。定位为工程基线。
- **C**：SC²-PCR 是已有三维配准方法，SparseGraph-I2P 又已将 SC² 支持用于图像到点云与 EPnP。保留原带尺度后端的差别只够做工程对照，不足以作为算法主线。
- **L**：PPF/RoPS 是成熟手工描述子；真正未知的是它们在 FreeReg 伪深度上的表现，不是描述子本身的新颖性。
- **E**：PnP 是 FreeReg 已有后端，且同任务其他论文已使用，不主张新意。

本轮没有获得一个可以诚实称为“已确认论文创新”的候选；得到的是三个不同风险层级的工程/研究对照。未因“没找到完全同名组合”而错误宣称首创，也未仅因存在近邻就排除所有实验价值。

## External Critical Review

按 `AGENTS.md` 向实际返回 `deepseek-flash` 的项目外评审提交了含**研究动机**的完整候选，并补充 SparseGraph-I2P 后复审。其结论：A 可作为最低风险的文献驱动工程基线；C 降为对照；PPF/RoPS 与 PointROPE 都只能在局部参考系内讨论，前者描述局部表面，后者服务于注意力相对位置；GMOR 不应超过 A。最终回复明确支持 A 的**设计定位**，不支持创新或实验通过。

需要保留的两点边界：SC² 筛的是配对之间的共同几何兼容性，不是简单判断单点几何支撑；ZoeDepth 已输出概率期望，不能再作为新深度聚合方法。配置的 Codex 候选生成调用发生流断开，未返回可用正文、线程或实际模型身份，不能视为评审完成。DeepSeek 项目评审不冒充配置路由的正式查新验收。记录见[评审资料](../.aris/traces/idea-discovery/freereg-geometry-literature-20261130/)。

## Refined Proposal

当前只建议把 **A 写成最低风险的单模块方案**，不启动实验；C、L 留作互不叠加的后续备选。

- [研究动机、实际模型图与训练/推理流程](../refine-logs/FINAL_PROPOSAL.md)
- [未来实验计划（未执行）](../refine-logs/EXPERIMENT_PLAN.md)
- [状态跟踪](../refine-logs/EXPERIMENT_TRACKER.md)
- [研究约定](docs/research_contract.md)

本轮没有 pilot：全部候选都只有文献与代码层面的依据，没有实证排序。

<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:START -->
## Evidence Gate
**Status:** BLOCKED

The workflow is not complete. Required stage evidence is missing:
- BLOCKED: novelty-check review evidence missing (status=done)
- BLOCKED: research-review review evidence missing (status=done)
<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:END -->
