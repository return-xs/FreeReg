# 方案三期刊/会议调研：可用于“按 pair 分配专家权重”的物理与数学工具

日期：2026-12-03。检索源：OpenAlex（按期刊/会议限定）。原始检索结果已在 2026-12-06 清理时删除，只保留本笔记；检索查询见 `research-wiki/LITERATURE_RETRIEVAL.md`。

## 调研范围

按 `AGENTS.md` 方案三逐个查了下列方向，每个方向检索 2–3 个主题词，取被引最高或最新的条目：

- 光学：Optics Express、Applied Optics、Nature Photonics、Light: Science & Applications；会议 CLEO/OFC/ECOC 在 OpenAlex 里以 proceedings 形式收录，检索到的内容与期刊重叠。
- 数学：Annals of Mathematics、Inventiones Mathematicae、JAMS、Acta Mathematica。
- 交叉：ISPRS Journal of Photogrammetry and Remote Sensing、SIAM Journal on Imaging Sciences、Inverse Problems and Imaging、Journal of Mathematical Imaging and Vision、Symposium on Geometry Processing、Defense + Commercial Sensing、CITA。

## 各方向真正可用的东西

### 1. 光学：深度测量的噪声随距离和信号强度变化

- 单光子/ToF 深度成像（Optics Express 2013、2017 的公里级单光子三维成像）说明深度精度由光子数和飞行时间统计决定，距离越远、回波越弱，深度方差越大。这给“远景渲染一致性更不可靠”一个物理依据，也支持按方差而不是固定权重融合。
- Applied Optics 2023 的 LiDAR 辅助双目测量、2012 的 curvelet 域红外/可见光融合，都是“按测量质量给两路证据加权”的工程实例，但没有给出可直接搬用的 per-pair 权重公式。
- Nature Photonics / Light: Science & Applications 检索到的主要是成像模态与计算成像综述（如 2022 深度学习光学计量综述），没有直接可用的多专家加权理论。

**可迁移结论**：渲染专家的方差应随深度、尺度误差、覆盖率和残差离散度增大；稀疏专家的方差应随内点数减少而增大。这对应逆方差加权。

### 2. 数学：Bayesian 反问题的后验不确定性

- SIAM Journal on Imaging Sciences：2017 “Maximum-a-Posteriori Estimation with Bayesian Confidence Regions”、2019 “Scalable Bayesian Uncertainty Quantification in Imaging Inverse Problems via Convex Optimization”、2022 “Bayesian Imaging Using Plug & Play Priors”。核心是：反问题解的不确定性可以用后验协方差/置信区域刻画，权重应反映每个解的可信程度，而不是只看残差大小。
- Inverse Problems and Imaging：2009 Besov 先验的离散不变 Bayesian 反演、2014 Whittle–Matérn 先验，提供“先验+似然”的建模范式。
- JMIV：变分配准与置信区间去噪（2002、2008），偏图像配准本身，不直接给多专家权重。
- Annals/Inventiones/JAMS/Acta：最优传输正则性、Ricci 曲率、反边界问题唯一性等。数学上很漂亮，但与“每对图像给三个专家分权重”之间隔着多层建模，暂时没有可落地的公式；诚实地说，这一支目前只提供“不确定性应显式建模”的世界观，不提供现成算法。
- SGP：形状匹配与分割（2004），同样不直接可用。

**可迁移结论**：可以把每个专家看成对一个位姿反问题的独立观测，用它的残差尺度估计方差，再做逆方差融合；这与 Bayesian 反问题里“后验精度由似然精度决定”是一致的。

### 3. 交叉：自适应加权融合与配准不确定性

- ISPRS JPRS 2024 “Graph-based adaptive weighted fusion SLAM using multimodal data in complex underground spaces” 是“按模态质量动态调权”的近期工程例子；同刊的 least-squares 3D surface matching（2005）与自动点云配准（2007）说明配准残差可以作为质量度量。
- 通用检索到的证据理论（Dempster–Shafer 2002 综述、冲突折扣 2019/2022）提供“专家冲突大时降低权重”的规则；logarithmic opinion pool（2022 权重 Bayesian 推断、2017 概率意见池）提供“按专家对数几率加权”的组合方式；Condorcet 加权多数给出“权重 ∝ log(p/(1-p))”的经典依据。
- 混合专家门控（Shazeer 2017 等）说明 per-sample 加权在工程上可行，但门控本身需要训练或校准，不能直接保证免训练可用。

## 落到本项目的四个可计算指标

| 理论 | 每对指标 | 权重形式 |
|---|---|---|
| 逆方差 / Fisher | 渲染分块残差离散度 `disp`、覆盖 `cov`、单目尺度误差 `|log s|`、稀疏内点数 `n_inl` | `σ_render² = disp²/T + (c·|log s|)²`；`σ_sparse² = 1/(n_inl+1)`；`w=1/σ²` |
| 稳健估计 | 专家内 top-1 与 top-2 的分数差（margin） | `σ_e ∝ margin_e`；`w_e=1/(margin_e+ε)` |
| 对数意见池 / 校准 | 用场景隔离训练折拟合 `p_e(正确)` | `w_e = log(p_e/(1-p_e))` |
| 光学深度噪声 | 深度中位 `log z` | 连续 regime：`α(z)=sigmoid((log z-t)/τ)`，近/远分数按 α 混合 |

这四类都在下一份实验文档里做了场景隔离折外检验。

## 检索的局限

- OpenAlex 的主题检索对“方法名”不敏感，纯数学期刊几乎没有直接对应“多专家加权”的论文；本报告没有硬凑引用。
- CLEO/OFC/ECOC 已单独按来源检索：内容集中在光纤传感、激光器与光通信，只有“汽车 LiDAR 激光二极管照明”“雨天 ToF 精度光学仿真”与深度噪声沾边，没有多专家加权理论。Defense + Commercial Sensing 在 OpenAlex 无独立来源记录，CITA 只索引到生物医学信息技术会议，均未提供可用线索。
- 光学方向给出的是噪声物理，不是现成权重算法；把它变成可用规则仍需要在本任务数据上标定。
