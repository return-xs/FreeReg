# 2026 图像与点云论文模块库

**整理日期：** 2026-11-29。**用途：** 把其他论文里可移植的模块接进 FreeReg，组合成项目首版**主干不训练、输入直接出位姿**的图像到点云配准系统。不主张领域首次。

**首版决定：** 复用 FreeReg 的冻结预训练特征，用论文里的**区域压缩检索、结构与细节分层、对应置信筛选**取代原来的直接互最近邻，并用真实三维点与图像像素一次求出位姿。不先求粗位姿再修正，不做孤立软投影小实验。首版从输入到输出**零训练**。

## Literature Landscape

按 [CVPR 2026 正式论文集](https://openaccess.thecvf.com/CVPR2026?day=all)、[ICML 2026 官方日程](https://icml.cc/virtual/2026/papers.html)及 [PMLR 第 306 卷](https://proceedings.mlr.press/v306/)、[NeurIPS 2026 官方论文日程](https://neurips.cc/virtual/2026/papers.html) 筛标题，去重后的匹配链接分别为 4,042、6,628、9,142 条。这是**所抓官方页面的条目数**，不是主会录用数。以配准、三维重建、深度、点云编码、视觉表示、扩散与效率七组关键词筛出候选，再按模块可移植性人工收录 63 篇。CVPR、ICML 用正式论文集确认；NeurIPS 用官方日程确认，下载版本优先取已核题名的公开全文，不能把 arXiv 版叫正式定稿。arXiv 与网页检索作补充；开始时项目没有本地论文库，Gemini CLI 未发现，未把它算成来源。单独的书目索引交叉核验返回 32 条命中、31 条待核验（逐条结果见 `.aris/verify-papers/verified_papers.json`）。这 31 条不计作书目接口已核验；它们的会议归属仍由表中链接的会议官方来源支持，二者不是一回事。

### 论文拆件：原做法、FreeReg 接口和取舍

下表着重区分**论文原模块**和**无需训练的迁移改写**。论文速度和精度不能当作 FreeReg 上的结果；各模块不是简单装载原论文权重。

| 论文及方法位置 | 原文怎么做 | 接到 FreeReg 的哪一段 | 首版怎么选 |
|---|---|---|---|
| **FlashVGGT**（`cvpr-001`，空间压缩描述符与全局注意力）；**WovenAnchor Matcher**（`neurips-347`，AnchorCrossAttention） | FlashVGGT 用压缩描述符充当注意力的键和值；WovenAnchor 用窗口代表点做跨图交流，图内传播另有专门网络 | 在特征融合后、匹配前：对图像网格和点云局部区域各做带有效掩码的池化，保留成员索引。用区域余弦相似度取有限候选区，再用原分辨率特征找精确像素与点。替换 `pipeline/gen_match.py:182` 的直接互最近邻 | **首版核心**。只借压缩和代表锚，不搬学习式压缩、状态空间块或跨图注意力权重；区域检索不估计粗外参 |
| **SFA-DIFT**（`cvpr-392`，LoFFA 与低秩微调）；**RePack then Refine**（`icml-004`，Representation Packing 与 Refiner） | 前者针对草图与照片联合做空间和低频对齐，含学习式低频汇聚和低秩微调；后者学习压缩已有视觉特征，再恢复细节 | 在 `pipeline/gen_feat.py:188` 后，对**同源冻结扩散特征**做掩码归一化平滑供区域检索；匹配精细像素时复用未平滑特征，不重建图像。无规则网格的点云只做邻域池化，不做二维频谱处理 | **首版核心**。借“结构先检索、细节定位置”；不称为复现 LoFFA 或 RePack，也不在主干加低秩微调 |
| **COG**（`cvpr-073`，置信度作为匹配边缘权重） | 点级置信头预测权重，再用最优传输处理不重叠区域 | 在区域内精配后，根据互选、第一和第二候选的分差、局部几何特征的一致性剪掉歧义配对；限制每个区域的配对数，保留画面覆盖 | **首版核心**。只借“低置信允许拒配”，不用训练过的置信头，也不用反复迭代传输；规则分数不是概率 |
| **STELLAR**（`icml-117`，语义与空间分解） | 学习低秩语义标记和空间系数，分别表示“是什么”和“在哪” | 区域描述符只用于查找，像素坐标与真实点号另存，区域池化结果不直接交位姿求解 | **并入首版接口**，不照搬训练和解码器 |
| **LitePT**（`cvpr-213`，浅层卷积、深层注意力）／**Utonia**（`icml-229`，跨域点云权重）／**Invaria**（`neurips-181`，分辨率预测与感受野校准） | 三篇分别解决点云编码效率、跨域预训练和密度变化 | 把 `pipeline/gen_feat.py:101` 的点云特征接口作为替换点。若有可用公开权重，**同一冻结编码器**同时编码图像反投影伪点云和实测点云，再做同空间几何比较；不能只换一边后直接点积 | **完整备选组合**，不为此训练主干；没有合适权重就继续用 FreeReg 的 FCGF。邻域尺度只影响描述子，真实米制坐标保持原样 |
| **IPFP**（`cvpr-012`，Feature Back-Projection via Depth）；**PointDiT**（`icml-159`，点图扩散） | IPFP 用估计深度提升图像特征并在原任务联合训练；PointDiT 直接在稠密点图上去噪 | FreeReg 已从单目深度生成图像侧伪点，见 `pipeline/gen_feat.py:155`。只用伪点几何帮助描述或判别配对；不拿它的尺度求平移 | **保留 FreeReg 已有功能**。不复刻 IPFP 的联合训练，也不引入多步 PointDiT |
| **SplAttN**（`icml-203`，Gaussian Soft Splatting） | 用连续投影支持替代稀疏硬投影，服务于点云补全 | 未知目标相机位姿时不能直接把实测点投到目标图像。只在已有点云侧传感器视角时，可把高斯扩散限制在该原生投影内、用于生成匹配输入；仍保留真实点索引，合成像素不参与位姿求解 | **不进首版**，不再走“先猜位姿再软投影修正”。原生视角不存在时也不强行接入 |

## Ranked Ideas

排序按**能否接进 FreeReg 并直接输出位姿**，不是实验排名。

1. **推荐首版：双层描述符筛选 → 单次位姿求解。** 冻结 FreeReg 图像/深度扩散特征和 FCGF/单目深度模块；用 FlashVGGT、WovenAnchor 的区域检索缩小候选，用 SFA-DIFT 与 RePack 的结构/细节分工保留精定位，用 COG 的拒配思路去除歧义。用真实点与原图像像素直接解一次位姿。这是同一个推理链，而不是逐个模块跑小诊断。
2. **点云表征替换版：保留首版匹配与求解，把几何分支换成同一套冻结预训练点云编码器。** 优先考虑有适合输入及权重的 LitePT 或 Utonia；用 Invaria 的密度与感受野洞察设计邻域选取，不复刻下一分辨率训练。这个版本只替换几何分支，两边描述子必须兼容。
3. **轻量外接计分版：仅作日后可选项。** 如果需要学习，只允许独立匹配计分头读取停止梯度的特征，输出候选分数；不改变任何主干权重、统计量或位姿求解器。不得把它作为首版成功的前提，不训练适配器插回主干，不做端到端反传。

### 首版实际推理链与接线

```text
单张彩色图 + 图像内参                     实测米制点云 + 点云侧原生投影信息（若有）
          │                                             │
冻结 FreeReg 图像特征；几何分支用冻结单目深度      冻结点云几何特征；兼容时复用 FreeReg 深度扩散特征
          └──── 统一保存描述子、原像素坐标、真实点索引与有效掩码 ────┘
                          ↓
        区域池化：结构描述符全局检索，每区只保留有限候选区
                          ↓
     原分辨率局部配对：描述子互选 + 分差拒配 + 区域限额及覆盖
                          ↓
       一次确定性像素—真实三维点位姿求解 → 点云到相机变换 / 失败标志
```

- **输入适配不能偷用外参。** 当前特征流水线读 `rgb_fn`、`dpt_fn` 等文件，点云几何入口最终调用冻结 FCGF，见 `pipeline/gen_feat.py:63` 和 `pipeline/gen_feat.py:188`。深度扩散特征只在点云自带深度图、扫描网格或可知原生传感器投影时复用。任意无组织点云没有这一条件时，用实测点云几何特征对图像侧伪点云的同源几何特征，禁用缺失的跨模态相似度项；不假定两种输入有一样的覆盖，也不拿真值外参去补深度图。点云侧若做栅格化，要保留每个有效像素对应的真实点索引，不从插值深度造参与求解的点。
- **匹配只做一次粗到细，不做粗位姿。** 保留 `pipeline/gen_match.py:145` 的同源特征归一化思想，按有效分支分别打分，缺失分支不补零凑分。区域筛选比较池化特征，精配读取原始成员；默认每个区域只查固定数量候选区，不在未对齐的两套坐标之间直接比距离。保留 FreeReg 逐对特征降维的兼容选项时必须确定性、且算进端到端耗时，不依赖已有缓存。
- **求位姿的最后一步要换，不是原样套 FreeReg。** `tools/pose/__init__.py:150` 现用随机采样和迭代的 PnP，失败还可能返回随机变换；新链改为单次非迭代的 2D–3D 位姿求解（首选用 EPnP 的非迭代初解，不直接假定 OpenCV 的 EPnP 调用没有内部精化；若不能明确关闭，先用归一化线性求解、将旋转投影到合法旋转矩阵，并把近共面或病态构型显式标为失败）。用已知相机内参、空间分布足够的像素—实测点配对。解后只做正深度与残差检查，不再更新位姿；不稳就返回显式失败，不编一个随机结果。按点云→相机约定返回，进入 FreeReg 原评测接口时核对是否需要取逆。单目深度不决定米制平移。
- **主干锁定。** 首版所有预训练组件保持推理模式，关闭梯度，不做微调、低秩适配、蒸馏、测试时优化，也不运行多步扩散采样。若用 FreeReg 的固定噪声时刻扩散中间层，明确它是冻结前向特征读取，启用的前向次数必须固定并计时。单次推理指完整链路无迭代位姿回路，不是限制所有预训练组件合计只能调用一次。

### 交付与验收

- 下一步是**实现一个完整组合并跑端到端评测**，不是只评测某个投影算子。开始写实现时，复制 `pipeline/` 到独立的 `freereg_*` 目录，在 `实验树.md` 登记；将上方接线图落实到实际调用。首版无训练链，烟雾检查做冻结权重加载 → 从原始输入推理 → 保存输出 → 独立评测进程读回，核对变换方向、真实点索引和失败标记。未来若另做外接计分头，再走计分头的训练 → 保存 → 独立加载闭环，主干保持冻结。
- 用 3DMatch、KITTI-DC、ScanNet 的既定配对与阈值与原 FreeReg 比较：内点率、特征匹配召回率、配准召回率、旋转误差、平移误差；另报失败占比，不从召回分母剔除失败。没有足够配对时不伪造误差：明确旋转/平移统计口径及参与样本数。延迟同设备、相同实际输入、批量一、无离线特征缓存，全部推理阶段计时，目标不超过 FreeReg 三倍。
- **本轮只调整文档，没有改模型、训练或运行配准实验。**

## Novelty Verification

- [Hg-I2P](https://openaccess.thecvf.com/content/CVPR2026/html/An_Hg-I2P_Bridging_Modalities_for_Generalizable_Image-to-Point-Cloud_Registration_via_Heterogeneous_Graphs_CVPR_2026_paper.html) 同任务用区域图和投影一致性；“跨模态区域匹配 + 重投影”不是新意。
- [π²](https://neurips.cc/virtual/2026/poster/148690) 已直接预测相机系坐标并闭式解刚体位姿，不用迭代优化；不应宣称领域首个前馈架构。[作者项目](https://github.com/DengH293/P2I) 查阅时称代码和权重还在准备。
- [Diff²I2P](https://openaccess.thecvf.com/content/ICCV2025/papers/Mu_Diff2I2P_Differentiable_Image-to-Point_Cloud_Registration_with_Diffusion_Prior_ICCV_2025_paper.pdf) 已有扩散先验和可微位姿解算；[RayI2P](https://proceedings.iclr.cc/paper_files/paper/2026/hash/49f42aafbcce59b2665640cb9f3d794f-Abstract-Conference.html) 已有射线预测接位姿回归。
- [SparseGraph-I2P](https://arxiv.org/abs/2611.04591) 是预印本，利用深度辅助作粗细几何假设筛选。当前路线坚持在**不产生中间位姿**的情况下完成区域检索和真实点精配；但“粗到细”和“前馈”本身已有先例。首要目标是给 FreeReg 交付不训练的完整系统，不能把模块拼接或求解器替换写成已确认的论文创新。

## External Critical Review

**DeepSeek Flash 对修订版的评审**：冻结主干、区域检索和固定规则拒配可以接在同一条推理链上；最大风险是无原生投影时，两边即使用同一编码器，也会因伪深度、密度、邻域尺度不同而产生不兼容的描述子。评审建议提前核对冻结特征的邻域定义、像素与真实点索引、重复配对及三维退化构型。采纳这些护栏：规则打分保留独立有效掩码，位姿验收检查正深度、像素重投影残差与空间覆盖；不把相似度当校准概率。

**对评审的一处修正**：评审说没有原生投影便缺米制平移尺度，这不适用于本设计的末端。伪点只负责找像素对应；求解输入是**真实米制点和原图像像素**，可靠配对与非退化几何足够时，平移尺度来自真实点。若描述子漂移导致找不到足够可靠的配对，输出失败，不改成默认只有旋转，也不用单目尺度补平移。无原生投影分支的表现尚未验证，与原生投影分支分别报告。

**旧评审不再指导实施**：上一版本围绕粗位姿与一次软投影更新的建议已被本次方向替代，不列入任务。修订版评审只看文字草案，不是独立查新或实验证据，也不视作 `/idea-discovery` 流程已验收。

## 逐篇模块卡与全文索引

**共 63 篇：57 份校验通过的 PDF，6 篇只有已核对的官方摘要。** PDF：CVPR 23、ICML 19、NeurIPS 15，共约 610 MiB。每一份均检查 PDF 文件头、大小和前页题名，并记录 SHA-256。以下原文结果仅说明该论文原任务的表现，不代表在本项目有效。

### CVPR 2026

| ID / 论文 | 原任务 | 做法 | 作者报告的结果 | 可拆模块及边界 | 来源 / 本地 PDF |
|---|---|---|---|---|---|
| cvpr-001 · FlashVGGT: Efficient and Scalable Visual Geometry Transformers with Compressed Descriptor Attention（Zipeng Wang 等） | 多视图重建 | 用少量描述符和密集特征交互，长序列复用描述符 | 原文千图耗时为 VGGT 的 9.3% | 将压缩描述符换成图像块及点云超点，先测单对输入是否真提速 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_FlashVGGT_Efficient_and_Scalable_Visual_Geometry_Transformers_with_Compressed_Descriptor_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-001-rmofnmza/paper.pdf) |
| cvpr-004 · DMAligner: Enhancing Image Alignment via Diffusion Model Based View Synthesis（Xinglong Luo 等） | 图像对齐 | 条件扩散合成对齐视图，动态掩码区分静态背景 | 在 DSIA 上优于所列方法 | 训练用遮挡及光照增强；第一版不跑生成器 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Luo_DMAligner_Enhancing_Image_Alignment_via_Diffusion_Model_Based_View_Synthesis_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-004-pbi192hc/paper.pdf) |
| cvpr-006 · FUSER: Feed-Forward Multiview 3D Registration Transformer and SE(3)$^N$ Diffusion Refinement（Haobo Jiang 等） | 多视点云配准 | 超点加几何交替注意力，先出位姿、可选扩散精修 | 3DMatch 和 ScanNet 多视点云配准报告精度和效率优势 | 借超点交互，不照搬多视输入和多步精修 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_FUSER_Feed-Forward_Multiview_3D_Registration_Transformer_and_SE3N_Diffusion_Refinement_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-006-1csb93yv/paper.pdf) |
| cvpr-010 · Guiding Diffusion-based Reconstruction with Contrastive Signals for Balanced Visual Representation（Boyu Han 等） | 视觉表征 | 在扩散重建图而不是原图上做对比学习 | 多基准报告有效 | 做教师训练目标，避免大生成器上线 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Han_Guiding_Diffusion-based_Reconstruction_with_Contrastive_Signals_for_Balanced_Visual_Representation_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-010-zvtmey55/paper.pdf) |
| cvpr-011 · Hg-I2P: Bridging Modalities for Generalizable Image-to-Point-Cloud Registration via Heterogeneous Graphs（Pei An 等） | 图像到点云配准 | 二维区域和三维区域异构图交互，按投影一致性滤掉错配 | 六个室内外基准报告跨域改善 | 直接基线；图匹配和重投影过滤不宜单独声称新颖 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/An_Hg-I2P_Bridging_Modalities_for_Generalizable_Image-to-Point-Cloud_Registration_via_Heterogeneous_Graphs_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-011-i3hc093x/paper.pdf) |
| cvpr-012 · Image-to-Point Cloud Feature Back-Projection for Multimodal Training of 3D Semantic Segmentation（Jiawei Han 等） | 三维分割 | 用估计深度将图像特征中心反投影到点云空间，训练融合可关闭 | 改善三维分割且保留纯点云推理 | 图像侧三维锚点；要单独评估深度尺度偏差 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Han_Image-to-Point_Cloud_Feature_Back-Projection_for_Multimodal_Training_of_3D_Semantic_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-012-zryeqwqa/paper.pdf) |
| cvpr-015 · Learning Compact 3D Representations from Feed-Forward Novel View Synthesis（Honggyu An 等） | 新视角生成 | 少量可学习标记聚合跨视图特征、只在关键处生成高斯 | 报告内存和特征保真度收益 | 用场景锚点做粗匹配，不需要渲染头 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/An_Learning_Compact_3D_Representations_from_Feed-Forward_Novel_View_Synthesis_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-015-sn351hqr/paper.pdf) |
| cvpr-028 · Vision Foundation Models Can Be Good Tokenizers for Latent Diffusion Models（Tianci Bi 等） | 图像生成 | 冻结视觉基础模型作编码器，另训图像解码器 | 无引导时 80 轮 gFID 2.22 | 先用冻结图像主干加适配层，检查局部定位而非生成分数 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Bi_Vision_Foundation_Models_Can_Be_Good_Tokenizers_for_Latent_Diffusion_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-028-k4u1t9tt/paper.pdf) |
| cvpr-030 · 3D sans 3D Scans: Scalable Pre-training from Video-Generated Point Clouds（Ryousuke Yamada 等） | 点云预训练 | 无标注室内视频重建点云，几何分层聚类与噪声正则 | 49,219 场景；室内语义和实例分割报告改善 | 扩充训练场景；重建噪声需和真实传感器隔离检验 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Yamada_3D_sans_3D_Scans_Scalable_Pre-training_from_Video-Generated_Point_Clouds_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-030-8srj0s2h/paper.pdf) |
| cvpr-033 · A Mixed Diet Makes DINO An Omnivorous Vision Encoder（Rishabh Kabra 等） | 视觉编码 | 同场景彩色、深度和分割表征对齐，同时保留冻结教师的语义 | 报告跨模态表征一致性改善 | 利用点云渲染深度做训练桥梁；场景语义不等于像素对应 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Kabra_A_Mixed_Diet_Makes_DINO_An_Omnivorous_Vision_Encoder_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-033-5gvmdwgv/paper.pdf) |
| cvpr-060 · Block-Sparse Global Attention for Efficient Multi-View Geometry Transformers（Chung-Shien Brian Wang 等） | 多视图效率 | 通过少数对应图块替代密集全局注意力 | 相近任务性能下超过三倍加速 | 限制跨模态注意力块数，需测漏掉真对应的比例 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_Block-Sparse_Global_Attention_for_Efficient_Multi-View_Geometry_Transformers_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-060-bzi3nk9t/paper.pdf) |
| cvpr-072 · Co-Me: Confidence Guided Token Merging for Visual Geometric Transformers（Yutian Chen 等） | 多视图效率 | 轻量置信预测器，合并低分图块并保留覆盖 | VGGT 与 Pi3 最高加速 21.5 倍与 20.4 倍 | 保覆盖下压缩，不把重建时的极限数字搬到配准 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Co-Me_Confidence_Guided_Token_Merging_for_Visual_Geometric_Transformers_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-072-lyqcudhk/paper.pdf) |
| cvpr-073 · COG: Confidence-aware Optimal Geometric Correspondence for Unsupervised Single-reference Novel Object Pose Estimation（Yuchen Che 等） | 物体位姿 | 置信度作为最优传输边缘权重，降低不重叠区域影响 | 无监督版本匹配所比有监督方法；有监督版优于所比方法 | 学可拒绝配对的软权重，原文不是大场景配准 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Che_COG_Confidence-aware_Optimal_Geometric_Correspondence_for_Unsupervised_Single-reference_Novel_Object_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-073-f77y9d3i/paper.pdf) |
| cvpr-094 · DGGT: Feedforward 4D Reconstruction of Dynamic Driving Scenes using Unposed Images（Xiaoxue Chen 等） | 驾驶场景重建 | 前馈分别建模运动、可见性，扩散仅用于渲染细化 | 三个驾驶数据集报告域内和零样本优势 | 把动态物体从可靠匹配区域分离 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_DGGT_Feedforward_4D_Reconstruction_of_Dynamic_Driving_Scenes_using_Unposed_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-094-4a4ywjsn/paper.pdf) |
| cvpr-171 · GGPT: Geometry-Grounded Point Transformer（Yutong Chen 等） | 稀疏视图重建 | 稀疏三维锚点加注意力细化稠密点图 | 报告跨重建主干、跨数据集泛化 | 可用粗对齐后的可靠锚点，不照搬前置优化 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_GGPT_Geometry-Grounded_Point_Transformer_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-171-38dsckeh/paper.pdf) |
| cvpr-213 · LitePT: Lighter Yet Stronger Point Transformer（Yuanwen Yue 等） | 点云编码 | 高分辨率浅层卷积，低分辨率深层注意力，三维位置编码 | 相较 Point Transformer V3 约快两倍、内存约一半 | 点云轻量主干的可替换候选 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Yue_LitePT_Lighter_Yet_Stronger_Point_Transformer_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-213-w71_9tus/paper.pdf) |
| cvpr-224 · MD2E: Modeling Depth-to-Edge Cues for Monocular Metric Depth Estimation（Chao Ning 等） | 米制深度 | 以深度边缘监督定位，用频谱统计估尺度 | 多个相机及数据集报告改善 | 检查边缘能否发现尺度漂移，不用其替代真实相机内参 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Ning_MD2E_Modeling_Depth-to-Edge_Cues_for_Monocular_Metric_Depth_Estimation_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-224-wl7d2tgn/paper.pdf) |
| cvpr-259 · PatchScene: Patch-based Voxel Diffusion Model for Large-Scale Scene Completion（Qingdong Xu 等） | 场景补全 | 体素块扩散，按置信融合，利用近远密度差 | SemanticKITTI 报告改善，并从 20 米训练范围迁移到 50 米 | 用观测与生成分标记做训练，不让虚构点直接定姿态 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Xu_PatchScene_Patch-based_Voxel_Diffusion_Model_for_Large-Scale_Scene_Completion_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-259-0ucnim4u/paper.pdf) |
| cvpr-270 · PointNSP: Autoregressive 3D Point Cloud Generation with Next-Scale Level-of-Detail Prediction（Ziqiao Meng 等） | 点云生成 | 下一尺度预测代替逐点自回归 | ShapeNet 上报告质量和效率优势 | 借粗到细层级，不把自回归解码放入前馈首版 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Meng_PointNSP_Autoregressive_3D_Point_Cloud_Generation_with_Next-Scale_Level-of-Detail_Prediction_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-270-lb16k5r_/paper.pdf) |
| cvpr-271 · Points-to-3D: Structure-Aware 3D Generation with Point Cloud Priors（Jiatong Xia 等） | 三维生成 | 以可见点云初始化结构生成，保留观测几何再补全 | 报告物体与场景的几何保真改善 | 真实观测与生成区域分置信；补全可先当训练扰动 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Xia_Points-to-3D_Structure-Aware_3D_Generation_with_Point_Cloud_Priors_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-271-kf2qq70u/paper.pdf) |
| cvpr-327 · SigLino: Efficient Multi-Teacher Distillation for Agglomerative Vision Foundation Models（Sofian Chaybouti 等） | 多教师蒸馏 | 关系蒸馏和分层采样，合并互补视觉教师 | 视觉定位应用优于从零训练 | 替换扩散特征时加局部关系蒸馏 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Chaybouti_SigLino_Efficient_Multi-Teacher_Distillation_for_Agglomerative_Vision_Foundation_Models_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-327-zvtz598z/paper.pdf) |
| cvpr-373 · UniDAC: Universal Metric Depth Estimation for Any Camera（Girish Chandar Ganesan 等） | 米制深度 | 相对深度、局部尺度分开预测，处理不同相机类型 | 报告跨相机泛化改善 | 米制尺度分支备选，先测它能否真降位姿误差 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Ganesan_UniDAC_Universal_Metric_Depth_Estimation_for_Any_Camera_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-373-wjafr780/paper.pdf) |
| cvpr-392 · When Lines Meet Textures: Spatial-Frequency Aligned Diffusion Features for Cross-Sparsity Correspondence（Mingrui Zhu 等） | 草图与照片匹配 | 干净扩散特征加低频汇聚，联合空间和频域对齐 | PCK@5 平均提升 2.20%（原任务） | 重点借稀疏几何对纹理的训练约束，保留深度断点 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Zhu_When_Lines_Meet_Textures_Spatial-Frequency_Aligned_Diffusion_Features_for_Cross-Sparsity_CVPR_2026_paper.html) · [PDF](../research-wiki/pdf-library/CVPR2026/cvpr-392-o5t7q5pn/paper.pdf) |

### ICML 2026

| ID / 论文 | 原任务 | 做法 | 作者报告的结果 | 可拆模块及边界 | 来源 / 本地 PDF |
|---|---|---|---|---|---|
| icml-001 · 3D MeanFlow: One-Step Point Cloud Completion and Generation via Average-Velocity Transport（Haowen Zhong 等） | 点云补全与生成 | 单步平均速度传输，并按收益选择是否补全 | 原任务约一个数量级采样提速，报告检测收益 | 单步或只供教师，不让补全点参与首版位姿求解 | [正式论文集](https://proceedings.mlr.press/v306/zhong26b.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-001-b2yup0xx/paper.pdf) |
| icml-002 · Compression as Adaptation: Implicit Visual Representation with Diffusion Foundation Models（Zongyu Guo 等） | 视觉压缩 | 用冻结生成模型的低秩适配参数编码视觉内容 | 极低码率下报告视频感知质量改善 | 紧凑场景条件备选；需核算逐实例适配成本 | [正式论文集](https://proceedings.mlr.press/v306/guo26e.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-002-npuo7tj2/paper.pdf) |
| icml-004 · RePack then Refine: Efficient Diffusion Transformers with Vision Foundation Models（Guanfang Dong 等） | 图像生成 | 先压缩基础特征，再针对性恢复高频 | ImageNet 生成 FID 1.82 到 1.65 | 粗匹配压缩、候选局部精化；不迁移生成质量数字 | [正式论文集](https://proceedings.mlr.press/v306/dong26l.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-004-n8mbnvig/paper.pdf) |
| icml-005 · RGGT: A Generative-Prior-Guided Transformer for Unified Rigid and Non-Rigid Point Cloud Registration（Chengyu Zheng 等） | 点云配准 | 生成先验、模态内外交互、对应与重建双监督 | 在多个刚性与非刚性基准报告改善 | 可借监督，但生成先验加配准已有人做 | [正式论文集](https://proceedings.mlr.press/v306/zheng26ab.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-005-n43g87l_/paper.pdf) |
| icml-006 · Scalable and Differentiable Point-Cloud Registration Using Maximum Mean Discrepancy（Rixon Crane 等） | 点云配准 | 随机傅里叶特征近似分布差，优化层可微 | 目标计算随点数线性，报告部分重叠下应用 | 做辅助分布损失，不把非线性迭代放入首版 | [正式论文集](https://proceedings.mlr.press/v306/crane26a.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-006-gq_3wu_u/paper.pdf) |
| icml-008 · Veda: Scalable Video Diffusion via Distilled Sparse Attention（Shihao Han 等） | 视频扩散提速 | 从密集教师蒸馏可跳过的注意力块 | 测试视频端到端提速 5.1 倍 | 块稀疏训练储备；单对配准未必有同样收益 | [正式论文集](https://proceedings.mlr.press/v306/han26y.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-008-vig2qx1z/paper.pdf) |
| icml-009 · VideoGPA: Distilling Geometry Priors for 3D-Consistent Video Generation（Hongyang Du 等） | 视频几何 | 从几何模型提取密集偏好信号训练视频生成 | 少量偏好对改善时序和形状一致性 | 偏好对可迁移到错配与正配监督，先做普通分类对照 | [正式论文集](https://proceedings.mlr.press/v306/du26q.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-009-dwm81tut/paper.pdf) |
| icml-032 · Boosting Monocular Metric Depth Estimation via Bokeh Rendering（Hangwei Zhang 等） | 米制深度 | 模拟离焦并聚合不同层级离焦线索 | 报告在所测单目模型上改善米制深度 | 低纹理区备选；输入分布和额外耗时要检查 | [正式论文集](https://proceedings.mlr.press/v306/zhang26ax.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-032-zbt7ep6p/paper.pdf) |
| icml-035 · CameraNoise: Enabling Faithful Camera Control in Video Diffusion through Geometry-Flow-Guided Noise Warping（Haoyu Zhao 等） | 视频扩散 | 用几何流扭曲噪声以改进相机控制 | 报告画面质量和轨迹保真改善 | 训练时用已知位姿做重投影特征对照 | [正式论文集](https://proceedings.mlr.press/v306/zhao26l.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-035-0eks8qkc/paper.pdf) |
| icml-061 · DynaTok: Token-Based 4D Reconstruction from Partial Point Clouds（Weirong Chen 等） | 动态点云重建 | 紧凑时空序列特征，分开表示运动和几何 | 补全质量与时间连贯性改善 | 借几何标记给不完整点云编码；不增加视频输入 | [正式论文集](https://proceedings.mlr.press/v306/chen26ee.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-061-if0xno7k/paper.pdf) |
| icml-086 · From Extrinsic to Intrinsic: Geodesic-Guided Representation Learning for 3D Geometric Data（Yuming Zhao 等） | 三维表征 | 测地距离监督学习内在形状与拓扑 | 报告形状识别和非刚性对应改善 | 点云描述子预训练，室外稀疏扫描需检验邻接连通性 | [正式论文集](https://proceedings.mlr.press/v306/zhao26p.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-086-plee_2h5/paper.pdf) |
| icml-087 · From Per-Image Low-Rank to Encoding Mismatch: Rethinking Feature Distillation in Vision Transformers（Huiyuan Tian 等） | 视觉蒸馏 | 末层加宽或保留轻量升维映射 | DeiT-Tiny 分类 74.86% 提到 77.53% 或 78.23% | 学生过窄时先试末层加宽，而非把教师留在推理图 | [正式论文集](https://proceedings.mlr.press/v306/tian26k.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-087-fk6ph1w6/paper.pdf) |
| icml-117 · Learning Sparse Visual Representations via Spatial-Semantic Factorization（Theodore Zhao 等） | 稀疏图像表征 | 把语义与空间权重低秩分开 | 16 个标记下报告重建和分类结果 | 压缩时保留像素定位，测粗候选覆盖率 | [正式论文集](https://proceedings.mlr.press/v306/zhao26t.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-117-pvzgn1we/paper.pdf) |
| icml-158 · PointCHR: Point Cloud Analysis via Curvature-Aware Hyperbolic Rectification（Xinxing Yu 等） | 点云分析 | 按曲率分配表示能力，突出高曲率区域 | 报告多个点云分析基准改善 | 优先保留几何边缘，也要保空间覆盖避免退化 | [正式论文集](https://proceedings.mlr.press/v306/yu26bj.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-158-h6d25ied/paper.pdf) |
| icml-159 · PointDiT: Pixel-Space Diffusion for Monocular Geometry Estimation（Haofei Xu 等） | 单图几何 | 在点图块上做像素空间扩散，以冻结图像特征为条件 | 报告透明等歧义区的几何更加清晰 | 输出可用作图像侧点图教师；多步模型不上线 | [正式论文集](https://proceedings.mlr.press/v306/xu26bm.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-159-yp3swnqb/paper.pdf) |
| icml-166 · PSMix: Robust Point Cloud Recognition through Spectral Domain Mixing（Xin Wei 等） | 点云增强 | 旋转感知的分层频谱混合 | 报告受扰动点云识别更稳健 | 只在不会破坏配对几何的增强中试用 | [正式论文集](https://proceedings.mlr.press/v306/wei26ad.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-166-xcrswo_z/paper.pdf) |
| icml-195 · SIMPC: Learning Self-Induced Mirror-Point Consistency for Unsupervised Point Cloud Denoising（Chengwei Zhang 等） | 点云去噪 | 用表面两侧镜像点约束去噪输出一致 | 报告合成、真实点云均改善 | 研究边缘是否被抹掉，不直接默认去噪有用 | [正式论文集](https://proceedings.mlr.press/v306/zhang26il.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-195-6t1ifhpx/paper.pdf) |
| icml-203 · SplAttN: Bridging 2D and 3D with Gaussian Soft Splatting and Attention for Point Cloud Completion（Zhaoyang Li 等） | 点云补全 | 可微高斯软投影代替稀疏硬投影 | 补全基准报告改善，且 KITTI 图像移除对照表明视觉确实参与 | 优先拆投影核；无初值全局搜索必须先由另一模块解决 | [正式论文集](https://proceedings.mlr.press/v306/li26io.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-203-mntccxba/paper.pdf) |
| icml-229 · Utonia: Toward One Encoder for All Point Clouds（Yujia Zhang 等） | 跨域点云编码 | 室内、室外、物体、遥感等联合自监督 | 报告跨域表征、操作和空间推理迁移 | 作为冻结点云特征对照，不默认比轻量主干快 | [正式论文集](https://proceedings.mlr.press/v306/zhang26gs.html) · [PDF](../research-wiki/pdf-library/ICML2026/icml-229-7cswldc2/paper.pdf) |

### NeurIPS 2026

| ID / 论文 | 原任务 | 做法 | 作者报告的结果 | 可拆模块及边界 | 来源 / 本地 PDF |
|---|---|---|---|---|---|
| neurips-001 · FlashSSM-3D: A Distilled State Space Model for Lightning-Fast Dense 3D Reconstruction（Nyle Siddiqui 等） | 多视重建 | 向无注意力状态空间网络蒸馏三维结构和重投影 | 官方摘要报告 500 多视图不到 10 秒 | 借训练损失，不拿多视图耗时作单对配准预算 | [官方日程](https://neurips.cc/virtual/2026/poster/149335) · 仅官方摘要 |
| neurips-003 · Cross-Modal Prior-Guided Training with Visual Foundation Models for Unsupervised LiDAR Point Cloud Registration（KeZheng Xiong 等） | 激光点云配准 | 视觉教师产伪标签，按可匹配性过滤，推理无额外参数 | 官方摘要报告 KITTI 和 nuScenes 改善 | 对 FreeReg 教师匹配做可信度过滤且避免学生复制错配 | [官方日程](https://neurips.cc/virtual/2026/poster/155262) · 仅官方摘要 |
| neurips-004 · Diffusion Masked Pretraining for Dynamic Point Cloud（Zhuoyue Zhang 等） | 动态点云预训练 | 只对掩码块中心加噪，再预测位置及帧间位移 | 原动作分割任务报告离线和在线精度收益 | 预训练时模拟缺点，固定实测点才可作为位姿约束 | [官方日程](https://neurips.cc/virtual/2026/poster/148526) · [PDF](../research-wiki/pdf-library/NeurIPS2026/neurips-004-qu2c3d9l/paper.pdf) |
| neurips-013 · Register Anything Model for Generalizable and Robust Point Cloud Registration（Zheng Qin 等） | 跨域点云配准 | 几何自适应体素化、归一化与局部粗细匹配 | 报告 12 个基准的内点率与召回改善 | 减少室内与车载密度鸿沟，避免丢失实际米制尺度 | [官方日程](https://neurips.cc/virtual/2026/poster/149369) · [PDF](../research-wiki/pdf-library/NeurIPS2026/neurips-013-j1087zgp/paper.pdf) |
| neurips-014 · Relational Feature Distillation for Lightweight 3D Point Cloud Segmentation（Mohammad Saeid 等） | 轻量点云分割 | 逐点特征加点对关系蒸馏，移除蒸馏头上线 | ScanNet 单次运行 76.6% 平均交并比，基线 76.5% | 先借点对蒸馏，比直接复制教师通道更贴近匹配 | [官方日程](https://neurips.cc/virtual/2026/poster/148750) · 仅官方摘要 |
| neurips-015 · RSPReg: Reliability-aware Structural Prototype Learning for Point Cloud Registration（Arzigul Ahat 等） | 点云配准 | 结构原型及不确定性控制超点匹配权重 | 官方摘要报告低重叠和跨域优势 | 试作可解释权重，须与普通置信头同参数比 | [官方日程](https://neurips.cc/virtual/2026/poster/152998) · 仅官方摘要 |
| neurips-016 · Scaffold3D: SfM-Conditioned Pointmap Prediction for Multi-View 3D Reconstruction（Frano Rajič 等） | 多视重建 | 使用图像块对齐的稀疏三维锚和坐标校正 | 官方摘要报告多个重建基准上的改善 | 粗位姿后才可借投影锚；不能假定已知真实姿态 | [官方日程](https://neurips.cc/virtual/2026/poster/148928) · 仅官方摘要 |
| neurips-018 · TurboVGGT: Fast Visual Geometry Reconstruction with Adaptive Alternating Attention（David Huang 等） | 多视重建效率 | 本地注意力和自适应稀疏全局注意力交替 | 报告保持重建质量且推理更快 | 固定图像与点云交互预算，然后测试区域选取 | [官方日程](https://neurips.cc/virtual/2026/poster/151960) · [PDF](../research-wiki/pdf-library/NeurIPS2026/neurips-018-pz_i92k6/paper.pdf) |
| neurips-020 · π²: A Simple Framework for 2D-to-3D Registration（Hao Deng 等） | 图像到点云配准 | 回归每个输入点在相机系的位置，再闭式求刚体变换，射线作训练约束 | 官方摘要报告约 25 帧每秒；KITTI、nuScenes 成功率高 2.47、6.72 个百分点 | 最接近坐标回归路线的直接对照；不能宣称首个前馈 | [官方日程](https://neurips.cc/virtual/2026/poster/148690) · 仅官方摘要 |
| neurips-048 · Beyond Distribution Matching: Self-Supervised Representation Forcing for Few-Step Video Generation（Junyi Chen 等） | 视频蒸馏 | 高噪学生学习低噪教师的中间表示 | 报告闪烁和运动质量改善 | 用完整场景的教师教遮挡或下采样的学生 | [官方日程](https://neurips.cc/virtual/2026/poster/154363) · [PDF](../research-wiki/pdf-library/NeurIPS2026/neurips-048-p16ne4zx/paper.pdf) |
| neurips-051 · Binding Visual Features Point by Point（Udith Haputhanthri 等） | 图像区域绑定 | 用显式坐标指点训练，引导内部视觉搜索 | 报告多物体绑定错误降低 | 点云查询加入位置指向，测重复结构串配 | [官方日程](https://neurips.cc/virtual/2026/poster/148298) · [PDF](../research-wiki/pdf-library/NeurIPS2026/neurips-051-68tim6fc/paper.pdf) |
| neurips-056 · BridgeMVS: Bridging Multi-View Stereo and Monodepth via Bidirectional Dynamic Fusion（Jianfei Jiang 等） | 多视及单目深度 | 双向融合：单目先验助多视匹配，多视反校尺度 | 报告多个标准重建基准改善 | 粗配后用传感器尺度校正图像深度，错误粗配时需退回 | [官方日程](https://neurips.cc/virtual/2026/poster/151655) · [PDF](../research-wiki/pdf-library/NeurIPS2026/neurips-056-z1a8gveh/paper.pdf) |
| neurips-091 · Depth2Pose: A Pose-Based Benchmark for Monocular Depth Estimation without Ground-Truth Depth（Viktor Kocur 等） | 深度评估 | 用相对位姿而非仅像素深度误差衡量几何价值 | 在困难域外数据，两类指标不总一致 | 用配准结果选择深度教师，不仅看深度分数 | [官方日程](https://neurips.cc/virtual/2026/poster/139479) · [PDF](../research-wiki/pdf-library/NeurIPS2026/neurips-091-2k0_f9pl/paper.pdf) |
| neurips-116 · Déjà View: Looping Transformers for Multi-View 3D Reconstruction（Alessandro Burzio 等） | 多视重建 | 循环共享注意力权重替代大量独立层 | 报告多基准以更少参数到达相当或更高精度 | 固定一到两层细化次数，作为第二版速度消融 | [官方日程](https://neurips.cc/virtual/2026/poster/154303) · [PDF](../research-wiki/pdf-library/NeurIPS2026/neurips-116-_1fkc4o5/paper.pdf) |
| neurips-129 · F2G-Pose: Geometry-Aware Foundation Feature Lifting for Direct RGB-D Category-Level Object Pose Estimation（Jinyu Zhang 等） | 物体位姿 | 密集视觉特征提升到局部点云，融合后联合预测位姿和形状 | 原物体任务报告约 28 帧每秒 | 借特征提升，不把已有 RGB-D 及物体掩码设定当作未对齐场景 | [官方日程](https://neurips.cc/virtual/2026/poster/150550) · [PDF](../research-wiki/pdf-library/NeurIPS2026/neurips-129-t5ujvlvz/paper.pdf) |
| neurips-157 · Generate in Reconstruction Space, Match in Semantic Space: Transport Geometry for One-Step Generation（Hugues Van Assel 等） | 单步图像生成 | 在冻结语义空间做软传输匹配 | 原 ImageNet 生成实验报告 FID 大幅降低 | 借软分布监督，避免只对齐全局语义而丢失位置 | [官方日程](https://neurips.cc/virtual/2026/poster/150849) · [PDF](../research-wiki/pdf-library/NeurIPS2026/neurips-157-tlqbtq9_/paper.pdf) |
| neurips-181 · Invaria: Learning Scale and Density Invariance in Point Clouds via Next-Resolution Prediction（Chun-Peng Chang 等） | 点云表示 | 预测下一分辨率并校准感受野 | 报告降低分辨率的 ScanNet 分割更稳，输入标记平均少约 40% | 多密度训练优先；米制位姿的坐标显式保留 | [官方日程](https://neurips.cc/virtual/2026/poster/152764) · [PDF](../research-wiki/pdf-library/NeurIPS2026/neurips-181-n005liev/paper.pdf) |
| neurips-199 · Manifold Embedding of Deep Image Features for Image Matching via Neural Adjoint Maps（Nafie El Amrani 等） | 图像匹配 | 深特征流形与谱算子，学习非线性对应 | 报告多个零样本稠密匹配基准改善 | 图像网格、点云邻接各自做谱约束；推理不做大特征分解 | [官方日程](https://neurips.cc/virtual/2026/poster/149523) · [PDF](../research-wiki/pdf-library/NeurIPS2026/neurips-199-4qaw2uhy/paper.pdf) |
| neurips-239 · PointForward: Feedforward Driving Reconstruction through Point-Aligned Representations（Cheng Chi_ 等） | 驾驶场景重建 | 用世界坐标中的点作为图像特征查询 | 报告驾驶重建基准改善 | 可保留真实点作查询，未知位姿时先做无投影粗检索 | [官方日程](https://neurips.cc/virtual/2026/poster/148350) · [PDF](../research-wiki/pdf-library/NeurIPS2026/neurips-239-vvz4hm15/paper.pdf) |
| neurips-257 · REPA-G: Test-Time Conditioning with Representation-Aligned Visual Features（Nicolas Sereyjol-Garros 等） | 扩散条件控制 | 通过区域及全局特征相似度推理引导生成 | 报告 ImageNet、COCO 生成结果 | 借区域相似度作为前馈打分或训练约束，不做在线迭代 | [官方日程](https://neurips.cc/virtual/2026/poster/148903) · [PDF](../research-wiki/pdf-library/NeurIPS2026/neurips-257-m6yggqal/paper.pdf) |
| neurips-347 · WovenAnchor Matcher: Specialized Intra- and Inter-Image Context Modeling for Feature Matching（Zhiyang Li 等） | 图像匹配 | 图内横纵传播，图间用窗口锚点作交叉注意力 | MegaDepth 位姿 AUC@5° 66.1，同设定提高 2.0 点 | 图像网格和点云邻域分别编码，只在锚点上交互 | [官方日程](https://neurips.cc/virtual/2026/poster/155912) · [PDF](../research-wiki/pdf-library/NeurIPS2026/neurips-347-huogrkwh/paper.pdf) |

## 复查入口

- [研究知识库](../research-wiki/index.md)：优先拆解的 12 篇。
- [可筛选的文件清单](../research-wiki/library-2026.md)：正式或日程链接、PDF 来源、项目根目录相对路径、大小和校验值。
- `.aris/verify-papers/i2p26/coverage.json`：四批独立摘要提取的 ID 覆盖记录。

<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:START -->
## Evidence Gate
**Status:** BLOCKED

The workflow is not complete. Required stage evidence is missing:
- BLOCKED: novelty-check review evidence missing (status=done)
- BLOCKED: research-review evidence missing (status=pending)
- BLOCKED: research-refine-pipeline evidence missing (status=pending)
<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:END -->
