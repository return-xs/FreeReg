---
type: paper
node_id: paper:han2026_veda_scalable_video
title: "Veda: Scalable Video Diffusion via Distilled Sparse Attention"
authors: ["Shihao Han", "Hao Yang", "Xiaofeng Mei", "Xinting Hu", "Yi Jiang", "Xiaojuan Qi"]
year: 2026
venue: "ICML 2026"
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: ["视频扩散", "稀疏注意力", "推理加速"]
added: 2026-12-04T00:00:00Z
---

# Veda: Scalable Video Diffusion via Distilled Sparse Attention

## One-line thesis

视频扩散模型生成质量下降的真正原因不是“稀疏比例太高”，而是稀疏掩码没有对齐全注意力在 tile 粒度上的结构；Veda 把 tile 选择当成一个显式的全注意力重建问题来蒸馏，从而在 90%–95% 稀疏度下仍能保持生成质量并换来实际加速。

## Problem / Gap

- 要解决的问题：高分辨率、长时长视频扩散 Transformer 的自注意力开销随 token 数呈平方增长，长序列上注意力占总耗时 92%（Waver-T2V-12B，720P、241 帧）。
- 现有方法缺什么：
  - 静态模式方法（SVG、STA 等）靠人工或离线统计定义时空稀疏模式，无法适应不同 head、不同扩散时间步上学到的注意力结构，高稀疏度下出现水波纹、几何扭曲、时间闪烁。
  - 动态方法（VSA、VMOBA 等）用平均池化或低秩近似估计 tile 重要性，但 tile 重要性只是通过扩散损失“隐式”学出来的，没有显式监督去保留全注意力的 tile 结构；平均池化又会把 tile 内尖锐的注意力峰值抹平。
  - 论文的实测：在固定 90% 稀疏度下，用全注意力 Top-k 构造的 Oracle 掩码能保持质量，而平均池化掩码的 tile recall 只有 34.2%，Oracle 是 66.4%，说明瓶颈是掩码质量而不是稀疏比例本身。
- 为什么难：注意力在 head 之间、层之间、时间步之间高度异质（图 6 显示同一层不同 head 的 recall 从 20.5% 到 80.9% 不等），统一的 tile 划分必然对某些 head 过度聚合、对另一些 head 聚合不足；同时稀疏掩码必须落到 GPU 的 tile 粒度才能变成真实墙钟加速，不能只在 FLOPs 上好看。

## Method

整体流程：训练时先用全注意力分支算出每个 query tile 对每个 key tile 的参考分数（tile 内取最大值），按 query 做 Top-k 得到 Oracle 掩码；一个轻量估计器从压缩后的 tile 统计量预测同样的分数，用行方向 KL 散度对齐 Oracle 分布；推理时只用估计器给出的 Top-k 掩码，通过自定义 tile-skipping kernel 跳过未选中的 key tile。每个 head 的 tile 时空划分（时间、高、宽三个方向怎么切）在离线校准集上按“稀疏输出与全注意力输出的均方误差最小”逐层逐 head 搜索。训练分两阶段：先冻结主干只训估计器 1000 步，再解冻全部参数在目标稀疏度下稀疏微调（1B/1.3B 规模 23k 步）。推理走单条稀疏路径，不再计算全注意力。

### 架构总览（模块清单）

| 模块 | 输入 | 输出 | 一句话作用 |
|---|---|---|---|
| 全注意力 tile 分数构造 | 全注意力图 A*（N×N） | 每个 query tile 的 key tile 分数与 Top-k Oracle 掩码 | 给稀疏选择提供显式监督目标 |
| 统计感知分数估计器 | 每个 tile 的 Avg/Max/Min 三元统计、head 专属投影 | 预测的 tile 分数矩阵 | 用极轻量的 MLP 复现 Oracle 排序 |
| 蒸馏损失 | 预测分数、Oracle 分数 | 行方向 KL 损失 | 显式对齐 tile 分布，而不是靠扩散损失隐式学 |
| Head-aware Tiling 搜索 | 校准集、候选 tile 划分集合 | 每层每 head 的 (pt, ph, pw) 配置 | 缓解 head 间时空结构异质造成的结构性错配 |
| Tile-skipping 稀疏注意力核 | Q/K/V、二值 tile 掩码 | 稀疏注意力输出 | 把理论稀疏变成墙钟加速 |
| 两阶段训练协议 | 冻结/解冻的主干、估计器 | 可部署的稀疏模型 | 稳定地把预训练全注意力模型迁移到高稀疏度 |

### 模块 1：全注意力 tile 分数构造（Oracle 目标）

- **解决什么问题**：现有动态方法没有“什么才算好掩码”的显式定义；这一步把全注意力转成 tile 级的参考排序。
- **输入 / 输出**：输入是全注意力的 token 级注意力图 A* = Softmax(QKᵀ/√d)，形状 N×N；输出是每个 query tile 对每个 key tile 的目标分数 S^tgt，以及按行取 Top-k 后的二值 Oracle 掩码。
- **关键运算**：对 tile 对应的 query-key 区域取最大值，S^tgt_ij = max_{(u,v)∈Tile(i,j)} A*_uv；然后对每个 query tile 保留分数最高的 k 个 key tile。用最大值而不是平均值，是因为注意力分布尖峰化，平均会把关键的高频信号和背景噪声混在一起。
- **设计动机**：tile 选择在硬件上必须按块做，所以监督也应该按块定义；最大值池化保留“这个块里是否存在强依赖”，与后续 Top-k 的排序目标一致。
- **消融证据**：论文没有单独消融 max-pooling 目标，但给出了 Oracle 与平均池化的对照：90% 稀疏度下 Oracle recall 66.4%，平均池化 34.2%，生成质量差距明显。

### 模块 2：统计感知分数估计器

- **解决什么问题**：推理时不能再算全注意力，需要一个便宜的函数从压缩表示预测 tile 分数；同时平均池化会漏掉 tile 内的极值。
- **输入 / 输出**：输入是每个 query tile 和 key tile 的 TripPool 描述子（Avg、Max、Min 三个统计量拼接），输出是 query tile i 与 key tile j 的预测分数 S^pred_ij。
- **关键运算**：TripPool[·] = Avg[·] ⊕ Max[·] ⊕ Min[·]；每个 head 有独立的投影 φq、φk，把统计量映射到共享隐空间，再用点积算分数 S^pred_ij = φq(TripPool[Q̃_i])·φk(TripPool[K̃_j])ᵀ/√d′。估计器本身是极轻量的 MLP。
- **设计动机**：注意力是尖峰稀疏的，只看均值会把“块里有一个很强对应”这种信号稀释掉；把最大值和最小值也放进去，等于把 tile 内的动态范围显式告诉估计器。head 专属投影则是因为不同 head 关注的空间/时间范围不同。
- **消融证据**：表 2 在冻结主干、只训估计器的设置下比较池化方式的重建 MSE：Avg 0.965，MaxMin 0.982，Triplet（本文）0.912；三元统计最好。

### 模块 3：行方向蒸馏损失与 stop-gradient

- **解决什么问题**：如果只让扩散去噪损失去塑造稀疏掩码，掩码学习会和生成目标纠缠，既不稳定也不保证保留全注意力结构。
- **输入 / 输出**：输入是 Oracle 分数 S^tgt 和预测分数 S^pred（都按 query tile 行归一化/Softmax），输出是 KL 蒸馏损失。
- **关键运算**：对 S^tgt 做行方向归一化得到 A^tgt，对 S^pred 做 Softmax 得到 A^pred，最小化 L_distill = D_KL(A^tgt ‖ A^pred)，在所有 query tile 和 head 上平均。总损失是 L_diff + L_distill。关键细节是对喂给估计器的主干特征做 stop-gradient（sg），让掩码学习不反传去改主干特征。
- **设计动机**：作者实验发现，如果让梯度回传到基础模型，生成质量会明显下降；这说明“让生成主干自己学会怎么做稀疏注意力”会破坏预训练表示。stop-gradient 把“学掩码”和“学特征”解耦，训练更稳。
- **消融证据**：论文只给出定性观察（允许梯度回传会导致明显退化），没有报告具体掉点数字；stop-gradient 的定量消融论文未单独给出。

### 模块 4：Head-aware Tiling 搜索

- **解决什么问题**：统一 tile 划分无法适配不同 head 的时空感受野；有的 head 主要看局部空间，有的 head 主要看长程时间。
- **输入 / 输出**：输入是校准集样本、候选划分集合 Ω = {(pt, ph, pw) | pt·ph·pw = B}（B 为硬件 tile 大小，例如 128），输出是每层每 head 的最优划分 π*_{l,h}。
- **关键运算**：对每个候选划分 π，按该划分把 token 分成 tile，构造 Oracle Top-k 掩码，执行稀疏注意力得到输出 O^sp，再与全注意力输出 O^fu 比较，取期望均方误差最小的 π：π* = argmin_π E_x‖O^fu(x) − O^sp(x;π)‖²。搜索是离线的，不在推理时做。
- **设计动机**：与其让模型自己学 tile 形状，不如在固定的硬件 tile 预算下，直接选“最能保留全注意力输出”的时空切法；这样不增加推理开销。
- **消融证据**：与最优静态配置 [4,4,8] 相比，head-aware tiling 在所有指标上更好，Motion Quality +7.2%，Overall Quality +9.6%（图 10）。

### 模块 5：Tile-skipping 稀疏注意力核

- **解决什么问题**：稀疏掩码如果只是把一些位置置零，GPU 仍然可能按稠密矩阵算，FLOPs 降了但墙钟不降。
- **输入 / 输出**：输入是 Q/K/V tile、二值 tile 选择掩码，输出是只对选中 key tile 计算的注意力结果。
- **关键运算**：基于 ThunderKittens DSL，利用 Hopper 的 TMA 异步拷贝和 WGMMA；producer warp 只把被选中的、非连续的 key/value tile 搬进共享内存环形缓冲，consumer warp 在缓冲上做张量核矩阵乘，把稀疏访存延迟藏在稠密计算后面。在 480P、81 帧（序列长约 34K）上达到 FlashAttention-3 约 80% 的 MFU；生成监督热力图的 TileLang 核达到约 0.9× FA3 吞吐。
- **设计动机**：只有把“跳过 tile”落实到真实的内存搬运和计算调度，稀疏才有端到端意义；否则掩码准备和 gather 开销会吃掉收益。
- **消融证据**：论文未单独消融 kernel，只报告了与 FA3 的 MFU 对比和端到端延迟分解（例如 12B、720P、121 帧：MLP 39.5 ms + 掩码准备 1.9 ms + 稀疏注意力 36.9 ms = 78.3 ms，对比稠密 315.3 ms）。

### 模块 6：两阶段训练协议

- **解决什么问题**：直接把预训练全注意力模型拉到 95% 稀疏度容易训练崩溃；现有方法需要手工的、缓慢的稀疏度 warm-up。
- **输入 / 输出**：输入是预训练视频扩散主干和随机初始化的估计器，输出是目标稀疏度下可推理的模型。
- **关键运算**：第一阶段冻结主干，只优化投影/估计器 1000 步，学习率 6×10⁻⁴，Xavier 均匀初始化；第二阶段解冻全部参数，在目标稀疏度下稀疏微调，主干学习率 6×10⁻⁵、估计器 6×10⁻⁴；稀疏比例全程固定，不做 warm-up。1B/1.3B 模型训练 23k 步，报告 EMA（decay 0.9999）权重。
- **设计动机**：先用显式蒸馏把掩码估计器拉到“接近 Oracle”的起点，再让主干适应稀疏执行，避免一上来就用坏掩码破坏预训练特征。
- **消融证据**：论文未给出“有无两阶段”的对照表，只报告该协议下训练稳定、无需稀疏度 warm-up；这属于工程性声明，证据强度中等。

## Key Results

- **加速（Waver-T2V-12B，720P、241 帧、95% 稀疏）**：端到端从 19.4 分钟降到 3.8 分钟，5.1×；自注意力 10.5×；注意力占比从 92% 降到 50%。单层延迟从 315.3 ms 降到 78.3 ms（4.03×，121 帧设置）。
- **Wan2.1-T2V-14B（720P、81 帧）**：单层 583.7 ms → 220.7 ms（2.64×）；论文摘要另称端到端 2.63×、自注意力 7.08×。
- **VBench（Waver 1B、480P、81 帧）**：95% 稀疏下 Subject Consistency 0.934（全注意力 0.938）、Background 0.951（0.955）、Motion Smoothness 0.978（0.979）、Aesthetic 0.649（0.655）、Image Quality 0.698（0.693）；FLOPs 1.28×10¹⁶ 对 4.83×10¹⁶，墙钟 30.6 s 对 69.3 s。
- **VBench（Wan2.1 1.3B、480P、81 帧）**：这里是代价最明显的地方。95% 稀疏下 Subject Consistency 0.790（全注意力 0.940）、Aesthetic 0.394（0.629）、Motion Smoothness 0.928（0.977）、Dynamic Degree 0.733（0.844）；90% 稀疏时 Subject 0.887、Aesthetic 0.543，仍低于全注意力。
- **人类评测（Waver-bench 1.0，304 个 prompt，Waver 1B）**：90% 稀疏对全注意力基本打平（例如 Visual Quality 50% vs 49%，Motion Quality 63% 为平局）；95% 稀疏对 VSA 87.5% 稀疏在 Visual Quality 上 54% vs 46%；同等 95% 稀疏下对 VSA 的 Visual Quality 76% vs 24%、Overall 39% vs 16%。
- **代价**：需要训练/微调（不是免训练）；12B/14B 大模型的训练步数、GPU 数量、数据规模论文正文未报告；高稀疏度在 Wan2.1 上质量下降明显。

## Assumptions

- 训练阶段可以访问全注意力图，用来构造 tile 级监督；推理阶段不再需要全注意力。
- 稀疏掩码在 tile 粒度上足够表达重要依赖；tile 大小 B 与硬件匹配（论文示例 B=128）。
- 每个 head 的最优时空 tile 划分可以由一个离线校准集选出来，并且对测试分布仍然成立。
- 估计器输入的主干特征在微调后仍保留足够的 tile 可分性；stop-gradient 能防止特征被掩码目标带偏。
- 评测的“质量不降”主要在 Waver 1B 和 90% 稀疏附近成立；95% 稀疏在 Wan2.1 上并不成立。
- 硬件是 NVIDIA Hopper，kernel 依赖 TMA/WGMMA；换硬件后加速比需要重新验证。

## Limitations / Failure Modes

1. **论文没解决的问题**：作者在结论里承认，掩码准备仍有开销，超过 95% 稀疏度时如何维持高 MFU 还没解决；跨扩散时间步的 tile 分数缓存、自适应稀疏度分配都留作未来工作。也就是说，本文没有解决“每个时间步、每个 head 该花多少计算”的问题，只是固定 Top-k。

2. **论文回避/没讨论的问题**：
   - 论文反复说“无可见质量下降”，但表 1 的 Wan2.1 1.3B 在 95% 稀疏下 Subject Consistency 从 0.940 掉到 0.790、Aesthetic 从 0.629 掉到 0.394，这不是“无可见下降”，作者没有正面讨论这个 backbone 上的退化。
   - 5.1× 是 241 帧、95% 稀疏、注意力占 92% 的特定设置；同一张表里 480P、81 帧的端到端加速只有约 2.26×（69.3 s → 30.6 s），摘要没有强调这个差距。
   - 训练需要全注意力监督和 23k 步以上的微调，成本被“推理加速”的叙事盖住了；12B/14B 的训练成本没有报告。
   - Head-aware tiling 是在校准集上离线搜索的，搜索成本、校准集与测试集的分布差异没有量化。

3. **什么场景会失效**：
   - 注意力结构不是 tile 对齐的：细薄结构、快速运动、强反光/水面、密集小物体，重要依赖可能落在 tile 的边缘或被 max-pool 之外的弱峰漏掉。
   - 极度稀疏（95% 以上）且 backbone 对注意力精度敏感时：Wan2.1 的结果已经显示主体一致性和美学质量明显下降。
   - 训练分布外的分辨率/帧数：tile 划分和校准配置按特定 token 数选，换长宽比或帧率可能需要重新搜索。
   - 非 Hopper GPU 或没有 TMA 的硬件：kernel 的加速前提不成立，可能只剩 FLOPs 收益。

4. **什么条件下会失败**：
   - 当某个 head 的 tile recall 低于约 30%（图 6 中 Layer 1 Head 4 在某种 tiling 下只有 20.5%）时，该 head 的稀疏输出与全注意力偏差大，容易产生结构性伪影。
   - 当目标稀疏度超过论文验证的 95%，或序列长度短到掩码准备（1.9 ms）占比不可忽略时，端到端收益会递减。
   - 当校准集与测试视频的 motion/场景类型差异大，离线选的 (pt, ph, pw) 不再最优，质量会向静态 tiling 退化。

## Reusable Ingredients

- **Tile recall 诊断**：用全注意力 Top-k 作为 Oracle，计算稀疏掩码的 tile 级 recall，可以作为任何“稀疏/近似注意力”模块的通用诊断指标；迁移时只需要能拿到全注意力图。
- **TripPool（Avg+Max+Min）压缩**：把任意一组 token 压成 tile 描述子时，加入极值统计比只用均值更能保留尖峰；可迁移到特征匹配中的块级相似度估计。
- **离线 tiling 搜索**：在固定计算预算下，用“输出 MSE 最小”逐层选 tile 形状，是一种不增加推理成本的工程优化思路。
- **两阶段 stop-gradient 蒸馏**：先冻结主干对齐轻量选择器，再联合微调；可迁移到任何“给预训练大模型加轻量路由/选择模块”的场景。
- **不能直接搬的**：tile-skipping kernel 依赖 Hopper TMA/WGMMA 和 ThunderKittens，移植到其他 GPU 或非注意力算子成本高；整个方法需要训练，不能作为免训练插件直接插到 FreeReg 的冻结扩散特征上。

## Open Questions

1. 在 FreeReg 的冻结扩散特征上，如果只做免训练的 tile 选择（例如用 Q/K 的块统计直接算分数），tile recall 能到多少？不训练估计器是否足够？
2. 95% 稀疏在 Wan2.1 上的退化，是掩码估计误差导致，还是 backbone 本身对注意力精度更敏感？把 Oracle 掩码直接用在 Wan2.1 上能否恢复？
3. Head-aware tiling 的离线搜索结果对分辨率、帧数、场景类型的迁移性如何？换 480P→720P 需要重新搜索多少比例的头？
4. 每个扩散时间步都用同一个估计器和同一套 tiling 是否合理？按时间步自适应分配 Top-k 预算能带来多少质量/速度收益？
5. 掩码准备的 1.9 ms 在更低分辨率或更小模型上占比多大？是否存在一个序列长度阈值，低于它稀疏反而更慢？

## Claims

- 主张 1：稀疏注意力的质量瓶颈是掩码与全注意力 tile 结构的对齐程度，而不是稀疏比例本身。证据强度：强；依据是 90% 稀疏下 Oracle 与平均池化的 recall/质量对照（图 4、图 5）。
- 主张 2：显式蒸馏 tile 分数比让扩散损失隐式学掩码更稳、更准。证据强度：中；依据是 VBench 与人类评测对 VSA 的优势，但缺少同训练预算下“隐式 vs 显式”的严格消融。
- 主张 3：Veda 在 95% 稀疏下不损失生成质量。证据强度：弱到中；Waver 1B 基本成立，Wan2.1 1.3B 明确不成立（Subject 0.790、Aesthetic 0.394）。
- 主张 4：方法能随序列长度近线性扩展。证据强度：中；依据是 50K→245K token 的延迟曲线（25.5→309.1 ms）与 FA3 的 65.6→1576.5 ms 对比，但只在特定硬件和实现下测得。

## Connections

_Auto-generated from graph/edges.jsonl._

当前 `graph/edges.jsonl` 中没有与该论文相连的边。人工可建立的关系：与 VSA、SVG、STA 构成“视频扩散稀疏注意力”同类；与 FlashAttention-3 构成“稠密注意力基线”；与 FreeReg 的冻结扩散特征提取构成“推理加速”弱相关。

## Relevance to This Project

结合 FreeReg（免训练 image-to-point-cloud 配准，冻结扩散特征 + 单目深度，评测 3DMatch/KITTI/ScanNet，指标 IR/IN/FMR/RR/RRE/RTE）：

- **能直接借鉴什么**：tile recall 诊断和 TripPool 的极值统计思想。FreeReg 如果分析扩散特征中 cross-attention 的稀疏性，可以用 tile recall 看“哪些层/头真正参与匹配”，帮助选层；TripPool 可用于把密集特征压成块级描述子做快速候选筛选。
- **不能直接用的原因**：Veda 需要训练估计器并微调整个主干（23k 步、全注意力监督），不是免训练模块；FreeReg 不能训练。它的加速对象是视频扩散的 self-attention，而 FreeReg 的瓶颈通常在特征提取与匹配阶段，且要求推理在 FreeReg 的 3 倍时间内，稀疏注意力 kernel 还绑定 Hopper。
- **如果要用，最小改造**：不改模型，只把 Veda 的“Oracle tile recall”当作分析工具：在冻结扩散特征的某一层上计算全注意力，统计不同 head 的 tile 重要性和 recall 上界，判断是否存在大量可跳过的计算；若存在，再考虑用免训练的块统计 Top-k 做近似，但要先测质量损失是否影响 IR/FMR。
