# 专题：零样本/免训练的局部几何表示（2024–2026）

检索日期：2026-12-04。检索源：arXiv API（按提交日期倒序，6 组查询），辅以已有 `research-wiki/papers` 的 141 篇笔记。目的：为“候选池缺失、真假边 AUC 0.55/0.66”的瓶颈找**不需要训练**、能改变候选质量的模块。

## 检索词

| 组 | 查询 |
|---|---|
| 1 | `all:"zero-shot point cloud registration"` |
| 2 | `all:"image-to-point cloud registration"` |
| 3 | `all:"local geometric descriptor" AND all:"point cloud"` |
| 4 | `all:"scale-invariant" AND all:"point cloud registration"` |
| 5 | `all:"2D-3D matching" OR all:"2D-3D registration"` |
| 6 | `all:"density" AND all:"point cloud registration" AND all:"descriptor"` |

共 86 条去重结果；按“是否免训练、是否能直接替换 FreeReg 组件、是否针对密度/尺度/跨模态”筛出下列条目。

## 入选与判定

| 论文 | 年份/来源 | 免训练可拆用 | 针对的瓶颈 | 本轮角色 | 本地笔记 |
|---|---|---|---|---|---|
| BUFFER-X（ICCV 2025；TPAMI 2026 扩展） | 2025 | **是**（官方 Desc 权重，冻结） | 体素/半径环境相关、学习检测器跨域脆、原始坐标尺度 | **主候选**：输入条件归一化 + 32 维局部描述子 | `papers/seo2025_bufferx_towards_zeroshot.md` |
| UniCorrn（CVPR 2026） | 2026 | 是（已试） | 2D/3D 统一对应 | 前序阴性：整条特征链替换 | `papers/goswami2026_unicorrn_unified_correspondence.md` |
| Utonia（3D 基础模型） | 2026 | 是（已试） | 通用 3D 表示 | 前序阴性：几何分支替换 | `papers/`（见实验树） |
| Cross-Coordinate Correspondence Pruning | arXiv 2026-07 | 摘要未说明（疑似训练式剪枝） | 点云密度两难 | 旁证：密度是 I2P 粗匹配的支配变量 | `papers/liu2026_crosscoordinate_pruning.md` |
| TeaMatch | arXiv 2026-08 | 否（需训练教师+弱学生） | 跨模态表示在噪声/低重叠/歧义下的可靠性 | 反证：训练路线需要标签与域覆盖 | `papers/wang2026_teamatch_crossmodal.md` |
| SparseGraph-I2P | arXiv 2026-11 | 否（需训练/校准） | 粗到细假设选择、内点率 | 同族“选边/筛选”，本项目已判死 | `papers/yu2026_sparsegraphi2p_consistencyguided_hypothesis.md`（已有） |
| ReFineR | arXiv 2026-11 | 否（需要粗位姿 + 离线优化） | 像素级精配准 | 不适用：本项目是全局配准，无粗位姿 | 未单独建页（不入选） |
| GRIP | arXiv 2026-09 | 否（需训练的特征泼溅/Transformer） | 图像网格 vs 无序点云的结构错配 | 不适用：需训练 | `papers/slimani2026_grip_gaussian_rendering.md`（已有） |
| CVSD-Reg | arXiv 2026-08 | 否（需蒸馏训练） | 密度/扫描模式/视角变化 | 不适用：需训练 | 未单独建页（不入选） |

## 领域结论

1. **“密度/尺度/传感器差异”是 2025–2026 年 I2P/点云配准的共同病根**。BUFFER-X 从输入条件解决；Cross-Coordinate 从粗对应剪枝解决；CVSD-Reg 从蒸馏表示解决。三者指向同一问题；在本轮检索范围内，BUFFER-X 是其中少数提供可直接冻结拆用的局部描述子与归一化流程的模块。
2. **2026 年 I2P 新工作大多需要训练**（TeaMatch、GRIP、CVSD-Reg、SparseGraph-I2P、FS-I2P、Angle-I2P 等）。在“本项目不训练”的硬约束下，可探索的是“冻结基础模型 + 输入条件改造”这一小类；这不等于该小类一定有效。
3. **选边/剪枝/假设选择家族仍在发论文，但本项目已把这条线跑到阴性**（OT、结构谱匹配、三专家、动态权重、评分/剪枝/种子/搜索）。这些阴性只否定“在本项目固定候选池上再加一个选边器”，不等于整个家族在别的问题设定下无效；新论文也不能直接改变本项目的“候选池真假边不可分”这一观察。
4. **BUFFER-X 的空白**：论文只验证点云-点云；没有验证“单目伪点云 ↔ 真实点云”。它的尺度归一化能不能抵消单目深度沿视线的畸变、遮挡缺失、伪点云只有可见表面，是未回答的问题，也正是本轮要检验的。
5. **“免训练可用件只有 BUFFER-X”是过强结论，已撤回**。正确表述是：在本轮检索到的 2025–2026 年 I2P 工作中，BUFFER-X 是少数能直接冻结拆用、且明确处理密度/尺度/参考系的模块；是否“唯一值得做”要由机制诊断和对照实验决定，不能由检索结果直接推出。

## 对本项目的直接影响

- 主方案锁定 BUFFER-X：保留扩散分支，只换几何分支；A/B/C 三臂拆分“输入适配”与“描述子替换”。
- 不新开剪枝/选边线；不把 Cross-Coordinate/SparseGraph-I2P 的训练式剪枝当作可搬模块。
- 不把 TeaMatch/GRIP/CVSD-Reg 当作零样本方案；它们只说明“跨模态表示还有训练式解法”，不能用来证明免训练路线的边界或唯一性。
- 文献污染：BUFFER-X 3DMatch Desc 在 3DMatch 上训练；3DMatch 主臂优先用 KITTI Desc（域外），3DMatch Desc 只作域内上界；`redkitchen` 排除，报告单列已暴露场景。

## 待补

- BUFFER-X TPAMI 2026 扩展版的 BUFFER-X-Lite 早退策略（43% 加速）尚未精读；若本轮速度超 3×，再补。
- Cross-Coordinate、TeaMatch 只有摘要；若本轮需要引用其具体数字，必须先取得全文，不能凭摘要写数。
