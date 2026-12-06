# FINAL PROPOSAL：BUFFER-X 冻结局部几何编码替换 FCGF（2026-12-04，待启动）

**状态（2026-12-04 更新）**：GPT 结果评审最终判定 **ACCEPT NEGATIVE & MOVE TO BUFFER-X**。官方仓库已在本机 `/home/data/return/paper_exam/BUFFER-X`（commit `07dd9be5a58c9c02213584535592766c9023cebc`）；3DMatch Desc 权重已下载（3.6 MB，SHA256 `daf910b6e2a79c4346a6ef8eeb18b56ffc15b552cc82af091b8b6c0a18116eef`）。详细协议、合规对照与待 GPT 裁定问题见 `refine-logs/EXPERIMENT_PLAN_20261204_bufferx_v2.md`（v1 保留供审计）；流程图见 `idea-stage/figures/bufferx_diagnostic_20261204.png`。本文件是启动方案，不是已执行结果；review 1 只放行 36 对描述子诊断，未放行正式管线/全量。

## 研究动机

UniCorrn 描述子直接替换已阴性：3DMatch B 与 A 打平、ScanNet 净退 1–2 对、KITTI B 0/16；白化无稳定增益。失败机制指向匹配阶段的描述子分布失衡：KITTI 点云归一化半径约 49–68 m，3DMatch 约 1–4.5 m；单位球归一化没有同时消除米制网格、局部采样密度和图像纵横比变化。BUFFER-X（ICCV 2025）正是针对局部尺度、密度、参考方向不一致的零样本点云配准：密度相关邻域选择、局部坐标归一化、冻结 Mini-SpinNet 局部描述子。

本轮要验证：**局部尺度和采样密度不一致，是否在进入编码器之前就破坏了几何对应。** 与 UniCorrn 的区别是保留扩散分支、只替换几何模块；与 Utonia 的区别是使用专门服务几何匹配的局部描述子及配套输入条件。生效前提：单目预测深度仍保留可对应的局部形状；它不能修复任意几何畸变。

## 待拉取

- 官方代码：`https://github.com/MIT-SPARK/BUFFER-X`
- 公开权重：按官方 README 下载；固定一个检查点、一个中间尺度，记录 SHA256、配置、版本。
- 本机建议路径：`/home/data/return/paper_exam/BUFFER-X`；在 FreeReg 侧建 `experiments/freereg_bufferx/`，复制完整 `pipeline/`。

## 三臂

| 臂 | 定义 |
|---|---|
| A | 当前 FreeReg 变体：DA3 + 严格输入 + τ=0.3 + 加权 RANSAC 20px/2000 + 10→5 精修 + pose_fix；原扩散特征 + FCGF |
| B | 仅增加预定的两侧点云采样/密度适配，保留 FCGF；用于拆“输入适配”收益 |
| C | 在 B 基础上，两侧 FCGF 同时替换为 BUFFER-X 完整局部描述子模块（含必要的局部归一化） |

三臂保持相同查询关键点、扩散分支、融合权重、剪枝和求解；求解始终使用原米制坐标。每臂求解 seed 0/1/2。

## 冒烟与样本

1. 三库各 1 对：冻结加载 → 前向 → 保存权重引用/配置/预处理 → 退出进程 → 独立重载 → 同输入推理；比较描述子、匹配边、位姿。重载容差先声明（目标 1e-5；若模型有不可消除的非确定性，必须如实记为“未通过”而不是放宽容差）。
2. 冒烟通过后冻结新 48 对：3DMatch/ScanNet 各 8 历史池缺失 + 8 由 A 臂 seed 0/1 稳定成功；KITTI 4 段×4。选择过程不看 B/C 结果。
3. 预估单卡 4090 两小时预算；若超，先降样本而不是删对照。

## 门槛

- 每次重复，C 相对 A：3DMatch/ScanNet 各净增 ≥2/16，控制组新增失败 ≤1；KITTI 不退。
- C 相对 B：两个室内库合计稳定净增 ≥1，其他库不退，证明收益不全来自输入适配。
- 两个室内库 top-1 真对应 +≥5 个百分点，top-16 不降。
- 三库六指标；端到端 ≤3× 原版 FreeReg；共同成功集误差不恶化 >5%。
- 失败即停：接口/真值隔离/重载任一失败；只有区分分数涨、没有配准净增；任一库稳定净退。

## 与已判死方向的区分

- UniCorrn：保留扩散分支，只换几何模块；UniCorrn 是整条特征/匹配链替换，已阴性。
- Utonia：BUFFER-X 是专门服务几何匹配的局部描述子 + 密度/局部归一化，不是通用 3D 编码器。
- 伪 RGB/第二匹配源/选边规则：不生成目标纹理、不加匹配源、不加选边器。

## 合规

- 建 `experiments/freereg_bufferx/` 并复制完整 `pipeline/`；不在原 `pipeline/` 原地改。
- PNG 画 A/B/C 三列，标清输入、BUFFER-X 局部模块、32 维描述子、局部归一化、共同后端、权重来源、无训练、真值只连评分。
- 方向、方案、代码三次提交 gpt-6-astra max，均含研究动机；保留回执。
- GPU 选卡日志、权重 SHA256、文献条目（BUFFER-X）、实验树节点。
