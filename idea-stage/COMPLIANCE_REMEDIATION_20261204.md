# 流程合规整改清单（按 GPT 2026-12-04 审计）

状态：待执行。原则：能补的补；不能事后补成“已完成”的，如实记为“未完成验收”。

## A. 历史缺口（只能如实记录，不能倒填）

| 缺口 | 处理 |
|---|---|
| 三库六指标/速度未验收（Utonia、结构小试等） | 在 `实验树.md` 对应节点标注“未完成三库六指标/速度验收”；不再声称它们完成了全部规约 |
| 评审覆盖不全（部分方向/代码无 gpt-6-astra max 回执） | 建“方向/方案/代码—提交内容—模型—强度—线程 id—回执”对照表；缺项补提交，补不了的标“未评审” |
| 7 张 PNG 对应约 20 个方向 | 已有图绑定到实际执行版本；缺失的标“无实验前图”，不补画成“实验前完成” |
| `freereg_partialot` 只有 README、`freereg_utonia` 只有脚本 | 两者都在正式实现前停止；标“小试目录，未做正式实现”，不补成完整管线 |
| 冒烟只做“保存预测→重算指标” | 历史实验标“未做模型重载一致性”；新实验按下面 D 的等价流程补 |
| GPU 选卡未逐次记录 | 历史标“无法判定”；新实验启动日志保存 `nvidia-smi` 与设备号 |
| 文献笔记部分 TODO | 建索引；本轮引用到的论文补“原文—条件—本地笔记”三列 |

## B. 本轮新实验开始前必须完成

1. **方向设计**：写“研究动机”、模块替换表、生效前提、方案一/三映射；提交 gpt-6-astra max，回执入报告。
2. **PNG**：画训练/推理两个面板（本轮无训练，训练面板写“无训练”），标清输入、冻结模块、替换模块、维度、匹配、剪枝、求解、输出、三臂差异、计时起止点。
3. **实验树**：在 `实验树.md` 新建本节，父方向写清，子实验逐条列。
4. **隔离目录**：建 `freereg_<module>/`，从 `pipeline/` 复制完整快照，新增模块文件、驱动、README。
5. **冒烟闭环**：构建冻结模型与全部配置 → 保存权重引用/配置/预处理状态 → 退出进程 → 从保存包重建 → 对同一原始输入重新推理 → 核对特征、匹配边、位姿；随机求解单独看波动。
6. **三库六指标 + 速度**：3dmatch 1,210、kitti_dc 342、scannet 4,660；IR/IN/FMR/RR/RRE/RTE；端到端 ≤3× FreeReg，同 GPU、同分辨率、模型常驻、每输入完整前向、同步 GPU、另报加载与尾延迟。
7. **真值隔离**：真值只进评分与标签；推理不读源实测深度、真值位姿、真值重叠区、真值选出的候选。
8. **GPU 日志**：`nvidia-smi` 输出 + 选卡依据 + 实际设备号。
9. **文献索引**：本轮引用的每篇论文写“原文链接/本地 PDF—方法条件—本地笔记路径”。

## C. 本轮不做的

- 不做任何训练/微调/重训匹配器。
- 不在原 `pipeline/` 原地改。
- 不把已判死方向（Utonia、伪 RGB、RoMa 融合、OT、结构选边）重复包装成新方法。
- 不把历史深度/剪枝收益重复计为本轮贡献。

## D. BUFFER-X review 1 新增整改（2026-12-04，thread `01a240a7-cfce-7381-bf03-cb61ff346cdf`）

| # | 评审指出的问题 | 整改 | 证据 |
|---|---|---|---|
| D1 | A2：把未试的 BUFFER-X 写成“前两者已试” | 改为“UniCorrn/Utonia 已试，BUFFER-X 未试” | `EXPERIMENT_PLAN_20261204_bufferx_v2.md` 第 2、8 节 |
| D2 | A4/B4：C−B 同时含描述子、局部归一化、邻域处理，不能叫“描述子单独收益” | 增 C-fixed；C−B 只作整体模块替换，归因看 C−C-fixed/C-zero/C-shuffle | v2 第 4.2 节 |
| D3 | A5：PNG 漏邻域/中心化/参考轴/除半径/掩码/米制坐标 | 重画 `bufferx_diagnostic_20261204.png` | `idea-stage/figures/` |
| D4 | B2：六指标缺定义/分母/计分阶段/基线 | 补第 4.5、7 节 | v2 |
| D5 | B7：3DMatch 训练/测试场景判断错误 | 改为“按检查点记录确认见过/未见/无法核实”；不沿用 UniCorrn 的 redkitchen 判断 | v2 第 6 节 |
| D6 | BUFFER-X 笔记球度方向写反 | 改为 λ3/λ1 | `research-wiki/papers/seo2025_bufferx...md` |
| D7 | 体素/半径应共享估计；KITTI 体素 0.3 m；关键点来自扩散网格 | 全部改正 | v2 第 3 节；笔记“论文与代码差异” |
| D8 | Cross-Coordinate 漏 +8.6% RR 与 MDPE | 补摘要明确内容 | `liu2026_crosscoordinate_pruning.md` |
| D9 | TeaMatch 过度推断 | 删除“免训练只能改输入条件” | `wang2026_teamatch_crossmodal.md` |
| D10 | 资源状态过期 | 更新代码 commit、两版权重与 SHA256 | v2 第 6 节；`实验树.md` |
| D11 | “只读诊断”不能豁免目录/图/评审 | v2 明确仍建 `experiments/freereg_bufferx/` + 完整 pipeline 副本 | v2 第 5 节 |
| D12 | 旧 24 对真假边标签混入预测深度误差 | 诊断改用源实测深度 + 目标观测几何 + 真值位姿；旧标签只作第二诊断 | v2 第 4.4 节 |

## E. BUFFER-X review 3 新增阻塞（2026-12-04，thread `01a240d6-1e63-70d2-9a8c-02a5d96bf97a`）

| # | 问题 | 整改 | 证据 |
|---|---|---|---|
| E1 | ball_query 补 0 语义错误、`<=` 应为 `<` | 改为“有邻居重复首个有效索引、无邻居才 0”，严格 `<`；test_ops 参考同步 | `bufferx_desc.py`、`test_ops.py` |
| E2 | C 误用第二级点云 | 半径与 C 描述子改用第一级 `src_down/tgt_down` | `extract_diag.py` |
| E3 | B 的 KITTI 权重/深度过滤错误 | 每对读当前 `cfg.feat.fcgf.pth`；传 `window_s/max_range` | `extract_diag.py` |
| E4 | `smask/tmask` 未用于评测 | 评测先按掩码取描述子/坐标/标签，边再映射回全索引 | `eval_diag.py` |
| E5 | 实测深度缺失当假边 | 分真边/假边/无法评分边，报覆盖率与可评分内点率；另报保守下界 | `eval_diag.py` |
| E6 | 缺结果消失、FMR 未实现 | 冻结清单驱动；缺失/异常保留状态；输出 FMR | `eval_diag.py` |
| E7 | C-shuffle 跨标签不同排列 | 每对先固定排列，两套标签只给同一预测评分 | `eval_diag.py` |
| E8 | 控制样本仍来自成功池 | 改为按排序键+场景规则选补充对，不看成败标签 | `make_pairs_36.py` |
| E9 | 重载只测单侧、固定半径 | 待补实际两进程链闭环（3 对，覆盖两权重/C/C-fixed） | `smoke_chain` 待做 |
| E10 | 流程图几何→扩散错误连线 | 删除该箭头，注明源 RGB 并行送扩散 | `make_bufferx_diagnostic_figure.py` |

## F. BUFFER-X 结果与门禁（2026-12-04）

- 36 对诊断完成：864 行（36 对 × 2 标签 × 6 臂 × 2 种输出），全部 `status=ok`，无缺文件。
- 结果：本固定迁移配置阴性；C 低于 A，且相对 C-zero/C-shuffle 无稳定优势；不进入 48 对/全量。详见 `refine-logs/EXPERIMENT_RESULTS_20261204_bufferx_diag.md`。
- 证据门禁：`idea_discovery_gate.py` 返回 **PASS**；novelty-check 与 research-review 回执均为 gpt-6-astra。
- review 4（thread `01a240f2-dba6-70a3-a0e2-6672acc27afd`）：**STOP**。主排名可信；归因仅限本固定配置；补充对仍来自历史成功池、失败分母/位姿闭环/填充比例等缺口单列保留。结果文档已按 review 4 修正 5 处写反与边界。
- 待办：无（BUFFER-X 轮次收尾）。

## G. UniCorrn 原生前置核查（2026-12-04）

- 计划评审 thread `01a2419a-bd49-7a90-bf37-466a60b76d71`：PROCEED WITH CAUTION。
- 权重/代码锁定通过；同输入重复不一致，真值隔离 `cannot_judge`；两进程重载未通过（3DMatch 16.76°/0.919 m、ScanNet 8.94°/0.161 m、KITTI 0.028°/0.017 m）。
- **STOP**：不跑配准小试/48 对/全量；只说明这条受限推理链目前不可复现，不说明 UniCorrn 原生方法无效。
- 结果：`refine-logs/EXPERIMENT_RESULTS_20261204_unicorrn_native_precheck.md`；代码 `experiments/freereg_unicorrn_native/`。
- 逐层定位（2026-12-05）：图像编码器/序列化/网格 0 差；PTv3 `embedding`（spconv.SubMConv3d）首差 4.321359（895,852/960,000），后续为下游传播；严格确定性无法拦截 spconv → STOP。结果 `refine-logs/EXPERIMENT_RESULTS_20261205_unicorrn_native_layer_diag.md`。
- 根因更正（2026-12-05）：旧入口有重复 `grid_coord`（spconv 要求唯一），并非 spconv 内核不可复现。按体素去重后，原 spconv 路径同进程 0、两进程逐元素相同；自写确定性 `SubMConv3d` 也可复现且语义一致（1e-5 量级、内点集合相同），作为可选后备。**上一轮 STOP 作废；未跑六指标，不构成性能结论**。结果 `refine-logs/EXPERIMENT_RESULTS_20261205_unicorrn_native_detspconv.md`。外部评审 thread `01a24404-92f5-7993-8548-0041f9f8f05d`：**PROCEED WITH CAUTION**，放行“固定去重规则 + 原 spconv”小试，替换默认关闭。环境事实：原生路径只能在 `return-unicorrn` 跑，`return-freereg` 无法 import UniCorrn。
