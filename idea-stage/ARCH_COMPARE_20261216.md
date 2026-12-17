# 三种跨模态架构对比实验设计（2026-12-16）

## 研究动机

假设两侧关键结构边基本可用（但质量可能不对称：RGB 侧好/深度侧差，或相反），下一步核心问题从“单侧边提取”转为“跨模态对应与相互更新”的架构选择。用户提出三种均有必要实验的架构：
1. **A 双分支并行**：Branch RGB-major（RGB 为主帮助深度边 + 提取跨模态对应/特征/描述子）；Branch Depth-major（深度/点云为主帮助 RGB 边 + 提取跨模态对应/特征/描述子）。
2. **B 跨模态循环优化**：一个 block = 一次跨模态对应（以谁为主依实际情况判断），每次对应后更新关键结构边，再进入下一次迭代（类似 VGGT 交替注意力）。
3. **C 嵌套架构**：双分支可能只是跨模态循环中的一个 block。

## 统一协议（公平对照）

- **同一自建前端（仅单侧结构状态，不含跨模态匹配/位姿）**：source = GPT 关键结构边缘词表 + SAM3 masks + DA3 depth → source 3D 角点/边（32 角点，未做 target 验证）；target = raw sparse depth → 两层平面重建 → D/L/B/C/P/J + provenance（111 边/47 角点，raw_verified 47）；**无 FreeReg 分支/缓存对应/A 臂**。front-end 本身没有 pose H。
- **匹配初始化基线 M0（前端 + 一次跨模态角点匹配，无任何边更新/循环）**：在共享前端状态上用自建匹配器（source-dominant CS→CT）得到 H0（离线诊断 5.95°/0.20m，s≈0.989，11 inliers）；target 结构保持 111 边/47 角点不变。M0 是 A 的 RGB-major 分支与 B/C 第一个 block 的共同起点，不是“共享前端”的一部分。
- **对应/描述子定义（training-free）**：自建结构角点描述子 =（3D 位置、入射边方向、夹角、类型 B、源/目标侧身份/ancestry）；兼容图匹配由 `global_scale_pose`（类型/角度/归一化距离/帧角、多峰尺度、RANSAC+Umeyama）产生对应集合与相似位姿假设 `T=sR x+t`。边级对应 = 投影 source 边/先验带与 target 边/骨架的支持率和祖先关联。
- **状态更新**：
  - `T→S`：用当前 target 几何骨架 + 深度一致性验证 source 轮廓，输出 `geometry_supported` / `geometry_supported_depth_conflict` / `depth_consistent_no_boundary` / `not_visible_in_target` / `unsupported` 与 `r_loc`；
  - `R→T`：用当前 source prior boundary 做 source-aware 背景标签合并、近层 raw 平面 + 背景 dense hybrid、B/C/P 过滤、角点 J 重建；保留 raw ancestry/provenance。
- **三种架构实现映射**（`experiments/freereg_arch/arch_compare.py`）：
  - **A**：单次并行，Branch1=RGB-major 匹配 + 更新 target 边；Branch2=Depth-major 反向匹配（CT→CS 求逆）+ 验证 source 边；合并对应按 ancestry 去重 → Umeyama 得 `H_union`；无迭代。
  - **B**：K 轮循环，每 block 依据 `major-side rule`（当前两侧结构质量/置信度）选择 RGB-major 或 Depth-major 匹配 → 对应+位姿 H_k → 更新 S_k,T_k；重新提取角点/骨架作为下一 block 状态。
  - **C**：K 轮循环，每 block 内部并行执行 RGB-major + Depth-major 两分支、ancestry 去重合并对应与位姿，再更新状态；可配置关掉一条 inner branch 退化为 B、K=1 退化为 A。
- **对照与消融**：A（单次双分支）；B-RGB（固定 RGB-major，2 轮）；B-Depth（固定 depth-major）；B-Adaptive（质量门控，2 轮）；C（嵌套双分支，2 轮）；C-1轮（K=1 等价 A 但内嵌形式）；可选 C-no-dedup 对照。共享 seed、候选/K 预算、阈值、输入。
- **指标**：
  - 跨模态对应：unique 对数、IR/IN/FMR（离线 GT 判定，按 source-target 3D 一致性；ancestry 去重后统计、不重复计票）；
  - 位姿：离线 RRE/RTE/RR（GT 仅独立评测；方法不读）；
  - 结构边：target 边 B/C/P 数量与 source 支持/raw 验证率、source verified/unsupported 状态、角点 J、每 block state delta；杂线比例；
  - 耗时/FPS；每 block major 选择与耗时。
- **防自证**：对应 ancestry 唯一 ID 去重；per-block 记录新对应与状态改变；GT 只在 runner 离线打印诊断；固定轮数/K；循环不把自产 prior 当独立原始观测；后续补严格空间块留出。

## 流程图

`idea-stage/figures/arch_compare_pipeline.png`（脚本 `idea-stage/figures/draw_arch_compare_pipeline.py`）：三列分别画出 A/B/C 的实际推理流程、状态更新、合并与评测。

## 当前状态与下一步

- 实验代码：`experiments/freereg_arch/`（已从根 `pipeline/` 复制副本）；主文件 `arch_compare.py`、runner `run_arch_compare.py`；结果输出 `output/freereg_arch/pair1/`。
- 本轮先在 pair1 上跑通 A/B/C 与消融，验证架构差异、日志/对应/位姿/边指标与耗时；后续扩展 dev/test scene-level split、自建 pose 精化、严格空间块留出与最终 IR/IN/FMR/RR/RRE/RTE/FPS。

---

## 首轮 pair1 架构实验记录（2026-12-16）

执行脚本：`experiments/freereg_arch/run_arch_compare.py`；结果：`output/freereg_arch/pair1/arch_compare_result.json`；notebook：`idea-stage/arch_compare_result.ipynb`；图：`idea-stage/figures/arch_compare_metrics.png`、`arch_compare_pipeline.png`。

| 架构 | 首位/最终 pose H（离线 GT 诊断） | 对应/日志 | target 边(B/C/P) | J | raw_verified | 耗时 |
|---|---|---|---|---|---|---:|
| 共享前端（纯结构状态，无匹配/无 pose） | 不适用 | source 32 角点；target 单侧结构 | 111 (38/56/17) | 47 | 47 | base 1.78s |
| 匹配初始化基线 M0（前端 + 一次自建角点匹配，无更新） | H0≈5.95°/0.20m, s=.989, 11 inliers | 对应仅用于初始化 H0；target 边不变 | 111 (38/56/17) | 47 | 47 | base 1.78s + matcher≈4.95s |
| A 双分支并行 | T_union: RRE 35.08°, RTE 1.668m, s=.379 | RGB 分支 11 inlier/s=.989；Depth 分支 6 inlier/s=.570；union 把错误的 Depth 分支带入 | 76 (20/33/23) | 35 | 66 | 16.78s |
| B 固定 RGB-major ×2 | 最终 RRE 141.94°, RTE 4.177m, s=1.074 | block1 11 pairs/s=.989 → 更新后 block2 9 pairs/s=1.074（pose 漂移） | 81 (20/32/29) | 30 | 70 | 6.18s |
| B 固定 Depth-major ×2 | 最终 RRE 152.73°, RTE 2.497m, s=.495 | block1 6 pairs/s=.570 → block2 5 pairs/s=.495 | 52 (23/22/7) | 23 | 41 | 4.23s |
| B 自适应 major ×2 | 同 B_rgb（首轮 src_conf 判为 rgb 后再次 rgb） | 同上 | 81 | 30 | 70 | 2.07s |
| C 循环内嵌双分支 ×2 | 最终 RRE 161.15°, RTE 3.171m, s=.579 | block1 unique 17 pairs (11+6) → target 39 边；block2 re-match 11 pairs → target 52 边 | 52 (23/19/10) | 22 | 45 | 6.87s |

### 首轮诊断结论（重要）

1. **当前自建角点匹配器/描述子还不够强**：RGB-major 初始匹配 11 inliers、scale≈0.989、离线 5.95°/0.20m 可用；Depth-major 反向匹配只得到 6 inliers、scale≈0.570，明显错误；A 直接按 ancestry 合并两分支对应并 Umeyama，导致 T_union 退化到 35°/1.67m。**双分支不能无条件合并对应，需要按独立观测验证/鲁棒权重/一致性筛选。**
2. **B/C 循环的第二次 pose 在过滤后 target 角点（35/22 个）上重新匹配时严重退化（141–161°）**：更新后的角点数量/质量下降，且缺乏对旧位姿的先验/门控与独立验证；直接拿新匹配替换 pose 会自毁。需要：pose 更新前用独立 raw/几何验收门控，保留多假设/上一轮 pose 作为锚点；对匹配候选做方向/重叠/尺度一致性精化。
3. **架构不能只看最终边数**：B/C 最终边 52–81 不等，但 pose 多数不可用；当前“跨模态对应→更新边→下一轮”的闭环缺少可靠跨模态描述子与独立验收，必须先把匹配/描述子质量与验收机制做稳，再比较三种架构的优劣。
4. **耗时**：A 16.78s 因双分支多渲染/匹配；B/C 4–7s；自建 matcher 兼容图是主要瓶颈（约 4.9s/次，需向量化/缓存）。
5. 这正是 Codex 先前评审强调的 P0：**候选结构、祖先支撑与独立验收必须分离**；循环不能用自己生成的 skeleton/prior 验证自己；最终结构必须反馈到位姿并经过未参与拟合的观测验收。

### 下一轮架构实验前置修复
- 先修描述子/匹配：带类型的 incident-edge 子集匹配（同一边对应关系），方向一致性约束，排除图像裁剪顶点，多实例保留；目标角点清理；
- 架构 A：分支对应按独立验证分数/尺度一致过滤，不再无条件 union；分支失败可弃权；
- B/C：每 block 更新 pose 需通过独立观测（raw 深度/平面残差/留出块）验收门控；保留旧 pose 作为候选/锚；比较 1/2 轮、固定/自适应 major；
- 固定预算与公平消融（同一执行器开关 dual/cycle/major/dedup）；报告 IR/IN/FMR/RR/RRE/RTE/FPS（GT 仅离线）。
