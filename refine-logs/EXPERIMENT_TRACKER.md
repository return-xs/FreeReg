# EXPERIMENT TRACKER：GSF

更新：2026-12-06

| 阶段 | 项 | 状态 | 结果/路径 | 备注 |
|---|---|---|---|---|
| Pilot | 旋转扫视信号 | done | `idea-stage/pilots/`；真值偏航 rank 1 | 3DMatch lab 1 对；真值平移 |
| Pilot | 平面基元诊断 | done | `plane_pose_smoke6.json` | 平移误差 0.45–1.1 m；关联脆弱 |
| Pilot | GSF 4 对闭环 | done（零基线） | `pose_sweep_results4e.json` | 4/4 RR，但 **identity 也 4/4 且平移更小**；按裁剪重排 3/4；约 36 s/对 CPU |
| Pilot | 可配准性正负 | done（阴性） | `registrability_results.json` | AUC≈0.56；ScanNet 负对高于正对 |
| Pilot | 池缺失 16 对 | done（决定性阴性） | `pose_sweep_poolmissing.json` / `poolmissing.log` | 最终 2/16（12.5%），top-6 3/16（18.75%）；3DMatch 0/8、0/8 |
| M0 | D1 同样本真假位姿 AUC | done（未过） | 4 对快速诊断 | AUC 0.375–1.0；redkitchen 失败；不足以支撑可靠验证器 |
| M0 | D3 池缺失恢复 | done（未过） | `pose_sweep_poolmissing.json` | 2/16（12.5%）；门槛 25% |
| M0 | D4 重力敏感性 | done（部分） | oracle 日志 | 估计重力可用但有场景失败（redkitchen）；未系统 12 对 |
| M0 | D5 速度 | partial | CPU 36 s/对 | 未 GPU 优化；Codex 指实际约 950 次渲染，非 36 视角 |
| M1 | 32 对小试 | cancelled | — | GSF ABANDON，不再跑 |
| M2 | 选择性评测 | cancelled | — | D2 阴性；不作为主 claim |
| M3 | 全量 | cancelled | — | GSF ABANDON；不再全量 |
| Pivot | SCG 语义/实例共现查新 | done（PROCEED WITH CAUTION） | `.aris/traces/idea-discovery/gsf-20261206/review2_scg.md` | 只值得一次 ≤2h 判别实验；不作为已验证方法 |
| Gate | idea-discovery evidence gate | PASS | `idea-stage/IDEA_REPORT.md` | 5 phases accepted；GSF 负结果 + SCG 下一方向 |

## 关键决策记录

- 2026-12-06：Glance 纯结构门控阴性（AUC≈0.56）→ 不作为主 claim；曾改为 Sweep + Fixate；后池缺失 2/16 → ABANDON。
- 2026-12-06：平面基元不适合单独做全局位姿生成 → PGR 降级为备选。
- 2026-12-06：选择规则比较因两次候选集不同不合法；固定已保存候选按裁剪误差重排是 3/4，不能宣称 2/4→4/4。
- 2026-12-06：朴素 ICP 精修发散（67–148°）→ 改用渲染分数驱动的模式搜索。
- 2026-12-06：池缺失 16 对最终 2/16（top-6 3/16）→ Codex 最终 **ABANDON GSF**；不再跑 24 对/全量。
- 2026-12-06：oracle 诊断：GT 旋转+估计平移 1/8；GT 旋转+GT 平移 4/8 final、6/8 top-6 → 初始化与评分双瓶颈。
- 2026-12-06：SCG 下一方向 Codex **PROCEED WITH CAUTION**；只做一次 ≤2h 两关实验。

## 未解决

- KITTI 未跑；大尺度/稀疏 LiDAR 的平移与尺度是最大未知。
- 4 对样本太小；不能外推。
- 与 DepthI2P 的差异需要正文明确；本地只有摘要级信息。
- 速度是 CPU 未优化数字；GPU 版待做。

## 阶段总档案：A 之后的结构候选验证（P9–P13，2026-12-14）

目标：在 GT-free 粗位姿 A 之上，用结构边/法向/平面在固定候选池里选择或校正位姿。
排序按“冻结选择下的盲评成功数与风险”排，而非 dev 单点最好看。

| 排名 | 方案 | 证据 | 结论 |
|---|---|---|---|
| 1 | **always-A** | 22 对盲评 17/22，2.47°/0.108 m；无额外风险 | 当前最优选择策略 |
| 2 | C = 法向+平面+原边 F1 | 19/22，vs B W2/L0（p=0.25）；条件偏相关≈0 | 仅诊断，收益疑为 alt 候选切换噪声，不得作主对比 |
| 3 | B = 法向+平面 | 17/22，2.89°/0.111；候选级 rho(score,q)=−0.303 最好，但 argmax 换坏 | 有排序信息、无成功增益；可作弃配/置信度特征，不作选择器 |
| 4 | D = B+修复边（surfel/固定支持/分量/方向类型） | 18/22，vs B W3/L2 净+1，A 成功→失败 2/17；偏 rho(edge_fixed,q\|B)=+0.030 | 未过预注册门槛；边分被 B 支配，50% 混合稀释排序 |
| 5 | E = 可靠性门控 D | 18/22，门控 22/22 全触发，退化为 D | 门控测“边是否丰富”而非空间敏感性，无效 |
| 6 | D_local（仅 13 局部候选） | 17/22，vs A W1/L1，q 均值 +0.066 | 局部邻域内边项也无净收益 |
| 7 | P11 plane_score（E54 修正版） | dev pair23/pair0 均 A 最高（0.768/0.751） | 保守验证器，无净收益 |
| 8 | P9a 法向渲染分数 | 旋转单调，但只纠部分旋转、会把好位姿拉坏 | 只可作窄域旋转校正 |
| 9 | P9d 边 DT | RRE≲1.3° 有效，6° 发散，错位对照更低 | 窄盆，不可用于粗位姿 |
| 10 | P10 生成式评分器 | 3 seed 排序被噪声主导 | 不可作位姿评分 |

判定：STOP_D —— 结构边不作位姿选择/校正项；若要重开，须先给出对错位敏感的方向性残差 + 弃权机制，并重新预注册。
详见 `idea-stage/DECISION_20261214_structural_route.md`、`idea-stage/STRUCTURAL_VIEW_RESEARCH_20261214.md`、`实验树.md`。

## 阶段总档案：结构边交点角点（E0c，2026-12-15）

> 目标：按用户意见，把“关键结构边缘之间的交点”作为关键角点（不是关键点/折棱端点），做结构边网络 + 2×2 消融。
> 重要前提：本轮实现审计发现 **点 Kabsch 未去质心**（E0b 历史结果受此 + 相邻帧 split 饱和影响）与 **恒等位姿官方 RR=22/24（dev 7/8）**。详见 `idea-stage/EVAL_AUDIT_20261215.md`、`idea-stage/E0C_RESULT_20261215.md`。

| 排名 | 方案 | 结果（v2 修复后，8 对 × 3 seeds） | 结论 |
|---|---|---|---|
| 1 | **恒等位姿（评测基线）** | 官方 RR 7/8；RRE/RTE 中位 ~7.5°/0.24m | 当前 split 官方 RR 饱和；必须同时报 RRE/RTE 并换非相邻 split |
| 2 | old-2nd（旧基元 + 距离二阶） | RR_final 0.500，RR_raw 0.250，RRE 5.86°，IR 0.206，真对应/对 0.88，0.37s | 旧基元二阶暂列方法第一，但 raw 仍不稳 |
| 3 | old-1st（旧基元一阶，去 hand 硬门，同预算） | RR_final 0.458，RR_raw 0.167，RRE 6.26°，IR 0.135，真对应/对 0.58，0.41s | 旧 E0b 5/8 含 Kabsch bug，不可作对照；同预算重跑显著下降 |
| 4 | new-1st（边交点一阶） | RR_final 0.375，RR_raw 0.042，RRE 12.53°，IR 0.050，真对应/对 0.17，1.36s | 未过预注册：真对应更少、位姿更差、FPS 不达标 |
| 5 | new-2nd（边交点二阶） | RR_final 0.375，RR_raw 0.042，RRE 15.33°，IR 0.010，真对应/对 0.04，1.44s | 未过预注册：naive 边交点（无关键性筛选）失败 |

判定：**停止 naive“边交点角点独立对应”路线**（预注册判据全未过）；研究问题不收窄，下一版必须先修评测 split 与“关键角点”定义（支撑/条件数/稳定性/实体邻接/边网络二阶），再重做。

## 阶段总档案：双向跨模态结构边 P0 修复（2026-12-15）

> 目标：按 Codex 评审后的 `FINAL_PROPOSAL_20261215_bidirectional_edge.md` v2，先修评测/几何/边提取/尺度基础。证据：`idea-stage/biedge_repair_before_after.ipynb`、`output/freereg_biedge/`。

| 排名 | 部件 | 修复前 | 修复后 | 结论 |
|---|---|---|---|---|
| 1 | 点 Kabsch | 未中心化，合成误差 71.02° | 中心化，~0°；Sim(3) 0.73 恢复 | P0 关键 bug 修复 |
| 2 | 评测 split | 24 对全相邻帧，identity RR 22/24（dev 7/8）饱和 | 非相邻大基线 split n=8，identity RR 0/8（dev3/test5） | 后续统一用新 split |
| 3 | 深度孔洞修复 | 跨遮挡填充，合成遮挡带错填 26 | 局部平面一致才填，遮挡带错填 0、87 unknown | 必须保留 unknown |
| 4 | 结构边 v2（pair1 source） | 9856px/21comp/41边/中位0.37m | 11158px/14comp/62边(B33/C12/P17)/中位0.17m；3.04s | 更连续；B 前景/转角/P 分类 |
| 5 | 结构边 v2（pair1 target） | 15324px/26comp/46边/中位0.32m | 3089px/29comp/44边(B23/C11/P10)/中位0.18m；0.79s | 去噪声环；边全为 completed_upstream |
| 6 | 角点（pair1） | source 5 / target 2 | source 21 / target 8 | 收紧支撑/外推；仍需结构真值标注 |
| 7 | 尺度估计 | 单一 mode 硬压 | 多峰平滑密度 + 无尺度先验兼容 | 单尺度 scale .724(真.72)/RRE .602°；双峰保留 2 峰 |

Codex 三轮 P0 评审未通过，已补修（第三轮：inlier 索引映射、本地填孔 provenance、无损 ancestry ID、累积转角切分、C/P 分离、端点尺度峰、评测 5 字段/相似 GT、权重归一化、angle_tol）：评测 sR RRE、NaN/方向检查、manifest/raw-final 分离；raw provenance；平行面遮挡边；大孔/桥接路径；角点外推；per-pair 内参；加权 Kabsch；性能热点。详见 `idea-stage/P0_AUDIT_FIXES_20261215.md`。

P0-4 稀疏 target 点云验证（2026-12-15）：raw target 仅 3.7% 有效；per-label 原始点平面重建失败不采用；逐像素 raw anchoring 失败不采用；采用 dense 候选 + raw 3cm 管道按类型验证/精化：pair1 48 边 verified 10（C 9/18、B 1/30、P 0；type_ok/shuffled control [0,0,0]）、refined 4；目标角点 5/6 verified；dev 3 对 verified 42/158=26.6%、refined 18。图：`idea-stage/figures/biedge_repair_p04_target_sparse.png`。

未完成：P1 双向分支 T→S/R→T 与 ancestry 去重 merge 解码器；全流程 FPS（source 边提取 3.04s/pair，未含 DA3/平面/分支/merge，未达预算）；多 pair 定量评测。不得把 pair1 诊断当论文结果。

## 阶段总档案：Target 深度图优先关键结构边（两层平面重建，2026-12-15）

> 目标：按用户指示从深度图入手，解决 SNAP/dense 点云漏检木桌/椅背、误圈地面问题。证据：`idea-stage/DEPTH_PLANE_TARGET_20261215.md`、`idea-stage/depth_plane_target_result.ipynb`、`idea-stage/figures/depth_plane_target_edges.png`。

| 排名 | 方案 | pair1 target 证据 | 结论 |
|---|---|---|---|
| 1 | **深度图两层平面重建 + extract_edges_v2** | 仅 raw depth+K；raw valid 3.7% → near 1132 点/近层 2 平面；D_rec vs gtd(离线诊断) <=10cm 91.6%（bottom 86.7%）；111 边 B38/C56/P17，J47，几何过滤3；1.78s/pair（rec .88+merge .07+extract .67+post .15） | 当前采用；木桌/椅背轮廓完整；Codex 评审 blocker 已修主要项 |
| 2 | 上游 dense.depth + SNAP prompt/NMS/plane-seed | 稳定 3 mask，碎片化；漏椅背/木桌，误圈地面块 | 被用户否决，仅作历史对照 |
| 3 | 直接 dense min-filter | min11 bottom<=10cm 83.8%，但椅背内部仍有大洞、桌面条纹残留 | 未采用；只作诊断 |

附带修改 `edge_depth_v2.py`（RDP 分段、4邻域优先路径遍历、duplicate overlap、B-B 角点、过滤后重建角点）；新增反例单测 `test_depth_plane_target.py` 6 项全过；重跑 `biedge_repair_before_after.ipynb` 单测全过：source NEW 180 边(B79/C75/P26)、target NEW 120 边(B54/C52/P14)、dev3 sparse verified 134/401 (33.4%)、refined 127。Codex 评审（gpt-6-astra max）主要 blocker 已修：provenance 显式字段/不传 raw_valid、RDP 分段、ambiguous 兼容性、7小平面保留、near/bg min-z、背景无候选置0、几何过滤、角点一致性；详见 DEPTH_PLANE_TARGET_20261215.md。

未完成/风险：仅单 pair 可视化；凸包边界外扩；min_support_frac 可能丢小物体；背景墙面标签仍有零散边；2s/pair 未优化；Codex 评审待回；多 pair 定量与 P1 分支未开始。

## 阶段总档案：双向跨模态结构边相互优化 v1（pair1 条件模式，2026-12-15）

> 目标：按用户意见进入 T→S / R→T 两条跨模态分支相互优化，重点减轻 target 侧 C/P 杂线并改善背景深度。证据：`idea-stage/CROSS_MODAL_LOOP_20261215.md`、`idea-stage/cross_modal_loop_result.ipynb`、`idea-stage/figures/cross_modal_loop_result.png`。

| 指标 | B0 单侧 baseline | B1 fixed_bg_hybrid | B2 +source_merge | B3 full v1.1 |
|---|---:|---:|---:|---:|
| target 边数 | 111 | 75 | 92 | **55 (B23/C24/P8)** |
| target 角点 J | 47 | — | — | 23 |
| D vs gtd <=5cm / <=10cm（离线） | .852 / .925 | .880 / .932 | 同 B1 | 同 B1 |
| 支持分类 | — | — | — | 47 both + 7 target_only + 1 source_only |
| 耗时 | — | — | — | 3.65s + pose 0.33s（条件边阶段，2 轮） |

v1.1（Codex 评审后）：修正场景 Ks/Kt+target depth 重建 3D 的 A pose（相对 GT 4.76°→3.90°）、T→S 增加 depth_agree/status 分类、组件级 protected merge（11→9）、hybrid 后法向重拟合（最大 28.5°）、恢复 raw ancestry（49 边 raw_plane_support>0/47 raw_verified）、r_loc 改法向亚像素峰。诚实结论：深度数值提升全部来自 B0→B1 固定背景替换，source 目前未改变深度数值、只改变边筛选/合并；仍缺 A/B/C 空间块留出、source-dependent 深度修改、多 pair 预注册与全流程 FPS/位姿评测。

## 阶段总档案：自建架构（去掉 FreeReg 分支，2026-12-16）

> 用户要求不用 FreeReg 分支，构建一条自己搭建的架构。证据：`idea-stage/SELF_ARCHITECTURE_20261216.md`、`idea-stage/figures/self_architecture_pipeline.png`。

- 新模块 `self_pose.py`：source SAM3 3D 多边形角点（32）+ target 深度平面角点（47）→ 自建兼容图/多峰尺度/RANSAC+Umeyama 相似位姿假设；`cross_modal_loop.py` 已删除 FreeReg 缓存/模块依赖。
- pair1 自建首位假设：s≈0.989，inlier=11；离线 GT 诊断 RRE≈5.95°、RTE≈0.20m、pose≈4.95s（对比已弃用 FreeReg A 臂 3.90°/0.144m/0.33s）。
- 消融：B0 单侧 111/47J；B1 固定背景 hybrid 75；B2 +source-aware merge 144；B3 自建完整 76 边(B20/C33/P23)/35J。
- 结论：方法现已完全自建、无 FreeReg 分支；但自建 pose 误差导致 source prior 错位/部分杂线，pose 需精化与多假设验证；深度数值收益仍来自 B1 固定背景替换而非 source；尚未做严格空间块留出、多 pair 与全流程指标。

## 阶段总档案：三种跨模态架构首轮对比（2026-12-16）

> 用户提出 A 双分支并行 / B 跨模态循环（单对应 block）/ C 循环内嵌双分支，三种都有实验必要。证据：`idea-stage/ARCH_COMPARE_20261216.md`、`idea-stage/arch_compare_result.ipynb`、`output/freereg_arch/pair1/arch_compare_result.json`。

| 架构 | 初始/最终 pose 离线误差 | target 边/J | 结论 |
| 共享前端（无匹配/pose） | — | 111/47J (base 1.78s) | 纯单侧结构状态；不含 H0 |
| 匹配初始化 M0（一次匹配无更新） | H0 5.95°/0.20m/s=.989 | 111/47J | A RGB 分支与 B/C block1 的共同起点 |
|---|---|---|---|
| A 双分支并行 | RGB-major 初始 5.95°/0.20m；Depth-major 反向匹配错误(s=.57)；union 退化 35.1°/1.67m | 76/35J (16.8s) | 不能无条件合并两分支对应 |
| B RGB-major×2 | block1 s=.989 → block2 s=1.074；最终 141.9° | 81/30J (6.2s) | 过滤后角点重匹配+无验收门控会漂移 |
| B Depth-major×2 | s=.570→.495；152.7° | 52/23J (4.2s) | 反向匹配质量差 |
| B adaptive×2 | 同 B_rgb | 81/30J | 首轮质量门控选 rgb 后仍退化 |
| C nested dual×2 | block1 17pairs/39边 → block2 11pairs/52边；161.2° | 52/22J (6.9s) | 循环前需可靠描述子/验收 |

核心结论：架构骨架/公平对照已建立，但当前自建角点匹配器和无验收更新的 naive 循环会导致 pose 严重退化；下一步必须先修匹配描述子（类型/方向共享对应、剔除裁剪顶点）、分支/pose 更新独立验收门控，再做三种架构预注册对比与多 pair/全流程指标。

## 阶段总档案：P0 修复与 A/B/C 固定预算正式对比（2026-12-16）

> 用户要求：先修跨模态描述子/匹配（带类型 incident-edge 子集共享对应、剔除图像边界裁剪顶点、多实例保留、目标角点清理），再做 A/B/C 分支合并验收与独立 raw/几何观测门控更新，并做同一执行器内 dual/cycle/major/dedup 开关消融，最后固定预算比较 A/B/C、1/2 轮、固定/自适应主侧，报告 IR/IN/FMR/RR/RRE/RTE/FPS。证据：`idea-stage/ARCH_P0_FIX_20261216.md`、`idea-stage/ARCH_P0_RESULTS_20261216.md`、`idea-stage/arch_p0_fix_result.ipynb`、`output/freereg_arch/formal/{metrics,tables}_scannet_{dev24,test24}.*`。Codex 两轮评审（设计 `01a27ca1`、代码 `01a27ccf`）必须项已修并重跑。

实现：`experiments/freereg_arch/{struct_match,state_clean,acceptance,executor,data_io,eval_formal,run_formal_compare,configs}.py`；源深度改用已校验 DA3 路径；target raw 深度 16×16 棋盘 50/50 分 raw_recon/raw_holdout，holdout 只用于独立验收；门控阈值冻结（raw_unique≥50、unique_pairs≥8、nn15/geom/raw_wide/rev_wide/rev_strict 加权），原子提交+非退化保留上一轮；A/C k1 等价检查通过。

| 数据集/配置 | nPose | IR | IN | FMR | RR | RRE° | RTE m | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev24 identity | — | — | — | — | .917 | 9.86 | .204 | — |
| dev24 A_dual1 (full) | 1 | .028 | .25 | .04 | .04 | 6.7 | .277 | .130 |
| dev24 C_dual2/B_rgb1 (full) | 1 | .030 | .33 | .04 | .04 | 2.8 | .175 | .110–.146 |
| dev24 C_dual2_noacc | 20 | .066 | — | — | .04 | 133.2 | 3.20 | — |
| test24 identity | — | — | — | — | .083 | 47.25 | .634 | — |
| test24 全部 full 配置 | 0 | 0 | 0 | 0 | 0 | — | — | ~.10–.15 |
| test24 *_noacc | 12 | (wrong) | — | — | — | 131–141 | 3.3–3.7 | — |

结论：门控在 dev/test 上有效阻断 noacc 的大规模错误位姿（dev noacc 20 接受/mean RRE133°；test noacc 12/24 全错），A/C k1 等价；工作 pair1 上 C_dual2/B_rgb1 2.84°/.175m 优于 A_dual1 6.68°/.277m，第2轮因验收分下降被拒绝保留第1轮；但新鲜 test24 全弃权（0/24），瓶颈是结构前端/跨模态对应召回（源固定 prompt+轮廓边界 vs target 平面重建角点），无法在 test24 上排 A/B/C；官方像素 gtd IR 因轮廓边界深度歧义单列；FPS 仅 0.10–0.22 pairs/s 未达要求；3DMatch/KITTI-DC 未适配，本轮仅 ScanNet。

## 阶段总档案：EdgePX 边缘点/像素级跨模态对应前端（2026-12-16）

> 用户要求：按边缘点/像素重构跨模态关键结构对应前端——源端在 SAM3 关键结构边缘采样并记录类型/方向/所属平面/邻域结构，目标端在深度重建 C/P/平面边缘采样同类属性，边点/边段描述子+类型/方向/尺度一致性匹配，少量对应用 3 点相似/RANSAC 解位姿，保留独立验收门控，先产出正确对应和初始位姿；完成后挑一个 pair 做 ipynb 流程可视化。证据：`idea-stage/EDGEPX_PLAN_20261216.md`、`idea-stage/EDGEPX_RESULTS_20261216.md`、`output/freereg_edgepx/formal/tables_edgepx.md`、`idea-stage/edgepx_pair_vis.ipynb`、`idea-stage/figures/{edgepx_pipeline,edgepx_pair_vis_summary}.png`。代码：`experiments/freereg_edgepx/`（8 项合成测试通过；Codex 设计+代码两轮评审，blocking 全部修复；spawn/allowlist/sealed/hash 校验）。

| 配置/选择 | dev24 nPose | dev IR | dev RR | dev RRE° | dev RTE m | test24 nPose | test IR | test RR | test FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| identity | — | — | .917 | 9.86 | .204 | — | — | .083 | — |
| MAIN accepted | 10 | .242 | .417 | 4.36 | .190 | 4 | .041 | .042 | .046/.066 |
| MAIN top_gate | 24 | .518 | .750 | 18.30 | .462 | 23 | .041 | .083 | 同 |
| MAIN top_inl | 24 | .351 | .667 | 37.54 | .801 | 23 | .040 | .042 | 同 |
| DA3ONLY top_gate | 24 | .601 | .875 | 9.88 | .339 | 24 | .077 | .083 | .049/.042 |
| SAM3ONLY top_gate | 24 | .266 | .417 | 70.58 | 2.147 | 23 | .036 | .042 | .122/.131 |
| 2PT top_gate | 24 | .413 | .708 | 36.93 | .937 | 23 | .058 | .042 | .052/.045 |
| BOTH top_gate | 24 | .545 | .750 | 18.03 | .556 | 23 | .042 | .083 | .054/.047 |
| NONORM top_gate | 24 | .520 | .750 | 24.27 | .505 | 23 | .041 | .083 | .062/.052 |
| CONTEXT top_gate | 24 | .548 | .792 | 24.36 | .541 | 23 | .058 | .042 | .050/.042 |
| NO_DIRREF top_gate | 24 | .543 | .833 | 18.99 | .594 | 23 | .051 | .042 | .049/.042 |

结论：dev24 上 EdgePX 产出高精度边点对应和初始位姿（accepted 10/10 全对，RRE 4.36°/RTE .190m；top_gate RR .75；相对 P0 dev accepted 1 pair 大幅提升；identity 相邻帧 .917 仍高）；但 test24 gap5 仅 1 正确 pair、源-目标 GT 边重叠仅 6.2%，前端尚未解决大基线/未见场景；冻结 G0 门控在 test 误接受 3 个错误位姿；SAM3 原生轮廓质量弱于关联 DA3 补边；dev 并行 FPS .046、顺序单 worker FPS .074（wall 329s，指标一致）；test 并行 FPS .066；test24 非完全盲测、3DMatch/KITTI 未适配，A/B/C 架构对比暂不可继续。单 pair 流程可视化已交付 `idea-stage/edgepx_pair_vis.ipynb`（scene0661_00:18→19）。

## 阶段总档案：EdgePX v2 稠密深度/法向/结构变化关键点+双分支互助（2026-12-16）
> 用户要求：停止使用不准确的重建深度，直接用稠密深度图（空洞=+inf）并利用法向图；关键结构点只在结构变化处采样（不在平滑边如显示器下边缘中段撒点）；双分支互助调整两侧采样不一致；重新实验并绘图展示具体采样点和图像侧↔点云侧对应。证据：`idea-stage/EDGEPX_V2_PLAN_20261216.md`、`idea-stage/EDGEPX_V2_RESULTS_20261216.md`、`output/freereg_edgepx/formal_v2/tables_edgepx_v2.md`、`idea-stage/edgepx_pair_vis_v2.ipynb`、`idea-stage/figures/{edgepx_v2_pipeline,edgepx_v2_pair_vis_summary}.png`。代码：`experiments/freereg_edgepx/{dense_points.py,mutual.py,configs_dense.py,run_edgepx_dense.py}`，15 tests passed，sealed code/input hashes verified。
排行/结论：
- dev24 top_gate 前端能力：DENSE_ONLY（RR .917/IR .748/IR_gtd .817）> MAIN/NO_MUTUAL/ONE_ROUND（RR .875/IR .638/IR_gtd .746，identity RR .917）；SAM3 轮廓角点当前稀释相邻帧匹配。
- dev24 accepted：MAIN accepted 9/24 全对（RR .375, RRE 5.26°, RTE .131m, IR .277, IN 10.21）；NO_MUTUAL IN 9.50/RRE 5.18°；互助力：14/24 候选，2 对提交（scene0642_02:28->29: RRE 1.65°, RTE .043m, IR .973；scene0661_00:18->19: RRE 0.70°, IR 1.000），聚合 RR 未提升；ONE_ROUND≈MAIN。
- test24 gap5：MAIN accepted 2/24（1 误接受）RR .042，top_gate RR .083 ≈ identity .083、RRE 93°–102°，前端在大视角差下失败；test24 非完全盲测。
- 速度 FPS ~0.11–0.15 pairs/s（并行 8 worker 在线口径）。
- 评审：Codex 设计评审 1 轮（12 项 blocking）已逐项修复或明确披露（闭环链/类型切换/有向转角/理想折痕/空洞严格几何/切向约定/对称闭环互助/状态推进/拟合失败拒绝/合并重验/DENSE_ONLY 无 SAM3/标定 RGB↔深度映射/哈希封存/notebook 图）；残留局限：G0 holdout 独立性只披露、源/目标同用稠密深度协议披露、junction 多入射方向未显式建模、test24 失败、FPS 低。

## 阶段总档案：EdgePX-CoarsePose 新流程粗位姿（2026-12-16）
> 用户确认流程：图像侧仅 RGB+DA3 预测深度，逐帧 GPT 关键结构边缘词表 + SAM3（物体轮廓 B、wall/floor 边界 C、主顶点 J）并用 DA3 验证/提升；点云侧用 pipeline_flow 原生点云方法（允许 dense 或 raw 深度）；无 GT 位姿/人工标注；先做好自动对应与粗位姿；完成后重绘 pipeline_flow.ipynb。证据：`idea-stage/COARSE_POSE_SAM3_DA3_PLAN_20261216.md`、`idea-stage/COARSEPOSE_RESULTS_20261216.md`、`output/freereg_coarsepose/formal/tables_coarsepose.md`、`idea-stage/pilots/pipeline_flow.ipynb`、`idea-stage/figures/{coarsepose_inference_flow,coarsepose_pipeline_flow_summary}.png`。代码：`experiments/freereg_coarsepose/`（14 deps sealed hashes，input_hash 校验通过，4 tests）。
结论/排行：
- dev24 CP_MAIN accepted 11/24 全对：RR .458, RRE 5.98°, RTE .258m, IR .244, IN 4.75, IR_gtd .314, FPS .122；top_gate RR .625/IR .347/IR_gtd .424（RRE 45.63°, 含 180° 误配）；CP_G0_SELECT accepted 5/24（RR .208, IR .093, RRE 5.56°, RTE .227）全对；几何验证选择 > 旧 G0 选择。
- test24 gap5：CP_MAIN accepted 7/24 含 5 误接受，RR .083 = identity .083，RRE 39.96°；top_gate RR .125/RRE 94.48°；大基线未见场景仍失败。test24 非完全盲测。
- raw 稀疏深度（valid 4-6%）与当前 dense-grid 结构算子不兼容（旧 CP_RAW_CLOUD 21/24 err 0 目标点），从正式配置移除并披露；需要未来纯 3D kNN 原生路径。
- Codex xhigh 评审 5 项：覆盖率/唯一像素/入画阈值与支持权重降为 .001、哈希键集精确校验+补全依赖+重跑、sample_normals_side 修复+logd 单次加权+P 分类、空洞安全边/骨架细化/双平面支撑、GPT fallback 移除+G0 witness 换新 mask；未完全修复：z-buffer/自由空间冲突/候选歧义聚类、kNN-14/盒角点/PnP、raw 原生路径；仍需诚实披露。


## CP_REGION：retained-regions 关键结构边缘跨模态对应与粗位姿（2026-12-16）
> 用户确认点云侧改为基于区域生长 retained regions 提取关键结构边缘，再做跨模态对应实验产出粗位姿，并挑一个 pair 做 ipynb 流程可视化。
代码：`experiments/freereg_coarsepose/{region_sample_probe.py,cloud_region_edges.py,cloud_struct_region.py,configs.py,run_coarsepose.py}`；图像侧/匹配/门控复用 `image_struct.py`、`pair_match.py`、`eval_coarsepose.py`；sealed 代码哈希与 input hash 校验通过。
结果（无 GT 推理；GT 仅离线评测）：
| split/config | selector | n_acc | wrong_acc | IR | IN | FMR | IR_dir | IR_gtd | RR | RRE | RTE | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev24 CP_REGION | accepted | 16 | 4 | .305 | 7.96 | .542 | .177 | .441 | .500 | 10.53° | .381 | .106 |
| dev24 CP_REGION | top_gate | - | - | .350 | 8.96 | .583 | .206 | .490 | .583 | 36.07° | .891 | .106 |
| test24 CP_REGION | accepted | 2 | 1 | .038 | .875 | .042 | .024 | .024 | .042 | 11.62° | .602 | .102 |
| test24 CP_REGION | top_gate | - | - | .038 | .88 | .042 | .024 | .024 | .042 | 108.49° | 2.582 | .102 |
结论：相对 CP_MAIN dev24 accepted RR .458→.500、IR .244→.305、FMR .458→.542，但误接受 0→4、RRE 5.98→10.53°；test24 仅 2 accepted 且 1 错误（RR .042 < identity .083），大基线仍失败。单 pair 可视化：`idea-stage/pilots/edgecorr_pair_region.ipynb`（scene0642_02:0→1，accepted 36 pairs，RRE 3.9°/RTE .20m/IR .89）。


## 自适应阈值 5 方向原型探针（2026-12-16）
- 子调研：`research-wiki/ADAPTIVE_THRESHOLD_SURVEY_20261216.md`；结果：`idea-stage/ADAPTIVE_THRESHOLD_PROBE_RESULTS_20261216.md`；代码：`experiments/freereg_coarsepose/{adaptive_features.py,probe_adaptive.py}`；输出：`output/freereg_coarsepose/adaptive_probe/`。
- D1：固定阈值 = 15–72×局部噪声尺度，跨三 pair 变化 1.51×（jump 34.4/32.0/48.3 σ；plane_tol 51.6/48.0/72.5 σ）。
- D2：σ 归一化阈值缩放使 regions 18/17/17→18/18/15，edges 2166/2192/2052→2166/2253/1810（仅敏感性探针）。
- D3：相对斜率归一化软 B/C 特征启动；soft 计数 412/2414、1221/1360、72/2265 vs hard 32/2134、1050/973、32/2020。
- D4：固定 `max_feat_dist=.85` 保留 99.6/97.0/99.8% 查询；ratio 检验保留 10.4/7.7/7.1%，adaptive ratio 20–25%。
- D5（负）：dev24 CP_REGION 候选（82 pos/817 neg）旧 gate score AUC .762；pair 内 robust z AUC .617、rank AUC .631 → 朴素 pair 内归一化无效，需真实置换零分布。


## D1/D2/D4 接入主流程实验（2026-12-16）
- 文档：`idea-stage/ADAPTIVE_INTEGRATION_RESULTS_20261216.md`；配置：`CP_ADAPT_REGION`（噪声归一化）、`CP_ADAPT_RATIO`（ratio 匹配）、`CP_ADAPT`（组合）；sealed 结果 `output/freereg_coarsepose/formal/{dev24,test24}_{...}.json`，code/input hash 校验通过；Codex xhigh 评审 3 项修复（ratio 预截断/零距离歧义/occl_jump 缩放）。
- dev24 accepted：CP_REGION 16/4w RR .500 IR .305 FMR .542 RRE 10.53；CP_ADAPT_REGION 19/2w RR .708 IR .385 FMR .792 RRE 5.45 RTE .216；CP_ADAPT_RATIO 16/5w RR .458 RRE 18.91（退化）；CP_ADAPT 18/2w RR .667 IR .403 RRE 13.97。
- test24 accepted：CP_ADAPT_REGION 5/4w RR .042 RRE 81.17；CP_ADAPT_RATIO 2/1w RR .042 RRE 6.30；CP_ADAPT 4/3w RR .042 RRE 98.92。大基线误接受仍失败。


## 方向更正（2026-12-16）：拒绝阈值缩放
用户明确要求不能用阈值，`CP_ADAPT_REGION/CP_ADAPT_RATIO/CP_ADAPT` 的噪声缩放仍属阈值路线，判为无效；改用 `idea-stage/THRESHOLD_FREE_REDESIGN_20261216.md` 的去阈值连续特征/概率混合/最优传输/GNC 方案。


## 去阈值 D1–D3 原型（2026-12-16）
代码：`experiments/freereg_coarsepose/thresholdfree_features.py`（D1 连续特征场、D2 BIC 概率平面混合 soft posterior、D3 连续边缘场，无手工几何阈值）。test24 单 pair 可视化：`idea-stage/pilots/thresholdfree_test_pair.ipynb`（scene0030_02:5→10，BIC 选择 K=5，D1/D2/D3 用时 .33/.16/.06s）。D4 软匹配/GNC、D5 连续后验及全量 dev/test 评测尚未接入。


## 去阈值 D1–D5 完整原型实验（2026-12-16）
- 代码：`thresholdfree_features.py`（D1 连续特征、D2 BIC 平面混合 soft posterior、D3 连续边缘场）+ `thresholdfree_match.py`（D4 连续 pair 描述子秩软投票、Sinkhorn 软对应、GNC/Cauchy 位姿；D5 连续损失证据/MAP/后验熵）+ `run_thresholdfree.py` + `eval_thresholdfree.py`。
- dev24 全 24 对 MAP（无硬门控）：RR 0.000，RRE 111.19°，RTE 4.571m，IR .0042，IN .167，FMR .0417，IR_gt .0367，FPS 1.59。
- test24 全 24 对 MAP：RR 0.000，RRE 127.79°，RTE 5.480m，IR .0052，IN .208，FMR 0，IR_gt .0250，FPS 1.53。
- 结论：D1–D3 的连续特征/概率平面/连续边缘层可运行，但 D4 连续软匹配+GNC 原型位姿完全失败（RR 0），未达到可用粗位姿；需继续重构连续描述子与匹配/GNC。
- test 划分单 pair 流程可视化：`idea-stage/pilots/thresholdfree_test_pair.ipynb`（scene0030_02:5→10，D1–D5；离线 GT 诊断 RRE 21.60°、RTE 3.919m）。

- D1–D3 样例验证补图：`idea-stage/figures/thresholdfree_d1d3_3pairs.png`（scene0642_02 / scene0661_00 / scene0588_02 的 D1 局部残差+法向变化、D2 BIC 平面混合 argmax/熵、D3 连续边缘场）；D4/D5 位姿仍失败（dev/test RR 0），未达可用。

- D4/D5 连续 GNC-ICP（无几何阈值、多起点连续后验）跑完 dev24/test24：dev24 RR .500、RRE 20.38°、RTE .322m、FPS .31；test24 RR .042、RRE 49.25°、RTE .657m（大基线弱）。test pair scene0030_02:5->10 可视化为可用位姿（离线 GT RRE 15.7°/RTE .22m）；`thresholdfree_test_pair.ipynb` 已更新。

- D5 连续模型选择（identity vs GNC-ICP，对称连续 Cauchy loss）：dev24 RR .833、RRE 12.64°、RTE .259m；test24 RR .083、RRE 48.95°、RTE .674m（仍远未达 RTE<.2 与 test RRE<30）。test pair 可视化已加源/目标关键结构边缘提取直观图（`thresholdfree_test_pair.ipynb`）。


## 去阈值 D1–D5 连续全局配准实验（2026-12-17）
- 文档：`idea-stage/THRESHOLD_FREE_GLOBAL_RESULTS_20261217.md`；结构图：`idea-stage/figures/thresholdfree_global_flow.png`；可视化（test pair）：`idea-stage/pilots/thresholdfree_test_pair.ipynb`（scene0197_01:0->5，已执行；离线 GT 诊断 RRE 13.48°/RTE 0.088m）。
- 代码：`experiments/freereg_coarsepose/{thresholdfree_features.py,continuous_global.py,run_thresholdfree_global.py,eval_thresholdfree_global.py}`；结果：`output/freereg_coarsepose/thresholdfree/{dev24,test24}_TF_GLOBAL.json` 与 `*_TF_GLOBAL_metrics.json`。
- 方法：D1 连续特征 + D2 BIC 平面混合 + D3 修复常量平面秩 bug 的连续边缘场；D4 两阶段连续全局优化（Stage1 稳健有限支撑各向异性 Welsch 双向有符号法向 DE+IRLS，Stage2 固定旋转锐利有限支撑平移搜索）；D5 连续复合似然选择（含 identity）；无手工几何硬阈值、无训练、无 GT 推理。
- dev24：RR 1.000，RRE 3.23°，RTE 0.140m，strict_RR .917，FPS .29（达成平均 RRE<30°、RTE<0.2m）。
- test24：RR .292，RRE 67.9°，RTE .986m，strict_RR .125，FPS .25；多个有重叠 gap5 pair 成功（如 scene0146_02:5->10 1.6°/.081，scene0197_01:0->5 13.5°/.088），但低重叠/零共视 pair 仍失败（GT 离线投影诊断若干对重叠为 0；低重叠与 DA3 偏差/平面对称仍需解决）。
- Codex xhigh 两轮评审：D3 常量平面 rank 修复、有限支撑各向异性 3D Welsch 替代无限平面奖励、去候选去重阈值、DE seed/平移界修复、专用 runner/eval；剩余局限：概率 D2 严格性、visibility/free-space、DA3 尺度偏置、低重叠结构对应、FPS。


## 连续射线自由空间惩罚变体（2026-12-17 续）
- `continuous_global.py` 增加可选 `--free_w` 前向目标深度 free-space violation 连续惩罚（带朝向权重、无几何阈值）；运行 `TF_GLOBAL_FREE`（free_w=0.08）。
- dev24: RR 1.000，RRE 3.49°，RTE 0.138m（仍达标）。
- test24: RR .292，RRE 71.0°，RTE 1.137m；低重叠/零共视 pair 仍受平面对称/深度偏差影响，未达到 test24 全对平均 RRE<30°/RTE<0.2m。离线 GT 投影诊断脚本 `diagnose_overlap.py` 已落盘 `overlap_diag.json`。


## 评测重叠率筛选 >=50%（2026-12-17，已按 UniCorrn 权威口径更正）
- 查看 `UniCorrn/data/datasets_generate_scripts/scannet/build_scannet.py`：ScanNet 数据集配对与重叠率直接采用源 `data/scannet/<scene>/query/overlap.txt` 的预计算值（i<j，i image, j cloud；builder 原样保留，不另算公式；`split_strict_trainval.py`/`curated_eval` 门槛 overlap>=0.5）。此前自制 5cm NN 公式已废弃。
- `screen_overlap.py` 改为直接读 source overlap.txt 筛选，生成 `scannet_{dev24,test24}_overlap50.json`。dev24 保留24/24（0.5026–0.9493）；test24 保留3/24：scene0030_02:5->10 .5423、scene0146_02:5->10 .6032、scene0197_01:0->5 .5300。
- 筛选后 TF_GLOBAL：dev24 RR1.000/RRE3.23°/RTE.140m；test24 RR1.000/RRE6.32°/RTE.078m（strict .667）。TF_GLOBAL_FREE test24 RR1.000/RRE5.38°/RTE.175m。两 split 均满足平均 RRE<30°/RTE<0.2m。


## FreeReg 原始 ScanNet 评测集（overlap≥50%）架构对比（2026-12-17）
- 数据：`data/scannet` 31 场景，源 `overlap.txt >= 0.5` 共 2635 对（原配置 overlap>0.3 为 4660 对）；manifest `output/freereg_coarsepose/manifests/scannet_original_overlap50.json`。
- FreeReg raw 架构（原版 `tale_features` 缓存，原版 gen_eval 协议，ZoeDepth 原配置）：n=2635，IR .7451，IN 161.09，FMR .9989，RR .5036，全对 RRE38.56°/RTE.956m，成功对 RRE6.75°/RTE.232m。
- 我们的 TF_GLOBAL 架构（DA3 源深度+连续 D1–D5，全量评测搜索预算 seeds=(0,1),stage2_top=4）：n=2635，RR .8782（strict .5104），全对 RRE9.56°/RTE.253m，成功对 RRE4.51°/RTE.164m；48 并行吞吐 3.60 pair/s（mean pair 16.66s）。
- Identity 基线：RR .6046，全对 RRE16.67°/RTE.371m，成功对 RRE11.14°/RTE.209m。
- 报告：`idea-stage/COMPARE_ORIGINAL_OVERLAP50_20261217.md`；结果：`output/freereg_coarsepose/thresholdfree/compare_scannet_original_overlap50.json`。


## 统一协议修正 + DA3+剪枝变体对比（2026-12-17）
- 评测协议统一为 pose-only：同一 2635 对、同一 `T_gt=inv(Pt)@Ps`、`compute_T_err`；RR=20°/0.5m，strict RR=5°/0.2m；同时报全对平均与成功对平均；不再跨架构比较 IR/IN/FMR（对应集指标只对有边方法有定义）。脚本 `experiments/freereg_coarsepose/unified_eval_original_overlap50.py`，结果 `output/freereg_coarsepose/thresholdfree/compare_scannet_original_overlap50_unified.json`。
- 新增 FreeReg DA3+剪枝变体（B：DA3+严格I2P+τ=0.3剪枝+原版ransacor，文件 `output/matchanything/strict_orig_prune_scannet.json` 过滤到 2635 对）：RR .9677（2550/2635），strict_RR .7416，全对 RRE 4.43°/RTE .153m，成功对 RRE 3.41°/RTE .129m。
- 同一协议下：TF_GLOBAL RR .8782，strict .5104，全对 RRE 9.56°/RTE .253m，成功对 4.51°/.164m；FreeReg raw 缓存 RR .5036，strict .1674，全对 38.56°/.956m（445/2635 Tpre det<0），成功对 6.75°/.232m；Identity RR .6046，全对 16.67°/.371m。
- 结论：DA3+剪枝 B 为当前最强基线，TF_GLOBAL 尚未超过它；相对 raw/identity 的优势仍成立。报告已更新为 `idea-stage/COMPARE_ORIGINAL_OVERLAP50_20261217.md`。


## 7Scenes test matchable overlap≥50% 统一评测（2026-12-17）
- 数据：`datasets/7Scenes` test，matchable_20261021 curated CSV + 源 overlap（双向3D NN r=0.0375 取 min）≥0.5，共 2629 对（7 场景，507 源图/544 目标 cloud）；manifest `output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json`。
- 统一协议：`T_gt=inv(cloud_pose)@image_pose`；`compute_T_err`；RR 20°/0.5m，strict 5°/0.2m；SE(3) 合法性校验；IR_match 对应级（FreeReg raw/B，排除填洞像素、用真实点云点）；IR_pose 统一位姿级（≤3000 源 GT depth 采样最近目标 cloud <0.3m）。
- 结果：
  - Identity：IR_pose .7752，RR .3317，strict .0186，全对 RRE 21.40°/RTE .640m。
  - FreeReg raw：IR_match .7420，IR_pose .8980，RR .8551，strict .2389，全对 RRE 8.29°(valid)/8.42°(penalty)，RTE .309/.316m，成功对 RRE 6.42°/RTE .250m；2 个 det=-1 非法位姿计失败；有效边 96.9/总边 228.0。
  - FreeReg DA3+剪枝 B：IR_match .9479，IR_pose .9163，RR .9779，strict .6181，全对 RRE 4.69°(valid)/4.76°(penalty)，RTE .177/.181m，成功对 RRE 4.19°/RTE .163m；1 个 det=-1 计失败；有效边 47.0/总边 107.0。
  - TF_GLOBAL：IR_pose .8944，IR_match N/A（pose-only），RR .9095，strict .4245，全对 RRE 8.89°，RTE .266m，成功对 RRE 4.97°/RTE .195m；2.44 pair/s（40 并行 wall 1079.5s），单对 16.29s。
- 结论：DA3+剪枝 B 最强；TF_GLOBAL 优于 raw（RR/strict/RTE/成功对精度）但全对有效 RRE 略高、显著弱于 B；后续需改进尾部误差与 FPS。
- 文档：`idea-stage/7SCENES_TEST_OVERLAP50_EVAL_20261217.md`；结果：`output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50.json`。


## AGENTS v2 统一评测协议重评 7Scenes + ScanNet（2026-12-17）
- 协议：图像 GT depth metadata depth_file 原始 uint16/1000、0<d<=6m；IR 3D 距离<0.05m（GT depth 有效源像素）；FMR IR>=0.1；RR 用方法有效 2D-3D 对应 PnP-RANSAC(SOLVEPNP_P3P,50000,8px) -> cloud→image T_est，在 cloud_*.npy 上 RMSE<0.1m；RRE/RTE 对所有 pose-valid 对（含错误姿态）；逐 scene mean/median 宏平均；FreeReg raw/B 用其对应输出，TF_GLOBAL 无对应输出 IR/FMR=N/A，RR/RRE/RTE 直接用预测位姿（T_est=inv(T_ours), RMSE<0.1m）。ScanNet 按用户要求也用 matchable_20261021 + overlap>=0.5（551 对，datasets/scannet_gen test）。
- 7Scenes (n=2629, 7 scenes macro)：raw IR .2057/FMR .7652/RR .3978/RRE 10.66°(med 7.11°)/RTE .285m(med .199m)/bad .7722；DA3+剪枝B IR .4046/FMR .8961/RR .5166/RRE 7.64°(5.28°)/RTE .217m(.163m)/bad .7139；TF_GLOBAL IR/FMR N/A，RR .3130/RRE 8.71°(5.35°)/RTE .241m(.193m)/bad .8389。
- ScanNet (n=551, 31 scenes macro)：raw IR .2834/FMR .8681/RR .5246/RRE 6.59°(4.38°)/RTE .237m(.173m)/bad .6390；B IR .5322/FMR .9622/RR .6218/RRE 4.85°(3.47°)/RTE .182m(.133m)/bad .5724；TF_GLOBAL IR/FMR N/A，RR .5781/RRE 6.10°(3.19°)/RTE .168m(.126m)/bad .5766。
- 修复：Codex 评审发现 PnP 输入不应被 GT depth 掩码过滤，已分离 IR 掩码与 PnP 有效对应并重算两数据集；FPS：TF_GLOBAL 7Scenes 2.44 pair/s(40并行)/ScanNet 2.10 pair/s(32并行)，FreeReg 匹配阶段 7Scenes 5.65 pair/s/ScanNet 3.92 pair/s（特征预处理另计）。
- 报告：`idea-stage/AGREEMENT_V2_EVAL_20261217.md`；结果 JSON：`output/freereg_coarsepose/{7scenes,scannet_2d3d}/compare_*_agreement_v2.json`。
