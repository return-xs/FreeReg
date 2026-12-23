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

## TF_GLOBAL 目标结构场/D4 加速/尺度实验（2026-12-17）
- 代码：`experiments/freereg_coarsepose/cloud_structure.py`、`build_cloud_structural_cache.py`、`bench_tf_variants.py`、`continuous_global.py`（score_batch/vectorized/tree_workers/粗到细/scale 诊断）。
- SUBSET140（`output/freereg_coarsepose/manifests/7scenes_subset_bench140.json`；每 scene 20 对，7Scenes matchable+overlap≥0.5）：
  - RENDER_TGT baseline（bench_base_summary）：RR .2786 / RRE 11.09° / RTE .263m / mean 15.4s（旧负载）。
  - CLOUD_TGT（bench_cloud_summary）：RR .2929 / RRE 5.86° / RTE .243m / mean 15.4s；
  - VEC_TW4（bench_VEC_TW4_summary）：RR .2857 / RRE 6.14° / RTE .248m / mean 6.6s（单对同负载 9.1→4.5s）。
  - stage2_top8（bench_VEC_TW4_S8_summary）：RR .2929 / RRE 6.99° / RTE .246m / mean 8.4s。
  - HIER H1（bench_H1_summary）：RR .179 / RRE 6.83° / RTE .263m；H2：RR .221/RRE 6.67°/.252m；H2I150：RR .214/RRE 8.86°/.264m。
  - VEC_1SIG（bench_VEC_1SIG_summary）：RR .236/RRE 7.37°/.266m；单 sigma 探索减半掉点。
  - SCALE（bench_SCALE_summary）：139/140 det^(1/3)≠1，valid_T 无效，macro RR .007；rigid 保持 scale=1。
- 文档：`idea-stage/TF_GLOBAL_OPT_20261217.md`；可视化流程图：`idea-stage/figures/tfopt_cloud_hierarchical_flow.png`；待 Codex 评审与全量 v2 复测。

## TF_GLOBAL 优化修复与跨数据集验证（2026-12-17 续）
- Codex gpt-6-astra/max 评审（线程 01a28441-9496-70b2-9e57-416d594eda47）：修复 bench 静默过滤缺失 ID/统一 eval_agreement_v2、清晰保存 config；去除 D>0.1 与 0.01<z<15 裁剪；cloud PCA 排除自身/校验 k≥3/clip；score_batch 校验 6/7 维与空批；删除错误 importance 路径；去除未生效 full_top/local_*；D5 保留全部 raw/refined/identity + stage2 候选复合选择。
- ScanNet 31对（每 scene 1 对）：A2 RENDER 标量 immediate RR.7097/RRE3.02/RTE.1225/time11.84；B2 CLOUD 新缓存 .5161/3.65/.285/time11.32；C2 RENDER batch/deferred tw4 .7097/3.27/.1272/time6.81；D2 CLOUD .5161/3.55/.1488/6.60；E 标量 deferred .7097/3.27/.1272/12.07；F batch/deferred tw1 .7097/3.27/.1272/12.29（E=C=F 证明差异为 deferred 更新）。
- 全量 ScanNet 551：旧 RENDER 标量 .5781/6.10/.168/bad321/time14.78；新 CLOUD_TGT+VEC_TW4 .4539/8.27/.263/bad406/time6.5（跨数据集负迁移）；新 RENDER+VEC_TW4 .5671/4.90/.173/bad343/time6.84（延迟约2.16×，但逐对RR丢50/增33、宏平均-0.011）。默认保持 RENDER+标量 immediate，VEC_TW4 作为可选加速。
- 7Scenes SUBSET140 旧结果仅 v1 缓存/旧代码；修复后新 cloud 缓存未全量重跑。

## Target 结构场重设计 TGT_CONF_ADAP（2026-12-17）
- 诊断：CLOUD_TGT 修复PCA后 7Scenes140 RR .2714 vs RENDER .2786（旧 .2929收益消失）；ScanNet31 k=20/100/200 RR .516/.452/.452 vs RENDER .710 → 直接3D PCA路线舍弃。
- 渲染/置信/多尺度候选小样本筛选见 `idea-stage/TF_TARGET_STRUCT_V2_20261217.md`；固定参数候选均呈现 7Scenes/ScanNet 取舍；重复concat伪影已废弃。
- 新候选 `TGT_CONF_ADAP`：投影点间距 s_px 归一化连续填充置信 `conf=exp(-0.5*(dist/(3.5*s_px))^2)`，`wP*=0.5+0.5*conf`，splat半径按 `2*min(H,W)/480` 缩放；目标侧D1-D3同构。
- 筛选结果（标量 immediate）：7Scenes140 RENDER .2786/11.09/.263/123 → CONF_ADAP .3214/7.12/.243/114；ScanNet93 RENDER .6022/6.36/.169/50 → .6237/4.53/.157/50。全量7Scenes2629：RENDER .3130/8.71/.241/bad2135 → CONF_ADAP .3296/8.62/.245/bad2153（holdout2489：RR .3137→.3303，逐对+10 net；RRE/RTE略退）；全量ScanNet551：RENDER .5781/6.10/.168/321 → CONF_ADAP .6135/5.37/.164/324（holdout458 RR .5649→.5946 +.0297，RRE6.12→5.65，RTE.174→.172，逐对+8 net）。评估TGT_CONF_ADAP双数据集RR均提升；超参/支撑集bug评审已记，pre-splat v2复测中。


## TGT_CONF_ADAP V2 pre-splat 支撑复核（2026-12-17）
- 修复 spacing/置信距离共用 pre-splat z-buffer visible support（避免不可见远层/重复投影导致 spacing→0；dist 不再膨胀）；代码 `target_rendered_field.py` 默认更新；`tgt_conf_adap_v2`。
- 7Scenes140：RR .3286 / RRE 7.94° / RTE .238 / bad116（基线 .2786/11.09/.263/123；旧支撑 .3214/7.12/.243/114）。
- ScanNet93：RR .6129 / RRE 4.32° / RTE .164 / bad48（基线 .6022/6.36/.169/50；旧支撑 .6237/4.53/.157/50）。
- 双数据集筛选集相对基线 all-metric 改善；**V2 pre-splat 全量 v2 复跑完成**：7S2629 RENDER .3130/8.706/.2410/2135 → V2 .3286/8.279/.2402/2112（holdout2489 RR .3137→.3248，RRE8.29→8.27，bad2012→1996，RTE.236→.239）；SN551 RENDER .5781/6.099/.1684/321 → V2 .6191/4.959/.1679/319（holdout458 RR .5649→.6068，RRE6.12→5.21，RTE.174→.174，bad271→271）；逐对RR 7S net+3、SN net+2。


## 默认切换与遗留问题（2026-12-18）
- 用户确认 TGT_CONF_ADAP_V2 设为默认：已更新 run_7scenes_thresholdfree.py、run_scannet_thresholdfree.py、bench_tf_variants.py 默认 target_dir 为 `structural_cache/tgt_conf_adap_v2`；全量结果见 compare_*_agreement_v2_conf_adap_v2.json。
- scene0197_01:0→5 early global v1 优于 final 的原因已定位（当前 sharp 选择目标偏好错误平面重合、old/GT 在当前 IRLS 漂移、旧归档分尺度与目标深度口径不同），但未改 D4/D5 目标/选择逻辑，该问题未修复，仅记录。

## TF_MIX 首版实验与固定池诊断（2026-12-18）
- 实现 `mixture_global.py`（固定模板高斯混合对数似然、双向、体积项/背景项、Stage1 原 DE + 原分数/混合分数、SE3 Umeyama 回溯接受）；入口 `--solver base|mix|accept` 默认 base 兼容。
- Codex 评审修复：out/summary 路径冲突、pi_mix 生效、回溯 1→.5→.25 严格接受、Stage2 精确去重、全云带宽估计后再索引模板点、tr/shape 校验、零法向 isotropic、记录配置等；单 pair sanity 通过。
- 筛选（7Scenes140/ScanNet93，V2 缓存冻结，标量 immediate）：
  - base：7S .3286/7.94°/.238/bad116；SN .6129/4.32°/.164/48。
  - accept（旧分+同回溯）：7S .2714/7.00/.243/121（RR退化）；SN .6344/4.45/.158/43（RR提升）。
  - mix 计划默认：初版 7S .1214/12.55/.299/132，SN .2366/9.59/.243/69；修复 full-cloud 带宽后 7S .1786/10.48/.274/127，SN .3871/7.34/.193/63 →均远差于 base。
- 固定候选池诊断（diag_mix_pool.py，7S28/SN31）：排序准确率 old .666/.788 vs mix .537/.586；top1 RR old .179/.581 vs mix .179/.323；强边权+朝向诊断变体 .691/.759、RR .214/.484，仍不及旧分。
- 结论：不让首版 TF_MIX 替换默认，不启动全量；失败原因记录为 log-mixture 高覆盖偏置+DA3偏差+密度/权重设计；后续若继续需重设计评分。


## TF_ANCHOR 实验与修正（2026-12-18）
- 实现 `experiments/freereg_coarsepose/anchor_global.py`（方向均衡旧加权Welsch核 + 锚点关系通道 + SE3 回溯；入口 `--solver anchor|anchor_select`）；结构图 `idea-stage/figures/tf_anchor_flow.png`；文档 `idea-stage/TF_ANCHOR_RESULTS_20261218.md`。
- 固定完整候选池初版诊断（`fullpool_7s140.json`/`fullpool_sn93.json`）：旧复合 .3286/7.94/.238/.829 与 .6129/4.32/.164/.516；方向均衡 .3286/6.85/.234/.843 与 .5914/4.37/.163/.548；初版 anchor 等权 .2643/8.70/.255/.857 与 .5806/5.66/.186/.570。Codex 评审（gpt-6-astra max 只读复核）指出 anchor 仅比较匹配中心描述子相似度、未验证实际邻边映射/多对一塌缩；两通道证据尺度不同；spec 漏掉法向变化为零的单平面有限边；无 GT/坐标旋转/严格提升验收错误。
- 发现并修复首版通道尺度失配：方向通道 raw 幅度 ~0.003–0.018 vs anchor ~0.865，w=.5/.1 实际被 anchor 主导（初版 tfanchor_w05/w01 结果作废）；`anchor_global.py` 方向通道改为规范加权均值 `sum(alpha*cw*kern)/sum(alpha*cw)`。
- 修复后子集（7S140/SN93，jobs16）：方向单独 7S .2643/7.256/.248/bad121、SN .5914/4.633/.160/48；修复等权 w=.5 7S .2643/7.051/.246/bad121、SN .6237/4.532/.154/bad45（base .3286/7.94/.238/116、.6129/4.32/.164/48）。
- 修复后全量 v2（冻结 V2；w=.5 old/square/dir_balance/anchor）：7S2629 RR .3286→.2951，RRE 8.279→8.499，RTE .2402→.2423，bad_rate .8280→.8476 / bad_total 2112→2173（逐对 +140/-213 净-73，mean_time 12.38s/pair）；SN551 RR .6191→.6176，RRE 4.959→5.138，RTE .1679→.1567，bad_rate .5549→.5494 / bad_total 319→319（逐对 +55/-50 净+5，mean_time 14.01s/pair）。输出 `TF_GLOBAL_ANCHOR.json`、`compare_*_agreement_v2_tf_anchor.json`。
- 结论：预注册退出条件未通过（7S 全指标退化；SN RR/RRE 退化、仅 RTE/bad率改善），不替换默认、不包装成改进；默认保持 `TGT_CONF_ADAP_V2 + base D4/D5`。

## 2026-12-18 idea-discovery 新分支（结束 TF_ANCHOR/D4–D5 后）：MP-RoMa-Pose（仅提案/计划，未实现未运行）
- 方向：`/idea-discovery 结束该分支，找别的思路`；run state `i2p-post-tf-pivot-20261218`；新报告 `idea-stage/IDEA_REPORT.md`（旧 canonical 已存档 `idea-stage/surveys/IDEA_REPORT_20261214_before_posttf_pivot.md`），提案 `refine-logs/FINAL_PROPOSAL.md`，计划 `refine-logs/EXPERIMENT_PLAN.md`，结构图 `idea-stage/figures/mproma_flow.png`。
- 旧 TF_ANCHOR 分支正式收束：全量 7S2629 RR .2951/RRE8.50/RTE.242/bad2173 vs base .3286/8.28/.240/2112；SN551 .6176/5.14/.157/bad319 vs base .6191/4.96/.168/319；退出条件未过，默认保持 TGT_CONF_ADAP_V2+base，不再继续结构核/评分调参。
- 新候选 MP-RoMa-Pose：保留冻结 MatchAnything-RoMa 原生 `gm_cls` 64×64 target-anchor 多峰分布+certainty，绕开 `cls_to_flow_refine` 主峰+4邻域压缩；固定预算提案+共同 SE(3) 连续分布似然/EM+情景重跑冻结 fine refiner；无训练/无硬阈值/无 FreeReg 分支；等预算 90 对（7S 28/SN 62，固定两 45 对块）四臂 A/B/C/D，**尚未运行**。
- 备选 PCR-Match（pose-conditioned render→RoMa 匹配→连续 PnP 循环）、RN-SGR（DSINE 法向源几何修复，需下载）、DRS-VPT（冻结监督基线，训练含 7Scenes/ScanNet++，仅单列对比，不作新方法）；生成伪RGB/源参考生成/特征替换/硬阈值结构/GSF/IVR/旧 OT/选择器均按旧负证据不重复。
- 文献：`research-wiki/LITERATURE_RETRIEVAL.md` 已追加 2026-12-18 检索；新增 13 篇笔记；`research-wiki/index.md` 已 rebuild（209 papers）。

## 2026-12-18 7Scenes RR 低于 FreeReg raw 离线诊断（非新方法/不改默认）
- 触发：7Scenes test2629 v2 上 TF_GLOBAL `TGT_CONF_ADAP_V2+base` RR `.3286` vs FreeReg raw `.3978`；用户要求放下 D4 重设计先定位问题、核对“7S 平面更完整/少破碎”假设并观察失败 pair。
- 实现/数据：`experiments/freereg_coarsepose/diag_7scenes_failure_modes.py`（2629 pair，0 err，墙钟 3s jobs24）、`diag_7scenes_selected.py`（6 对含 GT/ours/raw 位姿与 score/ov/metrics）；输出 `output/freereg_coarsepose/7scenes/{failure_modes_diag.json,diag_da3_vs_gtdepth_pairs.json,da3_vs_gtdepth_stats.json,cloud_completeness_stats.json,diag_selected_structure_20261218.json,diag_selected_pairs_poses_20261218.json}`；SN 对照 `output/freereg_coarsepose/scannet_2d3d/cloud_completeness_stats.json`。
- 象限：both 595 / raw-only 712 / ours-only 356 / neither 966。raw-only 中 50.4% RRE<5°（RTE .199m/RMSE .165m，低旋转误差平移错位组；translation norm_span_frac .671，不命名沿表面滑移）；RRE<5° 箱内 GT sel>ours 为 0%。最终错误姿态 comp > 精确 GT 696/712（97.8%）；精确 GT > 最终姿态 comp 16/712（2.2%）/sel 11/712（1.5%）；不能当搜索失败占比（search 分 sg=.15 vs Stage1 .20/.12；c91d 有 raw 非GT姿态 comp .0282>ours .0252）。
- 目标函数/重叠：raw-only GT wfrac10 中位 .394 vs ours 错姿 .612（both GT .685）；GT wfrac10 AUC .134（有姿态/目标权重耦合，仅描述）；无权重/双向 GT NN 中位距离 AUC .860/.857。结构统计 AUC：tgt w_mean .505、lam_top .461、dir_ratio .483、tr_med .611（反向），src tr_med .615，overlap .437。7S vs SN target tr50 .00443 vs .00557（仅略平滑）；raw-only target 更密更大（n 18,395 vs 14,153；bbox 4.50 vs 3.82m）。
- 源深度（MedAE 非均值；camera/depth 链未闭环，条件于 raw 成功且 pair 加权，113/507 source 交叉）：raw-only DA3 ratio_med .9386、MedAE .1434m、meanAE .1578、rel .0695 vs both 1.0011/.0532/.0730/.0302；MedAE AUC .865、meanAE .875、rel .843；scene 内 fire .883/redkitchen .935（chess .630/office .681，heads/stairs 样本不足）；fire/redkitchen/stairs ratio .939/.937/.889；valid_frac ~.89。另修正字段：`mae` 为 MedAE；`affine_s` 为 DA3≈s·GT+b 斜率，仿射残差 rawonly .0407 vs both .0323。
- 可视化：notebook `idea-stage/pilots/7scenes_failure_diag_20261218.ipynb`（plotly，源 RGB+target 结构投影、target 相机系 3D GT/ours/raw、be727 DA3/GT 深度对照）；流程图 `idea-stage/figures/7scenes_diag_flow.png`；报告 `idea-stage/7SCENES_RR_DIAGNOSIS_20261218.md`（已吸收 Codex gpt-6-astra max 评审修正）。新增 `diag_7scenes_depth_completeness.py` 复现 DA3/GT 深度统计与 7S cloud completeness；相机链（RGB 525/depth 585/配准）需先核验。默认方法与缓存未改；未测试 RGBDv2/TUM/12Scenes。


## 2026-12-18 DUALPOSE 双路/分阶段调研与 P1/P2 pilot（新增分支，未改默认）
- 方案/评审/结果：`idea-stage/DUALPOSE_RESEARCH_PLAN_20261218.md`（§6 汇总结论 PROCEED WITH CAUTION, thread `01a2888d-33c4-7782-b606-5148d8bd63fa`）、`idea-stage/DUALPOSE_P1P2_RESULTS_20261218.md`、`idea-stage/figures/dualpose_pilot_flow.png`；目录 `experiments/freereg_dualpose/`（从 pipeline 复制）。
- P1（`p1_structure_diag.py` → `output/freereg_dualpose/p1_structure.json`）：507 unique source / 544 unique target 渲染深度 stride4 plane mixture+残差/法向摘要 join 2629 pairs；rawonly vs both AUC：src/tgt K .508/.536，pi_top3 .439/.458，entropy_mean .556/.479，tr_med .610/.608（rawonly 略粗糙），ncc .578/.568；无强支持“可靠结构稀缺”单量；6 点名 pair 不统一；历史 union 背景 macro .5493（不当 B 上界）。
- P2a 探索对照（`p2_roma_branch_pilot.py` → `p2_roma_pilot.json`，含 wrapper 阈值+PnP-RANSAC 8px+填充深度反投影，不满足方法契约仅参考）：micro RR14/20(.70)/scene macro .6548，named6 5/6，hash14 9/14，scene-median RRE 7.143°/RTE .216m/bad13/20，IR(valid).452/FMR.90；与 P2b 同时改采样/渲染/锚点/solver，不能归因 solver。
- P2b 代码审计（thread `01a288a4-6e7d-7a50-943d-12fbbd8efc3c`，需修复后继续）：修复 z-buffer 重复像素取最小深度+ID平局（两遍 np.minimum.at）、连续损失固定分母+负深度软惩罚（无随位姿删点；自检通过）、加权采样边界/default输出名；旧 `deprecated_zbug/p2b_roma_tf_*` 缺陷已弃用。
- P2b fixed（`p2b_roma_thresholdfree_pilot.py` → `p2b_roma_tf_fixed.json` + `_corr.npz`）：raw dense main-peak+固定预算5000概率采样+P3P256+768子集Cauchy top8+Adam250+原始点ID锚点；micro RR 12/20=.600、scene macro .5833，named6 3/6(c91d/cf3b/0b88；55d/698/be727失败)，hash14 9/14=.643；scene-median宏平均 RRE7.685°/RTE .204m/bad16/20；IR(valid) micro .4978/scene .4815/all-corr .4459/FMR1.0；RR成功12中8 bad_pose；GPU fwd .244s+CPU solver1.938s+含评测2.263s/pair；仍未闭合 raw gm_cls/attenuate_cert/Ks-Kt/90对等总预算。
- P2c（`p2c_score_pilot.py` → `p2c_score_pilot.json`，修正版）：A/B 固定集 B-only9/both3/A-only0/neither8；S_match 全选B（selectedRR .60=oracle union .60，无选择增益，自洽偏置且sigma与solver不完全一致）；S_struct 选A18/20（.25）；结论降级为需留出/交叉证据验证选择增益。
- P1/P2 为机制/接口 pilot（20 对含6点名+14 hash，不是总体估计）；下一步按预注册 90 对 B0/B1（7S28+SN62）等预算、raw gm_cls/无阈值契约、Stage3 留出锚点对照（未实现）。默认未改；未测 RGBDv2/TUM/12Scenes。

- P3（2026-12-18，用户问题：两侧结构边缘深度图 RoMa 对应）：`prep_edge_maps_pilot.py` + `p3_roma_edge_pilot.py`（D1-D3 edge maps stride2→灰度图；冻结RoMa dense主峰+固定预算+原ID锚点+threshold-free solver；非raw gm_cls）。20对：micro RR 9/20=.450/scene macro .4524；named6 2/6（55d/698）；hash14 7/14；RRE宏10.23°/RTE.265/bad16/20；IR(valid).299/FMR.95。与 P2b RGB↔depth（12/20=.60）互补：R-only6/E-only3/overlap6，union R∪E 15/20=.75；raw∪R∪E 18/20=.90。记录 `idea-stage/DUALPOSE_P3_EDGE_ROMA_20261218.md`；未改默认。

- P4（2026-12-18，流程接入审视）：`idea-stage/DUALPOSE_INTEGRATION_20261218.md`、`idea-stage/figures/dualpose_integration_flow.png`；`p4_integration_pilot.py` → `output/freereg_dualpose/p4_integration_pilot.json`；评审 thread `01a28916-7fe3-75b3-b1e8-314a59107951`（PROCEED WITH CAUTION）。20对诊断：A/B/E原始RR 3/12/9；B/E交集6/B-only6/E-only3/A独有0；oracle A/B/E 15；refine_icp后 A2/B3（保3丢9新0）/E3（保1丢8新2）；Fused 10/20（新救2丢4；cdb RMSE.0979/RRE7.27/RTE.245仍bad，待验证）；D4/D5选择5，自己match 12/9，cross 9，平均共同拟合11。评审修正：放弃现有refine_icp覆盖外部候选+原D5裁决；H4联合软对应目标与Interface II共同验证并列核心；Interface I可执行；Stage3需先修深度作用路径与fit/verification隔离。流程审计：uniq未去重/默认13候选/无provenance；Stage2全范围translation DE；obj_sel平方权重 vs obj_search/refine (0.3+0.7w)乘积；E与A共享算子非同一最终场。下一步P0/P1契约修复+原20对复验+90对四行核心对照。


## 2026-12-18 DUALPOSE P5 固定 90 对最终架构定稿候选（未改默认）
- 文件：`idea-stage/DUALPOSE_P5_FINAL_20261218.md`；`experiments/freereg_dualpose/p5_common.py`、`p5_edge_prep.py`、`p5_gen_corr.py`、`p5_run_candidates.py`、`p5_refine_children.py`、`p5_eval_arch_full.py`；产物 `output/freereg_dualpose/p5_pairs90.json`、`p5_corr/`、`p5_candidates.json`、`p5_children.json`、`p5_architecture_full.json`、`p5_architecture_results.json`。
- 固定 90 对：7S 28（每 scene md5 排序前4交替 B0/B1 各2）+ SN 62（每 scene 前2各1）；7S 14 对与旧 pilot 重合。实现 raw RoMa forward（绕过阈值/clamp/衰减）；固定预算 5000；两遍 z-buffer 原始 target ID；并查集按 (source query grid id, target point ID) 先分组后提案；P3P256（无 cheirality 过滤）+ 768 子集 Cauchy σ16px + 负深度 softplus 固定分母，top8 Adam250；A 已存位姿；共同 sealed verification energy 选择；全 90 对 0 error。
- 结果（macro RR；bad）：raw 7S .3571 (23/28)/SN .5161 (41/62)；A .2500 (24/28)/.5806 (37/62)；B_top1 .6071 (21/28)/.6290 (34/62)；C_top1 .5000 (22/28)/.6452 (35/62)；F_top1 .6071 (20/28)/.6935 (31/62)；BC_verify .6429/.6935；**ABC_verify_top3 .6429 (21/28; RRE 6.89° RTE .1845m)/.6935 (31/62; RRE3.60° RTE.1315m)**；ABCF .6071/.7097；ABC+children .5714/.7097；oracle ABC .6429/.8548。B0/B1：7S ABC .5/.7857，SN .7419/.6452。
- 选择：7S {B17,C10,A1}，SN {B31,C30,A1}；vs A 7S 11/0、SN 14/7；vs B0 1/0、5/1；vs C0 4/0、6/3。IR/FMR all valid：7S B .4822/.9286 C .3682/.9286；SN B .5282/.9032 C .4689/.9516（最终无统一对应→N/A）。
- 结论：最终架构暂定 ABC_verify_top3；F/children 不纳入；验证选择相对 oracle 差距大（选择器为主要瓶颈，非候选覆盖）；冻结 matcher 相关误差与 90 对子集为限制；默认未改；未测 RGBDv2/TUM/12Scenes。

- P5 Codex 评审（thread `01a28957-fb24-76f3-a012-876b25a688e6`，gpt-6-astra max）：核心读入/ID/能量/指标核对通过；指出相机链 P0 未闭合、去重阈值已移除并重跑（数值不变）、fit/verif 仅 qid/target-ID 不相交但可共享原图像素、H4 joint 未实现、F/children 非整体更差、A 尾部收益但成本高、5000 为过滤前预算（最小有效 163、最大组 600）、不可断言排序为唯一瓶颈。结论：ABC＋共同验证继续推进；正式定稿前需相机契约、等预算 B-only、真正 H4 joint、完整延迟与隔离确认。报告已按评审修正（`DUALPOSE_P5_FINAL_20261218.md`）。


## 2026-12-18 DUALPOSE P5 follow-up：A+C 与 B-only 对照（用户质疑 B 分支）
- 问题：审稿人会问为何不直接用 B（冻结 RoMa RGB↔render depth），又快又好；C 在自有 D1–D3 结构边缘图上可接受；建议对比 A+C。
- 实现：`experiments/freereg_dualpose/p5_eval_ac.py` → `output/freereg_dualpose/p5_ac_ablation.json` + `p5_eval_ac.log`；报告 `idea-stage/DUALPOSE_P5_AC_ABLATION_20261218.md`；复用固定 90 对候选/对应，AC 用 C-only verification，AB/B-only 用 B-only verification；无阈值/无 GT 推理/0 invalid。
- A+C_verify_top3：7S RR .5000/bad22/RRE14.42°/RTE .4281m；SN .6452/bad35/RRE6.62°/RTE .1737m；A 被选 0/90；oracle_AC RR上界 7S .5714（<B_top1 .6071）/SN .8387；A 单独救回 7S2/28、SN12/62（oracle返回A19/46含回退）。B_only：B_top1 7S .6071/SN .6290；B_verify_top3 7S .6071(bad20,RRE8.75,RTE.2375)/SN .6129(bad34,RRE5.91,RTE.2176)；AB_verify 同 B。原 ABC .6429/.6935。
- 评审修正（thread `01a2898b-074c-75c2-a7dc-eff29b3f34d9`）：AC fold受B+C联合图影响属缓存条件消融；SN AC .6452 比B_top1 .6290高1/62；更简单成立但速度未测；oracle行RRE/RTE非最优界。补充 `p5_eval_pool_verif.py`→`p5_pool_verif.json`（事后探索不可选架构）：AB__vC 7S .5714/SN .7419；AC__vB 7S .5357/SN .7581；ABC__vBC .6429/.6935；BC__vBC RR同。结论：当前A+C+C-only不宜主方案但不淘汰A+C；ABC暂保留，C仅补充结构证据，不能称三分支缺一不可；定稿前需清洁分支fold重解、真正H4 joint/同预算B-only、相机链闭合与独立确认。

- 评审后补充②清洁单分支 fold 重解：`p5_eval_clean_branch.py`→`p5_clean_branch.json`（180 任务 0 err，wall230.3s）；AC_clean_top3 7S .5000/bad20/RRE14.44/RTE.4339、SN .6452/bad30/RRE5.91/RTE.1752，A 入选 0/90；B_clean_top3 7S .5357/bad19、SN .6129/bad35；oracle_AC_clean 7S .5714/SN .8387。跨fold不能严格配对，但清洁fold下 AC 仍 7S低于B/两库A0入选/低于ABC。待做等总预算B-only/真正H4/相机链。


## 2026-12-18 新分支：SwapView-TF（放弃 RoMa，回到 TF-Global v2 互換视角结构一致性）
- 触发/动机：用户要求放弃 RoMa，回到 TF-Global v2 纯结构流程，针对 7Scenes 失败 pair 中视角变化导致两侧结构边缘不一致、D4 无法优化的问题；提出点云侧用 RGB 位姿提取边缘、RGB 侧用深度相机位姿提取边缘的互换视角对比。用户观察 ScanNet 更保持同一水平角度：实测 7S2629 vs SN551 中位 world azimuth diff 12.31° vs 6.55°，relative rotation 18.91° vs 11.49°；7S 内 raw-only vs both 的视角差 AUC .566-.596（中等相关、非唯一原因）。
- 方案/图/报告：`idea-stage/SWAPVIEW_TF_PLAN_20261218.md`、`idea-stage/figures/swapview_tf_flow.png`（脚本 `draw_swapview_flow.py`）、`idea-stage/SWAPVIEW_TF_RESULTS_20261218.md`；代码目录 `experiments/freereg_swapview/`（复制 pipeline；`swapview_common.py`、`diag_swapview_named.py`、`diag_projection_control.py`、`export_tf_candidates.py`、`rerank_swapview.py`、`pose_path_swapview.py`）；输出 `output/freereg_swapview/`。
- 设计评审（thread `01a289aa-e957-7233-90e0-d03b1d3f6ea6`，gpt-6-astra max）：值得继续但需重大修订：相机链 P0、填充后置信度污染 D1-D3、固定栅格不等于固定支持、cosine 可被整体缩放抵消（推荐去均值软 Dice + support/shuffle/shift 对照）、目标向可能放大 DA3 尺度误差、D4/D5 已双向、候选池归档13个、先测耗时/扰动再看局部精化、dev 6对非确认集。已按此实现：原始 z-buffer 不填充、D1-D3 只在 valid、pre-splat 支持置信度、去均值软 Dice、support/shuffle/shift/投影对照、σ敏感性；修复初版 GT 变换方向 bug（修复后与 diag 逆差 <3e-16）。
- 诊断（6 named dev，σ=2）：GT>ours 的 pair 数 sym 5/6、source 5/6、target 3/6、support-only 2/6；σ=0 source 6/6；shuffle≈0；shift下降有限；投影原生边权对照 sym 4/6/source 5/6/target 3/6。698 反例：sym .059<ours .129，support/target 均偏向错姿；raw 与原 FreeReg 成功一致，sym 与GT交替/接近。
- 候选重排：按归档配置 seeds(0,1), stage2_top4, 13候选/对，6对78候选全无 RR1；D5/sym/source/target/support/shuffle/shift 均 RR 0/6、bad 6/6。D4 候选池漏正确盆地，swap-view 重排不能救回。
- 路径：ours→GT 测地分数非单调/有谷（c91d .195→-.103→-.113→-.115→.477；698下降；be727 0.75后回落），不启动局部精化。
- 当前结论：源视角交换有机制判别信号，但双向末优于源向、目标向不可靠、当前形式不能解决失败；不调参、不作方法确认；下一步若要继续需先解决候选生成并在独立样本冻结规则。相机链 P0、6对dev限制保留；未改默认、无 RoMa/FreeReg 分支。


### SwapView-TF 结果评审修正（2026-12-18，thread `01a289bc-7211-7c63-852a-cde5b202920a`）
- 评审发现并已修：`_blur` zero-padding 使全1图 centered Dice≈1（改 nearest）；置乱应先平滑后置乱（已改）；路径端点用原矩阵（已改，端点=主表）；rerank 改 scene 宏平均（13候选全无 RR1，78/78 RR0；宏 RRE D5/sym/source/support 69.18/95.21/100.32/68.96°，RTE .977/1.468/1.322/.804m；RR0/bad6 不变）；投影原生边权对照因点集/渲染/采样不同不是干净隔离，撤回“重算D1-D3有独立收益”说法；候选缺失≠评分无误（698/cf3b 错姿高分）。修复重跑后 σ=2 GT>ours：sym 5/6、source 5/6（698仅差.003）、target 3/6、support 3/6；shuffle≈0但shift只小幅下降；路径 c91d/698 source 非单调，be727/cf3b/0b88 source 单调（仅5采样点）。已同步 `SWAPVIEW_TF_RESULTS_20261218.md` 与流程图标签（不填充/centered Dice/归档13候选/anisotropic）。未再次复审；相机链P0/6对dev/无尺度扰动/无原始点ID保留仍为限制。


### SwapView-TF 固定56对连续信号验证（2026-12-19，用户要求：连续无阈值/不要求双侧/平面锚点弱）
- 预注册 `idea-stage/SWAPVIEW_VALIDATION_PLAN_20261219.md`；样本 `output/freereg_swapview/independent_pairs.json`（7 scene×8=56；排除 named6+p2b/p3/p4/p5 34 pair/31 unique source；47 unique source/53 target；共享target7、跨角色帧6，非独立56）；结果 `idea-stage/SWAPVIEW_VALIDATION_RESULTS_20261219.md`、`independent_scores_return_freereg.json`（官方 return-freereg env Python3.8/np1.23/scipy1.9/cv2 4.3）、`independent_scores.json`（base env 参考）、`independent_validation_summary.json`。
- 官方 env σ=2 source-only：win 40/56 (.714)，mean +.04984，median +.02254，binom p=.00184，Wilcoxon p=8.4e-5，scene置换 gap p=.0156/win单侧p=.0469；σ0/1/4 win43/41/35 mean+.037/+.049/+.040（σ4 binom p=.081 不显著）。source分差显著大于 source_shuffle/sps/shift/target/sym（Wilcoxon diff 1e-4–.002）但胜率仅显著>shuffle，对shift/sps不显著；target32/56、sym36/56、support29/56、shuffle28-32/56。
- 按 ours RR0（37）source win 28/37=.757 mean+.0758；RR1（19）12/19=.632 mean-.0007；gap与RRE/RTE/RMSE Spearman .335/.535/.504。每 scene：fire8/8,stairs7/8,chess7/8,office6/8,pumpkin5/8,redkitchen4/8,heads3/8；所有scene mean gap正。
- 平面锚点探索（`anchor_plane_stats*`）：official env cache target pi_max RR0 .402 vs RR1 .501（低pi_max失败AUC .633），resp_entropy .171 vs .128（高熵失败AUC .616）；raw无填洞重渲染 pi_max AUC .624、熵AUC .663；pi_max与gap rho≈-.03至-.14不显著（不能证明独立机制）；cache填洞 vs raw影响数值；仅方向性线索非因果。
- 评审 thread `01a28bf4-16f8-7683-b74d-530b046e4783`（gpt-6-astra max）修正：非56独立、Wilcoxon≠胜率检验、原对照混双向且source support恒1、plane proxy过度表述、环境差（base 41/56 vs return 40/56，逐候选最多差.0759）、稀疏D3边界bug未修、D3逐候选rank非严格连续。均已披露/加source对照/support-preserving shuffle/固定官方env；稀疏bug待修。结论：有条件Go继续冻结信号验证；不宣称方法确认/全面优越/机制因果；下一步无GT真实候选排序+提案闭环、锁env、修边界。


### SwapView-TF 持续验证第二轮：真实候选重排/融合/局部精化（2026-12-19，评审 thread `01a28c13-a94b-72f1-b336-09d2ead2b41c`）
- 修复 sparse D3/plane_mixture 边界bug；官方 env return-freereg 导出归档配置13候选/对。三固定样本：dev56（728候选，143 RR1/29 pairs）、confirm56（56）、confirm2_50（50，因 heads6/stairs4 源耗尽；预写56需披露）。
- 选择融合预注册第三样本：`F1=argmax(z(source centered Dice σ2)+3z(D5))`（候选内标准化，连续无阈值；λ=3 固定）。scene宏结果：dev .3214→.3571/bad46→45/W2/L0；confirm .4643→.5000/bad39→39/W2/L0；confirm2 .4583→.5000/bad40→40/W2/L0；合并162对宏RR .4121→.4508，RRE7.362→7.294，RTE.2070→.2009，bad125→124；W6/L0 McNemar p=.03125，但独立确认只有confirm2 W2/L0 p=.5；合并scene置换 p=.125（评审）。confirm同轮R1 W1/L1，R2 W3/L2 bad39→40；confirm2 F2 W4/L2 bad40→40。8 seed source置换对照 W/L 3/9..7/6无一致；RRE宏中位 confirm2 5.367→5.580 变差。输出 `selector_fusion_summary.json`、`selector_fusion_macro_controls.json`。
- 环境：base3.13 精确复现历史 saved TF_GLOBAL；官方 return-freereg 精确复现重解 D5（评审重放）；基线不可混用。完整流程非处处连续（渲染/argmax等），仅称连续实值融合选择无阈值分类。
- 局部精化 `local_refine_source.py`：D5 top1 起点，3级37/38 evals：53/56 分数提高但 RR .321→.321（4W/4L），bad46→49，RRE5.77→5.82，不纳入。
- 速度：`source_view_score` 仅源向渲染+比较，bench 0.432s/candidate vs full 0.901s（2.09×，max diff 0），仍需端到端 FPS。
- 结论：候选排序层出现约3.9pp重复小增益但独立确认弱；局部精化负；不能宣称排除噪声/三样本独立/方向不可优化；下一高杠杆=源向参与等预算提案生成（原提案/仅改提案/提案+F1），并冻结环境/σ/λ/停止点；不继续调参。
- 局部精化大步长敏感性：`local_refine_large_ind56.json`（6°/0.15→3°/0.08→1.5°/0.04, 37 evals）RR .3214→.2857, W/L 8/10, bad46→49, RRE5.77→6.17，更差；不再做该局部搜索调步长。

- 等预算源向提案 pilot：`proposal_multistart_source.py`（D5 top3×13扰动=39源向评分/对，±2°/±.05m，先每start选优再池选source最高）。dev56：base macro RR .3214→.3750，bad .8214→.8036，4W/1L，RTE .2157→.1886；confirm56 同超参复制：.4643→.3929，3W/7L，RRE7.84→8.19，RTE .1885→.1968，反向失败。源向提案不稳定，不纳入；当前固定候选/局部/融合族已收敛。


### SwapView-TF ScanNet 冻结迁移验证（2026-12-19）
- 用户顺序：先做 ScanNet 验证再考虑全局提案。`SWAPVIEW_SCANNET_VALIDATION_PLAN_20261219.md`；全551对、官方return-freereg env；输出 `scannet_scores.json`、`tf_candidates_scannet551.json`（239s）、`swapview_rerank_scannet551.json`（547s，20MB，0err），脚本支持 `--dataset scannet`；报告 `SWAPVIEW_SCANNET_RESULTS_20261219.md`。
- 信号：σ=2 source GT>ours 343/551 (.623)，mean +.0148，binom p=9.7e-9，Wilcoxon 3.1e-10；scene macro win .6045/gap .0136；σ0/1/4 win .690/.673/.577 mean+.018/.019/.015/.009；sym327(.593)/target309(.561)/support212(.385,-.0063)/source shuffle268(.486,-.0002)/shift287(.521,+.0025)；RR0 144/209(.689)+.0291，RR1 199/342(.582)+.0061；误差相关RRE.127/RTE.163/RMSE.211。
- 候选：13/对7163候选，RR1 2935，含RR1 pair 445/551（106无）。D5宏 RR .6145/bad .5851/RRE4.733/RTE.1593；F1宏 .6437/bad .5436/RRE4.771/RTE.1585（RR +2.91pp，bad -4.2pp）；W29/L17 binom p=.1038；ΔRMSE p=.0949；scene RR 13正/7负/11平，bad改善15/变差6/平10；source置换5 seeds宏RR .573-.602，W/L多负。
- 结论：F1跨数据集小增益方向一致（7S confirm2+2pp、SN+2.9pp），bad改善，可冻结为候选验证模块；但单数据集McNemar不显著、非独立确认、106/551无RR1候选、named6极端全无候选→下一步考虑D4无关全局提案；不再调λ/σ。环境/候选重解baseline caveat同前。


### 2026-12-19 D4 无关全局提案（固定源视角结构场投影 + 盲 DE 多起点）
- 用户指令：先做几何/ID 契约审计，再做 D4 无关全局提案，同预算对照。
- 审计：`idea-stage/SWAPVIEW_GLOBAL_PROPOSAL_AUDIT_20261219.md`、`output/freereg_swapview/audit_geometry_id_{7s_named6,7s_ind12,sn12}.json`；K585 仅确认 depth→cloud 链；RGB/DA3 P0 开放；ID deterministic lexsort；原始坐标 `Q[pid_t]`。
- 代码：`experiments/freereg_swapview/fixed_field_proposal.py`、`run_global_proposal.py`、`evaluate_global_proposal.py`、`analyze_global_trajectory.py`、`test_global_proposal_correctness.py`、`summarize_global_eval.py`；图 `idea-stage/figures/global_proposal_flow.png`。
- 评审：thread `01a28c8a-6be7-7e10-b84c-c602cea94165`（gpt-6-astra max）指出并修复：固定分母/删样本、block2 完整性、`_shuffle_source` 键、法向硬门/masked NaN、断言测试、轨迹/候选多样性、D4 block2 实际 20-26 槽、`d4_merged` 必须独立块合并；修复后二审确认可启动（红灯项已清）。
- 正确性：`correctness_global_proposal.json` 全部 assert 通过。
- 同预算 dev56（`global_ind56_full.json`，11,520 evals/对，全部 13 槽，trajectory 11,520 pose/对；D4 block2 独立块已生成）：
  - Global-only：0/56 pool RR1，1/56 near(offline RRE<10/RTE<.2)，D5/F1/source/fixed_field RR 0/bad56；轨迹 56/56 unvisited（0 visited RR1，645,120 pose）。
  - D4 原池 D5 RR .3214/bad46/RRE 5.77/RTE .216；F1 .3571/bad45。
  - d4_merged（26槽/唯一25）D5 .3036/bad44/RRE5.78/RTE.214；F1 .3571/bad44。
  - d4_plus_global（26槽/唯一25.98）D5 .3214/bad46；F1 .3571/bad45（与D4逐对同，W/L 0/0）。
  - 主比较 d4_merged vs d4_plus_global：D5 W2/L3 p=1.0；F1 W2/L2 p=1.0；F1旧候选参照顺序 maxdiff=0；0 infra error。
  - named6：全部选择器 0/6 RR；Global池0 RR1；d4_merged池1 RR1未选；轨迹全unvisited。
- 结论：盲 SO(3)×R³ 多起点 + 固定场 proxy 在 11,520 预算未发现任何 RR1 盆地（5°/0.1m 级）；停止调该盲 DE，转向结构先验多起点（B），不宣称全机制不可能/相机链闭合/独立确认。
- 控制/消融（named6，全部 0 err）：source_shuffle/weight_perm/random/edge/depth/normal/no_support/support_only Global pool RR1=0、near=0、D5/F1 RR0/bad6，轨迹全 unvisited；无通道正贡献，负对照与主配置同结果。

### 2026-12-19 SwapView 结构先验多起点提案（v2 冻结版，D4/D5-independent）
- 评审/修复：thread `01a28c8a-6be7-7e10-b84c-c602cea94165`（gpt-6-astra max）要求修订后冻结；已修源空洞 `vc*conf`、均匀法向采样（p=None）、FFT 显式零延拓 padding≥3σ、选峰前 lag 限制 `[-2,2]^3`、连续软多样性（σ_d=.10m，无硬NMS）、规范位姿直接去重、配额 5/4/4 完整扫描、轨迹 schema/计数断言、evaluator GT/no-GT try 分离、结构/D4 选择归因拆分；新增断言测试全过（`correctness_structural_prior.json`、`correctness_global_proposal.json`）。
- 计划/图/实现审计/结果：`idea-stage/SWAPVIEW_STRUCTURAL_PRIOR_PLAN_20261219.md`、`idea-stage/figures/structural_prior_flow.png`、`idea-stage/SWAPVIEW_STRUCTURAL_PRIOR_AUDIT_20261219.md`、`idea-stage/SWAPVIEW_STRUCTURAL_PRIOR_RESULTS_20261219.md`。
- named6 sanity（6 对，0 err）：Structural-only pool 3/6 RR1（refine 5/6、init 0/6），D5/F1 .125、fixed/source .375；D4 orig pool 0/6；D4+Structural pool 3/6、D5/F1 .125。
- dev56 固定主实验（56 对，0 infra/metric/score error）：Structural-only D5 RR .3214/bad48，F1 .3393/bad47，source .3571/bad46，fixed_field .3929/bad45，pool RR1 28/56；D4 orig D5 .3214/bad46，F1 .3571/bad45，pool 29/56；D4 merged D5 .3036/bad44，F1 .3571/bad44，pool 33/56；D4+Structural D5 .3214/bad45，F1 .3929/bad43，source .375/bad44，pool 38/56。比较：D4+Struct vs D4 F1 W2/L0 p=.5、D5 W0/L0；vs D4_merged D5 W3/L2 p=1.0、F1 W4/L2 p=.6875（数值小幅正增益、不显著；dev56 为 7 scene×8 对，宏RR=总体RR）；Structural-only vs D4 D5 W7/L7、F1 W8/L9。归因：初始候选 RR1 14/56、refine 轨迹访问 38/56、最终 refined 26/56、initial∪refined 29/56、最终池 28/56；10 个 visited_but_not_pooled 中 9 个在 initial∪refined 终点已不存在、仅 1 个池压缩丢失；combined F1 选中 Structural 3（RR1 3）/D4 53（RR1 19）；categories unvisited18/visited_not_pooled10/pooled_not_selected9/structural_selected19。成本记录：Structural mean 32.74s/pair（prep1.05, normal .29, FFT16.21, init proxy3.09, refine12.07），proxy eval mean2627.9；D4 block2 归档 mean12.05s/pair，2.7× 仅记录比值（计时边界不同、非成本匹配）；计时不含 DA3/下游，未测端到端 FPS；0.37 pair/s 为线性推算非实测；D4 n_scored=13 是输出槽数非搜索调用数。
- 对照/消融（dev56）：no-rotation-opt pool4/56、D5/F1 .0536；no-translation-prior pool4/56、D5/F1 .0714；no-refine（复用512初候选top13 proxy）pool12/56、F1 .1964；weight_perm 置换干预（保留坐标/法向/源结构，仅打乱目标边权-位置关联）pool28/56、F1 .3929 vs 主版 .3393（逐对 W7/L4）、D5 .2857 vs .3214（W4/L6）：未支持该关联对覆盖及 F1 的特异收益，不否定其余几何结构作用。固定槽位记录成本对照（非受控同成本）：D4 block2 13槽 pool29/56、归档12.05s/pair vs Structural 13槽 pool28/56、32.74s/pair。
- 结论：结构先验在开发集恢复候选覆盖；固定选择器数值增益较小、尚不足以支持可靠改进，记录耗时较高。停止 v2 冻结版、不调参、不替换默认；该结果不证明方法无效，也不是同成本对照下的否定结论；相机链 P0/非独立样本/proxy≠D3 caveat 保留。

### 2026-12-19 RRE-first 粗位姿 + 平移-only 精化（dev56 探索，thread `01a28d71...`）
- 用户架构：TF-Global 输出粗位姿，先让两侧结构/旋转对齐（低 RRE），RTE 交后续精位姿。计划/图/结果/审计：`idea-stage/RRE_COARSE_TRANSLATION_{PLAN,RESULTS,AUDIT}_20261219.md`、`idea-stage/figures/rre_coarse_translation_flow.png`；代码 `experiments/freereg_swapview/eval_rre_coarse_fine.py`。
- 评审修订：per-variant 异常隔离；补齐同池 d4/struct/plus D5/F1 基线并重建校验（336/336）；56 唯一 ID/13 槽/index/group/src_rank/平移盒断言；固定子集 RTE<5 及RRE<5&RR0 转化统计；RR/bad scene宏平均、连续误差仅 pose_valid；成功判据严格；p 探索性未校正；fine 上限 49 非精确；正常法向/边缘分量仍依赖平移。
- 粗选择（dev56 56 对；RRE 指标）：无新选择器满足严格 RRE-first 判据。最接近 `d4:rot_dist_J`：RRE<5 .500→.607（34/56，vs d4_f1 W11/L5 p=.210，vs d4_d5 W12/L6 p=.238）、RRE mean/median 5.31/4.94 优于 d4_f1 5.78/5.37，但 RRE<10 .911 vs .929（W2/L3，略低1对）；`plus:rot_edge_normal` RRE<5 .571 vs .518（W13/L10 p=.678）但 mean RRE11.41/RRE<10 .875 变差；`plus:rot_normal_term` coarse RR .500/RREmean10.23。全部 p 探索性未校正，不挑最优宣称成功。
- 平移-only fine（旋转固定，proxy full，上限49 eval/start，实际 mean30.7–43.6，RRE maxdiff 9.36e-13）：plus_d5 RR .3214→.4821（W13/L4 p=.049）、bad45→42、RTE .213→.197；plus_f1 .3929→.5000（W10/L4 p=.180）、bad43→41、RTE .198→.182；plus:rot_edge_normal .4821→.5714（W5/L0 p=.0625）、bad42→40；plus_d5/f1 的 coarse RRE<5&RR0 子集 n=14/12 → fine 转化 9/14、8/12（loss 0），RTE .191→.144/.180→.122，RMSE .162→.101/.163→.090；结构/旋转选择器同类子集 3/8–8/18 转化 loss0。全56 fine 对 plus_f1 fine：plus:rot_edge_normal .5714 vs .5000 W10/L6 p=.454，RRE<10 更差。
- named6 sanity（6 对）：plus_d5/f1 coarse/fine RR .125/.125；plus:rot_normal_term .5/.5（RREmean10.57）；plus:rot_edge_normal .375/.375（RREmean6.57）；plus:rot_dist_J 0→.375。0 error。
- 结论：机制方向（低 RRE 粗位姿→固定预算平移精化）获得部分支持（低 RRE RR0 子集无 loss 转化 8-9/12-14），但无严格粗选择器成功/端到端显著收益；按预注册不调参、不挑配置、不替换默认；限制相机链 P0/proxy≠D3/探索性 p。

### 2026-12-19 RRE-only 旋转候选共识选择（第三轮，dev56 探索；thread `01a28d8c...` 修订后）
- 用户澄清：TF-Global 只做粗位姿 RRE，不做平移精化。诊断：plus 26 槽池 oracle min RRE<5=51/56，plus_f1 仅选 29/56；27 个 RRE≥5 对中 22 个池内已有 <5 候选。第二轮 `rot_nn_normal`/`rot_corr_max` 未达判据（RRE<5 26/56、31/56；RRE<10 .786/.821；见 `RRE_SELECTION_RESULTS_20261219.md`）。
- 第三轮方法与产物：`idea-stage/RRE_CONSENSUS_SELECTION_{PLAN,RESULTS,AUDIT}_20261219.md`、`figures/rre_consensus_flow.png`、`experiments/freereg_swapview/eval_rre_cluster_selection.py`；输出 `rre_cluster_selection_ind56_v1.json`。冻结 plus 26 候选旋转两两 SO(3) 角，固定 σ=10° Gaussian 核共识 `S_cons(R_i)=Σ_j exp(-0.5(theta_ij/σ)^2)`，top1；纯旋转/无GT/无训练/无阈值/无平移精化。按上一轮评审：先校验/保存基线 metrics 与 high27 IDs，新方法异常与GT评测隔离，非有限分数不可选并计数，唯一 ID/7×8/13槽/valid_T/index/group/src_rank/基线指标校验。
- 结果（56 对固定分母，0 error）：`rot_cluster10` RRE<5 **35/56 (.625)** vs plus_d5/plus_f1 29/56 (.518)；RRE<10 **54/56 (.964)** vs 52/56 (.929)；RRE mean **4.953°** vs 5.717/5.678，median **4.373°** vs 5.258/5.197；配对 RRE<5 W13/L7 p=.263，RRE<10 W3/L1 p=.625（探索性未校正）。高27（plus_f1 RRE≥5 固定）：**21/27 下降**，13/27 降至<5，26/27 降至<10；pooled mean 8.244→5.991、median 7.742→5.430；scene宏 mean 7.804→5.097、median 7.476→4.511。全部预注册成功判据通过；更强目标（高27≥14/27<5）差1对（13/27）未达。
- 次要指标披露：RR .3393 低于 plus_f1 .3929（W7/L10）、bad48 vs43、RTE mean .220 vs.198；本轮只声称 RRE 改善，不声称 RR/RTE/bad 改善（按架构交后续精位姿）。σ=10 固定不调，dev56 探索非独立确认，p未校正，相机链P0/proxy≠D3不变。

- 最终评审修订（thread `01a28d93-4ba2-75d0-83e2-d0bf93b3ad2a`）：新增 `evaluation_complete` 才能宣告成功；基线/reference 指标完整性/NaN/标志校验+reference pool/index/T/重算校验；high27 锁定断言27且主判据用 scene-macro（pooled仅描述）；保存每对26槽分数/有限性/来源/rank/错误；重复旋转披露（D4 56/56对有重复、unique8-9；Structural 53/56对有重复）；σ=10为固定超参数；输出携带原候选平移但不用于评分；结果 v2 同前，`evaluation_complete=true`，预注册全过，更强目标13/27<5未达；仅声称RRE改善。

### 2026-12-19 D3 缓存输入改造与 dev56 验证（旧全量任务已停）
- 用户要求：停旧口径，改用 TF-Global D3 缓存（structural_cache/src、tgt_conf_adap_v2 的 P/NP/wP）并在 dev56 验证。已终止旧 `tf_candidates_7s_full`/`structural_7s_full`/`structural_scannet551_full`（无 full JSON）。
- 实现：`experiments/freereg_swapview/d3cache_proposal.py`；`run_structural_prior.py --input-mode d3cache`；源/目标提案点云与目标 proxy 使用 D3 缓存（目标缓存一例 -5.6e-7 负权重clamp0）；源 dense proxy 网格用同一 D1-D3 算子按 cache 权重约定 edge/max 归一化。版本 structural_prior_v3_d3cache_20261219；0 error；耗时 mean23.95s vs 旧32.74s（-27%）。
- dev56（`validate_d3cache_dev56_v1.json`，rot_cluster10，固定56）：oracle min RRE mean 3.235→3.024，n<5 51→50，n<10 55→55；选择后 RRE<5 35→36（.625→.643），RRE median 4.373→4.493，但 RRE<10 54→50（.964→.893），RRE mean 4.953→10.189，RTE .220→.229，RR .339→.321，bad48→48。配对 W/L（新vs旧）：RRE<5 6/5，RRE<10 1/5。高27：旧 mean/med5.99/5.43、26/27<10、13/27<5；新 mean/med13.23/5.86、22/27<10、11/27<5（离群 6e2d 6→178.6°, 25d3 4.4→121.5°, 1c7e 4→20；旧结构池低RRE候选在部分pair丢失）。
- 结论：改造可用且更快，但与旧口径开发的共识选择头失配，RRE尾部退化明显；未重启全量，待用户确认接口/方向后再动。产物 `idea-stage/D3CACHE_INPUT_VALIDATION_20261219.md`。


### 2026-12-19 结构场系统拆分：统一 D1–D3 core + 显式 representations（dev56 六组合）

- 评审与修复：Codex thread `01a28e1a-cd68-7ab0-b25d-d3114e231e2d`（初评 8 MAJOR，delta 复核后剩余 6 项分析/QA MAJOR；无 CRITICAL；未要求重跑候选生成）。已修复：真 legacy fixed/d3cache 重放、canonical env 锁 Python3.8.5/NumPy1.23.1/SciPy1.9.1/OpenCV4.3.0、独立 RNG 三流、显式 proposal/proxy contract + 2 个固定 proxy 控制、权重 clamp 记录、QA pass/fail+finite/shape、analyzer 全局 schema/env/high27 27 唯一 ID 门禁、实际候选配额/26 槽 valid_T、选择先于 GT 并保存 26 槽证据+T、GT/指标错误隔离、oracle n_valid 记录、allow_nan=False。
- 实现：`experiments/freereg_swapview/d1d3_core.py`、`structure_representations.py`（`structure_representations_v2`）、`run_structural_prior.py`（`--source-rep/--target-rep/--source-proxy-contract/--rng-mode`）、`validate_representation_equiv.py`、`analyze_representation_matrix.py`；计划/图/结果：`idea-stage/STRUCTURE_REPRESENTATION_SPLIT_{PLAN,RESULTS}_20261219.md`、`figures/structure_rep_split_flow.png`。
- QA：`validate_representation_equivalence_v2.json` passed=true；core vs direct TF exact；dense+raw vs legacy fixed exact；legacy fixed/d3cache pair0 candidate maxT=0；frozen cache vs canonical rebuild `exact_equality=False` 单列披露；6 组合 named6 sanity 全 0 error。
- 正式矩阵 `representation_matrix_dev56_v1.json`：`evaluation_complete=True`, `n_eval_errors=0`, 全 56 对有效，6 组合 contract failures=0；`dense_grid+filled` 1 对合法 underfill（SP 12 槽 4/4/4，pool 25 有效候选，已记录）。
- 结果（dev56）：TF-Global V2 D5 top1 RRE<5 28/56, <10 52, mean5.770, med5.435, RR .321, bad46, RTE .216；`dense_grid+raw` 36/54/4.944/4.430/.357/46/.225；`dense_grid+filled` 38/55/4.804/4.192/.214/49/.220；`point2500+raw` 39/54/7.655/4.187/.375/45/.236；`point2500+filled` 37/52/6.202/4.474/.196/49/.249；fixed-proxy 两控制 RRE<5/<10 逐对与主组完全一致（0/0 ties56），证明 proxy 缩放非主因；oracle n<5 47/52/49/52，mean min RRE 3.329/3.014/3.192/2.870。历史 legacy v2/v3 端点与 canonical 新路径分列，不混淆。
- 结论：统一拆分可用；canonical filled target oracle 覆盖更好但 consensus RR/bad 明显退化；`point2500+raw` RRE<5/RR/bad 最好但 RRE mean 尾部大；`dense_grid+raw` 综合平衡。dev56 探索、非独立确认、无全量；不放宽限制。


### 2026-12-20 全量 7Scenes/ScanNet：3 个 representation 组合 vs TF-Global V2（完成）

- 选择组合：dense_grid+raw、dense_grid+filled、point2500+raw；7Scenes 2629 对、ScanNet 551 对全 manifest；7S D4 full 2629/2629, 0 error；SP full 6 files 各 0 error/0 contract failure；underfills 合法记录（7S 13/33/20, SN 5/5/1，最小槽10/11/12）。全量 evaluator `eval_full_representation_compare.py` 两数据集 `evaluation_complete=True`, `n_eval_errors=0`, baseline protocol passed 2629/2629 & 551/551。
- 7Scenes（scene macro, 固定2629分母）：TF V2 RRE<5/10 .4935/.8619, mean/med8.279/5.388, RR .3286, bad2112, RTE .240/.193；dense+raw .5977/.8928, 10.624/4.585, RR .2849, bad2162, RTE .284/.199；dense+filled .5830/.9039, 10.201/4.583, RR .2667, bad2184, RTE .271/.195；point+raw .6060/.8945, 11.128/4.544, RR .2844, bad2178, RTE .278/.190。逐对 vs V2 RRE<5 W/L 508/287,487/316,525/311；RRE<10 185/106,191/120,185/103；RR 292/413,265/465,277/422（均负）。
- ScanNet（固定551分母）：TF V2 RRE<5/10 .7843/.9527, mean/med4.959/3.051, RR .6191, bad319, RTE .168/.127；dense+raw .8049/.9407,8.131/3.113, RR .4471, bad369, RTE .259/.148；dense+filled .8038/.9504,6.806/3.016,RR .4240,bad374,RTE .239/.153；point+raw .8009/.9448,8.469/3.258,RR .4458,bad365,RTE .251/.150。vs V2 RR W/L 44/126,33/141,45/127；RRE<10 11/19,10/12,13/19。
- 结论：全量不支持替换 TF-Global V2；7S 仅 RRE<5/<10/median改善但 RRE mean/RR/bad/RTE 退化；ScanNet RR/bad/RTE/RRE<10 全面退化；dev56 dense+filled 优势未泛化。停止将此作为默认替代；不是调参轮。文档 `FULL_REP_COMPARE_RESULTS_20261220.md`；产物 `full_eval_{7s,scannet}_rep3_vs_tfglobal.json`。


### 2026-12-20 粗位姿候选契约重构 Anchor-D5（全量完成）

- 问题：`rot_cluster10` rotation-only 槽位共识在全量损伤 RR/RTE/bad；改为冻结 TF-Global V2 默认 top1 锚点 + SP 13 槽候选 bank，逐候选使用 TF-Global D5 composite（point_cache_2500 + filled_target_field；obj_sel n_eval400 w_exp2 w_floor0 + 0.05*obj_search n_eval350 w_exp1 w_floor.3；sg.15 st.40）独立重打分 argmax，锚点优先 tie，无阈值/无GT/无训练/无额外精化。
- 实现/计划/图/结果：`experiments/freereg_swapview/anchor_d5_selector.py`, `eval_full_anchor_d5.py`; `idea-stage/ANCHOR_D5_COARSE_CONTRACT_{PLAN,RESULTS}_20261220.md`; `idea-stage/figures/anchor_d5_flow.png`。
- 主配置 `Anchor-D5 dense_grid+raw` 全量：7S RR .3330/RRE 7.743(med5.336)/RTE .2338/RTEmed.1917/bad2107/lt5 1497/lt10 2333 vs TF V2 .3286/8.279(5.388)/.2402/.1927/2112/1475/2311；SN .6259/4.609(3.018)/.1632/.1250/314/432/528 vs .6191/4.959(3.051)/.1679/.1268/319/427/524。两数据集 `evaluation_complete=True`,0 eval error, protocol passed, 0 contract failure。7S anchor2585/SP44（underfill13），SN anchor543/SP8（underfill5）。
- 其余 representation 主配置全指标不弱于基线：7S dense_filled RR.3312/RRE7.784/RTE.2337/bad2103；7S point_raw .3324/7.806/.2341/2101；SN dense_filled .6206/4.703/.1676/319；SN point_raw .6209/4.700/.1676/318。
- 消融：SP-only 7S RR.2681/RRE15.916/RTE.3443/bad2211，SN .4066/11.255/.2836/395（失败，证明锚点必要）；Anchor+D4+SP 7S RR.3404/RRE7.761/RTE.2316/bad2062/lt5 1580/lt10 2334，SN .6302/4.495/.1567/314/lt5 452/lt10 529（进一步改善）。
- 披露：锚点为冻结 archive 默认分支输出非 GT；同环境 py3.8 D4 top1 7S RR .3211<.3286 环境差；SP 选中比例低；dev56 子集非独立；计时仅选择评分非端到端 FPS；未调参、不删对。

- 评审修复（Codex gpt-6-luna max，thread 01a29158-630e-76b0-8d6d-bc65a485abdb，ACCEPT WITH FIXES）：非有限候选分数改为 pair fail、selector 内严格 SE(3)、valid_metric 失败入 eval_errors、独立 acceptance_pass/acceptance_failed_checks、实现 --anchor-only（7S/SN/dev56 identity True 且指标=baseline）、anchor meta 校验与 sha256 指纹、MIN_SP_SLOTS=10 contract、D5 parity 56对 max diff 1.39e-17、原子写；最终 v2 代码重跑全部正式 run，数字不变，`anchor_d5_full_checks.json` 14 runs。评审记录 `idea-stage/ANCHOR_D5_REVIEW_20261220.md`。

- 最终复评：用户重新登录后 `gpt-6-astra` max 可用，thread `01a29168-323b-7ab1-a799-ca493cecb1f8`，verdict **ACCEPT**：无关键 bug、满足无训练/GT隔离/连续评分+argmax、未收窄问题；强调锚点仅保证 D5 分数不下降、须保留 reranker/低SP切换/环境差/计时披露。


### 2026-12-20 P0 接口契约审计 + D1-A/D1-D + S2 研究设计（无新方法实验）

- P0 审计（v2）：`p0_camera_contract_audit.py` → `p0_camera_contract_audit_v2_20261220.json`；7S color 503/507=99.21% 深度网格重采样更近（MAE 24.71→14.93；4例外 heads/seq-01）；K585 64/64 优于 K525（1.61cm vs4.71cm，内部一致性）；DA3 全唯一图 7S507/SN251：ratio .9838/1.0079，同GT-z空间同L2尺度拟合 z 假设更小 medabs 91.1%/93.6%、RMSE 97.2%/93.6%；DA3 米制 z-depth，focal/300 与官方一致，本地DA3METRIC-LARGE output_dim=1无confidence；P0 状态=**接口契约统一+样本支持，上游生成/采样链与物理标定未完全确证**；详见 `P0_CAMERA_DEPTH_EVIDENCE_CONTRACT_20261220.md`。
- 方向一设计（v2）：`D1A_D1D_FROZEN_BANK_DESIGN_20261220.md`：D1-A 只选原冻结bank位姿、不硬筛选；ΔRR≥0/ΔRTE≤0/ΔRRE<0；有效pose保护；原位姿联合证据主线，profile/marginalized 仅独立消融且需共同平移先验/输出边界；D1-D 独立proposal覆盖，预算/槽替换/未保留假设计费/2×2交叉归因待冻结；先实现+PNG+评审再验证。
- 方向二设计（v2）：`S2_RESEARCH_DESIGN_20261220.md`：S2-Cross 事件语义/未匹配归一化/反退化；S2-C 连续分布（含非学习MMD-Reg独立候选）；S2-A 条件性（变量/刚体耦合/规范/消元/同观测无图对照）；S2-D 规范可辨识/δ基底/gauge/联合秩；S2-U 多峰用连续MAP/argmax不软平均SE3；全流程 threshold-free 落实与统一验收（ΔRR≥0/ΔRTE≤0/ΔRRE<0、有效pose保护、共同valid敏感性）。
- 评审：Codex gpt-6-astra max thread `01a291c2-dd5a-75f3-be0c-9d271a72f677` 初评 ACCEPT WITH FIXES；文档 v2 已逐项修复，同一 thread delta 复核最终 **ACCEPT**（关闭方向设计评审，不放行实验；见 `P0_D1_S2_REVIEW_20261220.md`）。本轮未实现/未跑实验。

### 2026-12-20 D1-A 旋转敏感连续证据（Anchor-D5 冻结 bank，全量完成）

- 动机/公式：Anchor-D5 只切 44/2629 且 D5 对旋转区分弱；在冻结 anchor+SP13 bank 上，候选内 `z_D5+0.1 z_rot`，`E_rot` 为源/目标 structural_cache 法向（单位化、seed0 子样300/wP归一化）的 κ={5,10,25,50} 等权多尺度取向核 `exp(-κ(1-((R n_s)·n_t)^2))`，argmax anchor-first tie，输出原始候选 T；无 GT/训练/阈值分类/精修；常数冻结。
- 代码/计划/图/结果：`experiments/freereg_swapview/{d1a_rotation_selector,eval_full_d1a_rotation,analyze_d1a_rotation_results}.py`；`idea-stage/D1A_ROTATION_EXPERIMENT_PLAN_20261220.md`、`figures/d1a_rotation_flow.png`、`D1A_ROTATION_EXPERIMENT_RESULTS_20261220.md`。
- Smoke dev56：首轮发现正常缓存含 signed 微小权重（-1.8e-6）被过严拒绝，修为 signed 非零和契约；重跑 `evaluation_complete=True`,0 errors,0 contract failures，T0 与旧 Anchor-D5 dev56 逐对全等（56/56 selected index、指标完全相等）；smoke acceptance 仅 vs_t0 RTEmean +.0008 未过（不作正式结论）。
- 正式全量（固定分母2629/551，evaluation_complete=True,0 eval errors,0 contract failures,baseline protocol passed,全 checks True）：7S underfill13, anchor2529/SP100, switch62；7S TF V2 RR .3286/RRE8.279(med5.388)/RTE.2402/bad2112/lt5 1475/lt10 2311；T0 .3330/7.743(5.336)/.2338/2107/1497/2333；D1-A .3366/7.679(5.308)/.2328/2095/1520/2339（ΔT0 RR+.00365,RRE−.0639/−.0282,RTE−.00094/−.00158,bad−12）。SN TF V2 .6191/4.959(3.051)/.1679/319/427/524；T0 .6259/4.609(3.018)/.1632/314/432/528；D1-A .6259/4.6045(3.0153)/.1631/314/432/528（ΔT0 RR0,RRE−.00467/−.00268,RTE−.000157/−.000159,bad0）；SN switch2。
- 排序（选择阶段同口径）：D1-A > Anchor-D5 T0 > TF V2 baseline；Anchor+D4+SP 扩展另档更强 RR/bad/RTE 但 bank 不同未合评；SP-only 退化。
- 披露：探索性选参偏差；增量小（SN仅2 switch，7S 62 switch/51 RRE better/11 worse）；7S最坏 scene redkitchen ΔRRE+.0446/ΔRTE+.00316；计时仅选择评分非端到端 FPS（v2 最终 7S wall37.37s/mean.157s；SN7.82s/.157s，12jobs）；无训练/RoMa/FreeReg/GT推理/阈值；Codex 评审首轮 REJECT→修复后 delta ACCEPT WITH FIXES→剩余项修复并封版（thread `01a2923c-08f9-7ee1-a806-0fd427ce7a92`，记录 `D1A_ROTATION_REVIEW_20261220.md`）。

#### 2026-12-20 D1-A v2 加固复跑 + 独立 val322 确认（全完成）
- 归档/修复：探索 450 组合全量结果 `output/freereg_swapview/d1a_rotation_exploration/all_rule_search_results.json`（bad_pose 定义已修正为 RRE>=5/RTE>=.1）；evaluator 分离 metric_checks_pass/acceptance_pass，D5 T0 独立于 D1A 分支，SP 契约失败 invalid+固定分母，空/全失败安全，固定 dense_grid+raw、approved input sha256、历史 T0 candidate_scores/top1/T/metric 0 mismatch、bank 成员检查、valid loss/共同有效敏感性、signed-weight near-cancel guard；单元测试 `d1a_rotation_correctness_tests.json` 全通过（含 tamper/分支隔离/坏契约/val hash 检查）。
- v2 最终全量复跑（数值与探索一致）：7S/SN `evaluation_complete=True`,0 eval/contract/D1A failures,baseline protocol passed,historical T0/bank/common-valid passed,acceptance_pass=True；`d1a_rotation_joint_acceptance.json` joint_acceptance_pass=True（同一 selector_contract/code_fingerprints/versions/env 且匹配当前文件 hash）。
- 独立 val 确认（`7scenes_val_subset300_overlap50` 322 对，与规则搜索/test 零交集；`val_confirm_d1a_rotation.json`，单次预声明评测通过）：新 TF V2 anchor RR .3553/RRE7.538(4.536)/RTE.2267/bad271；T0 .3572/6.666(4.524)/.2145/268；D1-A .3622/6.618(4.440)/.2133/266（ΔT0 ΔRR+.00505,ΔRRE−.0477/−.0840,ΔRTE−.00114/−.00060,bad−2；Δbaseline ΔRR+.00693,ΔRRE−.9201/−.0959,ΔRTE−.01336/−.00212,bad−5）；anchor310/SP12 vs T0 anchor317/SP5，switches9（RRE 7 better/2 worse, RR 2/0）；underfill2，候选12–13；最坏 scene redkitchen RRE+.0146/RTE+.00040；选择评分 wall4.51s/mean.154s；缓存490文件sha256锁定（canonical builder 与历史 archive wP差异披露），val非整套上游从未见；7S/SN全量仍探索性，仅称7S val单次确认通过。

### 2026-12-20 D1-D 固定预算多通道 proposal 融合 + 连续多证据验证（7Scenes full 2629 完成）

- 动机/两个独立瓶颈：用户要求 7S RR≥FreeReg raw .3978447 且其他指标不降低；D1-A 旧 anchor+SP bank 仅 RR .3366；旧 bank oracle RR1 macro .5662 说明 proposal 覆盖不足，同时 D5/D1-A 误选说明连续验证排序不足。D1-D 独立融合固定预算 bank 与 training-free/GT-free/no-threshold 连续多证据验证头。
- 方案/图/代码/评审：`idea-stage/D1D_FIXEDBUDGET_MULTIEVIDENCE_PLAN_20261220.md`、`idea-stage/figures/d1d_fixedbudget_multievidence_flow.png`、`experiments/freereg_d1d/{d1d_multievidence_selector,eval_full_d1d,analyze_d1d_proposal_coverage,test_d1d_contract}.py`、`idea-stage/D1D_REVIEW_20261220.md`；Codex gpt-6-astra max thread `01a29339-389e-7da1-9c18-aa4166bd8a67` 两轮 ACCEPT WITH FIXES（首轮8项+复审3 minor全修，无 CRITICAL/MAJOR launch blocker 后启动正式 run）。
- 方法 v2：bank=anchor + rank 交错流 D4/SP 前 13 个数值唯一 proposal（atol=1e-9,rtol=0；7S 全 14 候选；无重复 7 D4+6 SP，实际 2626 对 7+6、1 对 6+7、2 对 8+5；全部生成 23–26 proposal 计成本；仅留 13+anchor）；五通道 `E_D5` + `E_normal_dot`/`E_edge_cd`(dense_source_grid+raw_target_field) + `E_rot` + `E_nn_abs`，bank 内 zscore，冻结权重 `3,4,2,2,1`，argmax anchor-first tie，输出原 T；无训练/GT/阈值分类/精修/RoMa/FreeReg。
- 正式结果（`output/freereg_swapview/full_eval_d1d_7s.json`；evaluation_complete=True, n_eval_errors=0, n_contract_failures=0, n_d1d_selection_failures=0, baseline protocol 2629/2629 passed, historical D5-all27/D1A old-bank parity passed, bank membership passed, raw/D1A reference 七个验收指标重算与 archived 一致（valid-pair 数单独检查 2629/2629）, common-valid passed, acceptance_pass=True, failed_checks=[]）：
  - 2×2 表：`old_d5` RR .332954/RRE7.7432/RTE.23377/bad_rate.82607/bad_total2107；`old_d1a` .336605/7.6793/.23283/.82318/2095；`old_multiev` .411613/7.5995/.21530/.76876/1939；`new_d5` .339389/7.8362/.23260/.81602/2063；`new_d1a` .350302/7.3238/.22422/.80595/2041；**`new_multiev` RR .464192，RRE6.3995/4.4861，RTE.19097/.15522，bad_rate.73010，bad_total1832**；`all27_d5` .340363/7.7606/.23161/.81561/2062。FreeReg raw reference .397845/10.6598(7.1147)/.28446(.19920)/.77219/1839；D1-A reference .336605/7.6793(5.3082)/.23283(.19009)/.82318/2095。
  - 增量：main vs raw RR +.066347、RRE mean/med −4.2603/−2.6286、RTE −.09350/−.04398、bad_rate −.04210、bad_total −7；vs D1-A RR +.127587、RRE −1.2798/−.8220、RTE −.04186/−.03486、bad −.09308/−263；vs TF V2 RR +.135566。逐 pair vs old_d5 RR 498/82/2049；vs new_d5 463/79/2087。选择源 anchor496/D4 1305/SP 828；new_d5→main 2002 切换。
  - Proposal coverage（evaluator=独立 `d1d_proposal_coverage_7s.json`）：old→new oracle RR1 macro .566220→.644248 (pooled .649677→.715481, count1708→1881, +173; gain184/loss11)；RRE<5 .771469→.869769 (2192→2366; 203/29)；RTE<.1 .456106→.543210 (1277→1463; 284/98)；same-candidate both5 .385846→.465974 (1142→1352; 269/59)；raw-success covered .282732→.311505 (967→1043; 81/5)，uncovered340→264。`proposal_contribution_pass=True`, `selector_contribution_pass=True`。
  - 成本：48-job wall343.89s（parallel7.645 pair/s full attribution workload）；worker latency mean6.03s/median5.88s（48并发；derived0.166/s非serial）；full-pool mean5.124s（fixedfield build3.174+fullscore1.049+rot.775+D5.083+NN.010）；retained-bank main verifier replay mean4.095s（fixedfield3.616+rot.413+D5.054+NN.012；8-pair,8-worker smoke .9288s/pair，与正式48-worker条件不同不作匹配比较）；归档生成成本 D4 time_s mean12.46s/sum32763.6s/top wall53.68s，SP row sec mean60.85s/sum159974.6s/jobs16（未重计时）；明确非端到端 FPS，端到端主导为对记录计时的解释；归档 D1-A selection .1573s/pair 为12-worker条件，不作匹配速度比较。
  - 总档案排序（7S full 同协议粗位姿选择）：① D1-D new_bank×multiev .4642/6.3995/.1910/.7301/1832；② old_bank×multiev .4116/7.5995/.2153/.7688/1939；③ D1-A .3366/7.6793/.2328/.8232/2095；④ old_d5 .3330/7.7432/.2338/.8261/2107；⑤ TF V2 .3286/8.2793/.2402/.8280/2112。ablation new_d5 .3394/new_d1a .3503/all27_d5 .3404。
- 披露：v2 权重/通道/槽规则由此前 7S full 探索性诊断/网格搜索选定（含 bad_total≤1839 搜索约束），正式全量为冻结后复跑而非无偏独立确认；未做 val/ScanNet 泛化确认（后续如宣称泛化需预声明一次性独立确认）；fire scene RRE mean11.78°、heads/stairs RR .27/.22 等尾部仍弱；主 vs new_d5 有 79 RR loss/155 RRE<5 loss；全部指标改善不表示逐 pair 单调；无训练/GT进选择/阈值分类/精修/RoMa/FreeReg；P0 上游限制沿用。详见 `idea-stage/D1D_RESULTS_20261220.md`。

#### 2026-12-20 D1-D 默认配置 + ScanNet full 551 + 7S/ScanNet 对比表（完成）
- 默认配置：`config/d1d_default.yaml` + `experiments/freereg_d1d/DEFAULT_CONFIG.md`；方法版本保持 `d1d_fixedbudget_multievidence_v2_20261220`，7S/ScanNet 共用冻结权重/槽规则/五通道，无 ScanNet 调参。
- 计划/图/评审/代码：`idea-stage/D1D_DEFAULT_SCANNET_PLAN_20261220.md`、`figures/d1d_default_scannet_flow.png`、`experiments/freereg_d1d/eval_full_d1d_scannet.py`（仅注册批准的 `scannet_full` 7个 sha256；对缺顶层 `n` 的冻结 ScanNet D4 JSON 只在内存补 `n=len(rows)=551`，保留 rows/hash/duplicate/manifest/candidate 检查；原 `eval_full_d1d.py`/selector 字节未变，7S 归档 code fingerprint 仍匹配）。Codex gpt-6-astra max thread `01a29373-4473-7913-988c-25a82f0ad8c9` 首轮 ACCEPT WITH FIXES（1 MAJOR wrapper D4 n + 2 MINOR YAML D4 映射/exit-3 文档，全修）；单元测试 14/14 通过；4-pair ScanNet smoke 通过；`D1D_REVIEW_20261220.md` 记录。
- ScanNet 正式全量（`output/freereg_swapview/full_eval_d1d_scannet.json`；evaluation_complete=True, 0 eval/contract/selection failures, baseline protocol 551/551 passed, historical D5-all27 & D1-A old-bank parity passed, bank membership 0 mismatch, raw/D1-A reference 七个验收指标重算=archived, common-valid 对 raw全通过、对 D1-A 仅 RRE mean 失败；**acceptance_pass=False**，failed_checks=`['vs_d1a_reference.RRE_mean_nonweaker','selector_contribution_check_not_passed']`；proposal_contribution_pass=True, selector_contribution_pass=False；保留全部失败判据、不调参不删pair）：
  - baselines：FreeReg raw .524640/6.5937(4.3784)/.23732(.17250)/bad .63899/357 (IR .28335/FMR .86809)；FreeReg DA3 .621788/4.8549(3.4708)/.18150(.13338)/.57244/330 (IR .53223/FMR .96223)；TF V2 .619132/4.9590(3.0513)/.16788(.12680)/.55489/319；D1-A .625884/4.6045(3.0153)/.16309(.12484)/.54667/314。
  - 2×2/ablation：old_d5 .625884/4.6092/.16325/.54667/314；old_d1a .625884/4.6045/.16309/.54667/314；old_multiev .656497/6.2893/.17918/.51054/291；new_d5 .630240/4.4945/.15669/.55074/314；new_d1a .643908/4.2838/.15318/.52765/301；**new_multiev .707939/4.6781(2.5792)/.14223(.10472)/.44717/253**；all27_d5 .630240/4.4945/.15669/.55074/314。
  - 相对 FreeReg raw/FreeReg DA3 位姿指标全改善；相对 D1-A 仅 RRE mean 4.6781 vs4.6045 (+0.0736°) 略差其余全优（RR+.082055, RREmed−.4362, RTE−.02086/−.02012, bad−.09951/−61），导致严格 acceptance 失败；new_multiev vs new_d5 同仅 RRE mean 4.6781 vs4.4945 差导致 selector flag false。
  - ScanNet proposal coverage：old→new oracle RR1 .734022→.828979 (count414→467,+53; gain58/loss5), RRE<5 .949261→.956608, RTE<.1 .637486→.775599, both5 .610053→.761506, raw-success covered251→269 (uncovered40→22; gain21/loss3)；proposal_contribution_pass=True。选择源 anchor129/D4 349/SP73；bank全14；dup2（1对）；generated25-26；switch380。
  - 成本：48job wall84.12s（parallel wall6.551 pair/s full attribution workload；worker latency mean6.79s非serial）；full-pool mean5.736s；retained verifier replay mean4.502s；归档 D4 mean13.48s/sum7426.4s/top wall239.13s、SP row sec mean78.93s/sum43490.1s/jobs16（未重计时，非端到端FPS）。
- 对比表：`idea-stage/D1D_VS_FREEREG_COMPARISON_20261220.md`（7S/ScanNet 主表 FreeReg raw/FreeReg DA3/D1-D default + TF V2/D1-A context；IR/FMR pose-only N/A，FreeReg raw/DA3实际指标；FPS逐项注明条件：D1-D 7.645/6.551 pair/s 48job selection-stage wall非端到端、TF V2 time_ours 0.0610/0.0560 pair/s、D1-A selection wall70.35/70.42 pair/s12jobs、FreeReg raw/DA3 N/A）。摘要 `output/freereg_swapview/d1d_scannet_summary_20261220.json`；结果与诚实披露详见 `idea-stage/D1D_RESULTS_20261220.md` §6b。



#### 2026-12-20 StructBank-MEV 架构瓶颈诊断（离线 GT 归因，不改默认配置；完成）
- 研究动机：诊断当前默认 StructBank-MEV 应优化哪一部分，并解释 7S 输 DA3 / ScanNet 赢 DA3。
- 产物：`STRUCTBANK_DIAGNOSIS_PLAN_20261220.md`（§6 结果后修订）、`figures/structbank_diagnosis_flow.png`、`experiments/freereg_d1d/diag_structbank_bottleneck.py`、`output/freereg_swapview/structbank_bottleneck_diagnosis_20261220.{json,log}`、`idea-stage/STRUCTBANK_DIAGNOSIS_RESULTS_20261220.md`。Codex thread `01a2939f-cce7-7fe2-b67a-83362200a550` 两轮均为 ACCEPT WITH FIXES，无 CRITICAL/推翻数字 MAJOR；修正结论边界 + 覆盖元数据/实测残差 + plan/flowchart 时间记录后完成。
- 结果（scene-macro）：7S selected .4642 / oracle_new .6442 / all27 .6580 / DA3 .5166；partition selection .1801(501) vs retention .0138(25) vs generation .3420(723)（generation 最大）；DA3 deficit selection_miss .0936 + outside_bank .1200 (full_pool_covers .0050 / outside_full_pool .1150) − own_wins .1612 = +.0524。SN selected .7079 / oracle_new .8290 / all27 .8505 / DA3 .6218；partition selection .1210(70) vs retention .0216(11) vs generation .1495(73)；DA3 deficit .0543 + .0541 (.0071/.0470) − .1946 = −.0862。
- 误差/通道：miss 中 RTE≥.1 94.0%/92.9%，RRE≥5 40.3%/17.1%，low-RRE/high-RTE 55.5%/75.7%；RMSE² rot/trans/cross 7S .0740/.0607/−.0906、SN .2214/.1267/−.2405（旋转均值更高、cross 强抵消，不能预测只改善平移）。normal_dot 最强单通道 RR .4605/.7031（combined .4642/.7079）AUC .838/.884、LOO −8.09/−5.43pp；组合相对 only_normal 保 RRE/RTE，但五通道非各自必要（SN loo_nn .7136>.7079 且 RRE/RTE/bad 均略优；7S loo_nn RR+.76pp 但 RRE/RTE 变差）；7S witness 加权负贡献 D5 pooled −2.148 / macro −1.515 最大（不证明权重过大；删 D5 修复184/破坏149/恶化 RRE/RTE）。miss 宏平均覆盖 7S 7/7 scenes 501；SN 25/31 scenes 70；sum max abs err 3.55e-15/2.66e-15。
- 成本（非端到端 FPS）：7S retained 4.095s：d5 1.33%/rot 10.08%/fixedfield 88.29%(build_rep 3.174s,77.49%)/nn .30%，full-pool 5.124s；SN 4.502s：1.45%/10.44%/87.42%(3.372s,74.91%)/.68%，full-pool 5.736s；normal_dot/edge 共享 objective 不可分解，归档 D4/SP 未重计时。
- 结论：建议研究顺序先验证/选择头组合校准（不是数据证明最大瓶颈，生成覆盖 34.20/14.95pp 更大且独立）；不要扩 bank slot/调权重/阈值/删通道；无任何默认配置/推理修改。


#### 2026-12-20 实例场 Pilot 1（② 有向遮挡所有权）——机制 NO-GO，默认不改
- 研究动机：用户“结构场不适用纹理多/实例多场景→实例场互补”的首个可证伪机制；固定 7S dev56 + SN RULE PICF-P1-20261220 16 distinct scenes（72 对）；GT 仅离线。
- 代码/图/文档：`experiments/freereg_instancefield/`（prepare_pilot_pairs,sam3_instance_field,instance_field_probe,texture_premise_diag,test_instance_field_units）；`idea-stage/figures/instance_field_pilot_flow.png`；`idea-stage/INSTANCE_FIELD_PILOT_RESULTS_20261220.md`；结果 `output/freereg_instancefield/{pilot_results.json,pilot_results.log,texture_premise_diag.json,sam3_fields.log}`。
- 评审：plan/code thread `01a293ce-8c54-7060-b9c0-f6ea5f20e73b` ACCEPT WITH FIXES（7 MAJOR 全修后才跑：GT c2i方向、cache key collision、free_safe sign、per-dataset scene-macro/RRE/RTE/bad/bootstrap、raw SAM3 forward_grounding、same-query signed boundary/zero evidence/controls/support fixed denom/free synth cases、sampling 修订、within-scene texture）；novelty thread `01a293d5-ba28-7a23-a411-96fabce06191` PROCEED WITH CAUTION（对标 Rotter2022/Calib-Anything/EdgeCalib/PHOSA/P2ORM/SAM-6D/FoundationPose/FreeZe/DepthCov 等，新增13篇对标笔记）；unit tests 5/5 pass。
- 结果：7S combined RR .5000 AUC .8685 vs occ_dir RR .2857 RRE 23.565/12.558 RTE .4009/.2812 bad .8393/47 AUC .5669 rep/reg 1/13 ΔRR −.2143 CI[−.304,−.125]；SN combined RR .5625 AUC .8972 vs occ_dir .3750 AUC .4063 rep/reg 0/3 ΔRR −.1875 CI[−.375,0]。GT obs near/far: 7S occ_dir .00088/.732,.00135/.857 不优于 undir .00108/.768,.00159/.839 / DA3-only .00089/.643,.00127/.732 / shuffled .00102/.625,.00152/.732；SN 同。surface GT frac1.0 但 candidate AUC 7S .5263/SN .7518。conditional residual AUC .4966/.4962 (7S), .3787/.3804 (SN)；combined+occ_dir RR .4821 7S/.5625 SN。
- 纹理前提 full 2629/551：7S grad_mean global AUC .4158, quintile RR .617→.410, failure .209→.322，但 within-scene Spearman −.030/AUC .479，partial overlap −.145；SN AUC .502。→ 场景内不支持“纹理多致结构场失效”；实例多未有效度量（raw query 恒4000非实例数）。
- 结论：② 机制 NO-GO；纹理动机证据不足；默认冻结不变；剩余方向⑥实例相关深度误差/④布局复合势/①分区扩散/PCM native semantic_seg 待后续 review/refine 决定，不宣称首次。


#### 2026-12-20 实例场 Pilot 1 后续：review 修控制 bug、② ABANDON、整体 PROCEED WITH CAUTION（⑥优先，未运行）
- research-review thread `01a293e5-0c34-74b0-b789-9d1e176002c6`：② ABANDON；整体实例场 PROCEED WITH CAUTION；优先⑥→④→①；native semantic_seg/PCM 工具审计。
- 修复 `CONTROL_SPECS` kind bug（near/far 旋转误当 ±3m/±15m 平移）→ near_rot/near_tr/far_rot/far_tr + 单测；重跑 probe 72 对 184.8s。候选级结果不变：7S combined RR .5000/AUC .8685 vs occ_dir .2857/.5669 rep/reg 1/13；SN .5625/.8972 vs .3750/.4063 0/3。修正 observability：7S occ_dir near/far +.00012/.625、+.00101/.804 不优 undir/spatial/shuffled；SN +.00145/.812、+.00223/.938 vs DA3-only +.00185/.688、+.00282/1.0。GT-depth 干预不救。AUC 分母 7S 37/56、SN 11/16（12 oracle 1 NA；总16另4全负）；surface/free_safe 分母含 front(T) 已披露，free_safe 空支持0不作正向证据。纹理 standard partial Spearman scene+overlap：7S grad −.008、SN +.045；动机改写为未支持普遍纹理因果。
- ⑥ 前置：逐 query soft membership 缓存/计票测试；DA3-vs-GT log-depth error 相关性离线前提；ρ∈{0,1/2}固定方差仅变相关；Δℓcorr；对角/偏置/空间/几何/行置换对照；缺失观测数学处理硬性 NO-GO 前置。文档：`INSTANCE_FIELD_PILOT_RESULTS_20261220.md` §5、`INSTANCE_FIELD_NEXT_PROPOSAL_20261220.md`、`refine-logs/{FINAL_PROPOSAL,EXPERIMENT_PLAN}.md` 追加。


#### 2026-12-21 实例场方向修订（⑥ 被用户否决；IABEF 提案，未实现/未运行）
- 用户反馈：⑥ ICEF 太麻烦、动机奇怪；要求重新思考动机、修改实例场方向。本轮不改默认、不实现新代码、不跑新实验。
- 新方向：**IABEF 实例面积平衡证据场**（`idea-stage/INSTANCE_FIELD_DIRECTION_REVISION_20261221.md`；contract 已更新）：结构评分按可见样本累积，面积与判别力未必一致；冻结 SAM3 raw soft mask/confidence 按 `A_k` 归一得 `b=max_k c_k m_k/(A_k+ε)`，`b̃=(b+δ)/(mean_valid(b)+δ)`，`w_inst=0.5*b̃+0.5`；只改源权重 `w_t_new=q_t·B[M·w_inst]`，原 `dot_t`/除法稳定项/空支持返回不变；`w_inst≡1` 必须精确复现冻结 `normal_dot`；先看无面积 objectness，再看面积版；固定 72 对/冻结 bank/同冻结组合权重、主终点 scene-macro selected RR；对照含均匀/无面积/空间移位/几何伪分区/固定源分母/重复碎片/空支持删点；含 SAM3 完整流程 FPS。
- 评审：Codex CLI fallback（MCP 当前不可用，proxy 修复网络）gpt-6-astra max session `01a29659-f4ad-78a3-afaa-34075c2180d0`，**ACCEPT WITH FIXES**（先导方向；不是贡献成立）；CRITICAL-1 归一化/小 mask 安全、CRITICAL-2 均匀权数学契约、MAJOR-1 隐藏支持、MAJOR-2 lock/重复碎片/一物体一票、MAJOR-3 证伪范围/CI/FPS 均已在修订文档 §8 落实。Brainstorm output `output/instance_field_rethink/brainstorm_codex.md`（面积平衡①排第一）。
- 状态：提案/未验证；未写 IABEF 代码、无新结果；`config/d1d_default.yaml` / StructBank-MEV 未改。


#### 2026-12-21 IABEF 实例面积平衡证据场最小 pilot（已执行；NO-GO；默认未改）
- 研究动机：结构评分按可见样本累积证据，区域面积与位姿判别力未必一致；检验源侧实例面积再权能否在冻结几何与选择流程下，提供超过对象性权及空间伪权重的稳定增量。
- 代码/文档：`experiments/freereg_instancefield/{sam3_area_weight,iabef_probe,test_iabef_units,test_sam3_area_units,test_iabef_mask_stress_units}.py`；`idea-stage/INSTANCE_FIELD_DIRECTION_REVISION_20261221.md`、`INSTANCE_FIELD_IABEF_RESULTS_20261221.md`；流程图 `idea-stage/figures/instance_measure_field_flow.png`；结果 `output/freereg_instancefield/{iabef_results.json,iabef_results.log,iabef_mask_stress_units.json,area_fields/,area_extract_v2.log}`。
- Code review：round1 `01a2966b-d8ee-7a41-aea6-06f4fbb7abf2` REJECT（坐标错位/有限性/空支持/面积公式/推理状态/网格伪分区/删除诊断/主终点CI/计时）；round2 `01a29677-5c1e-74f2-88ed-e61f86b1b4a5` ACCEPT WITH FIXES；第二轮全部修复：全图插值精确网格采样、inference_mode、A+eps、uniform 分数+选择精确复现、归档有限/重建断言、invalid pose 处理、4000 query 面积/置信度匹配 pseudo 分区（valid 面积误差中位1.5%、覆盖99.9%）、缩放/平移/嵌套/近零软 mask 压力、动态/固定分母删点压力、读端缓存校验、字段加载计时。
- 执行：SAM3 v2 提取 63 帧 52.4s（0.68s/frame，load 7.94s）；probe 72 对 157.43s（build 61.54s/eval 54.86s/controls 36.17s/field_load 0.16s）；未优化端到端粗估 ~0.41 pair/s（不含 controls）/~0.34 pair/s（含 controls+stress），非默认 FPS。
- 结果：7S primary combined_replace_normal_dot_area RR .5000 RRE 5.267/4.549 RTE .1790/.1569 bad .7143/40 AUC .8792 vs uniform .5000/5.232/4.694/.1735/.1420/.7143/40/.8685（ΔRR 0 CI[−.0536,+.0536]，rep/reg 1/1）vs spatial .5000/5.092/4.550/.1681/.1371/.6786/38/.8761（ΔRR 0，rep/reg 1/1）；SN primary .6875 RRE 3.012/3.012 RTE .1083/.1083 bad .4375/7 AUC .8568 vs uniform .5625/10.591/10.591/.2131/.2131/.5000/8/.8972（ΔRR +.125 CI[0,+.3125]，rep/reg 2/0）vs spatial .6875/10.345/10.345/.2034/.2034/.3750/6/.9308（ΔRR 0，rep/reg 1/1）。fixed-denom RR差0；单测 soft mask stress 记录权重/分数/选择翻转；删点压力显示 lowdot/empty 大量翻转（area lowdot 34/72，combined 20/72）。
- 判定：按预注册规则 **IABEF NO-GO**；7S 方向不一致且 primary 未胜 spatial 对照；不调参不换样不改默认；只否证此机制，不否证所有实例场方向。


#### 2026-12-21 新 run：实例/纹理多场景人类观察架构 SSCOF（idea-discovery；未实现/未运行）
- 用户指令：停止 IABEF；追问当前问题是否性能未优化；要求从人类自然观察出发先立纹理多/实例多场景的可靠架构流程再填模块公式。
- 结论（回答）：不是性能问题；IABEF 在固定72对/冻结bank 上与 uniform/spatial 无稳定差异（7S Δ0；SN vs uniform +.125 CI[0,.3125] 但 vs spatial Δ0；fixed-denom 0；删点大量翻转），根因是只在既有 dense 像素证据上做后验面积加权，没有新增观察/对应/解释；IABEF 已停。
- 新主候选：**SSCOF（Support-Surface Constellation Observation Flow，承载面—物体星座观察流程）**：A 房间骨架/承载面（继承关键结构边缘）→ B 承载面上可见占位卡（源 SAM3+DA3、目标几何高度/占据峰；无目标语义/ID）→ C 承载星座对应生成固定数量位姿假设（含 split/merge、重复/对称置换）→ D 解释账本（固定证据归属/分母；observed vs unknown；无目标自由空间断言；必须改变决策）→ E 固定一轮复看（连续分歧最大同区公平重采样/重渲染；等成本随机对照；可拆卸）。
- 评审：novelty-check gpt-6-astra max 01a296ed-b04c-75f3-acad-2ed7ece3acfb → PROCEED WITH CAUTION；external review 01a296f1-39bf-7ab0-8756-e9fbad2ea166 → PROCEED WITH CAUTION；2 CRITICAL（观察契约、隐藏阈值）与 MAJOR（默认冻结、C 等槽生成贡献、D/E同bank、无承载面统一流程）已修入架构稿/提案/计划。
- 产物：`idea-stage/IDEA_REPORT.md` 2026-12-21 节；`idea-stage/figures/observation_arch_flow_20261221.png`（`draw_observation_arch_flow.py`）；`refine-logs/{FINAL_PROPOSAL,EXPERIMENT_PLAN}.md`；`idea-stage/docs/research_contract.md`；评审/草案 `output/instance_observation_rethink/{architecture_draft,novelty_codex,review_codex,brainstorm_codex2}.md`；`research-wiki/LITERATURE_RETRIEVAL.md` + 2 元数据笔记。
- 状态：架构提案/未实现/未跑新实验；默认 StructBank-MEV 与 `config/d1d_default.yaml` 未改；下一步需用户批准后先 M0 观察审计，通过再 M1 等预算架构对照，不先填公式。


#### 2026-12-21 SSCOF M0 关键物体布局观察审计（已执行；朴素构建 NO-GO；默认未改）
- 研究动机：无色目标点云难提取对应几何形体；先实验寻找构建“关键物体布局”观察的可行思路；本 M0 在固定72对审计源 SAM3 raw owner-cell 卡 vs 几何对照、目标无色点云几何 kmeans/voxel 卡、对称最近质心布局距离的重复性/GT-控制信号/冻结14槽 bank 诊断。
- 代码/文档/图：`experiments/freereg_objlayout/{source_owner_cards,objlayout_probe,test_objlayout_units}.py`、`experiments/freereg_objlayout/pipeline/`、`idea-stage/figures/{objlayout_m0_flow,observation_arch_flow_20261221}.png`、`idea-stage/SSCOF_M0_LAYOUT_AUDIT_RESULTS_20261221.md`、`idea-stage/docs/research_contract.md`。
- Code review：round1 `01a2978b-9a38-7d32-90b8-286fb5ca3a77` REJECT；round2 `01a29794-369b-7b31-a9be-56ebe6696b1f` REJECT；round3 `01a2979e-0244-7c12-beb4-ab3a06bc43f1` ACCEPT WITH FIXES（2 MINOR 已修：缓存复用端与消费端负权/dtype 对齐、严格整数槽数拒绝200.5）；单测 10/10 PASS。
- 运行/成本：GPU0 冻结 SAM3 63帧 owner 缓存 97.6s（逐帧 infer ~0.68s，仅推理）；smoke 2 对 20 组合 exit0 0.77s；全量72对 8.83s（owner_load .023 + source_cards 2.140 + target_cards 3.543 + eval 1.568s），72×20 全 ok 无跳过/无空云；`config/d1d_default.yaml` 冻结未改。
- 结果：7S baseline mean RR .5000；20组合 selected RR .1429–.2500（中位 .2143；rep-reg 0–2/14–21）；最佳并列 .2500（geo_top32__kmeans16/kmeans64/voxel32, sam3_top32__kmeans32）；主源 sam3_top16__kmeans32 RR .2321/RRE 10.595°/RTE .2720/bad49/AUC .5143/rep-reg 1-16/top1 .3291。SN baseline .5625；20组合 RR .2500–.5000（中位 .3750；rep-reg 0–2/2–5）；最高 .5000（geo_top32__kmeans32_seed1；sam3_top16__kmeans32 等）；主源 .5000/RRE 6.003°/RTE .2372/bad11/AUC .7905/rep-reg 2-3/top1 .6667。
- 控制/稳定性：GT vs near 差 7S −.0007 / SN −.0005（距离尺度 ~.07–.09；winNear .588/.635）；vs far −.0140/−.0170；seed argmin 一致率 .580(n224)/.594(n64)；SAM3 vs 几何配对 7S 490 ties/33 wins/37 losses（均值 −.0071），SN 130 ties/17 wins/13 losses（+.025）。
- 判定：**朴素“关键物体布局”构建 NO-GO**（不进入 M1；不调参/不换样/不改默认）。诊断：源 top-mass 为大片背景非物体卡、目标 kmeans/voxel 非承载对象/尺度拓扑不匹配、最近质心对近位姿不敏感、缺部分可见对应与解释账本。结果 `idea-stage/SSCOF_M0_LAYOUT_AUDIT_RESULTS_20261221.md`；JSON `output/freereg_objlayout/m0_layout_audit.json`。其余稳定性检查（深度扰动/mask split-merge/重复节点计票）待完成。


#### 2026-12-21 StructBank-MEV-MR 多表示提案池+跨目标场证据诊断（7S full 2629 完成；目标达成；默认未改）
- 研究动机：用户停止实例场，回到 StructBank-MEV 优化；目标 RR > FreeReg DA3 da3_prune .5165937 且 RRE_mean ≤6.3995 / RTE_mean ≤.19097（不劣于 D1-D default）；无训练/无 GT 进选择/无阈值/不改默认。
- 计划/图/代码/结果：`idea-stage/MULTIREP_BANK_EVIDENCE_PLAN_20261221.md`、`figures/multirep_evidence_flow.png`、`experiments/freereg_multirep/{multirep_common,build_allrep_metrics,multirep_diag,test_multirep_units}.py`、`config/d1d_multirep_v1.yaml`、`idea-stage/D1E_MULTIREP_RESULTS_20261221.md`。
- 评审：设计 round1 `01a297fe-ba2c-7723-883e-8dcb38e353c3` ACCEPT WITH FIXES；代码 round1 REJECT（C1/C2/M1-M5）→round2 REJECT（M3 列长度/措辞/计时/文档）→round3 ACCEPT WITH FIXES 无 blocking（收尾已修）；单测 11/11 PASS；`--limit 2` Phase-1 smoke 2 对/5.0s。
- 运行：7S full 2629，Phase1 scoring+selections 保存 956.52s（24 workers，共享 CPU），Phase2 聚合 5.70s；默认逐对通道/T max diff 0、指标 diff ≤2.80e-12、汇总 ≤5.33e-14；provenance/join/replay/JSON 严格全部通过。
- 结果：**pool_unique × M_dual RR .542424 / RRE mean 6.2988 (med 4.2270) / RTE mean .16926 (med .13006) / bad .67258/1639 / valid 2629**；vs DA3 RR +.02583；vs default repairs/regressions 307/87；screen_pass=True, other_metrics_nonworse=True。bank_b14_rr4 × M_dual 也达标（.518662/6.3893/.17441/1655）；M_dual_avg 不达标（.4872）；pool oracle RR1 .7515 vs current .6442（added250/lost0）；默认未改，ScanNet/val322 未复核，cost/探索偏差已披露。


#### 2026-12-21 StructBank-MEV-MR 后续对照：M_raw5_geomx2 + ScanNet full 551（完成；默认未改）
- 研究动机：检验 M_dual 的 7S 收益是否只是几何证据权重×2；同时按 AGENTS v2 完成 ScanNet full 551 评测；不训练/无 GT 进选择/无阈值/不改默认。
- 计划/图/结果：`idea-stage/MULTIREP_CONTROL_SCANNET_PLAN_20261221.md`、`idea-stage/figures/multirep_control_scannet_flow.png`、`idea-stage/D1E_CONTROL_SCANNET_RESULTS_20261221.md`；代码 `experiments/freereg_multirep/{multirep_common,build_inference_manifests,build_allrep_metrics,multirep_diag,test_multirep_units}.py`；候选配置 `config/d1d_multirep_v1.yaml`（default:false）；默认 `config/d1d_default.yaml` 未改（sha256 52a362175df175cf0d173d20b7a13fb30e7e694a60a74b7b39c804ddf2b16145）。
- 评审：设计 `01a298a2-24d8-73c0-bbba-c450ea293437` ACCEPT WITH FIXES；代码 round1 `01a298aa-e882-76c2-b364-f9a2ca8f8dc6` REJECT（8 项已全修：reuse IO 防覆盖、旧 6×3 完整性、白名单推理 manifest、重复 pair_id 拒绝、无效位姿 schema、pose_hash 重复允许、全差值、逐 pair 计时）；round2 `01a298b5-ea96-7e30-a758-3e62a10de763` ACCEPT WITH FIXES（仅 1 MINOR：计划 sp_filled 候选数 11–13，已修；无 CRITICAL/MAJOR）。单测 19/19 PASS；ScanNet `--limit 2` Phase1 smoke 2 对/5.5s（不加载 GT metrics），7S reuse 子集 dry-run 通过。
- 7S control（reuse；旧 6×3 指标 max diff 0；default parity 通过）：pool_unique `M_raw5_geomx2` RR .528249 / RRE 7.660692 / RTE .188736 / bad 1679（screen=False, nonworse=False）；`M_dual` 复现 .542424 / 6.298839 / .169255 / bad 1639（True/True）。四格同权重 12：`M_dual` vs `M_raw5_geomx2` RR +.014174（paired 91/49），RRE mean −1.361853°，RTE mean −.019481m，bad −40；RRE/RTE/bad 更优但非统计显著声明，D5/池含 filled、探索性披露。reuse validation+refresh 61.56s（非端到端 FPS），Phase2 6.99s。
- ScanNet full 551：default 复现 RR .707939268 / RRE 4.678130 / RTE .142233 / bad 253；primary `pool_unique × M_dual` RR .732451 / RRE mean 4.605133 (med 2.456057) / RTE mean .129975 (med .097330) / bad .399161/224 / valid 551；vs default ΔRR +.024512、ΔRRE −.072996、ΔRTE −.012258、Δbad −29；vs DA3 ΔRR +.110664；vs raw ΔRR +.207811；全部 checks/screen_pass/other_metrics_nonworse=True。全部 7×3 报告；pool_unique `M_raw5` .744575、`M_raw5_geomx2` .740977 RR 更高但 RRE mean 5.0672/5.0481 劣于 default 故 screen=False；`M_dual_avg` .729637 及 bank/current M_dual 也 pass。Meta 参考/完整差值/覆盖/per-scene/strict join/provenance 全落盘；Phase1 194.42s/24 workers（mean pair 7.97s，selection-stage ~2.83 pair/s 非端到端 FPS），Phase2 1.62s。
- 归因结论：7S 同 geom 总权重 12 的 filled 替换优于 raw×2；ScanNet RR 方向相反（geomx2 −.008525 vs dual）但 dual RRE/RTE/bad 更优；两数据集合计均超 DA3 RR；不称统计显著或双向协同；ScanNet 为预声明迁移诊断、非独立盲确认、未调参/删样；默认不改。



---

## 2026-12-22 run `d4-prior-fusion-20261222`
| 阶段 | 代号 | 状态 | 产物/备注 |
|---|---|---|---|
| 设计/评审 | `D4_PRIOR_PLAN` | done (revised) | 计划/图/IDEA_REPORT/research_contract 更新；Codex gpt-6-astra max thread `01a29d4e-a392-7c10-a79b-ec4298ecefea` ACCEPT WITH FIXES（全部已修） |
| M0 | `D4_PRIOR_UNIT_SMOKE` | done (no-go at M1) | 12/12 单测 PASS；smoke 6对×3臂 0 error；DEV28 BASE/EXP/MAIN RR .357/.321/.393；详见 D4_PRIOR_FUSION_RESULTS_20261222.md |
| M1 | `D4_BASE/D4_EXP/D4_INIT_RAND/D4_PRIOR_NOROT/D4_PRIOR_NOFFT/D4_MAIN` | done NO-GO | val322 六臂完成；BASE .3553 / EXP .3510 / INIT_RAND .3049 / NOROT .3189 / NOFFT .3515 / MAIN .3407；cost gate fail；M1_GO=False |
| M2 | `D4_MAIN` frozen | skipped (M1 NO-GO) | 预注册 KILL 停止；未跑 test 7S2629/SN551/RGBD231；用户目标 .5424/.7324 未达成 |

- 2026-12-22 note: target .5424/.7324 精确对应旧 D1E_MULTIREP `pool_unique×M_dual` (7S .542424 / SN .732451)；D5-only 历史 ~.340；本轮简化架构 M1 val .3553, M1_GO=False; goals and simplification constraints conflict per results doc §7.


## 2026-12-22 run `mvf-d4d5-20261222`
| 阶段 | 代号 | 状态 | 产物/备注 |
|---|---|---|---|
| 设计/评审 | `MVF_D4D5_PLAN` | done revised | Codex gpt-6-astra max thread `01a29dd5-222f-71c1-a154-ede12d0ced10` ACCEPT WITH FIXES；全部修复 |
| 实现/单测 | `MVF-D4D5` | done | 7/7 PASS；候选契约全量验证 |
| 全量统一评测 | `MVF_MAIN` | done | 7S RR .542424 / SN .732451；checks/user_goal True；target_check targets_pass=True |

## 2026-12-22 run `swapview-3l-20261222`
| 阶段 | 代号 | 状态 | 产物/备注 |
|---|---|---|---|
| 设计/三轮代码评审 | `SWAPVIEW_3L` | done revised | 设计 thread `01a29e09-...`；round1/2/3 修复：固定分母非普适单调、错误注入、两档24试探+history/checkpoints、D5池含所有已评分probe、场景宏中位数、无效选择、成本/版本、样本披露；round3 修复 summary固定分母/空观测guards/拒绝probe抽取测试/区域对照叙事；19/19 PASS；final smoke parity True；版本 v3 |
| v3 基线 pilot | `NATIVE_D5_TOP1 / NEW_NATIVE_LOG_INITIAL / L3_INITIAL / D5_3L_INITIAL / D4_3L_REFINED_L3 / SWAP3L_FULL` | done negative | dev56 已见诊断；4 chess RR .75/.25/.25/.25/.50/.50；7-scene .143/.143/.143/0/.143/.143；56首池 .3214/.2857/.3036/.2857；macro中位数按协议；v3 eval ~57–65s/wall 67–82s（非FPS） |
| 区域位置诊断/提案 | `REGION_RESPONSE/UNIFORM/SHUFFLE` | done diagnostic | 7对 soft-pose残差 GT<错姿 7/7；4对区域提案 RR .50/.25/.50，未超native .75；仅诊断未接入 |
| 全量统一评测 | `SWAP3L_FULL` | skipped | pilot未净增RR且归因未定；未替换默认；目标 .5424/.7324 未达成/未验证 |

- 2026-12-23 SwapView-3L idea-discovery 修订（未实现/默认未改）：诊断换视角场稀疏（示例目标 raw 23.25%/粗格23.63%，swap t2s 19.43%/19.54%，s2t 71.23%/70.99%；dev56 目标像素5.94–58.85%中位36.26%）；2L/3L 相关 .462/.725/.440（sel+search）与组合离线诊断；新落盘文献2篇；Codex 设计评审 `review_revision_20261223.jsonl` MAJOR REVISION（R1缺测置信 .885/贡献74.65%被否决；7S 排除dev56序列后0对独立样本）；修订计划 `idea-stage/SWAPVIEW_3L_PLAN_20261223.md` 改为证据来源优先 R2'、A0–A5臂、先冻结池桥接后再实现；见 IDEA_REPORT/实验树 2026-12-23 条。

- 2026-12-23 SwapView-2L v4 revision (idea-discovery, no code/default change): user clarified 2L = original + `srcview pcd field` matching `tgtview rgb field`, and allows hole filling. v3 review `review_revision_v3_20261223.jsonl` MAJOR REVISION (C1 evidence mass conservation, C2 coarse-grid multi-layer mean false surface, C3 F2 LOO extrapolation, M1 ID-anchored 3D preferred, M2 F1 not zero-effect, M6 prototype exploratory only). v4 plan `idea-stage/SWAPVIEW_3L_PLAN_20261223.md`: ID-anchored 3D L_swap with fixed original masses/visibility only, F0/F1/F2(parent-mass conservation, ID/block LOO)/F3 fill arms, frozen-pool bridge, 7S sequence-disjoint independent sample = 0/2629 so no 7S confirmation claim; no implementation/default change yet.

- 2026-12-23 SwapView-4L F0 frozen-pool experiment + post-review fixes (training-free, default unchanged): user clarified 4 likelihoods (orig + srcview/tgtview same-view cross-source + crossswap cross-view). Implemented `experiments/freereg_swapview_4l/{swap4l_common,run_4l_frozen,decompose_crossswap,controls_crossswap,test_swap4l_units}.py` (20/20 PASS), flow png and plan/results. Review MAJOR REVISION fixes: logsumexp stable crossswap, per-view failure isolation, fixed denominator keeps error rows, scripted paired W/L/T, explicit camera contracts, F0 crossswap contract (uniform weights, undirected normals vs directed same-view, same sel/search log not independent), corrected F1 visibility wording; second/third reviews fixed meta.ids missing rows/scene macro, camera helpers/from_base, diagnostics totals/single-side/exception-vs-empty/nonfinite, empty-set rejection, all-error rows formatting; 20/20 PASS. Frozen rerun metrics identical (diff=0) in fix_v2: 56-pair RR orig .2857 / orig+srcview .3036 (W2/L1/T53) / 3L .2857 / 4L .2679 / crossswap .0536; 4-pair orig .50 / 3L .50 / orig+srcview .25 / 4L .25 / crossswap 0; 7-scene RR .143 all, RRE 5.08/5.29/9.45/9.75. Decomposition 56: ΔlogL +.225, Δvisibility +.458, Δconditional kernel -.233; controls vis_only RR0, kernel_only .2679 RRE14, cross_full .0536. No subset consistently beats orig; no default change. Variant controls (same 56/728 frozen pool, fast cross-only validated vs full; 20/20 PASS): directed .0536/13.34, planarity .0893/15.46, directed+planarity .0893/18.46, density100 .1071/18.32, 200 .0714/16.21, 600 .0893/13.99, knn12 .0714/13.56, knn48 .0714/15.77 — all far below orig .2857/5.78 and RR vs orig net negative; outputs variant_*.json + crossswap_variants_summary.json; next rerender/occlusion/duplicate-ID/2x2 bridge controls, F1/F2 mass-conserving fill, then all-subset equal-budget D4/D5.

- 2026-12-23 SwapView-4L 局部 GT-vs-near-wrong 诊断（离线，crossswap_gt_wrong_diag.py；图 swap4l_gtwrong_flow.png）：56 对 × 24 近错姿（±5°/±10°旋转、±0.05/0.15m 平移）用 fast crossswap-only；F0 GT 胜率 .603（810/1344，mean Δ +.069），0/56 对 GT 高于全部 24 个近错姿；planarity .592、directed .601、density100 .580 均 0/56 peak。仅局部诊断、不作为选择输入；仍缺专项重渲染/遮挡/复制ID/2×2桥接、F1/F2、全15子集同预算D4/D5与外部确认；默认未改。
- 2026-12-23 SwapView-4L 四似然取舍决定：默认只保留 orig；srcview/tgtview/crossswap 暂不纳入默认（crossswap F0/controls RR .0536–.1071 vs orig .2857、GT-vs-wrong .580–.603 0/56 peak；tgtview 无 RR 收益且误差差；srcview/3L 跨池不一致）。默认配置未改、.5424/.7324 未验证、7S 独立确认 0/2629；F1/F2/专项桥接留作非默认未来研究。
- 2026-12-23 KSC 全量失败范围验证：7Scenes 2629 中 ours 失败 1678；overlap 中位 .570 vs 全集 .579，64% 在 .5–.6、≥.7 仅 9.4%；结构场标量无显著组间差；DA3 mae 中位 .053(both/ours-only) vs .143(raw-only/neither) 为主要混杂。Notebook 全部6对 overlap .506–.686 均 raw RR=1（含 be727 近正确旋转平移错、0b88 高 overlap 仍失败）。撤回单因归纳；KSC 改按 GT-free 表型分层 + 全量/固定分层固定预算 + 源2D射线 vs DA3 3D 对照；详见 `idea-stage/KSC_FAILURE_SCOPE_VALIDATION_20261223.md` 与 `output/freereg_coarsepose/7scenes/failure_scope_validation_20261223.json`；未改默认/未实现。
- 2026-12-23 关键结构 overlap 全量验证（纠正场景 overlap 口径）：GT wfrac10 中位 both .685 / ours-fail .359，wfrac10 与 ours RR 相关 .597；wfrac≥.5 仍有 482 对失效；6 对 c91d/6980/cf3b 非对称单侧不完整，6980 目标 lam_low 高，55d 高覆盖大错姿，be727 近正确旋转平移错归精位姿；KSC v3 分 A/B/C 评价、D 单列，GT 仅离线分层，方法无GT候选条件化覆盖/token置信/关系；全量/固定分层固定预算；见 `idea-stage/KSC_KEY_STRUCTURE_OVERLAP_VALIDATION_20261223.md`；未改默认。
- 2026-12-23 KSC-TF v4 单一架构：A/B/C仅离线评价分层，部署无表型分支；KSF 关键结构约束场→D4-KSC 单一约束增长假设树（固定beam/展开/解算器预算、离散歧义/连续自由度分开）→D5-KSC 统一部分观测连续似然（固定原始质量/分母、候选可见性/遮挡、固定proposal/verification分区、单一目标）；流程图 `idea-stage/figures/ksc_architecture_v4_flow.png`，详案 `idea-stage/KSC_ARCHITECTURE_V4_20261223.md`；验证：关键结构wfrac10与oursRR相关.597，非对称与RR仅.20（非对称组RR反而更高），不能按表型分支；未实现/未改默认。
- 2026-12-23 KSC-TF minimal stage0+end-to-end experiment (training-free): implemented `experiments/freereg_ksc/{ksc_common,run_stage0_ksf,run_ksc_minimal,test_ksc_units,build_ksc_process_notebook}.py` + copied pipeline; 3/3 unit tests; flow `idea-stage/figures/ksc_architecture_v4_flow.png`. Stage0 full 7S 2629: token/relation extraction n_ok=2629, 0 err, wall 31.2s(48 jobs); token_overlap_gt mean .128, corr with GT wfrac10 .564, with ours RR .329; token cap 16, mean |n·m| .623, mean relation dist .863m. Minimal end-to-end full2629: wall 15.5s(48 jobs), RR .0303/RRE 41.23°/RTE .666m/bad2602, n_err=0 — weak feasibility baseline, not final method and not mechanism verdict. Executed Plotly notebook `idea-stage/KSC_PROCESS_VIS.ipynb` (1.8MB): per selected pair source/target structural fields, KSF tokens+relations, source transformed by KSC pose vs target and GT offline reference. Defaults unchanged; next improve unified KSF constraint tokens/D4 seed/D5 partial-observation likelihood without phenotype branches.
- 2026-12-23 KSC-TF improvement+vis: notebook `idea-stage/KSC_PROCESS_VIS.ipynb` updated (2.5MB, 19 outputs, 0 errors) adding **image-plane** structural field+tokens+relations per pair in addition to 3D point cloud and alignment views. Improvement v4 removed arbitrary triplet truncation (all 560 triples fixed budget); full 2629 RR .0329/RRE41.80°/RTE.656m/bad2596 (wall24.2s) vs v1 .0303; normal-aware fit (v2 RR.0108) and point+normal branch (v3 .0144) both worse, reverted, no threshold tuning. Fixed variables: voxel .20m/token16/beam32/structural kernel scales, justified as existing structural scale/compute budget; no scene thresholds.
- 2026-12-23 KSC-TF 瓶颈诊断（全量2629，`diag_ksc_bottleneck.py`→`diag_bottleneck_full2629.json`）：D4 beam oracle any-RR1 仅 .0407(107/2629)、best RRE med14.59°；D5 comb RR.0329/Q point-only .0334/token-only .0021 → 瓶颈在 KSF/D4 候选生成而非 D5 通道，暂停调 D5，下一步改用稳定结构约束种子并先做 oracle-beam 覆盖率诊断（仅离线诊断，不作方法选择）。Notebook 更新为渲染式图像平面面板：源RGB+KSF场+GT/KSC目标投影、源DA3/目标渲染深度D3 edge热图+原生KSF tokens、3D对齐；14MB/31 outputs/0 errors。详见 `idea-stage/KSC_BOTTLENECK_DIAG_20261223.md`。
- 2026-12-23 KSC v5：KSF 图糊原因=notebook D3 stride8+RGB/proj 4x降采样 vs TF notebook RGB[::2]/D3 stride2；已恢复 stride2/[::2]，65MB/31out/0err。D4-KSC beam 排序从 token 核改为统一点结构似然 `D5Scorer.point_loglik`（固定beam32无阈值/权重），全量2629：RR .0329→.0484，RRE 41.80→28.31°，RTE .656→.515，bad 2582；oracle beam any-RR1 4.07%→7.27%，best RRE med14.59→7.23；point-only .0491/27.30/.507略好于comb .0484/28.31；token-only .0038仍差。下一步将voxel token换成稳定结构约束token并用显式约束残差替代token平均核；不调权重/阈值/分支。
- 2026-12-23 KSC v6 negative: surfel(真实点+法向,0.15m格)+PPF式有向点对D4种子 全量2629 RR .0062/RRE53.64/.929（surfel+triple .0209/44.57/.810），均差于v5 .0484/28.31/.515；回退v5，失败因单点法向/跨视角点采样不稳定。下一步KSF约束改多支撑边/平面/交点/入射/间距，不调beam/权重/阈值；notebook仍v5渲染stride2。
- 2026-12-23 RR>0.5165 状态：KSC 最小单一架构优化 v5 .0484（v1 .0303→v4 .0329→v5 .0484；v6 surfel/PPF .0062/.0209 回退），oracle beam any-RR1 7.27%，远未达标且瓶颈在 KSF/D4生成。重新运行现有 MVF-D4D5（`run_mvf_d4d5.py --dataset 7scenes`，7/7 tests PASS，all_checks=True）：7S 2629 RR .542424 > .5165，RRE6.2988/4.2270，RTE.1693/.1301，bad1639；SN既有.732451。它是既有统一连续结构场+D4/D5冻结回放，非KSC新结果且含既有4族权重/zscore，是否采用需用户确认；默认未改。详见 `idea-stage/KSC_TO_MVF_DECISION_20261223.md`。
- 2026-12-23 用户质疑 MVF 架构讲故事：MVF D4 五来源拼盘+D5 固定权重/zscore 3/4/2/1，不采用为最终方案（.5424仅历史对照）。自然候选诊断（全量2629，GT离线）：anchor+d4自然连续候选 oracle any-RR1 .529>0.5165，但现有D5排序 .4014、单点结构似然 .3436、单normal_dot .38；全池MVF .5424依赖多来源拼接。结论：自然路线候选覆盖接近门槛，短板是单连续似然排序与自然D4局部质量；新方案约束：单一结构场/单一 D4 自然求解器（identity内种子非独立流）/单一 D5 连续能量（无zscore/7通道/固定权重/阈值/表型分支）；详案 `idea-stage/KSC_NATURAL_SINGLE_ARCH_20261223.md`。默认未改。
- 2026-12-23 自然单能量进一步诊断：anchor+d4 natural oracle .529；单通道自然池 max .382(fill.nd)/.380(raw.nd)；单点能量变体100对 .25-.35；ContinuousObjective自然精化+同目标全量50对 .199；候选级AUC高(.815)但pair内排序差(.34-.40) → 自然单架构目前未达0.5165；不采用MVF拼盘/固定权重作为新故事；详记 `KSC_NATURAL_SINGLE_ARCH_20261223.md`。
- 2026-12-23 单一连续目标结果：在 frozen 统一候选库 pool_unique 上仅用 raw fill.normal_dot argmax（无zscore/7通道/固定权重/阈值/分支/训练；GT仅离线），全量7S 2629 RR **.532649 > 0.5165**，RRE8.158/RTE.1857/bad1684，n_err0，wall1.3s(回放)；脚本 `run_single_normal_select.py` 输出 `single_normal_full2629.json`；D4仍是既有统一候选库，来源拼接问题未彻底消失，不能称自然D4已解决；对照MVF .542424/RRE6.299/RTE.1693/bad1639需披露。详记 `idea-stage/KSC_SINGLE_NORMAL_RESULT_20261223.md`。
- 2026-12-23 当前架构流程写入 `/home/data/return/paper_exam/tmp_2.md`：D1-D3统一结构场缓存（源DA3/目标渲染深度2500结构点）→ D4 frozen pool_unique（anchor+d4+sp_raw/sp_filled/sp_point去重）→ D5单一目标 raw fill.normal_dot argmax（无zscore/7通道/权重/阈值/分支）→ eval_ours_pair；全量7S RR .532649>0.5165。D4自然化尝试：anchor+d4 oracle.529但单fillnd选择.38；单SP(.318-.346)/SPunion .4533；d4+SPunion .5286；全五源 .5326 → 单D5目标下需d4+SP联合候选，单一连续/单SP自然候选不足，自然单一D4尚未闭合；不冒充完成。
- 2026-12-23 D4单一算法尝试：`run_d4_single_sp_normal.py` 用同一SP一次运行全候选(pool13+refined16去重) + D5单一fill.normal_dot（无权重/zscore/阈值），50对抽样 RR .4440/RRE15.30/RTE.334/bad38；单SP/单D4自然池均不足以>0.5165；`d4+SP三视图 .5286`、全五源 .532649才过线，D4自然单算法收敛尚未成功；tmp_2.md §7 已补记，不冒充完成。
- 2026-12-23 D4组件消融（全量2629，D5单一fill.normal_dot）：anchor RR.3286/oracle.362；d4 .3712/.514；SP_raw .3349/.531、SP_filled .3178/.470、SP_point .3462/.519；SP_all .4533/.714；**d4+SP_all .5286/.805**；all5 .5326/.811；oracle归属 d4-only238/SP-only765/both1113/neither513 → 两组件互补且单SP/单D4均不足，可作为“同一D4结构场假设框架：结构先验候选→连续搜索精化”的双阶段故事内容；候选预算39→52需披露，实现仍需统一同一求解器。输出 `d4_component_ablation_full2629.json`；tmp_2.md §8。
