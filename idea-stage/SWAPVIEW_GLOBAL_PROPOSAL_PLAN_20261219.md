# SwapView 全局提案 pilot 计划（修订版，2026-12-19）

## 研究动机

7Scenes 视角变化大、弱平面/错盆地的失败 pair 上，D4/D5 候选池召回不足（named6 的 13 候选全 RR0；固定 dev56 候选池仅 29/56 含 RR1；ScanNet 551 有 106/551 无 RR1 候选）。用户否决了从错姿 D4 候选局部更新的方案，要求先完成 **几何/原始 ID 契约审计**，再做 **D4 无关的全局提案**（固定源视角结构场投影 + 空间多起点/连续提案）与 **同预算对照**。目标是补回正确位姿盆地；若不可行，留下可信的负面结果，而非继续调局部步长/阈值。

## 已完成并写入的契约修订（按 2026-12-19 评审）

1. **位姿/方向**：`T_gt_c2i = inv(source_pose)@target_pose`，`T_s2t = inv(T_gt_c2i)`；以独立表达式 `inv(target_pose)@source_pose` 复核（原 `T_s2t_vs_inv_T_c2i` 是代数恒等式，不作独立证据）。GT 深度反投影的最近邻一致性验证 K585 对深度/点云链内部一致；**RGB/DA3 相机链 P0 仍开放**，不宣称全链闭合，不按 RR 选内参。
2. **原始 ID 与坐标**：raw z-buffer 新增确定性 winner 选择（按 `(pixel, z, id)` 排序后每组取唯一 winner，不依赖重复索引赋值顺序）；`Xt` 改为原始目标云坐标 `Q[pid_t]`，栅格反投影坐标另存为 `X_raster_t`/审计；c91d 上两者差中位 5.85mm（P95 10.97mm，max 13.54mm），9766 点对应 8784 唯一原始 ID。
3. **代理连续性**：
   - 不再用硬 `in_grid` 指示量；零延拓双线性 splat，支持质量取实际沉积权重；边界移动连续；
   - 源场用 masked normalized bilinear interpolation（无效像素不混入零值）；每通道使用自身连续支持率 `rho_e/rho_d/rho_n`；
   - 法向通道去掉 `0.5` 基线，直接为有向平均 `mean dot`（可负）；姿态/相机前向与朝向使用连续 `tanh`/背面因子；
   - log-depth Pearson 相关使用固定方差阻尼 `tau=0.1`（等价方差 0.01）与尺度不变相关；
   - 仍不引入数据阈值分类；`front_eps=0.05`、`tau=0.1`、通道等权等固定正则参数全部披露；另设 `no_support`、`support_only`、`edge/depth/normal-only` 消融。
4. **遮挡**：主代理加入连续 facing visibility 因子（目标法向朝向源相机的连续因子）；全云 z-buffer 可见性作为审计/后续验证，不在 11.5k 评估中逐 pose 重跑（单次渲染 21.6ms，预算不可行）。
5. **候选保留**：每 DE run 先保留 1 个 best，再按 run-best 顺序轮转取各 run 次优，填满 13 槽；无距离阈值去重；记录唯一姿态数。保存全部评估轨迹（按 pair NPZ）用于离线判定：未访问 / 访问后丢失 / 保留未选中。
6. **注意**：ScanNet 验证的是 **重渲染+重算 D1–D3** 的 SwapView 评分，不能直接外推到本固定场 proxy 的等价性；fixed proxy 与 `D3(render(TQ))` 不同。

## 固定场 proxy（主方法，待冻结）

对 pair 预计算：
- 源：DA3 depth `Ds`、K=585 约定 → 共享 D1–D3 → coarse `E_s, N_s, logD_s, vc_s`（no fill）。
- 目标：目标云 `Q` 在目标相机 raw z-buffer(radius=2, no fill) → `D_t` + 原始 winner ID；共享 D1–D3 → `E_t, N_t, w_t`、原始 ID `pid_t`、原始坐标 `X_t=Q[pid_t]`；`w_t` 为 D1–D3 连续边权。

候选 `T_s2t`（与 D4 同约定，source→target，`x=[rotvec(3), t(3)]`，rotvec∈[-π,π]^3，t∈[-2,2]^3）：
1. `T_c2i=inv(T_s2t)`，把 `X_t,N_t` 变到源相机；`front=0.5(1+tanh(z/0.05))`；`facing=0.5(1-dot(n_s, ray))`；
2. 有效点权 `w_eff = w_t * front * facing`；零延拓双线性 splat 得 `E_pre`，`rho_e = sum(E_pre)/sum(w_t)`；
3. `edge_term = centered_dice(blur(E_s,σ=2), blur(E_pre,σ=2)) * rho_e`；
4. 源法向 masked 双线性采样得 `n_s_eff`、支持 `den_n`；`wn ∝ w_eff*den_n`，`normal_term = mean_w(dot(n_t_s, n_s_eff)) * rho_n`（无 0.5 基线）；
5. 源 log-depth masked 采样得 `logD_eff`、支持 `den_d`；`wd ∝ w_eff*den_d`；`depth_term = weighted_pearson(log z, logD_eff) * damp(va,tau)*damp(vb,tau) * rho_d`；
6. **score = edge_term + depth_term + normal_term**（等权，主模式 `full`）。

## 搜索与预算（D4 无关）

- 归档 D4 配置（seeds=(0,1), stage2_top=4, n_cand_top=20）：实测 **11,795** 次目标评分调用、13 候选（约 14s/pair）。
- 全局主搜索：**8 个独立 DE runs**，`pop=60`，`maxiter=23`，均匀 SO(3)（quaternion→rotvec）+ 均匀 `[-2,2]^3` 初始化；无 identity/near-identity/D4/D5 初始化；`best1bin`，F~U(0.5,1)，CR=0.7；固定代数、无提前停止；每次 run 1440 评估，总 **11,520** 次（比 D4 少 275，约 2.3%，上限披露）。
- 候选 13（与 D4 原池同槽位）；全评估轨迹保存。附加第二个同预算搜索对照（4 runs×60×32 + 16 起点×20 轮局部 poll，均 11,520）作为“不是完全没给局部收敛预算”的机制对照（若时间/资源允许，预注册）。

## 对照与候选表

| 池 | 预算（目标评估） | 槽位 | 选择器 |
|---|---:|---:|---|
| D4 原池（seeds 0,1 归档） | 11,795 | 13 | D5、固定参照 F1 |
| Global-only | 11,520 | 13 | D5、固定参照 F1、fixed-field top1、source top1 |
| 两个完整 D4 块合并（块1 0,1 + 块2 2,3） | ~23,590 | ≤26（报告唯一姿态） | D5、固定参照 F1 |
| D4 + Global | ~23,315 | ≤26 | D5、固定参照 F1 |

- **主比较**：后两行同槽位、同总预算、同选择器。
- F1 固定参照池 = 原始 D4 13 候选的均值/标准差（两统计 1e-12 数值保护）；扩池只对候选评分，不重算参照；加入功能检查：扩池后旧候选两两顺序不变。Global-only 若用 D4 参照池，额外依赖 D4 统计，只能称提案 D4 无关，不称端到端 D4-free。
- 负对照：`source_shuffle`（联合置换 E_s/N_s/D_s/vc_s 同一空间置换）、`weight_perm`（置换 target 边权，保留深度/法向几何信息，不称全信息破坏）、`random`（同 B=11,520 均匀随机姿态，分伪 run 同配额压 13，不是只抽 13 个）。
- 消融：`full`、`edge`、`depth`、`normal`、`no_support`、`support_only`（只在固定小样本/ sanity 上跑，避免按结果搜索超参）。
- 记录指标：v2 离线协议（RR/RRE/RTE/bad_pose、scene 宏平均）、`pool_has_RR1`（只作离线机制诊断，不用于选候选）、候选唯一数、best-RMSE/RRE/RTE 分位、轨迹访问/保留/选中归因、预处理/搜索/验证耗时。GT 仅离线评测；提案脚本不读 GT。

## 执行顺序与停止条件

1. 运行正确性/一致性自检（合成位姿方向、ID 碰撞、masked 插值、边界连续、scalar=batch、无 GT 读取）。
2. **Sanity**：named6（极端失败 pair，不用于确认）跑 Global main + 对照/消融 + 同预算 D4 block2；若轨迹中存在近 GT 候选但未保留/未选中，按归因分别报告。
3. **固定 dev56** 运行 Global main + D4 block2 + 对照；如果预算允许跑第二搜索对照。若 Global-only 与 D4+Global 均无新增盆地/无选择收益且候选池覆盖不增，停止该盲搜索方向，留下负面结果并转向结构先验多起点（B）；若出现收益，再在未参与设计的 source/sequence 新确认块上确认（不把已用过的 confirm56/ScanNet551 当独立确认）。
4. 预注册成功门槛沿用：相对同预算 D4 基线宏 RR 提升且 W>L、bad 不恶化、跨数据集方向一致、FPS 达标；否则按证据不足/负面结论处理，不反复调参。

## 当前证据状态

- 契约审计（`SWAPVIEW_GLOBAL_PROPOSAL_AUDIT_20261219.md`）已完成；上述修订已进入代码（`fixed_field_proposal.py`、`swapview_common.py`、`audit_geometry_id.py`、`run_global_proposal.py`）。
- 初步可行性（仅 c91d，未冻结）：修正后 proxy 的 GT score 0.664，随机 500 pose 最大 0.473，GT 为随机显著峰；DE 同预算仍收敛到错误峰（RRE>160°）。这说明 blind SO(3)×R³ 搜索覆盖不足，正式实验将验证并记录；不据此提前宣称整个机制不可能。

## 第二轮评审修订（均已在正式运行前修复）

- 评测器固定 manifest pair 分母：失败/缺失/异常一律 RR=0、bad_pose=True；不再只统计 good；RRE/RTE 只统计 pose-valid 有限值；候选/块/全局文件缺 pair、dataset/seed 不一致直接标记 INCOMPLETE 并阻止运行；block2 必须存在且 seeds=(2,3)，否则不把原池冒充 `d4_merged`。
- `run_global_proposal.py`：`_shuffle_source` 返回键统一为 `E_s/N_s/D_s_coarse/vc_s`；记录 `conf_ratio/front_eps/tau_log_depth/use_facing/algorithm_version/data_meta`；主运行与 random 对照均保存轨迹 NPZ。
- `fixed_field_proposal.py`：去掉法向插值的硬接受/拒绝门；用连续 `den_n` 支持与平滑归一化（`NORMAL_EPS=0.01`、分母 `sqrt(n²+eps²)`）；depth 支持直接用连续 `den_d`；masked sampler 先清零无效/NaN 再乘权重；非法 `pid_t` 直接报错，不再 clip 到 Q[0]。
- 正确性测试改为断言式并全部通过：ID 碰撞/同 z tie、masked NaN 稀释、边界 deposited mass 连续、法向抵消连续、scalar=batch=0、原始坐标/ID一致、GT token 隔离、位姿 roundtrip。
- 轨迹归因脚本 `analyze_global_trajectory.py`：用点云二阶矩精确计算每个已评估 pose 的 RMSE/RR（与 eval_ours_pair 对照误差 <2e-15），离线区分 unvisited / visited_but_not_retained / retained_but_not_selected / selected。
