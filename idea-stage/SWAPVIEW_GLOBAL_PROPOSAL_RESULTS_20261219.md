# SwapView 全局提案 pilot 结果（D4 无关固定源视角结构场投影，2026-12-19）

## 结论（先行）

按用户指令完成几何/原始 ID 契约审计、修正后固定场 proxy、同预算对照与固定样本运行。**当前“盲 SO(3)×R³ 多起点 DE + 固定源视角结构场投影”版本在 named6 与固定 dev56 上均未补回任何 RR=1 候选/盆地**：

- dev56：Global-only 13 槽/对（56×13=728 个候选）**0/728 RR=1**；56 对×11,520 个已评估 pose（共 645,120）轨迹里 **0 个 RR=1**，56/56 归因 `unvisited`；pool-near（离线诊断 RRE<10° & RTE<0.2m）仅 1/56。D4 原池 29/56 含 RR1、D5 macro RR `.3214`；加入 Global 后 `d4_plus_global` 的 D5/F1 与 D4 原池完全逐对相同（W/L 0/0），同预算对照 `d4_merged`（两个完整 D4 块 26 槽）D5 `.3036`/bad44、F1 `.3571`/bad44，`d4_plus_global` D5 `.3214`/bad46、F1 `.3571`/bad45；**主比较无增益**（D5 2W/3L p=1.0；F1 2W/2L p=1.0）。
- named6（极端失败 dev sanity，非确认）：D4 原池 0 RR1；Global-only 0 RR1；轨迹 0 RR1 全 unvisited；D4 两块合并池有 1 个 RR1（唯一姿态 25），但任何 D5/F1 选择器都未选中（0/6 RR）。
- 结论边界：这是**修正后的盲 DE 搜索组合**在 dev54+（固定样本）上的负面证据，支持“SO(3)×R³ 均匀盲多起点在该预算下无法覆盖 5°/0.1m 级窄盆地”；**不否定结构先验多起点**（法向/平面/结构对应生成旋转和平移假设）或修正后代理本身。按预注册停止点，停止继续调这版盲 DE 参数；下一步按评审建议优先做 B：软法向/平面责任产生旋转假设 + 平移假设，再以同一修正 proxy 做连续 refinement（且弱平面/极端 pair 必须单列）。

## 1. 几何 / 原始 ID 契约审计（先做）

详见 `idea-stage/SWAPVIEW_GLOBAL_PROPOSAL_AUDIT_20261219.md`，结果 `output/freereg_swapview/audit_geometry_id_7s_named6.json`、`..._7s_ind12.json`、`..._sn12.json`。

- `T_gt_c2i = inv(source_pose)@target_pose`；`T_s2t` 方向由 GT 深度→目标云最近邻几何独立验证；`inv(target_pose)@source_pose` 仅代码路径核对（与原式是代数恒等）。
- K=585 约定在源 GT 深度→目标点云链内部一致：named6 6/6、ind12 12/12 K585 比 K525 更近（K585 中位 1.65/1.53cm；K525 4.09/4.24cm；frac<5cm .733 vs .573）。**RGB/DA3 相机链 P0 仍开放**（数据生成区分 depth f=585 与 RGB f=525，DA3 输出 RGB 网格却用 K585）；不据此宣称全链闭合，不按 RR 选内参。
- 非正交 manifest 位姿导致 GT self-RRE：named6 .35–.92°、ind12 0–1.19°、SN12 0–.068°；主协议不改，只审计记录（非同定加性底噪）。
- 原始 ID 保留：raw z-buffer 改为按 `(pixel,z,id)` lexsort 显式唯一 winner；与 reference 深度 max diff 0；深度 vs winner z <5e-7；结构点有效原始 ID 100%。**X_t 改用原始 `Q[pid_t]`**；raster surrogate 差 c91d 中位 5.85mm/P95 10.97mm/max 13.54mm；9766 点对应 8784 唯一 ID。
- 源 DA3/GT 深度比中位 .73–1.05（named6）、.90–1.16（ind12）、.97–1.04（SN12），说明绝对深度不可靠；因此 proxy 深度通道只使用尺度不变 Pearson(log z, log D_s)。
- ScanNet 前 12 对中 `pair_06ea704a…` GT 对齐中位距离 0.1683m（总体 0.0163m），单列异常，不混总中位。
- 修正审计/正确性断言见 `output/freereg_swapview/correctness_global_proposal.json`：ID 碰撞/同 z tie、masked NaN 插值、边界 deposited mass 连续、法向抵消连续、scalar=batch=0、原始 ID/坐标一致、GT token 隔离、pose roundtrip=0，全部通过。

## 2. 方法（修正后冻结配置）

- 固定源场：源 DA3 D_s/K=585 → 共享 D1–D3（stride=4，不填洞）→ `E_s,N_s,logD_s,conf_s`。
- 目标结构点：目标云 Q 在目标相机 raw z-buffer(r=2, no fill) → D_t + 原始 winner ID；D1–D3 → 连续边权 `w_t`、法向 `N_t`、原始点坐标 `X_t=Q[pid_t]`（`pid_t` 非法直接报错）。
- 候选 `T_s2t`（source→target，与 D4 同 rotvec[-π,π]³+t[-2,2]³；无 scale）：`T_c2i=inv(T_s2t)`；连续 `front=0.5(1+tanh(z/.05))`、`facing=0.5(1 - dot(n_t_s,ray))`，`w_eff=w_t*front*facing`。
- 通道（无数据阈值分类）：
  - edge：零延拓双线性 splat（deposited mass 连续）→ σ=2 blur → centered soft Dice 对标 E_s，乘自身支持 `rho_e`；
  - depth：masked normalized 双线性采样 `logD_s`，加权 Pearson(log z, logD_s) × 固定方差阻尼 `tau=.1`，乘自身支持 `rho_d`；
  - normal：masked normalized 采样 `N_s`（平滑正则 `NORMAL_EPS=.01`），有向平均 dot（**无 0.5 基线**），乘自身支持 `rho_n`；
  - `score=full=edge+depth+normal`；等权、所有固定正则披露：stride4/radius2/σ2/conf_ratio3.5/front_eps.05/tau.1/normal_eps.01。facing 仅连续朝向近似，不等于全云逐 pose z-buffer 可见性。
- 搜索：8 个独立 DE runs，pop=60，maxiter=23，均匀 SO(3)+均匀 t∈[-2,2]³，`best1bin`，无 identity/near-identity、无 D4/D5 初始化；固定代数不早停；每 pair **11,520** 次目标评估（D4 归档实测 11,795，少 2.3%，预算近似并披露）；候选 13 槽；每 run 1 个 best + round-robin 次优（无距离阈值去重）；全 11,520 pose 轨迹保存 NPZ。
- 不做任何训练、不使用 GT（仅离线评估/轨迹归因）、无 RoMa/FreeReg 分支缓存。
- 注意：固定场 proxy **不等于** `D3(render(TQ))`；ScanNet 551 之前的验证针对的是逐候选重渲染重算，不能外推到本 proxy。

## 3. 同预算 / 同选择器对照（固定 dev56，官方 return-freereg env）

| 池 | 槽位/唯一 | D5 宏 RR / bad | F1 fixed-ref 宏 RR / bad | RRE mean/med（D5；F1） | RTE mean（D5；F1） | pool RR1 / near |
|---|---:|---:|---:|---:|---:|---:|
| D4 原池 (seeds0,1) | 13 / 13 | **.3214** / 46 | **.3571** / 45 | 5.77/5.43；5.78/5.37 | .216；.204 | 29/56；46/56 |
| Global-only | 13 / 13 | 0.0 / 56 | 0.0 / 56 | 97.09/94.13；84.39/77.54 | 1.568；1.584 | 0/56；1/56 |
| D4 blocks merged (0,1)+(2,3) | 26 / 25 | .3036 / 44 | .3571 / 44 | 5.78/5.15；5.76/5.21 | .214；.200 | 33/56；48/56 |
| D4 + Global | 26 / 25.98 | .3214 / 46 | .3571 / 45 | 5.77/5.43；5.78/5.37 | .216；.204 | 29/56；46/56 |

- D4 block2 是独立的完整 seeds=(2,3) 块（13 槽，配置相同）；合并两块的唯一姿态平均 25；`d4_plus_global` 唯一 25.98（有重复/identity）；F1 fixed-ref 旧候选顺序检查最大差 **0.0**。
- 主比较（同 26 槽、同总预算近似）：
  - `d4_merged` vs `d4_plus_global` D5：W2/L3，p=1.0；RR .3036 vs .3214；bad 44 vs 46。
  - F1：W2/L2，p=1.0；RR .3571 vs .3571；bad 44 vs 45。
- Global 候选未进入任何选中：`d4_plus_global` 的 D5/F1 与 D4 原池逐对完全相同（W/L 0/0）；Global-only vs D4：D5 0W/18L p=7.6e-6，F1 0W/20L p=1.9e-6。
- 额外 D4 块 vs 原池：D5 RR .3214→.3036（W2/L3），bad46→44；F1 RR .3571→.3571（W2/L2），bad45→44；无稳定 RR 增益。
- F1 vs D5 在原池：W2/L0 p=.5，RR .3214→.3571/bad46→45（与之前 dev56 重现；小样本不显著）。

## 4. named6 极端失败 sanity & 轨迹归因

- `output/freereg_swapview/eval_global_named6_full.json`、`trajectory_named6_full.json`、`global_named6_full.json`。
- D4/D5、F1、source、fixed_field 选中 RR 全 0/6，bad 6/6；Global-only pool RR1 0，near 0；d4_merged pool 1 RR1（unique25）但未被选择；G-only 轨迹 0 RR1（69,120 pose）全 unvisited。
- dev56 `trajectory_ind56_full.json`：56/56 `unvisited`（0 visited-RR1、0 retained-RR1、0 selected）；visited minRRE 中位 3.75°、minRTE 中位 .123m，但二者不同姿态且完整点云 RMSE≥0.1；near-diagnostic 仅 1 对。

## 5. 控制 / 消融（named6 固定诊断集，同 B=11,520/对，同 13 槽/轨迹）

输出 `global_named6_{source_shuffle,weight_perm,random,edge,depth,normal,no_support,support_only}.json`、`eval_global_named6_*.json`、`trajectory_named6_*.json`；全部 0 错误、13 唯一槽/对。所有控制/消融 Global-only pool RR1=0、near=0、D5/F1 选中 RR=0/6、bad=6/6；加入 D4 后 `d4_plus_global` 池也 0 RR1；轨迹 6/6 `unvisited`（0 visited RR1）。

| 配置 | Global pool RR1 / near | D5 / F1 RR | best RMSE 中位 | 轨迹 visited RR1 |
|---|---:|---:|---:|---:|
| full（主） | 0 / 0 | 0 / 0 | .984 | 0/6 |
| source_shuffle（联合置换全部源场） | 0 / 0 | 0 / 0 | 1.421 | 0/6 |
| weight_perm（仅置换 target 边权，几何保留） | 0 / 0 | 0 / 0 | .859 | 0/6 |
| random（B 均匀姿态伪 run 同配额） | 0 / 0 | 0 / 0 | .792 | 0/6 |
| edge-only | 0 / 0 | 0 / 0 | 1.715 | 0/6 |
| depth-only | 0 / 0 | 0 / 0 | .873 | 0/6 |
| normal-only | 0 / 0 | 0 / 0 | 1.245 | 0/6 |
| no_support | 0 / 0 | 0 / 0 | 1.679 | 0/6 |
| support_only | 0 / 0 | 0 / 0 | 1.604 | 0/6 |

说明：`edge/depth` 消融仍通过 facing 隐藏使用法向朝向权重；`no_support` 仍保留 front/facing 仅去掉外层支持门；`weight_perm` 保留深度/法向几何；因此不能外推为全信息破坏/全通道无支持对照。所有配置在 named6 均未找到 RR1，负对照与主配置同结果；这支持“盲搜索未访问”，不支持某通道有额外正贡献。

## 6. 已确认的问题与不宣称

- 不宣称“整个关联机制不可能”：仅证明当前盲 DE 多起点+该 proxy 在 11,520 预算下没有访问任何 RR1 盆地；SO(3) 上 5° 球体积小、均匀联合命中概率低（评审计算联合 5°/0.1m 约 2.7e-5），但局部未访问≠机制不存在。
- 不宣称相机链全闭合（P0 仍开放）、不宣称 fixed proxy 与 `D3(render(TQ))` 等价；不宣称独立确认（named6/dev56 都是开发固定样本，且 dev56 已多次用于前序选择）。
- 轨迹保存了每个评估 pose（NPZ），可复核无访问；未跑第二同预算机制对照（4 runs DE + 16 起点 local poll），未改默认 pipeline/缓存。
- 关键实现修复（本轮）：原始坐标 `Q[pid_t]`、确定性 ID z-buffer、连续 support/插值/法向正则、断言式正确性、固定分母评测/完整性校验、固定参照 F1、轨迹归因。

## 7. 下一步（建议，未经确认）

按评审优先级，转向 **结构先验多起点**（软法向分布/软平面责任度生成多个旋转假设，再对每个旋转生成多个平移假设，最后统一用修正后 proxy 做连续 refinement；固定保留部分全域提案、每 pair 同一机制、弱平面/大视角困难对继续纳入主评测）。若该方向仍不能解决这些 pair，则如实结束该方向；不再继续调盲 DE 步长/阈值/proxy 通道权重。
