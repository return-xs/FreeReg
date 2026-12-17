# freereg_biedge：双向跨模态结构边（P0 修复 + 后续 P1）

对应最终方案：`idea-stage/FINAL_PROPOSAL_20261215_bidirectional_edge.md`
修复前/后对比 notebook：`idea-stage/biedge_repair_before_after.ipynb`
构造脚本：`idea-stage/figures/build_biedge_repair_notebook.py`
证据输出：`output/freereg_biedge/`

## 当前实现（P0）

- `baseline_fixes.py`：中心化点 Kabsch、未中心化方向 Wahba、Sim(3) Umeyama、identity 饱和审计、非相邻大基线 split manifest（dev 3 / test 5）、缓存读取；合成测试 + `baseline_audit.json`。
- `edge_depth_v2.py`：不跨遮挡的局部孔洞修复（其余 unknown=0）；valid-aware 25px moment 法向；clean depth plane-label boundary 主骨架；噪声自适应 roughness gate；crossing-number 真 junction；KDTree 断边桥接；trimmed-PCA 线段拟合；统一 C/B 边 schema + 有限交点/junction 角点。
- `global_scale_pose.py`：无 ds/dt≈1 假设的角度兼容、成对距离比 `ds/dt` 样本、多峰平滑密度尺度估计（保留多峰）、稀疏兼容图 + 定预算 RANSAC/Umeyama 全局 H 假设。
- `eval_protocol.py`：仅 GT 的独立评测（官方 RR 20°/0.5m，弃配计失败；IR 0.15m+15°；RRE/RTE/IR/FPS 汇总）。
- `sparse_target.py`（P0-4）：用原始 sparse target 点云验证/精化 dense-derived target 边：3D 管道（r=3cm）+ raw 局部法向/平面兼容 ≥0.7原始点支持数、沿边长度覆盖率、原始像素祖先 `raw_px_ids`、raw 点 PCA 几何精化；`raw_verified` 只给有 ≥4 原始点且覆盖率 ≥0.25 的边。未验证边保留但标记 low-support，P1 merge 只把 raw_verified/raw_px_ids 当可验证原始证据。

## 结果摘要（pair1 诊断）

| 指标 | source OLD | source NEW | target OLD | target NEW |
|---|---|---|---|---|
| skeleton px | 9856 | 11158 | 15324 | 3089 |
| components | 21 | 14 | 26 | 29 |
| finite edges (B/C/P) | 41 (22/19/0) | 61 (40/11/10) | 46 (28/18/0) | 48 (30/18/0) |
| median edge length (m) | 0.37 | 0.16 | 0.32 | 0.11 |
| corners | 5 | 14 | 2 | 6 |
| time (s, edges+corners, conda py3.8) | 4.90 | 4.77 | 2.29 | 0.85 |

> 2026-12-15 Codex 评审后补修：评测接口、raw provenance、合法遮挡边、per-pair 内参、加权 Kabsch、速度热点。详见 `idea-stage/P0_AUDIT_FIXES_20261215.md`。target NEW 的 44 条边全部落在上游 dense 补全区域（median raw support 0.0），标 `completed_upstream`，P1 merge 不能当独立票。

合成深度修复：old 把遮挡带 26 个跨边孔误填（最大误差 1.19m）；new 遮挡带只填 12 个平面一致小孔、91 个保留 unknown、填充最大误差 0.01m；20×20 大孔 0/400 填充、400/400 unknown。平行平面遮挡反例旧 0 边 → 新 1 条 B 边。
尺度/位姿合成：单尺度 ratio 1.389 → peak 1.372，恢复 scale 0.724（真值 0.72），RRE 0.602°，RTE 0.015m；双峰保留 2 峰。

## P0-4 稀疏 target 点云验证（pair1）
pair1 target 原始 `10.depth.png` 只有 11,312/307,200 = 3.7% 有效像素；上游 dense 补全改写了 2,233 个原始有效像素 >15cm。对 dense-derived target 48 条边做原始点云管道验证/精化：
- raw-verified：10/48（C 9/18、B 1/30、P 0；P 类型暂不认证）
- 有 ≥4 原始点：19/48；normal_consistent：29/48；几何精化：4/48
- shuffled-depth 3-seed 控制 verified=[0,0,0]（destroys geometry）vs 真实 10
- 目标角点 raw 支持：5/6 verified（radius 5cm, ≥3 pts）
- 冻结 dev split 3 对 target 诊断（原始有效 3.9–6.3%，dense 改写 761–8535 个原始有效像素 >15cm）：verified 42/158 = 26.6%，refined 18；每对 ~0.9–1.2s。
- 15px 圆盘/40px 圆盘边缘均无穿圆心假线（max dist 1.2px）；20°折棱判为 C；同平面伪 C 不通过 type 校验。
图：`idea-stage/figures/biedge_repair_p04_target_sparse.png`
失败分支（已记录、不采用）：`sparse_target.reconstruct_target_from_raw` 用 per-label 原始点平面重建 target 深度（12 平面/8290 raw points/30,477 unknown），与 dense 基线相比出现面内梯度/纹理伪影、B 边仅 10 条，不如 dense 候选+原始点验证；保留为诊断代码。

## 尚未完成

- P1 两条跨模态分支（T→S / R→T）与 ancestry 去重 merge 的真实解码器尚未实现。
- 全流程 FPS 仍未达预算（当前 source 边提取 ~4s/pair）。
- 多 pair 定量评测（当前仅 pair1 诊断 + 合成测试）。

## P1 v1：双向跨模态结构边相互优化（2026-12-15）

- `cross_modal_loop.py` / `run_cross_modal_loop.py`：条件模式 H=A臂粗位姿下实现 Branch T→S（source SAM3 轮廓经 target 几何验证 + RGB 梯度 r_loc）与 Branch R→T（source prior boundary 渲染到 target、source-aware 背景标签合并、近层 raw 平面 + 背景 dense 混合深度、B/C/P 过滤与角点重建），固定 2 轮。
- 文档：`idea-stage/CROSS_MODAL_LOOP_20261215.md`；notebook：`idea-stage/cross_modal_loop_result.ipynb`；图：`idea-stage/figures/cross_modal_loop_result.png`。
- v1.1（Codex 评审后）：消融 B0 单侧 111/47J；B1 固定背景 hybrid 75；B2 +source merge 92；B3 full 55 边(B23/C24/P8)/23J；深度离线 <=5cm .852→.880 全部来自 B1 固定背景替换；source 先验当前只影响边筛选/合并。T→S status: table/chair/desk/monitor verified，whiteboard depth_consistent_no_boundary(source-only)，bottle not_visible。耗时 3.65s+pose 0.33s。
