# P0 基础修复：Codex 评审后的补修（2026-12-15）

评审：Codex MCP / gpt-6-astra / reasoning max，thread `01a27823-adc4-75f0-8c48-0ebe5459a1c3`。
结论：首轮 P0 **暂不通过验收**；以下为逐条修复与证据。对比 notebook：`idea-stage/biedge_repair_before_after.ipynb`。

## 1. 评测接口（阻断）
- `eval_protocol.pose_metrics` 现对 `T=[[sR,t],[0,1]]` 做 SVD 极分解，先分离 s 再算 RRE。自检：
  - `s=0.72, R=I` → RRE 0°，RR True（旧实现 54.55°/RR False）；
  - `s=1.5, R=45°` → RRE 45°，RR False（旧实现 0°/RR True）。
- `corr_is_true` 拒绝 NaN/Inf、非 3 维/非单位方向；方向做归一化。
- `summarize_records` 支持 `expected_keys` manifest 完整性（missing/extra/duplicate）；raw/final 必须显式键，缺失抛错；IR 同时给 micro 和 macro；缺失 timing 不再当 0 秒；输出 timing_complete。
- 与仓库同名指标的关系：`IR_micro/IR_macro` 是本轮结构对应诊断指标，不冒充旧 IN/FMR；旧指标定义不同，不直接横向比较。

## 2. 输入 provenance（阻断）
- pair1 target 的 `dense.depth.png` 是上游 `fill_in_fast` 补全结果：raw `10.depth.png` 仅 11,312 有效像素（pair1 target=10），dense 304,834；上游补全改变了 2,233 个原始有效像素超过 15cm。
- `extract_edges_v2(..., raw_valid=...)` 现记录每条边 `raw_support_frac` 与 `provenance`：`observed_raw` / `completed_upstream` / `completed_bridge`。
- pair1 target NEW 的 37 条边全部为 `completed_upstream`（median raw support 0.0），不得在 P1 merge 中当独立观测票；source 60 条为 `observed_raw`。
- 修孔只允许 invalid 连通域 ≤48px；新增 20×20 大孔测试：填充 0/400，unknown 400/400。
- 桥接检查整条路径：所有中间像素必须 valid，且深度与端点线性插值差 ≤ max(0.10, 0.08·min(d1,d2))；不再只看两端。
- 角点：有限段外推 margin 0.35m→0.08m；junction 附着边必须落在线段 ±0.08m 内，邻域 0.16m→0.10m。

## 3. 合法遮挡边被删（高）
- `label_boundary_fast` 不再先删法向夹角<8°的边界；B/C 在分类阶段由深度跳变与法向二面角决定。
- 平行平面最小反例（2m/4m 两平行面）：旧 0 条边；现 1 条 B 边（skeleton 355px）。B 分支 3D 拟合只取遮挡边界近侧点，避免前景/背景点混在同一条线。
- Notebook 不再把未进入 `combined` 的 `n_sk` 画成绿色“实际边”；现按 skeleton B vs C/P 着色。

## 4. 几何与调用链（高）
- 新增 `load_camera_intrinsics`：source 用 `rgb_intrinsic.txt`（fx 1170.188, cx 647.75），target 用 `dpt_intrinsic.txt`（fx 577.87, cx 319.5）；pair1 notebook 已替换硬编码 `C.K_S/K_T`。
- `kabsch_points`/`umeyama_points` 改为加权质心；零权点不再影响旋转。
- `global_hypotheses` 内点距离门统一到 target 米制（不再除以 s）；精化后重新验证尺度峰区间，避免精化跑出允许范围。
- 旧 E0b 基线调用链尚未改动，只新增正确工具；历史 E0b 数字仍按已修复说明失效，不能复用。

## 5. 性能（高）
- `filter_and_classify_boundary` 的 4 次 `nanpercentile/nanmedian` 改为 9 样本排序的向量化 order statistics；pair1 source 4.10–4.16s→3.09s，target 2.11s→0.79s（conda py3.8；同口径含角点，不含平面拟合/DA3）。
- 仍未达全流程 FPS 预算，且未计 DA3、平面标签、两分支渲染、merge；不得宣称达标。

## 仍存在的风险
- target 边全部落在上游补全区域，raw 支持极低；P1 必须继承原始支持，不能重复计票。
- pair1 source NEW 骨架 11,158px / 14 分量 / 60 边 / 28 角点；target 3,089px / 29 分量 / 37 边 / 9 角点。角点仍有噪声/过检可能，未做结构真值标注。
- 多峰尺度在 pair1 新角点上仅 217 个样本，分布不稳；合成单/双峰测试通过，但不能当真实场景证据。


---

# 第二轮 Codex 复审后的补修（同一日）

第二轮复审结论仍为 P0 不通过，指出：manifest 只告警不约束分母、abstain/矩阵合法性/raw pose 未分离、空对应 IR 口径、桥接 raster 与实际画线不一致、global 精化失败仍导出陈旧内点、内参缩放未生效、quantile 语义改变、B 近侧拟合会输出背景边及矩形对角线、provenance 在拟合前统计。以下逐条修复：

1. **评测严格化**
   - `summarize_records` 默认 `strict_manifest=True`：必须给 `expected_keys`；缺失计失败；重复/额外记录抛错；不再只告警。
   - `status`/`abstain` 覆盖 `T`（abstain=True 即使 T=GT 也计失败）；`pose_stage='raw'` 读 `raw_T`，缺失即弃配。
   - 矩阵合法性：检查末行 `[0,0,0,1]`、det>0、奇异值比 ≤1.02；拒绝 reflection/anisotropic affine。
   - 方向字段只要声明就必须两侧都有效；负时间使 `timing_complete=False`。
   - IR 同时报 `IR_micro`、`IR_macro_all`（空对应=0）、`IR_macro_nonempty`、`IR_coverage`、`formal`。
2. **桥接 raster 一致**：先用 `cv2.line` 生成实际路径像素，再对同一像素集检查 valid + 沿距离参数的线性深度一致；unknown 反例 `[41,41]` 不再被桥接。
3. **global H**：精化后不足 3 内点直接拒绝该假设；最终基于最终位姿重新计算内点与 score，不再导出陈旧内点。
4. **内参**：`load_camera_intrinsics` 按实际图像分辨率对 1296×968 / 640×480 标定做缩放；前半分辨率测试 fx 585.094 正确。
5. **分位数**：恢复线性插值分位数语义（与 nanpercentile 一致），保留向量化速度。
6. **B 边前景归属与几何**
   - `filter_and_classify_boundary` 返回 `fg_map`：按两侧 side median 与像素自身深度确定可见前景侧。
   - B 分支拟合前把分支路径 snap 到 ≤2.5px 内的前景边界像素，再拟合这些前景 3D 点；前景不足则跳过，**不再回退到背景/全部点**。
   - 用有序路径 + 45° 转角切分（`_ordered_paths` / `_split_path_at_turns`）避免闭环 PCA 拟合出对角线。
   - 合成矩形：4 条 B 边、全部 2m 前景、线段投影中点到真实边界最大距离 1.04px；左右/上下交换前景位置后仍输出 2m 前景边。
7. **provenance 按实际拟合内点统计**：`_ransac_segments` 返回 inlier 索引；每条边记录 `fit_px_ids`（≤512）与 `ancestry_px`，`raw_support_frac`、`provenance` 由实际拟合像素计算，不再用整个分支的预统计比例。

## 环境与复现
- 正式 notebook 在 `conda run -n return-freereg`（Python 3.8.5）执行，耗时 29.5s。
- 最终 pair1 诊断：source NEW 11,158px / 14 comp / 60 edges / 28 corners / 3.09s；target NEW 3,089px / 29 comp / 37 edges / 9 corners / 0.79s；pair1 新尺度分布样本 5,115（不再是不稳定的 217）。
- 仍未完成：P1 两分支与 ancestry-dedup merge；全流程 FPS（未计 DA3/平面/分支/merge）；多 pair 定量评测；仍无角点结构真值标注。


---

# 第三轮 Codex 复审后的补修（同一日）

第三轮复审仍判不通过，指出 3 项阻断（多段 inlier 索引未映射回原数组、默认路径本地填孔被标 observed_raw、512 ID 截断破坏 ancestry）与若干高/中项。已修复并加入 notebook 回归断言：

1. **多段 inlier 索引**：`_ransac_segments` 返回 `ia[inl]`（原数组索引），notebook 用 x=0/0.2 两段回归验证第二段 inliers 落在 x=0.2。
2. **逐段 provenance**：默认（无 raw_valid）时 `raw_ok = valid0 & ~filled`；逐拟合段统计 `raw_support_frac`、`local_fill_frac`、`bridge_frac`，provenance 分为 `observed_raw` / `completed_local_fill` / `completed_upstream` / `completed_bridge`。本地单列填孔反例输出 `completed_local_fill`（raw 0.0 / fill 1.0）。
3. **无损 ancestry**：移除 512 截断；保存完整 `fit_px_ids`、`raw_px_ids`（仅原始支持像素）与 `ancestry_ns`（view/modality 命名空间）；`ancestry_px` 只作计数。400px/800px 边界回归验证 ID 数等于真实支持数。
4. **闭环几何**：`_split_path_at_turns` 改为局部转角 >50° 或累计转角 ≥45° 切分；圆盘反例输出 5 条 B 边，端点和中点距真实边界最大 1.20px（旧实现 4 条穿圆心假线）。
5. **C/P 分离**：非 B 分界仅在 `ev_label >= 8°` 或 `ev_normal >= 10°` 时标 C，否则标 P；整图同法向但标签分界的反例输出 P。
6. **尺度端点峰**：`scale_peaks` 额外检测区间两端单侧峰；强端点 0.31 + 内部 1.2 反例现同时返回 `[0.31, 1.2]`。
7. **评测/几何中项**：5 字段单侧方向判 False；相似 GT 位置用 `sR`、方向用 `R`；加权 Umeyama 权重归一化（全 1 与 1e-12 权重均恢复 0.73）；`angle_tol` 传入 `compat_scale`（tol=1 拒绝 20° 失配，tol=25 接受）。

最终 pair1 诊断（conda py3.8.5，29.0s 执行）：source NEW 11158px / 14 comp / 62 edges (B33/C12/P17) / 21 corners / 3.04s；target NEW 3089px / 29 comp / 44 edges (B23/C11/P10) / 8 corners / 0.79s；target 44 边全部 completed_upstream、median raw support 0.0。source 62 边全部 observed_raw。

仍未完成：P1 两分支与 ancestry-dedup merge；全流程 FPS；多 pair 定量评测；第四轮复审未做。

---

# P0-4 稀疏 target 点云侧优化（2026-12-15）

流程图（写码前）：`idea-stage/figures/sparse_target_pipeline.png`
代码：`experiments/freereg_biedge/sparse_target.py`
Notebook：`idea-stage/biedge_repair_before_after.ipynb`（P0-4 节，conda py3.8.5，32.9s 执行）

## 动机
pair1 target 原始 `10.depth.png` 只有 11,312/307,200 = 3.7% 有效像素；上游 `dense.depth.png` 由 fill_in_fast 生成，改写了 2,233 个原始有效像素 >15cm。target 侧边完全来自 completed_upstream，不能直接当原始证据。

## 尝试 1（失败，不采用）
`reconstruct_target_from_raw`：保留上游 dense 平面标签作为空间分组，仅用 raw 稀疏点拟合每个 label 的 3D 平面，再射线-平面求交重建 target depth。
结果：12 平面 / 8,290 raw inliers / 30,477 unknown；重建图出现面内梯度/纹理伪影，B 边仅 10 条（dense 基线 23 条）。放弃替换 dense，函数保留作诊断对照。

补充失败对照：把 `dense` 中 raw valid 像素直接替换成 raw 值（per-pixel raw anchoring）再提取，pair1 边数 44→22、verified 27→16，0578 dev 36→9、verified 23→6（稀疏 raw 的逐像素噪声打断平面标签/法线连续性）→ 不采用。

## 尝试 2（采用）
`verify_edges_with_raw`：对 dense-derived target 边做原始稀疏点云验证与精化：
- 3D 管道 r=3cm，沿边 8-bin 覆盖率 `raw_coverage`、`raw_support_pts`、`raw_px_ids` 原始像素祖先；
- ≥4 原始点且方向差 ≤15° 时用原始点 PCA 重拟合端点，端点外扩不超过 8cm；
- raw 点局部法向/平面兼容：对原始点 kNN(16) PCA 估计法向，要求局部平面 rms≤3cm 且 `|n·u|≤0.5` 的点占比 ≥0.5；
- `raw_verified = raw_support_pts ≥ 4 且 raw_coverage ≥ 0.25 且 raw_normal_consistency ≥ 0.5`。
pair1：44 边 → raw-verified 23（P 8/10、C 9/11、B 6/23），≥4 raw pts 33，normal_consistent 29，refined 20；shuffled-depth 3-seed 控制 verified=[2,4,4]（mean 3.3） vs 真实 23；low-support/normal 不一致边保留但标 `raw_verified=False`。
冻结 dev split 3 对：verified 42/158 = 26.6%，refined 18，每对 ~0.9–1.2s；原始有效率 3.9–6.3%，dense 改写原始像素 761–8,535 个 >15cm。

## 仍存在风险
- 已加入 raw 点局部 PCA 法向/平面兼容检查；仍可能受 kNN 跨表面/重复结构影响，P1 仍需与两侧平面法向显式对齐。
- 90% 级别验证不代表边语义正确；仍需多 pair 定量/角点真值标注。
- 全流程 FPS 尚未计 DA3/平面/分支/merge。
