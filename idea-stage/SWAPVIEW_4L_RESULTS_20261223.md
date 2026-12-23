# SwapView-4L 冻结池实验结果（2026-12-23，F0 raw；开发诊断，非确认）

## 0. 结论先行
- 已实现 4 似然（`orig` / `srcview` / `tgtview` / `crossswap`）与全部 15 个非空等权 log 子集；“crossswap”为原始 ID 锚定 3D 固定质量/固定分母（400/400 固定样本，F0 raw 无填充），无训练/无阈值/无 GT 进选择。
- **本轮 F0 冻结池结果不支持把 crossswap 纳入默认，也没有任何子集在全部三个冻结池上稳定优于 orig**：
  - 56 对首池：`orig+srcview` RR `.3036` vs `orig` `.2857`（脚本生成 paired W/L/T = **2/1/53**，+1 对），但 RRE/RTE/bad 略差（5.959/5.783, .2164/.2122, 49/48）；`orig+srcview+tgtview` RR 与 orig 持平（`.2857`；W2/L2/T52，RRE 5.853、RTE .1991、bad 46）；4L `orig+srcview+tgtview+crossswap` RR `.2679`（W2/L3/T51）；`crossswap` 单独 `.0536`（W0/L13/T43）。
  - 4 对 v3 完整池（候选数 37/36/37/37，共 147）：`orig` RR `.5000`（RRE 3.090、RTE .1179）；3L 子集 `.5000`（RTE .1037、bad 3）；`orig+srcview` `.2500`；4L `.2500`；`crossswap` `.0000`。
  - 7-scene 7 对诊断：所有子集 RR 均 `.1429`，但误差分化：3L RRE 5.080、orig+srcview RRE 5.292、orig RRE 6.576、4L RRE 9.452、crossswap RRE 9.746。
- 该实验是**冻结候选池离线比较**，不是各子集自行 D4 搜索后的端到端结果；7S/dev56 均为已见开发诊断，非独立确认。三组样本非独立：4 对与 7 对均包含在 56 对中，总计仅 **56 个唯一 pair**；排除 dev56 两侧已见序列后 7S 独立样本仍为 **0/2629**。**当前不改默认配置**。
- 局部 GT-vs-near-wrong（§3.3）显示：F0 crossswap 在 1344 个近错姿比较中仅 .603 偏向 GT，0/56 对使 GT 高于全部 24 个近错姿；planarity/directed 同样无改善。
- 变体控制（§3.2）显示：在 normal 方向 / planarity 权重 / 固定样本密度 / kNN 变化下，crossswap 单独 RR 仅 .0536–.1071、RRE ≥13.3，全部远弱于 orig .2857/5.783，仍未改变当前结论。
- 详细分解/控制（§3）显示：crossswap 相对 orig 的选中候选，总分平均升 +.225，其中可见质量（visibility mass）升 +.458、条件几何核降 −.233；crossswap 排序明显受可见质量支配，几何条件 kernel 本身也不优于 orig。这只说明**当前 F0 实现/配置失败**，不否定“交换场互一致”机制；也不得据此宣称机制无效。

## 1. 实现、评审修复与单测
- 目录：`experiments/freereg_swapview_4l/`（复制 `pipeline/`）
  - `swap4l_common.py`：`FourLLEngine`（旧 raw 观测核的前三项 + 原始 ID 锚定 3D `crossswap`）；视图/子集工具；F0 无填洞。
  - `run_4l_frozen.py`：冻结池逐候选评估 4 视图、离线统一指标、15 子集选择与标准汇总；固定分母（包括输入/运行 error row 与缺失 pair）；自动生成各子集相对 orig 的 paired W/L/T 与逐 pair 选中候选。
  - `decompose_crossswap.py`：将 `logL_cross = log(f_t f_s) + log(mean_visible_kernel)` 分解为可见质量因子与几何条件核因子（纯诊断）。
  - `controls_crossswap.py`：在冻结池上比较 `orig / cross_full / cross_vis_only / cross_vis_t_only / cross_vis_s_only / cross_kernel_only` 六种 GT-free 选择器（纯诊断，无阈值）。
  - `test_swap4l_units.py`：**20/20 PASS**：上述全部边界，加上 normal/planarity 变体路径、`evaluate_crossswap_only` 与完整 `evaluate` 的 crossswap log 一致（`<1e-12`）、有向/无向反向法向差异、planarity NaN/全零/极小正权重无 floor 与状态合同。单测等价性使用合成 200 样本/k16/单个位姿，并不覆盖全部真实候选；Codex 评审另对首个真实 pair 的 9 设置×13 候选=117 组核对 full/fast 落盘误差为 0（非全部 728 候选重跑 full）。
- 流程图：`idea-stage/figures/swap4l_flow.png`（`draw_swap4l_flow.py`）。
- 输出文件：
  - 首轮：`output/freereg_swapview_4l/frozen_{56_initial,4_v3,7_v3}_4l.json`
  - 修复后首轮重跑：`output/freereg_swapview_4l/frozen_{56_initial,4_v3,7_v3}_4l_fix.json`
  - 第二轮评审修复后最终重跑：`output/freereg_swapview_4l/frozen_{56_initial,4_v3,7_v3}_4l_fix_v2.json`（与首轮所有子集 RR/RRE/RTE/bad 逐项一致，diff=0；新增 `meta.ids/scene_by_id`；旧文件保留历史）
  - 分解：`output/freereg_swapview_4l/crossswap_decomposition_56.json`
  - 控制：`output/freereg_swapview_4l/crossswap_controls_56.json`

### 1.1 对 Codex 4L 评审的逐项处理（诚实边界）
1. **数值稳定**：`crossswap` 改为 log-domain 逐对 log-kernel + logsumexp；正常数学下空可见或全零结构权重返回 `-inf`，远场非空返回有限极负 logL（`cross_L` 可下溢为 0，但 `cross_logL` 保留）；NaN/非有限/渲染异常显式记入 `view_errors` 与 `cross_status`（不再误报 `ok` 或静默排除 NaN 权重）。planarity 用 `np.log(w)` 仅对正权重取 log、零权重 mask 为 `-inf`，**无权重 floor**（移除 `maximum(w,1e-300)`）。加回归单测。
2. **失败分母/异常隔离**：runner 保留输入 error row/运行错误 row/无有限候选 row 作为固定分母失败；单个 view 的渲染/核异常只把该 view（及依赖它的 crossswap）置 `-inf`，不清空其他视图；`view_errors` 与 `cross_status` 显式区分 `ok / empty_visibility / zero_structural_weight / nonfinite / exception`；仓库单测直接覆盖 zero_structural_weight 与 exception 的 full/fast 一致，评审另补测空可见/非有限等状态。
3. **固定分母的保证范围**：只保证**固定几何、属性、质量、采样及固定分母**时删除/遮挡非负项不升分；不保证重渲染/遮挡揭露/密度变化/重算法向下“节点不变”；前三项仍是 raw 最近邻核，旧反例（删除最近邻可升分）未由固定分母消除；相同 view 观察 `f_t f_s` 也非全序不变量。文档不再作超范围保证。
4. **crossswap 属性/法向合同**：F0 实现为 uniform mass (`w_i=w_j=1`) + 原始点云一次 kNN PCA 本征法向 + **无向 `|n·m|`** 对齐；前三项使用有向 `max(n·m,0)`。已做 normal directed/planarity 权重变体控制（§3.2）：`w_i` 是平面性结构属性，不是校准证据可靠度，也不等于 D3 边缘显著性；crossswap 法向在本征原生相机定向后随 T 旋转，前三项法向从重渲染深度重新估计并朝当前相机定向，directed 只共享 `max(n·m,0)` 代数形式。同一 crossswap log 同时用于 `sel/search` 两个 regime，**不是独立证据**。
5. **相机尺寸合同**：`FourLLEngine` 支持独立 `H_t/W_t` 目标图像尺寸，覆盖 `_swapped_target_in_source/_swapped_source_in_target` 使用各自尺寸，`from_base_engine` 保留已有目标尺寸，并计入额外目标渲染/D1–D3 计数（当前数据两侧均为 480×640；7Scenes 的 K=585 来自 `swapview_common.py` 常量 K7，非 manifest 字段；ScanNet 才从 manifest 读 intrinsics）。元数据显式记录 `K_s,K_t,H_s,W_s,H_t,W_t`。P0 审计支持当前深度网格接口，但上游生成链未完全闭合；DA3 尺度/图间误差仍是属性/可见性诊断项。
6. **W/L/T 与输出**：`vs_orig` 由 runner 脚本生成（不再手工复算）；4 对唯一候选数修正为 **37/36/37/37=147**；`.2679` 的 4L 行与 3L `.2857` 已分开。
7. **F1/F2 尚未实现**：本轮仅 F0。已修正文档冲突——F1 是 fill-for-estimation-only，**不得改变原始 XYZ/ID/质量/原始可见性**，不能直接改善 crossswap 的可见性支持，只能改善已有观测点属性；F2 才允许填充支持进入似然，必须满足 parent-ID 质量守恒等合同。
8. **第二轮/第三轮评审修复**（`review_code_4l_fix_20261223.jsonl` MAJOR REVISION → `review_code_4l_fix2_20261223.jsonl` MINOR REVISION，第二轮两 MAJOR 已关闭；当前三池完整未受影响）：runner 预冻结 `meta.ids` / `scene_by_id`，缺失输入行按原 scene 补为固定分母失败行，修复缺失 scene 宏平均与 `scene=None` 排序；相机 helper/转换路径统一尺寸并保留 `from_base_engine` 目标尺寸；诊断脚本支持单侧空可见、缺 cross 元数据不隐藏 orig、实际样本总数、显式 empty/exception/nonfinite 状态；NaN crossswap 显式记 `view_errors` 而不返回 NaN；全失败打印安全格式化；空 `meta.ids=[]` 明确 ValueError 拒绝；controls 全 error 行保留全部选择器；decompose 区分 exception/nonfinite/empty/missing 并按每行 engine 样本数回退；20/20 单测通过；README/文档同步与 fix_v2 计时口径。
9. **变体实验评审修复**（`review_code_4l_variants_20261223.jsonl` MINOR REVISION）：关闭 planarity NaN 权重静默排除/极小正权重 floor/full-fast 状态不一致；runner 拒绝无 frozen candidates/regimes 的旧 3L 输入，保留冻结候选顺序与 cand_id 不重新编号；`summarize_variants.py` 增加 IDs 唯一性/scene 映射完整/row.scene 一致/meta.n/input 一致/候选数/候选 T 合同校验（56 对、728 候选一致）；流程图修正 `log k1/log k2` 与 `log k = logaddexp - log2`、明确点/法向/可见性依赖 T、补充两臂并标为 post-hoc exploratory、修脚注重叠；文档收紧“normal directed 与 F0”表述与测试覆盖范围。

## 2. 固定候选池结果（F0 raw，统一指标；修复后重跑一致）

### 2.1 dev56 56 对首池（13 候选/对，共 728 候选）
| 子集 | RR | RRE mean/med (°) | RTE mean/med (m) | bad_pose | vs orig W/L/T (RR) |
|---|---:|---:|---:|---:|---|
| `orig` | .2857 | 5.783 / 5.517 | .2122 / .1951 | 48 | 0/0/56 |
| `orig+srcview` | **.3036** | 5.959 / 5.606 | .2164 / .2000 | 49 | **2/1/53** |
| `orig+tgtview` | .2679 | 6.479 / 5.739 | .2262 / .1919 | 47 | 1/2/53 |
| `srcview` | .2679 | 6.435 / 5.804 | .2091 / .1789 | 51 | 1/2/53 |
| `tgtview` | .2857 | 6.328 / 5.715 | .2294 / .1849 | 46 | 1/1/54 |
| `orig+srcview+tgtview` | .2857 | 5.853 / 5.516 | .1991 / .1748 | 46 | 2/2/52 |
| `orig+srcview+tgtview+crossswap` | .2679 | 6.274 / 5.483 | .2112 / .1941 | 47 | 2/3/51 |
| `crossswap` | .0536 | 13.337 / 10.624 | .3682 / .3505 | 53 | 0/13/43 |

- 3L 组合（orig+srcview+tgtview）RR `.2857` 与 orig 持平；4L 组合 `.2679` 下降；orig+cross `.25`；crossswap 单独 `.0536`。
- crossswap 的 `sel/search` 共用同一 log 值（非独立两 regime）。

### 2.2 v3 dev 4 对完整池（候选数 37/36/37/37，共 147）
| 子集 | RR | RRE mean/med | RTE mean/med | bad |
|---|---:|---:|---:|---:|
| `orig` | **.5000** | **3.090 / 2.364** | .1179 / .1253 | 2 |
| `orig+srcview+tgtview` | **.5000** | 3.655 / 3.527 | **.1037 / .1054** | 3 |
| `tgtview` | .5000 | 4.157 / 4.426 | .1325 / .1297 | 3 |
| `orig+tgtview` | .5000 | 4.157 / 4.426 | .1325 / .1297 | 3 |
| `orig+srcview` | .2500 | 4.598 / 4.824 | .0990 / .0791 | 2 |
| `orig+srcview+tgtview+crossswap` | .2500 | 4.770 / 4.426 | .1318 / .1318 | 2 |
| `crossswap` | .0000 | 19.213 / 21.748 | .6471 / .7188 | 4 |

### 2.3 v3 7 scene 诊断（每 scene 1 对；候选 37/对，共 259；macro median=mean）
| 子集 | RR | RRE mean/med | RTE mean/med | bad (of 7) |
|---|---:|---:|---:|---:|
| `orig+srcview+tgtview` | .1429 | **5.080 / 5.080** | .1766 / .1766 | 7 |
| `srcview` | .1429 | 5.248 / 5.248 | .1712 / .1712 | 6 |
| `orig+srcview` | .1429 | 5.292 / 5.292 | .1696 / .1696 | 6 |
| `orig` | .1429 | 6.576 / 6.576 | .1725 / .1725 | 6 |
| `orig+srcview+tgtview+crossswap` | .1429 | 9.452 / 9.452 | .2248 / .2248 | 6 |
| `crossswap` | .1429 | 9.746 / 9.746 | .2450 / .2450 | 6 |

## 3. 同池诊断分解与控件（56 对，F0；不改默认）

### 3.1 crossswap 选中候选 vs orig 选中候选的 log 分解
对 56 对各自选中候选计算 `logL_cross = log(f_t f_s) + log(mean_visible_kernel)`；选中跨越 54/56 对发生变化（仅 2 对同候选）；54 对全部提高可见质量，其中 42 对降低条件几何核、12 对提高：
| 量（crossswap 选择 − orig 选择） | mean | median |
|---|---:|---:|
| Δ log L_cross（总分） | +0.2251 | +0.1910 |
| Δ log(f_t f_s)（可见质量） | +0.4584 | +0.3125 |
| Δ log(mean_visible_kernel)（几何条件核） | −0.2333 | −0.1347 |
- 可见质量平均提高约 `.458`，条件几何核平均下降 `.233`；净总分提高 `.225` 但 RR 下降，说明**可见质量项主导了排序，并可能掩盖几何退化**（与评审复算一致）。固定分母只对齐总质量，不阻止可见性乘积在不同候选中变化。
- 选择器对照（全部 GT-free 选择，GT 只离线评测；下为 56 对 macro RR/RRE/RTE/bad；`kernel_only` 仍使用候选相关可见集合，不是纯几何对照）：
  - `orig`: RR `.2857`, RRE 5.783, RTE .2122, bad 48
  - `cross_full`: RR `.0536`, RRE 13.337, RTE .3682, bad 53
  - `cross_vis_only`: RR `.0000`, RRE 17.809, RTE .4976, bad 56
  - `cross_vis_t_only`: RR `.0714`, RRE 13.622, RTE .3838, bad 54
  - `cross_vis_s_only`: RR `.0000`, RRE 17.809, RTE .4976, bad 56（与 vis_only 选中候选相同）
  - `cross_kernel_only`: RR `.2679`, RRE 14.002, RTE .2789, bad 48（vs orig RR W2/L3/T51）
- 解读边界：单独用可见质量几乎全错；单独用条件几何核仍不优于 orig 且误差更差；`cross_full` 差于两者之一。**因果仍未定**：`kernel_only` 仍在候选相关的可见集合上求条件平均，不能视为已隔离可见性的纯几何对照；“visibility 与 kernel 相对尺度不同导致失败”只是待验证解释，尚未排除法向、结构属性、采样密度、DA3 尺度误差与候选池偏好。这里不调权重/核尺度/阈值补救；只作为诊断，尚需 normals/属性/密度/重渲染 re-anchor 与桥接对照。

### 3.2 crossswap 变体控制（同 56 对/728 候选，独立控制，不调默认）
- 实验前流程图：`idea-stage/figures/swap4l_variants_flow.png`（`draw_swap4l_variants_flow.py`）；实现：`run_crossswap_variants.py`（fast crossswap-only 路径；单测验证与完整 `evaluate` 的 crossswap log 逐候选一致 `<1e-12`），`summarize_variants.py`；输出 `output/freereg_swapview_4l/variant_*.json` 与汇总 `crossswap_variants_summary.json`。
- 所有变体使用同一冻结候选池、同一原始 ID/seed、固定分母 `N_t*N_s`；`summarize_variants.py` 验证 8 个输出的 IDs/scene/候选数/候选 T 完全一致（56 对、728 候选）；只改变 crossswap 的固定属性/采样设置；选择仅用 crossswap log，GT 仅离线算指标；728/728 候选均有限，0 异常。
- 归一化属性：uniform mass；planarity 变体只在原始点上固定一次 `w_i=clip((λ1-λ0)/λ2,0,1)`（直接 log 正权重、零权重排除、**无 floor**），无逐候选重算；density 臂是**同原始 ID 域的嵌套固定样本**（100⊂200⊂400⊂600，同 seed），kNN 12/24/48 在 uniform 权重下只检验法向邻域变化。
- 语义：**planarity `w_i` 是结构属性（偏好局部平面），不是已校准证据可靠度，也不等于原 D3 边缘显著性**；normal `directed` 只与前三项共享 `max(n·m,0)` 代数形式，crossswap 法向在本征原生相机定向后随 T 旋转，而前三项法向从重渲染深度重新估计并朝当前相机定向，估计语义不同。
- 臂来源透明：运行前流程图预列 6 个主臂（directed、planarity、density100/200、kNN12/48；F0 复用 fix_v2）；`density600` 与 `directed+planarity` 是**追加探索臂（post-hoc exploratory）**，已补入图并明确标注。

| 变体（crossswap 单独选择） | RR | RRE mean | RTE mean | bad_pose | RR vs orig W/L/T | RR vs F0 cross W/L/T |
|---|---:|---:|---:|---:|---|---|
| `orig` 对照（原似然） | **.2857** | **5.783** | **.2122** | **48** | — | — |
| F0 crossswap 基线（400/400, k=24, undirected, uniform） | .0536 | 13.337 | .3682 | 53 | 0/13/43 | 0/0/56 |
| normal `directed`（`max(n·m,0)`） | .0536 | 13.337 | .3682 | 53 | 0/13/43 | 0/0/56 |
| weight `planarity`（固定 w_i w_j） | .0893 | 15.461 | .3628 | 52 | 2/13/41 | 2/0/54 |
| `directed+planarity` | .0893 | 18.464 | .3744 | 52 | 2/13/41 | 2/0/54 |
| density 100/100 | **.1071** | 18.315 | .3848 | 53 | 2/12/42 | 3/0/53 |
| density 200/200 | .0714 | 16.214 | .3856 | 53 | 1/13/42 | 1/0/55 |
| density 600/600 | .0893 | 13.989 | .3909 | 52 | 2/13/41 | 2/0/54 |
| kNN 12 | .0714 | 13.563 | .3790 | 52 | 1/13/42 | 1/0/55 |
| kNN 48 | .0714 | 15.770 | .3729 | 52 | 1/13/42 | 1/0/55 |

- 结论边界：normal `directed` 改变全部 728 个分数但 56 个 top-1 选择全部不变（uniform 下最终 RR/误差表同 F0）；planarity 权重使 crossswap 单独 RR +2 对（共 5 对成功）且 RTE 略降，但仍远低于 orig（.2857）且 RRE 更差；`directed+planarity` 与 planarity RR 同但改变 1 对选择（cand7→11，RRE 5.677°→173.821°）；density 100 相对 F0 多 3 对但 RRE 18.3；kNN/density 变化不能稳定接近 orig；所有变体 RR vs orig 均净负（W≤2, L≥12）。这些设置不是“调参追目标”，而是检查 normal/结构权重/采样密度/kNN 邻域假设；仍不能据此否定机制，也尚未完成**专门的重渲染扰动/遮挡揭露/复制 ID/质量守恒/2×2 桥接**对照（本轮每个候选确实执行常规重渲染，但这不等于完成这些专项对照）、F1/F2 与非交叉候选池偏好。

### 3.3 局部 GT-vs-near-wrong 判别诊断（离线，56 对；不作为推理/选择输入）
- 流程图 `idea-stage/figures/swap4l_gtwrong_flow.png`（`draw_swap4l_gtwrong_flow.py`）；脚本 `crossswap_gt_wrong_diag.py`；输出 `output/freereg_swapview_4l/gtwrong_{f0,planarity,directed,density100}.json`。
- 每对在参考 `T_gt=inv(source_pose)@target_pose` 与 24 个确定性近错姿（x/y/z 轴 ±5°/±10° 旋转共 12；x/y/z 轴 ±0.05m/±0.15m 平移共 12）上用 fast crossswap-only 计算 logL；只比较成对 `delta=logL(T_gt)-logL(T_wrong)`，不进入推理/选择、不调阈值。
- 结果（`W/L/T` 为 56 对×每类近错姿总比较数，GT 更高记 W）：
  - F0：全部 1344 个比较 GT 胜率 **.603**（810/1344，mean Δ +.069，median +.043）；**0/56 对**的 GT 同时高于其全部 24 个近错姿；最弱 `trans-5cm` 胜率 .500，最强 `rot-10` .714；`rot+5` .518、`rot-5` .631、`trans+5cm` .601。
  - planarity：GT 胜率 **.592**，0/56 peak；directed：GT 胜率 **.601**，0/56 peak；density100：GT 胜率 **.580**，0/56 peak。
- 解读：当前 crossswap 实现的局部似然仅在约 60% 近错姿上偏向 GT，且没有任何一对形成以 GT 为局部峰的 24-邻居；normal/planarity/density100 变动不改善。该诊断强烈提示当前实现缺乏可靠局部判别力，但它是局部诊断，不能单独否定全局检索/候选池机制；仍不能替代专门重渲染/遮挡/复制 ID/2×2 桥接与 F1/F2 检验。默认未改。

## 4. 成本与限制
- 冻结池 4L 评估（并发运行）：
  - 56 对 728 候选（`_fix_v2`）：wall 108.8s（24 jobs，约 1.94s/pair 批吞吐）；`eval_seconds` 均值 **39.31s** 是该 pair 全部 13 候选累计计算时间（不是单 pair 延迟），`cross_seconds` 均值 **0.361s**，crossswap 组件约占 evaluate 累计耗时 **0.92%**（并发负载近似，不是独立 benchmark）。
  - 4 对 147 候选（`_fix_v2`）：wall **107.25s**（4 jobs）；7 对 259 候选：wall **111.88s**（7 jobs）。
  - 以上是冻结池批处理 wall/组件计时，不是端到端 FPS，也不包含 D4 搜索与候选生成。当前方法属于 **training-free 迭代配准**，不是单次前馈；批 wall ~1.94s/pair、累计 evaluate ~39.3s/pair（13 候选）均非完整端到端 FPS，需后续预算优化。
- 变体控制批 wall：8 个变体各 ~81–102s（48 jobs，含 worker 启动/加载；fast cross-only 路径仍执行两次渲染与 D1–D3；正常路径每对 `n_render=27, n_d1d3=28`，含 13 候选×2 渲染+初始化），不是单 pair 延迟/端到端 FPS。
- 本轮 F0 raw：未填洞；已做 normal/planarity/密度/kNN 变体控制，但未做重渲染扰动/遮挡揭露/复制 ID/质量守恒/2×2 桥接专项控制；未做 F1/F2 填充；未做各子集自己的 D4/D5 端到端搜索；7S 无独立确认集；默认 `config/d1d_default.yaml` 未改。

## 5. 下一步（按评审顺序，未完成前不宣称最终取舍）
1. 已在 §3.2 完成同池 normal/planarity/固定样本密度/kNN 变体控制（均未使 crossswap 接近 orig）；下一步补**重渲染扰动/遮挡揭露/质量复制/2×2 桥接**专项控制（本轮常规重渲染不等于这些对照；区分 F0 raw 稀疏、交换表示与 crossswap 机制），仍为诊断、不调默认数值追目标。
2. 实现并测试 **F1 fill-for-estimation-only**：只改善已有观测点属性，严格不改原始 XYZ/ID/质量/原始可见性，因此不能用它直接修复 crossswap visibility；需要报告填充对属性的影响。
3. 实现并测试 **F2 mass-conserving fill-soft-evidence**：parent-ID 质量守恒、重复 splat/插值共享质量、边界/遮挡/无支持/ID 块留出、填充质量占比；不可用权重 floor 抬高可靠度；若控制不合格退回 F1/F0。
4. 在完成上述控制且通过守恒检查后，对**预注册的全部 15 个子集/对照**执行同预算 D4/D5 端到端搜索（不以旧冻结池排名只测“赢家”，统一初始化/种子/候选入池规则），再做外部预冻结非空确认；目标 `.5424/.7324` 目前未验证。

## 6. 四似然取舍实验决定（2026-12-23，基于当前全部证据）

**决定：默认/当前候选集中只保留 `orig`（原似然）；不将 `srcview`、`tgtview`、`crossswap` 纳入默认。** 这是基于当前实验的工程取舍，不是对这些机制理论不可能性的证明；未来若完成 F1/F2 质量守恒填充、专项重渲染/遮挡/2×2 桥接并出现跨样本稳定改进，可重新打开对应候选。

逐项依据：
- `crossswap`：F0 单独 RR .0536、RRE 13.337；normal/planarity/density/kNN 控制最佳也仅 density100 .1071 / RRE 18.315，全部远弱于 orig .2857 / 5.783 且 RR vs orig 净负（W≤2, L≥12）；局部 GT-vs-near-wrong 胜率仅 .580–.603，0/56 对形成 GT local peak。当前实现没有可用证据，排除默认。
- `tgtview`：56 对 RR .2857 与 orig 持平但 RRE 6.328 vs 5.783、RTE .2294 vs .2122 更差；4 对 RR .5000 持平但 RRE 4.157 vs 3.090、RTE .1325 vs .1179、bad 3 vs 2 更差；没有 RR 收益且误差/坏姿不优，排除默认。
- `srcview`：56 对 `orig+srcview` RR .3036 vs .2857（脚本 W2/L1/T53，仅净增1对）但 RRE 5.959 vs 5.783、RTE .2164 vs .2122、bad 49 vs 48 略差；4 对 RR .2500 vs .5000 明显下降；7-scene RR 同为 .1429；误差指标跨池不一致，不能稳定优于 orig，排除默认。
- 3L/4L 组合：56 对 3L RR .2857 与 orig 持平、RTE .1991/bad46 改善但 RRE5.853 略差；4 对 3L RRE3.655>3.090、bad3>2；4L RR .2679 更差。无子集在三池一致优于 orig。15 个子集在冻结池无稳定赢家。
- 因此默认保持 `orig`-only，`config/d1d_default.yaml` 不改；本结论不宣称达到历史目标 `.5424/.7324`，也不宣称 7S 独立确认。下一阶段若继续研究非默认扩展，优先做 F1/F2 与专项桥接，而非调固定权重/阈值/数据集参数。
