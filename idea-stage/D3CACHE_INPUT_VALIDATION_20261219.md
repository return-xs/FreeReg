# Structural-prior 改用 TF-Global D3 缓存输入：dev56 验证（2026-12-19）

## 动机

用户指出 Structural-prior v2 不应只重算 D1–D3 而应直接利用 TF-Global 的 D3 输出结果；同时要求先停掉旧口径全量任务，按 TF-Global D3 缓存改造并在 dev56 验证后再决定全量。

已停止旧口径后台任务：`tf_candidates_7s_full`、`structural_7s_full`、`structural_scannet551_full`（均 SIGTERM/SIGKILL，无最终 full JSON 产出）。

## 改造实现（`experiments/freereg_swapview/d3cache_proposal.py` + `run_structural_prior.py --input-mode d3cache`）

- **源侧提案输入**：直接读取 TF-Global `structural_cache/src/<image>.npz` 的 `P, NP, wP, tr`（2500 点采样；实测 dev56 某 pair 与旧 dense source 有效点中最近匹配距离 0、法向差 ~2e-9、权重相关 .999993）。
- **目标侧提案输入与 proxy 目标点**：直接读取 TF-Global `structural_cache/tgt_conf_adap_v2/<cloud>.npz` 的 `P, NP, wP`（`build_rendered_target_field` 填洞渲染+2500 采样+conf）；修复一例 float32 负权重数值残差（-5.6e-7 → clamp 0），其余不做阈值处理。
- **源侧 dense 图像网格（proxy 必需）**：因 TF-Global D3 缓存只有采样点云没有 dense grid，仍用同一 D1–D3 算子（`local_features`→`plane_mixture`→`continuous_edge_field`）生成 dense coarse grid，并按缓存 source 权重约定 `edge/max(edge_valid)` 归一化（不再乘旧 v2 的 source conf）；`vc` 为有效格 mask。
- **目标 proxy**：`FixedSourceViewObjective` 的目标点/法向/权重直接使用 TF-Global target D3 缓存 `P,NP,wP`（不再使用旧 v2 的 raw z-buffer `Q[pid_t]`/no-fill dense 目标场）。
- 结构先验算法参数保持不变（64 旋转/200 采样/κ10/σ10 等）；输出版本标记 `structural_prior_v3_d3cache_20261219`，输入模式 `d3cache`。无训练/无 GT 进提案。

## dev56 验证结果（固定 56 对，7 scene×8，0 error）

产出：`output/freereg_swapview/structural_ind56_v3_d3cache.json`、`validate_d3cache_dev56_v1.json`（`validate_d3cache_dev56.py`，GT 仅离线评测）。两种口径均用同一冻结旋转共识选择头 `rot_cluster10`（σ=10°）在 D4+Structural 26 槽选 top1。

| 指标 | 旧 raw-field v2 | 新 TF-Global D3-cache v3 |
|---|---:|---:|
| Structural 候选耗时 mean/median (s/pair) | 32.74 / 32.25 | **23.95 / 21.57** |
| Structural n_eval mean | 2627.9 | 2585.3 |
| 池 oracle min RRE mean° | 3.235 | **3.024** |
| 池含 RRE<5° 候选 pairs | 51/56 | 50/56 |
| 池含 RRE<10° 候选 pairs | 55/56 | 55/56 |
| **选择后 RRE<5° 计数/宏率** | 35/56 (.625) | **36/56 (.643)** |
| 选择后 RRE<10° 计数/宏率 | 54/56 (.964) | 50/56 (.893) |
| 选择后 RRE mean° | 4.953 | 10.189 |
| 选择后 RRE median° | 4.373 | 4.493 |
| 选择后 RTE mean m | .220 | .229 |
| 选择后 RR | .3393 | .3214 |
| 选择后 bad_total | 48 | 48 |

高 RRE 固定集合（旧 `plus_f1` 选中 RRE≥5 的 27 对）：旧 v2 选后高集合 mean/median =5.99/5.43°、26/27 <10°、13/27 <5°；新 D3-cache 选后 mean/median=13.23/5.86°、22/27 <10°、11/27 <5°（旧 cluster 21/27 改善 vs 新 18/27）；主要来自个别离群：pair `6e2d` RRE 6.0→178.6°、pair `25d3` 4.4→121.5°、pair `1c7e` 4.0→20.0°。

逐对 W/L（新 vs 旧）：RRE<5 W6/L5；RRE<10 W1/L5；整体是**覆盖略升但尾部明显退化**。原因诊断：D3-cache 目标的填洞/raster 点云表示与旧 raw-Q 原坐标目标场不同，导致部分 pair 的 Structural 低 RRE 候选丢失或旋转簇改变（如 `6e2d`/`25d3` 旧结构池有 2.84–4.4° 候选，新结构池无 <5° 结构候选）；oracle min 均值反而略好，说明不是简单“缓存更差”，而是候选分布与依赖旧 pool 开发的共识选择头失配。

## 结论与当前状态

- 按 TF-Global D3 缓存输入的改造已完成并可在 dev56 运行（0 error；单对耗时约降低 27%）；验证显示 **oracle 候选覆盖相近/略好，但当前冻结 `rot_cluster10` 选择后的 RRE<10/mean 与高 RRE 尾部明显退化**（RRE<10 54→50，高27 mean 5.99→13.23），不能直接以当前形式替换旧口径或启动全量。
- 未重新启动 7Scenes/ScanNet 全量；旧后台任务已停止。
- 若继续采用 D3 缓存口径，需要先解决：(a) D3-cache 目标点/权重与旧 proxy 的接口选择（例如保留旧 target proxy 但提案用缓存、或重做适配并重新评审/验证）；(b) 或选用对候选分布变化更稳健的 RRE 选择头（不得在 full test 调参）。待用户确认方向后再推进全量。

## 场级差异审计（2026-12-19 补充）

已逐字段核对 `fixed_field_proposal.build_fixed_source_data` 与 `d3cache_proposal.build_d3cache_source_data`，并在 dev56 全部 56 对统计（`output/freereg_swapview/diag_fields_old_vs_d3cache.json`、`diag_rot_combos_old_vs_d3cache.json`）。

| 项目 | 旧 raw-field v2 | TF-Global D3-cache v3（dev56 实测） |
|---|---|---|
| 源提案点数 | 19200（dense coarse grid 全有效） | 2500（旧网格随机子采样，`max distance to old dense = 0`，同法向） |
| 源权重 | raw edge（conf=1，全 dense） | edge/max(edge)，仅全局归一化；dense proxy 网格相关`corr=1.0` |
| 源 dense proxy 网格 | same D1–D3，`E_s=raw edge` | same D1–D3，`E_s=edge/max(edge)`；仅全局尺度不同 |
| 目标点来源 | raw z-buffer 有效区、`Q[pid_t]` 原始点云坐标 | `tgt_conf_adap_v2`：填洞渲染后 raster backprojection `P` |
| 目标点数 | 1107–11303（mean 6622，随可见性变化） | 固定 2500 子采样 |
| 目标点与原始 Q 距离 | 0（构造精确） | median 7.6 mm，p95 18.6 mm，mean max 89 mm（个别 pair max 0.73 m） |
| 目标权重 | raw edge * conf_t（无 fill，hole invalid） | edge/max(edge) * (0.5 + 0.5*conf)（conf_floor=0.5，覆盖填洞区） |
| 目标权重归一化熵 | mean 8.18 | mean 7.63（2500 固定配额下更均匀） |

关键机制审计：

1. 源侧并非另一种几何场，而是 2500 子采样；但 `normal_prior_rotations` 从 200 个 uniform 法向样本上做非凸 SO(3) 梯度上升，对样本集合敏感。dev56 四组合 rotation-prior min RRE：oldS+oldT `<5 30 / <10 48 / mean 7.9° / median 4.87°`；newS+oldT `<5 26 / <10 44 / mean 13.6°`；oldS+newT `<5 38 / <10 52 / mean 5.8°`；newS+newT `<5 30 / <10 45 / mean 13.6° / p90 47.8°`。组合后新源+新目标采样造成若干大错位（如 `6e2d` 5.96/6.25°→75.5°、`25d3` 4.55/3.19°→85.1°），说明采样/优化脆弱性与源缓存 2500 稀疏化共同触发。
2. 目标填洞场使 proxy 判别力在部分 pair 下降：`25d3` 旧目标场 true 4.4° score 0.730 vs wrong 121° 0.585（margin 0.145）；新目标场 true 0.529 vs wrong 0.476（margin 0.053）；true edge_cd 0.210→0.071、support 0.488→0.371，而 wrong pose support 仍 0.611，填洞制造的 support/edge 削弱正确姿态优势。
3. 选择头与候选分布耦合：`6e2d`/`25d3` 新结构池 min RRE 126.3°/121.5°（旧池 4.54°/4.35°）；`1c7e` 旧池结构 min 32.8°、旧最终选中 D4 4.0°，新池出现 7 个约 20° 同旋转槽位，把 σ=10° 槽位共识拉到 20°（新 min 19.99°）。池 oracle 整体反而略好（mean min RRE 3.235→3.024，<5 51→50，<10 55→55），说明不是所有场变差，而是候选分布漂移与槽位共识选择头被新候选簇改变。
