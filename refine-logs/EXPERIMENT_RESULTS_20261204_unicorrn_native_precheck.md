# EXPERIMENT RESULTS：UniCorrn 原生查询解码/坐标回归前置核查（2026-12-04，停止）

## 一句话结论

**三项前置核查没有同时通过：权重/代码锁定只算部分通过；输入侧未发现真值进入前向；但同一输入重复运行本身就不一致，因此“真值隔离”无法用输出不变性判定；两进程重载也超过预声明容差。按计划停止，不进入配准小试、48 对或全量。**

## 研究动机

上一轮 UniCorrn 阴性的是“只拆 256 维描述子 + 回 FreeReg 硬互选”；`feature_only.py` 明确跳过查询解码与坐标回归。本轮只检查原生路径 `forward_img_to_pcd` 的三件事：真值隔离、权重/代码锁定、独立进程重载。不训练、不跑配准指标。

## 核查 1：权重/代码锁定

| 项 | 值 |
|---|---|
| 代码 | `/home/data/return/paper_exam/UniCorrn`，commit `1cc6cc6fc56231e27d4e9c0b09c8b001ddbecf32`（工作目录有未提交改动，已记录实际导入文件哈希） |
| 权重 | `UniCorrn_Large_Stage2.pth`，SHA256 `d7e264a76d4629633a282d5bd8202f6d25a7102aa52e02894e5d2fa9b63fde75` |
| 实际配置 | `configs/models/unicorrn_large_stage2.yml`；实际解码器 `QueryMatchingDecoder` 对应 `unicorrn/model/modules/unified_query_decoder.py`，不是 `_fa.py` |
| 实际导入文件哈希 | `unicorrn.py 96bf9c13…`、`unified_query_decoder.py 28949ce6…`、`unified_query_decoder_blocks.py`（review 5 指出后补入清单）、`unified_decoder_blocks.py ab582c9b…`、`point_transformer_v3.py 8936f029…`、配置 `902d3085…`。工作目录有未提交改动，需按文件哈希与差异记录，不能只凭 commit 号。 |
| 严格加载 | 缺失/多余/形状不符均失败；`safe_load_weights` 的部分回退未使用 |
| 冻结 | `eval()`、`requires_grad_(False)`、无优化器、`bidirectional=False`、`d1_meta_enabled=False`、`query_pos_3d=None` |

## 核查 2：真值隔离

输入协议：
- 查询像素：固定 44×32 网格，只依赖图像宽高；不读缓存、不读真值、不读源实测深度。
- 目标点云：目标观测深度 + 目标内参；源内参只用于 PnP。
- 归一化只用目标点云 `centroid/length`；`grid_coord` 在米制点云上计算，再归一化。
- 不向模型传 `targets/transform/target_pos/img_corr_pixels`；显式 `query_pos_3d=None`。

检查方法：
1. 同一允许输入重复两次（A、A2），先看重复是否稳定；
2. 只有 A==A2 时，才向 `sample` 注入伪造的真值字段（targets/transform/target_pos），看输出是否变化。

结果：**A 与 A2 在三个库上都不一致**（见下表），因此 `repeat_stable=False`；按预声明规则，真值隔离判为 **`cannot_judge_due_to_nondeterminism`**，不能判“通过”，也不能仅凭输出变化判“泄漏”。代码审计未发现真值字段进入前向，但这不等于隔离检查通过。

| 库 | corr max | info max | desc_s max | pred_xyz max | T 最大元素差 |
|---|---:|---:|---:|---:|---:|
| 3DMatch | 0.1478 | 1.0845 | 2.4145 | 0.2021 | 2.32 |
| ScanNet | 0.1353 | 1.4830 | 2.6323 | 0.3010 | 0.092 |
| KITTI | 0.0017 | 0.0131 | 0.0527 | 0.0858 | 0.0033 |

这里 `T` 列是位姿矩阵的最大元素差，**不是旋转角**；此前结果稿把它写成“旋转度数”是错的，已改。

（这是同进程、同 seed、`shuffle_orders=False`、关闭 flash/mem-efficient SDP、`cudnn.deterministic=True` 后的重复差异。）

## 核查 3：两进程重载

两个独立进程重建输入、模型和随机状态，比较 `corr/info/desc_s/pred_xyz/T`；容差 `|a-b| ≤ 1e-5 + 1e-4×|参考值|`。

| 库 | corr 超限比例 | pred_xyz 超限比例 | PnP 成功一致 | 内点集合一致 | 位姿差 |
|---|---:|---:|---|---|---|
| 3DMatch | 99.7% | 99.4% | 是 | 否 | 旋转 16.76° / 平移 0.919 m |
| ScanNet | 98.7% | 97.9% | 是 | 否 | 旋转 8.94° / 平移 0.161 m |
| KITTI | 54.2% | 73.7% | 是 | 否 | 旋转 0.028° / 平移 0.017 m |

**结论：重载未通过。** 不是“差一点点”的浮点误差；3DMatch/ScanNet 的位姿差已经到几度到十几度，内点集合也变了。

## 已尝试的确定性控制

- `torch.manual_seed(0)`、`np.random.seed(0)`，每次前向前恢复；
- `cudnn.deterministic=True`、`benchmark=False`；
- 关闭 flash SDP、mem-efficient SDP，走 math SDP；
- `torch.use_deterministic_algorithms(True, warn_only=True)`；
- 关闭 PTv3 的 `shuffle_orders`（这是对原生随机点序的适配，已披露）。

仍不一致。**候选来源待定位**：PTv3 稀疏卷积/scatter、图像编码器与查询解码的 xFormers 注意力、以及并列坐标排序都可能贡献，当前证据不足以给它们排嫌疑顺序。本轮没有继续逐层定位，因为按预声明规则，超过容差即不放行。另需说明：`warn_only=True` 允许已知非确定性操作继续执行，不能当作强制确定性；xFormers 注意力也没有被本轮开关关闭。

## 判定

- **权重/代码锁定：部分通过，待复核**（严格权重哈希与严格加载；已补 `unified_query_decoder_blocks.py` 哈希；但每个进程的完整运行清单、未提交差异快照和 `bidirectional` 记录仍需补齐）。
- **真值隔离：无法判定**（重复本身不稳定；代码审计未发现真值入前向，但不能声称“通过”）。
- **重载闭环：未通过**（三位姿差远超容差）。
- **总计：停止。** 不进入“原生路径 vs FreeReg 后端”的配准小试，不跑 48 对/全量，不宣称原生路径有效、优于 FreeReg、恢复旧阴性方向或具备泛化能力。

## 边界

- 只做了 3 对前置核查；没有算 IR/RR/RRE/RTE，也没有和 FreeReg 比准确率。
- 结果只说明“这条受限推理链目前不可复现”，不说明 UniCorrn 原生方法本身无效。
- 固定 44×32 网格是本轮自建的均匀网格查询，不是 FreeReg 缓存关键点，也不是原生训练查询；原生加载器的 GT 查询未使用。目标点云来自目标深度，ScanNet/KITTI 实际使用 `.dense.depth.png`，补全过程需记录；这不等于泄漏。
- 真值隔离的伪造字段注入测试与“替换评分端真值”不是同一项检查；本轮只做了前者，且因重复不稳定没有执行到毒化分支，不能称后者已完成。
- 本轮没有证明非确定性的具体算子，只记录了现象与已尝试的控制。

## 文件

- 计划：`refine-logs/EXPERIMENT_PLAN_20261204_unicorrn_native.md`
- 代码：`experiments/freereg_unicorrn_native/`（`native_infer.py`、`truth_isolation.py`、`smoke_reload.py`、`pairs_smoke.json`、完整 `pipeline/` 快照）
- 数据：`output/freereg_unicorrn_native/truth_isolation.json`、`reload/compare.json`、`smoke_one2/`
- 图：`idea-stage/figures/unicorrn_native_precheck_20261204.png`
- 评审：计划评审 thread `01a2419a-bd49-7a90-bf37-466a60b76d71`（PROCEED WITH CAUTION）；结果评审 thread `01a241a8-bd01-7633-bbbd-eff85dc1aeba`（**STOP**）
