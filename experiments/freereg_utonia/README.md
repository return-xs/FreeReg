# freereg_utonia（小试已阴性，停止正式实现）

对应 2026-12-04 方案：用同一个冻结 **Utonia / PTv3** 编码源伪点云和目标点云，替换 FCGF 几何分支；图像扩散分支、PCA/拼接、τ=0.3 剪枝、RANSAC/PnP 不变。

**当前状态（2026-12-04）**：24 对池缺失小试 + 60 对独立确认都已跑完，**未过门槛，停止**。24 对修正协议：C（Utonia 两侧）AUC 0.587、0/24；A（FCGF）AUC 0.744、2/24；C 逐库、三次重复 recover 0 / lose 1，低于随机初始化（0.620）。24 对 C_fuse 4/24 vs A_fuse 3/24 的 +1 对，在 60 对独立确认中反向：C_fuse 27/60 vs A_fuse 30/60，逐次 recover [3,4,4] / lose [8,6,7]；几何单独 C 仅 1/60，随机初始化 15/60。按预声明门槛停止正式 `pipeline` 副本实现与全量六项指标。结果见 `refine-logs/EXPERIMENT_RESULTS_20261204_utonia_pilot.md`。

## 已有脚本（可复现小试）

| 文件 | 作用 |
|---|---|
| `export_pairs.py` | 从 FreeReg 特征缓存导出 24 对点云/关键点/GT |
| `run_utonia.py` | py3.11 `return-unicorrn`：Utonia tiny、随机初始化、两侧无色对照；关键点特征回填 |
| `eval_utonia.py` | py3.8：A/C/R/D/N/C32/C128 的 AUC、top-1、互选→剪枝→RANSAC，3 次重复 |
| `cache_geometry_diag.py` | 缓存诊断：IMG/GEO/FUSE/IGEO/IIMG |

## 为什么不建正式实现

- 主门槛是逐库救回/弄丢/重复稳定性；C 在两个库、三次重复都是 recover 0 / lose 1，`ok_all` 0/24。
- 辅助门槛 AUC 虽接近 0.60，但 0.587 低于 A 0.744，也不满足“比 FCGF +0.05”；且低于随机初始化 0.620。
- 归因失败：C 相对随机初始化没有正向增量，不能把结果归因于预训练 3D 特征；四级全特征、PCA 降维、全零颜色/法向、同维随机投影都不改变结论。
- 速度不是问题（24 对两侧约 20 秒），因此不是“跑不动”导致的阴性。

## 仍然缺的对照（若要翻案，最低成本）

- `B` 臂：源 FCGF + 目标 Utonia 不是同一特征空间，零训练下无定义；要跑必须先训练适配器，不再属于本轮“冻结零训练”小试。
- `utonia_small`：本机只下了 tiny；若要在同一 24 对上补一个容量检查，需要下载 small 权重。按当前差距（0.587 vs 0.744）翻盘概率低。
- 融合臂：已按原图像块 + 0.5/0.5 归一化拼接规则复现 `A_fuse`，并跑 `C_fuse`（只把几何块换成 Utonia）。24 对 C_fuse 4/24 vs A_fuse 3/24，但 60 对独立确认 C_fuse 27/60 vs A_fuse 30/60，逐次净丢 3–5 对；结论仍为阴性。详见结果文档。

## 不改（原计划）

图像扩散特征、PCA 128、0.5/0.5 拼接、互选、τ=0.3、RANSAC/PnP、三专家选择。

## 关联

- 结果：`refine-logs/EXPERIMENT_RESULTS_20261204_utonia_pilot.md`
- 方案：`idea-stage/IDEA_REPORT.md`
- 提案/计划：`refine-logs/FINAL_PROPOSAL.md`、`refine-logs/EXPERIMENT_PLAN.md`
- 图：`idea-stage/figures/xmodal_utonia_20261204.png`
