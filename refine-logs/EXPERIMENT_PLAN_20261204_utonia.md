# EXPERIMENT PLAN：Utonia 共享 3D 编码器（2026-12-04）

**状态（2026-12-04）**：Phase 1 的 24 对小试 + 60 对独立确认均已跑完，**阴性**（24 对 C=Utonia AUC 0.587、0/24；A=FCGF 0.744、2/24；60 对 C_fuse 27/60 vs A_fuse 30/60，逐次净丢 3–5 对）。按停止条件，Phase 2–4 全部取消，不建正式实现。结果见 `refine-logs/EXPERIMENT_RESULTS_20261204_utonia_pilot.md`。以下保留原计划作记录。

## Phase 0：环境与权重冒烟（已完成一半，2026-12-04）

1. 已下载 `utonia_tiny.pth`（36MB）到 `/home/data/return/paper_exam/Utonia/ckpt/`；small/base 未下。
2. 环境：直接用 `return-unicorrn`（Py3.11 + torch 2.7 + flash_attn + spconv + torch_scatter），已跑通；不污染 FreeReg 的 py3.8 环境。
3. 用真实 FreeReg 目标点云（`idea-stage/pilots/make_utonia_sample.py` 导出）跑 `utonia_tiny` 前向，确认特征 shape/显存/时间；已完成。
4. 已记录：真实 3DMatch 目标点云 283,313 点，前向 0.431 秒，两级 432 维（四级评估 486 维），9.33M 参数；两侧约 0.86 秒/对。
5. 判定：单侧 ≤1 秒，已满足；进入 Phase 1。仍需测两侧 + 匹配 + 求解的端到端是否 ≤3× FreeReg。

## Phase 1：24–32 对 A/B/C 诊断（1–2 天）

- 样本：3DMatch 12 + ScanNet 12 池缺失对（与既有诊断同一批），固定种子。
- 前置缓存诊断（已完成）：IMG 2/24、GEO 2/24、FUSE 4/24、IGEO 19/24、IIMG 10/24；确认几何分支是限制。
- 三臂：
  - A 当前 FCGF（两侧）；
  - B Utonia 只换目标侧；
  - C Utonia 两侧。
- 必要对照：C-random（随机初始化 Utonia）、C-dim（FCGF 投到 486 维）、C-color（两侧常量色）、C-tiny vs C-small。C 必须优于 C-random/C-dim 才归因于预训练特征。
- 同关键点、同图像扩散特征、同 PCA/拼接、同 τ=0.3、同 RANSAC/PnP。
- 指标：
  1. 特征 AUC（真/假边代价）、top-1 精度、top-k 召回；
  2. 候选池上界（池里是否出现正确位姿）；
  3. 每对前向/总耗时。
- 门槛（二审修正）：主判断是逐库救回/弄丢/重复稳定性；AUC ≥0.60 且比 A +0.05 只作辅助；加入少量原成功样本 + KITTI 回归；先做保存/重载一致性；不设“每库 +20 对”。
- 产出：`output/freereg_utonia/pilot_24.json`、`refine-logs/EXPERIMENT_RESULTS_20261204_utonia_pilot.md`。

## Phase 2：隔离实现与 smoke（1–2 天）

- 小试过门槛后，`cp -r pipeline experiments/freereg_utonia/`；新增 `utonia_feat.py`、`driver.py`、`README.md`。
- 三库各两对真实输入：源伪点云 + 目标点云 → Utonia 特征 → 原 PCA/拼接 → 互选 → 剪枝 → 位姿 → 保存。
- 闭环：另起进程读回预测独立评分；断言无训练参数、权重 hash/配置写入预测；回退分支（Utonia 失败 → FCGF）单独 smoke。
- 单元测试：空点云、点数不足、颜色缺失、法向缺失、尺度异常。

## Phase 3：开发集 A/B/C（2–3 天）

- 数据：`output/freereg_da3/` 的 development 划分（每库约 32 对）+ 池缺失子集 64 对/库。
- 三臂同候选/同预算；主指标池上界；次指标 RR/IR/IN/FMR/RRE/RTE、边精度/召回、耗时。
- 参数只在开发集折外选；确认集只跑一次。

## Phase 4：全量与确认（2–3 天）

- 全量：3DMatch 1210、KITTI-DC 342、ScanNet 4660；Odom 324 回归。
- 固定 pair 清单；缺失按失败；逐场景救回/弄丢；配对区间。
- 速度：端到端 ≤3× 原版 FreeReg；单独报 Utonia 前向、匹配、求解耗时。
- 产出：`output/freereg_utonia/full/`、`refine-logs/EXPERIMENT_RESULTS_20261204_utonia_full.md`。

## 预算

- Phase 0–1：单卡 GPU（4090），24–32 对 × 3 臂，预计 <2 小时（Utonia tiny）。
- Phase 2–4：特征提取 + 求解；Utonia 前向是主要开销；全量预计 1–2 天（取决于 tiny/small）。

## 停止条件

- 环境/权重失败且 tiny/LitePT 都不行 → 停，报告“本机不可行”，给出下载/环境清单。
- 单对 Utonia 前向 >1 秒或端到端 >3× → 降采样/只换目标侧；仍超则停。
- 小试 AUC <0.6 或池上界 +<20 → 停，说明几何描述子不是主瓶颈。
- C ≤ B 或 B ≤ A → 停，说明“目标特征/共享空间”没有增量。
- 全量 RR 下降 >5 对或 IR/IN 显著变差 → 回退 FCGF，保留阴性记录。

## 复现入口（实现后）

```bash
# Phase 0
cd /home/data/return/paper_exam/Utonia
PYTHONPATH=. python demo/3_batch_forward.py --model utonia_tiny
# Phase 1（FreeReg 侧）
cd /home/data/return/paper_exam/FreeReg
PYTHONPATH=. python experiments/freereg_utonia/pilot.py --datasets 3dmatch,scannet --per-dataset 12 --arms A,B,C
```
