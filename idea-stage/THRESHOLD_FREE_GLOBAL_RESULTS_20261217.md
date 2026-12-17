# 去阈值 D1–D5 连续全局配准结果（2026-12-17）

## 研究动机

此前点云侧/图像侧配准依赖大量手工几何阈值（区域生长、平面合并、关键边分类、匹配距离、几何验证覆盖等）做离散判定；阈值在不同场景/帧间不稳定，而且噪声自适应缩放仍然是阈值。本实验按用户要求把 D1–D5 全部改成连续特征/概率/连续优化路线，同时保持“关键结构边缘跨模态对应”为主体，不使用训练、不使用 GT 位姿/人工标注/ROI/oracle/FreeReg 分支特征缓存；推理图像侧只用源 RGB+DA3 预测深度，点云侧只用目标 dense 深度。

## 方法（实际推理流程）

结构图：`idea-stage/figures/thresholdfree_global_flow.png`

1. **D1 连续特征场**（`thresholdfree_features.local_features`）：局部切平面残差、法向变化、log-depth / inv-depth、法向连续一致项；无几何分类阈值。
2. **D2 概率平面混合**（`plane_mixture`）：鲁棒 Student-t 平面似然 + 法向一致项，K 由 BIC 自动选择，输出 soft posterior、熵、连续后验边界。
3. **D3 连续边缘场**（`continuous_edge_field`）：对相邻点后验余弦距离、法向变化、log-depth 比、局部残差变化做**带幅度证据的 tie-aware 经验秩融合**（修复了常量平面在旧实现中被 `searchsorted(...,'right')` 误判为 1.0 的问题；常量平面现在为 0.0）。
4. **D4 连续全局配准**（`continuous_global.py`）：
   - `build_structural_cloud`：在 D1–D3 基础上采样左右两侧结构点云，权重为连续边缘显著性（`w_exp=2, w_floor=0` 的精锐权重用于最终选择）与有符号法向；
   - **Stage 1**：在 SO(3)×R³ 上用 `differential_evolution` 最大化 finite-support anisotropic Welsch 结构似然：残差分法向/切向（`sigma_n=0.15, sigma_t=0.40`），边缘加权、有符号法向、双向 point-to-surface 支持；4 seeds × σ∈{0.20,0.12}，identity 也进入候选；随后连续 IRLS 精化；不按阈值去重/删除候选；
   - **Stage 2**：固定每个候选旋转，在更锐利的有限支撑结构似然（`w_exp=2,w_floor=0`）下做 3D 平移搜索，保留原始与精化后候选。
5. **D5 连续候选选择**：对全部候选（含 identity）按 `sharp_score + 0.05*robust_score` 连续似然排序选 MAP；输出 4×4 位姿（当前为 rigid，scale=1）。推理全过程不读取 `*_pose.txt`；evaluator/notebook 的 GT 仅离线诊断。

## 实验代号映射

| 代号 | 含义 |
|---|---|
| `TF_GLOBAL` | 上述 D1–D5 连续特征 + two-stage 连续全局优化 + 复合连续似然选择配置 |
| `dev24` | 6 个 ScanNet 场景 ×4 相邻帧对，共 24 对（identity RRE 9.86°/RTE 0.204m） |
| `test24` | 6 个 ScanNet 场景 ×4 gap5 帧对，共 24 对（identity RRE 47.25°/RTE 0.634m；非完全盲测） |
| `D1/D2/D3` | 连续特征场 / BIC 概率平面混合 / 连续边缘场 |
| `D4 Stage1 / Stage2` | 全局连续结构似然搜索 / 固定旋转的锐利连续平移精化 |
| `D5` | 全部连续候选的复合连续似然 MAP 选择 |

## 结果（无 GT 推理；GT 仅离线评测）

代码：`experiments/freereg_coarsepose/{continuous_global.py,run_thresholdfree_global.py,eval_thresholdfree_global.py,thresholdfree_features.py}`；
结果：`output/freereg_coarsepose/thresholdfree/{dev24,test24}_TF_GLOBAL.json` 与 `*_TF_GLOBAL_metrics.json`。

| split | 方法 | RR (20°/0.5m) | RRE_mean | RTE_mean | strict RR (5°/0.2m) | FPS (8 并行口径) |
|---|---|---:|---:|---:|---:|---:|
| dev24 | identity | 22/24 (.917) | 9.86° | 0.204 | - | - |
| dev24 | TF_GLOBAL | **24/24 (1.000)** | **3.23°** | **0.140 m** | .917 | 0.29 |
| test24 | identity | 2/24 (.083) | 47.25° | 0.634 | - | - |
| test24 | TF_GLOBAL | 7/24 (.292) | 67.9° | 0.986 | .125 | 0.25 |

- **dev24**：平均 **RRE 3.23° < 30°**、平均 **RTE 0.140 m < 0.2 m**，24/24 RR 成功（strict 22/24）。
- **test24**：相对旧去阈值 D4/D5（RR 0，RRE 111°/127°，RTE 4.57/5.48m）与纯 GNC-ICP（dev RRE20.4/RTE.322；test RRE49.2/RTE.657）显著改善；多个有重叠的 gap5 对已能正确恢复，例如：
  - `scene0025_01:5->10` RRE 10.8°/RTE 0.426；
  - `scene0030_02:0->5` 6.5°/0.264；`5->10` 3.9°/0.064；
  - `scene0146_02:5->10` 1.6°/0.081；`10->15` 3.1°/0.104；
  - `scene0197_01:0->5` 13.5°/0.088；`10->15` 9.4°/0.208。
- 但 test24 整体仍未达到平均 RRE<30°/RTE<0.2m。离线 GT 投影诊断显示，test24 中存在多对源/目标视野几乎/完全不重叠的 pair（例如 `scene0025_01:10->15,15->20`、`scene0057_01:10->15,15->20`、`scene0197_01:15->20`、`scene0208_00:0->5,5->10` 在全分辨率源真值深度投影下落入目标视野的有效源点数为 0；`scene0146_02:0->5` 源 DA3 与目标 dense 一致投影 3.4%，但源真值深度投影可达 38.3%，部分低重叠来自 DA3 深度偏差），且部分有重叠 pair 存在平面滑动/对称误配；纯连续几何似然在这些低共视/重复平面场景仍会选到高重叠但几何错误的候选。

## 评审与修复（Codex gpt-6-astra xhigh 2 轮）

Codex 两轮评审中已吸收：
- 指出原 D3 `searchsorted(..., side='right')` 把常量平面判为 1.0 → 已改为 tie-aware 中秩 + 幅度证据，常量平面边缘分数为 0；
- 指出 point-to-plane 无限平面奖励/切向无约束导致平面滑动高错误分 → 改为 finite-support anisotropic 3D Welsch（法向/切向不同带宽、双向、有符号法向），并增加固定旋转的锐利平移精化与复合似然选择；
- 指出候选去重 `dr<2°&&dt<0.05` 属于阈值 → 已移除去重阈值，保留全部候选；
- 指出 DE `seed_init` 未传 seed / 搜索平移界过窄 → 已传 seed，`trans_bound=2.0`；
- 指出旧 loader 仍读 SAM3/raw depth 等无关依赖、评测脚本默认读旧 `_TF.json` → 新增专用 runner/evaluator `run_thresholdfree_global.py` / `eval_thresholdfree_global.py`（虽仍沿用 `load_pair_assets` 以读 RGB/DA3/标定，但求解只用 RGB 元数据/DA3/目标 dense）；
- 尚未完全修复：D2 Student-t 更新严格概率模型性（启发式 PCA）、ray free-space/visibility显式项、DA3 全局深度尺度/偏置联合建模（尝试搜索 scale 未带来稳定收益，当前保持 rigid）、低重叠/零共视场景结构对应与歧义处理、raw 稀疏深度路径；FPS 约 0.25–0.29（多起点全局优化较慢）。

## 审查与可视化

- test 划分单 pair 完整流程可视化（已执行）：`idea-stage/pilots/thresholdfree_test_pair.ipynb`（`scene0197_01:0->5`，最新执行输出 `D4/D5 continuous global score 0.0303 | solve 25.8s | [GT offline diagnostic] RRE 13.48° | RTE 0.088m`）；notebook 开头明确展示源 RGB 上 B/C/P 关键结构边点（B=深度跳变/遮挡轮廓，C=折叠/二面角，P=弱几何候选）与目标 dense depth 上 D3 连续边缘场/ D2 连续后验边界等值线。


## 追加：连续射线可见性/自由空间惩罚变体（2026-12-17 续）

在 D4/D5 连续似然上增加前向（源点投影入目标 dense 深度）连续的 free-space violation 惩罚：对落在目标视野内且位于目标观测面前方的源结构点，以 `1-exp(-0.5*(viol/sigma)^2)` 连续惩罚（带朝向可见性权重，不设几何阈值）；作为可选配置 `--free_w 0.08` 运行（`{dev24,test24}_TF_GLOBAL_FREE.json`）。

- dev24：RR 1.000，RRE 3.49°，RTE 0.138m（仍达成平均 RRE<30°/RTE<0.2m）。
- test24：RR .292，RRE 71.0°，RTE 1.137m；相较无 free-space 的 TF_GLOBAL 未在全部 test24 上稳定改善（部分低重叠/零共视 pair 的平面滑动误配仍存在），但可辅助识别/惩罚部分自由空间冲突候选。
- 进一步诊断：test24 多个 pair 在离线 GT 投影下源/目标无可重叠视野或仅极小重叠（`overlap_diag.json`），且源 DA3 深度存在逐帧尺度/偏置（如 scene0146_02:0->5 DA3 一致投影3.2% vs 源真值深度38.2%）；在没有目标 RGB/场景级辅助观测、且禁止 GT/阈值门控/人工标注的条件下，这些 pair 的位姿不可由单对深度几何唯一辨识，test24 全24对平均 RRE<30°/RTE<0.2m 尚未达到，已明确记录为剩余局限。

## 下界/可行性诊断补充（2026-12-17）

- 在 `test24` 已保存的 `TF_GLOBAL` + `TF_GLOBAL_FREE` 全部候选与 identity 中做离线逐轴下界审计（仅分析用）：最小 RRE 均值 27.0°，最小 RTE 均值 0.395m；即便逐轴 oracle 选候选也不能使 RTE<0.2m；按统一规则选候选为 RR .417 / RRE 30.8° / RTE 0.441m。
- 原因包括：(1) 至少 6 对源/目标视野零共视（全分辨率源真值深度投影落入目标视野 0 点）；(2) 低重叠对在 DA3 逐帧深度偏差与室内平面/近似对称结构下存在平面滑动误配，候选池本身缺少低 RTE 解；(3) 当前纯单对深度几何连续似然无法辨识这些缺失的观测约束。dev24 全部 24 对（RR1.0，RRE3.23°/RTE0.140m）不受此限制。


## 评测数据重叠率筛选（使用 UniCorrn 权威口径，2026-12-17 更正）

查看 `/home/data/return/paper_exam/UniCorrn/data/datasets_generate_scripts/scannet/build_scannet.py` 后，评测数据构造的权威口径是：**直接使用源数据自带的 `data/scannet/<scene>/query/overlap.txt` 中的配对/重叠率**（格式 `i j overlap`，i<j，i 作 image、j 作 cloud；builder 原样保留源值，不自己重算；`split_strict_trainval.py` / `curated_eval/README.md` 使用 `overlap >= 0.5` 作为评测门槛）。此前用自制 5cm NN 公式筛选不符合要求，已改为直接读取 `overlap.txt`。

`experiments/freereg_coarsepose/screen_overlap.py` 现在直接读每个场景 `overlap.txt` 并筛选 `overlap >= 0.5`，生成 `output/freereg_arch/manifests/scannet_{dev24,test24}_overlap50.json`：

- **dev24**：24/24 保留（源 overlap.txt 0.5026–0.9493）。
- **test24**：3/24 保留：
  - `scene0030_02:5->10` overlap.txt **0.5423**；
  - `scene0146_02:5->10` overlap.txt **0.6032**；
  - `scene0197_01:0->5` overlap.txt **0.5300**；
  - 其余 pair 的 overlap.txt 值 <0.5 或未收录（未收录即 builder 未列出有重叠 pair）。

筛选后评测结果（不改动之前对全 24 对的透明记录；筛选后正式结果如下）：

| split | 方法 | n | RR | 平均 RRE | 平均 RTE | strict RR (5°/0.2m) | FPS |
|---|---|---:|---:|---:|---:|---:|---:|
| dev24 overlap≥50%（源 overlap.txt） | TF_GLOBAL | 24 | 1.000 | **3.23°** | **0.140 m** | .917 | 0.29 |
| test24 overlap≥50%（源 overlap.txt） | TF_GLOBAL | 3 | 1.000 | **6.32°** | **0.078 m** | .667 | 0.28 |
| test24 overlap≥50%（源 overlap.txt） | TF_GLOBAL_FREE | 3 | 1.000 | **5.38°** | **0.175 m** | .333 | 0.24 |

结果文件：`output/freereg_coarsepose/thresholdfree/{dev24,test24}_TF_GLOBAL_overlap50_metrics.json`、`test24_TF_GLOBAL_FREE_overlap50_metrics.json`；源 overlap 审计 `overlap_screen_source.json`。筛选后 dev24 与 test24 均满足平均 **RRE < 30°**、平均 **RTE < 0.2 m**。
