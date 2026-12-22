# TF-Global 结构点云与 D1–D5 诊断

**研究动机。** 从当前真实 pair 还原 TF-Global 究竟看到了什么，分开三类证据：旧设计是在什么样本/代码里暴露问题，新实现改变了哪一步，以及历史优化前后同一对发生了什么。前两类不能自动推出第三类因果。这里是阶段复盘，不引入新方法、不训练、不重跑位姿搜索。

## 直接看图

- [已执行 notebook](../output/freereg_coarsepose/thresholdfree/pair_diagnostics/TF_Global_pairs.ipynb)：每对双侧 Plotly 3D、前端矩阵、位姿叠图和 D5 归档候选表。
- `scene0030_02:5→10`：[D1–D3 前端](../output/freereg_coarsepose/thresholdfree/pair_diagnostics/previews/scene0030_02_5_to_10_front_end.png) / [位姿](../output/freereg_coarsepose/thresholdfree/pair_diagnostics/previews/scene0030_02_5_to_10_pose.png) / [D5 排名](../output/freereg_coarsepose/thresholdfree/pair_diagnostics/previews/scene0030_02_5_to_10_ranking.png)。
- `scene0197_01:0→5`：[达覆盖门槛但变差](../output/freereg_coarsepose/thresholdfree/pair_diagnostics/previews/scene0197_01_0_to_5_pose.png)。`scene0025_01:0→5`：[覆盖不足反例](../output/freereg_coarsepose/thresholdfree/pair_diagnostics/previews/scene0025_01_0_to_5_pose.png)。
- [生成脚本](figures/build_tf_global_pair_diagnostics.py)：在 `return-freereg` 环境中运行 `python idea-stage/figures/build_tf_global_pair_diagnostics.py --execute`；输出到本仓 `output/`。

## 先分清三代设计

1. **硬规则前端 `CP_REGION`**：目标 dense depth 区域生长、平面合并/补全、B/C/P 硬标签和几何验证门控；图像侧有另外的分支。
2. **12 月 16 日的自适应 / 连续原型**：先缩放多处米制阈值、尝试软特征；随后 `TF` 原型切到 rank 特征、Sinkhorn/GNC。两条路线都不是最终 `TF_GLOBAL`。早期 `TF_ICP` 代码把权重数组传入 `umeyama_points` 的 `estimate_scale` 位置而非 `w`（`continuous_icp.py:57` / `baseline_fixes.py:50`），随后 `except` 吞掉更新异常。这份 ICP 存档不能用来量化正常局部 ICP 与全局搜索的差距。
3. **12 月 17 日 `TF_GLOBAL`**：双侧连续局部几何 → 软平面混合 → 连续边缘显著性 → 直接几何全局搜索 → 复合分选姿态。最终不使用 Sinkhorn、SAM3 标签或显式输出匹配关系来求姿态。

## 问题如何发现、如何优化

### D1：局部几何不要过早二值化

- **怎么发现**：检查旧目标点云区域生长和 [12 月 16 日阈值审计](ADAPTIVE_THRESHOLD_REDESIGN_20261216.md#阈值清单)，在斜墙、显示器条带和桌面上发现连续物理表面也可能因为采样或估计法向变化触发断开。旧规则例如 `0.08 m` 深度跳变、`16°` 局部法向，[三对 probe](ADAPTIVE_THRESHOLD_PROBE_RESULTS_20261216.md) 的局部深度噪声中位数是 2.33、2.50、1.65 mm；同一 0.08 m 相当于不同噪声倍数。它说明绝对尺度不一致，不是阈值误判率。
- **怎么改**：保留连续的局部切平面残差、法向变化、log-depth 等，并以有效深度归一化平滑估计朝向相机的法向。不再用这些局部量即时判“能/不能连”。切平面残差是诊断特征，当前最终求解器没有把它单独作为边缘通道或损失权重；深度合法性检查仍存在。
- **看哪里**：同目标相机视野左侧画旧流程中横向相邻点的两条局部门，右侧画连续残差和法向变化。不是旧区域生长的完整等价图。代码 `region_sample_probe.py:117–151`、`thresholdfree_features.py:24–68`。

### D2：把平面归属作为软分配，不让连通性决定平面身份

- **怎么发现**：历史样本可看到显示器与桌面有效深度分成平行的断条，斜墙则会有碎区和伪缝。[显示器](../output/freereg_coarsepose/samples/proto3_monitor.png)、[桌面](../output/freereg_coarsepose/samples/proto3_table.png)、[墙面](../output/freereg_coarsepose/samples/scene1_leftwall_crop.png) 是旧区域提取/补全诊断图，**不是**最终 D2 的结果。自适应缩放也没有消除依赖：[probe](ADAPTIVE_THRESHOLD_PROBE_RESULTS_20261216.md) 中 `scene0588_02:0→1` 的保留区域从 17 变 15、B 边像素从 32 变 0。
- **怎么改**：对已有有效点拟合软平面混合，用 Student-t 平面距离得分及连续法向一致性，通过 BIC 在 `K=1…6` 中选分量数，传递后验分布、熵、邻接后验变化，不把 `argmax` 当后续硬标签。加权 PCA 是启发式参数更新；这个模块不填深度洞，也不保证分量对应真实平面。低熵只表示所选模型内分配集中。
- **看哪里**：旧最大硬区域/其它区域/未分配，与新最大后验和熵对照。旧新网格 stride 2/4，不据此报精度增益。代码 `cloud_struct_region.py:16–58`、`thresholdfree_features.py:87–196`。

### D3：把边当连续证据，并避免并列秩捏造显著性

- **怎么发现**：旧边缘提取用深度跳变/二面角切 B（遮挡边）、C（折线）、P（弱缝），再清理短骨架。噪声或倾斜面能造成错误类型；小边可能被删。旧区域图见 [三对历史样本](figures/region_samples_3pairs.png)。切到连续后，Codex 评审又从右秩实现发现：如果整列值相同，`searchsorted(..., side='right')/n` 一律给 1，即使全部是零。
- **怎么改**：融合邻接后验余弦距离、法向差、log-depth 差、`normal_var` 差。各通道用并列中秩 × 相对幅度，再跨通道和邻边平均。零变化时由旧右秩 1 变为 `0.5 × 0 = 0`；非零常量的单项贡献可以接近 0.25，并不必然为零。深蓝只表示当前场的高分，不意味着 GT 真边。
- **看哪里**：旧 B/C/P 骨架、新中间后验边界、新连续边缘分，以及两侧 3D 的归一化边权。代码 `cloud_region_edges.py:30–106`、`thresholdfree_features.py:199–237`。

### D4：从先找稀疏匹配转到直接搜索，并压制沿平面滑动

- **怎么发现**：历史 [匹配 probe](ADAPTIVE_THRESHOLD_PROBE_RESULTS_20261216.md) 中固定描述子阈值几乎全收（约 97–100%），比值规则又只留约 7–10%；[阶段总档](../refine-logs/EXPERIMENT_TRACKER.md) 中首个 `TF` Sinkhorn/GNC 原型两组 24 对均为零历史召回。早期全局阶段的评分审计再发现 point-to-plane 的盲区：沿墙切向平移可以基本不改变法向残差，错位的墙面也可能得高分。[早期诊断脚本](../output/freereg_coarsepose/tmp/score_probe.py) / [阶段评审记录](THRESHOLD_FREE_GLOBAL_RESULTS_20261217.md#评审与修复codex-gpt-6-astra-xhigh-2-轮)。
- **怎么改**：在实际有限观测点上，用双向最近邻、边权、有符号法向、分别衰减的法向/切向残差构造连续亲和分。先做多起点的刚体全局搜索和加权精化，再对高分候选固定旋转、精化平移。切向项和有限观测范围能约束滑动，但不是硬半径截断，也不保证重复墙面有唯一解。
- **看哪里**：归档 early global v1 → 最终 TF-Global → GT 位姿叠图，使用同一点、同视角、同坐标范围；这是阶段版对照，**不是仅切换切向项或 D4 的消融**。代码 `continuous_global.py:91–148,159–248`。

### D5：用候选间相对证据选姿态，不用硬门控说过/不过

- **怎么发现**：旧验证器要同时过深度差、像素距离、覆盖和样本数等门。历史 `CP_REGION` dev24 接受 16 对、其中 4 对错误；test24 只接受 2 对、其中 1 对错误。候选审计也发现对同一对做简易 z-score 或 rank 标准化，AUC 反而从 0.762 降到 0.617 / 0.631（历史 GT 判别口径）。这说明硬门和简单归一化都不能替代有辨识力的几何证据。[阈值审计](ADAPTIVE_THRESHOLD_REDESIGN_20261216.md) / [候选 probe](ADAPTIVE_THRESHOLD_PROBE_RESULTS_20261216.md) / [总档](../refine-logs/EXPERIMENT_TRACKER.md)。
- **怎么改**：当前源码把保留的原始与精化候选用 `sharp + 0.05 × robust` 排序。锐分强调高边权交会，稳健分保留部分普通表面证据。初始池含 identity，最终存档默认仅保留前 20 项；不保证其包含 identity 或 GT 附近的姿态。排序不是校准置信概率，也不做无解拒绝。代码 `continuous_global.py:173–180,218–259`。
- **看哪里**：归档分数、RRE、RTE 按同一个保存 rank 列出，观察“最高分是否同样是最小误差”。尝试用当前代码重算 `scene0030_02:5→10` 的归档候选，20/20 分数未通过一致性校验（最大绝对差约 0.00190）；原因未定位，**不画早期分数与最终分数跨尺度对照，也不把重算的 robust-only 当成归档消融**。

## 同 pair 位姿对照：RRE（度）/ RTE（米）

| ScanNet `test24` pair | 原始 `overlap.txt` | 早期全局 v1 | 最终 TF-Global |
|---|---:|---:|---:|
| `scene0030_02:5→10` | 54.23% | 4.14° / 0.108 m | 3.94° / 0.064 m |
| `scene0146_02:5→10` | 60.32% | 4.12° / 0.118 m | 1.56° / 0.081 m |
| `scene0197_01:0→5` | 53.00% | 4.32° / 0.030 m | 13.48° / 0.088 m |
| `scene0025_01:0→5`（排除，事后诊断） | 18.40% | 91.78° / 1.420 m | 97.55° / 1.543 m |

前三对是**该历史 test24 筛选后的全部**，不是整个 ScanNet test；最后一对只作反例。两对改好，一对覆盖达标但改差。源→目标方向复算，GT 只在离线读；图中 GT 参考用的是原始 DA3 点云，不是源 GT depth。这里不报告协议 RR：当前统一评测用目标点云→图像方向的点云 RMSE，不等同于历史位姿阈值 RR。无显式对应输出，不报告 IR/FMR。

归档输入：`output/freereg_arch/manifests/scannet_test24.json`；`output/freereg_coarsepose/thresholdfree/{overlap_screen_source,test24_TF_GLOBAL_v1,test24_TF_GLOBAL,test24_TF_GLOBAL_metrics}.json`。可视化用当前相同采样规则重建，不把当时的点权重当作已逐值验证。

**评审处理。** 已提交 Codex `gpt-6-astra` / `max` 方案评审（会话 `01a283eb-017f-76a2-a0c0-cde7b154eead`）；采纳 ICP 更新异常、源→目标方向、候选池截断和 D3 零/非零常量区别等核对意见。实测分数不一致后撤回原计划的 D5 固定池重评分对照，不影响原归档位姿和候选误差的重画。同一评审会话复核已执行的 notebook、脚本和记录后未报阻断项。

## 追加：当前目标函数复算（2026-12-17，不改原归档、不调参）

- 对 `scene0197_01:0→5`：早期 v1 4.32°/0.030m，最终 13.48°/0.088m。
- 当前目标函数复算（不是旧归档分）：`obj_sel(w_exp2,w_floor0,n_eval400)` old .01994 / final .02242 / GT .01955；`obj_search(w_exp1,w_floor.3,n_eval350)` old .15693 / final .15645 / GT .15110；复合 `sel+0.05*search` old .02798 / final .03034 / GT .02730。
- 从 old 或 GT 用当前 IRLS 精化都会漂移（~11.4°/.195m），且归档前20中已有 rank3 6.48°/.072m、rank4 7.62°/.053m 候选未被选中。
- 解读：early v1 更好直接原因是 D4/D5 目标与选择准则从旧尺度/旧目标变为当前 sharp（`w_exp=2,w_floor=0`）有限支撑 Welsch + 0.05 复合权重，当前锐利目标在重复平面/DA3深度偏差下偏好错误平面重合；另有旧 `data/scannet` dense depth 与当前 `datasets/scannet_gen` 目标深度口径差异。详细记录见 `TF_GLOBAL_OPT_20261217.md`。
