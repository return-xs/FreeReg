# TF_ANCHOR：方向均衡结构核 + 局部锚点关系一致性（2026-12-18）

## 研究动机
针对“墙面约束朝向、柜子前沿/有限边/拐角约束沿墙切向滑移”的物理理解，以及 TF_MIX log-mixture 失败（奖励高覆盖错姿）。本分支冻结 `TGT_CONF_ADAP_V2` target 场、源缓存、D1–D3 与旧 Stage1 robust DE 候选器，研究 D4/D5 双通道单一连续分数（training-free、无 GT、无硬阈值）：
1. **方向均衡结构通道**：旧 sharp 各向异性 Welsch 核（`w_exp=2,w_floor=0`，实验用固定共享带宽 `sg=.15,st=.40` 作为控制条件，另实现共享输入统计 adaptive 带宽但实测明显更弱）+ IDW 连续法向方向密度逆权 `alpha_i ∝ 1/(1/3+n_i^T M_X n_i)` + 连续朝向 `clip(dot,0,1)^2`（去掉 0.2 常数底）。
2. **锚点关系一致性通道**：fixed kNN(k=8) 局部关系描述，比较源/目标最近匹配点的归一化邻距与相对法向变化，按连续锚点特异性 `spec = w * mean(1-|n_i·n_j|)` 加权，用于在墙面贴住后约束切向滑移。
3. **归一化与组合**：两通道均作为归一化加权均值放入 [0,1]，等权平均成一个单一连续主分数；Umeyama 一步提案 + SE(3) chord 回溯 `alpha=1,.5,.25`，同一冻结分数严格提升才接受；raw/refined/identity 全保留。结构图 `idea-stage/figures/tf_anchor_flow.png`。

## 关键实现修正：通道尺度失配（2026-12-18 发现）
首版端到端结果（`tfanchor_*`、`tfanchor_w01_*`）与初次固定池诊断暴露/复算了严重实现问题：
- 原方向通道 `kernel = sum_i alpha_i * wP_eff_i * wQ_eff_j * kern_ij`，其中 alpha 归一化到 1 但 cw 未归一化，典型幅度仅 `~0.003–0.018`；anchor 通道 `sum beta_i * sim_ij` 为规范加权均值、典型 `~0.865`（且变异 0.85–0.88）。
- 因此 `(1-w)*kernel + w*anchor` 即使 w=.5 甚至 .1 也被 anchor 通道绝对值淹没（如 pair_00173341：kernel 0.0035 vs anchor 0.865），所以 `w=.5` 与 `w=.1` 端到端结果几乎相同（RR 均 .2714/.6344），这是通道尺度失配，不是有效等权融合。**首版 `tfanchor_*` 结果作废为尺度失配诊断，不作为等权 TF_ANCHOR 结论。**
- 已修复（`anchor_global.py`）：方向通道改为规范加权均值 `kern = sum(alpha*cw*kern_ij) / sum(alpha*cw)`，正反双向各自分母；使两通道均在 [0,1] 且具有可比较幅度。修复后同一 5 对抽样 kernel 典型 0.22–0.42，anchor ~0.86。

## Codex 代码/方法评审要点（2026-12-18，gpt-6-astra max，只读复核；本会话 MCP 调用被工具环境标记不可用，agent 内协作复核）
1. **MAJOR（拓扑/空间锚定）**：当前 anchor 只按最近邻索引 j(T)/ip(T) 取匹配点描述子相似性，没有比较源邻居实际变换后的邻边对应，也没有惩罚多对一塌缩/远处局部相似错配；最近邻不变时 anchor 对位姿恒定，切换时跳变。尚不能提供真实连续切向约束。
2. **MAJOR（共同证据尺度）**：结构通道权重乘积 `wP² wQ²` 会随整体置信度缩放 c⁴/c²，而 anchor 权重用归一化 spec/sum(spec) 消除整体缩放；即便都 [0,1] 等权也非同尺度。建议尝试把 anchor 与结构几何响应同权 `A'_f = sum(w_i v_i w_{f,i} sim_ij)/sum(w_i)`（但仍只修证据语义，不解决重复结构）。
3. **MAJOR（有限边证据漏检）**：`spec = w * mean(1-|n_i·n_k|)` 在只有单平面的柜子前沿/轮廓处法向变化为零 → 特异性为零；弱法向噪声又会因归一化恢复总质量 1。要真正“有限边约束切向滑移”需补非零法向变化下的边界支撑不对称性证据并验证采样/遮挡底噪。
4. **确认无误**：方向密度 M_X/alpha 双向公式、w_exp=2/wfloor=0、正反坐标与法向旋转、SE(3) 回溯严格提升验收、候选保留/去重、当前缓存无 GT 进入评分、tr 在 old 带宽下未参与；minor：`solve_anchor_select` 未传 `sel_n_eval`、旧接口截断风险（当前未触发）、朝向 square 与 legacy 公式仅因 clip 后写法不同。

## 实验记录（v2 协议，GT 仅离线评测；标量 immediate；V2 冻结缓存）

### 修复通道归一化后的子集结果（7Scenes140 / ScanNet93；jobs16）
| 方法（old 带宽/square/dir_balance） | 7S140 RR / RRE / RTE / bad_total | SN93 RR / RRE / RTE / bad_total |
|---|---|---|
| base（旧 D4/D5，V2） | .3286 / 7.94° / .238 / 116 | .6129 / 4.32° / .164 / 48 |
| TF_ANCHOR 归一化修复, w=.5, anchor on | .2643 / 7.051° / .246 / 121 | .6237 / 4.532° / .154 / 45 |
| 方向通道单独（anchor off, w=.5） | .2643 / 7.256° / .248 / 121 | .5914 / 4.633° / .160 / 48 |
- 修复后等权融合相对方向通道单独：7S RR 同类但 RRE/RTE 改善（保持坏对集合），SN RR/RRE 改善（.5914→.6237，4.633→4.532），说明等权融合开始真正起作用；但双数据集仍未同时达到 base 不退化：7S RR 下降 .0643、bad_total 增 5；SN RR/bad 优于 base 但 RRE 4.532 略差 base 4.32。按预注册退出条件不替换默认 D4/D5。
- 首版尺度失配端到端子集（仅诊断，作废）：`tfanchor_w05/w01` 7S .2714/6.75/.251/bad121 与 SN .6344/4.90/.161/bad42；固定池初版方向均衡 7S .3286/6.85/.234/SN .5914/4.37/.163，加 anchor 等权初版 .2643/... 也受尺度失配影响。

### 全量评测（修复归一化后 TF_ANCHOR w=.5；冻结 V2；v2 协议）
固定配置：`bandwidth=old, orient=square, dir_balance=true, anchor=true, anchor_weight=0.5`；求解 7S 2629/2629、SN 551/551 无 error；求解 mean_time 7S 12.38 s/pair、SN 14.01 s/pair（单进程标量 immediate；FPS 约 0.08、0.07 pair/s，并行墙钟 7S 1023.4s jobs32 / SN 391.8s jobs20）。

| 数据集 | 方法 | RR | RRE mean | RTE mean | bad_pose rate / total | 逐对 RR 净增 |
|---|---|---:|---:|---:|---:|---:|
| 7Scenes test2629 | base TGT_CONF_ADAP_V2 + 旧 D4/D5 | .3286 | 8.279° | .2402 | .8280 / 2112 | — |
| 7Scenes test2629 | TF_ANCHOR 修复等权 w=.5 | .2951 | 8.499° | .2423 | .8476 / 2173 | -73（+140/-213） |
| ScanNet test551 | base TGT_CONF_ADAP_V2 + 旧 D4/D5 | .6191 | 4.959° | .1679 | .5549 / 319 | — |
| ScanNet test551 | TF_ANCHOR 修复等权 w=.5 | .6176 | 5.138° | .1567 | .5494 / 319 | +5（+55/-50） |

结果文件：`output/freereg_coarsepose/{7scenes,scannet_2d3d}/TF_GLOBAL_ANCHOR.json`、`compare_*_agreement_v2_tf_anchor.json`；日志 `TF_GLOBAL_ANCHOR.log`。
- **结论**：全量同样未通过预注册退出条件——7S RR/RRE/RTE/bad 全部退化；SN RR 微降（-.0015）且 RRE 退化，仅 RTE 与 bad_pose_rate 改善（bad_total 持平）。结合 Codex 指出的 anchor 拓扑/单面边界特异性问题和固定池/子集取舍，**不替换默认 D4/D5、不把 TF_ANCHOR 包装成改进**；默认继续 `TGT_CONF_ADAP_V2 + 原 base`。本分支仅保留失败/诊断记录，不测试 RGBDv2/TUM/12Scenes。
