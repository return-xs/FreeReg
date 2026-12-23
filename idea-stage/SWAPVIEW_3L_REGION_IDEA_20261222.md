# SwapView-3L 补充猜想：相似区域的位置信息（已实现诊断与 4 对区域提案 pilot）

## 用户想法
“rgb 原生场与 pcd 在 rgb 相机渲染结构场，匹配时是否能获取到相似区域的位置信息？”

## 已实现
- `swap3l_common.py` 新增：观测保留粗栅格 UV、原始 winner point ID `pid`（不影响基准 score）；`kernel_nearest_details()` 返回每条查询的最近邻索引、核 log 值、连续响应 `c_i` 与总 logL；`view_soft_proposal()` 对 `native_fwd/native_bwd/srcview/tgtview` 用 `c_i`（或 uniform/shuffle 控制）生成加权刚体 proposal。
- `region_diag.py`：对给定候选 T 输出：
  - 响应归一化概率 `rho_i=c_i/Σc`、响应加权图像位置质心/2D 协方差/有效支持；
  - 固定粗栅格上的连续局部极大值区域（无阈值、不删点）；
  - 每个匹配的查询 UV、最近邻及原始 winner point ID 可用；
  - 由 soft correspondence 位置做加权 Umeyama 的位姿 proposal（诊断）。
- `run_pilot.py --region-proposals {response,uniform,shuffle}`：三视图/双向提案先占用同一 24 次完整 J3 评分预算；所有已评分 probe（含被 D4 拒绝）进入 D5 池。无训练、无 GT 进推理、无阈值分类、无手工视图权重。

## 诊断结果（GT 仅离线比较；7 对 dev56 诊断）
- `srcview`：GT 相对固定错姿 (15°+0.15m) `logL` 多数更高；soft-pose 加权残差 GT 均值 0.103m vs 错姿 0.179m，GT<错姿 **7/7**。
- `tgtview`：GT 0.095m vs 错姿 0.154m，GT<错姿 **7/7**。
- 例：chess srcview GT 0.079 vs 错姿 0.188；tgtview 0.124 vs 0.235。
- 说明：匹配响应确实可用于定位相似区域/提取连续对应点，且其位置信息不是只能给出标量；但当前位置提案尚未带来方法级 RR 增益。

## 4 对区域提案 pilot（v3，24 probe 固定预算，dev56 已见 chess）
| 配置 | `SWAP3L_FULL` RR | RRE mean/med (°) | RTE mean/med (m) | bad |
|---|---:|---:|---:|---:|
| baseline（off） | .5000 | 3.655 / 3.527 | .1037 / .1054 | 3/4 |
| `response` | .5000 | 4.004 / 4.313 | .0958 / .1013 | 2/4 |
| `uniform` | .2500 | 5.023 / 4.405 | .1243 / .1025 | 2/4 |
| `shuffle` 负对照 | .5000 | 4.094 / 4.405 | .0939 / .1017 | 2/4 |

- native D5 top1 同 4 对 RR `.75`；所有区域提案配置未超过 native。
- 相对各自起点：response J3改善7/16、D5改善8/16、被D4接受4/16；uniform 3/16、4/16、2/16；shuffle 0/16、0/16、0/16。shuffle 提案全部被 D4 拒绝，说明置乱确实破坏了提案质量；拒绝机制挡住后，最终 response 与 shuffle RR 同为 .50、误差接近。
- 结论：位置配对在提案评分上有信号，但未转化为最终净 RR 增益；4 对太少，不能确认可靠位置利用。0.103 vs 0.179m 是条件于候选位姿的 soft-pose 拟合残差，不是 GT 对应误差或定位准确率。
- 忠实结论：位置信息可获取、可生成提案并参与同预算 D4/D5；目前只作为机制诊断，未接入默认，也未证明超过基线。

## 后续若要继续
- 在未见独立样本上预注册比较基线/response/uniform/shuffle 多个 seed 与更大预算；要求真实 J3/D5 改善与 paired W/L 同时支持位置配对贡献，才能考虑接入；不做固定视图权重/阈值/数据集调参。
