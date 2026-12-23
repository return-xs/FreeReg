# 单一连续目标结果：7Scenes RR .532649 > 0.5165（2026-12-23）

## 设置
- 在**统一候选库**（现有 MVF frozen pool_unique：anchor+d4+sp_raw+sp_filled+sp_point；候选均来自同一 D1–D3 多视图结构场/同一连续/结构先验搜索产线，不新增分支）上，D5 **只保留一个连续几何准则：raw `fill.normal_dot`（目标填充结构场上的法向一致性）**，在每对候选中直接 argmax。
- **无 zscore、无 7 通道、无 3/4/2/1 固定权重、无阈值分类、无表型分支、无新训练**；GT 仅离线统一评测。
- 脚本 `experiments/freereg_ksc/run_single_normal_select.py`；输出 `output/freereg_ksc/single_normal_full2629.json`；wall 1.3s(48 jobs 诊断回放，非端到端FPS)。

## 结果（全量 2629，统一协议）
- **RR = 0.532649**（> FreeReg DA3 7S 0.516593；较此前单目标自然点能量 .34-.40 明确提升）
- RRE mean 8.158°；RTE mean .1857m；bad_pose 1684
- n_errors=0；固定分母/全部 pair 完整。
- 对照：同候选库固定权重 D5_MVF RR .542424 / RRE6.299 / RTE.1693 / bad1639 更高精度；单一 normal_dot 已过 RR 门但 RRE/RTE/bad 较差，必须披露。

## 架构故事与诚实边界
- 新故事：多视图结构场候选库 → **单一几何一致性（目标侧结构法向对齐）argmax**；去掉了七通道和固定权重，不再用权重堆叠。
- 但 D4 候选库仍是既有 frozen 多视图 pool_unique（anchor+d4+三路 SP 提案的联合去重），**“D4 来源固定拼凑”问题没有彻底消失**：本结果是“单一 D5 目标 + 现有统一候选库”的合规候选结果，不能宣称自然单一 D4 已解决。
- 后续若继续优化故事：应把 D4 也改成同一候选生成算法自然产出且保持此单一 D5 准则；不回到多通道固定权重。
