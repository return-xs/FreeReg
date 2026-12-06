# freereg_geomadapt（已停止：用户明确不允许训练）

2026-12-04：按外部评审第一版方向，准备做“冻结骨干 + 轻量训练式几何适配器”的两小时判别实验。用户随后明确否决：**不允许任何训练**，要求按方案一/方案三去寻找可替换 baseline 组件的论文模块（例如 FCGF、ControlNet），在替换后的模型上再做免训练适配。

因此本目录**不作为本轮方法**：
- `build_splits.py` 与 `splits/` 只保留为数据划分记录（72 对诊断清单、7Scenes 训练/验证划分），不再用于训练。
- `pipeline/` 是从 `FreeReg/pipeline` 复制的完整快照，保留作对照；本轮不会改它。
- 不创建训练脚本、不训练任何权重。

新的模块替换方向见 `refine-logs/FINAL_PROPOSAL_20261204_module_replace.md`（待 GPT 返回后写）。
