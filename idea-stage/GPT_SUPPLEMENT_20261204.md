# 待发送给 GPT 的补充（等当前回复结束后发送）

用户刚更新了 `AGENTS.md` 的「模块创新经验」，新增：

> 另外在制定研究方案时，要大胆尝试其他论文的模型模块，不要仅仅局限于在 baseline 上做一点适配、改动，这样的改动早就被别人尝试过了。我举个例子，比如 VGGT 用多层 transformer 去优化了一个 camera token，最后用这个 token 预测出 4 种结果，那我们就可以考虑当前 baseline 中存在的问题，是否也可以转换成一个 token 去优化？

用户的硬约束：**不允许训练**；要替换 baseline 原有模块（FCGF、ControlNet 等），不是加小模块；可以只用现成权重做零样本推理，替换后再做免训练适配。

本机可直接用的模块（详见 `idea-stage/GPT_MODULE_INVENTORY_20261204.md`）：

1. **UniCorrn img2pcd（CVPR 2026，600M 参数）**
   - 权重：`UniCorrn/pretrained_models/UniCorrn_Large_Stage2_TUM.pth`（2.3G，TUM 单独微调，与三库无场景重叠；另有通用 Stage2 与混合 “all” 权重，污染风险更高）。
   - 接口：`model.forward_img_to_pcd(src_img, sample, query_pos_2d)`；输入源 RGB、目标点云（归一化 + grid_coord + lengths + points_norm_meta）、查询像素；输出 `corr_predictions`（目标三维点）。
   - 可替换：ControlNet + FCGF + 互选整条匹配链；查询 token 经 12 层统一编码 + 8 层解码直接回归目标点，正好是“把对应写成 token 优化”。
   - 环境：`return-unicorrn`（Py3.11/torch2.7）；本机已有 Sun3D/ScanNet/7Scenes/TUM 的 UniCorrn 格式元数据，但 FreeReg 的 3DMatch 场景名不同，需要自定义 metadata（约 100 行）。

2. **VGGT（CVPR 2025）**
   - 权重：`vggt/model.pt`（4.7G）；24 层 1024 维 aggregator，4 个 register token + camera token。
   - 接口：`forward(images[S,3,H,W])` → `pose_enc`、`depth`、`world_points`、`track`；可读第二帧 camera token 得相对位姿，或用 track head 在源 RGB 与目标深度渲染图之间追踪查询点。
   - 可替换：匹配 + 求解整条链；但目标侧只有点云，需要渲染成图，深度渲染图对 VGGT 是分布外。
   - 环境：需 torch 2.3+，`return-unicorrn` 可能可用；单对 1–2 秒。

3. **DINOv2 ViT-L/14**
   - 权重：`UniCorrn/pretrained_models/dinov2_vitl14_pretrain.pth`（1.2G）。
   - 可替换：ControlNet 图像特征分支；改动最小，但也最接近“在原 baseline 上小改”，可能不符合用户“大胆换模块”的要求。

4. **DA3**：HF cache 已有；已试过，方向正但门槛未过，不能重复计为本轮贡献。

5. **LitePT / GLASS / FlashVGGT**：本地有代码但无可用权重，不能零样本用。

请据此重做方向决策，并明确：
- 主方案选哪一个，为什么它是“替换模块 + token 化”而不是小改；
- 具体 forward 接口、数据适配、2 小时内如何跑通；
- 三臂（原 baseline / 只替换模块 / 替换后免训练适配）与三库六指标门槛；
- 污染与公平性（UniCorrn TUM 权重、VGGT/DINOv2 预训练数据与三库的重叠）；
- 若 UniCorrn/VGGT 都不可行，备选是什么，不要回到训练。
