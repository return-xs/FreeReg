# 给 GPT 的模块清单与 AGENTS 更新（2026-12-04）

## 1. 用户刚更新的 AGENTS.md「模块创新经验」新增段

> 另外在制定研究方案时，要大胆尝试其他论文的模型模块，不要仅仅局限于在 baseline 上做一点适配、改动，这样的改动早就被别人尝试过了。我举个例子，比如 VGGT 用多层 transformer 去优化了一个 camera token，最后用这个 token 预测出 4 种结果，那我们就可以考虑当前 baseline 中存在的问题，是否也可以转换成一个 token 去优化？

用户补充的硬约束：
- 不允许训练（包括微调、重训匹配器、训练适配器）。
- 要做“替换 baseline 原有模块”（FCGF、ControlNet 等），不是加小模块。
- 可以只用现成预训练权重做零样本推理；替换后再做免训练适配。

## 2. 本机可直接用的论文模块与权重

| 模块 | 本地路径 | 权重 | 规模/环境 | 接口 | 能替换什么 | 风险 |
|---|---|---|---|---|---|---|
| UniCorrn img2pcd（CVPR 2026） | `/home/data/return/paper_exam/UniCorrn` | `pretrained_models/UniCorrn_Large_Stage2_TUM.pth`（2.3G，TUM 单独微调，与 3DMatch/ScanNet/KITTI 无场景重叠） | 24 层 ViT-L 图像编码 + PTv3 点云编码 + 12 层统一编码 + 8 层 query 解码；Py3.11/torch2.7 的 `return-unicorrn` 环境 | `model.forward_img_to_pcd(src_img, sample, query_pos_2d)`；需要 target points 归一化、grid_coord、lengths、points_norm_meta；输出 `corr_predictions`（目标三维点） | 整个 ControlNet+FCGF+互选匹配分支；查询 token 跨模态迭代后直接出对应 | 需要把 FreeReg 的 3DMatch/ScanNet/KITTI 配对转成 UniCorrn 数据格式；模型大，单对推理可能 0.3–1 秒；TUM 微调后是否泛化未知 |
| UniCorrn 通用 Stage2 | 同上 | `UniCorrn_Large_Stage2.pth`（2.3G） | 同上 | 同上 | 同上 | 训练数据混合，可能含 ScanNet/Sun3D/12Scenes，评测污染风险高 |
| UniCorrn img2pcd “all” | 同上 | `model_best_img2pcd_dino16_all.pth`（3.1G） | 同上 | 同上 | 同上 | 明确混合训练，污染风险最高；只能作上限参考 |
| VGGT（CVPR 2025） | `/home/data/return/paper_exam/vggt` | `model.pt`（4.7G） | 24 层 1024 维 aggregator，4 个 register token + camera token；需 torch 2.3+ | `forward(images[S,3,H,W])` → `pose_enc`、`depth`、`world_points`、`track`（给定 query 像素） | 用 camera token 直接回归相对位姿；或用 track head 在源 RGB 与目标深度渲染图之间追踪查询点，替换 ControlNet+FCGF+互选 | 目标侧只有点云，必须渲染成图；深度渲染图对 VGGT 是分布外；单对可能 1–2 秒 |
| DINOv2 ViT-L/14 | `/home/data/return/paper_exam/UniCorrn/pretrained_models/dinov2_vitl14_pretrain.pth`（1.2G） | 同上 | 需 Py3.11 环境（FreeReg 的 py3.8 没有 dinov2 包，timm 也坏了） | 图像 → patch 特征 | 替换 ControlNet 图像特征分支（源 RGB + 目标深度渲染图） | 深度渲染图对 DINOv2 分布外；只有单尺度 patch 特征 |
| Depth Anything 3 | HF cache `models--depth-anything--DA3METRIC-LARGE`、`DA3NESTED-GIANT-LARGE` | 已有 | 需 DA3 环境 | RGB → 深度 | 替换 ZoeDepth；也可试 DA3 编码器特征 | DA3 已试过：方向正但门槛未过；不能重复计为本轮贡献 |
| Utonia | `/home/data/return/paper_exam/Utonia` | tiny 已下 | `return-unicorrn` | 点云 → 逐点特征 | 替换 FCGF | 已试阴性（24 对 0/24、60 对 1/60），不重复 |
| LitePT / GLASS / FlashVGGT | 本地有代码 | **无可用权重** | — | — | — | 不能零样本用；需训练，违反约束 |
| SD3 / FLUX | 本地未找到权重 | 无 | — | — | 替换 SD1.5+ControlNet | 需下载大权重；本机未验证 |

## 3. 候选的 token 化改写

- **UniCorrn 路线**：每个源查询点是一个 query token，目标点云是 point token，经 12 层统一编码 + 8 层 query 解码，token 直接回归目标三维点。它已经把“对应”写成了 token 优化问题，且有权重、免训练。替换的是 ControlNet+FCGF+互选整条匹配链。
- **VGGT 路线**：camera token 经 24 层交替注意力优化，直接回归相机位姿/深度/点图。可以把“源 RGB + 目标深度渲染图”当两视图，读第二帧 camera token 得相对位姿；或用 track head 得查询点对应。替换的是匹配+求解整条链。
- **DINOv2 路线**：只替换图像特征提取器，改动最小，但也最接近“在原 baseline 上小改”，可能不符合用户“大胆换模块”的要求。

## 4. 需要 GPT 明确回答

1. 主方案选哪一个（UniCorrn / VGGT / DINOv2 / 其他），为什么它符合“替换模块 + token 化”而不是小改。
2. 具体 forward 接口与数据适配；如何在 2 小时内跑通 72 对。
3. 三臂（原 baseline / 只替换模块 / 替换后免训练适配）与门槛。
4. 污染与公平性：UniCorrn TUM 权重、VGGT 预训练数据、DINOv2 预训练数据各自与三库的重叠风险。
5. 若 UniCorrn/VGGT 都不可行，备选是什么；不要回到训练。
