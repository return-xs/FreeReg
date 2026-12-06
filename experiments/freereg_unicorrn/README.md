# freereg_unicorrn：冻结 UniCorrn 描述子替换 FreeReg 特征

## 状态（2026-12-04）

方案与模型图已完成；特征-only 入口已实现并在 48 对上跑通（每对 1408×256）；A/B/C/Aw 评测已跑 48 对（待写入结果）。**全量 1,210/342/4,660 与端到端速度尚未跑。**

## 动机

冻结推理链的评分/剪枝/种子/搜索、选择器、免训练表示替换（Utonia、伪 RGB）都已阴性；瓶颈是候选池缺失与真假边不可分。按用户要求与方案一/方案三，整体替换“SD1.5/ControlNet 扩散特征 + FCGF + 拼接”为冻结 UniCorrn 原始 Stage2 的图像/点云/联合编码 + 两侧 256 维描述子头，保留原互选/剪枝/求解；不训练。

## 文件

| 文件 | 作用 |
|---|---|
| `feature_only.py` | 特征-only 入口：图像/点云/联合编码 + 两侧 256 维描述子；不跑查询解码/坐标回归 |
| `run_48.py` | Py3.11 环境提取 48 对描述子，保存到 `output/freereg_unicorrn/desc/` |
| `eval_free.py` | Py3.8 环境跑 A/B/C/Aw 四臂；同一互选/τ=0.3/变体求解器 |
| `screen_a.py` | 用 A 臂两次求解均成功筛控制样本，冻结 `pairs_48_screened.json` |
| `build_pairs.py` | 旧 48 对抽样（已被 screened 替代） |
| `pipeline/` | 从 `FreeReg/pipeline` 复制的完整快照，未原地改 |

## 四臂

- A：FreeReg 变体单次（DA3 + 严格输入 + τ=0.3 + 加权 RANSAC 20 px/2000/seed0 + 10→5 精修 + pose_fix；ScanNet 4660 对 RR=84.7%）。
- B：UniCorrn 256 维描述子 + 同一后端。
- C：B + 固定共享白化（共同均值/协方差、两侧各 50%、90%+10% 各向同性、同变换、再单位归一化）。
- Aw：A 的 416 维 + 同一白化。

## 复现

```bash
# 1) A 臂筛选控制对（Py3.8）
CUDA_VISIBLE_DEVICES=2 python experiments/freereg_unicorrn/screen_a.py

# 2) 提取 UniCorrn 描述子（Py3.11 return-unicorrn）
CUDA_VISIBLE_DEVICES=2 /mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python \
  freereg_unicorrn/run_48.py

# 3) 四臂评测（Py3.8）
CUDA_VISIBLE_DEVICES=2 python experiments/freereg_unicorrn/eval_free.py --reps 3
```

## 权重与隔离

只用 `UniCorrn/pretrained_models/UniCorrn_Large_Stage2.pth`（原始 Stage2）。本机 `UniCorrn_Large_Stage2_{12scenes,ScanNet,Sun3D,TUM}.pth` 与 `model_best_img2pcd_*` 微调权重隔离不用。实验前记录 SHA256。

## 边界

- 48 对是困难+控制判别集，成功率不能外推整库。
- KITTI 只作不退步筛查。
- UniCorrn 原始 Stage2 训练数据含 7Scenes/3DMatch；redkitchen 已排除，其他交集待核查。
- 未做全量六指标与端到端 3× 速度；小试通过才进入。
