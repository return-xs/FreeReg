# Mira-Scene: Pixel-Aligned Layouts for Generative 3D Scene Reconstruction（2026）

- 链接：https://arxiv.org/abs/2609.23796
- 作者：Yang-Tian Sun, Tianjia Liu, Zehuan Huang, et al.
- 版本：arXiv 2609.23796，2026-09-20

## 创新点

用像素对齐的 Canonical Coordinate Map（CCM）把物体像素映射到有界规范空间，结合单目几何的 scene-space Point Cloud Map 得到稠密 canonical-to-scene 对应，再用鲁棒几何对齐求物体变换；避免稀疏、无界的位姿回归。

## 解决什么问题

单图 3D 场景生成中，物体布局用稀疏位姿变量难学、泛化差；改用稠密有界对应。

## 与本问题相关的细节

公开页面明确：不用固定内点阈值，而是按相机空间点云的空间范围设自适应阈值

```text
δ = α · || max(p_cam) − min(p_cam) ||₂,  α = 0.02
```

使阈值对单目几何的非米制尺度不敏感。

## 对本项目的启示

- 可直接借用“平移阈值 = 场景范围比例”的思想：把 0.10 米换成 `α · 场景尺度`，室内外统一。
- 场景尺度可用源深度中位值/目标点云包围盒/候选内点空间跨度；不要用固定数据集的米制值。
- 但这是场景重建，不是配准共识；没有解决“错误共识”与“来源可靠性”。

## 局限/失效场景

- 依赖单目几何质量；场景范围估计错误会放大阈值。
- 只给内点阈值，不给位姿假设打分/聚类。
