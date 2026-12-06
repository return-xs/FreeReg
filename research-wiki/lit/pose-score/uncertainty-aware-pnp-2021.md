# Uncertainty-Aware Camera Pose Estimation from Points and Lines（2021）

- 链接：https://openaccess.thecvf.com/content/CVPR2021/html/Vakhitov_Uncertainty-Aware_Camera_Pose_Estimation_From_Points_and_Lines_CVPR_2021_paper.html
- 作者：Alexander Vakhitov, Luis Ferraz, Antonio Agudo, Francesc Moreno-Noguer
- 版本：CVPR 2021

## 创新点

把像素噪声和三维点/线不确定性传播到 PnP 位姿协方差；给出 point residual covariance 的组合形式，并在优化中使用不确定性加权。

## 解决什么问题

普通 PnP 只给点估计，不给位姿不确定性；不同对应的噪声不同，等权优化会被噪声大的对应拖偏。

## 模块拆解

1. 2D 像素协方差 + 3D  landmark 协方差。
2. 残差协方差传播。
3. 不确定性加权 PnP/精修。
4. 输出位姿协方差。

## 对本项目的启示

- 支持项的带宽不应是固定米制值，而应是 `Σ_i + Σ_j` 的函数；两个候选的位姿协方差越大，允许的“共识距离”越大。
- 工程上可从最终内点的重投影 Jacobian 组 `JᵀWJ`，求逆得 6×6 协方差；要加秩/条件数门控，避免退化时过度自信。
- 协方差可作为 Mahalanobis 距离的度量，替代 5°/0.10 米。

## 局限/失效场景

- 需要对应级噪声模型；本项目跨模态深度误差不是简单高斯。
- 逆 Hessian 在对应相关/退化时会高估精度；需要门控。
- 只解决“单候选不确定性”，不解决多候选错误共识。
