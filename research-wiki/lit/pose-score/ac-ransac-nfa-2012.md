# A Contrario RANSAC / NFA 假设验证（2004–2012）

- 代表工作：
  - Moisan & Stival, “A probabilistic criterion to detect rigid point matches between two images and estimate the fundamental matrix”, IJCV 2004.
  - Moisan, Moulon & Monasse, “Automatic homographic registration of a pair of images, with a contrario elimination of outliers”, IPOL 2012.
  - Moulon, Monasse & Marlet, “Adaptive Structure from Motion with a contrario model estimation”, ACCV 2012.
- 入口：https://www.ipol.im/pub/art/2012/mmm-oh/ ；https://enpc.hal.science/hal-00769266

## 创新点

用“非偶然性”原则替代 RANSAC 的手工内点阈值：一个几何事件（模型 + 内点集）如果在随机背景模型下出现的概率极低，才算显著。用 Number of False Alarms（NFA）度量：

```text
NFA(k) = N_tests · P_H0(至少 k 个内点)
```

对所有候选阈值/模型取 NFA 最小者；NFA ≤ 1 才接受。阈值由数据自动选，不需固定 5°/0.10 米。

## 解决什么问题

- 固定内点阈值跨场景/噪声失效。
- 高外点率下 RANSAC 的内点计数会被“偶然一致”误导。
- 需要给模型一个可比较的置信度，而不只是内点数。

## 模块拆解

1. 背景/零假设模型 H0（随机对应/随机位姿）。
2. 候选模型与不同阈值下的内点计数。
3. NFA 计算与最小化。
4. 模型接受/拒绝与置信度。

## 对本项目的启示

- 最直接可借：把“跨来源支持 k”换成“支持是否显著高于随机”的 NFA/p 值；阈值在一族归一化位姿距离上自动选。
- 对“两个错误候选互相支持”有原则性处理：如果错误模式在当前候选池里很常见，H0 下也会出现高支持，NFA 不会把它当显著。
- 可用置换检验近似 H0：固定候选位姿、打乱来源标签，重算支持分布；实现简单、无需训练。
- 需要把位姿距离归一化（旋转/平移分别），否则 NFA 的面积/体积项仍受尺度影响。

## 局限/失效场景

- NFA 的背景模型如果假设过强（如均匀位姿），真实场景的结构化错误模式可能偏离 H0；需要用置换/经验零分布校验。
- 需要测试多个阈值，计算量比硬计数大；候选只有 24 个时可接受。
- 原文面向 2D 几何模型，不是跨模态 I2P 候选池。
