# Geometry-Constrained Bidirectional Point Cloud Registration for Thin, Sheet-Like Heritage Artifacts

- arXiv: 2610.07793 (arXiv 2610.07793)
- 摘要: Non-contact three-dimensional reconstruction of thin, sheet-like heritage artifacts poses significant geometric and registration challenges. Due to their fragility, these artifacts cannot be suspended or equipped with artificial markers, necessitating independent acquisition of their front and back surfaces. Subsequent registration proves difficult due to the limited number of shared geometric features and the scarcity of explicit physical constraints, which may result in rotational ambiguity, instability, and structural collapse during iterative optimization. To address these challenges, we propose a geometry-constrained bidirectional point cloud registration method specifically tailored for thin, sheet-like heritage artifacts. The method integrates semantic-guided preprocessing, Principal Component Analysis (PCA)-based geometric normalization, and a thickness-aware registration strategy. The estimated physical thickness is incorporated as a geometric constraint to preserve structural integrity during registration. Rotational ambiguity is resolved by evaluating a finite set of global rotation hypotheses, each refined using the point-to-plane Iterative Closest Point (ICP) algorithm, with the optimal transformation selected via a geometry-aware fitness criterion consistent with the thickness scale. Experimental results show that the proposed method achieves competitive or improved performance in most cases, particularly in projected area consistency and physically plausible front-back alignment. In addition, the thickness-aware constraint and rotation hypothesis evaluation reduce the risk of degenerate configurations in which the two surfaces are incorrectly flipped while still yielding deceptively acceptable numerical scores, supporting reliable non-contact digitization of delicate and thin heritage artifacts. Implementation details are available at this https URL.

## 创新点
薄片文物的几何约束双向配准：PCA 几何归一化 + 厚度先验约束 + 有限全局旋转假设 + point-to-plane ICP 精化 + 几何感知适应度选择。

## 模块拆解
语义预处理；PCA 归一化；厚度约束；旋转假设枚举；point-to-plane ICP；fitness 选择。

## 解决了什么
减少薄片翻面等退化构型；投影面积一致性与物理合理性提升。

## 未解决/回避的问题
领域特定（薄片、厚度）；旋转假设靠枚举；没有解决尺度未知与跨模态。

## 失效场景
无厚度先验、非薄片场景、初始旋转假设覆盖不足。

## 对本项目的可迁移点
"多旋转假设 + 点到面 ICP + 几何适应度选择"正是我们方向 B 的模板；选择准则应是几何的，而不是仅相似度分数。
