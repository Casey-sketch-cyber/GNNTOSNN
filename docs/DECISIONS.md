# 决策记录

> 记录重要的取舍，防止后来的 AI（或人）在不知道原因的情况下推翻重来。新的写在上面。待定的决策在 `docs/DISCUSSION.md`，负责人拍板后抄到这里。

| 日期 | 决策 | 原因 | 放弃的方案 | 记录者 |
|---|---|---|---|---|
| 2026-12-08 | 论文表述定为“视觉 GNN（尤其是动态图 GNN）的 ANN→SNN 转换，检索范围内未见工作”；点云转换（Lan 等、Adaptive Calibration）只作“max 是转换障碍”的旁证 | PointNet、PointCNN、KPConv 不是 GNN；Spiking PointCNN 是直接训练，不是转换；Lan 等和 Adaptive Calibration 要先把 max 改成平均再重训。负责人确认 | 写成“没人做过视觉图转 SNN”（过宽，可被反驳）；把点云转换当先例（不准确） | claude |
| 2026-12-08 | 本课题从文献树 v2 的“论文一”展开，先做研究方案 v0.1，经 Gemini 审阅、负责人拍板后再实施 | 负责人要求实施前先与 Gemini 把数据集与对比方法沟通清楚 | 直接开始写实验代码 | claude |
