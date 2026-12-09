# GNNTOSNN：视觉图神经网络的免训练 ANN→SNN 转换

第一次把视觉图神经网络在**不改结构、不重训**的前提下转成低时间步脉冲网络，覆盖固定图（MobileViG、ST-GCN 等）和每层按特征重新选邻居的动态图（ViG、Pyramid ViG、DGCNN 等）。先测清楚各类模型转换后在哪里坏、为什么坏，再针对最难的动态图给出转换方法。目标是顶会或顶刊。

## 当前阶段

**研究方案 v0.1 讨论中**：
1. 等 Gemini 审阅；
2. 负责人拍板决策 D1–D12；
3. 方案升到 v1.0 后才开始实验。

## 先读哪些

| 文件 | 内容 |
| --- | --- |
| [`docs/PROPOSAL.md`](docs/PROPOSAL.md) | 研究方案：问题、难点、假设、数据集、对比方法、指标、阶段与判据、时间线、风险 |
| [`docs/DISCUSSION.md`](docs/DISCUSSION.md) | 需要定下来的 12 个决策，每条有选项和 Claude 的建议，等 Gemini 意见和负责人拍板 |
| [`docs/INNOVATION.md`](docs/INNOVATION.md) | 创新点评估：定位、四种情况、风险、核心贡献与大胆尝试 |
| [`tasks/01-gemini-proposal-review.md`](tasks/01-gemini-proposal-review.md) | 给 Gemini 的任务：审阅、核实 11 项事实、参与讨论 |
| [`AGENTS.md`](AGENTS.md) | 所有 AI 的工作规则 |

## 方案要点（详见 PROPOSAL）

- **空白**：检索范围内（截至 2026-12-08），已发表工作中未见视觉数据上的 GNN 转换，固定图和动态图都没有；动态图是其中现有方法完全处理不了的一类。已有的 GCN 转换只在文本图（One-Spike）和触觉图（PMSM，需重训）上；点云网络（不是 GNN）的转换都先把 max 改成平均再重训。
- **三个难点**：
  - 选邻居是离散决策，误差会让邻居翻转；
  - max 作用在有符号差值上，而且对噪声取 max 会系统性高估；
  - GELU 前有负值。
- **数据集**：
  - 主线：ImageNet-1K（ViG、Pyramid ViG，加 MobileViG / MobileViGv2 作对照）；ModelNet40（DGCNN、原版 PointNet++）。
  - 应做：ScanObjectNN、ShapeNetPart、NTU RGB+D（HD-GCN、ST-GCN）。
  - 锚点：CIFAR10 超像素图（GCN、GatedGCN）。
- **对比方法**：
  - 免训练转换：率编码、Adaptive Calibration、Bu 等、DCGS / ECMT、FTBC 等，统一配同一套图适配器；
  - 需重训的参照：Lan 等，以及点云上的 QCFS；
  - 直接训练的脉冲网络：只引数字；
  - 同比特训练后量化。
- **关口**：先做失效普查（G1）。如果“动态拓扑”或“有符号 max”没有造成额外失效，就改方向，不硬做方法。

## 交给 Gemini 时可以直接发这段话

```
请 clone https://github.com/Casey-sketch-cyber/GNNTOSNN ，先读 AGENTS.md，
然后按 tasks/01-gemini-proposal-review.md 完成任务 01：
审阅 docs/PROPOSAL.md、核实 V1–V11、在 docs/DISCUSSION.md 里填写你对 D1–D12 的意见。
在分支 gemini/proposal-review 上工作，做完推送并创建 PR，不要合并到 main。全程用中文。
```

## 相关仓库

- [Casey-sketch-cyber/gnn2gsnn](https://github.com/Casey-sketch-cyber/gnn2gsnn)：文献树、文献核查、Notion 讲解。
- [Casey-sketch-cyber/findInnovation](https://github.com/Casey-sketch-cyber/findInnovation)：找创新点的方法。
- [Casey-sketch-cyber/ai-workflow](https://github.com/Casey-sketch-cyber/ai-workflow)：多 AI 协作规范。
