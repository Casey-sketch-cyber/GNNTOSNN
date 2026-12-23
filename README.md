# GNNTOSNN：视觉图神经网络的免训练 ANN→SNN 转换

已发表工作中，未见视觉数据上的图神经网络（GNN）转脉冲网络（SNN）的工作。本项目要第一次把视觉 GNN 不改结构、不重训地转成低时间步脉冲网络，并按“图怎么连”从易到难，拆成一组论文推进。

## 当前阶段

**论文一方案 v1.0 已定稿（2026-12-22），目前在阶段 0 复核教师结果。**
- 内容：固定拓扑 + 加权求和（A 类），即 GCN、GIN、MoNet，以及强档的 GCN+、GIN+；数据是超像素图；
- 决定：D1–D17 已全部拍板，判断标准已冻结在 [`docs/DECISIONS.md`](docs/DECISIONS.md)；
- [任务 02](tasks/02-codex-stage0.md) 已完成代码、[四套数据统计](results/stage0/data_stats.json)和教师训练。[当前 64 份教师汇总](results/stage0/d15/summary.md)采用原版 52 份与 [D15 重训的 12 份 GIN+](docs/STAGE0-GINPLUS.md)。13 个有下限组合全部达标，另 3 个按原协议报告。结果见 [PR #7](https://github.com/Casey-sketch-cyber/GNNTOSNN/pull/7)。

## 先读哪些

| 文件 | 内容 |
| --- | --- |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | 系列路线图：拓扑（T1–T4）× 聚合（A/B/C），每篇解决什么新问题 |
| [`docs/PROPOSAL.md`](docs/PROPOSAL.md) | 论文一方案：主线、数据集、要转换的网络、方法、对比对象、指标、消融、目标与关口、流程与算力（§1 是一页总览） |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | 已定的决策；文末是论文一冻结的判断标准 |
| [`docs/DISCUSSION.md`](docs/DISCUSSION.md) | 17 个决策的讨论过程和决定；开头有一张“拍板速览”表 |
| [`docs/INNOVATION.md`](docs/INNOVATION.md) | 论文一的创新点评估 |
| [`tasks/02-codex-stage0.md`](tasks/02-codex-stage0.md) | **当前任务**，给 Codex：搭代码框架，复现要转换的网络 |
| [`docs/STAGE0.md`](docs/STAGE0.md) | 阶段 0 环境、数据准备、测试、断点续跑和参考实现 |
| [`tasks/01-gemini-proposal-review.md`](tasks/01-gemini-proposal-review.md) | 已完成，给 Gemini：审阅方案、核实 9 项事实 |
| [`AGENTS.md`](AGENTS.md) | 所有 AI 的工作规则 |

## 论文一要点

- **模型**：标准档 GCN、GIN、MoNet；强档 GCN+、GIN+（不用边特征）。每条边的权重在推理时是定数，“和邻居交流”是线性的加权求和。
- **数据**：
  - 主实验：Benchmarking GNNs 的 MNIST 超像素、CIFAR10 超像素，以及 MNIST-75（SpikingGCN 用过的数据集）；
  - 补强：LRGB 的 PascalVOC-SP（真实照片）。
- **转换的价值（四个维度）**：
  1. 精度保得住，比原网络；
  2. 时间步少，看精度—时间步曲线；
  3. 获得成本低，比直接训练的脉冲网络，并用同结构直接训练做同条件实测；
  4. 运行更省，同时以 FP32 和 INT8 为参照，如实报告。
- **要回应的观点**：SpikingGCN（IJCAI 2022）断言转换路线不可行。

## 阶段 0 首个 PR 的原始任务说明（已执行）

```
请 clone https://github.com/Casey-sketch-cyber/GNNTOSNN ，先读 AGENTS.md，
然后按 tasks/02-codex-stage0.md 完成任务 02 的第一个 PR：代码框架、数据核对、单元测试。
在分支 codex/stage0-code 上工作，做完推送并创建 PR，不要合并到 main。
第一个 PR 合并之前，不要开始大规模训练。全程用中文。
```

## 相关仓库

- [Casey-sketch-cyber/gnn2gsnn](https://github.com/Casey-sketch-cyber/gnn2gsnn)：文献树、文献核查、Notion 讲解。
- [Casey-sketch-cyber/findInnovation](https://github.com/Casey-sketch-cyber/findInnovation)：找创新点的方法。
- [Casey-sketch-cyber/ai-workflow](https://github.com/Casey-sketch-cyber/ai-workflow)：多 AI 协作规范。
