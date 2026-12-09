# GNNTOSNN：视觉图神经网络的免训练 ANN→SNN 转换

已发表工作中，未见视觉数据上的图神经网络（GNN）转脉冲网络（SNN）的工作。本项目要第一次把视觉 GNN 不改结构、不重训地转成低时间步脉冲网络，并按“图怎么连”从易到难，拆成一组论文推进。

## 当前阶段

**论文一方案 v0.2 讨论中**：
- 内容：固定拓扑 + 加权求和（A 类），即 GCN、GIN、MoNet，数据是超像素图像分类；
- 流程：Gemini 审阅 → 负责人拍板 D1–D11 → 方案升 v1.0 → 开始实验。

## 先读哪些

| 文件 | 内容 |
| --- | --- |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | 系列路线图：拓扑（T1–T4）× 聚合（A/B/C），每篇解决什么新问题 |
| [`docs/PROPOSAL.md`](docs/PROPOSAL.md) | 论文一方案：空白、范围、模型、数据集、转换的价值与对比对象、研究问题、阶段与判据、风险 |
| [`docs/DISCUSSION.md`](docs/DISCUSSION.md) | 论文一需要定下来的 11 个决策，每条有选项和 Claude 的建议 |
| [`docs/INNOVATION.md`](docs/INNOVATION.md) | 论文一的创新点评估 |
| [`tasks/01-gemini-proposal-review.md`](tasks/01-gemini-proposal-review.md) | 给 Gemini 的任务：审阅、核实 9 项事实、参与讨论 |
| [`AGENTS.md`](AGENTS.md) | 所有 AI 的工作规则 |

## 论文一要点

- **模型**：GCN、GIN、MoNet。每条边的权重在推理时是定数，“和邻居交流”是线性的加权求和。
- **数据**：
  - 主实验：Benchmarking GNNs 的 MNIST 超像素、CIFAR10 超像素；
  - 与直接训练的 SpikingGCN 正面比较：MNIST 75 超像素；
  - 补强（有余力再做）：LRGB 的 PascalVOC-SP、COCO-SP。
- **转换的价值（四个维度）**：
  1. 精度保得住，比原网络；
  2. 时间步少，看精度—时间步曲线；
  3. 获得成本低，比直接训练的脉冲网络，并用同结构直接训练做同条件实测；
  4. 运行更省，同时以 FP32 和 INT8 为参照，如实报告。
- **要回应的观点**：SpikingGCN（IJCAI 2022）断言转换路线不可行。

## 交给 Gemini 时可以直接发这段话

```
请 clone https://github.com/Casey-sketch-cyber/GNNTOSNN ，先读 AGENTS.md，
然后按 tasks/01-gemini-proposal-review.md 完成任务 01：
审阅 docs/PROPOSAL.md（论文一方案 v0.2）、核实 V1–V9、在 docs/DISCUSSION.md 里填写你对 D1–D11 的意见。
在分支 gemini/proposal-review 上工作，做完推送并创建 PR，不要合并到 main。全程用中文。
```

## 相关仓库

- [Casey-sketch-cyber/gnn2gsnn](https://github.com/Casey-sketch-cyber/gnn2gsnn)：文献树、文献核查、Notion 讲解。
- [Casey-sketch-cyber/findInnovation](https://github.com/Casey-sketch-cyber/findInnovation)：找创新点的方法。
- [Casey-sketch-cyber/ai-workflow](https://github.com/Casey-sketch-cyber/ai-workflow)：多 AI 协作规范。
