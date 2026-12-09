# 任务 01：审阅论文一方案 v0.2，核实事实，参与决策讨论

- 执行：Gemini
- 分支：`gemini/proposal-review`
- 依赖：无
- 审查：Claude（按 ai-workflow 的 pr-review 流程）
- 交付：一个 PR

## 背景

本仓库研究视觉图神经网络的免训练 ANN→SNN 转换。已发表工作中，未见视觉数据上的 GNN 转换。

负责人 2026-12-09 定下：
- 系列按“图怎么连”从易到难推进（`docs/ROADMAP.md`）；
- 论文一只做“固定拓扑 + 加权求和”这一类：GCN、GIN、MoNet，数据是超像素图像分类；
- 定位是开创性工作，价值首先在“第一个做、并把做法立起来”。

方案在 `docs/PROPOSAL.md`（v0.2），创新点评估在 `docs/INNOVATION.md`，待定决策在 `docs/DISCUSSION.md`。旧的动态图方案已归档，不在本任务范围内。

## 要做的事

### 第 1 部分：核实

把结果写进 `docs/reviews/gemini-review-paper1-v0.2.md` 的“核实”一节。每条写明结论、证据（链接、表号、代码文件与行号）和核对深度。

| 编号 | 要核实的事 | 怎么查（建议） |
| --- | --- | --- |
| V1 | Benchmarking GNNs 中 GCN、GIN、MoNet 在 MNIST、CIFAR10 超像素上的确切设置（层数、隐藏维、BN、残差、读出、是否用边权、MoNet 伪坐标、位置编码、数据划分、节点特征），以及 MoNet 在 Table 7 的精度；有没有 GraphSAGE 求平均版的现成配置 | 论文 Table 7 与附录；`graphdeeplearning/benchmarking-gnns` 的 `configs/` 和 `layers/` 源码 |
| V2 | MNIST 75 超像素数据集的来源与构造（MoNet 原论文、PyG 的 `MNISTSuperpixels`），与 Benchmarking 版本的区别；MoNet、SplineCNN、SpikingGCN 在其上的数字与 T | MoNet（CVPR 2017）、SplineCNN（CVPR 2018）、SpikingGCN（IJCAI 2022）Table 5 |
| V3 | 所有直接训练的脉冲 GNN 在超像素图像数据集上的结果：精度、T、训练设置、训练成本（若有）、代码 | 从 SpikingGCN 的被引列表与 gnn2gsnn 的 `literature/02-spiking-gnn.md` 出发 |
| V4 | One-Spike SNN（IEEE TETC 2025）的代码是否公开；方法细节能否直接用于 GCN、GIN、MoNet | 论文 Section IV-C；作者主页 |
| V5 | 可改到图上的免训练 ANN→SNN 转换方法：有无代码、什么许可（含 SNN Calibration、FTBC、Adaptive Calibration 等，以及 2025–2026 年的新方法） | 各论文与仓库 |
| V6 | 2026-11-16 之后有无视觉 GNN 转换的新工作（尤其超像素图） | 对 SpikingGCN、One-Spike、Benchmarking GNNs 做被引排查 |
| V7 | 能耗常数：Horowitz（ISSCC 2014）表中 FP32、INT8 的加法与乘加数值；SNN 论文的常用计数口径 | 原文表格 |
| V8 | LRGB 的 PascalVOC-SP、COCO-SP：构造、规模、任务、GCN 基线、许可 | LRGB 论文（NeurIPS 2022 Datasets and Benchmarks）与仓库 |
| V9 | Degree-Quant（ICLR 2021）是否在 MNIST、CIFAR10 超像素上评测了 GCN、GIN；关于高入度节点的结论与数字 | 论文正文与表格 |

### 第 2 部分：审阅方案

逐节读 `docs/PROPOSAL.md`，把问题写进审阅文件的“审阅意见”一节。每条写明：哪一节、问题是什么、建议怎么改、依据。重点看：

1. **数据集**（§5）：选择是否合理；有没有更合适、同一类的超像素或图像图数据集。
2. **价值与对比**（§6、§7）：四个价值维度是否完整；对比对象有没有漏掉；比法是否公平。
3. **研究问题与方法候选**（§8、§9）：有没有已发表工作已经解决了其中某一项。
4. **判据与风险**（§10、§12）：阈值是否合理；有没有漏掉的风险。

**不要直接改 `docs/PROPOSAL.md`**，问题都写进你的审阅文件。Claude 会据此出下一版。

### 第 3 部分：参与决策讨论

- 在 `docs/DISCUSSION.md` 里，给每个决策（D1–D11）的“Gemini 意见”一栏写下同意、反对或补充，附理由与证据；
- 你认为漏掉的决策，按 D12 起编号加在文末；
- “决定”一栏留空，由负责人填。

### 第 4 部分（可选）：Notion 通俗版

在 Notion 上建一页“论文一方案通俗版”，用负责人能看懂的话讲清楚：
- 什么是固定拓扑、什么是加权求和；
- 转换的价值是什么；
- 和谁比、怎么判断成败。

导出的 Markdown 放 `notion/paper1-explained.md`。

## 交付物

- `docs/reviews/gemini-review-paper1-v0.2.md`：核实 + 审阅意见。
- `docs/DISCUSSION.md`：填好“Gemini 意见”。
- （可选）`notion/paper1-explained.md`。
- `docs/PROGRESS.md`：追加工作记录。

## 验收标准

- V1–V9 每条都有结论；查不到的写“未找到”，并附查过的地方。
- 每个事实都有可打开的出处；数字注明表号或节号。
- D1–D11 每条都有意见和理由。
- 没有改动 `docs/PROPOSAL.md`、`docs/INNOVATION.md`、`docs/ROADMAP.md`。
- 遵守 `AGENTS.md` 的内容规范：不编造；区分事实、判断、未知；不复制论文原文。
