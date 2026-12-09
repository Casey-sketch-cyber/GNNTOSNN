# 任务 01：审阅研究方案 v0.1，核实事实，参与决策讨论

- 执行：Gemini
- 分支：`gemini/proposal-review`
- 依赖：无
- 审查：Claude（按 ai-workflow 的 pr-review 流程）
- 预计交付：一个 PR

## 背景

本仓库要做“视觉图神经网络的免训练 ANN→SNN 转换”：已发表工作中未见视觉数据上的 GNN 转换（固定图和动态图都没有），其中每层按特征重新选邻居的动态图模型（ViG、Pyramid ViG、DGCNN 等）是重点攻克的难点。目标是顶会或顶刊。方案 v0.1 在 `docs/PROPOSAL.md`，创新点评估在 `docs/INNOVATION.md`，待定决策在 `docs/DISCUSSION.md`。

方案建立在 gnn2gsnn 的文献树 v2 和你此前的文献核查之上。负责人要求：实施前和 Gemini 把方案（尤其是数据集与对比方法）沟通清楚。

## 要做的事

### 第 1 部分：核实（每条写结论 + 证据 + 核对深度）

把结果写进 `docs/reviews/gemini-review-v0.1.md` 的“核实”一节。

| 编号 | 要核实的事 | 怎么查（建议） |
| --- | --- | --- |
| V1 | ViG / Pyramid ViG 官方是否发布 COCO 检测或实例分割的代码与权重 | `huawei-noah/Efficient-AI-Backbones` 的 `vig_pytorch` 目录与 releases；ViG 论文 Table 10 |
| V2 | HD-GCN 哪个分支每层按特征重算 kNN；官方权重对应哪些模态和数据集；ST-GCN 权重能否下载 | HD-GCN 官方仓库源码（S-EdgeConv 实现）与 README |
| V3 | GreedyViG 的 UTRL 许可是否允许在论文里报告用其权重转换的结果（只评测、不分发代码） | 许可全文 |
| V4 | 有没有针对 ViG、DGCNN 或点云动态图的强训练后量化方法，代码是否公开；BRECQ / QDrop 的官方代码能否直接用于 ViG（卷积 + BN + GELU） | 检索 2023–2026；读代码 |
| V5 | 2026-11-16 之后有无新的视觉 GNN 转换或脉冲化工作 | 对 ViG、Pyramid ViG、DGCNN、MobileViG、GreedyViG、HD-GCN 做被引排查（Semantic Scholar / Google Scholar），关键词 spik*、SNN、neuromorphic、conversion |
| V6 | 直接训练的脉冲网络截至 2026-12 的最好数字：ImageNet、ModelNet40、ScanObjectNN、NTU-60 / 120（精度、T、参数量） | 各论文原表，注明表号 |
| V7 | NeurIPS 2027、ICCV 2027 官方截稿日期（官方未公布就写“未公布”，不要用第三方推算的日期） | 官网 |
| V8 | ClusterViG（arXiv 2501.10640）及 2025 年后其他动态图视觉骨干的权重、许可、是否每层按特征建图 | 论文与仓库 |
| V9 | AnTao97/dgcnn.pytorch 的 ModelNet40 权重是否就是 k=20、1024 点；有无 ScanObjectNN 权重的其他可信来源 | README 与权重文件 |
| V10 | PROPOSAL §6.2 表里每个方法的发表处、代码链接、许可证是否正确 | 逐条打开 |
| V11 | yanx27/Pointnet_Pointnet2_pytorch 预训练 PointNet++ 是否为原版 MaxPool、精度多少 | 仓库 README 与 `log/` |

### 第 2 部分：审阅方案

逐节读 `docs/PROPOSAL.md`，把问题写进审阅文件的“审阅意见”一节。每条写明：哪一节、问题是什么、建议怎么改、依据。重点看：

1. **数据集与教师**（§5）：有没有更有代表性的动态图视觉模型被漏掉；优先级是否合理；有没有许可或权重问题。
2. **对比方法**（§6）：有没有该比却没列的方法，尤其是 2025–2026 年的免训练转换方法；公平性协议有没有漏洞。
3. **§2 的推导与 §4 的方法候选**：有没有事实错误；有没有已发表的工作已经做了 M1–M4 中的某一个。
4. **§8 的判据**：阈值是否合理；有没有更好的判据。
5. **§10 的风险**：有没有漏掉的风险。

**不要直接改 `docs/PROPOSAL.md`**，问题都写进你的审阅文件。Claude 会据此出 v0.2。

### 第 3 部分：参与决策讨论

在 `docs/DISCUSSION.md` 里，每个决策（D1–D12）的“Gemini 意见”一栏写下你的意见：
- 同意、反对或补充，加理由与证据；
- 你认为漏掉的决策，按 D13 起编号加在文末；
- “决定”一栏留空，由负责人填。

### 第 4 部分（可选）：Notion 通俗版

在 Notion 上建一页“研究方案通俗版”，用负责人能看懂的话讲清楚四件事：
- 要做什么；
- 为什么难（配图：kNN 翻转、max 高估）；
- 和谁比；
- 怎么判断成败。

导出的 Markdown 放 `notion/proposal-explained.md`。

## 交付物

- `docs/reviews/gemini-review-v0.1.md`：核实 + 审阅意见。
- `docs/DISCUSSION.md`：填好“Gemini 意见”。
- （可选）`notion/proposal-explained.md`。
- `docs/PROGRESS.md`：追加工作记录。

## 验收标准

- V1–V11 每条都有结论；查不到的写“未找到”，并附查过的地方。
- 每个事实都有可打开的出处；数字注明表号或节号。
- D1–D12 每条都有意见和理由。
- 没有改动 `docs/PROPOSAL.md`、`docs/INNOVATION.md`。
- 遵守 `AGENTS.md` 的内容规范：不编造；区分事实、判断、未知；不复制论文原文。
