# 脉冲 GIN 的领先和类似 dropout 的现象，文献已经证明到哪一步

Codex，2026-12-26 UTC。接续[专题文献树 v2](../literature-tree/literature-tree-v2.md)和[此前的直接训练检索](../literature-tree/literature/direct-gin-search.md)。本页按 [findInnovation 的定位模板](https://github.com/Casey-sketch-cyber/findInnovation/blob/main/templates/INNOVATION_ASSESSMENT_TEMPLATE.md)作定向补查。目标是判断哪些现象已有先例，哪些对照还能改变视觉图模型设计者的选择。限于公开可读原文与已完成的本项目实验。没有读新的测试集，也没有复现他人的训练。

## 结论和价值

已有论文分别报告了脉冲 GIN 在部分图数据上领先、脉冲网络拟合训练集较差但泛化较好，以及某些脉冲机制的作用像 dropout。这些发现都不能直接推出确定性 IF 等价于随机屏蔽。本次在可查范围内，未找到把 CIFAR10 超像素图、标准 GIN 与 GIN+ 的胜负反转、两边同改 dropout、相近拟合水平和对等调参放在一起的研究。

本项目对使用者最有价值的问题是，**什么时候只需调普通 GIN 的正则化，什么时候脉冲动力学还有额外收益，这种收益能否保留到强骨干上**。现阶段有把握的是不同训练配方下的差异，具体因果与成功迁移仍须分别验证。

## 对照原文

下表是正文定点核读。原文中的数字只在同一行、同一任务内比较。未逐页精读全部附录。

| 已有工作 | 原文中做过的对照 | 结论和边界 | 与本项目的区别 |
| --- | --- | --- | --- |
| [DAS-GNN](https://openreview.net/pdf?id=iEHYbGbZ4D#page=7)，匿名投稿，表 1、§5.1–5.2、算法中的输入编码 | 图分类。在 IMDB-BINARY 上，普通 GIN 为 73.30 ± 2.80%，常规 LIF 为 74.30 ± 1.47%，论文的方法为 79.40 ± 2.41%。普通 GCN 为 56.80%，常规 LIF 为 68.40% | 常规 LIF 的 GIN 均值高 1 点，误差范围重叠。另四个数据集上同一行均低于普通 GIN。作者认为多个时刻可能有助捕获不规则连接。未见用 dropout 干预来验证这一解释 | 已有领先先例，也有 GCN 先例。作者的改进方法、泊松编码和 LIF 与本项目八步 IF 有差异。表中 1 点没有给普通版加 10% dropout 的含义 |
| [TAS-GNN](https://openreview.net/pdf?id=znBiAp5ISn#page=7)，匿名投稿，表 1、§5.2 | 同样比较 GCN、GAT 和 GIN 的多种脉冲神经元与普通模型 | 在某些数据与骨架组合上报告优势，与 DAS 的结果有重合。两稿仅算一个研究系列 | 不能用两稿当独立重复实验。调参预算是否对等未核实 |
| [StereoSpike](https://arxiv.org/pdf/2109.13751v3#page=8)，Rançon 等，2022 版，§4.3 表 4 | 事件相机深度估计。三次训练均值，误差越小越好。脉冲版训练、测试分别为 8.7、16.5 厘米，LeakyReLU 加 BN 为 8.2、26.0 厘米 | 作者明确讨论脉冲可能减少过拟合，并提出可尝试 dropout。该表没有实测这个干预。两边还改变了 BN、偏置和上采样 | 与标准档相似的是训练集拟合弱、泛化强的方向。该现象并不要求有图结构 |
| [On the Intrinsic Structures of Spiking Neural Networks](https://www.jmlr.org/papers/volume25/23-1526/23-1526.pdf#page=37)，Zhang 等，2024，正文第 29–30 页、图 9 及其分析 | 在 N-MNIST 上，实测随机发放的 StocSNN 和显式 SNN-Dropout 随概率变化的表现 | 两组准确率随概率变化的趋势相近。作者讨论了随机发放临时改变子网络的效果 | 这是有随机性的发放模型，比较双方都是脉冲网络。本项目未引入这种发放概率 |
| [Meta-learning Hybrid Spiking networks as physics-based nonlinear solvers for physical simulations](https://publications.rwth-aachen.de/record/1026435/files/1026435.pdf?version=1)，Tandale 和 Stoffel，2026，图 2、3 及相邻正文 | 物理仿真元学习。普通循环网络加 10% dropout 和混合脉冲神经元的损失曲线接近，均优于文中的无屏蔽循环网络与常规脉冲模型 | 最直接的 10% dropout 对照先例。门控通过时输出实数膜状态，有可训练的阈值和泄漏。不能把该任务中接近的数值当作普适换算 | 我们的发放是 0 或 1，且实际对照包含双方都加屏蔽。此文的常规脉冲组并无同等优势 |
| [Xu 等的 GC-SNN](https://arxiv.org/pdf/2407.20508#page=24)，2024 预印本，表 6 | CIFAR10 图上 GC-SNN 为 51.75%，表列 GCN 为 54.14%、GIN 为 55.26% | 同类视觉图上的反向例子。普通 GIN 是对照，脉冲侧用另一模型 | 不可用来估计只替换 GIN 激活的效应，也不能拿跨论文原始分数排高低 |
| [Wang 等的 DeSGraDA](https://arxiv.org/pdf/2410.06883v5#page=26)，2025 版，表 7、8 | 跨域适应中比较不同的图编码器，含 GIN | 改变了编码器和学习任务，无法回答同骨架问题 | 同时出现 GIN 与脉冲这些关键词，不意味着做过对等的脉冲 GIN 对照 |

### 领先有多普遍

只抽取 [DAS 表 1](https://openreview.net/pdf?id=iEHYbGbZ4D#page=7) 的普通版和常规 LIF 两行，用后者均值减前者。五个数据集乘三种骨架共 15 个格子，GIN 有 1 个为正，GCN 有 2 个，GAT 没有。IMDB-BINARY 上 GIN 和 GCN 均值分别高 1.00、11.60 点，MUTAG 上 GCN 高 0.49 点。其余 12 格均为负。作者新方法属于另一个对照，不能拿它的优势替代常规 LIF 的结果。各格共享任务或骨架，既不能把 3/15 当作独立的胜率估计，也不能说明确定性 IF 在其他数据上的胜负。

### 版本、署名和可核对性

- *TAS-GNN: Topology-Aware Spiking Graph Neural Networks for Graph Classification* 和 *DAS-GNN: Degree-Aware Spiking Graph Neural Networks for Graph Classification* 的公开正文均为匿名稿。[TAS 的二级索引](https://lacuna.tiptreesystems.com/work/tas-gnn-topology-aware-spiking-graph-neural-networks-for-graph-classification/wrk_552c508777166abe9d0f80c022e0e391)与 [DAS 的二级索引](https://lacuna.tiptreesystems.com/work/das-gnn-degree-aware-spiking-graph-neural-networks)列出 SunJong Park、Hyeyoon Lee、Kanghyun Choi、Dain Kwon、Jongkil Park、Seongsik Park 和 Jinho Lee，分别记为 NeurIPS 2024、ICLR 2025 的未录用投稿。官方决定和后续改名发表未核实。数字按原稿，另有 [DAS 原稿固定链接](https://openreview.net/pdf/ec9f485ce6786be42317ee40b70fd0f711a6687f.pdf#page=7)。
- [StereoSpike: Depth Learning with a Spiking Neural Network](https://arxiv.org/abs/2109.13751v3)，Ulysse Rançon、Javier Cuadrado-Anibarro、Benoit R. Cottereau、Timothée Masquelier。引用截至 2022-11-03 的 arXiv v3，避免混用其他版本的图表编号和数值。
- [JMLR 25(194), 1–74](https://www.jmlr.org/papers/v25/23-1526.html)，Shao-Qun Zhang、Jia-Yi Chen、Jin-Hui Wu、Gao Zhang、Huan Xiong、Bin Gu、Zhi-Hua Zhou。物理仿真论文的作者是 Saurabh Balkrishna Tandale 和 Marcus Stoffel，[npj Unconventional Computing 3, 3 (2026)](https://doi.org/10.1038/s44335-025-00048-y)。年份按正文页脚，不能从 DOI 中的 025 推断为 2025 年。
- [Unveiling the Potential of Spiking Dynamics in Graph Representation Learning through Spatial-Temporal Normalization and Coding Strategies](https://arxiv.org/abs/2407.20508)，Mingkun Xu、Huifeng Yin、Yujie Wu、Guoqi Li、Faqiang Liu、Jing Pei、Shuai Zhong、Lei Deng，按 2024 年预印本。[Degree-Conscious Spiking Graph for Cross-Domain Adaptation](https://arxiv.org/abs/2410.06883)，Yingxu Wang、Mengzhu Wang、Houcheng Su、Nan Yin、Quanming Yao、James Kwok，按 2025 年 arXiv v5。未据早期版本同名检索摘要提取结论。

## 对自己的证据有什么要求

1. [04e 对等调参](../../results/gin-verify/summary.md)中标准档和强档的测试均值差为 +3.302、−2.670 点。这证明特定配置下有胜负反转，不支持所有图或所有训练方式的泛化结论。
2. [04f 验证](../../results/gin-mechanism/summary.md)中，两边同时加 10% dropout，净追回 2.777 点。剩余 1.103 点是验证均值之差，没有独立把它锁为显著性问题。普通版加 20% 的成绩已高于未加的脉冲版，缺少脉冲版对应 20% 这一格。不能把差额解释成天生的固定红利。
3. [接力复核](../GIN-RELAY-AUDIT.md)显示同训练水平还存在优势，但静态量化、时间、替代梯度和时间维归一化没有完全分开。同样的拟合率也未控制计算量或参数更新次数。

按[彭思达的课题选择材料](https://pengsida.net/files/research_topic_selection.pdf)及项目模板，这更接近将已见于其他领域的现象检验到新条件的第二类问题。以“脉冲能正则化”本身为贡献，先例充分、区分度低。以“解释何时反转并让强档恢复收益”为目标，实际价值更高，难点在强普通基线、无测试泄漏和因果隔离。简单地为普通版调大 dropout 是必须面对的替代解释。先报告原有同改对照，再看[已锁定的归一化迁移](../../tasks/04g-codex-gin-transfer.md)。只在研究性结果通过核验后讨论后续干预。未能反超也应保留全部强基线及负结果。

## 检索日志

均在 2026-12-26 UTC 检索。以下列出各组代表词串与去向，全文检索的摘要只用于定位。原文核对范围见上表。

| 来源 | 关键词组合 | 去向 |
| --- | --- | --- |
| 网页、OpenReview、arXiv 正文 | `"spiking graph isomorphism" spiking GIN "dropout"`、`"Spiking GIN" "SpikeGIN" GIN graph classification`、`"spiking graph" "GIN" "CIFAR10"` | TAS、DAS、GC-SNN 和跨域方法。核查 GIN 出现在哪侧、任务和数据集 |
| 网页、arXiv 正文、JMLR | `"spiking neural networks" "implicit regularization"`、`"spiking neurons" "similar to dropout"`、`"spiking" "regularization effect" overfitting`、`"StereoSpike" "regularization" "dropout"` | StereoSpike、混合脉冲仿真、随机发放及其引用的比较。核查有无真实 dropout 试验 |
| 中文网页及补充关键词 | `脉冲 图同构网络 脉冲 GIN 图分类 过拟合 隐式正则化 dropout`、`"脉冲图神经网络" "过拟合" dropout`、`"spiking graph" "implicit regularization" GCN` | 未找到同时满足四个对照条件的论文。未覆盖全部付费库、未公开实验或所有非英文文献 |

这是一项定向检索，不能据此宣称全球首次。
