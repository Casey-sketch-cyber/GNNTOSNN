# 视觉图网络的低步数免训练转换 · 专题文献树 v1

Codex，2026-12-23。范围见[检索记录](literature/search-log.md)。这是服务于[四轮后的讨论](../research/stage1-low-step.md)的局部补充。原课题的[创新评估](../INNOVATION.md)和方案继续保留。

已有工作能逐层补偿平均偏差，也能改变发放时机或编码方式。**这次最值得检验的是，在原有四步、单个神经元每步至多一次发放的条件下，同时照顾每个节点的最终发放数和中间进度，能否让视觉图分类少出错。** 同口径直接证据不足。换更多神经元或训练量化教师能探索编码容量，成本与本课题不同。

## 范围和方法

按[彭思达的科研经验](https://github.com/pengsida/learning_research)、[选题课件第 21 页](https://pengsida.net/files/research_topic_selection.pdf)和 [findInnovation](https://github.com/Casey-sketch-cyber/findInnovation/blob/main/skills/research-innovation-points/SKILL.md) 的文献树模板整理。长远目标是让已有视觉 GNN 权重的使用者，在少量无标签图和很短的决策时间内，保住分类精度。以下「里程碑」指本问题借鉴的技术节点。所列原文均已打开，逐项注明读到的部分，未整篇复现。年份按列明的论文版本。肩负的三个任务分别是校准、发放与图上的传递。

| 里程碑任务 | 代表流程 | 现状与判断 |
| --- | --- | --- |
| 固定权重减小误差 | 逐层前向比较，校正偏置或初态 | Li、Hao、Wu、Bu 等已给出可借鉴的技术。单纯校准均值容易漏掉方向相反的错误 |
| 少步内在线表达 | 控制何时发、发几次、各步权重 | TPP、DCGS、SFN、TWE 展示多种取舍，须核算等待、表示和教师训练 |
| 在超像素图上保住分类 | 从头训练脉冲图模型，或压缩原 GNN | GC-SNN、TopGQ 各解决一部分。固定视觉 GIN 的二值四步转换仍需直接证据 |

## 技术演变

### 1. 转换后的校准

| 工作和原文核验范围 | 作用 | 本项目需保留的区别 |
| --- | --- | --- |
| 2021，Li 等，[A Free Lunch From ANN](https://proceedings.mlr.press/v139/li21d/li21d.pdf)，ICML，算法 1 | 里程碑。轻量流程用前向误差校正偏置 | 高级流程包含优化权重，不能整体照用 |
| 2023，Hao 等，[Bridging the Gap between ANNs and SNNs by Calibrating Offset Spikes](https://arxiv.org/pdf/2302.10685)，ICLR，摘要与引言 | 后续。从目标和实际发放差异出发，调整初始膜电位 | 初始电位校准有先例，多发少发判别本身不能算新贡献 |
| 2023，Hao 等，[Reducing ANN-SNN Conversion Error through Residual Membrane Potential](https://arxiv.org/pdf/2302.02091)，arXiv 版，摘要、引言 | 后续。单独看教师为零却发放的情况 | 该论文里的主导类型不能照推到 GIN |
| 2024，Wu 等，[FTBC](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08702.pdf)，ECCV，算法 1、图 3 | 里程碑。在各时刻对比通道平均输出，做前向校正 | 要检验逐节点误差是否比先平均更有用。自建的简化均值对照不等同 FTBC |
| 2025，Bu 等，[Inference-Scale Complexity in ANN-SNN Conversion](https://arxiv.org/pdf/2409.03368)，CVPR，§§4.2、4.5、5.2 | 后续。局部阈值平衡和选择较晚的读出区间 | 末层舍弃早期读数与每层额外等待要分开核算。固定总步数时须明确到底用了哪些步 |

### 2. 改变时间编码或并行度

| 工作和原文核验范围 | 作用 | 不能直接据此推断的事 |
| --- | --- | --- |
| 2025，Bojković、Wu、Gu，[Temporal Misalignment in ANN-SNN Conversion](https://arxiv.org/pdf/2502.14487)，arXiv 版，图 3、引言 | 后续。把积累和概率发放分两阶段 | 层层等待的端到端延迟不等于单层的步数 |
| 2025，Huang 等，[Differential Coding for Training-Free ANN-to-SNN Conversion](https://arxiv.org/pdf/2503.00301)，[ICML](https://proceedings.mlr.press/v267/huang25i.html)，§4 | 改传随时间变化的差分量，包含分级单元 | 「免训练」本身不保证每条动态消息都符合固定的 0/1 协议 |
| 2025，Chen 等，[One-Timestep is Enough](https://arxiv.org/pdf/2510.23383)，arXiv 版，定理 1–2 | 用空间多阈值实现单步计算，等价定理限制了输入和初态 | GIN 混合后可有负电流或越界。不能把有条件的等价写成任意 IF 序列恒等 |
| 2026，Gu 等，[Temporal Weighted Encoding](https://proceedings.mlr.press/v306/gu26d.html)，ICML，[正文](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26d/gu26d.pdf) §§4.1–4.3、5 实验设置和 §5.3 | 里程碑。递推积分让各位代表不同权重，讨论在线发放和延迟的矛盾 | 原模型用 QCFS 训练。主要设置的延迟参数在 ImageNet 为 2，其他实验为 1。另有零延迟消融，不能将所有表都当成零等待或既有 ReLU 教师的结果 |

### 3. 图网络、超像素与压缩

| 工作和原文核验范围 | 作用 | 迁移边界 |
| --- | --- | --- |
| 2024，Xu 等，[Unveiling the Potential of Spiking Dynamics in Graph Representation Learning](https://arxiv.org/pdf/2407.20508)，arXiv 版，扩展实验表 3、4、6 | 超像素直接训练参照。表 4 给出 8 步，表 6 的 CIFAR10 一行 GC-SNN 为 51.75% | 网络、训练和数据口径不同，不能拿此数给本项目验证或训练图结果排名 |
| 2026，Kwon 等，[TopGQ](https://arxiv.org/pdf/2608.30394)，DAC，§§4.1–4.2、图 4 | 量化参照。沿聚合路径处理尺度，用局部拓扑为新节点找到分组 | 关注整数矩阵运算，未解决二值事件提前或迟到。本项目需用同预算量化对照说明价值 |

## 领域视野六问

| 问题 | 综合判断 |
| --- | --- |
| 哪些工作最有借鉴意义 | Li 的轻量流程、FTBC 的逐时刻校准、TWE 的时间编码，图端看 GC-SNN 和 TopGQ |
| 技术如何演变 | 从修平均值到定位发放次数，再到改变编码。不同路线可并存 |
| 长期目标 | 在给定真实时延、存储、运算及数据预算下保住决定类别的信号 |
| 目前做到哪里 | 有分类、时间编码、图量化的分项证据。对照[本项目验证记录](../../results/stage1/summary.md)，同为彩色图，模型间仍有很大差距 |
| 未解决什么 | 固定视觉 GIN 教师、四步二值发放时，时机改善能否转化为分类收益，以及余下的截断如何解 |
| 近期研究重点 | 在本次样本中是时间编码、转换开销和拓扑量化。没有做全领域频次统计 |

## 难点、解法和候选

| 难点 | 可借鉴的解法 | 仍需区分的解释 |
| --- | --- | --- |
| 平均误差小、分类仍差 | FTBC 的分时校准，Hao 等的错发诊断 | 节点间相互抵消，或原始得分共同偏移掩盖类别分差 |
| 前层最后才发，下层来不及响应 | 对照最后次数与中间累计数。TPP 另用等待缓解 | 固定总步数时调整初态能否兼顾多发、少发 |
| 强输入被截断 | 阈值平衡、拓扑感知的尺度处理 | 放宽阈值会让相邻强度间隔变大，需单独检验 |
| 档数少 | 时间加权或空间多阈值 | 是否需要改变原教师、神经元数或真实时延 |

沿用课件的四类问题，从同任务已有解、相近任务已有解、少数异域有解，到各领域均缺好解。下列归类是本次判断，课件没有给四类排序。

| 候选及来源 | 判断 | 下一步 |
| --- | --- | --- |
| 输入旧阈值表，按类别分差选择。来自教师 95 的异常读数 | 第一类。目标明确、成本较低，不能增加发放自由度 | 备选。需和原分数目标等预算对比 |
| 输入接收电流，静态校准发放时机。来自 C 与 Q 的反事实 | 第二类。他域有校准先例，图端跨块汇聚的迁移效力未知 | 优先。先验证同预算实际准确率，后检验是否图特有 |
| 改变表达强度的机制。来自 Q 仍掉点 | 第二类。时间位权与并行神经元有先例 | 远期。先算教师重训、额外电路和同档量化的成本 |

没有证据证明本次提案具有独占的新颖性。待补查同类方法的被引工作，待独立训练图确认，再谈跨结构、强基线和实际运行开销。
