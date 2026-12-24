# 直接训练的脉冲 GIN 与普通 GIN · 专题文献树 v2

2026-12-24 UTC · Codex，结合 Claude Opus 5.6 的独立检索。[v1](literature-tree-v1.md)讨论低步数免训练转换。本篇单独补充直接训练的对照与选题依据，不取代 v1。详见[检索范围及核查记录](literature/direct-gin-search.md)和[研究评估](../research/direct-gin.md)。

**直接训练的脉冲 GIN 在部分图分类任务反超已有公开报告。** 对同一套超像素图，已见脉冲 GCN、GAT 和图 Transformer 的实验。还缺的是把调参、量化、残差和时间状态逐一控制后，确认哪些条件真能让脉冲 GIN 获益。这会影响已有图分类系统是否值得为时间维度增加实现与推理成本。

按[彭思达的科研方法](https://github.com/pengsida/learning_research)及 [findInnovation 文献树模板](https://github.com/Casey-sketch-cyber/findInnovation/blob/main/templates/LITERATURE_TREE_TEMPLATE.md)整理。以下“里程碑”只指对本问题重要的研究节点。均按原文指定位置核读，未完整复现实验。论文在表内以简题标识，链接指向原文。

## 一、先确定普通 GIN 应达到什么水平

[跨架构比较](../research/gin-all-models.md)补查原论文九项排名、神经网络与图核的独立复测和原图参照，另附[复算记录](literature/gin-all-models-search.md)。

普通 GIN 从用求和区分重复元素，发展到按统一数据与训练规则比较，再到整合边属性、子图和额外模块。结构的表示能力、最终分类准确率和实际计算开销需要分开读。

| 年份与工作 | 核查位置 | 解决了什么 | 对本问题的限制 |
| --- | --- | --- | --- |
| 2019 · Xu、Hu、Leskovec、Jegelka，[How Powerful Are Graph Neural Networks?](https://arxiv.org/pdf/1810.00826)，ICLR，里程碑 | 定理 3、式 (4.1)、实验设置和表 1 | 在一定条件下，求和与可学习变换能够区分邻居多重集，达到一维 Weisfeiler–Leman 检验的判别力 | 需要满足映射条件。实际有限宽度、量化或脉冲激活不自动满足。原文用十折表现选轮 |
| 2020 · Errica、Podda、Bacciu、Micheli，[A Fair Comparison of Graph Neural Networks for Graph Classification](https://arxiv.org/pdf/1912.09893)，ICLR，评估里程碑 | 第 4 至 6 节、算法 1、表 3 和 4 | 外层十折评估，内层留出选模型，加入不沿边传递的简单基线。NCI1 与 REDDIT-BINARY 上 GIN 有清楚的经验优势 | 多个蛋白质数据集未超过简单基线。选择数据不能只看分数绝对值 |
| 2021 · Tailor、Fernandez-Marques、Lane，[Degree-Quant](https://arxiv.org/pdf/2008.05000)，ICLR | 第 4.2 节、表 2、附录 A.1 表 5 和 6 | 给量化模型配较充分搜索的浮点参照。彩色 GIN 为四层、宽 110、104,774 参数、57.4% | 参数量与本项目 105,654 不同。低位宽训练也可能改变泛化表现 |
| 2022 · Zhao、Jin、Akoglu、Shah，[From Stars to Subgraphs](https://arxiv.org/pdf/2110.03753)，ICLR | 表 3 至 6、附录数据统计和[作者输入处理](https://github.com/LingxiaoShawn/GNNAsKernel/blob/main/train/cifar10.py#L12-L18) | CIFAR10 基线 59.82%，在局部子图上处理后达 72.19%，带抽样为 72.39%。三次运行 | 公开代码把图变为无向，拼位置并去边属性。统计表平均 1,129.8 条边，本项目约 941.1 条。[默认卷积](https://github.com/LingxiaoShawn/GNNAsKernel/blob/main/core/config.py#L51)为 GINEConv，原实验逐次命令未核实，不把表名当成具体实现证明 |
| 2023 · Dwivedi、Joshi、Luu、Laurent、Bengio、Bresson，[Benchmarking Graph Neural Networks](https://www.jmlr.org/papers/v24/22-0567.html)，JMLR，数据里程碑 | [图 14、表 7](https://arxiv.org/pdf/2003.00982#page=23)和建图段落 | 把超像素图作为图分类基准，标准 GIN 用四层和四种子。GIN 彩色 55.255%，GraphSage 65.767% | 工程复现的参照值。文中 GIN 未必代表特定训练预算的最高水平 |
| 2023 卷期 · Valsesia、Fracastoro、Magli，[RAN-GNNs](https://doi.org/10.1109/TNNLS.2021.3118450)，IEEE TNNLS | [作者机构存档第 7 至 8 页及表 II](https://iris.polito.it/retrieve/handle/11583/2957247/e384c434-a713-d4b2-e053-9f05fe0a1d67/RandomNN.pdf#page=8)、[预印本第 6 页脚注 2](https://arxiv.org/pdf/2103.15565#page=6) | 比较残差与随机连线架构，CIFAR10 四层残差 GIN 的 70.66% 高于随机连线版 67.48%。两者均使用各层输出 | [较早投稿表 3](https://openreview.net/pdf/90f01c8a7bc11e93b606e580e5ac0181f821bfb2.pdf#page=8)的八层及更深 GIN 报告值不同。未见足够的 CIFAR10 配置和运行记录来确认与本项目等价。作为高报告值独立列出 |
| 2025 · Luo、Shi、Wu，[Can Classic GNNs Be Strong Baselines for Graph-level Tasks?](https://proceedings.mlr.press/v267/luo25h.html)，ICML，强对照 | [正式稿表 2、4 和 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/luo25h/luo25h.pdf#page=7) | 归一化、残差、前馈、边输入等能显著提高基线。GIN+ 无边和带边的彩色均值为 68.196% 和 69.592% | 原始 GIN 与 GIN+ 分组。GatedGCN+ 的 77.218% 是另一结构 |
| 2025 · Chen、Schulz、Borgwardt，[Learning Long Range Dependencies on Graphs via Random Walks](https://proceedings.iclr.cc/paper_files/paper/2025/file/f039f5b34b2c2ae27808cf2a01ac3306-Paper-Conference.pdf#page=7)，ICLR | 表 1、[表 9](https://proceedings.iclr.cc/paper_files/paper/2025/file/f039f5b34b2c2ae27808cf2a01ac3306-Paper-Conference.pdf#page=24)及[初稿首表](https://arxiv.org/pdf/2406.03386v1#page=7) | 正式稿 NeuralWalker 在彩色图报 76.903%，四次运行。112K 参数的配置含局部 GIN、随机游走和双向 Mamba | 模型还有序列通路，不能用来定义普通 GIN 的最高水平。[初稿 474K 参数](https://arxiv.org/pdf/2406.03386v1#page=21)，80.027%，无法单独归因为规模变化 |
| 2026 · Grötschla、Xie、Wattenhofer，[Benchmarking Positional Encodings for GNNs and Graph Transformers](https://arxiv.org/abs/2411.12732)，作者标注 KDD 2026 | 实验设置及[表 6](https://arxiv.org/pdf/2411.12732#page=11) | 区分 GINE 使用边特征与另加结构或位置编码的效果。五种子，不加编码的彩色均值为 65.554% | 结构编码选项不是所有任务共享的最佳值，不能混作一次运行 |

## 二、哪些文章直接回答“脉冲版能否反超”

按原文的聚合层、训练方式和对照组分类。脉冲 GNN 只要在表中出现“GIN”还不足以纳入。

| 时间与工作 | 证据位置与训练方式 | 已有结果与边界 |
| --- | --- | --- |
| 2024 · Yin、Xu、Pei、Deng，[Enhancing Graph Representation Learning with Attention-Driven Spiking Neural Networks](https://arxiv.org/pdf/2403.17040#page=5) | 按预印本表 4 和相邻设置核对 | 手写超像素图上的 SpikingGCN 92.318%、SpikingGAT 95.483%，没有直接训练的 GIN 行 |
| 2024 · Xu、Yin 等，[Unveiling the Potential of Spiking Dynamics in Graph Representation Learning](https://arxiv.org/pdf/2407.20508#page=24) | 按预印本实验设置、表 6 核对 | GC-SNN 采用图卷积，手写 92.76%、彩色 51.75%。普通 GIN 是比较对象 |
| 2024 · Zhang、Li、Chen、Zheng，[SGHormer](https://arxiv.org/pdf/2403.17656#page=5) | 预印本替代梯度、式 (17) 至 (19)、表 1、第 5.1 节 | 同图基准的图 Transformer，使用脉冲注意力，五种子彩色 67.740%。列入广义视觉脉冲图模型比较，和固定拓扑的脉冲 GIN 区分 |
| 2024/2025 投稿 · [TAS-GNN](https://openreview.net/pdf?id=znBiAp5ISn#page=7) 与 [DAS-GNN](https://openreview.net/pdf?id=iEHYbGbZ4D#page=7) | 两稿表 1、模型章节及附录训练设置。DAS 第 2.1 节明确直接训练，附录给出泊松编码和替代梯度 | 最直接的 GIN 证据。IMDB-BINARY 上，DAS 的普通 GIN 为 73.30%，常规 LIF 为 74.30%，改进版为 79.40%。手稿没有提供足够材料独立复核各组的调参公平性 |
| 2024 至 2025 · Wang 等，[Degree-Conscious Spiking Graph for Cross-Domain Adaptation](https://arxiv.org/abs/2410.06883) | [v1 的实验设置](https://arxiv.org/pdf/2410.06883v1#page=7)与 [v5 表 7、8 和替换说明](https://arxiv.org/pdf/2410.06883v5#page=26) | v1 明说使用 GIN，v5 报告以普通 GIN 替换脉冲编码器的消融。不能把两个版本拼成同骨干、同分布的结论 |
| 2026 修订 · Fan 等，[Continuous Spiking Graph Neural Networks](https://arxiv.org/abs/2404.01897) | v3 的输入定义及[表 3](https://arxiv.org/pdf/2404.01897#page=11) | CSGO-2nd 为 98.92%，同表 GIN 为 97.23%。这里每张图固定 75 个节点，仍是十类手写数字。使用图微分方程，和本项目 MNIST-SP 的图及骨干不同 |

**投稿状态。** 两份公开 PDF 署名匿名。二级索引把 [TAS](https://lacuna.tiptreesystems.com/work/tas-gnn-topology-aware-spiking-graph-neural-networks-for-graph-classification/wrk_552c508777166abe9d0f80c022e0e391) 和 [DAS](https://lacuna.tiptreesystems.com/work/das-gnn-degree-aware-spiking-graph-neural-networks) 都列在 SunJong Park 等相同七位作者名下，分别记为 NeurIPS 2024 和 ICLR 2025 未录用的投稿。未能从官方决定页独立验证，也不能排除改名发表。两稿中五个 GIN 任务及多行结果重叠，IMDB-BINARY 的普通 GIN 从 70.40% 变为 73.30%，各自新方法从 73.70% 变为 79.40%。不把两稿算作独立复现，也不把这种变化当成跨论文提升。原稿表格由 Codex 核读，Claude 的独立访问未取得这两份正文。

## 三、怎样把问题缩小到可验证的实验

| 难点 | 已有办法 | 还有什么不确定 | 最能区分解释的比较 |
| --- | --- | --- | --- |
| 不同模型的训练机会不等 | Errica 等分离选模型和评估，Degree-Quant 搜索强浮点基线 | 当前脉冲版经过的调参能否解释差值 | 固定图和读出，在同等搜索次数与同等卡时两种口径下核对 |
| 有限发放既压缩信息也可能抑制过拟合 | 求和读出保留数量，有限档数限制幅值 | 限幅、档数和跨步记忆哪项有独立作用 | 连续有界、静态五档、四步积分发放逐项比 |
| 先后次序通过隐藏层改变最终计数 | 有符号或延后方案针对转换误差。DAS 以度数调发放 | 从头训练能不能借助时序提高识别 | 逐层固定局部发放次数改变顺序，查看后层发放与分类。必须有未扰动对照 |
| 不同任务对结构的需要不同 | Errica 等用忽略连边的基线，GNN+ 另报强档和边消融 | 优势能否迁移，是否专属于 GIN | 彩色图后优先考虑 NCI1 或 REDDIT-BINARY，并加入 GCN 与 GIN+ 反例 |

## 四、领域判断与下一步

| 问题 | 判断 |
| --- | --- |
| 关键的研究节点 | GIN 给出结构判别的条件，公平评估研究拆分选模与测试，GNN+ 强化了比较对象 |
| 技术演变 | 单纯求和逐步加入边属性、子图或游走。脉冲方案另有阈值调节、注意力和跨域适应 |
| 最终目标 | 让图学习使用者能据任务和预算决定何时值得引入跨步记忆 |
| 已达到的程度 | 同骨干反超有非视觉个例。视觉任务有可对照的脉冲结果。本项目标准与强档的增益方向不同 |
| 关键未解问题 | 在同等训练预算和严格分离的评估下，跨步状态能否胜过足够强的静态低位宽对照 |
| 本次检索看到的活跃课题 | 强化基线、位置编码、低延迟图学习、因节点而异的发放机制。未做全领域计量排名 |

依照选题方法的四种情况，图分类本身已有成熟方案，属于第一类。将已有的非视觉脉冲 GIN 正反例迁移到固定超像素图上检验，可按第二类问题评估。仅换数据域的贡献较弱。若能预先判断何处获益并验证关键因素，才有独立研究价值。详细取舍与停止建议见[专题评估第 6 节](../research/direct-gin.md)。本篇不授权训练或更改研究方向。
