# 直接训练的脉冲 GIN · 检索与核查记录

检索日期为 2026-12-24 UTC。对应[专题文献树 v2](../literature-tree-v2.md)和[评估报告](../../research/direct-gin.md)。本次是定向检索，目标是发现反例、可比较的强基线与可检验的研究问题。没有做穷尽的系统综述，也没有建立全球排名。

## 范围与证据分级

- Codex 检索中英文网页和 arXiv 正文，追到关键原文、期刊作者存档、会议论文集、公开实现和 OGB 官方榜。下方保留实际检索式的代表样本。每组写的是重点复核对象，各组可以重叠。搜索摘要用来找线索，表中数值以原文为准。
- Claude Opus 5.6 独立检索时报告，OpenAlex 初筛去重约 232 条，尝试取得约 46 份脉冲图相关预印本，对取得的 36 份正文检索 GIN。以上是该次检索自报的覆盖量，未与 Codex 的结果混计。补查高分时，Claude 另对 287 份有关论文的可读文本筛查分数与模型名，再人工核对疑似高值。两批范围可能重叠，没有把篇数相加。全文关键词检索不等于逐页精读。DBLP 和 Semantic Scholar 访问不完整，未覆盖知网和万方。
- 最直接的证据需要同时看到图分类任务、脉冲侧的 GIN 骨干、直接训练方式、普通 GIN 同任务对照与各自分数。进一步比较本项目时还要核对建图和输入、划分、模型和调参预算。搜索时保留别名及反例。表中只把 GIN 当普通对照、只做转换、采用其他图卷积或使用另一种输入的研究单列。
- [文献树](../literature-tree-v2.md)逐篇注明实际核过的章节和表格。正文核对指读过论文对应部分，未声称对全部文章逐页精读。图分类准确率、节点分类准确率、ROC-AUC、平均精确率各自解读。区分验证集与测试集，也区分误差条、跨种子波动和逐折差异。

## 代表检索式与回查对象

### 1. 普通 GIN 的结构与任务适配

Xu 等的模型论文、Errica 等的评估论文和 OGB 榜单。项目内另查建图代码和统计。

- 网页 `"Graph Neural Networks for Graph Classification" "Errica" "A Fair Comparison" arxiv 1912 GIN controls graph classification fair nested 10 fold`

### 2. 彩色和手写图上的 GIN 成绩

Dwivedi、Degree-Quant、GNN-AK、GNN+ 和位置编码评测五篇。复查超像素构造、无向化、边属性和位置编码。

- arXiv 全文 `CIFAR10 superpixel GIN GINE GNN GIN-AK+ test accuracy`
- 网页 `"CIFAR10" "GIN" graph classification degree-quant GIN quantization CIFAR10 Degree-Quant GIN MNIST superpixel baseline GIN accuracy`
- 网页 `"Can Classic GNNs Be Strong Baselines for Graph-level Tasks?" "GIN+" "CIFAR10" 68.196 .pdf arXiv`
- 网页 `"GIN-AK+" "72.19" CIFAR10 graph kernel subgraph 100K GIN-AK+ Zhao graph CIFAR10 original Zhao 2022 GNN as kernels arxiv`
- 网页 `"CIFAR10" "GINE" "GINE+" "GINEConv" graph benchmark superpixel GINE baseline Layer GNN performance edge attributes site:arxiv.org GIN Superpixel graphs 100k Depth Neural Walker 100k`
- arXiv 全文 `"superpixel" "GIN" MNIST test accuracy GIN-4 Benchmarking graph classification MNIST 98% GIN Baseline 97%`

### 3. 高分追踪与版本核对

RAN-GNNs 两稿和 NeuralWalker 两稿按两项工作计。另查 TOGL 的汇总表和不同建图的 SuperGT。

- 网页 `"RAN-GNNs" randomly wired graph neural networks CIFAR10 GIN code github breaking capacity limits graph neural networks implementation CIFAR10 70.66`
- 网页 `"RAN-GIN" "70.66" "CIFAR10" GIN 4 layers 70.66 graph classification superpixel data graph architecture GIN baseline 70.66 CIFAR10 competing GINE edge feature rewiring random citation`
- 网页 `"NeuralWalker" "80.027" ICLR 2025 site:arxiv.org "CIFAR10" GatedGCN Mamba neural walker`
- 网页 `Topology Graph Neural Networks Horn GIN CIFAR10 55.5±1.5 GIN 4 TOGL published ICLR 2022 arxiv CIFAR10 96.5`

### 4. 是否有脉冲 GIN 直接比较

锁定 TAS-GNN、DAS-GNN 和 DeSGraDA 三个题名。前两稿按一个相关研究系列处理，后者做跨域适应。

- 网页 `"spiking graph isomorphism" OR "SpikingGIN" OR "SpikeGIN" graph neural networks SNN`
- 网页 `"spiking" "GIN" graph classification "MUTAG" "IMDB-BINARY" spiking GNN graph data LIF graph classification spike GIN`
- 网页 `"Degree-Aware Spiking Graph Neural Networks" DAS-GNN GIN authors pdf published complex graph classification`
- arXiv 全文 `"spiking graph neural" "GIN" graph classification GINE IMDB-BINARY OGB spiking surrogate gradient GIN spiking SGNN`
- 网页 `"脉冲图同构网络" OR "脉冲图同构神经网络" OR "脉冲GIN"  神经网络 架构 训练 图分类 超像素`

### 5. 同视觉图的脉冲近邻和遗漏风险

核对 Yin 等、GC-SNN、SGHormer、CSGO 四篇的模型和输入。E²SGNN 只见摘要。

- 网页 `spiking neural networks visual graph learning superpixels STFN Cifar10 GIN spiking GNN CIFAR10-sp GC-SNNs 2026 direct training -site:openreview.net`
- arXiv 全文 `superpixel spiking CIFAR10 GIN graph isomorphism network direct training spiking graphs`
- 网页 `"SGHormer" "CIFAR10" 67.740 GNN GIN spike transformer graph training conventional ANN baselines CIFAR-10 graph 2026 SNN version spiking graph transformer`
- 网页 `"E2SGNN" spiking "GIN" spiking graph networks degree CIFAR10 spiking graph benchmark data IMDB molecular graph classification paper 2026 site:github.com OR site:arxiv.org OR site:acm.org`

## 关键原文的复查

| 原文 | 查了什么 | 仍缺什么 |
| --- | --- | --- |
| [TAS-GNN](https://openreview.net/pdf?id=znBiAp5ISn#page=7)、[DAS-GNN](https://openreview.net/pdf?id=iEHYbGbZ4D#page=7) | Codex 从公开索引取得原稿正文，逐列核对表 1 的 GIN 组和附录的训练配置。Claude 独立访问时未能打开正文，不计作双人直接复核 | 未从 OpenReview 官方决定页验证录用情况。二级索引只用于查作者和投稿线索。无逐折预测或等预算搜索凭据 |
| [RAN-GNNs 预印本](https://arxiv.org/pdf/2103.15565#page=7)和[作者机构期刊存档](https://iris.polito.it/retrieve/handle/11583/2957247/e384c434-a713-d4b2-e053-9f05fe0a1d67/RandomNN.pdf#page=8) | 两版表 II 都把 70.66 放在 GIN 的四层列。Claude 另以预印本 LaTeX 源码检查了行列。查相邻脚注、学习率、停止条件和四次运行的说明 | 未找到可完整对应这组 CIFAR10-SP 结果的配置、索引和日志。配平说法限于论文内部两种连线的比较 |
| [Don’t Stack Layers in Graph Neural Networks, Wire Them Randomly](https://openreview.net/pdf/90f01c8a7bc11e93b606e580e5ac0181f821bfb2.pdf#page=8) | 早期匿名投稿的公开索引原文第 7 至 8 页。表 2 是 CLUSTER，表 3 是 CIFAR10。脚注 2 说明所有层都参与输出。表 3 的 GIN 从 8 层的 48.59% 起列，GCN 与 GatedGCN 的三个深度均能和期刊存档对上 | 未见表 3 的四层原始数值，未查明后续稿 GIN 数字变化原因。[同题研讨会稿](https://openreview.net/pdf?id=xFH_wIFy1Je#page=4)的表 1 至 3 没有同一组彩色逐深度结果 |
| [GNN-AK](https://arxiv.org/pdf/2110.03753#page=9) | 表 3、附录数据统计与[作者代码](https://github.com/LingxiaoShawn/GNNAsKernel/blob/main/train/cifar10.py#L12-L18)相互印证图已改为无向 | 不能确认全部历史命令 |
| [GNN+](https://proceedings.mlr.press/v267/luo25h.html)、[位置编码评估](https://arxiv.org/pdf/2411.12732#page=11)、[NeuralWalker](https://proceedings.iclr.cc/paper_files/paper/2025/file/f039f5b34b2c2ae27808cf2a01ac3306-Paper-Conference.pdf#page=7) | 按正式发表版本或作者提供的会议版核对测试表和配置。GNN+ 用表 5 的去边行，NeuralWalker 另核表 9 的局部传递和序列模块 | 训练成本未配平。NeuralWalker 初稿和正式稿均值不同，未确认差异原因 |
| [TOGL 表 S11](https://arxiv.org/pdf/2102.07835#page=25)与[SuperGT](https://arxiv.org/pdf/2607.04262#page=5) | TOGL 汇总表把手写图 GIN-4 列为 96.5 ± 0.3，含引用和舍入结果。SuperGT 使用自建超像素 | 不将第一项作为独立刷新 96.485 的证据，不把第二项列入同套图 |
| [E²SGNN，WWW 2026 论文目录](https://www.sigweb.hosting.acm.org/toc/www26a.html) | 仅核题名、作者和摘要。Han Zhao、Xu Yang、Cheng Deng、Fan Liu 的工作研究双尺度调节和自适应时延 | 未取得正文，不能判定它是否包含本问题的同骨干对照 |
| [SGHormer 表 1](https://arxiv.org/pdf/2403.17656#page=5) | CIFAR10-SP 报 67.740%，有全局注意力，值得放在同任务脉冲研究中讨论 | [原方案](../../PROPOSAL.md)关于只有 GC-SNN 报过该数据集的表述，建议维护者后续补充适用范围。该发现不改变 65% 目标，也不能替代同结构对照 |

### 版本定位

四份易混淆的正文另在内存中按页交叉核对。下列 SHA-256 只作当次版本定位，未向仓库加入论文或图片。原文更新后同一网址可能返回不同内容。

| 文献 | PDF 页码 | SHA-256 |
| --- | --- | --- |
| [NeuralWalker](https://proceedings.iclr.cc/paper_files/paper/2025/file/f039f5b34b2c2ae27808cf2a01ac3306-Paper-Conference.pdf#page=7) | 7、24 | `6526d9f398a99ed1494562739e4a2180136f85d410a5358273af22bd903f8c5e` |
| [GNN+](https://raw.githubusercontent.com/mlresearch/v267/main/assets/luo25h/luo25h.pdf#page=6) | 6、7、8 | `6555366c8d5fea4215875b5a76708d6b37275817c00520d7a3eeba32379e95c2` |
| [GNN-AK](https://arxiv.org/pdf/2110.03753#page=9) | 9、19 | `0556ca6a5be1100a0a4429dc9890ac7c0d4e9cfc881f5ee2139e0ab91ca63a55` |
| [位置编码评估](https://arxiv.org/pdf/2411.12732#page=11) | 11 | `1f32edebae107f8beb5c848ac6be32d5f570d2ef68014439105bbf8d14c899eb` |

## 本项目独立复算

- 取主分支提交 `5f2a6e5` 中的[教师汇总](../../../results/stage0/d15/summary.md)和[直接训练汇总](../../../results/direct/summary.md)。每种设置只读 `seed*.json`，每个种子只取一次 `test_score`，不执行新评测。每个训练文件确认历史长度与 `epochs` 相同，入选轮次与保存的验证分数相符。种子数不等时保留各自全部种子。
- [彩色普通 GIN](../../../results/stage0/teachers/cifar10-sp/gin/)与[四步脉冲 GIN](../../../results/direct/trained/cifar10-sp/gin/T4/)分别按每个种子验证分数的最大值、最后一个值和末轮训练分数取算术均值。调参只查[种子 41 的候选](../../../results/direct/tuning.json)，不与正式运行混为同一批。末轮训练分数是训练过程统计，归一化和优化状态可能影响数值，不能直接作泛化因果证据。
- 由[直接训练实现](../../../src/gnn2snn/direct_train/network.py)、[标准 GIN 残差](../../../src/gnn2snn/teachers/layers.py)与[各层线性头](../../../src/gnn2snn/teachers/model.py)推导读出等式。另用随机初始化的 CPU 双精度网络和两张 12 节点有向环图做代数自检。每节点发往后续八个节点。固定随机种子 20261224，按手写四步、八步及彩色四步、八步顺序构造模型再抽取标准正态特征。手写用阈值 1，彩色用阈值 4。为让未训练的彩色模型在各块实际发放，将其合成特征乘 50。手写和彩色配置各查四步和八步，按各块第二处发放总数重建类别分数，与原前向在绝对容差 `1e-11` 内一致。仅查恒等式，不用真实图、训练过的权重或标签，也不估计任务精度。

**结论范围**局限于已打开的材料。尤其是匿名稿是否改名发表，以及其他方法的附录里是否有未被索引的直接对照，仍可能改变判断。准备投稿时应以新增文献重查。
