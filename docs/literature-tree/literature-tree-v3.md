# 静态图上的脉冲 GCN · 专题文献树 v3

2026-12-31 UTC · Codex 定向核查稿。延续[转换 v1](literature-tree-v1.md)和[从头训练 GIN v2](literature-tree-v2.md)，范围缩到 IF GCN 的读出、时序与学习。[本次检索记录](literature/if-gcn-search.md) · [方案评估](../research/if-gcn/INNOVATION.md)

**已有研究表明，发放次数可能因到达顺序而改变，在某些任务上同步性也能用于分类。这里最缺的证据是，在静态超像素上保留这种差别，能否比静态计数和同等成本的连续处理多认对图。** 这决定了下一步应该优先改善图级读出，还是投入更多计算学习时序。已有图论文给出的胜负随任务变化，不能由节点分类的胜例推断整图分类一定受益。

## 怎么读

- 按负责人要求先从[独立推导](../research/if-gcn-derivation.md)和[三方方案](../research/if-gcn-ideas-before-search.md)出发，再检索相同问题、最强对照和反例。文献树结构参考彭思达的 [learning_research](https://github.com/pengsida/learning_research)、[选题课件](https://pengsida.net/files/research_topic_selection.pdf)及 [findInnovation 模板](https://github.com/Casey-sketch-cyber/findInnovation/blob/main/templates/LITERATURE_TREE_TEMPLATE.md)。引用前已经看过的知识不算盲测。
- 以下“里程碑”指对本题有用的技术转折。选择四条脉络，分别回答图上到底赢过谁、时序在哪里产生差异、怎样训练离散单元、如何排除普通优化也能解释的提升。按年份和问题追踪，不根据搜索结果数量判断热度。
- 除标明只读摘要的条目，均打开原文核对所列章、表或公式。未逐页阅读全文或复现实验。写 arXiv 的条目按作者稿核查，不据此判断是否另有期刊或会议版本。跨论文的超参数、数据划分和任务不同，表中的数值只在原表内对比。

## 目标和阶段

要让静态图分类的使用者判断，多花八步计算换来了什么，是否有更便宜的替代。

|阶段|问题和代表做法|已到哪一步|对本项目的决定|
|---|---|---|---|
|M0|同一输入和任务，分别优化普通 GCN、脉冲 GCN|有节点和整图正反例，见甲|先和调好的普通模型对打，不用某个弱对照代替|
|M1|先聚合再发放，或先逐点变换再聚合|集合表示已有理论，视觉脉冲池化有实测，见甲|先找读出是否丢失局部分布，再考虑改顺序|
|M2|给定总量，考察脉冲时刻与有限窗口的关系|已能刻画残余电位和计数误差，见乙|统计改对和改错，不能把所有计数偏差都视为坏事|
|M3|离散计数、梯度和带噪损失|有临界阈值、局部积分和时刻梯度，见丙|先判断更精确的学习信号与简单近似是否有实质差别|
|M4|排除普通正则、额外参数、反馈计算和计数相关性|有可复用的方法，见丁|把同一强对照给普通、静态九档和脉冲三边|

## 领域视野六问

|问题|本轮判断|依据|
|---|---|---|
|哪些工作改变了做法|集合分解、直接训练的分时归一化、量化转换、临界计数和局部期望|甲的 Zaheer 与 Na，乙的 Bu 与 Hao，丙的 Titsias 与 Rapp，丁的 Kim|
|怎样演变|既有从普通网络出发减少转换差异的路线，也有直接用临界点、代理导数或时刻学习的路线|乙、丙中的目标函数与求导对象|
|最终要解决什么|在明确的时间、计算和精度约束下保留对决策有用的信息|M0 到 M4，属于研究目标|
|目前做到什么|同一研究的不同超像素任务胜负可反转，已能学到合成同步信号|甲的 Xu 表 6、乙的 Yu 图 2|
|什么仍未解决|静态图上的发放时序在计数、连续动态、训练和计算均匹配后还有多少净收益|甲至丁的限制，限本次检索范围|
|近年在追什么|低步数、有限时间内的误差、可训练时序、噪声与替代梯度的关系|2022 至 2026 年样本，不是计量排名|

## 甲 · 从读出顺序到实际图任务

先确定信息损失发生在节点聚合、聚合后阈值还是训练过程。池化前后的结构改法必须给不同激活同等机会。

|年份与发表处|论文和核对位置|地位与已知结果|限制|
|---|---|---|---|
|2017，NeurIPS|Manzil Zaheer 等 [Deep Sets](https://proceedings.neurips.cc/paper_files/paper/2017/file/f22e4747da1aa27e363d86d40ff442fe-Paper.pdf#page=2)，定理 2|里程碑。在可数元素域等假设下，逐元素变换、求和、再变换可表示集合不变函数|不能据此推断有限通道的节点 IF 比 ReLU 更好，也不能把固定求均值等同于任意可学习汇总|
|2022，ICML|Byunggook Na 等 [AutoSNN: Towards Energy-Efficient Spiking Neural Networks](https://proceedings.mlr.press/v162/na22a/na22a.pdf#page=4)，表 1、第 3.1 节|后续。普通 CIFAR‑10 图像上，去掉带脉冲神经元的全局平均池化的 SNN 1 为 86.93%，带该模块的 SNN 2 为 85.05%|分类器输入维度也变了，无法单独识别池化次序和发放效应|
|2022，IJCAI|Zulun Zhu 等 [Spiking Graph Convolutional Networks](https://www.ijcai.org/proceedings/2022/0338.pdf#page=5)，表 2|图上里程碑。CiteSeer 划分 I，SpikingGCN、GCN、DAGNN 分别为 72.50%、69.80%、72.90%|有超过 GCN 的例子，不能说超过所有普通网络。这是节点任务，表中也含前人结果|
|2024，arXiv|Mingkun Xu 等 [Unveiling the Potential of Spiking Dynamics in Graph Representation Learning through Spatial-Temporal Normalization and Coding Strategies](https://arxiv.org/pdf/2407.20508#page=21)，表 3、4 和[表 6](https://arxiv.org/pdf/2407.20508#page=24)|最接近本题。四层、每层 146 通道、MLP 读出，脉冲八步。CIFAR10 超像素上的 GC-SNN 为 51.75%，普通 GCN 为 54.14%。MNIST 超像素上两者为 92.76% 和 90.12%|同表 CIFAR10 的 GAT 已达 64.22%。模型训练及统计处理有多处区别，读出未单独干预。详情见[对照核查](../research/gcn-spikes-evidence.md)|

## 乙 · 总发放数与时序能否分开

给定总量，发放时序可以改变下层计数。转换工作关心怎样减少这种差异，直接训练的问题则是其中有多少能帮助分类。

|年份与发表处|论文和核对位置|地位与已知结果|限制|
|---|---|---|---|
|2011，arXiv 补充材料|Asohan Amarasingham 等 [Conditional Modeling and the Jitter Method of Spike Re-sampling: Supplement](https://arxiv.org/pdf/1111.4296#page=3)，第 2.1 节|方法里程碑。给定粗时间窗的计数再随机化精细时刻，形成有明确保留条件的对照|生理神经记录。我们的同图、同通道、同计数组内整段交换还保留全图各步总数，两者不等价|
|2022，ICLR|Tong Bu 等 [Optimal ANN-SNN Conversion for High-accuracy and Ultra-low-latency Spiking Neural Networks](https://arxiv.org/pdf/2303.04347#page=5)，定理 1、2|转换里程碑。量化、截断、平移配合初始电位。定理 2 在分箱内均匀等条件下分析半档平移的平均误差|分布假设作用在输入上，不能直接推出固定电流序列、随机初始电位的结论|
|2022，arXiv|Jianxiong Tang 等 [SNN2ANN: A Fast and Memory-Efficient Training Framework for Spiking Neural Networks](https://arxiv.org/pdf/2206.09449#page=4)，图 4 至 6、ReSU 与 STSU|后续。共享权重的双路径把累计脉冲信息交给普通网络路径训练|其训练方法没有给出某一份已经训练好的 IF GCN 与静态九档的改判率|
|2023，AAAI 作者稿|Zecheng Hao 等 [Reducing ANN-SNN Conversion Error through Residual Membrane Potential](https://arxiv.org/pdf/2302.02091#page=4)，图 2、式 6|后续。用残余膜电位刻画不均匀输入造成的转换差异|未固定本项目的分支、零初始值与直接训练目标|
|2023，ICLR|Zecheng Hao 等 [Bridging the Gap between ANNs and SNNs by Calibrating Offset Spikes](https://arxiv.org/pdf/2302.10685#page=5)，第 4 节、观察 2|后续。在文中的对齐条件下研究多发和少发，常见偏差为一发|不能把经验上的一发居多当成任意序列的普遍上限。我们的相邻计数证明另有偏移范围条件|
|2023，arXiv，2024 修订|Bernhard A. Moser 与 Michael Lunglmayr [Quantization in Spiking Neural Networks](https://arxiv.org/pdf/2305.08012#page=3)，算子定义和复位讨论|后续。把加权脉冲序列映射视为量化，讨论取模式复位|大输入能跨多档，规则与每步至多一发有别|
|2025，arXiv v3|Ziqiao Yu 等 [Beyond Rate Coding: Surrogate Gradients Enable Spike Timing Learning in Spiking Neural Networks](https://arxiv.org/pdf/2507.16043#page=5)，第 2.4 节、图 2|后续。人为令类别取决于哪两组同步，替代梯度可以学到同步信息|静态超像素没有这种标签生成规则。已知可学，不需再以同一玩具例子证明|
|2025，arXiv v1|Huaxu He [Revisiting Direct Encoding: Learnable Temporal Dynamics for Static Image Spiking Neural Networks](https://arxiv.org/pdf/2512.01687#page=10)，附录 A、B、C|反例。普通 CIFAR‑10、四步 LIF，保留每个神经元总数后打乱时步，文中报告 95.37% 变为 95.01%|未见这项差的逐编号不确定性或足以还原全部置乱位置的说明。小净差也不能推出单张图都不改判|

## 丙 · 离散计数能向前面的层传什么梯度

“精确”需要指明损失和神经元。连续时间事件、条件期望损失和确定性离散分类器是不同的求导对象。

|年份与发表处|论文和核对位置|地位与已知结果|限制|
|---|---|---|---|
|2015，NeurIPS|Michalis Titsias 与 Miguel Lázaro-Gredilla [Local Expectation Gradients for Black Box Variational Inference](https://proceedings.neurips.cc/paper/2015/file/1373b284bc381890049e92d324f56de0-Paper.pdf#page=3)，第 3 节|统计方法里程碑。固定其他变量的样本，逐变量做局部积分|提供条件期望的做法，没有给出脉冲计数的变化边界|
|2016，Science|Robert Gütig [Spiking neurons can discover predictive features by aggregate-label learning](https://pubmed.ncbi.nlm.nih.gov/26941324/)，只核 PubMed 摘要|计数里程碑。由总体反馈学习特征出现次数|只据摘要判断学习目标，临界点算法以下一行公式为据|
|2020，iScience|Hannes Rapp、Martin Paul Nawrot 与 Merav Stern [Numerical Cognition Based on Precise Counting with a Single Spiking Neuron](https://pages.uoregon.edu/meravs/assets/files/RappNawrotStern_iScience.pdf#page=16)，补充材料式 4|后续。多发 tempotron 用临界阈值表示发放数由一档跳到下一档的位置|改变阈值的漏电神经元，与固定阈值、改变共享电流偏移的离散 IF 不同|
|2021，ICML|Yukun Yang、Wenrui Zhang 与 Peng Li [Backpropagated Neighborhood Aggregation for Accurate Training of Spiking Neural Networks](https://arxiv.org/pdf/2107.06861#page=6)，第 6 至 7 页和[会议记录](https://proceedings.mlr.press/v139/yang21n.html)|后续。对膜电位轨迹构造邻域扰动，以损失有限差异构造反向信号|考虑单一发放变化的价值已有先例。需要说明末层线性分类器怎样让真实损失差不再需要多次下游前向|
|2024，arXiv v3|Julia Gygax 与 Friedemann Zenke [Elucidating the theoretical underpinnings of surrogate gradient learning in spiking neural networks](https://arxiv.org/pdf/2404.14964#page=10)，第 4.2 节|理论里程碑。讨论随机发放的导数依据，并用闭路积分检验替代方向是否对应某个标量损失的梯度|不能从其一般不等价推出固定的准确率损失|
|2025，Physical Review Letters|Christian Klos 与 Raoul-Martin Memmesheimer [Smooth Exact Gradient Descent Learning in Spiking Neural Networks](https://arxiv.org/pdf/2309.14523#page=2)，伪动力学和伪脉冲段落，[刊载信息](https://arxiv.org/abs/2309.14523)|后续。选择能让脉冲在试次边缘出现或消失的动力学来学习时刻和数量|不能把这组动力学的精确求导直接搬到八步硬阈值 IF 上|

## 丁 · 哪些对照会改变我们的判断

普通优化、额外参数和循环算力都有可能提高精度。这些改善可用于工程，但会改变机制归因。

|年份与发表处|论文和核对位置|地位与已知结果|限制|
|---|---|---|---|
|2017，arXiv|Twan van Laarhoven [L2 Regularization versus Batch and Weight Normalization](https://arxiv.org/pdf/1706.05350#page=3)，权重尺度与有效步长推导|优化线索。正则可以改变归一化前的范数与更新|不能从这里预测哪一组 IF 参数最该加 L2。需看实际步长和发放|
|2020，ICML|Colin Wei、Sham Kakade 与 Tengyu Ma [The Implicit and Explicit Regularization Effects of Dropout](https://proceedings.mlr.press/v119/wei20d/wei20d.pdf#page=5)，第 4 节|方法里程碑。区分噪声下目标函数的变化和梯度噪声的效果，分析损失曲率|不能据此把确定性 IF 视为 dropout。初值加噪后要有同噪声对照|
|2021，Frontiers in Neuroscience|Youngeun Kim 与 Priyadarshini Panda [Revisiting Batch Normalization for Training Low-Latency Deep Spiking Neural Networks From Scratch](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2021.773954/full)，第 3.2 节|脉冲训练里程碑。BNTT 在各时间步分开统计量与缩放参数|与现有联合 BN 有多处变化，不能同时换读出权重再只归功于时刻|
|2021，NeurIPS|Mingqing Xiao 等 [Training Feedback Spiking Neural Networks by Implicit Differentiation on the Equilibrium State](https://proceedings.neurips.cc/paper_files/paper/2021/file/79a49b3e3762632813f9e35f4ba53d6c-Paper.pdf#page=4)，第 3.2 节|后续。用平衡状态和隐式微分处理反馈|固定八步邻接传播与平衡态有别，要匹配普通循环模型的传播次数|
|2022，arXiv|Beibei Wang 与 Bo Jiang [Spiking GATs: Learning Graph Attentions via Spiking Neural Network](https://arxiv.org/pdf/2209.13539#page=4)，式 16 至 18|图上后续。先平均脉冲序列，再算注意力|不等于先按每条边算两个端点同一时刻的乘积再平均|
|2023，arXiv|Kazuma Suetake 等 [Spiking Synaptic Penalty: Appropriate Penalty Term for Energy-Efficient Spiking Neural Networks](https://arxiv.org/pdf/2302.01500#page=6)，第 4.2 节、表 2|反例。CIFAR‑10、VGG11、Adam，突触惩罚为零，衰减 10⁻⁴ 时，排除和包括 BN 的准确率各为 89.15% 和 89.87%。改为 10⁻² 则为 84.98% 和 10.00%|排除 BN 没有普遍优势。该文也没有单独只惩罚四个图卷积权重|
|2024，arXiv|Yundong Sun 等 [SpikeGraphormer: A High-Performance Graph Transformer with Spiking Graph Attention](https://arxiv.org/pdf/2403.15480#page=5)，第 3.3 节、式 5|图上后续。使用脉冲的逐元素乘积和掩码|全局注意力里的乘法不能回答已控制计数和全图节律后，固定邻接的同时发放是否仍有用|

## 难点与可借的方法

|要解释的困难|可借的方法及跨领域来源|本项目要补的证据|
|---|---|---|
|平均后稀疏信号难过两层阈值|甲的集合表示和卷积池化对照|保持同一图干线，先测单层线性读出，再与逐节点非线性对照。比较计算代价|
|不同顺序改变计数但未必有用|乙的转换理论和生理记录条件随机化|[同权重折叠](../research/if-gcn-count-identity.md)的改判上界、方向、BN 适配，另找同邻接的连续先例|
|改了代理函数，无法知道是偏差还是噪声|丙的局部积分、临界阈值、邻域损失差|[共享偏移](../research/if-gcn-single-crossing.md)与[随机初值](../research/if-gcn-initial-phase.md)分开。先判精确差与切线何时才会给不同建议|
|分数提升可能源于调参机会和计算量|丁的分组正则、BN、循环与注意力|先给普通模型和静态量化模型同等机会。用实际算力、参数和试验次数约束结论|

## 候选课题与成熟度判断

参考[彭思达课件](https://pengsida.net/files/research_topic_selection.pdf)的四种情形。① 同样输入输出已有可用方案。② 改变输入输出后已有可用方案，或若干领域有同类解法。③ 仅少数其他领域有同类解法。④ 各领域都没有较好解决。以下分类是对所列具体问题的判断，不代表录用概率或高低排序。本次检索的广度不足以断定④。

|设定和来源|具体问题|情形与区别|处理|
|---|---|---|---|
|输入静态图，输出类别。来自使用者的准确率目标|选择性 L2 能否减少普通版与 IF 的训练差距|①，常见训练手段，价值在补足公平性|低成本参照|
|输入各层节点表示，输出类别。来自静默现象|简化图级读出或换池化顺序是否有用|②，从图像和集合迁移到稀疏图，补同成本对照|优先|
|输入同一批图的两种前向，输出改判和可替代性。来自工程判断|八步是否比静态档位或连续递推多保留有用信息|②，从转换误差转向直接分类价值|先做最小鉴别|
|输入节点发放和边，输出跨图可用的同步特征。来自生理统计|保持计数与每一步总量后，真实邻边还有没有增量|③，生理统计与合成同步有邻近办法，真实静态图仍待证|有条件的高风险方向|
|输入末层带符号电流和标签，输出学习信号。来自可求解的子问题|精确处理一发是否能帮助训练|②，统计积分和计数边界已存在，需显示有限窗内确有差异|先检查是否值得求精确差|

## 待核实

- Yuxuan Zhang 等 [Pseudo-Spiking Neurons: A Noise-Based Training Framework for Heterogeneous-Latency Spiking Neural Networks](https://www.researchgate.net/publication/402629031_Pseudo-Spiking_Neurons_A_Noise-Based_Training_Framework_for_Heterogeneous-Latency_Spiking_Neural_Networks) 仅核到公开摘要和所列 AAAI 2026 书目信息。摘要谈可学习概率噪声和异质延迟。[出版页](https://ojs.aaai.org/index.php/AAAI/article/view/40086)未能读到正文，不能据此判定是否覆盖本题的起始电位公式。
- [TAS-GNN 的 OpenReview 页面](https://openreview.net/pdf?id=znBiAp5ISn)有访问验证，未核正文。部分预印本的正式刊载信息未核，故仅链接所读稿件。没有根据这些缺口提出首创主张。
- 已查论文的直接可用部分止于各行的条件。本项目的代数恒等式和界是纸面推导，适用范围见原稿。尚无本项目新增读出、分组 L2、连续对照或替代训练的结果。下一步用 [04n 的预定对照](../../tasks/04n-if-output-training.md)先回答已在跑的问题，避免把已有组重列为新实验。
