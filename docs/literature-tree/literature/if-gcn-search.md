# IF GCN 后续问题的检索记录

2026-12-31 UTC · Codex。范围是直接训练、静态图分类、读出与时间信息、替代梯度和局部期望。证据定位见[文献树 v3](../literature-tree-v3.md)，取舍见[研究评估](../../research/if-gcn/INNOVATION.md)。这是定向查证，未做系统综述、被引量排序或全库穷尽。早前的 [GIN 检索](direct-gin-search.md)和[脉冲 GCN 调研](../../research/gcn-spikes-evidence.md)另计。

## 先后顺序与可核验边界

先写出 [Codex 第一轮推导](../../research/if-gcn-derivation.md)（`a3d95e8`），再合并[三方的候选与反例](../../research/if-gcn-ideas-before-search.md)（`efa1164`），然后启动本轮文献检索。此后每次新增问题都先记下推论，再针对该问题查证。既有知识和已查过的问题一直可见，不能声称完全盲想。

|新问题|先存的推导或提议|后查的代表检索组|
|---|---|---|
|同权重计数与静态折叠|[`e4eb7d5`](../../research/if-gcn-count-identity.md)|residual、backq、localcount|
|分组 L2|[`422e77a`](../../research/if-gcn-count-identity.md)|snnwd、wdgnn、spwd|
|共享偏移下相邻计数|[`43ad52c`](../../research/if-gcn-single-crossing.md)|once1 至 once7、guttemp|
|均匀初值的连续递推及损失界|[`ea41ba9`](../../research/if-gcn-initial-phase.md)|phase1 至 phase6、lossbound、equivclip|

下面每组同时列出送入工具的检索词。网页为通用网页检索，arXiv 全文为论文全文检索。**返回片段数**按工具各次响应中有内容的分隔块记录。同一论文可重复，部分块为附录、索引、摘要或无关记录。此数不表示检索引擎命中总数、独立论文数或支持结论的研究数。后续按标题、引文、会议页面或编号直接打开来源，位置见文献树，不把打开链接另算为检索。各组按主题和调用记录整理，并发查询不区分秒级先后。

## 本轮检索组

### deltacount · arXiv 全文 · 返回 24 个片段

- `spiking neural networks spike count threshold exact gradient number of spikes noise distribution conditional expectation gradient spike count rate IF soft reset thresholds exact probability`
- `spiking neural networks gradient training expected loss firing counts stochastic dither dynamic programming discrete spikes surrogate gradient finite difference one spike impact loss classification`

筛到膜电位扰动、损失差和时刻导数等多条路线，后核 Yang 等。

### edge · arXiv 全文 · 返回 23 个片段

- `spiking graph neural networks coincidence detection synchronous spikes edge spike attention binary AND graph classification temporal correlation firing times similarity static graphs spike GCN`
- `spiking graph neural networks temporal coincidence synchrony spikes neighbors SNN spiking attention graph correlation gate node coincidence`

包括时空图预测，未从这里核实固定发放次数的边统计。

### graphread · 网页 · 返回 25 个片段

- `spiking graph neural networks graph-level classification superpixel CIFAR10 graph spiking GCN SNN graph pooling readout non spiking aggregation after spiking node classification`
- `spiking graph classification graph-level readout spiking pooling graph-level SpikingGCN CIFAR10 superpixels spiking GNN CIFAR10 graph classification GCN`

找到图分类线索，部分 OpenReview 材料未取到原文。

### stoch · 网页 · 返回 23 个片段

- `spiking surrogate gradient smoothing threshold expected loss counterfactual spike flips exact conditional expectation estimator spikes stochastic neuron gradient noise finite difference SNN`
- `discrete spiking network expected loss counterfactual loss with and without spike gradient marginalization stochastic binary neurons exact gradient spiking`

随机神经元、平滑和贝叶斯训练并存，随后核查理论原文。

### recur · arXiv 全文 · 返回 12 个片段

- `spiking graph neural network feedback recurrent propagation time layer feedback GCN multihop spiking graph learning temporal graph iterative GNN static graphs weight sharing`

多为动态图或时序图，未视作静态任务的证据。

### graphdot · 网页 · 返回 15 个片段

- `"Spiking" "Graph Attention" spikes attention mechanism edge AND operations firing pattern neighbor similarity SGAT spiking graph neural networks time steps`
- `"spiking graph" "coincidence" attention spiking graph neural networks coincidence attention spiking GNN similarity edge synchronous node graph data`

查邻接注意力与同时发放的区别，转入算式核查。

### pools · 网页 · 返回 26 个片段

- `spiking neural networks classification pooling before after spiking layer spiking neuron avgpool pooling before threshold aggregation after IF ablation global average pooling SNN CIFAR ResNet`
- `spiking graph neural networks graph classification graph-level readout membranes local spiking before pooling superpixels GC-SNN graph classification graph pooling`

把全局池化、下采样和脉冲阈值分开，追到 AutoSNN。

### discrete · arXiv 全文 · 返回 24 个片段

- `conditional expectation binary neuron gradient other bits exact stochastic noise discrete activation gradient estimator local expectation gradients flip logits Rao Blackwell binary stochastic units noisy networks threshold expected loss spikes`
- `training spiking neural networks exact firing probability distribution gradient spike train number firing threshold distribution SNN differentiable dynamic programming voltage distribution`

通用离散变量与神经元训练混合，后核局部期望。

### delayg · 网页 · 返回 25 个片段

- `"spiking graph neural networks" feedback static multi hop recurrence timing GCN recurrent spiking graph neural networks depth time steps spiking graph`
- `spiking neural networks graph classification timing graph spiking neural networks event spiking graph neural networks (GCN) temporal feedback spikes graph layers GNN feedback graphs`

出现动态关系图、事件图，未混入本轮基准。

### tread · arXiv 全文 · 返回 24 个片段

- `spiking neural networks temporal weighted readout adaptive timing BNTT late early evidence temporal ensemble weighting global average pooling spike timing learn temporal weights classifier`
- `spiking neural networks graph learning graph spatio temporal normalization threshold scaling spikes graph GCN weighted time readout membrane graph-level graphs timestep`

追到图上的时空归一化，需区分训练统计和读出权重。

### sgat2 · 网页 · 返回 22 个片段

- `"Spiking GATs" Spiking GAT learning graph attention binary spike similarity Hamming attention coefficients graph node`
- `SpikeGraphormer arxiv spiking graph attention mechanism product spike attention graph`

核对 Wang 与 Jiang、Sun 等的计算顺序。

### sgtime · 网页 · 返回 7 个片段

- `"spiking graph neural" "synchrony" pair spikes temporal coherence messages graph classification spike coincidence graph spiking agreement neuron attention edge-wise spike interaction`
- `spiking neural networks "coincidence detection" graph SNN static graphs edge spikes synchrony "spiking graph" similarity STDP neural graph`

同步编码和图注意力并非同一个干预。

### expected · 网页 · 返回 21 个片段

- `"Local Expectation Gradients" discrete variables flip stochastic units Rao Blackwell binary neural networks cost local expectation gradients discrete neuron gradient propagation`
- `"spike count" "gradient" spiking neural network exact spike count distribution thresholds IF expected loss temporal training stochastic threshold dynamic programming single neuron count noise surrogate closed form`

核查局部期望梯度的适用条件。

### qgcn · 网页 · 返回 23 个片段

- `"spiking" "CIFAR10" superpixels GC-SNN graph classification SGNN graph readout graph pooling graph classification spike GCN graphs readout spiking graph neural networks structure topology pooling time`
- `TAS-GNN Topology-aware Spiking Graph Neural network pooling graph level spiking readout classification graph spike structure graph classification`

追到 Xu 等扩展实验。本轮只用作者稿明确列出的表。

### gpools · 网页 · 返回 18 个片段

- `spiking neural networks "pooling before" spike vs "after" pooling SNN LIF average pooling spike activation pooling order before activation moving pooling before after neuron ablation`
- `spiking neural network "before pooling" "after pooling" LIF spiking layer temporal pooling mean over time before classification pooling effect order SNN classification readout`

检查放电与池化顺序。没有找到相同预算和图读出全部匹配的直接结论。

### fb · 网页 · 返回 19 个片段

- `"Training Feedback Spiking Neural Networks" implicit feedback spatial SNN cross-layer recurrence spike graph neural networks layers feedback CIFAR discrete training`
- `feedback "spiking graph neural network" static GNN feedback connections input output spike neural graph representation networks GCN spike graph classification depth`

核对 Xiao 等的反馈与隐式微分。

### timeweights · 网页 · 返回 23 个片段

- `temporal readout weighting "spiking neural networks" learnable temporal classifier weights time step adaptive output training BNTT temporal attention spiking neural network weighted sum CIFAR10 arxiv softmax output`

区分分时加权、分步归一化与动态神经元。

### synchro · 网页 · 返回 19 个片段

- `neuronal synchrony conditional jitter spike coincidences firing rates bins count matched null model exchange cross-correlation trial shuffling conditional synchrony spike coincidence methods Amarasingham`

向后追溯条件抖动与神经元同步性检验。

### timing · 网页 · 返回 24 个片段

- `"spike timing" versus spike count temporal permutation shuffling static images SNN temporal information shuffle spike order rate networks CIFAR10 spiking trained discriminative`
- `"shuffling" "spike timing" rate coding spiking neural networks accuracy spike counts static CIFAR-10 temporal shuffle time preserving rates directly trained spiking neural networks rate ANN comparison`

查计数不变的时序扰动及人为同步任务。

### mismatch · 网页 · 返回 23 个片段

- `"spike count" "exact gradient" IF discrete spiking networks "spike count" neuron threshold number of output spikes multispike spike threshold surfaces training time-dependent supervised membrane smoothing SG`
- `spiking neuron backpropagation exact spike count multiple spike tempotron threshold critical voltage spike threshold surface derivative target adjustment count temporal learning spike time synaptic response threshold gradient`

有事件梯度、边界学习和发放时间监督，目标函数不同。

### coin · 网页 · 返回 19 个片段

- `spiking attention spike coincidence synchrony dot-product binary attention spikes "coincidence" graph neighborhood spiking neural networks visual event classification coincidence detection spiking attention`
- `"spike synchrony" temporal jitter fixed spike count neurostatistics coincidence correlogram surrogate spike trains conditional spike count jitter test Amarasingham arxiv`

沿着同步和抖动的文献核查交换条件。

### deeppool · 网页 · 返回 25 个片段

- `graph neural networks graph-level classification pooling features transform before pooling Deep Sets mean pooling elementary sum nonlinear deep sets pre pooling moments graph neural network graph classification readouts`
- `IGEL giant graph spiking neural networks "graph classification" on graphs SNN TU datasets readout pooling graph classification SpikeGCL temporal pooling spike neural networks graph level readout`

查先变换再聚合的理论条件，核对 Deep Sets。

### residual · 网页 · 返回 23 个片段

- `"unevenness error" "membrane potential" offset spikes ANN SNN conversion spike count residual membrane potential floor error threshold soft reset correct simplified ReLU final membrane potential`
- `SNN quantized neural networks "residual" spike count mapping IF temporal information inference static surrogate ANN exact simultaneous spiking to ANN conversion graph spiking`

两篇 Hao 等的转换工作覆盖残余电位和偏移发放。

### backq · 网页 · 返回 20 个片段

- `"SNN-to-ANN" spike "quantization" rate conversion spiking neural network static ANN conversion error from SNN to ANN rate firing unevenness`
- `"SNN-to-ANN" direct training SNN static quantized neural networks spiking neurons temporal dynamics SNN-to-QNN rate networks spiking temporal information without time steps`

查到 SNN2ANN，原文为共享权重训练，不能代替同权重折叠检验。

### localcount · arXiv 全文 · 返回 23 个片段

- `soft reset IF neuron average output spike count floor quantization final membrane potential positive negative unevenness errors early excitation residual potential exact temporal error ANN conversion pulse classification`
- `spiking neural networks directly trained static quantized network approximation temporal correlation post training SNN equivalent QNN activation counting timing influential information loss rate code`

定位 QCFS 与转换误差的适用范围。

### ifpool · arXiv 全文 · 返回 24 个片段

- `"spiking graph neural" "graph-level" prediction classification GNN graph pooling classification temporal averaging pooling CIFAR-10 superpixels graph readout ablation`
- `"spiking graph neural networks" "graph classification" Superpixel CIFAR10 graph processing mean pooling spiking GCN latent neural networks spike graph neural networks graph-level classification readout pooling ablation temporal`

查图级归一化和图分类，核对 Xu 等。

### snnwd · 网页 · 返回 24 个片段

- `spiking neural networks "weight decay" tuning "weight decay" exclude batch normalization parameters convolution layers ablation SNN CIFAR10 surrogate gradient normalization effective learning rate spikes training recommendations`
- `"weight decay" effects spiking neural networks training with weight decay L2 regularization BN scaling parameters only convolution weights empirical surrogate spiking weight decay threshold ablation`

寻找 SNN 中参数分组与权重衰减消融。

### wdgnn · 网页 · 返回 24 个片段

- `GCN "weight decay" layer specific decays spiking graph neural networks ablation L2 graph convolutional networks CIFAR-10 superpixel GNN spiking GCN weight decay tuning weight decay`
- `L2 regularization batch normalization effective learning rate neural networks excluding batchnorm weight decay regularization scale invariant layers Adam empirical`

核对 BN 前权重范数和有效步长的联系。

### spwd · arXiv 全文 · 返回 12 个片段

- `spiking neural networks weight decay ablation L2 regularization batch normalization scale weight decay parameter different weight decay SNN training tricks threshold gradient norm firing rate`

定位 Suetake 等的 VGG11 对照与负结果。

### chist · 网页 · 返回 13 个片段

- `"Conditional modeling and the jitter method" conditional jitter spike time animal neurophysiology synchrony Amarasingham 1111.4296 2012 spike shuffling representation counts`

核对抖动法的条件模型和窗口。

### venues1 · 网页 · 返回 10 个片段

- `"Spiking Synaptic Penalty" Conference ICML Suetake ICLR AISTATS 2023 weight decay`
- `"Backpropagated Neighborhood Aggregation" ICML 2021 official PMLR paper Yukun`
- `site:openreview.net "Bridging the Gap between ANNs and SNNs by Calibrating Offset Spikes" ICLR 2023`

核作者稿、ICML 论文集及 ICLR 录用信息。

### venues2 · 网页 · 返回 20 个片段

- `"Three Mechanisms of Weight Decay Regularization" iclr 2019 openreview`
- `"Spiking GATs" graph attention main paper venue 2022 published Wang Jiang`
- `"Unveiling the Potential of Spiking Dynamics in Graph Representation Learning" publication journal Xu DOI journal paper`

核图注意力、BN 正则和图归一化的版本信息。

### venues3 · 网页 · 返回 20 个片段

- `"SpikeGraphormer" Information Sciences publication spiking graph attention 2026 Sun doi`
- `site:proceedings.neurips.cc Deep Sets 2017 authors Zaheer`
- `"Beyond rate coding: surrogate gradients enable spike timing learning" publication 2026 neuromorphic computing article author Yu`

核 Deep Sets 论文集、同步识别和图 Transformer。部分出版商页未读到，沿用作者稿。

### collapse1 · 网页 · 返回 21 个片段

- `"SNN2ANN" spiking neural networks rate direct training arxiv spike count conversion`
- `spiking neural networks "temporal" vs "rate" direct training SNN changing the timing static dataset time shuffle CIFAR10 pulse rate quantized ANN activations post training`

追到静态图像保计数置乱的读数，以及 SNN2ANN。

### collapse2 · arXiv 全文 · 返回 24 个片段

- `spiking neural networks collapsing time dimension to a single timestep equivalent rate training actual spike counts directly trained SNN performance unchanged comparing fixed weights temporal information static data`
- `time dependent spiking network spike rate conversion ANN with quantization static image temporal codes inference mapping SNN to ANN direct training`

核查时序等价检索的漏项，综述和压缩工作较多。

### rlcond · 网页 · 返回 23 个片段

- `injecting noise spike neurons conditional expectation gradients SNN discrete loss gradient variance threshold surrogate noise escape probability gradient spike count shared bias different timesteps`
- `spiking neural networks expected loss surrogate gradient conditional "threshold" dither discrete spike gradients distribution current noise`

查到 Gygax 与 Zenke 的随机导数讨论。

### wdmore · 网页 · 返回 23 个片段

- `"Spiking Synaptic Penalty" L2 CIFAR decay excl BN layer "spiking neural networks" weight decay batch normalization exclude bias weight decay`
- `"spiking neural networks" exclude weight decay L2 weight regularization BatchNorm parameters SNN normalization training decay optimizer convolutional layers spiking neural networks`

区分 BN 排除与按模块选择 L2，未核到本次模型的直接对照。

### grread2 · 网页 · 返回 19 个片段

- `spiking graph convolutional neural network graph classification pooling mean graph readout spiking neurons direct training SNN "CIFAR10" graph benchmarks superpixel spiking GCN "GC-SNN" dataset`
- `SNN readout LIF pooling network before after activation spike graph GNN classification sum average max global pooling graph classification SCN`

排除名字相似但不做整图分类的例子。

### synapseco · 网页 · 返回 14 个片段

- `"spike synchrony" "spiking graph" neural networks synchrony coincidence graph classification edge spikes spike trains static graphs timing learning spiking graph convolution`
- `"coincidence" "spiking graph" synchrony edge timing similarity spike attention node simultaneous activity spike trains SNN`

区分生理神经元同步、时序预测和邻接脉冲统计。

### condexp · 网页 · 返回 19 个片段

- `"Elucidating the theoretical underpinnings" surrogate differentiable stochastic spiking networks arxiv gradient expected loss exact`
- `spike learning expected loss dynamic programming surrogate "stochastic" gradient over spikes discrete local expected loss single spike threshold trains`

核对 Gygax 与 Zenke 原文及其限制。

### snnwdmore · 网页 · 返回 12 个片段

- `"Spiking Neural Networks" "normalization" "weight decay" excluding "batchnorm" no decay bias weight norm BN gamma norm parameter ablation CIFAR optimizer spiking network weight decay normalization`
- `"spiking" "weight decay" Spiking synaptic penalty IJCAI Suetake Proceedings IEEE venue performance synaptic CIFAR spiking`

额外查分组衰减和补充材料，不用检索片段推断结论。

### datedpub · 网页 · 返回 18 个片段

- `"Revisiting Direct Encoding" "Learnable Temporal Dynamics" spiking neural networks authors journal`
- `site:dl.acm.org or site:direct.mit.edu "Elucidating the Theoretical Underpinnings of Surrogate Gradient Learning in Spiking Neural Networks" journal Neural computation 2025 Gygax`
- `"SNN2ANN" Tang Spiking Neural Networks IEEE 2023 Neural`

核 He、Tang 等预印本的版本和 Gygax 等的公开资料。

### once1 · 网页 · 返回 18 个片段

- `"spike count" "one spike" perturbation input bias IF neurons spike count change integrate and fire dynamic programming input current monotonic constant bias perturbation stochastic gradient time steps`
- `spiking neural networks additive uniform "dither" time constant noise perturbation quantization gradient integrate fire spike count difference thresholds SNN training`

查共享电流扰动能否至多改一发，结果多为别的量化问题。

### once2 · arXiv 全文 · 返回 24 个片段

- `integrate fire neural networks uniform noise bias carried across time steps conditional distribution spike count monotonic firing thresholds integrate and fire neuron soft reset bounded spike count input current quantization gradient`
- `training spiking neurons surrogate alternative analytic expected loss current perturbation exact gradient expectation spike count thresholds output rate finite steps noisy`

查带噪有限窗梯度，追到连续时间可微发放方案。

### once3 · 网页 · 返回 25 个片段

- `spiking neural networks temporal "one spike" gradient counterfactual spike insertion deletion measure difference of loss last layer firing count surrogate gradient`
- `surrogate gradient spiking neuron exact gradient spike train loss finite differences threshold shift integrate fire spike count change count distribution gradients network input current noise`

比较一发的反事实损失与时间梯度、布尔导数。

### once4 · 网页 · 返回 22 个片段

- `expected gradients "stochastic rounding" quantized neural network discrete derivative loss unbiased gradient two neighboring bins activation expected loss one quantization level discrete backpropagation noise`
- `independent stochastic rounding "finite difference" discrete gradients binary unbiased discrete gradient conditional expectation neural network RAM MuProp DARN fast stochastic gradients`

查邻档随机舍入与离散梯度估计，未把通用方法列为 IF 证实。

### once5 · 网页 · 返回 19 个片段

- `"critical" spike count threshold multi-spike tempotron derivative spike threshold minimum threshold voltage output neuron pulse count ReSuMe Gütig critical threshold`
- `multi spike learning spiking neural networks number of spikes critical threshold current bias derivative count spiking tempotron multispike gradient`

追查多发 tempotron 的临界阈值，读 Rapp 等补充推导。

### once6 · 网页 · 返回 18 个片段

- `"uniform noise" "membrane potential" "spike count" floor quantization integration fire SNN activation gradient initialization dithering additive bias bounded error spike count`
- `"spike count" "soft reset" "gradient" step functions analog input current discrete output spiking neural network spike count based backpropagation multi spike optimal threshold bias firing error derivative`

查看发放次序、计数传播和局部梯度，部分论文页不通。

### once7 · arXiv 全文 · 返回 12 个片段

- `"spiking" networks "counterfactual" surrogate gradient local expectation single spike effect spike train gradient exact marginal derivative spike probability SNN`

查概率梯度、采样与局部期望。

### estgrad · 网页 · 返回 20 个片段

- `unbiased stochastic automatic differentiation discrete random variables gradient flipping discrete neighbors CatLog Derivative Estimation Stochastic Programs "conditional" RAM Bernoulli discrete ARM local gradient expectation derivative change loss CatLog Monte Carlo`

查离散随机图的梯度估计，控制本轮算法的声称范围。

### guttemp · 网页 · 返回 22 个片段

- `Robert Gutig "Spiking neurons can discover predictive features" multispike tempotron spike-threshold surface gradient filetype:pdf threshold voltage learning 2016`
- `critical threshold neurons multi-spike tempotron computation surface time classification neuronal learning voltage gradient efficient threshold numerical cognition gradient threshold MST spike count method Gütig spike-threshold surface`

Gütig 仅核摘要，Rapp 等核公式，阈值分界思想有清晰先例。

### venue4 · 网页 · 返回 19 个片段

- `Ziqiao Yu "Beyond rate coding" journal Neuromorphic Computing Engineering published DOI abstract co-author work "2026" institutional repository`
- `site:pubmed.ncbi.nlm.nih.gov Julia Gygax Zenke "Theoretical Underpinnings" "Surrogate"`
- `"Smooth exact gradient descent" Klos Memmesheimer Physical review journal 2025`

用作者稿的期刊栏核 Klos 与 Memmesheimer。Yu 等就所读预印本记录。

### phase1 · 网页 · 返回 18 个片段

- `spiking neural networks "random initial membrane" uniform spike count quantized ANN SNN conversion soft reset input current change stochastic rounding average firing rate`
- `"initial membrane potential" "uniform distribution" IF neuron expectation spikes count clipping ANN SNN conversion nonconstant input unevenness quantization smoothing`

检索随机起始电位和初值偏移的区别。

### phase2 · arXiv 全文 · 返回 22 个片段

- `spiking neural networks IF neuron soft reset exact cumulative spike counts uniform initial membrane potential expectations min max temporal clip analog equivalent quantization error rectified integrate fire`
- `directly trained SNN "initial membrane potentials" random uniform dithering residual noise distribution soft reset spiking neurons quantization expectation rate exact spike count smooth activation`

向后追踪初始膜电位、有限时间窗估计和残余电位假设。

### phase3 · 网页 · 返回 15 个片段

- `"cumulative" "spike count" "clip" IF neurons ANN SNN conversion spike train clipping activation time-dependent rate cumulative sum floor unevenness error firing rate time varying`
- `"cumulative spike count" min max input integrate-and-fire soft-reset non-leaky exact spike counts time dependent ANN SNN conversion unfolding recursive clamp`

核查时间累加、递推截断及连续电位表述，未核到同条件的直接结果。

### phase4 · 网页 · 返回 23 个片段

- `"Integrate-and-Fire" quantization spike trains exact operation Alexiewicz soft reset Moser quantizer nonnegative single pulse IF rates`
- `IF neurons "stochastic rounding" "initial" membrane potential spike activation quantization SNN uniform noise dither spike train surrogate gradient quantized neural network uniform potential offset`

核对 Moser 和 Lunglmayr 的量化和取模复位，规则与每步最多一发有差别。

### phase5 · 网页 · 返回 18 个片段

- `"spiking neural networks" "uniform" initial potential IF neuron unbiased firing rate "expectation" reset residue QFFS ANN conversion floor clip shift initial voltage learnable`
- `random initial voltage distribution "firing rate" expected gradient spike count quantization "uniform" integrate-and-fire soft reset neural networks activation noise initial potential uniform quantized network training`

追查弱电流、随机初值和概率噪声。发现 PseudoSN 线索。

### phase6 · arXiv 全文 · 返回 23 个片段

- `"quantization" "cumulative" spiking convolutional network IF rate clipping residual membrane fixed spike rate exact equivalence "temporal" max min "firing rate" time steps causal errors spiking network`
- `spiking "rate" temporal "clipping" "temporal unevenness" ANN SNN conversion successive graph activation conversion equations cumulative input error underflow overflow clamp max minimum discrete soft reset spike count potential`

核对 Li 等作者稿的输入时序假设，辨别不同的量化关系。

### lossbound · 网页 · 返回 22 个片段

- `"cross-entropy" "Jensen" quantization "stochastic rounding" classification convexity loss softmax discrete unbiased neural network local gradients logits clipping bounds maximum minus minimum`
- `expected dropout loss logistic regression softmax explicit regularization stochastic noise cross entropy expectation Hessian variance second order correction bounds`

追到 Wei 等关于显式和隐式噪声效应的分析。

### pseudoref · 网页 · 返回 17 个片段

- `"Pseudo-Spiking Neurons: A Noise-Based Training Framework" arxiv initialization heterogeneous latency spikes voltage time`
- `"Spiking Neural Networks with Consistent Mapping Relations" spike count error rate conversion first authors 2024`
- `"Towards Lossless ANN-SNN Conversion" Neurips IJCAI Dual-Phase Optimization AI 2022 spiking`

核实拟脉冲代理和转换论文的版本，AAAI 论文页未能直接打开正文。

### pnname · 网页 · 返回 12 个片段

- `"Pseudo-Spiking Neurons" heterogeneous latency noise training authors "Zhang" citation -site:ojs.aaai.org`
- `"Pseudo-Spiking Neurons" spike-based noise framework ICLR homogeneous "PSN" -site:ojs.aaai.org arxiv github -site:paperverge.com`
- `"pseudo-spiking neurons" training heterogeneous latency PDF -site:aaai.org github pdf arxiv`

沿标题查作者公开摘要。只有摘要纳入待核事项。

### equivclip · 网页 · 返回 1 个片段

- `"IF" "cumulative potential" "clamp" cumulative count "membrane potential" ANN-SNN exact sequence "initial" integrator outputs non-negative floor rate inversion discrete time clipped spike quantization`
- `"membrane" "expected spike count" "uniform" integrated inputs soft reset spiking neural networks neuron "initial voltage" floor heterogeneous time varying quantization count piecewise-linear clipping bounded rate time temporal layer non-negative spikes integration dynamics`

更严格的递推检索只返回一个低相关片段，不能据此判断首创。

### gseq · 网页 · 返回 13 个片段

- `"spiking graph" "graph representation" readout "graph classification" average pooling direct spiking neural networks GCN readout multiple layers spike graph classifiers papers ANN`
- `"spiking graph" "superpixel" pooling readout CIFAR10-SP GNN spiking GCN "classification" graph representation neurons graph classification spatial normalization graph-level readout`

补查带读出条件的图级工作，核对 IJCAI 原文与任务类别。

### tasgr · 网页 · 返回 10 个片段

- `"TAS-GNN" "Topology-Aware Spiking Graph" spiking graph neural network arxiv dataset node classification`
- `"Exploiting Spiking Dynamics" graph feature normalization graph classification Xu nature graph 2026 "Unveiling" citation GC-SNN dataset graph benchmark title journal`
- `"Revisiting Batch Normalization" low latency Kim Panda BNTT site:frontiersin.org`

核对 BNTT 期刊全文第 3.2 节。TAS-GNN 未获原文，暂不据其下结论。

## 04n 封存后追加的核查

先在 `c6adbb3` 保留[读出推导](../../research/if-gcn/after-04n.md)，再查多层聚合和残差。五维上界与固定均值对照单独保存在 `cdbad23` 后，再查无拓扑对照和均值消融。以下为两批新增的网页检索，核对原文的范围、页码和判断都在该页最后一节。仅作后续解释，未修改实验定义或补评留出。

### jk · 网页

- `spiking graph neural networks residual readout residual branches spike count graph classification linear readout graph embeddings graph pooling jumping knowledge GCN`
- `Jumping Knowledge networks concatenation residual graph layers representation equivalent differences layers readout graph-level node features GIN layer-wise linear prediction ICML`
- `spiking neural networks classify spike count residual branch addition shortcut continuous default spiking graph convolution graph classification shortcut raw input features spikes rate layer aggregation`

### sgi · 网页

- `"spiking graph" "graph classification" "residual" graph-level graph convolution spike GCN readout SNN residual blocks linear shortcut superpixel`
- `site:arxiv.org "spiking graph" "readout" graph-level graph classification pooling residual GNN readout spike count`

### resid · 网页

- `spiking neural networks residual multi-bit spike addition continuous shortcut spike driven transformer SEW residual identity add Spiking Resnet Fang Yao`
- `site:openreview.net spiking graph convolutional network graph classification readout superpixel graph SNN Xu pooling graph-level`

### jk2 · 网页

- `layer difference residual intermediate layers readout Jumping knowledge GNN graph classification residuals linear combination telescoping differences jumping knowledge concatenation how powerful are graph neural networks READOUT Eq 4`

### m0 · 网页

- `graph classification baseline ignoring graph structure molecular social network mean of node features GNN graph image superpixel mean-pooling Errica fair comparison graph-agnostic`
- `CIFAR10 superpixel GNN graph classification node features colors coordinates baseline structure-agnostic MLP GCN mean baseline CIFAR10 GNNBenchmarking graph neural networks`

### m0control · 网页

- `ablation feature mean replacement continuous shortcut constant baseline mean ablation neural networks activation patching causal effects mean ablate activation circuit edge mean original work`
- `graph classification spiking residual spike count GCN CIFAR10 superpixel feature mean bypass add readout branch ablation graph classification structure skip input`
