# 同样的内容，换回普通图像或视频，非脉冲网络能超过吗？

[返回研究结论](when-spikes-win.md) · [20 篇论文的内部对照](../../results/spiking-evidence/README.md)

**按同一内容下所有非脉冲方案一起比较，下面没有已确认的脉冲胜例。** CIFAR-10 和 MNIST 是原始图片的事件重录。DVS-Lip 是同一次说词动作的事件和普通强度帧，普通网络可直接用事件并超过这里的脉冲结果。下表单列原始模态的分数，不能当作最终排名。[更强对手及判定范围](strongest-nonspiking.md)

截至 2026-12-26，按数据名、原始数据论文、排行榜线索和后续论文定向追溯，跨论文、跨架构查最高准确率。下面的“最高”指本次找到且能核实出处的报告值。没有覆盖所有训练方式，也没有统一算力、预训练、模型规模、调参或重复次数。标明疑点的另列。只比较同样的预测目标，不用能耗、子组准确率、Top-5 或面积指标替代。

| 对应程度 | 非事件输入，普通模型 | 事件输入，脉冲模型 | 普通减脉冲 | 如何解读 |
|---|---|---|---:|---|
| [MNIST 同一批样本、同一划分](#mnist) | 单模型 99.83%，集成 99.87% | N-MNIST 99.71% | +0.12、+0.16 点 | 原版略高，最高值经过选择 |
| [CIFAR-10 同源但不同子集](#cifar-10) | 口径清晰的对照为 99.7%，另有正文声称 99.75% | CIFAR10-DVS 94.74%，划分未核清 | 约 +5.0 点 | 原版明显更高，不能配对归因 |
| [DVS-Lip 同一批说话者和动作](#dvs-lip) | 同步 25 帧/秒强度视频 65.51% | 同步事件 75.30% | −9.79 点 | 普通网络 STCNet 用同一事件达 76.62%，反超 1.32 点 |

这张表问普通原版能否反超，差值采用普通减脉冲。另一本[论文内对照表](../../results/spiking-evidence/README.md)问脉冲带来多少增益，因此使用脉冲减普通。下文列出每个数字的作者、表号及核对边界。

## MNIST

**对应关系。** [数据发布者](https://www.garrickorchard.com/datasets/n-mnist)明确说明训练 60,000 张、测试 10,000 张，沿用原 MNIST 的样本和划分。相机对着屏幕上的静态数字移动，得到事件流。见 [Orchard 等的采集方法](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2015.00437/full)。不能把它与抽取部分样本的 MNIST-DVS 混用。

**同一事件输入下，脉冲赢过谁？** [Deng 等，Neural Networks，表 5](https://web.ece.ucsb.edu/~lip/publications/SNN-vs-ANN-NeuralNetworks2020.pdf#page=9)中，LIF 的 99.42% 高于普通 CNN 读累积强度图的 98.63% 和二值图的 99.08%。[表 7](https://web.ece.ucsb.edu/~lip/publications/SNN-vs-ANN-NeuralNetworks2020.pdf#page=12)让普通 3D CNN 保留时间维度后达到 99.47%，反超 0.05 点。事件输入本身没有指定只能用哪种神经元。

**跨论文最高值。** [Shen 等，Patterns 2022，表 1、2](https://floyedshen.github.io/pdf/shen2022back.pdf#page=4)中，脉冲模型在 N-MNIST 为 99.71%，在普通 MNIST 为 99.67%。原版非脉冲的 [Byerly 等，Neurocomputing 2021](https://bura.brunel.ac.uk/handle/2438/23210)用胶囊网络，[表 1](https://arxiv.org/pdf/2001.09136#page=6)的单模型最高为 99.83%，该设置均值为 99.7747%。[表 2](https://arxiv.org/pdf/2001.09136#page=7)在 32 次训练所得权重的各种组合中投票，最优为 99.87%。相差 0.12 和 0.16 点分别对应 12 和 16 个样本的净差，没有逐样本配对检验。不能据此说总是能多识别这么多张。

[An 等作者稿表 3](https://arxiv.org/pdf/2008.10400#page=5)有 99.91% 的优选集成结果。本次未核实同行评议出版记录，未纳入已发表最高值。

## CIFAR-10

**对应关系。** [Li 等的数据论文](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2017.00309/full)在采集说明中写明从 60,000 张原图中每类随机选 1,000 张，共 10,000 张，再通过受控运动重录。原版官方测试集也有 10,000 张，两者不能当成同一批测试图片。事件相机感知局部亮度变化，原始 RGB 的颜色和静止部分在事件流中没有直接保留。

**同一研究中的反转。** [Deng 等表 5](https://web.ece.ucsb.edu/~lip/publications/SNN-vs-ANN-NeuralNetworks2020.pdf#page=9)用事件数据，脉冲 CNN 60.30%，普通 CNN 读强度图 51.10%，[表 8](https://web.ece.ucsb.edu/~lip/publications/SNN-vs-ANN-NeuralNetworks2020.pdf#page=12)普通 3D CNN 53.70%。[表 4](https://web.ece.ucsb.edu/~lip/publications/SNN-vs-ANN-NeuralNetworks2020.pdf#page=8)改用原始彩色图，普通 CNN 78.16%，有输入编码的脉冲 CNN 74.23%。这些是论文内部对照，以下是跨论文追查。

| 输入与模型 | 准确率 | 核过的来源和限制 |
|---|---:|---|
| 普通 RGB，预训练 DINOv2 ViT-g/14 | 99.7% | [Fini 等，CVPR 2025，表 3](https://arxiv.org/pdf/2411.14402#page=5)，冻结骨干后训练注意力分类器。取 DINOv2 行 |
| 普通 RGB，ViT-H/14 | 99.50% | [Dosovitskiy 等，ICLR 2021，表 2](https://arxiv.org/pdf/2010.11929#page=6)，JFT-300M 预训练，报告 ±0.06 |
| 普通 RGB，PyramidNet、ShakeDrop、AutoAugment 和 SAM | 98.6% | [Foret 等，ICLR 2021，表 1](https://arxiv.org/pdf/2010.01412#page=6)，由 1.4% 测试错误率换算。提供不依赖超大外部预训练的参照 |
| 事件，ABN 的 LIF 版 | 94.74% | [Kachole 等，ECCV 2024，表 1](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08133.pdf#page=11)和[补充材料表 1](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08133-supp.pdf#page=6)。核对正文 §4、补充 §2.2 和 §3.1，表头简写为 CIFAR10，指事件版。未查到能确认的具体训练、评估划分与独立选参协议 |
| 事件，I2E 预训练再迁移 | 92.50% | [Ma 等，AAAI 2026 题录](https://arxiv.org/abs/2511.08065)，[表 3](https://arxiv.org/pdf/2511.08065#page=6)、[附录](https://arxiv.org/pdf/2511.08065#page=12)。MS-ResNet18 用八步，90% 训练、10% **验证**。I2E-CIFAR10 预训练为 92.5%，换用 I2E-ImageNet 为 83.1%。未核实预训练原图与验证事件的源图是否逐张排重 |

**一个更高但有疑点的数。** [Mokhtari 等，IEEE Data Engineering Bulletin，作者公开稿第 12 页](https://arxiv.org/pdf/2601.17189#page=12)正文明确写 ViT-G/14 零样本 99.75%，按字面比 94.74% 高 5.01 点。但该段指向的图 4 展示的是另外两个数据集，表 4 又把两个数写在同一单元格，最高一格为 99.79（94.81），未能从表注确认括号内外的含义。核对了[作者网页版本](https://cs.uwaterloo.ca/~s3mohapa/papers/DPBenchmarks.pdf#page=12)和公开稿，单列正文声称，不把 99.79% 当成已确认的分类准确率。

即使只看 98.6% 的普通图像参照，也高出事件版 94.74% 约 3.9 点。这个方向不依赖上面有疑点的数字。要估计同样本差异，仍须找回源图编号，固定共同训练和评估集合，并排除对应预训练原图的交叉使用。

## DVS-Lip

**同步视频是关键。** [Tan 等，CVPR 2022，§4.1、4.2](https://openaccess.thecvf.com/content/CVPR2022/papers/Tan_Multi-Grained_Spatio-Temporal_Features_Perceived_Network_for_Event-Based_Lip-Reading_CVPR_2022_paper.pdf#page=6)用 DAVIS346 同时录下事件和 25 帧/秒的强度图。40 人读同一组 100 个词，30 人用于训练，10 人用于测试。强度视频属于普通帧输入，同一传感器输出，不能代表另一台高帧率彩色相机。把事件累积成帧仍属于事件输入。

| 输入 | 网络 | 100 词总体准确率 | 原表 |
|---|---|---:|---|
| 同步普通视频 | DFTN、Feng 等、Martinez 等 | 63.16%、63.40%、**65.51%** | [Tan 等表 2，输入标为 video 的三行](https://openaccess.thecvf.com/content/CVPR2022/papers/Tan_Multi-Grained_Spatio-Temporal_Features_Perceived_Network_for_Event-Based_Lip-Reading_CVPR_2022_paper.pdf#page=7) |
| 事件 | 普通 MSTP | 72.10% | [Tan 等表 2，event 行](https://openaccess.thecvf.com/content/CVPR2022/papers/Tan_Multi-Grained_Spatio-Temporal_Features_Perceived_Network_for_Event-Based_Lip-Reading_CVPR_2022_paper.pdf#page=7) |
| 事件 | 普通 ResNet-18 与双向 GRU | 75.10% | [Dampfhoffer 与 Mesquida，CVPR 2024 工作坊，表 1、2](https://openaccess.thecvf.com/content/CVPR2024W/EVW/papers/Dampfhoffer_Neuromorphic_Lip-Reading_with_Signed_Spiking_Gated_Recurrent_Units_CVPRW_2024_paper.pdf#page=7) |
| 事件 | 脉冲版，增加发放损失微调前和后 | 75.10% → **75.30%** | [同文表 2](https://openaccess.thecvf.com/content/CVPR2024W/EVW/papers/Dampfhoffer_Neuromorphic_Lip-Reading_with_Signed_Spiking_Gated_Recurrent_Units_CVPRW_2024_paper.pdf#page=7) |

**再追查普通网络能否利用事件。** [X. Zhang 等，PMLR 278，2025](https://proceedings.mlr.press/v278/zhang25c.html)的[表 1、2](https://raw.githubusercontent.com/mlresearch/v278/main/assets/zhang25c/zhang25c.pdf#page=8)同样用 DVS-Lip。普通时序卷积 STCNet 的 76.62% 比引用的脉冲 75.30% 高 1.32 点，二值卷积 B-STCNet 也有 76.15%。输入是用事件组成的 60 帧。论文没有在这里报告同步强度视频的新纪录，也没有逐样本配对检验。

[ACM Multimedia 2025 的 EventLip 题录](https://dblp.dagstuhl.de/rec/conf/mm/ZhangSZYXCL025.html)及[所查摘要](https://lacuna.tiptreesystems.com/work/eventlip-enhancing-event-based-lip-reading-via-frequency)另报 79.85%。只核到摘要，方法描述为事件流上的时空超图，未核到全文实验表或完整划分，未作为已核实最高值。

普通视频最优行中的 75.46% 仅是部分词的准确率。查到的后续工作多用事件做输入，不能因此更新普通视频最高值。按各自报告值，事件脉冲比普通视频高 9.79 点，而普通网络读事件也比普通视频高 9.59 点。在 2024 年工作坊这组对照中，两种模型同读事件，微调前持平，脉冲侧额外微调后最多高 0.20 点。上述研究跨年份，架构、增强和训练方式也不同，不能把 9.59 点解释为传感器的纯效果，或把 0.20 点视作已证实的神经元收益。

## 缺少对应版本或指标不符时

| 任务 | 能确认的事实 | 普通原版能否反超 |
|---|---|---|
| DVS Gesture、DVS-Gesture-Chain | [数据说明 §2.3](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08133-supp.pdf#page=4)列事件和时间标签。[Vicente-Sola 等表 3](https://strathprints.strath.ac.uk/90743/7/Vicente-Sola-etal-Neurocomputing-2024-Spiking-Neural-Networks-for-event-based-action-recognition.pdf#page=5)用手势拼接出时长不易预测的任务，脉冲 91.16%，普通 74.66% | 没找到这批动作和同一拼接规则的原生普通视频成绩。不能拿别的手势集替代 |
| N-CARS | [Sironi 等 §5.2](https://zenodo.org/records/3377375/files/08578284.pdf#page=6)用灰度测量辅助标注。[Kugele 等表 1](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00439/pdf#page=9)脉冲 94.07%，普通 94.00% | 未找到同样本纯灰度测试成绩。[Peng 等 ICCV 2023 表 1](https://openaccess.thecvf.com/content/ICCV2023/papers/Peng_GET_Group_Event_Transformer_for_Event-Based_Vision_ICCV_2023_paper.pdf#page=6)的普通 GET 达到 96.7%，输入仍是事件 |
| MVSEC 室内双目估深 | 有[同步强度图](https://daniilidis-group.github.io/mvsec/data_format/)。[Rançon 等表 4](https://arxiv.org/pdf/2109.13751v3#page=8)同为事件，脉冲平均误差 16.5 厘米，普通 26 厘米 | 未核实同口径纯强度图最高值。[同文表 1(a)](https://arxiv.org/pdf/2109.13751v3#page=7)中非脉冲 DTC-SPADE 用事件在室内 split 1 为 13.5 厘米，误差更低 |
| N-Caltech101 | [发布者说明](https://www.garrickorchard.com/datasets/n-caltech101)中的类别组成有变动，去掉 Faces，保留背景 | 未核实完全一致类别和划分的对照，不用常规 Caltech101 榜单代入 |

## 另一个同源参照

[Kim 等，ICCV 2021，采集说明](https://arxiv.org/pdf/2112.01041#page=3)把 ImageNet 的训练和验证图像重录成 N-ImageNet。原图 Top-1 方面，[Srivastava 等，CVPR 2024，补充表 4](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Srivastava_OmniVec2_-_A_CVPR_2024_supplemental.pdf#page=3)报告 OmniVec2 完整微调后 93.6%，[Chen 等，NeurIPS 2023，表 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/9a39b4925e35cf447ccba8757137d84f-Paper-Conference.pdf#page=2)报告 BASIC-L 91.1%。事件版可核实到 [ABN 的 LIF 57.04%](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08133.pdf#page=11)，[Cao 等作者稿表 1](https://rpg.ifi.uzh.ch/docs/CVPRF26_Cao.pdf#page=5)的非脉冲 ViT-B/16 用事件达到 65.11%。这里只列已核的代表值。事件输入下已存在更高的普通模型，因此不把它计作脉冲胜出的例证。
