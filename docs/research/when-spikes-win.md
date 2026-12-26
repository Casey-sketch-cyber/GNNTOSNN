# 脉冲网络在哪些情况下赢过普通网络？

更新至 2026-12-26。以准确率或原任务的预测误差为准，能耗、速度、稀疏率另计。[同一内容的普通原版与事件版](event-and-original.md) · [逐篇原表和反例](../../results/spiking-evidence/README.md) · [计算数据](../../results/spiking-evidence/within-paper.json)

**在本次核查范围内，尚未确认一个同时超过同内容、同任务各类强非脉冲方法的已发表案例。** 下文的“赢”只指超过点名的对照。DVS-Lip 和 ModelNet10 都有数值更高的非脉冲结果。另有对手不足或数据划分不一致的例子，仍待核验。详见[逐类查找更强对手](strongest-nonspiking.md)。

调研的用途是[从机制反推适合脉冲 GIN 的真实任务](gin-and-task.md)。值得检验的改动包括训练时扰动初始膜电位和改变每步能传出的信息量。两者都已有脉冲骨架内的消融，能否在普通 GIN 也充分调参后保持增益仍未知。

## 先分开三个问题

1. **同样输入，换网络能否赢？** 同一篇里找两边都读事件或都读普通数据的结果。还要检查两边是否都能利用时间、是否同等调参、是否都做了额外训练。
2. **同样内容，换回普通版本能否赢？** 跨论文找普通视频或原始图像的最高非脉冲结果。普通 MNIST 和 CIFAR-10 都更高，DVS-Lip 同步强度视频更低。[逐项列出最高值、原始划分和未核实项](event-and-original.md)。把事件累加成图片仍然使用事件相机数据。
3. **哪项改变起作用？** 数值更高只说明这组比较的结果。固定其余条件再开关一项设计，才能估计这项设计在该设置下的贡献。要说脉冲获益更多，还需要普通版的对应改动。

## 最值得读的五组对照

| 数据及出处 | 什么时候脉冲赢 | 哪项对照改变了解读 |
|---|---|---|
| 真实手势拼成序列，[Vicente-Sola 等，Neurocomputing 表 3](https://strathprints.strath.ac.uk/90743/7/Vicente-Sola-etal-Neurocomputing-2024-Spiking-Neural-Networks-for-event-based-action-recognition.pdf#page=5) | 单个动作时长难预测，两边都按时间步归一化，脉冲 91.16%，普通 74.66% | 时长较可预测，脉冲 96.32%，普通 99.52%。同一事件来源，胜负反转 |
| 静态数字的事件重录，[Deng 等，Neural Networks 表 5](https://web.ece.ucsb.edu/~lip/publications/SNN-vs-ANN-NeuralNetworks2020.pdf#page=9) | N-MNIST 的脉冲 CNN 99.42%，普通 CNN 看累积强度图 98.63% | [表 7](https://web.ece.ucsb.edu/~lip/publications/SNN-vs-ANN-NeuralNetworks2020.pdf#page=12)普通 3D CNN 保留时间后为 99.47%。普通模型能否使用时间很关键 |
| 静态三维点云，[Ren 等，NeurIPS 2023 表 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/8296d5800a8e68e58ad0472b393be80e-Paper-Conference.pdf#page=9) | ModelNet10 的改进脉冲 PointNet 从 92.32% 提至 93.31%，超过普通模型的 92.98% | 训练时扰动初始膜电位，推理用四步。ModelNet40 同样加扰动从 87.13% 提至 88.61%，仍低于普通模型 89.20% |
| 静态 RGB，[J. Zhang 等，IEEE TPAMI 在线版](https://ieeexplore.ieee.org/abstract/document/11783191)，[作者稿表 III](https://arxiv.org/pdf/2607.11914#page=8) | CIFAR-10 上 ReLU 95.84%，常规六步 LIF 95.04%，四步簇发模型 96.25% | [表 IX](https://arxiv.org/pdf/2607.11914#page=12)只看改进版里的二值与簇发为 96.08% 和 96.25%，相差 0.17 点。相对 ReLU 的 0.41 点包含其他变化 |
| 连续语音，[Bittar 与 Garner，Frontiers in Neuroscience 表 8](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/pdf#page=12) | 普通语音命令滤波器组特征，宽度 512，自适应递归脉冲网络 94.51%，普通 RNN 92.09%，GRU 94.32% | 更强的非脉冲 liBRU 为 95.06%。两边都有 dropout。不能把胜负归为脉冲天然等效于 dropout |

**手势案例支持什么？** 膜电位能保留前面时间窗的信息，动作边界变化大时可能更有用。不过 [同文表 5](https://strathprints.strath.ac.uk/90743/7/Vicente-Sola-etal-Neurocomputing-2024-Spiking-Neural-Networks-for-event-based-action-recognition.pdf#page=6)让两种时序头共用普通空间特征，较大的 LSTM 达到 88.80%，递归 IF 头 77.80%。这项结果支持把记忆能力纳入对照。静态图重复输入没有带来新的相机观测，不能照搬解释。

**点云案例为什么值得优先读？** [Ren 等表 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/8296d5800a8e68e58ad0472b393be80e-Paper-Conference.pdf#page=9)还报告了只推理一步的情况。在 ModelNet10 上，加扰动后反而从 91.99% 降至 91.66%。同一项训练改动的增益随推理步数改变，值得在静态图上区分训练扰动与多步累积。普通版是否加入等强噪声也能提高，这篇论文没有回答。

## 和图神经网络最相关的证据

- [Zhu 等，IJCAI 2022，表 2](https://www.ijcai.org/proceedings/2022/0338.pdf#page=5)在 CiteSeer 两种划分下，SpikingGCN 对 GCN 分别高 2.70 和 4.06 点。Cora、ACM、PubMed 随划分换方向。[表 6](https://www.ijcai.org/proceedings/2022/0338.pdf#page=6)更接近我们，在 MNIST 超像素图上 20 步脉冲 GCN 94.50%，高于引用的 MoNet 91.11%，低于 SplineCNN 95.22%。传播与编码也改了，没有同构的 GIN 对照。
- [Li 等，ICLR 2024，表 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=8)的 SpikeGCL 在六个数据集上有五个高于常规 GCN。改和同属自监督的 BGRL 对比，只有 ogbn-mag 高。[表 7](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=22)单看 IF 换 LIF，四升一平一降，其中 CS 从 91.2% 到 92.1%，ogbn-mag 从 31.0% 到 29.8%。
- [Sun 等，NeurIPS 2024，表 1 节点分类列](https://papers.neurips.cc/paper_files/paper/2024/file/3ba7560b4c3e66d760fbdd472cf4a5a9-Paper-Conference.pdf#page=8)的 MSG 在 Computers、Photo 和 Physics 比表中最强普通项分别高 0.07、0.44、0.08 点，CS 低 0.06 点。还引入了流形表示。这些小差值不足以证明神经元本身带来稳定收益。
- [G. Zhang 等，NeurIPS 2025，表 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/4c454d34f3a4c8d6b4ca85a918e5d7ba-Paper-Conference.pdf#page=7)的 LGC-SGT 在三组静息态功能磁共振脑图上，都高于同表最强非脉冲模型。十折平均分别高 0.9、2.5、3.2 点。[式 11](https://proceedings.neurips.cc/paper_files/paper/2025/file/4c454d34f3a4c8d6b4ca85a918e5d7ba-Paper-Conference.pdf#page=5)让脉冲决定保留哪些特征，同时保留发放前的实值强度。[表 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/4c454d34f3a4c8d6b4ca85a918e5d7ba-Paper-Conference.pdf#page=8)去掉这项读出，三组都下降。这个例子含专用图结构、混合读出和损失函数，不等于把普通 GIN 换成脉冲 GIN 就能赢。
- 后续 [SGNNBench 会议目录](https://neurips.cc/Downloads/2026#:~:text=SGNNBench)的[作者稿表 1、2](https://arxiv.org/pdf/2509.21342v2#page=6)里，CiteSeer 的 SpikingGCN 为 63.20%，GCN 为 73.14%。同一评测下 MSG 在 Chameleon 高于 GCN，在 Roman-Empire 又大幅落后。协议、实现和划分需要逐一核对，不能把不同实验的数值直接相减当成复现误差。

这批论文没有提供足够证据证明 GIN 是唯一受益架构。检验“更适合 GIN”需在同一数据划分、编号和训练预算下比较两项增量，即 GIN 的脉冲减普通，再减去 GCN 的脉冲减普通。零 dropout 和各自调好 dropout 应分开报告。不能仅凭 GIN 的绝对分数高于 GCN 推断。

## 还有哪些条件

- **只在训练变难时领先。** [Venkatesha 等，IEEE TSP，表 I](https://arxiv.org/pdf/2106.06579v1#page=7)在 CIFAR-10 联邦学习中，单客户端脉冲低 9.73 点，100 个客户端每轮抽 10 个时高 16.70 点。这是第 100 轮验证分，优化设置也有差异。[Kaimal 等，表 2](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1827009/pdf#page=9)的呼吸音频谱图在两个客户端类别差异最大的一档脉冲 49.19%，普通 47.68%，其余三档相反。两篇都没有证明原因是隐式 dropout。
- **评价指标能改变结论。** [Wu 等，AAAI 2025，表 2](https://arxiv.org/pdf/2502.15811#page=6)的静态 ModelNet10 脉冲点云 Transformer 总准确率高 0.48 点，等权平均每类却低 0.32 点。[表 6](https://arxiv.org/pdf/2502.15811#page=7)固定每步采 512 点时，ModelNet40 的 IF、LIF、PLIF、HD-IF 分别为 90.99%、91.08%、91.28%、91.43%，都低于表 2 的普通版 91.73%。
- **过拟合是候选解释。** [Rançon 等，IEEE Access，表 4](https://arxiv.org/pdf/2109.13751v3#page=8)的双目事件估深，训练平均误差脉冲 8.7 厘米、普通 8.2 厘米，测试分别为 16.5 和 26 厘米。这个方向符合过拟合较轻的解释，但上采样、偏置、归一化也不同。
- **只赢特定条件。** [另外几篇的原表](../../results/spiking-evidence/README.md)还包括流式转换、口型、语音命令、发动机等单变量时序、带钾通道的自适应神经元。已单列额外微调、测试峰值、工作坊和只核实到会议目录的情况。

## 对静态 GIN 的判断

现有论文能支持继续比较适合脉冲的训练方法。最值得检验的现象是**同一项改动能否让脉冲比普通模型多获益**。例如把“训练时扰动初始膜电位”与“普通网络相同位置加入匹配扰动”一起考察，再检查是否只有多步推理才获益。只要缺少普通版的对应改动，就只能说脉冲版提高了。这里是文献启发，未据此改动项目实验或判据。

## 范围与核对深度

用数据集名和模型名组合检索论文及后续工作，关键词包括 SNN、ANN、non-spiking、ReLU、ablation、outperform、event、video、RGB、accuracy，回到出版页、会议论文集和作者稿查表。纳入同一论文报告过非脉冲对照、至少在一个明确条件下有数值优势或能检验此前优势的研究。保留反例、不同监督目标、不同模型规模和非独立选择的限制。同一论文多行会共用模型或数据，不能做简单投票或均值合并。

[对照记录](../../results/spiking-evidence/README.md)包括 17 篇期刊或主会论文（含 1 篇后续反例）、1 篇工作坊、2 篇另列会议目录或录用稿，共 113 条选定对照。核对到方法和有关原表的范围按篇列明。用于[对应原始版本](event-and-original.md)的数据论文和非脉冲最高值来源另算。定向调研无法证明穷尽所有论文，也无法由发表的最佳值推断显著性或真实部署优势。
