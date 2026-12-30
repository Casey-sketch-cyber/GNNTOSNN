# 脉冲 GCN 在哪些任务上超过了普通 GCN

核对日期为 2026-12-30 UTC。**有直接对照，且有几例来自静态图。可迁移到本项目的证据有限。** 就本次查到的原表，最接近本项目的八步、四层超像素图实验在手写数字上领先，在彩色图上落后。两种结果出自同一篇论文。只看“GCN”这个名字会漏掉网络配置、输入编码和任务的差别。

## 最接近本项目的证据

[Xu 等 2024 年作者稿，表 3、4](https://arxiv.org/pdf/2407.20508#page=21)给两边列出四层、每层 146 通道和 MLP 读出。扩展实验表列批量 128、初始学习率 0.001，脉冲侧为 8 步、阈值 0.25、漏电系数 1。原图来自普通静态图像，每个超像素连 8 个近邻。彩色图的训练、验证、测试各有 45,000、5,000、10,000 张。另两项是合成图上的节点任务。下表为[原稿表 6](https://arxiv.org/pdf/2407.20508#page=24)的均值，差为脉冲减普通，正值表示脉冲更高。

|数据和任务|普通 GCN 准确率|GC-SNN 准确率|差（百分点）|同一表里更高的非脉冲模型示例|
|---|---:|---:|---:|---|
|MNIST 超像素，整图分类|90.12%|92.76%|+2.64|GIN 96.49%|
|CIFAR10 超像素，整图分类|54.14%|51.75%|−2.39|GAT 64.22%|
|SBM-CLUSTER，节点分类|47.83%|53.06%|+5.23|GIN 58.38%|
|SBM-PATTERN，节点分类|85.50%|85.43%|−0.07|GIN 85.59%|

从这里能确认两件事。普通静态数据也能出现脉冲 GCN 的均值优势。即便它超过对应的 GCN，同一任务中还可能有表现更好的非脉冲模型。表中列出的是作者报告值，未拿到逐次结果来重新做配对检验。

- **对照的来源有不确定性。** 论文正文称复现了 GCN，表 6 的普通行没有清晰的复现星号。其中两项图分类分数与 [Dwivedi 等，JMLR，表 7](https://jmlr.org/papers/volume24/22-0567/22-0567.pdf#page=30)中 GCN 的四次均值和标准差在舍入后相同。该基准另列 vanilla GCN，两个数据集分别为 90.705% 与 55.710%，也未改变这两次均值比较的方向。无法据此断言复用了哪一组权重或随机种子。
- **不要套用另一节的超参数。** 表 4 明列扩展实验 8 步，而相邻正文还谈到 0.01 和基础实验 15 步、GC-SNN 的 dropout 为 0.1。不能把这几条拼成超像素实验的确定配置，尤其无法从该文得到同一 GCN 下零档与非零档屏蔽的净差。
- **版本有别。** [Xu 等 IJCAI 2021 会议信息](https://ijcai.org/proceedings/2021/441)及[对应作者稿表 1](https://arxiv.org/pdf/2107.06865#page=5)只给出这里关心的三项引文图比较，GC-SNN 均低于作者复现的 GCN。上面的超像素数字来自[后续扩展作者稿](https://arxiv.org/abs/2407.20508)，未核实该扩展稿的正式出版版本。
- **另一组有重叠的证据。** [Yin 等，ASPAI 2023 作者稿表 4](https://arxiv.org/pdf/2403.17040#page=5)报告 MNIST 超像素 90.120% → 92.318%，SBM-CLUSTER 47.828% → 50.181%，但 TSP 的 F1 从 0.643 降至 0.568。表中 GCN 标注引用第 9 篇参考文献。该工作与 Xu 等有共同作者，普通模型数值也重合，不计作两次独立的同配置复现。

## 正式论文里还有哪些正例和反例

以下为静态图上的节点分类，不能和图像分类横向排名。SpikingGCN 指 Zhu 等提出的方法，GC-SNN 指 Xu 等的方法。不同论文中相似的名称并不保证传播方式与神经元相同。

|出处和设置|数据|普通 GCN|脉冲模型|差（百分点）|
|---|---|---:|---:|---:|
|[IJCAI 2022，表 2，划分 I](https://www.ijcai.org/proceedings/2022/0338.pdf#page=5)|CiteSeer|69.80%|SpikingGCN 72.50%|+2.70|
|同表，划分 II|CiteSeer|73.50%|SpikingGCN 77.56%|+4.06|
|同表，划分 II|PubMed|87.40%|SpikingGCN 89.33%|+1.93|
|[ICLR 2024，表 4](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=20)|Cora|86.10%|SpikingGCN 87.70%|+1.60|
|同表|CiteSeer|75.90%|SpikingGCN 77.70%|+1.80|
|同表|PubMed|88.20%|SpikingGCN 87.50%|−0.70|
|[ICLR 2024，表 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=8)|Amazon Computers|86.50%|GC-SNN 88.20%|+1.70|
|[SGNNBench v2，表 1](https://arxiv.org/pdf/2509.21342v2#page=6)|CiteSeer|73.14%|SpikingGCN 63.20%|−9.94|
|同表|CiteSeer|73.14%|GC-SNN 67.20%|−5.94|

**为什么不能只引用最好的一行。** [Zhu 等，IJCAI 2022，§3.1 与表 2](https://www.ijcai.org/proceedings/2022/0338.pdf#page=4)的划分 I 每类训练 20 个节点，另有验证 500 和测试 1,000 个节点。划分 II 先按 8 比 2 切分，再用训练部分的 20% 验证。表中混合了文献与自跑结果。标准 SpikingGCN 在划分 I 的四项中只在 CiteSeer 胜 GCN，在划分 II 四项都胜。划分 II 的 77.80% 属于另一个负脉冲变体 SpikingGCN-N。

**调过基线也出现过领先。** [Li 等，ICLR 2024，实验与附录](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=18)说明对各基线调了参，引文图用公开完整划分，商品和合著图用分层随机 1∶1∶8。上表摘取的是该文重做的基线，论文提出的新模型叫 SpikeGCL。CiteSeer 同表中 GAT 为 78.5%，DGI 为 78.9%，均高于 SpikingGCN。该文与 2022 年论文有共同作者。

**另一套训练与划分下有明显反例。** [SGNNBench](https://arxiv.org/abs/2509.21342)标明被 [NeurIPS 2026 接收](https://neurips.cc/Downloads/2026#:~:text=SGNNBench)，此处数字按作者稿 v2。表 1、2 的 15 项静态节点任务里，逐列将 SpikingGCN 与 GCN 对照，前者全部较低。范围只限这两张表和这个模型。[附录表 9](https://arxiv.org/pdf/2509.21342v2#page=17)另有 ogbn-products，63.74±0.21% 对 63.73±0.23%，均值只差 0.01 点。[附录 A.1–A.3、表 8](https://arxiv.org/pdf/2509.21342v2#page=15)说明引文图按半监督方法划分，普通 GCN 加了归一化、dropout 与跳连，SGNN 的搜索范围包含 0%、20%、40%、60% dropout。GC-SNN 是非官方实现，多数模型默认 LIF。两版对照变化太多，不能把结果反转归给某一个改动。两篇工作也有作者重叠。

**换任务时应换指标。** [Buschmann 等，IEEE HPEC 2025 会议摘要](https://ieee-hpec.org/2025-hpec-online-proceedings-monday-0915/#:~:text=Enhanced%20GC-SNN)及[机构记录](https://researchwith.njit.edu/en/publications/neuro-inspired-enhancing-spiking-graph-convolutional-networks/)报告引文图上的链接预测。Enhanced GC-SNN 在 PubMed 上 ROC-AUC 为 0.937，GCN 为 0.917，在 Cora 和 CiteSeer 则落后。这项是 LIF、时空归一化与脉冲解码的组合，不能把 AUC 差写成分类准确率。

## 能把收益归于什么

1. [Zhu 等方法部分](https://www.ijcai.org/proceedings/2022/0338.pdf#page=2)把近似 SGC 的图传播与后续分类拆开，再做伯努利编码和 LIF 累积。[作者稿附录 C.1](https://arxiv.org/pdf/2205.02767#page=9)提出重要特征更常发放、参数减少可能降低过拟合，并分析时间步。模型、输入随机性、参数量一起变化。这些解释无法证明只换一个激活就会赢。我们的 IF 在评估时确定性发放，分支 dropout 是训练时另加的随机掩码。
2. [Xu 等扩展稿 §4.3–4.5，图 4 至 6](https://arxiv.org/pdf/2407.20508#page=24)在引文图比较了有无时空特征归一化（STFN）、残差与不同深度。证据支持其特定设置下归一化能改善收敛、深层性能衰退可能减轻。没有在超像素图上用同一组消融把表 6 的增益分解，也未验证本项目的输出除以 100。
3. [本项目 04m](../../tasks/04m-gcn-spike-scale.md)先区分三个问题。缩放本身看零档 IF 的前后差。是否需要 dropout 看同一缩放下 0%、10%、20% 的配对差。能否超越普通 GCN 要与原入选的普通版和三种调整比较。由同一个模型的分数全部除以正数，一般不会改变预测类别，但训练时会改变交叉熵以及梯度。即使配方赢，也要进一步排查是否靠静态离散化就够了。

## 核对范围

查阅了上述论文的公开全文中方法、对照表和相关附录。IJCAI 2021 的表按作者稿对照，ASPAI 2023 按会议格式作者稿，HPEC 2025 只核到会议和机构摘要。JMLR 只核对基准表与数据说明。列入要求是同一研究表内或摘要内有明确的普通 GCN 和基于图卷积的脉冲模型，引用旧成绩处单独注明。只比其他 SNN、只报告能耗、用不同骨架的模型打败 GCN 均不足以回答这里的问题。以上是定向检索到的例子，未做全库穷尽检索或跨文献显著性检验。
