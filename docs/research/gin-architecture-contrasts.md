# 领先是否只发生在 GIN 上

2026-12-26 UTC。回答[04j](../../tasks/04j-codex-gin-dose.md)的跨架构问题。本页只比较每项工作内部的对照。除明确标为误差的例子外，差值均按“脉冲准确率减普通准确率”计算，单位为百分点。正数仅表示报告的均值更高。不同任务、划分和训练预算不合并做胜率或显著性检验。

**结论有两层。** GCN 和卷积网络上都见过脉冲版领先的条件。要进一步判断 GIN 获益是否比 GCN 大，必须在同一批图上比较两组增量。仅凭某种骨架出现一次领先、某个小差值显著或另一个不显著，都不能回答后一个问题。

## 本项目已有结果

| 原记录 | 骨架、步数 | 普通 % | 脉冲 % | 差值 |
|---|---|---:|---:|---:|
| [04e 等额搜索，CIFAR10-SP](../../results/gin-verify/summary.md) | GIN，8 | 58.813 | 62.115 | +3.302 |
| [同一轮](../../results/gin-verify/summary.md) | GIN+，8 | 68.768 | 66.098 | −2.670 |
| [04 早期对照，CIFAR10-SP](../../results/direct/summary.md) | GCN，8 | 54.170 | 57.030 | +2.860 |
| [同上](../../results/direct/summary.md) | GCN，4 | 54.170 | 54.285 | +0.115 |
| [同上](../../results/direct/summary.md) | GCN+，4 | 68.870 | 66.720 | −2.150 |
| [同上](../../results/direct/summary.md) | MoNet，4 | 55.280 | 51.650 | −3.630 |
| [04 早期对照，MNIST-SP](../../results/direct/summary.md) | GCN，8 | 91.210 | 90.700 | −0.510 |

全部取已完成的测试汇总，未重新评测。04e 使用标准档 6 个、强档 5 个训练编号。早期 04 的标准 GCN 教师用末轮，脉冲版取首次最佳验证轮，且八步只有 2 个脉冲编号，普通版有 4 个。即使仅抽双方共有的 41、95 并按相同选轮规则复算，[CIFAR10-SP 上八步 GCN 验证仍为 +2.990，限制到前 100 轮为 +2.110](../GIN-RELAY-AUDIT.md)，但搜索预算仍不齐。因此不能从本表拿 +3.302 减 +2.860 作为结构交互。缺少八步的 MoNet 和 GCN+ 也不能按零处理。

## 外部工作中的可比与不可比之处

### 图卷积与图注意力

- [DAS-GNN，表 1，第 7 页](https://openreview.net/pdf/ec9f485ce6786be42317ee40b70fd0f711a6687f.pdf#page=7)。核对公开匿名稿的原表文本，取普通版与常规 LIF 两行。IMDB-BINARY 上 GCN 从 56.80% 到 68.40%，GIN 从 73.30% 到 74.30%，GAT 从 54.80% 到 50.00%。这一例中最大的增量在 GCN。五个数据集里常规 LIF 的 GCN 有 2 个正差，GIN 有 1 个，GAT 为 0。作者另提的自适应方法不计入常规脉冲。详见[旧文献核对](gin-regularization.md)。这份匿名稿不能用作已发表会议的证明。
- [Zhu 等，IJCAI 2022](https://www.ijcai.org/proceedings/2022/338)，核对[方法及表 2](https://www.ijcai.org/proceedings/2022/0338.pdf#page=5)。在 CiteSeer 节点分类中，两个划分下 SpikingGCN 对 GCN 分别高 2.70 和 4.06 点。该方法改变了特征传播和脉冲编码，表中还汇集已有文献的结果。它没有在完全同构的 GCN 上只替换 ReLU。
- [SGNNBench v2，表 1 和附录数据划分](https://arxiv.org/pdf/2509.21342v2#page=6)。核对原表与划分说明。同名的 SpikingGCN 在该文 CiteSeer 上为 63.20%，GCN 为 73.14%，方向相反。两文基线和实验协议不能视为相同。以[作者标明的版本](https://arxiv.org/abs/2509.21342v2)为准，不据此判定某篇结果错误。

### 静态图像上的卷积网络

最贴近普通像素分类的对照是 Yang 等的 KvLIF。核对了 [NeurIPS 2026 官方目录中的题名](https://neurips.cc/Downloads/2026#:~:text=Neuronal%20Self-Adaptation%20Enhances%20Capacity)、[版本信息](https://arxiv.org/abs/2603.20687)和[作者 v2 第 15 页表 5 及正文](https://arxiv.org/pdf/2603.20687#page=15)。均为 ResNet-18，ReLU 为一步，后三列取同表的六步结果，单位为准确率百分数。

| 静态数据 | ReLU | 常规 LIF 软重置 | 常规 LIF 硬重置 | 自适应 KvLIF |
|---|---:|---:|---:|---:|
| CIFAR-10 | 95.71 | 94.09 | 94.70 | 95.55 |
| CIFAR-100 | 78.31 | 77.05 | 77.17 | 79.30 |

两个数据集上，常规 LIF 的两种重置都低于 ReLU。改进的 KvLIF 在 CIFAR-100 高出 0.99 点，换成表中四步时只有 77.76%，低于 ReLU。表内未给出这些差值的配对区间。不能据此判断差异是否稳定，也不能把带泄漏和自适应的六步模型视为本项目的八步 IF。

- 在静态 CIFAR-10 上，[Burst Spiking Neural Networks，§IV-B、表 III、表 VIII](https://arxiv.org/pdf/2607.11914#page=8)使用 Modified PLIF-Net，普通版 95.84%，常规六步 LIF 95.04%，改进四步 BuSNN 96.25%。核对方法、表格及[作者版本说明](https://arxiv.org/abs/2607.11914)。改进方法同时用簇发和动态权重约束。+0.41 点不能单归于脉冲，也看不出超过训练波动。这里按预印本引用。
- 另一个静态例子是 [Eng 2025，表 8 和图 11 后的作者说明](https://www.mdpi.com/2673-4117/6/11/304)。核对网络、训练和该表对应正文。VGG7 在 CIFAR-10 上普通版基线 83.60%，直接输入、四步的 IF 和 LIF 最高各 74.50%。取最大值的汇总与本项目多编号均值口径不同。

### 静态图像上的联邦训练

Venkatesha 等用同一 VGG9 和平均池化比较普通版与脉冲版。核对[作者公开稿实验设置、表 I 与图 6](https://arxiv.org/html/2106.06579v1#S4.T1)。CIFAR-10 为静态 RGB 图像。在独立同分布划分、100 轮、重复 3 次取均值的条件下，只有一个客户端时，普通版 87.27%、脉冲版 77.54%。改用 100 个客户端且每轮抽 10 个时，两者分别降到 50.84%、67.54%。这里胜负反转伴随普通版下降更多。两侧学习率等训练设置不同，客户端增多也改变每个客户端可用的样本和每轮实际参与的样本。这个例子不能外推到集中训练的普通 CNN。

### 事件相机上的卷积网络

Vicente-Sola 等在 [Neurocomputing 611，128657](https://doi.org/10.1016/j.neucom.2024.128657) 中把 IBM DVS Gesture 事件按时间窗累积成帧，再将多个手势组成 DVS-Gesture-Chain。目标类别取决于手势的顺序。核对[任务构造 §3.1](https://strathprints.strath.ac.uk/90743/7/Vicente-Sola-etal-Neurocomputing-2024-Spiking-Neural-Networks-for-event-based-action-recognition.pdf#page=3)和[期刊版 §3.2、表 2、表 3 和 §4.2](https://strathprints.strath.ac.uk/90743/7/Vicente-Sola-etal-Neurocomputing-2024-Spiking-Neural-Networks-for-event-based-action-recognition.pdf#page=5)。在同一卷积残差骨架上，普通版用 ReLU，脉冲版用 LIF。下列两行均采用逐时刻归一化 BNTT，动作类别数和序列长度不变，单个手势所占的时长范围不同。每组报告 3 次均值。

| DVS-GC 任务 | 普通 % | 脉冲 % | 差值 |
|---|---:|---:|---:|
| 96-p，手势长度较可预测 | 99.52 | 96.32 | −3.20 |
| 96-u，手势长度变化大 | 74.66 | 91.16 | +16.50 |

同一骨架上，手势时长是否可预测也能影响胜负。这里输入本身带事件时序。CIFAR10-SP 的每一步都输入同一张静态图，不能用这个差值证明静态任务中的时序收益。

另一个任务是深度估计。[StereoSpike，§4.3 表 4](https://arxiv.org/pdf/2109.13751v3#page=8)在事件相机室内飞行序列上，脉冲版与 LeakyReLU 加 BN 版训练误差分别 8.7 和 8.2 厘米，测试误差分别 16.5 和 26.0 厘米，越低越好。核对表和作者讨论，BN、偏置和上采样也有变化，不据此推断静态分类有同样机制。

## 这次如何回答

[04j 方案](../../tasks/04j-codex-gin-dose.md)在同一批 CIFAR10-SP 留出图上，预先规定两个交互量，分别对固定配方和双方都调分支 dropout 的结果作比较。正值表示这组配方下 GIN 获益更多。层宽、读出、激活数、早停及历史配方选择仍然不同，交互只作描述。即使 GIN 的点估计更高，也不说明把某个聚合器换成求和就能获得同样增益。当前没有本项目的像素 CNN 同预算训练结果。

本页只复核所列论文的相应部分及原表，未重新通读每篇全文，也没有重新训练其中任何模型。没有把文献中的脉冲神经元、时间步和本项目八步 IF 当成一个处理。
