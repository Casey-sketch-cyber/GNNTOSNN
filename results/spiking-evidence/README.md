# 脉冲和非脉冲网络的论文内对照

[读结论](../../docs/research/when-spikes-win.md) · [事件版和普通原版的最高值](../../docs/research/event-and-original.md) · [逐项数值](within-paper.json)

[哪些成绩已被更强的非脉冲方法超过](../../docs/research/strongest-nonspiking.md) · [从 GIN 的实际读出反推选题](../../docs/research/gin-and-task.md) · [合成图读出核对](check_readout.py)

核对截止 2026-12-26。收录 20 篇的 113 条比较，包括反例。前 17 篇为期刊或主会论文，含一篇复查胜负的反例。第 18 篇为工作坊，末两篇单列录用信息和作者稿。按问题选表，不能据正负行数估算胜率。有的基线为原表引用的其他论文结果，具体限制见每篇说明。

除注明外均为准确率，单位为 %。**增益**为脉冲减普通的百分点。深度误差越小越好，增益按普通减脉冲计算，单位为厘米。显示精度统一为两位小数，计算采用原表显示值。正数只代表数值更好。

标题链接指向题录或出版社，表号链接指向实际核对的 PDF 页。作者稿与出版版分页可能不同。逐项核对实验、相关段落和表格，未复跑论文模型。

| 分组 | 论文 |
|---|---|
| 事件视觉 | [01 压成一帧会丢掉什么](#01-压成一帧会丢掉什么)、[02 手势的时长能否预测](#02-手势的时长能否预测)、[03 从流式网络转换](#03-从流式网络转换)、[04 双目事件估深](#04-双目事件估深) |
| 静态三维和二维 | [05 扰动初始膜电位](#05-扰动初始膜电位)、[06 每步看不同的点](#06-每步看不同的点)、[07 静态图片与簇发](#07-静态图片与簇发)、[08 分散训练的客户端规模](#08-分散训练的客户端规模) |
| 图 | [09 GCN 与超像素图](#09-gcn-与超像素图)、[10 图对比学习的对手选择](#10-图对比学习的对手选择)、[11 图的几何表示](#11-图的几何表示)、[12 脑图与混合读出](#12-脑图与混合读出) |
| 音频与时序 | [13 呼吸音和客户端差异](#13-呼吸音和客户端差异)、[14 听觉脉冲与连续音频](#14-听觉脉冲与连续音频)、[15 语音命令的不同对照](#15-语音命令的不同对照)、[16 单变量时序与测试峰值](#16-单变量时序与测试峰值) |
| 后续反例 | [17 时序卷积再比较](#17-时序卷积再比较) |
| 工作坊 | [18 同一批口型事件](#18-同一批口型事件) |
| 另列的会议稿 | [19 神经元自适应](#19-神经元自适应)、[20 统一图评测中的反转](#20-统一图评测中的反转) |

## 01 压成一帧会丢掉什么

[Rethinking the performance comparison between SNNs and ANNs](https://doi.org/10.1016/j.neunet.2019.09.005) · Deng 等 · Neural Networks 2020

直接训练 LIF。事件数据分别与压成单幅强度图、压成二值图和使用 3D 卷积的非脉冲网络比。原图另外与加入输入编码的脉冲模型比。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| CIFAR10-DVS，强度图对事件序列 | 强度图 CNN | 51.10 | LIF CNN | 60.30 | +9.20 | 输入不同 | [表 5](https://web.ece.ucsb.edu/~lip/publications/SNN-vs-ANN-NeuralNetworks2020.pdf#page=9) |
| CIFAR10-DVS，二值图对事件序列 | 二值图 CNN | 17.60 | LIF CNN | 60.30 | +42.70 | 输入不同 | [表 5](https://web.ece.ucsb.edu/~lip/publications/SNN-vs-ANN-NeuralNetworks2020.pdf#page=9) |
| CIFAR10-DVS，保留时间的卷积 | 时序 3D CNN | 53.70 | LIF CNN | 60.30 | +6.60 | 不同时间算子 | [表 8](https://web.ece.ucsb.edu/~lip/publications/SNN-vs-ANN-NeuralNetworks2020.pdf#page=12) |
| CIFAR-10，原始静态 RGB 图像 | 原图 CNN | 78.16 | LIF CNN 加输入编码层 | 74.23 | -3.93 | 输入编码不同 | [表 4](https://web.ece.ucsb.edu/~lip/publications/SNN-vs-ANN-NeuralNetworks2020.pdf#page=8) |
| N-MNIST，强度图对事件序列 | 强度图 CNN | 98.63 | LIF CNN | 99.42 | +0.79 | 输入不同 | [表 5](https://web.ece.ucsb.edu/~lip/publications/SNN-vs-ANN-NeuralNetworks2020.pdf#page=9) |
| N-MNIST，二值图对事件序列 | 二值图 CNN | 99.08 | LIF CNN | 99.42 | +0.34 | 输入不同 | [表 5](https://web.ece.ucsb.edu/~lip/publications/SNN-vs-ANN-NeuralNetworks2020.pdf#page=9) |
| N-MNIST，保留时间的卷积 | 时序 3D CNN | 99.47 | LIF CNN | 99.42 | -0.05 | 不同时间算子 | [表 7](https://web.ece.ucsb.edu/~lip/publications/SNN-vs-ANN-NeuralNetworks2020.pdf#page=12) |
| MNIST，原始静态灰度图 | 原图 CNN | 99.31 | LIF CNN 加概率采样 | 99.22 | -0.09 | 输入编码不同 | [表 4](https://web.ece.ucsb.edu/~lip/publications/SNN-vs-ANN-NeuralNetworks2020.pdf#page=8) |

瞬时信息在累加时会损失。时间卷积能改变胜负。输入编码、步数、训练预算等也变了，不能把全部差异归给神经元。

核对范围为数据、方法、表 1 至 5、7、8 及相邻解释。

## 02 手势的时长能否预测

[Spiking Neural Networks for event-based action recognition: A new task to understand their advantage](https://doi.org/10.1016/j.neucom.2024.128657) · Vicente-Sola 等 · Neurocomputing 2025（2024 在线）

同一残差卷积结构，均用按时间步分别归一化的 BNTT。单手势或将手势按顺序组成序列。取三次运行均值。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| DVS-GC 96-u，单个手势的时长变化大 | ReLU + BNTT | 74.66 | LIF + BNTT | 91.16 | +16.50 | 可比骨架 | [表 3](https://strathprints.strath.ac.uk/90743/7/Vicente-Sola-etal-Neurocomputing-2024-Spiking-Neural-Networks-for-event-based-action-recognition.pdf#page=5) |
| DVS-GC 96-p，单个手势的时长较可预测 | ReLU + BNTT | 99.52 | LIF + BNTT | 96.32 | -3.20 | 可比骨架 | [表 3](https://strathprints.strath.ac.uk/90743/7/Vicente-Sola-etal-Neurocomputing-2024-Spiking-Neural-Networks-for-event-based-action-recognition.pdf#page=5) |
| DVS-GC 96-u，改用同一普通空间特征提取器加两层时序头 | LSTM | 88.80 | 递归 IF 头 | 77.80 | -11.00 | 脉冲头与普通头，参数量不同 | [表 5](https://strathprints.strath.ac.uk/90743/7/Vicente-Sola-etal-Neurocomputing-2024-Spiking-Neural-Networks-for-event-based-action-recognition.pdf#page=6) |
| DVS Gesture，单手势，从头训练 | ReLU + BNTT | 96.95 | LIF + BNTT | 89.82 | -7.13 | 可比骨架 | [表 1](https://strathprints.strath.ac.uk/90743/7/Vicente-Sola-etal-Neurocomputing-2024-Spiking-Neural-Networks-for-event-based-action-recognition.pdf#page=4) |

手势切换时机难预测时，跨窗口保留膜电位可能帮助识别顺序。普通网络增加时序记忆也可能受益，换时序头时较大的 LSTM 胜出。

核对范围为 §3、§4、表 1 至 3 和表 5。

## 03 从流式网络转换

[Efficient Processing of Spatio-Temporal Data Streams With Spiking Neural Networks](https://doi.org/10.3389/fnins.2020.00439) · Kugele 等 · Frontiers in Neuroscience 2020

先训练逐窗处理事件的非脉冲模型再转换，报告 10 次平均。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| N-CARS，道路事件，车辆或背景 | 流式 ANN | 94.00 | 转换 SNN | 94.07 | +0.07 | 同源转换 | [表 1](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00439/pdf#page=9) |
| N-MNIST，数字重录 | 流式 ANN | 99.56 | 转换 SNN | 99.54 | -0.02 | 同源转换 | [表 2](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00439/pdf#page=10) |
| CIFAR10-DVS，物体重录 | 流式 ANN | 66.75 | 转换 SNN | 65.61 | -1.14 | 同源转换 | [表 3](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00439/pdf#page=10) |
| DVS Gesture，真实手势，10 类 | 流式 ANN | 97.16 | 转换 SNN | 96.97 | -0.19 | 同源转换 | [表 4](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00439/pdf#page=11) |
| DVS Gesture，真实手势，11 类 | 流式 ANN | 95.68 | 转换 SNN | 95.56 | -0.12 | 同源转换 | [表 4](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00439/pdf#page=11) |

作者推测短片中车辆位移较小，跨窗平均能改善信噪比。唯一正差只有 0.07 点，两边均值标准误各 0.05 点，不能据此断言稳定增益。

核对范围为 §2、实验及表 1 至 4。

## 04 双目事件估深

[StereoSpike: Depth Learning With a Spiking Neural Network](https://doi.org/10.1109/ACCESS.2022.3226484) · Rançon 等 · IEEE Access 2022

MVSEC 室内飞行 split 1 双目事件估深，三次平均。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| MVSEC，室内飞行 split 1，测试 | LeakyReLU + BN | 26.00 | StereoSpike | 16.50 | +9.50 | 平均深度误差（厘米），近似骨架，多个部件同时变化 | [表 4](https://arxiv.org/pdf/2109.13751v3#page=8) |
| MVSEC，室内飞行 split 1，训练 | LeakyReLU + BN | 8.20 | StereoSpike | 8.70 | -0.50 | 平均深度误差（厘米），仅训练误差 | [表 4](https://arxiv.org/pdf/2109.13751v3#page=8) |

脉冲版训练误差更大而测试误差更小，符合过拟合较轻的现象。上采样、偏置和归一化也变了。

核对范围为作者稿 §3.1、§4.3、表 1 和 4。

## 05 扰动初始膜电位

[Spiking PointNet: Spiking Neural Networks for Point Clouds](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8296d5800a8e68e58ad0472b393be80e-Abstract-Conference.html) · Ren 等 · NeurIPS 2023

静态三维点云。改进版一步训练、四步推理。MPP 表示训练时随机扰动初始膜电位。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| ModelNet10，静态点云，训练与推理各四步 | PointNet | 92.98 | 普通脉冲版 | 91.05 | -1.93 | 可比骨架 | [表 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/8296d5800a8e68e58ad0472b393be80e-Paper-Conference.pdf#page=9) |
| ModelNet10，一步训练、四步推理，无扰动 | PointNet | 92.98 | 改进版无 MPP | 92.32 | -0.66 | 可比骨架 | [表 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/8296d5800a8e68e58ad0472b393be80e-Paper-Conference.pdf#page=9) |
| ModelNet10，一步训练、四步推理，扰动初始膜电位 | PointNet | 92.98 | 改进版有 MPP | 93.31 | +0.33 | 可比骨架 | [表 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/8296d5800a8e68e58ad0472b393be80e-Paper-Conference.pdf#page=9) |
| ModelNet40，静态点云，训练与推理各四步 | PointNet | 89.20 | 普通脉冲版 | 86.70 | -2.50 | 可比骨架 | [表 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/8296d5800a8e68e58ad0472b393be80e-Paper-Conference.pdf#page=9) |
| ModelNet40，一步训练、四步推理，无扰动 | PointNet | 89.20 | 改进版无 MPP | 87.13 | -2.07 | 可比骨架 | [表 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/8296d5800a8e68e58ad0472b393be80e-Paper-Conference.pdf#page=9) |
| ModelNet40，一步训练、四步推理，扰动初始膜电位 | PointNet | 89.20 | 改进版有 MPP | 88.61 | -0.59 | 可比骨架 | [表 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/8296d5800a8e68e58ad0472b393be80e-Paper-Conference.pdf#page=9) |

同在改进版内，去掉 MPP 可检验训练扰动的贡献。作者提出多步预测类似集成，缺少给普通版等量噪声的对应消融。

核对范围为 §3.5、§4.1、表 1 至 5 和会议记录。

## 06 每步看不同的点

[Spiking Point Transformer for Point Cloud Classification](https://ojs.aaai.org/index.php/AAAI/article/view/35459) · Wu 等 · AAAI 2025

普通版由作者复现。固定对比同一四步 SPT，Q-SDE 每步采样 768 点。均不采用测试投票。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| ModelNet10，静态点云，总准确率 | Point Transformer | 94.28 | SPT 768 | 94.76 | +0.48 | 相应架构，采样与激活一起变 | [表 2](https://arxiv.org/pdf/2502.15811#page=6) |
| ModelNet10，静态点云，等权平均各类 | Point Transformer | 94.01 | SPT 768 | 93.69 | -0.32 | 平均每类准确率（%），相应架构，采样与激活一起变 | [表 2](https://arxiv.org/pdf/2502.15811#page=6) |
| ModelNet40，静态点云，总准确率 | Point Transformer | 91.73 | SPT 768 | 91.22 | -0.51 | 相应架构，采样与激活一起变 | [表 2](https://arxiv.org/pdf/2502.15811#page=6) |
| ScanObjectNN，实物扫描点云，总准确率 | Point Transformer | 81.32 | SPT 768 | 78.03 | -3.29 | 相应架构，采样与激活一起变 | [表 2](https://arxiv.org/pdf/2502.15811#page=6) |

队列采样改变每步看到的点，HD-IF 改变激活。ModelNet10 总准确率升高，但平均每类准确率下降，不能只取有利的指标。

核对范围为会议题录、作者稿方法及表 1 至 4、6。

## 07 静态图片与簇发

[Burst Spiking Neural Networks](https://ieeexplore.ieee.org/abstract/document/11783191) · J. Zhang 等 · IEEE TPAMI 2026（在线）

静态图像。取未扰动的全精度非脉冲基线。簇发版每步可输出多个脉冲，另带动态权重约束。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| CIFAR-10，Modified PLIF-Net，常规六步 | ReLU | 95.84 | LIF | 95.04 | -0.80 | 可比骨架 | [表 III](https://arxiv.org/pdf/2607.11914#page=8) |
| CIFAR-10，Modified PLIF-Net，簇发四步 | ReLU | 95.84 | BuSNN | 96.25 | +0.41 | 可比骨架 | [表 III](https://arxiv.org/pdf/2607.11914#page=8) |
| CIFAR-10，VGG11，干净图像 | ANN | 95.92 | BuSNN | 96.10 | +0.18 | 可比骨架 | [表 V，Clean](https://arxiv.org/pdf/2607.11914#page=9) |
| CIFAR-100，VGG11，干净图像 | ANN | 70.44 | BuSNN | 71.23 | +0.79 | 可比骨架 | [表 V，Clean](https://arxiv.org/pdf/2607.11914#page=9) |
| ImageNet，18 层，原始标签 | ResNet-18 | 69.76 | SEW ResNet-18 + BuSNN | 69.92 | +0.16 | 对应变体，普通版引用他文 | [表 IV](https://arxiv.org/pdf/2607.11914#page=8) |
| ImageNet，34 层，原始标签 | ResNet-34 | 73.31 | SEW ResNet-34 + BuSNN | 72.40 | -0.91 | 对应变体，普通版引用他文 | [表 IV](https://arxiv.org/pdf/2607.11914#page=8) |
| ImageNet，50 层，原始标签 | ResNet-50 | 76.13 | SEW ResNet-50 + BuSNN | 72.70 | -3.43 | 对应变体，普通版引用他文 | [表 IV](https://arxiv.org/pdf/2607.11914#page=8) |

同一改进版内改二值为簇发有所提升。大部分对照还涉及步数、训练或骨架差异。不能把整项差值归给普通二值 LIF。

核对范围为 IEEE Early Access 记录与作者稿 §IV、表 III 至 V、VIII、IX。数字按作者公开稿。

## 08 分散训练的客户端规模

[Federated Learning With Spiking Neural Networks](https://doi.org/10.1109/TSP.2021.3121632) · Venkatesha 等 · IEEE Transactions on Signal Processing 2021

静态图像联邦训练，同为 VGG9 和平均池化。100 轮末验证准确率。固定独立同分布条件。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| CIFAR-10，1 个客户端全部参与 | VGG9 | 87.27 | 脉冲 VGG9 | 77.54 | -9.73 | 验证准确率（%），近似骨架，优化设置不同 | [表 I，IID](https://arxiv.org/pdf/2106.06579v1#page=7) |
| CIFAR-10，100 个客户端每轮抽 10 个 | VGG9 | 50.84 | 脉冲 VGG9 | 67.54 | +16.70 | 验证准确率（%），近似骨架，优化设置不同 | [表 I，IID](https://arxiv.org/pdf/2106.06579v1#page=7) |
| CIFAR-100，1 个客户端全部参与 | VGG9 | 59.98 | 脉冲 VGG9 | 46.84 | -13.14 | 验证准确率（%），近似骨架，优化设置不同 | [表 I，IID](https://arxiv.org/pdf/2106.06579v1#page=7) |
| CIFAR-100，100 个客户端每轮抽 10 个 | VGG9 | 12.29 | 脉冲 VGG9 | 42.79 | +30.50 | 验证准确率（%），近似骨架，优化设置不同 | [表 I，IID](https://arxiv.org/pdf/2106.06579v1#page=7) |

客户数增大时每人样本更少，ANN 退化更多。时间展开平滑更新是作者推测。学习率和动量等不等，不能直接推广到集中训练。

核对范围为 IEEE 题录、作者稿实验设置、表 I、图 6 及结论。

## 09 GCN 与超像素图

[Spiking Graph Convolutional Networks](https://www.ijcai.org/proceedings/2022/338) · Zhu 等 · IJCAI 2022

节点分类。Split I 每类 20 个训练节点，Split II 先按 8∶2 划分再从训练部分留出验证样本。表内含已有文献数据，取无负脉冲的基本版。超像素分类是带可训练编码器的扩展版，普通方法从其他文献引入。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| Cora，节点分类，Split I | GCN | 81.00 | SpikingGCN | 80.70 | -0.30 | 同表不同方法 | [表 2](https://www.ijcai.org/proceedings/2022/0338.pdf#page=5) |
| Cora，节点分类，Split II | GCN | 87.80 | SpikingGCN | 88.70 | +0.90 | 同表不同方法 | [表 2](https://www.ijcai.org/proceedings/2022/0338.pdf#page=5) |
| ACM，节点分类，Split I | GCN | 90.00 | SpikingGCN | 89.50 | -0.50 | 同表不同方法 | [表 2](https://www.ijcai.org/proceedings/2022/0338.pdf#page=5) |
| ACM，节点分类，Split II | GCN | 94.20 | SpikingGCN | 94.36 | +0.16 | 同表不同方法 | [表 2](https://www.ijcai.org/proceedings/2022/0338.pdf#page=5) |
| CiteSeer，节点分类，Split I | GCN | 69.80 | SpikingGCN | 72.50 | +2.70 | 同表不同方法 | [表 2](https://www.ijcai.org/proceedings/2022/0338.pdf#page=5) |
| CiteSeer，节点分类，Split II | GCN | 73.50 | SpikingGCN | 77.56 | +4.06 | 同表不同方法 | [表 2](https://www.ijcai.org/proceedings/2022/0338.pdf#page=5) |
| PubMed，节点分类，Split I | GCN | 78.40 | SpikingGCN | 77.60 | -0.80 | 同表不同方法 | [表 2](https://www.ijcai.org/proceedings/2022/0338.pdf#page=5) |
| PubMed，节点分类，Split II | GCN | 87.40 | SpikingGCN | 89.33 | +1.93 | 同表不同方法 | [表 2](https://www.ijcai.org/proceedings/2022/0338.pdf#page=5) |
| MNIST 超像素图，静态视觉图，20 步 | MoNet | 91.11 | SpikingGCN | 94.50 | +3.39 | 跨论文对照，结构不同 | [表 6](https://www.ijcai.org/proceedings/2022/0338.pdf#page=6) |
| MNIST 超像素图，静态视觉图，20 步 | SplineCNN | 95.22 | SpikingGCN | 94.50 | -0.72 | 跨论文对照，结构不同 | [表 6](https://www.ijcai.org/proceedings/2022/0338.pdf#page=6) |

节点分类先聚合再做伯努利编码，超像素实验另用可训练编码。传播、编码和分类都有差异，胜过部分基线不能说明仅替换神经元有效。

核对范围为方法、§3.1、§3.3、表 2、5、6 和表注。

## 10 图对比学习的对手选择

[A Graph is Worth 1-bit Spikes: When Graph Contrastive Learning Meets Spiking Neural Networks](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf) · Li 等 · ICLR 2024

SpikeGCL 取 GCN 编码器，用一位脉冲表征和对比学习。第一组直接与普通 GCN 比，第二组与同表同属自监督的 BGRL 比。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| Computers，节点分类，监督方式不同 | GCN | 86.50 | SpikeGCL | 88.90 | +2.40 | 同表不同方法 | [表 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=8) |
| Computers，节点分类，同为自监督 | BGRL | 90.30 | SpikeGCL | 88.90 | -1.40 | 同表不同方法 | [表 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=8) |
| Photo，节点分类，监督方式不同 | GCN | 92.40 | SpikeGCL | 93.00 | +0.60 | 同表不同方法 | [表 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=8) |
| Photo，节点分类，同为自监督 | BGRL | 93.20 | SpikeGCL | 93.00 | -0.20 | 同表不同方法 | [表 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=8) |
| CS，节点分类，监督方式不同 | GCN | 92.50 | SpikeGCL | 92.80 | +0.30 | 同表不同方法 | [表 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=8) |
| CS，节点分类，同为自监督 | BGRL | 93.30 | SpikeGCL | 92.80 | -0.50 | 同表不同方法 | [表 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=8) |
| Physics，节点分类，监督方式不同 | GCN | 95.70 | SpikeGCL | 95.20 | -0.50 | 同表不同方法 | [表 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=8) |
| Physics，节点分类，同为自监督 | BGRL | 95.70 | SpikeGCL | 95.20 | -0.50 | 同表不同方法 | [表 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=8) |
| ogbn-arxiv，节点分类，监督方式不同 | GCN | 70.40 | SpikeGCL | 70.90 | +0.50 | 同表不同方法 | [表 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=8) |
| ogbn-arxiv，节点分类，同为自监督 | BGRL | 71.60 | SpikeGCL | 70.90 | -0.70 | 同表不同方法 | [表 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=8) |
| ogbn-mag，节点分类，监督方式不同 | GCN | 30.10 | SpikeGCL | 32.00 | +1.90 | 同表不同方法 | [表 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=8) |
| ogbn-mag，节点分类，同为自监督 | BGRL | 31.10 | SpikeGCL | 32.00 | +0.90 | 同表不同方法 | [表 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=8) |

编码、学习目标和分组训练均有差异。额外比较强自监督对照有助于判断换基线后是否反转。

核对范围为 §6、表 1、附录表 6、7。

## 11 图的几何表示

[Spiking Graph Neural Network on Riemannian Manifolds](https://papers.neurips.cc/paper_files/paper/2024/file/3ba7560b4c3e66d760fbdd472cf4a5a9-Paper-Conference.pdf) · Sun 等 · NeurIPS 2024

用流形表示的脉冲图网络 MSG，对比表内准确率最高的非脉冲节点分类方法。未混用链接预测 AUC。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| Computers，节点分类，同表最高非脉冲项 | κ-GCN | 89.20 | MSG | 89.27 | +0.07 | 同表不同方法 | [表 1，NC](https://papers.neurips.cc/paper_files/paper/2024/file/3ba7560b4c3e66d760fbdd472cf4a5a9-Paper-Conference.pdf#page=8) |
| Photo，节点分类，同表最高非脉冲项 | HyboNet | 92.67 | MSG | 93.11 | +0.44 | 同表不同方法 | [表 1，NC](https://papers.neurips.cc/paper_files/paper/2024/file/3ba7560b4c3e66d760fbdd472cf4a5a9-Paper-Conference.pdf#page=8) |
| CS，节点分类，同表最高非脉冲项 | GraphSAGE | 92.71 | MSG | 92.65 | -0.06 | 同表不同方法 | [表 1，NC](https://papers.neurips.cc/paper_files/paper/2024/file/3ba7560b4c3e66d760fbdd472cf4a5a9-Paper-Conference.pdf#page=8) |
| Physics，节点分类，同表最高非脉冲项 | κ-GCN | 95.85 | MSG | 95.93 | +0.08 | 同表不同方法 | [表 1，NC](https://papers.neurips.cc/paper_files/paper/2024/file/3ba7560b4c3e66d760fbdd472cf4a5a9-Paper-Conference.pdf#page=8) |

几何消融说明表示空间会影响成绩，未单独固定空间检验脉冲与否。小差值未见可靠的配对检验。

核对范围为方法、§6、表 1 的节点分类列、表 2。

## 12 脑图与混合读出

[Local-Global Coupling Spiking Graph Transformer for Brain Disorders Diagnosis from Two Perspectives](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4c454d34f3a4c8d6b4ca85a918e5d7ba-Abstract-Conference.html) · G. Zhang 等 · NeurIPS 2025

静息态功能磁共振脑图。LGC-SGT 用 LIF、局部与全局分支、混合损失和实值特征乘脉冲的读出。比较通用 GIN 和原表最强非脉冲专用模型。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| REST-meta-MDD，十折交叉验证 | GIN | 65.40 | LGC-SGT | 70.90 | +5.50 | 不同架构及混合读出 | [表 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/4c454d34f3a4c8d6b4ca85a918e5d7ba-Paper-Conference.pdf#page=7) |
| ABIDE，十折交叉验证 | GIN | 67.90 | LGC-SGT | 73.00 | +5.10 | 不同架构及混合读出 | [表 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/4c454d34f3a4c8d6b4ca85a918e5d7ba-Paper-Conference.pdf#page=7) |
| SRPBS，十折交叉验证 | GIN | 84.30 | LGC-SGT | 93.50 | +9.20 | 不同架构及混合读出 | [表 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/4c454d34f3a4c8d6b4ca85a918e5d7ba-Paper-Conference.pdf#page=7) |
| REST-meta-MDD，十折交叉验证 | BrainIB | 70.00 | LGC-SGT | 70.90 | +0.90 | 同表最强非脉冲专用项 | [表 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/4c454d34f3a4c8d6b4ca85a918e5d7ba-Paper-Conference.pdf#page=7) |
| ABIDE，十折交叉验证 | ALTER | 70.50 | LGC-SGT | 73.00 | +2.50 | 同表最强非脉冲专用项 | [表 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/4c454d34f3a4c8d6b4ca85a918e5d7ba-Paper-Conference.pdf#page=7) |
| SRPBS，十折交叉验证 | BrainIB | 90.30 | LGC-SGT | 93.50 | +3.20 | 同表最强非脉冲专用项 | [表 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/4c454d34f3a4c8d6b4ca85a918e5d7ba-Paper-Conference.pdf#page=7) |
| REST-meta-MDD，留一站点交叉验证 | BrainIB | 72.50 | LGC-SGT | 73.10 | +0.60 | 同表最强非脉冲专用项 | [表 2](https://proceedings.neurips.cc/paper_files/paper/2025/file/4c454d34f3a4c8d6b4ca85a918e5d7ba-Paper-Conference.pdf#page=7) |
| ABIDE，留一站点交叉验证 | BrainIB | 73.10 | LGC-SGT | 74.60 | +1.50 | 同表最强非脉冲专用项 | [表 2](https://proceedings.neurips.cc/paper_files/paper/2025/file/4c454d34f3a4c8d6b4ca85a918e5d7ba-Paper-Conference.pdf#page=7) |

表 3 去掉读出捷径后，三个数据集分别下降 1.11、1.30 和 3.77 点。这里比较的是整套方法，未单独检验等容量普通神经元。十折平均和留一站点平均分列。

核对范围为会议原文 §3、§4、式 11、表 1 至 3、附录 A。正文与附录的 REST-meta-MDD 样本数不一致，只引原表准确率。

## 13 呼吸音和客户端差异

[Federated training of spiking neural networks on edge hardware for audio processing](https://doi.org/10.3389/fnins.2026.1827009) · Kaimal 等 · Frontiers in Neuroscience 2026

呼吸音转频谱图，八类、两个客户端、FedAvg。Dirichlet 浓度越小，客户端之间类别构成往往越不一致。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| 呼吸音频谱图，两客户端，α=10 | CNN | 87.50 | SNN | 85.94 | -1.56 | 全局准确率（%），同任务，联邦训练 | [表 2](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1827009/pdf#page=9) |
| 呼吸音频谱图，两客户端，α=1 | CNN | 86.34 | SNN | 75.31 | -11.03 | 全局准确率（%），同任务，联邦训练 | [表 2](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1827009/pdf#page=9) |
| 呼吸音频谱图，两客户端，α=0.5 | CNN | 75.94 | SNN | 72.50 | -3.44 | 全局准确率（%），同任务，联邦训练 | [表 2](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1827009/pdf#page=9) |
| 呼吸音频谱图，两客户端，α=0.1 | CNN | 47.68 | SNN | 49.19 | +1.51 | 全局准确率（%），同任务，联邦训练 | [表 2](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1827009/pdf#page=9) |

作者认为阈值滤波和替代梯度减轻局部过拟合。脉冲模型还有显式 dropout。优势只在最异质一档出现，此时两者都低于 50%。

核对范围为期刊版模型、音频预处理、表 2 及相邻解释。

## 14 听觉脉冲与连续音频

[A surrogate gradient spiking baseline for speech command recognition](https://doi.org/10.3389/fnins.2022.865897) · Bittar 与 Garner · Frontiers in Neuroscience 2022

三层网络，行内隐藏宽度匹配。SHD、SSC 是听觉编码脉冲。HD、SC 是原音频提取的连续滤波器组特征。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| SHD，听觉脉冲，宽 128 | GRU | 90.40 | RadLIF | 92.88 | +2.48 | 相同宽度，单元或门控不同 | [表 5](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/pdf#page=11) |
| SHD，听觉脉冲，宽 128，脉冲侧无跨单元递归 | GRU | 90.40 | adLIF | 93.06 | +2.66 | 相同宽度，单元或门控不同 | [表 5](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/pdf#page=11) |
| SHD，听觉脉冲，宽 128，无自适应 | GRU | 90.40 | RLIF | 89.75 | -0.65 | 相同宽度，单元或门控不同 | [表 5](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/pdf#page=11) |
| HD，连续特征，宽 128 | RNN | 99.13 | RLIF | 99.35 | +0.22 | 相同宽度，单元或门控不同 | [表 6](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/pdf#page=11) |
| HD，连续特征，宽 128 | liBRU | 99.96 | RLIF | 99.35 | -0.61 | 相同宽度，单元或门控不同 | [表 6](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/pdf#page=11) |
| SSC，听觉脉冲，宽 512 | GRU | 79.05 | RadLIF | 76.21 | -2.84 | 相同宽度，单元或门控不同 | [表 7](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/pdf#page=12) |
| SC，连续特征，宽 512 | RNN | 92.09 | RadLIF | 94.51 | +2.42 | 相同宽度，单元或门控不同 | [表 8](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/pdf#page=12) |
| SC，连续特征，宽 512 | GRU | 94.32 | RadLIF | 94.51 | +0.19 | 相同宽度，单元或门控不同 | [表 8](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/pdf#page=12) |
| SC，连续特征，宽 512 | liBRU | 95.06 | RadLIF | 94.51 | -0.55 | 相同宽度，单元或门控不同 | [表 8](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/pdf#page=12) |

自适应和递归能保留多时间尺度信息。普通 GRU 或 liBRU 也能记忆。两边用了同率 dropout，参数量、激活可训练性和调参未完全匹配。SHD 缺少独立的固定验证集。

核对范围为期刊版特征提取、训练、§3 和表 5 至 8。

## 15 语音命令的不同对照

[Backpropagation with biologically plausible spatiotemporal adjustment for training deep spiking neural networks](https://doi.org/10.1016/j.patter.2022.100522) · Shen 等 · Patterns 2022

Google Speech Commands v2 语音命令，35 类，与文中引用的不同非脉冲方法对照。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| Google Speech Commands v2，35 类连续语音命令 | Attention RNN | 93.90 | 时空调整 SNN | 94.20 | +0.30 | 同表跨论文 | [表 3](https://floyedshen.github.io/pdf/shen2022back.pdf#page=5) |
| Google Speech Commands v2，35 类连续语音命令 | Harmonic filters | 96.39 | 时空调整 SNN | 94.20 | -2.19 | 同表跨论文 | [表 3](https://floyedshen.github.io/pdf/shen2022back.pdf#page=5) |

作者提出时空梯度调整。语音上没有同构消融，事件视觉上的脉冲内部改进不能解释语音对不同非脉冲模型的差距。

核对范围为原表 1 至 4、实验和训练方法。

## 16 单变量时序与测试峰值

[Reservoir based spiking models for univariate Time Series Classification](https://doi.org/10.3389/fncom.2023.1148284) · Gaurav 等 · Frontiers in Computational Neuroscience 2023

单变量时序。将 LSNN 的脉冲单元换为 ReLU，同时简化编码层。取三个随机种子各自测试峰值的均值。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| ECG5000，心电 | LSNN 的 ReLU 版 | 98.18 | LSNN | 98.19 | +0.01 | 测试峰值均值（%），近似骨架，测试选优 | [表 5，Mean](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2023.1148284/pdf#page=10) |
| Wafer，晶圆制造传感器 | LSNN 的 ReLU 版 | 99.76 | LSNN | 99.38 | -0.38 | 测试峰值均值（%），近似骨架，测试选优 | [表 5，Mean](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2023.1148284/pdf#page=10) |
| Ford-A，发动机信号 | LSNN 的 ReLU 版 | 92.98 | LSNN | 93.36 | +0.38 | 测试峰值均值（%），近似骨架，测试选优 | [表 5，Mean](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2023.1148284/pdf#page=10) |
| Ford-B，发动机信号 | LSNN 的 ReLU 版 | 81.90 | LSNN | 81.98 | +0.08 | 测试峰值均值（%），近似骨架，测试选优 | [表 5，Mean](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2023.1148284/pdf#page=10) |
| Earthquakes，地震序列 | LSNN 的 ReLU 版 | 79.71 | LSNN | 79.95 | +0.24 | 测试峰值均值（%），近似骨架，测试选优 | [表 5，Mean](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2023.1148284/pdf#page=10) |

每轮评价测试数据，还对超参数搜索后取最大值。数字可描述原表中的小差异，不能充当独立留出集证据。

核对范围为 §3.3、§4 及表 4、5。

## 17 时序卷积再比较

[Event-Based Binary Neural Networks for Efficient and Accurate Lip Reading](https://proceedings.mlr.press/v278/zhang25c.html) · X. Zhang 等 · 2025 2nd International Conference on Machine Learning and Intelligent Computing，PMLR 278

同一口型数据，普通时序卷积和二值卷积均处理由事件构成的 60 帧输入。脉冲侧是文中引用的工作坊结果。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| DVS-Lip，全精度时序卷积 | STCNet | 76.62 | SpikGRU2+（引自工作坊） | 75.30 | -1.32 | 同数据集，模型与训练不同 | [表 2](https://raw.githubusercontent.com/mlresearch/v278/main/assets/zhang25c/zhang25c.pdf#page=9) |
| DVS-Lip，二值时序卷积 | B-STCNet | 76.15 | SpikGRU2+（引自工作坊） | 75.30 | -0.85 | 同数据集，模型与训练不同 | [表 2](https://raw.githubusercontent.com/mlresearch/v278/main/assets/zhang25c/zhang25c.pdf#page=9) |

二值化权重和激活不等同于跨步积累和发放。全精度与二值版都高于被引脉冲版。均未使用原生强度视频，不能据此更新普通视频记录。

核对范围为 PMLR 题录及链接全文 §2、§3、表 1 至 3，未核实逐样本测试清单完全一致。

## 18 同一批口型事件

[Neuromorphic Lip-Reading with Signed Spiking Gated Recurrent Units](https://doi.org/10.1109/CVPRW63382.2024.00219) · Dampfhoffer 与 Mesquida · CVPR 2024 Event-based Vision Workshop

DVS-Lip，真实口型事件，两边都对事件分窗。脉冲版使用带符号的门控递归单元，保留实值状态。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| DVS-Lip，无额外发放损失微调 | ResNet-18 + BiGRU | 75.10 | 脉冲 ResNet-18 + SpikGRU2+ | 75.10 | 0.00 | 可比骨架，双向门控 | [表 2](https://openaccess.thecvf.com/content/CVPR2024W/EVW/papers/Dampfhoffer_Neuromorphic_Lip-Reading_with_Signed_Spiking_Gated_Recurrent_Units_CVPRW_2024_paper.pdf#page=7) |
| DVS-Lip，增加发放损失微调，报告最优值 | ResNet-18 + BiGRU | 75.10 | 脉冲 ResNet-18 + SpikGRU2+ | 75.30 | +0.20 | 额外微调，仅脉冲版 | [表 1、2](https://openaccess.thecvf.com/content/CVPR2024W/EVW/papers/Dampfhoffer_Neuromorphic_Lip-Reading_with_Signed_Spiking_Gated_Recurrent_Units_CVPRW_2024_paper.pdf#page=7) |
| DVS-Lip，只比较时序头，共用脉冲前端 | GRU 头 | 73.20 | SpikGRU2+ 头 | 75.10 | +1.90 | 混合网络，非整网对照 | [表 5](https://openaccess.thecvf.com/content/CVPR2024W/EVW/papers/Dampfhoffer_Neuromorphic_Lip-Reading_with_Signed_Spiking_Gated_Recurrent_Units_CVPRW_2024_paper.pdf#page=8) |

时空增强提高了两边的成绩。未微调时持平，额外加入发放损失调优后高出 0.2 点，论文视作精度相当。

核对范围为工作坊原文 §3、训练及表 1、2、5，另列发表类别。

## 19 神经元自适应

[Neuronal Self-Adaptation Enhances Capacity and Robustness of Representation in Spiking Neural Networks](https://neurips.cc/Downloads/2026#:~:text=Neuronal%20Self-Adaptation%20Enhances%20Capacity) · Yang 等 · NeurIPS 2026 会议目录

普通 ReLU 一步。静态图像比较常规 LIF 与带自适应的 KvLIF。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| CIFAR-10，ResNet-18 | ReLU | 95.71 | 软重置 LIF 六步 | 94.09 | -1.62 | 可比骨架 | [附录 E 表 5](https://arxiv.org/pdf/2603.20687#page=15) |
| CIFAR-10，ResNet-18 | ReLU | 95.71 | 硬重置 LIF 六步 | 94.70 | -1.01 | 可比骨架 | [附录 E 表 5](https://arxiv.org/pdf/2603.20687#page=15) |
| CIFAR-10，ResNet-18 | ReLU | 95.71 | KvLIF 六步 | 95.55 | -0.16 | 可比骨架 | [附录 E 表 5](https://arxiv.org/pdf/2603.20687#page=15) |
| CIFAR-100，ResNet-18 | ReLU | 78.31 | 软重置 LIF 六步 | 77.05 | -1.26 | 可比骨架 | [附录 E 表 5](https://arxiv.org/pdf/2603.20687#page=15) |
| CIFAR-100，ResNet-18 | ReLU | 78.31 | 硬重置 LIF 六步 | 77.17 | -1.14 | 可比骨架 | [附录 E 表 5](https://arxiv.org/pdf/2603.20687#page=15) |
| CIFAR-100，ResNet-18 | ReLU | 78.31 | KvLIF 四步 | 77.76 | -0.55 | 可比骨架 | [附录 E 表 5](https://arxiv.org/pdf/2603.20687#page=15) |
| CIFAR-100，ResNet-18 | ReLU | 78.31 | KvLIF 六步 | 79.30 | +0.99 | 可比骨架 | [附录 E 表 5](https://arxiv.org/pdf/2603.20687#page=15) |
| Tiny ImageNet，VGG-13 | ReLU | 62.86 | KvLIF 六步 | 64.82 | +1.96 | 可比骨架 | [附录 E 表 5](https://arxiv.org/pdf/2603.20687#page=15) |

KvLIF 的钾通道调节引入了额外动态。常规 LIF 同表没有复现相同胜负，且改变步数也能反转结果。

核对范围为官方目录、作者稿附录 E 表 5 和方法。未独立核实最终论文集版本。

## 20 统一图评测中的反转

[SGNNBench: A Holistic Evaluation of Spiking Graph Neural Networks on Large-scale Graphs](https://arxiv.org/abs/2509.21342v2) · H. Zhang 等 · NeurIPS 2026 评测与数据集方向

后续统一框架重评。同名数据不保证同样划分。另列异配图的两次正差和一次大幅负差。

| 数据与条件 | 普通模型 | 普通 | 脉冲模型 | 脉冲 | 增益 | 指标或限制 | 原表 |
|---|---|---:|---|---:|---:|---|---|
| CiteSeer，同一评测框架下的节点分类 | GCN | 73.14 | SpikingGCN | 63.20 | -9.94 | 后续评测，不复用旧协议 | [表 1](https://arxiv.org/pdf/2509.21342v2#page=6) |
| Computers，同一评测框架下的节点分类 | GCN | 93.99 | SpikeGCL | 91.36 | -2.63 | 后续评测，不复用旧协议 | [表 1](https://arxiv.org/pdf/2509.21342v2#page=6) |
| Photo，同一评测框架下的节点分类 | GCN | 96.10 | MSG | 93.86 | -2.24 | 后续评测，不复用旧协议 | [表 1](https://arxiv.org/pdf/2509.21342v2#page=6) |
| Squirrel，异配图的节点分类 | GCN | 45.01 | MSG | 48.66 | +3.65 | 同一评测，不同模型 | [表 2](https://arxiv.org/pdf/2509.21342v2#page=6) |
| Chameleon，异配图的节点分类 | GCN | 46.29 | MSG | 63.55 | +17.26 | 同一评测，不同模型 | [表 2](https://arxiv.org/pdf/2509.21342v2#page=6) |
| Roman-Empire，异配图的节点分类 | GCN | 91.27 | MSG | 41.96 | -49.31 | 同一评测，不同模型 | [表 2](https://arxiv.org/pdf/2509.21342v2#page=6) |

这是对照和复查，不能仅凭协议变动后分数变化就说某篇论文有错。

核对范围为作者 v2 会议标识、录用记录、表 1、2 和附录 A.1。未独立核实最终论文集版本。
