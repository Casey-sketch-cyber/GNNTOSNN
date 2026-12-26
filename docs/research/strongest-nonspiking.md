# 同一份内容下，脉冲能超过查到的强非脉冲方法吗？

**本轮没有确认这样的已发表案例。** 有些漂亮的数字碰到更强的非脉冲对手就落后，也有些在本论文里仍然最高，但缺少可核实的其他输入或足够的同协议对手。前者能排除所列的具体成绩，后者仍待核对。不能从中推出所有任务都做不到。

[为什么要为脉冲 GIN 找这种任务](gin-and-task.md) · [普通原版和事件版](event-and-original.md) · [20 篇研究的 113 条论文内对照](../../results/spiking-evidence/README.md)

## 怎样判

- 先确定实际内容、预测目标、类别、观察截止点和评价指标。普通方法可以使用同一内容的不同合法表示，包括原图、事件、同步视频、原始序列、手工统计及图。推理时不得多看未来。
- 只要一个同口径的非脉冲分数持平或更高（误差持平或更低），该次脉冲结果就不满足严格领先。查不到同步视频或强对照，仅记缺证。不同划分、不同主体、额外标签、排行榜混列、重录子集和从测试集选出来的最好轮次均单列。
- 文中“更高”指报告的数值。不同论文的最佳数值适用于查找反例和制定比较门槛。判断稳定领先还要统一划分、调参和选轮，做有重复的独立检验。能量、速度、模型大小和同预算优势可另行检验。
- 本页在原表上追加对手核查，未将新增来源或同一表的多个对手计入原来的 20 篇、113 行。按数据集、任务、架构名和候选纪录反查原论文。核对深度是下列原表、方法段落或指定代码路径，未复跑论文。未发现更强者不代表已穷尽。

## 最贴近本项目的例子

IMDB-BINARY 用演员合作图作二分类。与本项目最接近的[DAS-GNN 匿名稿表 1](https://openreview.net/pdf?id=iEHYbGbZ4D#page=7)和[附录实验设置](https://openreview.net/pdf?id=iEHYbGbZ4D#page=16)把同一批任务上的 GCN、GAT、GIN 分开列，使用十折交叉验证。投稿状态和另一个版本的差异见[文献记录](../literature-tree/literature-tree-v2.md)。这里仅作方法线索，不将匿名稿计入已发表论文。

| 骨架 | 普通 | 常规 LIF | LIF 减普通 | 改进脉冲 DAS | DAS 减普通 |
|---|---:|---:|---:|---:|---:|
| GIN | 73.30% | 74.30% | +1.00 点 | 79.40% | +6.10 点 |
| GCN | 56.80% | 68.40% | +11.60 点 | 80.60% | +23.80 点 |
| GAT | 54.80% | 50.00% | −4.80 点 | 77.80% | +23.00 点 |

这里普通 GIN 的起点明显更高，GCN 两种改法的数值增量更大。DAS 的 GCN 也比它的 GIN 高。只看第一行会漏掉这两个信息。表末括号比较的是其他脉冲基线，本页和普通版的差值逐项另算。

再查同一基准的强非脉冲结果。[KDD 2025 的 BEC 作者稿表 3](https://arxiv.org/pdf/2503.01079#page=7)报告 GIN+BEC 为 80.8% ± 3.3，ID-GNN+BEC 为 81.5% ± 2.4。[KDD 2026 的 ISP-GNN 作者稿表 1](https://arxiv.org/pdf/2603.01388#page=6)报告组合版 81.2% ± 3.8。[两篇题录](https://dblp.org/pid/345/4966.html)均有收录。BEC 的[第 6 页](https://arxiv.org/pdf/2503.01079#page=6)按十个测试折的最佳准确率汇总，ISP-GNN 也报告十折最佳值。无法确认和 DAS 的分折、节点特征及选轮相同，不能把跨论文差值写成配对检验或认定正式纪录。若研究这个真实任务，至少要直接检验这些非脉冲强方法。

## 具体结果已有更好的非脉冲对照

| 内容 | 先看到的脉冲结果 | 哪个对手改变了判断 |
|---|---|---|
| 同步读唇 DVS-Lip | [工作坊表 1、2](https://openaccess.thecvf.com/content/CVPR2024W/EVW/papers/Dampfhoffer_Neuromorphic_Lip-Reading_with_Signed_Spiking_Gated_Recurrent_Units_CVPRW_2024_paper.pdf#page=7)经额外微调为 75.30%，高于同步强度视频的 65.51% | [同一事件集，STCNet 表 2](https://raw.githubusercontent.com/mlresearch/v278/main/assets/zhang25c/zhang25c.pdf#page=9)为 76.62%，高 1.32 点。二值卷积也有 76.15%。[视频出处及划分](event-and-original.md#dvs-lip) |
| 三维点云 ModelNet10 | [Spiking PointNet 表 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/8296d5800a8e68e58ad0472b393be80e-Paper-Conference.pdf#page=9)从普通版 92.98% 到改进版 93.31%。[SPT 表 2](https://arxiv.org/pdf/2502.15811#page=6)为 94.76% | [SK-Net 表 1](https://cdn.aaai.org/ojs/6113/6113-13-9338-1-10-20200513.pdf#page=6)只用 1,024 个点的三维坐标即为 95.8%，加密到 5,000 点并加法向量为 96.2%。比的是实例准确率 |
| 手写数字原图及重录 | [N-MNIST 99.71%](https://floyedshen.github.io/pdf/shen2022back.pdf#page=4) | [原图单模型 99.83%](https://arxiv.org/pdf/2001.09136#page=6)。[划分和最大值选择](event-and-original.md#mnist)另列 |
| 车辆事件 N-CARS | [转换脉冲模型表 1](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00439/pdf#page=9)为 94.07% | [GET 表 1](https://openaccess.thecvf.com/content/ICCV2023/papers/Peng_GET_Group_Event_Transformer_for_Event-Based_Vision_ICCV_2023_paper.pdf#page=6)用事件达到 96.7% |
| 双目深度 MVSEC | [StereoSpike 表 4](https://arxiv.org/pdf/2109.13751v3#page=8)室内 split 1，平均误差 16.5 厘米，比文内相近的普通版 26 厘米小 | [同文表 1(a)](https://arxiv.org/pdf/2109.13751v3#page=7)同列、无截断，非脉冲 DTC-SPADE 为 13.5 厘米。误差越小越好 |
| 普通 CIFAR-10、CIFAR-100 | [BuSNN 表 III](https://arxiv.org/pdf/2607.11914#page=8)有 96.25%，[KvLIF 作者稿表 5](https://arxiv.org/pdf/2603.20687#page=15)在百类为 79.30% | [Fini 等表 3](https://arxiv.org/pdf/2411.14402#page=5)预训练 DINOv2 ViT-g/14 为 99.7%、95.6%。不限制预训练时存在更高值。CIFAR10-DVS 与普通版子集不同，[只作同源参照](event-and-original.md#cifar-10) |
| Tiny ImageNet、ImageNet | [KvLIF 作者稿表 5](https://arxiv.org/pdf/2603.20687#page=15)为 64.82%，[BuSNN 表 IV](https://arxiv.org/pdf/2607.11914#page=8)在 ImageNet 为 69.92% | [Yuan 等表 6](https://openaccess.thecvf.com/content_CVPR_2020/papers/Yuan_Revisiting_Knowledge_Distillation_via_Label_Smoothing_Regularization_CVPR_2020_paper.pdf#page=7)普通 ResNet50 就有 67.47%。[Chen 等表 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/9a39b4925e35cf447ccba8757137d84f-Paper-Conference.pdf#page=2)在 ImageNet 报告 BASIC-L 为 91.1% |
| 图分类与节点分类 | [SpikingGCN 表 6](https://www.ijcai.org/proceedings/2022/0338.pdf#page=6)超像素 MNIST 94.50%。[同文表 2](https://www.ijcai.org/proceedings/2022/0338.pdf#page=5)Cora 划分 II 88.7%、CiteSeer 划分 I 72.5% | 原表有 SplineCNN 95.22%、DAGNN 89.70% 和 72.9%。CiteSeer 划分 I 的负脉冲扩展为 72.9%，持平也不算严格超过 |
| 图对比学习 | [SpikeGCL 表 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/abb4847bbd60f38b1b7649d26c7a0067-Paper-Conference.pdf#page=8)在 Computers、Photo、CS、Physics、ogbn-arxiv、ogbn-mag 依次为 88.9%、93.0%、92.8%、95.2%、70.9%、32.0% | 同表 BGRL 前五项为 90.3%、93.2%、93.3%、95.7%、71.6%。最后一项 SUGRL 为 32.4%。六项都有更高的非脉冲方法 |
| 语音 | [表 5、6](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/pdf#page=11)听觉脉冲 SHD 为 93.06%，[表 8](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/pdf#page=12)连续语音 SC 为 94.51% | 原录音 HD 的 liBRU 为 99.96%，SC 上 liBRU 为 95.06%。另一篇 [Shen 等表 3](https://floyedshen.github.io/pdf/shen2022back.pdf#page=5)语音命令 v2，脉冲 94.20%，非脉冲 96.39% |
| 单变量时序 | [Gaurav 等表 5](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2023.1148284/pdf#page=10)Ford-A、Ford-B、Earthquakes 的脉冲三次峰值均值分别为 93.36%、81.98%、79.95% | 原表引用的非脉冲结果为 97.33%、92.86%、83.54%。ECG5000 的脉冲单次最高 98.49% 超过表列 98.43%，三次均值 98.19%，用测试集反复选峰，不能当作独立确认 |

## 仍不能判断的候选

**手势拼接 DVS-GC 96-u。** [Neurocomputing，表 3](https://strathprints.strath.ac.uk/90743/7/Vicente-Sola-etal-Neurocomputing-2024-Spiking-Neural-Networks-for-event-based-action-recognition.pdf#page=5)把三段手势拼成一条人工序列，96-u 时长变化较大。LIF 加逐时间步归一化为 91.16% ± 1.30，匹配的普通残差网络为 74.66% ± 0.64。[表 5](https://strathprints.strath.ac.uk/90743/7/Vicente-Sola-etal-Neurocomputing-2024-Spiking-Neural-Networks-for-event-based-action-recognition.pdf#page=6)另有普通 ResNet14 与双层 LSTM，为 88.80% ± 3.47。后者比 74.66% 更值得比较。两表最佳均值差缩为 2.36 点，各三次，模型不同，随机切片是否完全相同未核实。96-p 条件反过来是普通 99.52%、脉冲 96.32%。未找到原始摄像机同步普通视频的同一拼接任务或覆盖面足够的独立复测。该例提示时长可能重要，不能列作已超过全部非脉冲方法的真实任务。

**功能连接脑图。** [NeurIPS 2025，LGC-SGT 表 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/4c454d34f3a4c8d6b4ca85a918e5d7ba-Paper-Conference.pdf#page=7)在 REST-meta-MDD、ABIDE、SRPBS 十折均值为 70.9%、73.0%、93.5%，同表非脉冲最高为 70.0%、70.5%、90.3%。表 2 的留站验证是不同问题。核对[式 11](https://proceedings.neurips.cc/paper_files/paper/2025/file/4c454d34f3a4c8d6b4ca85a918e5d7ba-Paper-Conference.pdf#page=5)可见实值特征与脉冲相乘的混合读出。[正文第 4.1 节](https://proceedings.neurips.cc/paper_files/paper/2025/file/4c454d34f3a4c8d6b4ca85a918e5d7ba-Paper-Conference.pdf#page=6)与[附录表 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/4c454d34f3a4c8d6b4ca85a918e5d7ba-Paper-Conference.pdf#page=21)的第一组人数不一致，分别为 848 加 794 和 828 加 776。尚未确认原始时序、其他脑网络方法是否在同样人员和折上也低于该模型。这里仅比较算法研究的报告值。

**引用网络与商品图。** [SpikingGCN 表 2](https://www.ijcai.org/proceedings/2022/0338.pdf#page=5)的 ACM、CiteSeer、PubMed 划分 II 优势目前只核实到原表。其[划分 II](https://www.ijcai.org/proceedings/2022/0338.pdf#page=4)先按八二分，再拿训练部分的五分之一验证。不能用不同训练比例的结果直接相减。[MSG 表 1](https://papers.neurips.cc/paper_files/paper/2024/file/3ba7560b4c3e66d760fbdd472cf4a5a9-Paper-Conference.pdf#page=8)在 Computers、Photo、Physics 为 89.27%、93.11%、95.93%，[SGNNBench 作者稿表 1](https://arxiv.org/pdf/2509.21342v2#page=6)的普通 GCN 分别为 93.99%、96.10%、97.46%。后者[加载代码](https://github.com/Zhhuizhe/SGNNBench/blob/main/sgnnbench/dataset.py#L96-L132)按 60%、20%、20% 切分，未经核实采用同一掩码，不当成同划分反超。

**去重节点上的异配图。** [SGNNBench 目录](https://neurips.cc/Downloads/2026#:~:text=SGNNBench)对应的[作者稿表 2](https://arxiv.org/pdf/2509.21342v2#page=6)中 MSG 在去重 Chameleon 和 Squirrel 为 63.55%、48.66%，原表普通 GCN 为 46.29%、45.01%。[ICLR 2026，HarmonyGNNs 表 2](https://proceedings.iclr.cc/paper_files/paper/2026/file/c33176723974e9b50ca0297d769903c8-Paper-Conference.pdf#page=8)也用去重图，达到 48.91%、45.49%。前一论文[第 5 页](https://arxiv.org/pdf/2509.21342v2#page=5)写五次，公开实现[读取过滤后的掩码](https://github.com/Zhhuizhe/SGNNBench/blob/main/sgnnbench/dataset.py#L176-L192)，[配置](https://github.com/Zhhuizhe/SGNNBench/blob/main/configs/hetero_nc/chameleon/msg.yaml)与[训练循环](https://github.com/Zhhuizhe/SGNNBench/blob/main/sgnnbench/trainer.py#L247-L273)显示迭代五次，按编号取掩码。后一论文[表 7](https://proceedings.iclr.cc/paper_files/paper/2026/file/c33176723974e9b50ca0297d769903c8-Paper-Conference.pdf#page=18)为十份划分。MSG [训练和推理读出的中间量不同](https://github.com/Zhhuizhe/SGNNBench/blob/main/sgnnbench/nn/msg.py#L37-L57)。未确认最后论文集版本及双方逐折同条件表现，不引用未去重图的分数替代。

**联邦训练。** [Venkatesha 等表 I](https://arxiv.org/pdf/2106.06579v1#page=7)的百客户端部分参与场景，脉冲版 CIFAR-10 和 CIFAR-100 验证分为 67.54% 和 42.79%。同表单客户端普通版达 87.27% 和 59.98%。[Kaimal 等表 2](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1827009/pdf#page=9)两客户端分布差异很大时脉冲为 49.19%，高于普通 47.68%，而差异较小时普通达到 87.50%。不同训练约束下的结果不能否认特定联邦条件下的收益，也不支持同任务不限训练方式的最高精度。

## 对选题的影响

一条规律能服务选题，需要在看新任务结果前预测在哪类样本上有增量，并能说出哪种对照会让它失效。若文章只展示“换一种输入再换网络”或“比某个普通模型高”，优先检查换输入、匹配记忆能力、改变读出和训练预算分别带来多少。普通 GIN 已经很强、脉冲进一步提高、相同原始内容的其他强方法也追不上，这三条需要各自的证据。
