# GIN+ 的 D15 重训结果与复现诊断

## 正式结果

[统一采用 D15 后的汇总](../results/stage0/d15/summary.md)覆盖 52 份沿用的教师和 12 份重训的 GIN+。[原版汇总](../results/stage0/summary.md)保留原路径。下表列四个种子的**测试集**准确率（%），按未舍入均值与[原验收线](../tasks/02-codex-stage0.md)比较，变化单位为百分点。

| 数据集与新记录 | 种子 0 | 种子 1 | 种子 2 | 种子 3 | 原版均值 | D15 均值 ± 样本标准差 | 变化 | G0 下限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CIFAR10-SP](../results/stage0/d15/teachers/cifar10-sp/gin_plus/) | 68.39 | 68.04 | 68.87 | 68.55 | 67.5275 | 68.4625 ± 0.3452 | +0.9350 | 67.696 |
| [MNIST-SP](../results/stage0/d15/teachers/mnist-sp/gin_plus/) | 97.97 | 97.95 | 97.93 | 97.99 | 97.7750 | 97.9600 ± 0.0258 | +0.1850 | 97.155 |
| [MNIST-75](../results/stage0/d15/teachers/mnist-75/gin_plus/) | 98.53 | 98.42 | 98.42 | 98.48 | 98.4700 | 98.4625 ± 0.0532 | −0.0075 | 不设下限 |

- CIFAR10-SP 的四个种子均高于对应原版，均值超出原下限 **0.7665** 个百分点。MNIST-SP 均值超出原下限 **0.8050** 个百分点。MNIST-75 略降，按事先约定仍采用 D15。原版逐种子记录见 [CIFAR10-SP](../results/stage0/teachers/cifar10-sp/gin_plus/)、[MNIST-SP](../results/stage0/teachers/mnist-sp/gin_plus/)、[MNIST-75](../results/stage0/teachers/mnist-75/gin_plus/)。
- 三套配置均从头训练 200 轮，训练与评测使用同一个[固定提交](https://github.com/Casey-sketch-cyber/GNNTOSNN/commit/14e6e3ff76b7c12e1aa77e0511c18a5182302e6a)。按验证准确率首次达到最大值的轮次选权重。CIFAR10-SP 选中第 169、197、184、189 轮，MNIST-SP 第 174、185、172、186 轮，MNIST-75 第 148、185、177、196 轮。
- 各数据集每个 GIN+ 种子的测试集前后共评两次，原版一次，D15 一次。原版结果在决定重训前已知。以下诊断只看训练和验证数据，未用这些权重做正式评测。其他五个网络的 52 份结果直接沿用，没有重训或重评。
- [验证集独立复算](../results/stage0/d15/validation_checks.json)使用[固定版本的官方层](https://github.com/LUOyk1999/GNNPlus/blob/0e02ad9acc2f1e54b5ad71c051bf5dfb1fcb4f28/GNNPlus/layer/gine_conv_layer.py)加零边特征。12 份权重各自核对 5,000 张验证图，CPU 双精度下整组分类得分最大绝对差为 0，分类结果全部一致，验证准确率与各自训练日志吻合。实际验证图共 15,000 张，每张由四个种子各核对一次。逐轮核对的 2,400 个学习率均与原版和预设公式一致。
- 这里核验的是 ANN 教师复现。本文没有测量真实图上的 ANN→SNN 转换精度。

## 原版为何未过 G0

[原论文表 5](https://arxiv.org/html/2502.09263v2) 报告 GIN+ 去掉边特征后在 CIFAR10 上的准确率为 68.196% ± 0.107%。本次直接核对了该表和消融说明。原版使用边特征的分数属于另一个设置。

[冻结标准](DECISIONS.md)允许低一个公开标准差或 0.5 个百分点，取较大值。该项下限为 67.696%。[四份正式记录](../results/stage0/teachers/cifar10-sp/gin_plus/)依次为 67.01%、67.48%、68.04%、67.58%，平均 **67.5275%**，距下限 **0.1685 个百分点**。这是普通图网络的复现差距。尚未用真实数据测过转换后的精度。

## 两组对照

在原版上分别改变一个因素。沿用相同的训练集、验证集、种子、初始化规则、优化器、学习率和 200 轮预算。按原规则取验证准确率最高的一轮，并列选首次。以下全部为 **验证集** 准确率（%）。四次都保留，末列的两项差值单位为百分点。

| 种子 | 原版 | 读出加 L2 | 邻居消息加 ReLU | L2 相对原版 | 邻居相对原版 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 68.78 | 68.94 | 70.56 | +0.16 | +1.78 |
| 1 | 69.88 | 69.70 | 69.70 | −0.18 | −0.18 |
| 2 | 69.70 | 69.74 | 70.18 | +0.04 | +0.48 |
| 3 | 69.20 | 69.94 | 70.00 | +0.74 | +0.80 |
| 均值 | 69.39 | 69.58 | 70.11 | +0.19 | +0.72 |

- [恢复读出头归一化](../results/stage0/diagnostics/readout_l2/cifar10-sp/gin_plus/)的均值变化接近原测试缺口。若只看种子 0、1、2，平均增益约为 0.007 个百分点。归一化可能有影响，证据不足以把差距完全归因于它。
- [D15 的邻居消息对照](../results/stage0/diagnostics/positive_neighbors/cifar10-sp/gin_plus/)保持自己这一项不变。每个节点把特征中的负数置零后发给所有邻居。同一个发送节点只做一次 ReLU，不引入边特征或可训练参数。相对原版有三次提高，一次下降。
- [逐图复算](../results/stage0/diagnostics/paired_validation.json)核对了 12 份权重，CPU 双精度下的验证准确率均与对应记录一致。按每张图在四个种子中答对的次数统计，邻居对照有 943 张变好，836 张变差，3,221 张持平。5,000 张图重复用于选轮和诊断，不能把它们视作 20,000 张独立的新样本。

**稳定性检查**。仅用现有验证曲线，未改选轮。轮流去掉一个种子，剩余三个种子的邻居对照平均增益范围为 0.367 至 1.020 个百分点。各取最后 20 轮验证准确率的平均值，再对四个种子求平均，邻居对照比原版高 0.6035 个百分点。两项都属于事后描述，不改变正式四种子判据。

## 查过哪些实现细节

1. 在训练集上用 CPU `torch.randperm`、种子 42 取前 256 张图。按原始 `[x, pos]` 拼接，检查每个节点发出 8 条边，按接收节点为行、发送节点为列构造稀疏矩阵。用 NumPy 和 SciPy 独立重算邻居聚合、两层 MLP、残差、BN、前馈层、平均池化和读出。与 PyTorch 各自选中权重的双精度输出比较，误差为差值的二范数除以模型输出二范数。[GIN+ 的四次结果](../results/stage0/diagnostics/ginplus-matrix-check.json)均低于 5×10⁻¹⁶。调反边向或改求和池化后能明显区分。作为独立对照，[两套 SP 的标准 GCN](../results/stage0/diagnostics/gcn_matrix_all_check.json)使用发送端出度和接收端入度归一化，八次误差均低于 4×10⁻¹⁵。
2. 按公开层的构造顺序改用 PyG Linear 对照了初始参数。核对了每轮学习率、验证最高轮、断点选中张量及权重 SHA-256。没有发现偏离项目配方的地方。查阅了 [GNN+ 网络入口](https://github.com/LUOyk1999/GNNPlus/blob/0e02ad9acc2f1e54b5ad71c051bf5dfb1fcb4f28/GNNPlus/network/custom_gnn.py)、[GINE 层](https://github.com/LUOyk1999/GNNPlus/blob/0e02ad9acc2f1e54b5ad71c051bf5dfb1fcb4f28/GNNPlus/layer/gine_conv_layer.py)和 [PyG 2.3.1 的 GraphGym 读出实现](https://github.com/pyg-team/pytorch_geometric/blob/2.3.1/torch_geometric/graphgym/models/layer.py)。未找到作者去掉边特征后的专用 GIN+ 代码，无法认定论文实际使用了哪种写法。
3. [单元测试](../tests/test_diagnose.py)确认 D15 备选与输入全零边向量的 GINEConv 前向及输入梯度一致。将四份选中权重传给 [probe](../tests/verify_trained.py)，在[固定小图](../tests/reference/fixed.py)上重做 U6、U7。[复查结果](../results/stage0/diagnostics/positive_neighbors_checks.json)显示，拆分最大绝对误差低于 2×10⁻¹³，T=1024 的输出误差低于 8.2×10⁻⁵。这里只验证数值实现。

## 训练时缩放分数的补充诊断

前两组结果已知后，再单独问一个问题。读出头恢复 L2 后有小幅的平均增益，能否在推理仍为原始线性层时，仅改变训练损失里的尺度？

- 这项探索不叠加 D15 的邻居改动。使用原版 GIN+ 和完全相同的 0、1、2、3 四个种子，每次 200 轮，仍按验证准确率首次达到最高值的轮次选权重。事先指定比较四个同种子验证分差的平均值，逐项列出，不选择性保留种子。
- 记最后一个 ReLU 的输出为 `h`。将交叉熵的输入改成 `(W h + b) / sqrt(1 + ||h||²)`。等价于把常数 1 拼在 `h` 末尾、对整个向量归一化，再左乘 `[W, b]`。分母严格为正，固定权重时不改变类别排序。训练梯度会改变，不能由此推断精度会提高。
- 验证时沿用 `W h + b`。原作的读出归一化在偏置之前，这里连同偏置一起缩放，两者对损失和预测的作用有区别。此项只用于诊断，不对它使用测试集，不据此更换 D15 的四份已选权重。

[训练缩放的四份记录](../results/stage0/diagnostics/loss_homogeneous/cifar10-sp/gin_plus/)和[逐图复核](../results/stage0/diagnostics/paired_scale.json)显示，验证准确率依次为 69.54%、69.22%、69.98%、68.44%，平均 **69.295%**。相对原版为 +0.76、−0.66、+0.28、−0.76 个百分点，平均 **−0.095** 个百分点。该项是看过前两组结果后提出的训练配方探索，按 [PR #7 审查意见](https://github.com/Casey-sketch-cyber/GNNTOSNN/pull/7)只存档，不作正式候选。

## 判断和边界

[PR #7 的审查意见](https://github.com/Casey-sketch-cyber/GNNTOSNN/pull/7)在两组跑完之前提出按四种子验证均值之差判断。绝对差小于 0.35 个百分点看不出区别，达到 0.7 个百分点有较明确的证据，中间区间不确定。这是本轮诊断的经验口径，与 G0 的测试下限分开。实际执行先跑完 L2 种子 0，随后补齐另三个种子，同时跑四次邻居对照。未对候选使用测试集。

按这个口径，恢复 L2 的 +0.19 看不出区别，不能把原始差距归因于省略归一化。D15 的 +0.72 刚过判断线，值得核验。它与原方案的固定拓扑、按节点激活和线性聚合相容，四种子均值和末段曲线都支持继续查证。现有数据不能证明真实测试精度也会提升。原来 64 次的配置、成绩和验收线不变。这一步只做验证对照，后续正式重训的决定和核对办法见下文。复算命令与结果位置见[阶段 0 说明](STAGE0.md)。

### 三个数据集的 D15 诊断权重

按 [PR #7 的后续审查](https://github.com/Casey-sketch-cyber/GNNTOSNN/pull/7)，在另外两套数据上分别用四个种子运行相同的 `positive_neighbors`。诊断提交为 `e38ad098d95c549cb629eac29e02932ac4d542f5`，原版对照为 `0c695b57189e743a52334c3b32369fbbf9796e5e`。三个数据集各 4 份记录均已保留，没有按数据集取更高的那种写法。下表只列验证准确率（%），差值为百分点。

| 数据集及记录 | 原版均值 | D15 均值 | 差值 | D15 种子 0、1、2、3 的验证分数 |
| --- | ---: | ---: | ---: | --- |
| [CIFAR10-SP](../results/stage0/diagnostics/paired_validation.json) | 69.390 | 70.110 | +0.720 | 70.56、69.70、70.18、70.00 |
| [MNIST-SP](../results/stage0/diagnostics/paired_mnistsp.json) | 98.145 | 98.190 | +0.045 | 98.10、98.22、98.20、98.24 |
| [MNIST-75](../results/stage0/diagnostics/paired_mnist75.json) | 98.545 | 98.665 | +0.120 | 98.72、98.50、98.74、98.70 |

[12 份诊断记录](../results/stage0/diagnostics/positive_neighbors/)分别核对了配置、种子、权重哈希、断点、学习率、验证选轮和复算分数。另在固定合成图上复查 [CIFAR10-SP](../results/stage0/diagnostics/positive_neighbors_checks.json)、[MNIST-SP](../results/stage0/diagnostics/positive_mnistsp_checks.json)、[MNIST-75](../results/stage0/diagnostics/positive_mnist75_checks.json) 的 U6、U7。最大拆分误差低于 6.83×10⁻¹³，T=1024 最大输出误差低于 2.61×10⁻⁴，每次增加四倍时间步后误差比均低于 0.173。手写数字的对照只为统一准备候选权重，不设置筛选门槛。这 12 份诊断权重均未使用测试集。

### 正式重训采用的写法

负责人已确认三套 GIN+ 统一使用 D15，并明确从头重训 12 次。历史诊断权重继续保留，不作正式测试。上面的原版结果和全部对照均不覆盖。固定取新版 GIN+ 的四种子均值，不按数据集或种子在两个版本之间择优。

[跨版本测试](../tests/test_d15.py)直接从原训练提交和诊断提交读取代码。三套配置在固定合成数据上用 CPU 分别训练两轮，逐张量核对末轮及选中权重。另对照原版其余五个网络的 13 个配置，固定小图输出逐位一致。[U4](../tests/test_teachers.py) 用全零边特征的官方层组装五层网络，验证 D15 输出和梯度。原作论文中无边特征消融的实际代码仍未核实。

### 正式重训后的验证差异

CIFAR10-SP 的 [D15](../results/stage0/d15/teachers/cifar10-sp/gin_plus/) 验证均值为 69.93%，比[原版](../results/stage0/teachers/cifar10-sp/gin_plus/)高 0.54 个百分点（两组各四次，按独立样本计算的标准误为 0.30 个百分点），不足以断言 D15 显著提高精度。
GPU 上同种子重训未得到相同权重，种子 0 的最佳验证精度分别为 [70.56%](../results/stage0/diagnostics/positive_neighbors/cifar10-sp/gin_plus/seed0.json) 和 [69.60%](../results/stage0/d15/teachers/cifar10-sp/gin_plus/seed0.json)。
