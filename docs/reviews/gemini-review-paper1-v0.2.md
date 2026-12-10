# 论文一方案 v0.2 审阅与事实核实报告（Gemini）

- **审阅对象**：`docs/PROPOSAL.md`（v0.2，2026-12-09）
- **审阅人**：Gemini（独立检索与源码级核实）
- **日期**：2026-12-09
- **核实范围**：任务 01 全部核实项（V1–V9）及 `docs/PROPOSAL.md` 逐节审阅。所有论文数字、表号、架构细节、代码许可证与 2026-11-16 后文献排查均通过一手 PDF、官方源码仓库、OpenAlex API、arXiv API 与 GitHub API 独立打开核验。
- **表述约定**：文中严格区分**【事实】**（已打开一手出处核实）、**【判断】**（基于证据的分析与建议）与**【未知】**（检索不到或未公开的内容）。

---

## 一、核心发现速览（重点提请负责人与 Claude 关注）

在推进到 v1.0 和阶段 0 代码前，本次独立核实发现 **6 个会实质影响方案设计与实验成败的关键点**：

1. **【事实】直接训练的超像素脉冲 GNN 不止 SpikingGCN 一篇，新检出 3 篇直接相关工作（V3）**：
   - `Xu 等 (arXiv:2407.20508, 2024)` 在 **Benchmarking GNNs MNIST 与 CIFAR10 超像素**上用完全相同的 4 层 146 维 GCN 结构直接训练了 `GC-SNN`（MNIST `92.76%`、CIFAR10 `51.75%`）；
   - `Yin 等 (ASPAI 2023 / arXiv:2403.17040)` 在 **Benchmarking MNIST 超像素**上报告了 `SpikingGCN`（`92.318%`, $T=8$）与 `SpikingGAT`（`95.483%`, $T=8$）；
   - `CSGO (Fan 等, arXiv:2404.01897v3, 2026)` 在 **MNIST 75 超像素**上用 SNN + Graph ODE 达到 `98.82% / 98.92%`（$N=8$）。
   - 同时确认 `SpikingGCN`（IJCAI 2022）的 `94.50%` 出自 **Table 6**（而非 PROPOSAL 所写 Table 5），且其官方源码 `superpixel_MNIST.ipynb` 实际加载的是**预提取的 64 维 ANN SplineCNN 图嵌入**喂给 LIF 分类头，而非端到端脉冲 GCN/GIN/MoNet。
2. **【事实】`benchmarking-gnns` 三个教师模型的源码均含“跨层有符号负激活”，单极性 IF 神经元无法直接无损转换（V1）**：
   - 三个模型首层 `embedding_h` 都是**无 ReLU 的 `nn.Linear`**（输出可正可负）；
   - 三个模型的 `residual=True` 全部加在 **ReLU 之后**（`h = h_in + ReLU(...)`），导致首层负值一路穿透全网；
   - `MoNet`（`gmm_layer.py` 第 108–109 行）更在残差之后额外加上可学习 `self.bias`，每层输出均可为负；
   - 此外，`GIN` 每层含 2 层 MLP（共 **8 个 ReLU**）+ **5 分支跨层 `SumPooling` 读出**（含无 ReLU 的第 0 层），`GCN`/`MoNet` 的 `MeanPooling` 之后还接了 **3 层带 2 个 ReLU 的 `MLPReadout`**。
3. **【事实】Benchmarking GNNs Table 7 中，图盲 `MLP` 在 MNIST/CIFAR10 超像素上全面反超 `GCN` 与 `MoNet`（V1）**：
   - Table 7 中 `MLP` 为 MNIST `95.340%` / CIFAR10 `56.340%`，而 `GCN` 仅 `90.120% / 54.142%`、`MoNet` 仅 `90.805% / 54.655%`（`GIN` 在 CIFAR10 上为 `55.255%` 也略低于 MLP）。这是极高概率被 GNN 审稿人追问的痛点，建议补充几何伪坐标版 `MoNet-Geo` 并提升 `PascalVOC-SP` 的优先级。
4. **【事实】`Degree-Quant`（ICLR 2021）已在 Benchmarking MNIST/CIFAR10 上测过 GCN/GIN，并发现超像素图的入度分布呈窄高斯而非重尾（V9）**：
   - `Degree-Quant` Section 4.1 & Fig. 9 显示，MNIST/CIFAR10 有向 8-NN 超像素图的入度分布远不如引文图/社交图长尾，因此 GIN 在超像素 W4A4 下反而比 GCN 更抗量化；
   - 且 `TopGQ`（DAC 2026）已在 GNN 免训练 PTQ 中提出“把按度数查表的节点缩放吸收进邻接矩阵 $\tilde{A}$”，与 PROPOSAL §9 的“度数影响吸收进权重”思路高度相近，必须引用、对比并突出 SNN 独有的跨时间步动态误差差异。
5. **【事实】`GraphSAGE` 不适合加入论文一（V1 / D9）**：
   - `benchmarking-gnns` 没有 `GraphSAGE-mean` 的现成配置与 Table 7 数字（默认是 `maxpool`）；且源码 `graphsage_layer.py` 第 197 行在每层强制执行非线性 L2 归一化 `F.normalize(bundle, p=2, dim=1)`，即使改 `mean` 也不属于纯 A 类线性聚合。
6. **【事实】视觉 GNN 免训练转换的空白截至 2026-12-09 仍然成立（V6），但绝大多数近年免训练转换代码仓库均无开源许可证（V5）**：
   - 2026-11-16 至 2026-12-09 新出现的转换预印本（`TPC`、`PRIME`、`LIF-Stream`）均不涉及 GNN，新脉冲图预印本（`ESHGNN`）为金融时序图直接训练；
   - V5 核查的 2024–2026 免训练转换仓库（`FTBC`、`Adaptive Calibration`、`DCGS`、`ECMT`、`Parallel Conversion`、`Inference-Scale`）均未提供 LICENSE 文件，代码阶段须按论文公式独立洁净实现，不可直接复制源码。

---

## 二、核实（V1–V9）

### V1：Benchmarking GNNs 超像素设置、MoNet 精度与 GraphSAGE-mean 现状

- **核对深度**：全文 PDF（Dwivedi 等，[JMLR Vol. 24 (43), 2023 / PDF 页眉印 JMLR 23 (2022) 1–48](https://jmlr.org/papers/volume24/22-0567/22-0567.pdf)，[arXiv:2003.00982](https://arxiv.org/abs/2003.00982)）+ 官方源码逐行核对（[`graphdeeplearning/benchmarking-gnns`](https://github.com/graphdeeplearning/benchmarking-gnns)，MIT 许可）。
- **结论（事实）**：
  1. **数据集构造与划分**（`data/superpixels.py` 第 33–151、207–226 行；`data/superpixels/prepare_superpixels_MNIST.ipynb` & `prepare_superpixels_CIFAR.ipynb`；论文 Appendix C.5 p. 29）：
     - 超像素来自 Knyazev 等（NeurIPS 2019，`bknyaz/graph_attention_pool`）用 SLIC 生成的 `.pkl`；
     - **图拓扑是有向 $k=8$ 近邻图**（不是无向图）：`use_mean_px = False`（`data/superpixels.py` 第 208 行覆盖第 207 行），仅用 2D 坐标算高斯相似度并按每行取 top-8（`compute_edges_list` 第 52–71 行），`g.add_edges(src, dsts[dsts!=src])`（第 144 行）。因此每个节点**出度恒为 8**，**入度可变且允许为 0**（例如 MNIST 首图 69 节点 552 边，CIFAR10 首图 110 节点 880 边）；
     - **节点特征**：MNIST 为 **3 维** `[mean_px, x/28, y/28]`，CIFAR10 为 **5 维** `[mean_R, mean_G, mean_B, x/32, y/32]`（pickle 中存 `float16`，`collate()` 第 291 行转 `float32`）；
     - **边权特征**：`g.edata['feat']` 存 1 维高斯坐标相似度，但 **GCN、GIN、MoNet 的 `forward(g, h, e)` 均完全不使用边特征 `e`**（`gcn_net.py` 第 37 行、`gin_net.py` 第 59 行、`mo_net.py` 第 55 行）；
     - **位置编码（LapPE）**：**全部不使用**。论文 Section E.1.3（p. 39）明确写明 MNIST、CIFAR10 和 TSP 的节点特征已包含 $\mathbb{R}^2$ 坐标，因此不需要拉普拉斯位置编码；
     - **数据划分**：MNIST 为 `55,000 train / 5,000 val / 10,000 test`，CIFAR10 为 `45,000 train / 5,000 val / 10,000 test`（取原训练集前 5,000 张作验证集，`data/superpixels.py` 第 222–223 行）；
     - **共同训练配置**（`configs/superpixels_graph_classification_*_100k.json` & `scripts/SuperPixels/script_main_superpixels_graph_classification_*_100k.sh`）：4 个随机种子 `41, 95, 12, 35`；Adam，`init_lr=0.001`，`weight_decay=0.0`，`batch_size=128`，`ReduceLROnPlateau(mode='min', factor=0.5, patience=10)`，`min_lr=1e-5`，`epochs=1000`，`max_time=12 hr`，`dropout=0.0`，`in_feat_dropout=0.0`。

  2. **GCN、GIN、MoNet 确切架构细节（源码逐行核对）**：

| 维度 | GCN (`gcn_net.py` / `gcn_layer.py`) | GIN (`gin_net.py` / `gin_layer.py`) | MoNet (`mo_net.py` / `gmm_layer.py`) |
| --- | --- | --- | --- |
| 层数 $L$ / 隐藏维 $d$ | $L=4$, $d=146$ (`out_dim=146`) | $L=4$, $d=110$ (`n_mlp_GIN=2`) | $L=4$, $d=90$ (`out_dim=90`, `kernel=3`) |
| 输入投影 `embedding_h` | `nn.Linear(in_dim, 146)`，**无 ReLU** | `nn.Linear(in_dim, 110)`，**无 ReLU** | `nn.Linear(in_dim, 90)`，**无 ReLU** |
| 自环与归一化 | `self_loop=False`；DGL `GraphConv(norm='both', allow_zero_in_degree=True)`（`gcn_layer.py` L53，按 $d_{\text{out}}^{-1/2} A d_{\text{in}}^{-1/2}$ 归一化） | 无自环；`(1+eps)*h + sum(neigh)`，`learn_eps=True`，`init_eps=0`（`gin_layer.py` L61–74） | 无自环；`aggr_type="sum"`，`K=3` 个高斯核对每条边算 $g_k(u_{ij})$ 加权求和（`gmm_layer.py` L88–98） |
| 伪坐标 | 无 | 无 | 按入度构造 `u = [1/sqrt(deg_src+1), 1/sqrt(deg_dst+1)]`（`mo_net.py` L78–84），每层过 `Linear(2,2) + Tanh`（L46, L51） |
| 批归一化（BN） | `batch_norm=True`，每层卷积后 `BatchNorm1d` | `batch_norm=True`，**每层内部 2 层 MLP 含 1 个 BN + MLP 后再接 1 个 BN**（每 GIN 层共 **2 个 BN + 2 个 ReLU**，`gin_layer.py` L78–81, L141–143） | `batch_norm=True`，高斯核求和后 `BatchNorm1d`（`gmm_layer.py` L100–101） |
| 残差与后置偏置 | `residual=True`，**加在 ReLU 之后**：`h = h_in + ReLU(BN(conv(g, h_in)))`（`gcn_layer.py` L67–74） | `residual=True`，**加在 ReLU 之后**：`h = h_in + ReLU(BN(MLP(...)))`（`gin_layer.py` L78–84） | `residual=True`，**加在 ReLU 之后，且残差后再加 `self.bias`**：`h = h_in + ReLU(BN(...)) + bias`（`gmm_layer.py` L100–109） |
| 整图读出与分类头 | `dgl.mean_nodes` + **3 层 `MLPReadout`**（`d -> d/2 -> ReLU -> d/4 -> ReLU -> 10`，`mlp_readout_layer.py` L11–24） | **5 分支跨层 `SumPooling`**：对 `h_0`（无 ReLU!）及 `h_1..h_4` 各自 `SumPooling` 后接独立 `Linear(110, 10)` 并求和（`gin_net.py` L45–77） | `dgl.mean_nodes` + **3 层 `MLPReadout`**（`90 -> 45 -> ReLU -> 22 -> ReLU -> 10`） |

  3. **Benchmarking GNNs Table 7 完整精度核实**（JMLR 论文 p. 30 Table 7，4 种子均值 ± 标准差）：

| 模型 | $L$ | MNIST 参数量 | MNIST Test Acc (%) | CIFAR10 参数量 | CIFAR10 Test Acc (%) | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| `MLP`（无图边） | 4 | 104,044 | `95.340 ± 0.138` | 104,380 | `56.340 ± 0.181` | **高于 GCN、MoNet（双集）与 GIN（CIFAR10）** |
| `vanilla GCN` | 4 | 101,365 | `90.705 ± 0.218` | 101,657 | `55.710 ± 0.381` | `dgl_builtin=False`，按入度 `fn.mean` |
| **`GCN`** | 4 | 101,365 | **`90.120 ± 0.145`** | 101,657 | **`54.142 ± 0.394`** | `dgl_builtin=True`，对称度归一化 |
| **`GIN`** | 4 | 105,434 | **`96.485 ± 0.252`** | 105,654 | **`55.255 ± 1.527`** | 跨层 `SumPooling` 读出 |
| **`MoNet`** | 4 | 104,049 | **`90.805 ± 0.032`** | 104,229 | **`54.655 ± 0.518`** | **V1 待补精度已核实**；注意 MNIST s.d. 极小 |
| `GraphSage` | 4 | 104,337 | `97.312 ± 0.097` | 104,517 | `65.767 ± 0.308` | 使用 `maxpool`（非 mean） |
| `GAT` / `GatedGCN` | 4 | 110,400 / 104,217 | `95.535` / `97.340` | 110,704 / 104,357 | `64.223` / `67.312` | 属 C 类聚合，仅作参照 |

  4. **GraphSAGE 求平均版现状（事实）**：
     - `configs/superpixels_graph_classification_GraphSage_{MNIST,CIFAR10}_100k.json`（第 34 行）与论文 Section B.1.2（p. 17）均仅使用 **`sage_aggregator = "maxpool"`**，**没有** `mean` 聚合版的现成配置文件或 Table 7 报告数字；
     - 代码 `layers/graphsage_layer.py`（第 40–41、66–67 行）虽在 `else` 分支支持 `fn.mean`，但 `NodeApply.forward`（第 197 行）与论文 Eq. (7)（p. 16）在每层都强制执行 **L2 球面归一化 `F.normalize(bundle, p=2, dim=1)`**，属非线性除法与开方运算，并非纯 A 类线性聚合。

---

### V2：MNIST 75 超像素来源、构造差异及 MoNet / SplineCNN / SpikingGCN 核实

- **核对深度**：全文 PDF（[MoNet, CVPR 2017, arXiv:1611.08402](https://arxiv.org/abs/1611.08402)；[SplineCNN, CVPR 2018, arXiv:1711.08920](https://arxiv.org/abs/1711.08920)；[SpikingGCN, IJCAI 2022 官方版](https://www.ijcai.org/proceedings/2022/0338.pdf) & [arXiv:2205.02767](https://arxiv.org/abs/2205.02767)）+ 源码核对（PyG [`mnist_superpixels.py`](https://github.com/pyg-team/pytorch_geometric/blob/master/torch_geometric/datasets/mnist_superpixels.py)、[`gnn_benchmark_dataset.py`](https://github.com/pyg-team/pytorch_geometric/blob/master/torch_geometric/datasets/gnn_benchmark_dataset.py) 及 [`ZulunZhu/SpikingGCN`](https://github.com/ZulunZhu/SpikingGCN)）。
- **结论（事实）**：
  1. **MNIST 75（PyG `MNISTSuperpixels` / MoNet 原版）与 Benchmarking MNIST 超像素的核心区别**：

| 对比维度 | MNIST 75（MoNet 2017 / PyG `MNISTSuperpixels`） | Benchmarking MNIST 超像素（Dwivedi 等 / PyG `GNNBenchmarkDataset('MNIST')`） |
| --- | --- | --- |
| 原始来源 | Monti 等（CVPR 2017 Section 5.1 p. 5）构造，PyG 打包自 `data.pyg.org/datasets/MNISTSuperpixels.zip` | Knyazev 等（NeurIPS 2019 `bknyaz/graph_attention_pool`）用 SLIC 提取，Dwivedi 等建 8-NN 图 |
| 图总数与官方划分 | 70,000 张；PyG 默认仅分 `60,000 train / 10,000 test`（无内置 val；MoNet 原文用 `55K/5K/10K`） | 70,000 张；标准三划分 `55,000 train / 5,000 val / 10,000 test` |
| 每图节点数 | **固定 75 个节点**（`mnist_superpixels.py` L51） | **变长 40–75 个节点**，均值 **~70.6**（`gnn_benchmark_dataset.py` L78） |
| 边数与连通性 | 平均 **~1,393.0 条边**（平均度 ~18.6，空间邻接图，显著更稠密，`mnist_superpixels.py` L52） | 平均 **~564.5 条有向边**（有向 $k=8$ NN，出度恒 8，`gnn_benchmark_dataset.py` L79） |
| 节点特征 | `x` 仅 **1 维**（灰度均值），2D 坐标另存于 `pos` 字段（`mnist_superpixels.py` L53） | `x` 为 **3 维**（`[mean_px, x/28, y/28]` 已拼接，`gnn_benchmark_dataset.py` L80） |

  2. **三篇代表论文在 MNIST 75 超像素上的核实数字与架构**：
     - **MoNet（Monti 等，CVPR 2017，Section 5.1 Table 2 p. 6）**：**`91.11%`**（ANN；3 层卷积 + Graclus 4× 图池化 + 25 个极坐标 $(\rho, \theta)$ 高斯核；55K/5K/10K 划分；同表 `ChebNet` 为 `75.62%`，150/300 超像素 MoNet 为 `96.75% / 97.30%`）。
     - **SplineCNN（Fey 等，CVPR 2018，Section 5.1 Table 1 & Fig. 5b p. 6）**：**`95.22%`**（ANN；`SConv(1->32) -> MaxP(4) -> SConv(32->64) -> MaxP(4) -> AvgP -> FC(128) -> FC(10)`，ELU 激活，笛卡尔相对伪坐标，B-spline 阶数 $m=1$，60K/10K 训练 20/30 epochs）。
     - **SpikingGCN（Zhu 等，IJCAI 2022，Section 3.3 **Table 6** p. 2439 / arXiv p. 6）**：**`94.50%`**（**$T=20$**，10 次运行均值）。
       - **重要勘误**：`PROPOSAL.md` §2 与 `tasks/01` V2 误记为 Table 5；经查 IJCAI 2022 与 arXiv 两版 PDF，**Table 5 是 MNIST 28×28 规则网格图（`99.35%`）**，**Table 6 才是 MNIST 75 超像素图（`94.50%`）**。
       - **重要源码核查发现**：SpikingGCN Appendix C.4（arXiv pp. 10–11）说明其超像素模型沿用 **SplineCNN 的 B-spline 卷积**作为可训练脉冲编码器（卷积 + IF + FC + LIF）；而打开官方仓库 `ZulunZhu/SpikingGCN` 的 `handcode/mnist_snn/superpixel_MNIST.ipynb`（第 31–69 行）可见，公开脚本直接 `torch.load` 预保存好的 64 维 SplineCNN 图向量（`SplineCNN_MNISTsuperpixel/training_x.pt`, shape `[60000, 64]`）送入 `model_lif_fc` 训练分类头，仓库中并未包含端到端脉冲图卷积训练脚本。

---

### V3：所有直接训练的脉冲 GNN 在超像素图像数据集上的结果

- **核对深度**：通过 OpenAlex API（追踪 SpikingGCN 全部 99 篇施引、Benchmarking GNNs 施引与 `superpixel + spiking` 检索）、arXiv API 与全网检索，并下载全文 PDF 精读了全部 4 篇命中论文。
- **结论（事实）**：除 SpikingGCN 外，**独立新检出 3 篇**在超像素图像数据集上开展直接训练脉冲 GNN 实验的工作（截至 2026-12-09 共 **4 篇**；在 PascalVOC-SP / COCO-SP 上检出 **0 篇**）：

| 工作与出处 | 超像素数据集 | 模型架构与核心机制 | 精度（%） | 时间步 $T$ | 训练设置与成本 | 开源代码与许可 |
| --- | --- | --- | --- | --- | --- | --- |
| **SpikingGCN**（Zhu 等，[IJCAI 2022](https://www.ijcai.org/proceedings/2022/0338.pdf)，`arXiv:2205.02767`，Table 6 p. 6） | MNIST 75（Monti 版） | 文中称 SplineCNN 卷积 + IF 编码器 + FC + LIF；官方 notebook 实为预提取 64 维 SplineCNN 特征 + LIF 头 | **`94.50`**（10 次均值） | `20` | 替代梯度直接训练；超像素训练耗时与显存**未报告** | [`ZulunZhu/SpikingGCN`](https://github.com/ZulunZhu/SpikingGCN)（**无 LICENSE**；缺 SplineCNN 提取脚本） |
| **SpikingGAT / SpikingGCN**（Yin, Xu, Pei, Deng，[ASPAI 2023](https://arxiv.org/abs/2403.17040)，`arXiv:2403.17040`，Table 3–4 pp. 4–5） | **Benchmarking MNIST 超像素**（55K/5K/10K，40–75 节点，8-NN） | 4 层 DGL SpikingGCN（$d=152$）与 SpikingGAT（8 头×19 维）+ 152 维 MLP；IF 神经元（$V_{\text{th}}=0.25$, 无漏电）+ 迭代脉冲消息传递 | `SpikingGCN`: **`92.318 ± 0.005`**<br>`SpikingGAT`: **`95.483 ± 0.002`** | `8` | Adam (`init_lr=1e-3, min_lr=1e-5`)，最多 500 epochs，4 种子；训练时间与显存**未报告** | **未公开** |
| **GC-SNN（STFN 扩展版）**（Xu, Yin, Wu 等，[`arXiv:2407.20508`](https://arxiv.org/abs/2407.20508)，2024 年 7 月，Table 1–4 & Table 6 pp. 17–24） | **Benchmarking MNIST 与 CIFAR10 超像素**（完全同划分与 8-NN 图） | 4 层 `GC-SNN`（$d=146$，与 Benchmarking GCN 同宽同深）+ 空间-时间特征归一化 **STFN**（Eq. 10–11，跨通道与跨全部 $T$ 步算均值方差）+ IF 神经元 + 矩形替代梯度 | MNIST: **`92.76 ± 0.00`**<br>CIFAR10: **`51.75 ± 0.01`**（比 ANN GCN 低 2.39 点） | Table 4 记 `8`（注：p. 22 正文另写基本评估用 `15`，文内存在微小不一致） | `batch_size=128`, `max_epoch=1000`, 10 次运行，硬件 4×RTX 2080Ti；超像素单次耗时/显存**未报告** | **未公开** |
| **CSGO**（Fan, Zhang, Yin 等，[`arXiv:2404.01897v3`](https://arxiv.org/abs/2404.01897)，2026-09-18 更新，Sec. 5.1 & Table 3 pp. 8–11） | MNIST 75（75 节点，55K/5K/10K） | 混合架构：一阶/二阶 SNN 脉冲编码器 + 连续时间 **Graph ODE（GraphCON）** 演化（ODE 积分本身为连续浮点） | `CSGO-1st`: **`98.82`**<br>`CSGO-2nd`: **`98.92`** | SNN 延迟 $N=8$（另含 Graph ODE 步数） | `hidden=64`, `lr=1e-3`，单卡 RTX A6000；训练耗时与显存**未报告** | **未公开** |

- **【未知】**：上述 4 篇论文均未公开超像素图上的实际 GPU 训练耗时与峰值显存（且后 3 篇均未公开代码），这反而强力支撑 `PROPOSAL.md` 中“必须用同结构在单卡 A6000 上实测直接训练成本”的设计。

---

### V4：One-Spike SNN（IEEE TETC 2025）代码公开性与对 GCN / GIN / MoNet 的适用性

- **核对深度**：全文 PDF（[`arXiv:2403.08786v1`](https://arxiv.org/abs/2403.08786) 11 页通读）+ 第一作者官方主页（[`sangwoohwang.github.io`](https://sangwoohwang.github.io/)）+ 作者 GitHub 全部公开仓库实查（`github.com/sangwoohwang`）。
- **结论（事实）**：
  1. **发表信息与节号勘误**：正式发表于 *IEEE Transactions on Emerging Topics in Computing*（DOI: [`10.1109/TETC.2024.3386893`](https://doi.org/10.1109/TETC.2024.3386893)，2024 线上首发，2025 年 Vol. 13, No. 1, pp. 162–172）。在 arXiv v1 全文中，GCN 转换位于 **Section IV-D**（pp. 8–9，Table V），而非 Section IV-C（IV-C 是 Energy Efficiency）。
  2. **代码公开性**：**未公开**。arXiv 全文、作者个人主页均无代码链接；第一作者 Sangwoo Hwang 的 GitHub 仅含 `SpikedAttention`（NeurIPS 2024）、个人主页仓库与无关项目。
  3. **方法细节能否直接用于 Benchmarking 的 GCN、GIN、MoNet？（结论：不能直接套用，需做非平凡改造，且在低 $T \le 4$ 下存在结构性局限）**：
     - **限制 1（严格要求纯 ReLU 非负激活，Section V-C1 p. 9）**：One-Spike 神经元仅模拟非负 ReLU（Eq. 3–4）。但 Benchmarking 的 GCN/GIN/MoNet 全部存在无 ReLU 的 `embedding_h` 与 ReLU 后残差（MoNet 还有残差后 `self.bias`），层间存在有符号负激活，直接套用会截断负信号。
     - **限制 2（双步拆层假设不成立，Section IV-D pp. 8–9）**：One-Spike 将 2 层 Text GCN 拆成 4 层 SNN（奇数层做 $XW$，偶数层乘 $\tilde{A}$）。但在一般视觉 GNN 中，$XW$ 在进 ReLU 前可正可负，若在 $XW$ 之后插入单极性 One-Spike 神经元等价于错误地多加了一层 ReLU；且 4 层网络拆成 8 层后叠加 3 层 `MLPReadout` 会达 11 层。
     - **限制 3（噪声脉冲与等待步 $w$ 延迟开销，Section V-C2 & Table VIII pp. 9–10）**：为抑制相位编码的假脉冲/迟脉冲，每层必须等待 $w$ 步（$Q=1.3, T=16$ 时需 $w \ge 10$），单张图端到端推理延迟为 $T + w(N_L - 1)$，11 层单图延迟超 100 拍（仅在大批量流水线吞吐下摊薄至 $T+w$）。
     - **限制 4（不适配极低时间步 $T \le 4$）**：每个隐藏神经元最多发 1 个脉冲，仅能表达 $T$ 个几何离散档位 $\{Q^{-1},\dots,Q^{-T}\}$；论文仅测 $T=16$（CIFAR/GCN）与 $T=24$（ImageNet），在 $T \le 4$ 下存在严重欠流与量化误差。
     - **限制 5（GIN 与 MoNet 算子不匹配）**：GIN 的 2 层 MLP + `(1+eps)*h + sum` + 5 分支跨层读出、MoNet 的 $K=3$ 多高斯核求和 + 后置 `bias` 均超出简单“$XW$ 后乘 $A$”的拆层范式。

---

### V5：可改到图上的免训练 ANN→SNN 转换方法（代码与许可证核查）

- **核对深度**：通过 GitHub REST API 逐库核实 `license` 字段与仓库可用性（核查日期 2026-12-09），并结合原文确认“是否真免训练（不改源架构、不重训权重）”。
- **结论（事实）**：

| 方法（出处） | 真免训练？ | 核心机理与图适配性 | 官方代码仓库 | 许可证（GitHub API 实查） |
| --- | --- | --- | --- | --- |
| **SNN Toolbox / 分位数归一化**（Rueckauer 等，Front. Neurosci. 2017） | 是 | 99.9% 分位数权重归一化 + BN 折叠；直接适配固定图 | [`NeuromorphicProcessorProject/snn_toolbox`](https://github.com/NeuromorphicProcessorProject/snn_toolbox) | **MIT** |
| **阈值平移 $\theta/(2T)$**（Deng & Gu，ICLR 2021） | 是（平移部分） | 初始膜电位/偏置偏移 $\theta/(2T)$ 消除量化截断期望偏置；几行公式可独立实现 | [`Jackn0/snn_optimal_conversion_pipeline`](https://github.com/Jackn0/snn_optimal_conversion_pipeline)（非官方实现） | **无 LICENSE** |
| **SNN Calibration / SNNC-AP**（Li 等，ICML 2021） | 是（纯 BC/LC 模式）；进阶 LP 含轻权重微调 | 逐层前向均值对齐偏置校准（BC）+ 层级阈值搜索；极易将空间均值改为图节点均值 | [`yhhhli/SNN_Calibration`](https://github.com/yhhhli/SNN_Calibration) | **MIT** |
| **SRP / COS**（Hao 等，CVPR 2023 / ICLR 2023） | **否**（依赖 QCFS 重训源网；COS 另耗 $\rho$ 步预探测） | 残余膜电位偏移校准；若无 QCFS 源网效果受限，不建议作为纯免训练主基线 | [`hzc1208/ANN2SNN_SRP`](https://github.com/hzc1208/ANN2SNN_SRP) / [`hzc1208/ANN2SNN_COS`](https://github.com/hzc1208/ANN2SNN_COS) | **无 LICENSE** |
| **FTBC**（Wu 等，ECCV 2024，`arXiv:2403.18388`） | **是** | 纯前向逐时间步通道动态偏置 $B^{(l)}(t)$；将 H×W 均值改为图节点集 $V$ 均值即可无缝移植 | [`shizukanaskytree/FTBC`](https://github.com/shizukanaskytree/FTBC) | **无 LICENSE** |
| **STA**（Jiang 等，ICLR 2024） | 是（合成数据离线拟合 UGO） | 面向 Transformer 的通用群算子；需 $T=64\sim 256$，不适合论文一低步线性 A 类 | [`ViviaHu/STA`](https://github.com/ViviaHu/STA) | **无 LICENSE** |
| **ECMT**（Huang 等，ACM MM 2024，`arXiv:2502.21193`） | **是**（多阈值分级脉冲） | 正负 $2n$ 级二次幂多阈值神经元，可原生处理有符号激活；非线性用期望补偿 | [`h-z-h-cell/Transformer-to-SNN-ECMT`](https://github.com/h-z-h-cell/Transformer-to-SNN-ECMT) | **无 LICENSE** |
| **Adaptive Calibration / AdaFire**（Wang 等，AAAI 2025 Oral，`arXiv:2412.16219`） | 是（2D/无 MaxPool 瓶颈时）；3D PointNet 改了 AvgPool 重训 | KL 灵敏度搜分层脉冲簇上限（Burst）+ 运行期 AdaFire + 偏置校准；适配 A 类图网络 | [`bic-L/burst-ann2snn`](https://github.com/bic-L/burst-ann2snn) | **无 LICENSE** |
| **Inference-Scale Conversion**（Bu 等，CVPR 2025，`arXiv:2409.03368`） | **是** | 极速通道局部阈值平衡（CLTB，单次推理级耗时）+ 延迟评估；$T$ 无关校准 | [`putshua/Inference-scale-ANN-SNN`](https://github.com/putshua/Inference-scale-ANN-SNN) | **无 LICENSE** |
| **Parallel Conversion**（Hao 等，ICML 2025，`arXiv:2412.13610`） | 部分（含免训练 `DA-QCFS` 通道贪心校准分支） | 静态输入闭式并行脉冲仿真（GPU 提速 19–38×）+ 免训练通道校准 | [`hzc1208/Parallel_Conversion`](https://github.com/hzc1208/Parallel_Conversion) | **无 LICENSE** |
| **DCGS**（Huang 等，ICML 2025，`arXiv:2503.00301`） | **是**（分级多阈值脉冲） | 差分编码分级脉冲 + 逐通道异步阈值搜索；低 $T=2\sim 4$ 极强，可处理有符号值，但硬件假设为分级脉冲 | [`h-z-h-cell/ANN-to-SNN-DCGS`](https://github.com/h-z-h-cell/ANN-to-SNN-DCGS) | **无 LICENSE** |
| **MBE**（Wang 等，AAAI 2026，`arXiv:2508.07710`） | 是 | 多基指数衰减浮点脉冲；在 $T \le 8$ 时精度雪崩，不适用极低 $T$ | **未公开** | — |
| **LIF-Stream**（Oh & Lee，[`arXiv:2611.27322`](https://arxiv.org/abs/2611.27322)，2026-11-20） | **是** | 面向连续视频/数据流的增量追踪转换框架（未来论文四/五有参考价值，非静态超像素） | [`snuhcs/LIF-Stream`](https://github.com/snuhcs/LIF-Stream) | **MIT** |
| **PRIME**（Gu 等，[`arXiv:2611.30277`](https://arxiv.org/abs/2611.30277)，2026-11-23） | **是**（多阈值并发脉冲） | 残余膜电位放大 RMPA + 硬件对齐多阈值并发脉冲，$T=2$ 覆盖 CNN/ViT/LLM | **未公开** | — |
| **TPC**（Liu 等，[`arXiv:2611.39006`](https://arxiv.org/abs/2611.39006)，2026-11-28） | **是** | 时序预测编码 + 阻尼控制防深层误差累积，覆盖 CNN/ViT/BERT/VLM | **未公开** | — |
| *（附：免训练图 PTQ 强对照）* **TopGQ**（Kwon 等，DAC 2026，[`arXiv:2608.30394`](https://arxiv.org/abs/2608.30394)） | **是（PTQ）** | 将节点激活缩放吸收进 $\tilde{A}$ + 度数索引 TopPIN 归纳泛化 | [`meowrowan/TopGQ`](https://github.com/meowrowan/TopGQ) | **无 LICENSE** |
| *（附：直接训练框架，D4）* **SpikingJelly** | — | 主流 PyTorch 脉冲直接训练库 | [`fangwei123456/spikingjelly`](https://github.com/fangwei123456/spikingjelly) | **Apache-2.0** |

- **【判断 / 合规提示】**：除 `snn_toolbox`（MIT）、`SNN_Calibration`（MIT）、`LIF-Stream`（MIT）、`SpikingJelly`（Apache-2.0）和 `Degree-Quant`（New BSD / BSD-3-Clause）外，其余 2023–2026 年转换仓库均**未附带开源许可证**（法律默认保留全部权利）。代码阶段应依据论文公式独立实现，严禁直接拷贝无许可源码。

---

### V6：2026-11-16 之后有无视觉 GNN 转换的新工作

- **核对深度**：于 **2026-12-09** 通过 OpenAlex API 排查了 `SpikingGCN`（`W4285606073`，99 条施引）、`One-Spike SNN`（`W4394842932`，36 条施引）、`Benchmarking GNNs`（`W3007332492`，1,073 条施引）的施引列表，并以 `from_publication_date:2026-11-16` 全局检索 `spiking+graph`（55 条）、`ANN-to-SNN`（27 条）、`SNN conversion`（8 条），同步检索 arXiv API（`ti:spiking AND (ti:graph OR ti:GCN OR ti:GNN)`，56 条）并下载 4 篇最相关新预印本 PDF 核验正文。
- **结论（事实）**：**未找到** 2026-11-16 至 2026-12-09 之间发表或预印的任何**视觉 GNN（或超像素图）免训练 ANN→SNN 转换**工作。论文一的核心空白表述依然成立。
- **核查并排除的 2026-11-16 后最新相关文献**：
  1. `ESHGNN`（Tan 等，[`arXiv:2612.08878`](https://arxiv.org/abs/2612.08878)，2026-12-05）：金融资产定价异构时序图上的直接训练脉冲 GNN，非视觉、非转换。
  2. `TPC`（Liu 等，[`arXiv:2611.39006`](https://arxiv.org/abs/2611.39006)，2026-11-28）、`PRIME`（Gu 等，[`arXiv:2611.30277`](https://arxiv.org/abs/2611.30277)，2026-11-23）、`LIF-Stream`（Oh & Lee，[`arXiv:2611.27322`](https://arxiv.org/abs/2611.27322)，2026-11-20）：三篇均为最新免训练 ANN→SNN 转换预印本，全文核验均只测 CNN / ViT / LLM / 视频流，**均不含 GNN 或超像素图实验**。
  3. `Brain-Inspired Graph Learning`（Yin 等，*Mathematics* 2026-11-17，DOI `10.3390/math14224228`）：引用了 SpikingGCN 的类脑图学习综述，非转换工作。
  4. `DeNA-SGN`（Das 等，[`arXiv:2611.14775v2`](https://arxiv.org/abs/2611.14775)，2026-11-17 更新）：二值特征硬阈值 STE 训练后编译至 SuperNeuroMAT 电路，面向引文/共购图，非预训练视觉 GNN 免训练转换。

---

### V7：能耗常数（Horowitz ISSCC 2014）与 SNN 计数口径

- **核对深度**：直接打开并**目视核对了 Mark Horowitz 原文 5 页 PDF**（*1.1 Computing's Energy Problem (and what we can do about it)*，IEEE ISSCC 2014 Digest of Technical Papers，pp. 10–14，DOI: `10.1109/ISSCC.2014.6757323`，重点核对 **p. 14 Figure 1.1.9** 与 pp. 11–12 Section 5–6），同时交叉核验了 One-Spike SNN（Eq. 6 & Sec. V-A）、Yan 等（IEEE TCAD 2026，`arXiv:2409.08290`）与 Bhattacharjee 等（ICASSP 2024，`arXiv:2309.03388`）。
- **结论（事实）**：
  1. **Horowitz（ISSCC 2014，p. 14 Fig. 1.1.9，45nm CMOS, 0.9V）原始数值逐项核实**：

| 运算 / 存储操作 | 位宽 / 规格 | 原文能耗 | 推导的 MAC / 备注 |
| --- | --- | --- | --- |
| `Int Add` | 8 bit | **`0.03 pJ`** | — |
| `Int Add` | 32 bit | **`0.1 pJ`** | 常见 INT8 GEMM 使用 32-bit 累加器 |
| `Int Mult` | 8 bit | **`0.2 pJ`** | **INT8 MAC**：8b 累加 = `0.2 + 0.03 = 0.23 pJ`；**32b 累加 = `0.2 + 0.1 = 0.30 pJ`** |
| `Int Mult` | 32 bit | **`3.1 pJ`** | INT32 MAC = `3.1 + 0.1 = 3.2 pJ` |
| `FP Add (FAdd)` | 16 bit / 32 bit | `0.4 pJ` / **`0.9 pJ`** | **FP32 AC = `0.9 pJ`** |
| `FP Mult (FMult)` | 16 bit / 32 bit | `1.1 pJ` / **`3.7 pJ`** | **FP32 MAC = `3.7 + 0.9 = 4.6 pJ`**（`4.6 / 0.9 = 5.11×`） |
| `Cache (64bit)` | 8KB / 32KB / 1MB | `10 pJ` / `20 pJ` / `100 pJ` | 8KB SRAM 读 64b 是 INT8 Mult 的 50×、FP32 AC 的 11× |
| `DRAM (64bit)` | 片外主存 | `1.3–2.6 nJ` | 约为 FP32 MAC 的 280–565× |
| 单条顺序处理器指令 | 整体开销 | `70 pJ`（I-Cache `25 pJ` + RegFile `6 pJ` + Control/Add） | p. 11 Sec. 6 & p. 14 Fig. 1.1.9 |

  - **细节纠偏**：原表**没有独立的 MAC 行**，`4.6 pJ` 与 `0.23 pJ`（或 `0.30 pJ`）均为 `Mult + Add` 推导值；另注意 One-Spike SNN Section V-A（p. 9）把 INT8 MAC 误写成了 `0.2 pJ`（漏加了 `0.03 pJ`），论文一不要沿用该笔误。

  2. **SNN 常用计数口径与 GNN 专属补充**：
     - **事件驱动（稀疏）SOP**：$\text{SOP}_l^{\text{event}} = \text{FLOPs}_l \times \text{fr}_{l-1} \times T$（其中 $\text{fr}_{l-1}$ 为层 $l$ 输入神经元的单步平均发放率，$\text{FLOPs}_l$ 按 1 次 MAC = 1 FLOP 计数）；
     - **静态（最坏）SOP**：$\text{SOP}_l^{\text{static}} = \text{FLOPs}_l \times T$；
     - **第一层静态直接输入编码规则**（主流 SNN 论文共识）：第一层输入为实数特征而非二值脉冲，必须按 **MAC** 计费；且对于静态图，第一层 `embedding_h(x)` 只须计算 **1 次**（不乘 $T$）；
     - **GNN 专属算子计费口径（重要补充）**：一层 GNN 包含**节点线性投影**（$N d_{\text{in}} d_{\text{out}}$）与**邻域聚合**（$|E| d$）两步。
       - **GIN**：边权恒为 1，$(1+\epsilon) S_i + \sum_j S_j$ 经线性层 $W$ 可按事件驱动纯 AC 实现；
       - **GCN**：在 Benchmarking 有向 8-NN 图上，所有节点出度恒为 8（$d_{\text{out}}^{-1/2} = 1/\sqrt{8}$ 可直接折进权重 $W$），入度归一化因子 $d_{\text{in}}(i)^{-1/2}$ 只依赖目标节点 $i$（可折进节点 $i$ 的发放阈值 $\theta_i \leftarrow \theta\sqrt{d_{\text{in}}(i)}$），因此亦可实现**纯 AC 无乘法聚合**；
       - **MoNet**：每条边有连续高斯核权重 $g_k(u_{ij})$（$k=1,2,3$），若先算 $Z_k^{(t)} = S^{(t)} W_k$（纯 AC）再按边乘 $g_k(u_{ij})$，则后一步聚合须按 **$|E|\cdot K \cdot d$ 次 MAC**（而非 AC）如实计费。
     - **访存与同位宽公平性**：Horowitz 表本身已说明 64-bit SRAM 访存（`10–100 pJ`）远大于算术能耗；Yan 等（IEEE TCAD 2026）与 Bhattacharjee 等（ICASSP 2024）指出，SNN 每时间步读写膜电位与图邻接表不规则索引访存往往吞噬算术红利。同时，除“FP32-SNN vs FP32-ANN”和“FP32-SNN vs INT8-QNN”外，**应增加“INT8 权重 SNN（INT32 累加 `0.1 pJ` 或 INT8 累加 `0.03 pJ`）vs INT8-QNN（`0.30 pJ` / `0.23 pJ`）”的同位宽算术参照**。

---

### V8：LRGB 的 PascalVOC-SP 与 COCO-SP（构造、规模、任务、GCN 基线、许可）

- **核对深度**：全文 PDF（Dwivedi 等，NeurIPS 2022 Datasets and Benchmarks Track，[`arXiv:2206.08164v4`](https://arxiv.org/abs/2206.08164)）+ 官方源码仓库（[`vijaydwivedi75/lrgb`](https://github.com/vijaydwivedi75/lrgb)，核对了 `LICENSE` 及 `configs/GCN/{voc,coco}superpixels-GCN.yaml`）。
- **结论（事实）**：

| 维度 | `PascalVOC-SP` | `COCO-SP` | 出处 |
| --- | --- | --- | --- |
| 源图像与许可 | Pascal VOC 2011（SBD 语义边界标注）；**Custom License**（遵守 Flickr 条款） | MS COCO；**CC BY 4.0**（仓库代码 **MIT**） | Sec. 3.1–3.2, Table A.4 p. 18, `lrgb/LICENSE` |
| 超像素与建图 | SLIC（默认 `compactness=30`，上限 500 节点）+ **`rag-boundary` 区域边界邻接图**（共享边界才连边，度数自然变化；可选 `coo` / `coo-feat` 8-NN） | 同左 | Sec. 3.1–3.2 pp. 4–5, Appendix A.1 p. 16 |
| 任务与指标 | **21 类归纳式逐节点分类**（语义分割），指标为 **macro F1**（无整图池化） | **81 类归纳式逐节点分类**，指标为 **macro F1** | Table 1 p. 2, Sec. 3.1–3.2 |
| 节点/边特征 | 节点 **14 维**（RGB 的 mean/std/max/min 12 维 + 质心 2D 坐标）；边 **2 维**（边界 Sobel 均值 + 像素数） | 同左 | Table 1 p. 2, Sec. 3.1 p. 5 |
| 数据规模与划分 | **11,355 图**（`8,498 / 1,428 / 1,429`），总节点 **544 万**，均 **479.40 节点**，平均度 **5.65**，均 2,710.48 边，均直径 27.62 | **123,286 图**（`113,286 / 5,000 / 5,000`），总节点 **5,879 万**，均 **476.88 节点**，平均度 **5.65**，均 2,693.67 边，均直径 27.39 | Table 2 p. 2, Sec. 3.1–3.2 pp. 5–6 |
| GCN 官方设置 | `L=8`, `d=220`, `~496k` 参数，BatchNorm, ReLU, `stage_type=stack`（无残差）, 3 层 post-MP 头, `weighted_cross_entropy`, `bs=32`, 4 种子 | `L=8`, `d=220`, `~509k` 参数，余同左（500 epochs） | Table C.1 p. 22, `configs/GCN/*.yaml` |
| GCN 基线成绩（Table 3, rag-boundary SLIC 30） | **Test Macro F1 = `0.1268 ± 0.0060`**（对照：`GCNII 0.1698`, `GINE 0.1265`, `GatedGCN 0.2873`, `SAN+LapPE 0.3230`） | **Test Macro F1 = `0.0841 ± 0.0010`**（对照：`GCNII 0.1404`, `GINE 0.1339`, `GatedGCN 0.2641`, `Transformer+LapPE 0.2618`） | Table 3 p. 8, Table A.2 p. 17 |

- **【判断】**：LRGB v4 脚注 4（p. 8）还特别引述了 Tönshoff 等（2023）对 LRGB 基线的重评（加残差与合理正则后 GCN 可显著高于 `0.1268`）。`PascalVOC-SP` 规模适中（1.1 万图）、自然图像、真实可变度图且无整图读出，**非常适合作为论文一的强补强**；而 `COCO-SP` 规模大 11 倍（5,879 万节点），在单卡 A6000 上连教师和直接训练成本都很重，建议舍弃。

---

### V9：Degree-Quant（ICLR 2021）在 MNIST / CIFAR10 超像素上的评测、结论与数字

- **核对深度**：全文 PDF（Tailor, Fernandez-Marques, Lane，ICLR 2021，[`arXiv:2008.05000v3`](https://arxiv.org/abs/2008.05000) 22 页通读）+ 官方仓库（[`camlsys/degree-quant`](https://github.com/camlsys/degree-quant)，**New BSD / BSD-3-Clause 许可**）。
- **结论（事实）**：
  1. **是否评测了 MNIST、CIFAR10 超像素的 GCN、GIN？**：**是！** 论文 Table 1（p. 6）、Table 2（p. 7）、Table 5–6（p. 12）在 **Benchmarking GNNs 的 MNIST 与 CIFAR10 超像素**上完整评测了 4 层 GCN（$d=146$, ~104K 参数）、4 层 GAT 与 4 层 GIN（$d=110$, ~105K 参数），全部取 10 次运行均值，使用 PyG 复现。
  2. **确切数字（Table 2, p. 7，Test Acc %）**：

| 方案（量化位宽） | MNIST-SP GCN | MNIST-SP GIN | CIFAR10-SP GCN | CIFAR10-SP GIN |
| --- | --- | --- | --- | --- |
| Ref FP32（Dwivedi 2020） | `90.0 ± 0.2` | `93.9 ± 0.6` | `54.5 ± 0.1` | `53.3 ± 3.7` |
| Ours FP32（DQ 调参后） | `90.9 ± 0.4` | `96.4 ± 0.4` | `58.4 ± 0.5` | `57.4 ± 0.7` |
| QAT (`W8A8`) | `90.9 ± 0.2` | `96.7 ± 0.2` | `56.4 ± 0.5` | `52.4 ± 1.2` |
| **DQ (`W8A8`)** | **`90.9 ± 0.2`** | **`96.6 ± 0.1`** | **`56.3 ± 0.1`** | **`55.5 ± 0.6`** |
| QAT (`W4A4`) | `70.6 ± 2.4` | `91.0 ± 0.6` | `38.1 ± 1.6` | `45.6 ± 3.6` |
| nQAT (`W4A4`) | `70.9 ± 1.5` | `91.3 ± 0.5` | `40.1 ± 0.7` | `48.7 ± 1.7` |
| **DQ (`W4A4`)** | **`84.4 ± 1.3`** (+13.5) | **`95.5 ± 0.4`** (+4.2) | **`51.1 ± 0.7`** (+11.0) | **`50.7 ± 1.6`** (+2.0) |

  3. **关于高入度节点的理论与超像素特异性结论（对论文一极重要！）**：
     - **一般理论（Section 3.1, p. 4 & Fig. 3）**：设节点入度为 $n$，聚合输出均值与方差对 **GIN 按 $O(n)$ 增长**、对 **GCN 按 $O(\sqrt{n})$ 增长**、对 **GAT 为 $O(1)$**。少数高入度离群节点会拉宽全局量化范围 $[q_{\min}, q_{\max}]$，压缩大量低度节点的量化分辨率，并经由 $y_{\text{GIN}}$ 和 $h_j$ 污染权重梯度；为此 DQ 在训练期按入度排名概率 $p_i \in [p_{\min}, p_{\max}]$ 随机保护高度数节点维持 FP32，并用 0.1% 百分位截断替代 min-max（测试期全部撤去保护以低比特推理）。
     - **超像素图的特殊例外（Section 4.1 p. 6 & Fig. 9 p. 16）**：作者明确指出，虽然在重尾图（Cora/CiteSeer/REDDIT-BINARY）上 GIN 在 W4A4 下掉点最惨，**但在 MNIST 与 CIFAR10 超像素上却相反——因为超像素 8-NN 图的入度分布近似高斯分布（非重尾，见 Fig. 9），GIN 对低比特噪声的耐受度反而高于 GCN**（W4A4 下 DQ-GIN 在 MNIST 仅掉 0.9 点，而 DQ-GCN 掉 6.5 点、朴素 QAT-GCN 更是暴跌 20.3 点！）。
     - **变节点数读出误差（Appendix A.4 p. 14）**：作者亦指出图分类任务中各图节点数不同，会导致最终图汇总（summarization）层的激活呈现更明显的长尾分布，百分位截断在汇总层尤为关键。

---

## 三、审阅意见（逐节审阅 `docs/PROPOSAL.md` v0.2）

### 意见 1（§2 空白与靶子）：事实表号勘误、补齐漏掉的 3 篇超像素直接训练工作，并精准化对 SpikingGCN 的回应口径

- **对应节号**：§2（第 20–34 行）
- **问题是什么**：
  1. SpikingGCN 在 MNIST 75 上的 `94.50%` 错标为 `Table 5`（实为 **Table 6**）；
  2. 文中暗示超像素图上的直接训练脉冲 GNN 只有 SpikingGCN 一篇，遗漏了 V3 检出的 `Xu 等 (arXiv:2407.20508)`、`Yin 等 (ASPAI 2023)` 与 `CSGO (arXiv:2404.01897v3)`；
  3. 对 SpikingGCN 附录 A 的概括（“断言转换路线的算子不兼容、精度不如直接训练”）略显夸大，原文是对任意预训练 ANN 自动转换的泛化评论（引 Rueckauer 2017），未专门针对 GNN 证明不可行；且未披露 SpikingGCN 超像素实验依赖 SplineCNN 嵌入（而非 GCN/GIN/MoNet）。
- **建议怎么改**：
  - 将 `Table 5` 更正为 `Table 6`；
  - 在 §2 相关工作表中补入 `Xu 等 (2024)`（Benchmarking MNIST/CIFAR10 直接训练 `GC-SNN`）、`Yin 等 (2023)` 与 `CSGO (2026)`，明确“直接训练阵营已有多篇超像素工作，但**免训练转换仍为零**”；
  - 精准化表述为“SpikingGCN 附录 A 以算子不兼容与精度劣势为由放弃全自动转换路线；我们在其评测的 MNIST 75 及更标准的 Benchmarking 超像素集上，正面证明免训练转换不仅可行，且在精度与成本上极具竞争力”，并诚实交代其超像素实现采用 SplineCNN 编码器。
- **依据**：V2、V3 全文 PDF 与 `ZulunZhu/SpikingGCN` 源码核实。

---

### 意见 2（§3–§4 范围与教师模型）：A 类公式过度简化，忽略了源码中的“跨层有符号负激活”与复杂读出链路

- **对应节号**：§3（第 35–48 行）、§4（第 50–65 行）
- **问题是什么**：
  1. §3 公式 $h_i^{(l+1)}=\sigma(\sum w_{ij} W^{(l)} h_j^{(l)}+b^{(l)})$ 隐含“层间特征经 ReLU 后非负”的前提，但 V1 源码核查证实三个 Benchmarking 教师**全部破坏了这一前提**：① `embedding_h` 为无 ReLU 线性层，输出有符号实数；② `residual=True` 加在 ReLU **之后**，负分量穿透全部 4 层；③ MoNet 还有残差后 `self.bias` 且聚合是 $K=3$ 个高斯核与 3 组线性变换的求和（非单一标量边权 $w_{ij}$）；
  2. §4 对三个模型的深度与读出描述不完整：GIN 实际含 **8 个 ReLU 层** + **5 分支跨层 `SumPooling` 读出**（含无 ReLU 的 $h^{(0)}$）；GCN/MoNet 的 `MeanPooling` 后还接了 **3 层带 2 个 ReLU 的 `MLPReadout`**；
  3. §4 引用 Benchmarking GNNs 为 `JMLR 2022`，虽与 PDF 页眉一致，但 JMLR 官目录与仓库 README 归档为 `JMLR 2023 (Vol. 24)`，需统一引文口径；
  4. §4 未披露 Benchmarking Table 7 中**图盲 `MLP`（MNIST 95.34% / CIFAR10 56.34%）高于 GCN（90.12% / 54.14%）与 MoNet（90.81% / 54.66%）**的事实。
- **建议怎么改**：
  - 在 §3 中明确定义 A 类聚合的完整算子形式（允许固定多核加权 $\sum_{k=1}^K w_{ij}^{(k)} W_k h_j$、BN、ReLU 后残差与有符号首层投影），把“有符号残差/后置偏置如何脉冲化”升格为阶段 0 前必须冻结的架构规范（见 `DISCUSSION.md` 新增 D12）；
  - 在 §4 表格中补齐 MoNet Table 7 精度（`90.805±0.032%` / `54.655±0.518%`），并列明三个模型的真实算子清单（`embedding_h`、ReLU 数、残差位置、读出结构）及 `MLP` 参照行；
  - **强烈建议增加一个几何伪坐标版 `MoNet-Geo`**（$u_{ij} = p_j - p_i$，严格符合 T1 固定拓扑 + A 类线性加权且忠实于 MoNet CVPR 2017 图像设定），解决原版度数伪坐标 MoNet 在视觉超像素上弱于 MLP 的尴尬（见新增 D14）。
- **依据**：V1 对 `benchmarking-gnns` 源码与 Table 7 的逐行核实。

---

### 意见 3（§5 数据集）：细化建图方向描述、重新定位 MNIST 75，并强烈建议提升 `PascalVOC-SP` 优先级、剔除 `COCO-SP`

- **对应节号**：§5（第 66–80 行）
- **问题是什么**：
  1. §5 未说明 Benchmarking MNIST/CIFAR10 是**有向** $k=8$ 近邻图（出度恒 8、入度可变且可为 0），若阶段 0 误建成无向图会导致模型精度和入度特性全部走样；
  2. §5（及 D3）称 MNIST 75 是“唯一能与已发表直接训练比较的数据集”，V3 已证明该前提不成立（Xu 等 2024 和 Yin 等 2023 已在 Benchmarking MNIST/CIFAR10 报告了直接训练结果）；且 PyG `MNISTSuperpixels` 默认无验证集、`x` 仅 1 维不含坐标，方案未写清使用规范；
  3. 仅靠 MNIST/CIFAR10 超像素面临双重审稿风险：① 图像小、易被批“玩具基准”；② Degree-Quant（Fig. 9）已证实其 8-NN 图入度分布过窄（近似高斯），难以充分凸显图结构不均匀性；
  4. P2 把 `PascalVOC-SP` 和 `COCO-SP` 并列为“有余力再做”，但两者体量相差 11 倍（`COCO-SP` 5,879 万节点在单卡 A6000 上极难完成全量直接训练对照）。
- **建议怎么改**：
  - 在 §5 中明确 Benchmarking 超像素为**有向 $k=8$ 近邻图**，写清节点特征维度（MNIST 3 维、CIFAR10 5 维）与验证集切分（前 5,000 张）；
  - 保留 **MNIST 75（P1）** 用于正面回应 SpikingGCN 与对比 CSGO，但必须写死统一协议：固定种子划分为 `55K/5K/10K`，明确 GCN/GIN 节点特征拼接 `[x, pos]`（3 维）而 MoNet 使用 `pos` 相对伪坐标，与 Benchmarking MNIST 严格分表报告；
  - **将 `PascalVOC-SP` 从 P2 提升为 P1.5（强推荐主扩展集），明确剔除 `COCO-SP`**：`PascalVOC-SP` 仅 11,355 张自然照片图、采用真实可变度 `rag-boundary` 图（平均 479.4 节点、8 层深）、21 类逐节点语义分割（无整图读出，恰好与 P0 形成对比），单张 A6000 完全可承载，能一举化解“玩具小图”和“窄度数分布”两大审稿软肋；
  - 其余同类超像素数据集（Fashion-MNIST-SP、SVHN-SP、MoNet 150/300）缺乏公认 GNN 基准表或信息增量有限，不建议加入。
- **依据**：V1、V2、V3、V8、V9 核实结果。

---

### 意见 4（§6–§7 价值、对比对象与公平性）：补齐四大遗漏对比与四处隐蔽公平性陷阱

- **对应节号**：§6（第 81–117 行）、§7（第 118–126 行）
- **问题是什么**：
  1. **价值维度**：四个维度之外，建议显式突出“**零架构改动 / 即插即用兼容性**”（与 Lan 2023、Adaptive Calibration 2025 改 MaxPool、PMSM 2025 改 PQA 重训、Degree-Quant 做 QAT 重训划清界限）；
  2. **遗漏的关键对比对象**：
     - 直接训练漏了 `Xu 等 (2024)`、`Yin 等 (2023)`、`CSGO (2026)`；
     - 量化对照只写朴素 PTQ 和需重训的 QAT（`Degree-Quant`），漏掉了 **2026 年最强免训练 GNN PTQ `TopGQ`（DAC 2026）**；
     - 现有转换基线偏老（2015–2021 + One-Spike），缺少 2024–2025 纯免训练代表（如 `FTBC` ECCV 2024、`Inference-Scale` CVPR 2025）；
  3. **四个公平性陷阱**：
     - **获得成本口径**：若只写“转换几分钟 vs 直接训练几小时”，审稿人必问“教师训练时间怎么不算？”；
     - **直接训练弱基线风险**：若自训直接训练不加良好调参与规范化（如 `SpikingJelly` + 合适替代梯度/BN/学习率），易被质疑故意压低对手；
     - **One-Spike 隐性延迟**：One-Spike 每层需等待步 $w$（单图延迟 $T+w(N_L-1)$），且不支持有符号残差与 $T \le 4$，需公正说明适配细节与真实总延迟；
     - **能耗口径漏项与位宽错位**：① 第一层直接电流输入须按 **1 次 FP32 MAC** 计费（不乘 $T$，也不算 AC）；② MoNet 的连续高斯边权聚合若放在 $SW_k$ 之后须按 **MAC** 计费，而 GCN 在有向 8-NN 图上可借出度恒定与目标入度吸收进阈值实现纯 AC；③ 拿 **FP32 权重 SNN (`0.9 pJ`)** 对比 **INT8 QNN (`0.23/0.30 pJ`)** 存在位宽错位，应补充 **INT8 权重 SNN（`0.03/0.10 pJ`）vs INT8 QNN** 的同位宽参照。
- **建议怎么改**：
  - §6.2 成本表强制双口径报告：**（a）复用已有教师的边际转换成本**，与 **（b）从零开始包含教师训练的总成本——并展示“1 次教师训练可免训练生成 $T \in \{1,2,4,8,16,32\}$ 多档延迟模型，而直接训练每个 $T$ 均需重训”的摊销曲线**；
  - §6.4 写死 GNN 专属 SOP 公式（显式拆出首层静态 MAC、节点线性层 AC、边聚合 AC/MAC 与读出层开销），补齐三参照体系（FP32-SNN vs FP32-ANN、FP32-SNN vs INT8-QNN、INT8-SNN vs INT8-QNN），并给出膜电位与边表访存的定量讨论；
  - §7 增补 `Xu 等 (2024)` / `Yin 等 (2023)` / `CSGO (2026)`、`TopGQ (DAC 2026)`、`FTBC (ECCV 2024)` 与 `Inference-Scale (CVPR 2025)`；将纯二值脉冲与带符号三值/脉冲簇/分级脉冲分栏对比。
- **依据**：V3、V4、V5、V7 核实结果及 Yan 等（IEEE TCAD 2026）、Bhattacharjee 等（ICASSP 2024）。

---

### 意见 5（§8–§9 研究问题与方法候选）：排查与已有工作的重叠，补齐源码暴露的真实核心误差源

- **对应节号**：§8（第 127–135 行）、§9（第 136–144 行）
- **问题是什么**：
  1. **哪些已被已有工作研究或部分解决？**
     - “高入度节点放大聚合方差与误差”：`Degree-Quant`（ICLR 2021 Sec. 3.1）已推导 GIN $O(n)$ / GCN $O(\sqrt{n})$，且**实证超像素 8-NN 图呈窄高斯入度分布**，GIN 在超像素上并非最脆；
     - “将度数/节点缩放因子吸收进邻接矩阵/权重”：**`TopGQ`（DAC 2026）** 已在 GNN 免训练 PTQ 中系统提出该机制并用度数索引 `TopPIN` 推广至未见图，与 §9 第一条候选高度重叠；
     - “率编码 IF 逼近 GCN 的度数-层数理论界”：**`SpikeGCL`（ICLR 2024 Appendix A Theorem 1）** 已推导出 $(\nu\sqrt{1+D})^L/(T\sqrt{T})$ 上界；
     - “$\theta/(2T)$ 偏移”与“少样本逐层偏置校准”：`Deng & Gu (2021)`、`SNN Calibration (2021)`、`FTBC (2024)` 已成熟；
  2. **RQ2 漏掉了源码中极可能占大头的三个误差来源**：
     - **有符号首层投影、ReLU 后残差与 MoNet 后置偏置截断误差**（若用单极性 IF 会首先爆雷）；
     - **GIN 的深度翻倍（8 个 ReLU）与 5 分支跨层读出相位错位**（$h^{(0)}$ 无延迟，$h^{(4)}$ 经过 8 层延迟，在 $T \le 4$ 下跨分支尺度与首脉冲时延严重失配）；
     - **GCN/MoNet 的 `MeanPooling` 之后还有 2 层 ReLU 的 `MLPReadout`**——§9 设想“输出层读膜电位”只能消除最后一层 Linear 的脉冲化误差，**完全绕不开 `MeanPooling`（乘以随图变化的 $1/N$）进入 `MLPReadout` 隐层时的误差**！
- **建议怎么改**：
  - 扩充 RQ2 误差分解清单，在阶段 1 体检中将误差正交拆解为五项：**① 有符号残差/偏置误差、② 节点入度耦合的动态时序不均匀性误差（不同步 $t$ 邻居脉冲数波动——这是 SNN 区别于静态 PTQ/TopGQ 的真正图论新意！）、③ 层间延迟与 GIN 跨分支相位失配、④ 变节点数读出（`MeanPooling` 后接 MLP vs `SumPooling` 尺度漂移）、⑤ 边权近似误差（MoNet 多核）**；
  - §9 候选方案中，若设计度数感知阈值/归一化，须明确引用并区分 `Degree-Quant`、`TopGQ` 与 `SpikeGCL`，切入点聚焦于**跨时间步脉冲到达不均匀性与节点入度的耦合**（例如动态入度感知膜电位初始化/偏置校正，或利用 Benchmarking GCN 出度恒定特点做无损阈值吸收），而非照搬静态 PTQ 的单步缩放。
- **依据**：V1、V5、V9 及 `SpikeGCL`（ICLR 2024 Appendix A）、`TopGQ`（DAC 2026）。

---

### 意见 6（§10–§12 判据、算力估计与风险）：修正易触发“假失败”的 G0/G2 阈值，补入 6 项遗漏工程与审稿风险

- **对应节号**：§10（第 145–162 行）、§11（第 163–171 行）、§12（第 172–182 行）
- **问题是什么**：
  1. **G0 阈值过严且双侧不合理**：MoNet 在 MNIST 的标准差仅有 `0.032%`，换用 PyG / 新版 PyTorch 复现几乎必然偏离超 `0.032%`；且若复现精度**高于** Table 7 超过 1 个标准差（如 Degree-Quant 在 CIFAR10 上复现 GCN 达 `58.4%` 高于 Table 7 的 `54.14%`），按原字面居然算“不通过”；
  2. **G2 阈值在强基线下可能数学不可达**：若引入 `SNN Calibration` + `FTBC` + 有符号残差处理后，最好现有基线在 $T=4$ 上距离教师本身就不到 1 个点，则“再平均提升 ≥ 1 个点”在数学上不可能成立；
  3. **§11 算力时间略偏乐观**：若直接训练对照跑满 3 模型 × 3–4 数据集 × 4 种子 × 6 个 $T$，总计超 200 次 BPTT 训练，单张 A6000 上阶段 3 耗时将明显超出 4–6 周估计；
  4. **§12 漏掉了 6 项高概率实际风险**（见下）。
- **建议怎么改**：
  - **修正 G0**：改为单侧下界 + 跨框架容差——`4 种子均值 >= Table 7 均值 - max(1 s.d., 0.5%)`（高于均值视为通过），并强制附加“参数量与源码误差 < 2%、算子单元测试逐项对齐”；
  - **修正 G1**：明确区分“架构有符号残差误差”与“图特有拓扑误差”，补充统计显著性判据（如按入度分组误差趋势 $p<0.05$ 或单因子消融 > 0.5%）；
  - **修正 G2**：改为分段判据——当最强无图改造基线在 $T \le 4$ 平均掉点 > 1.5% 时要求提升 ≥ 1.0%（或相对掉点缩减 ≥ 30%）；若基线在 $T=4$ 掉点已 < 1.0%，则下探至 $T \in \{1, 2\}$ 评估，或比较同精度下的发放率/SOP 降幅（≥ 20%）；
  - **优化 §11 直接训练排期**：将全 4 种子直接训练聚焦于主对照时间步 $T \in \{4, 8\}$（MNIST 75 加测 $T=20$），其余 $T$ 用单种子画趋势，控制单卡时间在 2.5–3.5 个月预算内；
  - **在 §12 风险表补入以下 6 项**：
    1. **DGL → PyG 框架迁移隐性偏差风险**（高）：PyG `GCNConv` 默认 `add_self_loops=True`，与 Benchmarking `self_loop=False` 相反；有向图归一化方向易搞反 → 阶段 0 写合成图数值一致性单元测试；
    2. **有符号残差与后置偏置未统一协议导致基线崩盘风险**（高）：在阶段 0 前通过 D12 冻结处理协议；
    3. **CIFAR10 上 GCN/MoNet 弱于图盲 MLP 的审稿质疑风险**（中到高）：诚实披露 + 补充 `MoNet-Geo` + 引入 `PascalVOC-SP`；
    4. **外部转换仓库无开源许可证的合规风险**（中）：严格洁净重写，不复制无 LICENSE 代码；
    5. **MNIST 75 上与 SpikingGCN 架构不对等（SplineCNN vs GCN/GIN/MoNet）的对比质疑风险**（中）：正文显式说明，以同结构自训直接训练为主对照；
    6. **超像素 8-NN 窄入度分布导致“度数不均”信号偏弱的风险**（中到高）：先体检不预设，并通过 `PascalVOC-SP`（可变度 `rag-boundary` 图）形成宽/窄度数分布对照。

---

## 四、给方案 v1.0 的优先修订清单（按重要性排序）

1. **先拍板新增底层工程决策 D12–D14**（有符号残差处理协议、统一 PyG 框架、是否加 `MoNet-Geo`），防止阶段 0 返工；
2. **提升 `PascalVOC-SP` 为 P1.5 强推荐、舍弃 `COCO-SP`**，一举解决“小图玩具”“弱于 MLP”“入度分布过窄”三大潜在审稿意见；
3. **更新 Related Work 与对比基线**：补入 V3 检出的 3 篇超像素直接训练工作（尤其 `Xu 等 2024`）及 `TopGQ (DAC 2026)`、`FTBC (ECCV 2024)`、`Inference-Scale (CVPR 2025)`；修正 SpikingGCN 为 `Table 6`；
4. **冻结双口径获得成本与三参照 GNN 专属能耗公式**（拆分首层静态 MAC、节点投影 AC、边聚合 AC/MAC，并加入 INT8 权重 SNN 参照）；
5. **修正 G0、G2 阈值**并把 DGL→PyG 数值对齐单元测试写进阶段 0 验收。
