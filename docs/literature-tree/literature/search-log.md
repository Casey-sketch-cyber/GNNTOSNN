# 低步数视觉图转换的检索记录

2026-12-23，Codex。对应[专题文献树 v1](../literature-tree-v1.md)。以项目已有文献树和任务 03 为起点，按错误来源查原始论文和近邻方法，不做引文数排名。下列每组一次公开网页检索，来源包括 arXiv、PMLR、CVF、ECVA。数字计本次返回中带网页地址的标题行，含同篇不同页和镜像，既不去重也不代表全部命中。检索摘要仅用于找线索。

## 1. 逐层校准、直接训练和时间误差

23 条。追到 Li 等、FTBC、CLTB 原文。按论文编号另核对 GC-SNN。

- `training free ANN SNN conversion low latency forward temporal bias correction FTBC ECCV CLTB CVPR 2025 calibration papers`
- `ANN-to-SNN conversion training free 2026 burst binary temporal error sign calibration one spike pulse exact conversion graph GNN`
- `spiking graph CIFAR10 superpixels GC-SNN 2407.20508 benchmark conversion`

## 2. 低步数和时间编码

23 条。追到 TWE。该工作专门训练了源模型，主实验有时延参数。

- `CVPR 2025 CLTB inference scale complexity Bu ANN SNN time bias tables arxiv`
- `2026 training-free low-latency ANN-SNN conversion bit weighting radix temporal binary events negative firing NeurIPS ICML CVPR ICLR signed offset calibration`
- `ANN to SNN conversion temporal coding weighted spikes binary binary decomposition lossless training-free no retraining neurons spike timing 4 steps calibration`

## 3. 图网络转换和差分编码

23 条。打开 DCGS 原文。限定这些查询，未核实有同口径的视觉 GIN 结果。

- `"ANN-to-SNN" GNN graph classification conversion spikes static topology GCN superpixel CIFAR-10 spiking graph "conversion" one spike sign-free training 2026`
- `"spiking graph" "CIFAR10" superpixel "conversion" SNN GIN GCN 2026 precise temporal threshold calibration GNN`
- `"ann-snn" post-training conversion firing time cumulative spike count calibration training free exact low latency spike mismatch 2025 2026`

## 4. 残差膜电位与图量化

24 条。找到 TopGQ、两篇 Hao 等的偏移脉冲与残差膜电位研究。

- `"spiking" "cumulative" early spikes error correction ANN-to-SNN conversion forward current bias low latency spike prefix real-time optimization`
- `ANN-SNN conversion temporal calibration causal intermediate time steps training-free "spike" forward only residual membrane potential unevenness SRP ECCV 2026`
- `post training graph neural networks quantization error propagated neighbors aggregation calibration reconstruction graph PTQ GIN GCN input channels TopGQ`

## 5. 聚合处的量化误差

13 条。混入不少大语言模型和硬件论文。不能据此排除图量化里的邻域重建。

- `graph neural networks post training quantization reconstruction aggregation error message passing topology-aware calibration scale quantized messages "aggregation error" GIN 2025`
- `"GNNS" "post-training" "aggregation" GNN quantization block-wise reconstruction error GNN calibration 2024 2025 PTQ`
- `"post-training quantization" "message passing" graph based quantization node clustering output 2026`

## 6. 累积误差和并行计算

16 条。有并行算子和训练方法，检索片段不足以证明二值免训练实时可用。

- `"prefix" spike train "ANN-SNN conversion" temporal cumulative deviation calibration threshold real time`
- `"temporal" "cumulative" "ANN-SNN conversion" calibration intermediate neurons each timestep prefix error compensation training free bias firing simple`
- `"spiking graph neural networks" "ANN-to-SNN" GNN weighted message passing aggregation NeurIPS 2026 training-free conversion graphs node classification graph spiking`

## 补查与局限

- 顺着原方案 §8 查 FTBC、CLTB、GC-SNN 和 TopGQ。顺着三方反例查 SFN 的定理假设与 TPP 的图 3。原文、作者和核验范围逐篇列在[文献树](../literature-tree-v1.md)。网页预览无法取出 TWE 正文，改从 [PMLR 出版页](https://proceedings.mlr.press/v306/gu26d.html)的 [PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26d/gu26d.pdf) 核对 §§4–5。
- 只读方法、关键假设和相关表格，未复现实验。对预印本仅标明看到的版本。未逐篇查尽被引列表，也没有把名字相近的并行 GPU 计算、多阈值模型、直接训练等同于免训练的视觉图转换。
- “未找到同约束结果”限于本次检索。论文写作前还需按消息传递、事件时序校准、前缀误差、膜电位重分配等关键词追查引用和代码，尤其核查是否存在与拟用目标函数等价的机制。
