# 任务 04 · 直接训练对照组

[任务书](../tasks/04-codex-direct-training.md)要求先调参和冻结，再做正式训练。硬件、软件锁和数据准备沿用[阶段 0](STAGE0.md)。在实验室服务器的个人目录操作，只把 JSON 取回仓库。校验身份、挂载、配额、空闲卡和当前提交后，单进程只用一张 RTX 6000D。

## 运行边界

- [原型与跨步实现计时](../results/direct/speed.json)和[调参记录](../results/direct/tuning.json)由 `c10dca2ca601277ec264184b390c317d8640969c` 生成。调参只用训练集和验证集。测试集由正式训练的单次评测凭据保护。
- 在该提交的干净副本中设置 `PYTHONPATH="$PWD/src"`、`GNN2SNN_DATA`（服务器图缓存）、`DIRECT`（仓库外本轮输出）。`i` 为 0 到 7，依次为 MNIST-SP 的 GCN、GIN、MoNet 和 CIFAR10-SP 的 GCN、GIN、MoNet、GCN+、GIN+。
- 以下是复现命令。计时必须独占，逐项串行运行，每种实现取后两轮均值。调参可在资源上限内并发，已有结果别重跑。队列中断时用相同提交、参数和输出路径继续，已完成的候选按原顺序读取。

```bash
python scripts/direct.py "$i" --data "$GNN2SNN_DATA" --output "$DIRECT" --speed
python scripts/direct.py "$i" --data "$GNN2SNN_DATA" --output "$DIRECT"
```

## 时间维度和批归一化

[三方核验方案](../tasks/04a-codex-bn-check.md)按实际进入 BN 的输入区分两段。首个脉冲前输入恒定，只计算一次，BN 在 N 个节点上统计。GCN、GIN、MoNet 和 GCN+ 各有一处，GIN+ 的邻居门控先产生脉冲，全部 BN 都在其后。首个脉冲之后一次合并 T 个时间步与所有节点，不按时间步分别更新。

设 N > 1。把相同输入复制 T 次，数学上不改变这批训练的均值、归一化方差及同一损失归约下的梯度。更新运行方差所用的样本修正分别为 N/(N−1) 和 TN/(TN−1)，故单批贡献之比为 1+(T−1)/[T(N−1)]。复制无新增信息，节点之间也未必独立。差异可能经验证损失影响标准档调度，也可能影响选轮。

按[数据统计中的每图平均节点数](../results/stage0/data_stats.json)乘[批大小](../src/gnn2snn/config.py)，T=4 时 MNIST-SP、CIFAR10-SP 标准档每批约 9,033、15,057 个节点，单批方差贡献的相对差估计为 0.0083%、0.0050%。CIFAR10-SP GCN+ 每批约 1,882 个节点，估计为 0.040%。这些是平均批大小下的估算，不能当成运行方差或精度影响的上界。

在仓库根目录运行 `python -m pytest -q tests/test_direct_bn.py` 可复查 [18 项合成测试](../tests/test_direct_bn.py)。其中 8 项核对恒定输入的训练输出、梯度、运行均值和方差修正，10 项逐个检查五类网络在两个 T 下各层的输入维数、调用次数和联合统计。

## 选参和复核

T=4，标准档用种子 41，强档用 0。按任务书 §4 依次选学习率倍数、阈值和 IF/LIF。一个候选中选验证精度首次最高的轮次，候选间同分也保留原顺序的第一个。强档调参用 50 轮和 1 轮预热。T=8 复用 T=4 的选项。空闲卡只提前计算搜索必经的候选，以轮末断点交接给原队列，不改搜索顺序。

在含[复核脚本](../scripts/direct_export.py)的独立副本中导出，避免改动训练副本。服务器核对实际权重 SHA-256、断点、选中权重逐项相等和参数量，检查是否出现测试标记。公开 JSON 可在本机独立复算调参顺序、轮数、学习率、最佳轮、冻结设置和独占计时，无须读取数据集或权重。

| 状态 | 服务器导出 | 公开记录复查 |
| --- | --- | --- |
| 调参中 | `python scripts/direct_export.py "$DIRECT" --snapshot` | `python scripts/direct_export.py --check --snapshot` |
| 全部结束 | `python scripts/direct_export.py "$DIRECT"` | `python scripts/direct_export.py --check` |

快照只收录原队列已确认的候选，未完成组合的 `selected` 保留为 `null`。完整导出须核齐八组及全部候选，才会生成 `configs/direct/` 中的设置。第一份 PR 经审查合并后才能启动正式训练。
