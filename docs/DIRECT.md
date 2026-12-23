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

## 调参与正式训练分开计时

八组选定后，在服务器独立副本导出全部记录，再运行 `python scripts/direct_usage.py "$DIRECT"`。脚本把相对于主队列首次启动的秒数和来源哈希保存在 `results/direct/tuning-time.json`。本机运行 `python scripts/direct_usage.py` 可按公开记录复核区间并集、候选数和训练轮数。

- 主队列用各调参日志的文件创建时间到对应选定文件的写入时间，辅助队列用启动日志的创建时间到完成标记的写入时间。同一张卡的重叠区间只算一次，两张卡的并集时长分别相加。另报从最早开始到最后结束的自然经过时间。
- 这是秒级的队列占卡时段估计，包含初始化、存盘、验证和等待。辅助卡与阶段 1 有共享，跨任务不可直接相加，无法由这些记录反推出独享 GPU 的净时长。
- 另以[独占计时](../results/direct/speed.json)中各网络联合时间步实现的 T=4、IF 每轮训练秒数乘所有候选实际轮数。LIF 没有另测，使用同网络 IF 的速度折算，仅作训练量参考。正式训练成本另用冻结后的独占计时，不计调参。
- 第三批辅助队列中两个 MNIST-SP GIN 候选曾共用进度日志。按独立断点、轮次及最终报告核对，两份训练记录各自完整。辅助日志不参与选参和计时，后续日志名已加入候选标识。
