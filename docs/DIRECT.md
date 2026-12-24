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

## 原型计时的局限和后续处理

旧队列在每张卡依次测原型与联合实现，两张卡同时工作。[时段记录](../results/direct/speed-windows.json)的起点是首份计时日志的创建时间。[核对测试](../tests/test_direct_windows.py)按公开记录重建 JSON，检查文件哈希与重合区间。以秒为单位，开始用 `stat -c %W` 取日志创建时间，结束用每组计时文件的修改时间。辅助队列用各自启动日志到退出文件。日志覆盖了进程初始化和存盘，无法精确分解卡上开销。每组 SHA-256 对应服务器原始 JSON（UTF-8、两空格缩进、LF 结尾）。辅助队列的进程数只表示该队列启动了几个进程。两个队列各启动一个，时段仍重叠了 320 秒。

[04b](../tasks/04b-codex-direct-integrity.md)记录观察到的波动、三方讨论和正式计时的处理办法。保留原始速度表。正式计时各项已单独启动，全部串行，不根据耗时改选轮次或重测。

## 八组冻结设置

共 63 次调参、8250 个训练轮次。各组按既定学习率、阈值和神经元顺序选择。下表只列选定项在调参种子上的验证精度，未评测试集。完整记录在[候选与历史](../results/direct/tuning.json)，冻结选项在[配置目录](../configs/direct/)。T=8 只换步数。

| 数据集和模型 | 候选数 | 学习率倍数 | 阈值 | 神经元 | 验证准确率 % | 首次最佳轮/总轮 |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| mnist-sp/gcn | 6 | 1 | 1 | IF | 91.68 | 116/143 |
| mnist-sp/gin | 8 | 8 | 1 | IF | 97.20 | 115/167 |
| mnist-sp/monet | 8 | 4 | 1 | IF | 91.74 | 140/153 |
| cifar10-sp/gcn | 10 | 4 | 4 | IF | 56.18 | 128/163 |
| cifar10-sp/gin | 10 | 4 | 4 | IF | 59.80 | 111/126 |
| cifar10-sp/monet | 8 | 2 | 2 | LIF | 54.18 | 131/180 |
| cifar10-sp/gcn_plus | 7 | 1 | 2 | IF | 65.12 | 47/50 |
| cifar10-sp/gin_plus | 6 | 1 | 1 | IF | 63.62 | 47/50 |

[调参用时](../results/direct/tuning-time.json)按同卡区间合并，卡 0 和卡 1 分别为 3.697 与 9.147 小时，合计 12.844 卡小时，自开始经过 9.147 小时。以独占 IF 每轮速度折算为 37.552 GPU 小时。两种口径均有局限，见调参用时一节。

已逐项比对早期快照收录的 38 份和 57 份记录及原型计时，均未改写。首个手写数字 GCN 候选超过任务 04 的 86.76% 核查线。彩色 MoNet 在 2 倍学习率、阈值 2 下，LIF 为 54.18%，IF 为 54.16%，相差仅为[验证集](../results/stage0/data_stats.json)的 1 张图。按规则选 LIF，这个结果不足以说明哪种神经元普遍更好。

## 正式结果与限制

[正式汇总](../results/direct/summary.md)由[复核程序](../scripts/report_direct.py)生成。执行提交 `42eaf7f901847e85d5f952eaef3855ca089909ba` 覆盖 [12 项独占计时](../results/direct/timing.json)与 [32 次随机初始化训练](../results/direct/trained/)，共 4,881 轮。四步 24 次、八步 8 次。每次仅评测一次测试集。两张卡各完成 16 次，单卡最多同时 6 个训练进程。最后一项结束后，服务器核对 32 份凭据、断点、选中权重及报告，未见未完成的评测。没有删除或重跑任何设置。

- 12 项中 6 项直接训练的测试均值高于对应普通网络。彩色图四步 GCN+ 两次为 [66.81%](../results/direct/trained/cifar10-sp/gcn_plus/T4/seed0.json)、[66.63%](../results/direct/trained/cifar10-sp/gcn_plus/T4/seed1.json)，平均 66.720%，与四份普通 GCN+ 的 68.870% 差 2.150 个百分点。四步标准 GIN 的脉冲网络均值为 58.470%，比当时的普通教师 54.825% 高 3.645 个百分点。该教师未按后来的[04e 方案](../tasks/04e-codex-gin-fair.md)调优。[新对照](../results/gin-verify/summary.md)只在八步作主判定，四步另作探索。[彩色 GIN 的四份教师](../results/stage0/teachers/cifar10-sp/gin/)测试成绩的样本标准差为 3.058 个百分点。每组只有 2 或 4 次直接训练，不能据此认定稳定优于教师。
- 没有一组均值或单次成绩触发 [04b](../tasks/04b-codex-direct-integrity.md) 的五点复核。落后最多的是彩色 GIN+，四步均值落后 4.3625 点。两次在验证集已低于四份教师验证均值 69.930%，分别为 [65.88%](../results/direct/trained/cifar10-sp/gin_plus/T4/seed0.json)、[65.44%](../results/direct/trained/cifar10-sp/gin_plus/T4/seed1.json)。测试分别为 64.31%、63.89%。核对了 [D15 教师](../results/stage0/d15/summary.md)、冻结选项、参数量、逐轮记录、首次最佳验证轮和单次评测凭据，保留全部数据，未据此改设置。
- 12 项正式计时没有作废项。后三轮最大与最小训练用时之比均不超过 1.25。正式训练去首轮后，有 4 份中位数低于对应独占均值，分别是彩色四步 GCN 的 12、35 和 GIN+ 的 0、1。对应成本可能偏高，仍用原独占计时。直接训练 32 次的成本合计 21.063 GPU 小时，按相同组合比较约为普通网络的 1.293 至 2.553 倍。汇总中另列每轮用时比、平均轮数比和计时波动范围。
- [04c](DIRECT-BATCH.md)仅测合成图准备时间。正式任务没有使用该加速路径。这里报告的是直接训练的测试结果，不与阶段 1 重用的调试图比较。转换的正式测试留到后续获准阶段。

服务器和本机独立生成的汇总按 LF 核对，SHA-256 均为 `e063c1f6f156c1ec8115de27300af429857c0425e2d3d50e42cd52a3ddd60741`。33 份 JSON 按相对路径排序，逐份计算 SHA-256，并核对文件清单。每条清单记录为小写哈希、两个空格、以 `./results/direct/` 开头的路径和 LF。清单 SHA-256 为 `0c60527e51ed6ce420a111ced42122cc14f0172ee300c3180445aa964a7459af`。

### 计时差异怎么理解

[正式汇总的计时表](../results/direct/summary.md)按登记的独占计时报告彩色 GIN+ 的成本为教师的 2.553 倍。同一配置下，[种子 1](../results/direct/trained/cifar10-sp/gin_plus/T4/seed1.json)去首轮后的训练中位数为 56.4354 秒。若只把它除以 [D15 教师](../results/stage0/d15/timing.json)的每轮 25.3661 秒，得到约 2.225，低于表中 2.324 至 2.700 的范围。这个例子只说明同一进程内三轮的波动不能覆盖不同进程和负载的差异。不能用一个种子的中位数改写独占结果。

标准 GIN 在手写和彩色图上的八步独占每轮用时都短于四步。在相同种子编号 41、95 的正式训练中，去首轮后的每轮中位数均为八步更长。正式训练可能共卡，独占计时只有去预热后的三轮，训练轮数也不同。现有计时不足以断定把步数从四步增加到八步能节省时间。

## 正式训练和计时

[04b 登记](../tasks/04b-codex-direct-integrity.md)在任何直接训练测试前确定了比较对象与异常处理。正式代码在合并第一份 PR 后另行提交。命令只适用于该次实验的个人工作区，不能用新目录重复测试。下述单次登记与 GPU 命令由执行者完成。复算公开结果只使用最后一条检查命令。

MNIST-SP 的 GIN 在[调参记录](../results/direct/tuning.json)中以学习率倍数 8 达到本次搜索的最高验证分数。它也是[规定](../tasks/04-codex-direct-training.md)的两次外扩上限。该结果仅对已试候选有效，不能推断更大倍数的表现。

### 准备与登记

先用 Git 核对已推送提交、本机远端跟踪分支与第一份 PR 的合并提交，核验交付包的 SHA-256。在服务器使用该提交的干净副本，保留交付时的远端跟踪分支。检查身份、挂载、额度、卡上进程和个人路径所有权。`BASE` 为实验室系统分配的个人数据根目录，`GNN2SNN_DATA` 沿用阶段 0。

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE
python scripts/direct_formal.py list
key=$(sha256sum results/direct/tuning-time.json | cut -c1-9)
F="$BASE/gnntosnn-formal-$key"
mkdir "$F" && mkdir "$F/logs" && git rev-parse HEAD > "$F/commit"
python scripts/direct_formal.py register --root "$F"
```

账本全哈希同时绑定调参记录、原型计时和八组设置。首次登记写入固定个人位置，重复创建、换上级目录、换提交或换账本都拒绝。现场包含数据路径和进程信息的材料不入库。真实权重和断点一直留在个人空间。

### 运行边界

- 依次对计时编号 0 到 11 在 0 号卡运行下列第一条命令。每次一个全新进程。计时排他锁覆盖全部设置，记录每轮前后的卡状态。尝试记录在个人目录的 `attempts/`，有效轮次和作废记录都汇入公开计时表。不得因计时波动删除原件或重测。
- 全部计时核对通过后才按正式编号 0 到 31 各调用一次第二条命令。每张卡同时最多 6 个训练进程，每进程只使用一张卡，标准档与强档任务在两卡间均分。此处 `i` 取对应命令的编号，`card` 是选定的空闲卡。脚本不会凭编号重开已评测的设置。

```bash
lab-run 0 python scripts/direct_formal.py timing "$i" --data "$GNN2SNN_DATA" --root "$F"
lab-run "$card" python scripts/direct_formal.py train "$i" --data "$GNN2SNN_DATA" --root "$F"
```

[运行保护](../scripts/direct_guard.py)在加载数据前核对来源、版本、线程、登记和文件元数据。写凭据前通过[训练入口](../src/gnn2snn/teachers/train.py)的可选回调再次检查路径与存储，持久化权重、断点及目录。凭据在加载测试集之前写入，开始标记在评测前写入，报告同步到磁盘后才移除开始标记。断线先检查原件。有评测证据时停止，禁止重评。初始中断、断点损坏、计时硬异常和缺失结果按 04b 交叉核验。

### 导出与复算

在同一训练提交上核验服务器原件，使用仓库外的 `F`。检查 12 个计时、32 份报告与全部评测凭据、断点、选中权重和训练轨迹，核对[教师版本与四份参照](../scripts/direct_reference.py)。完整核验通过后才写汇总，已有不同内容会报错。只回传计时和正式报告共 33 份 JSON，逐份核对哈希。以下命令依次用于服务器导出、本地生成和公开记录复查。

```bash
python scripts/report_direct.py --server "$F"
python scripts/report_direct.py
python scripts/report_direct.py --check
```

本机无需下载图或权重。`--check` 从已归档的每轮 JSON 和冻结设置重新生成报表并比对。权重、断点与凭据的一致性只在服务器核实。四步和八步的直接训练独立计成本，共用的四份教师只计一次。不以本表推断免训练转换的测试精度。
