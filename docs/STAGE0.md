# 阶段 0 复现说明

执行范围按 [任务 02](../tasks/02-codex-stage0.md) 和[冻结口径](DECISIONS.md)确定。第一个 PR 已合并。正式训练期间保持训练目录的版本不变。

数据、正式权重和断点只放在服务器个人目录。先在服务器下载并校验，确实无法直连才经本机中转。中转时核对两端文件的 SHA-256 都与[固定值](../src/gnn2snn/graphs/archives.py)一致，确认后删除本机中转文件。正式权重在服务器原地按结果 JSON 核验，只回传 JSON 和汇总。哈希能检查内容是否一致，不能恢复损坏的文件。服务器没有独立备份。

## 从空环境开始

主环境为 Linux x86-64、Python 3.12 和支持 CUDA 12.8 的驱动。只用 PyTorch 和 PyG 内建图算子，无需 torch-scatter。实验室服务器须先按 [ServerConfig](https://github.com/Casey-sketch-cyber/ServerConfig/blob/main/docs/training.md) 检查本人目录、配额、约定时段和卡上计算进程。不要改公共 base、驱动或已发布数据。

以下命令从本仓库根目录执行。首次创建环境时执行 `conda create`，复用时跳过。每次非交互 SSH 都要在同一个 shell 里加载 Conda、激活环境并切换到仓库。

```bash
lab-check --quiet
source /opt/miniforge3/etc/profile.d/lab-conda.sh
conda create -y -n gnntosnn-s0 python=3.12 pip
conda activate gnntosnn-s0
export CACHE="/mnt/lab/users/$USER/cache/gnntosnn-stage0"
export TMPDIR="$CACHE/tmp" PIP_CACHE_DIR="$CACHE/pip" XDG_CACHE_HOME="$CACHE/xdg"
export UV_CACHE_DIR="$CACHE/uv" TORCH_HOME="$CACHE/torch" MPLCONFIGDIR="$CACHE/matplotlib"
export GNN2SNN_DATA="$CACHE/graphs" PYTHONPATH="$PWD/src"
mkdir -p "$TMPDIR"
python -m pip install -r requirements/linux-cu128.lock
python -m pip check
```

服务器验证使用 Python 3.12、PyTorch 2.10.0+cu128、PyG 2.8.1、SpikingJelly 2.1.0。试装 PyTorch 2.16.0 时，PyG 导入所需的 `torch.jit.script` 不可用。服务器访问 PyPI 不稳定，实际安装用清华镜像。另在一个全新虚拟环境中从同一份锁定文件复验，执行了以下命令。仅对新建的专用环境执行 `sync`。

```bash
uv venv --python "$CONDA_PREFIX/bin/python" .venv
uv pip sync --python .venv/bin/python --index-url https://pypi.tuna.tsinghua.edu.cn/simple requirements/linux-cu128.lock
uv pip check --python .venv/bin/python
```

如使用这个复验环境，以下命令中的 `python` 改用 `.venv/bin/python`。

本地 Windows CPU 核对也用 Python 3.12。项目和外部缓存均放 D 盘。未设置 `GNN2SNN_DATA` 时，pytest 仍检查归档的统计表，只跳过 U1 对四个数据集的现场重算。

```powershell
$work = 'D:\CodexData\gnntoSnn'
$env:TEMP = "$work\tmp"
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
$env:PIP_CACHE_DIR = "$work\cache\pip"
$env:XDG_CACHE_HOME = "$work\cache"
$env:TORCH_HOME = "$work\cache\torch"
$env:MPLCONFIGDIR = "$work\cache\matplotlib"
$env:PYTHONPYCACHEPREFIX = "$work\cache\pycache"
$env:PYTHONPATH = "$PWD\src"
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
python -m venv "$work\cpu"
$py = "$work\cpu\Scripts\python.exe"
& $py -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements/windows-cpu.lock
& $py -m pytest -q
```

## 数据与测试

```bash
python scripts/prepare.py --data "$GNN2SNN_DATA" --archives "$CACHE/archives" --download --output "$CACHE/data_stats.json"
python -m pytest -q
```

- 省略 `--download` 时使用已有的四个 ZIP。先验证[固定 SHA-256](../src/gnn2snn/graphs/archives.py)，再解出指定原始文件，用 PyG 2.8.1 的 `GNNBenchmarkDataset`、`MNISTSuperpixels` 和 `LRGBDataset` 处理。应在专用空目录首次准备，不混用其他版本或预处理缓存。
- 默认统计输出路径是 `results/stage0/data_stats.json`。复验时如上指定 `--output`，避免因当前提交号不同而修改仓库中的原始统计。U1 会对每个数据集逐项重算并与入库值核对。
- PascalVOC-SP 使用 LRGB 的 `edge_wt_region_boundary`。脚本先请求 PyG 的 Dropbox 地址，连接失败或内容不符时自动改用 [LRGB 作者的 Zenodo 归档](https://zenodo.org/records/6975830)中的 `voc_superpixels_edge_wt_region_boundary.zip`。该条目公布的 MD5 为 `9a535cb17ab5c6ca94d0b93f0b5293e7`，已与实际文件核对。两个来源须匹配同一 SHA-256 才会保存为 `pascalvocsp.zip`。两处均失败时，可将同一归档放入服务器个人缓存后重跑。
- [统计表](../results/stage0/data_stats.json) 覆盖全部图。图大小按图加权，度数按节点加权，标准差用总体定义。单向边比例按缺少反向边的有向边数除以总边数。自环比例按带自环的节点数除以总节点数。统计不使用标签评估模型。
- MNIST-75 使用 NumPy PCG64、种子 42，对 60,000 个下标排列，前 5,000 个作验证集。两个子集各自按原下标排序，按小端 int64 连续字节算 SHA-256。原始图的自环保留。所有图分类输入均为 `[x, pos]`，仅 MNIST-75 的坐标除以 28。PascalVOC-SP 用[官方编码器](https://github.com/LUOyk1999/GNNPlus/blob/0e02ad9acc2f1e54b5ad71c051bf5dfb1fcb4f28/GNNPlus/encoder/voc_superpixels_encoder.py)的 14 维常数标准化。

下表由[全量统计](../results/stage0/data_stats.json)四舍五入得到，覆盖 211,355 张图。前三个数据集的入度极值比任务 02 §2 的抽样范围更宽，均值和标准差均满足事先规定的 2% 容差。MNIST-75 的原始坐标范围为 0–27。

| 数据集 | 训练 / 验证 / 测试 | 入度均值 ± 标准差 | 入度范围 | 单向边比例 | 带自环节点比例 |
| --- | --- | --- | --- | --- | --- |
| MNIST-SP | 55,000 / 5,000 / 10,000 | 8.0000 ± 2.0452 | 0–18 | 21.23% | 0 |
| CIFAR10-SP | 45,000 / 5,000 / 10,000 | 8.0000 ± 1.9229 | 0–19 | 20.05% | 0 |
| MNIST-75 | 55,000 / 5,000 / 10,000 | 18.5737 ± 6.7840 | 2–40 | 0 | 4.85% |
| PascalVOC-SP | 8,498 / 1,428 / 1,429 | 5.6539 ± 1.2038 | 1–32 | 0 | 0 |

## 用小批量验证训练与恢复

确认预约卡空闲后，在 GPU 上用 `lab-run` 选一张物理卡，进程内部只看到这张卡。下面的 0 是示例。用 `tmux` 保持会话，个人输出目录每次取新名字。没有 GPU 时可去掉 `lab-run 0` 并加 `--device cpu`。

```bash
OUT="$CACHE/check-$(date +%Y%m%d-%H%M%S)"
lab-run 0 python scripts/smoke.py --data "$GNN2SNN_DATA" --output "$OUT"
```

每个配置用配方中第一个种子。用种子 42 从训练集抽两个互斥的小批次，分别用于一次参数更新和一次核对。第一轮保存断点，重建模型和优化器，再从断点完成第二轮。`smoke.json` 中的 `val_score` 只代表第二个训练子批的分数，不能用于 G0。CPU 上的固定合成图测试逐项比较连续运行和恢复后的损失、学习率及权重哈希。GPU 的并行归约可能有浮点差异，恢复随机状态不保证 GPU 逐位一致。

单独验证一个组合时，第一条命令用新输出目录，第二条复用它。

```bash
OUT="$CACHE/check-one-$(date +%Y%m%d-%H%M%S)"
args=(--data "$GNN2SNN_DATA" --output "$OUT" --config configs/mnist-sp/gin.json --seed 41)
lab-run 0 python scripts/train.py "${args[@]}" --stop-after 1
lab-run 0 python scripts/train.py "${args[@]}" --resume
```

- 断点包含模型、优化器、调度器、随机状态、打乱顺序生成器、当前选中权重和每轮曲线。保留原提交、配置、环境和运行模式才能续跑。输出文件名相对 `--output` 记录，权重和断点不入库。
- 仅在代码 PR 合并、正式数据和成果区落实后，才用 `--full` 训练完整轮次。原版每个组合先跑一个种子，按任务 02 §7 检查精度后才安排其余三个。D15 采用该节单列的重训规则。标准档与 MLP 用最后一轮。强档用验证精度或宏 F1 最高的一轮，并列时保留较早者。
- 正式模式只在训练结束后加载测试集，评估选中权重。原版结果按 `results/stage0/teachers/<数据集>/<模型>/seed<种子>.json` 写入。D15 改用 `results/stage0/d15/teachers/`。已有结果或测试中断标记时不重复评估。保留中断现场，在 PR 记录原因及已执行次数。
- 图分类分数为百分数。节点任务将所有批次的混淆矩阵相加后计算宏 F1，计入真值或预测出现的类别。训练时 PascalVOC-SP 的损失按批计算类别权重。训练计时与正式独占计时分别记录。

## D15 正式队列与计时

正式选用的 64 份教师见 [52 + 12 汇总](../results/stage0/d15/summary.md)。三套 GIN+ 的逐种子分数、原版和诊断证据见 [D15 复现记录](STAGE0-GINPLUS.md)。选中教师的原始 JSON 由下表定位。所有权重相对同一个服务器个人目录 `$OUT` 保存，读取时按记录中的 `weights_file` 和 `weights_sha256` 核对。

| 选用范围 | 数量 | 训练提交 | JSON 目录 | 权重所在目录 |
| --- | ---: | --- | --- | --- |
| GCN、GIN、MoNet、MLP、GCN+ | 52 | `0c695b5` | [原版](../results/stage0/teachers/)中对应五个网络 | `$OUT/full/` |
| 三套 GIN+ | 12 | `14e6e3f` | [D15](../results/stage0/d15/teachers/) | `$OUT/d15/` |

[服务器核验报告](../results/stage0/d15/trained_checks.json)列出每个种子的来源提交、变体、权重哈希和固定小图误差。[D15 验证集复算](../results/stage0/d15/validation_checks.json)记录官方层与当前实现的得分差、核对图数和学习率轮数。

原版目录还含 12 份旧 GIN+，仅用于历史核对。在含结果的副本中可直接运行以下命令。第一条从已有 JSON 生成 D15 汇总，第二条打印预算。两条命令均不训练或评测网络。

```bash
export D15_COMMIT="14e6e3ff76b7c12e1aa77e0511c18a5182302e6a"
python -m gnn2snn.stage0 --d15-commit "$D15_COMMIT"
python scripts/budget.py --d15-commit "$D15_COMMIT"
```

负责人按 [PR #7](https://github.com/Casey-sketch-cyber/GNNTOSNN/pull/7) 确认三套 GIN+ 一起改成 D15，要求从头训练 12 次。每套均用种子 0～3、原配方、200 轮，按原验证规则选轮。原版和诊断权重不作为起点。三个数据集统一采用新提交的结果。

以下为这批实验的运行记录。使用已推送训练提交 `14e6e3ff76b7c12e1aa77e0511c18a5182302e6a` 的干净副本，检查 GPU 占用，在 tmux 中执行。每次实验只占用一张物理卡，12 次可同时入队。已有正式结果时只需核验。

```bash
export OUT="/mnt/lab/users/$USER/gnntosnn-stage0"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export D15_COMMIT="14e6e3ff76b7c12e1aa77e0511c18a5182302e6a"
test "$(git rev-parse HEAD)" = "$D15_COMMIT" || exit 1
python scripts/teachers.py --d15 --data "$GNN2SNN_DATA" --output "$OUT"
```

进度和日志在 `$OUT/d15/`。权重和轮末断点在 `$OUT/d15/<数据集>/gin_plus/seed<种子>/`。该目录中独占创建的 `test-claim.json` 将测试机会与提交、种子、变体和权重 SHA-256 绑定。即使更换代码副本，也不得删除凭据重跑。若队列中断，先确认旧进程已结束，用同一提交和输出目录执行原命令。若状态为 `test-interrupted`，保留现场，先核查。

训练结束后，在空闲的独占卡上重测这三个教师和 CIFAR10-SP 的 T=4 原型。下列汇总只取 12 次新版和其余 52 次原版，不按分数挑选。核验脚本在服务器逐份读取选中权重和末轮断点，只用固定合成图，不评测试集。`--report` 只接受新文件。

```bash
lab-run 0 python scripts/timing.py --d15 --data "$GNN2SNN_DATA"
python -m gnn2snn.stage0 --d15-commit "$D15_COMMIT"
python tests/verify_trained.py --output "$OUT" --commit 0c695b57189e743a52334c3b32369fbbf9796e5e \
  --d15-commit "$D15_COMMIT" --report "$OUT/d15/trained_checks.json"
python scripts/budget.py --d15-commit "$D15_COMMIT"
```

另在独立核验副本里用官方 `GINEConvLayer` 加全零边特征加载这 12 份选中权重，按原配方检查全部学习率，再以 CPU 双精度逐图核对完整**验证集**的分类得分和预测。核验工具提交为 `a92d1c73398466115042371a1b6d21ceb12d4c7f`。下例的 `TRAIN_D15` 指向新训练副本，`GNNPLUS_REPO` 指向[固定版本的 GNNPlus](THIRD_PARTY.md)。仅向两种实现提供同一组验证图，输出只记录汇总及哈希。历史测试分数仅从已有 JSON 核对身份，不运行测试集。

```bash
python tests/verify_d15.py --root "$TRAIN_D15/results/stage0" --data "$GNN2SNN_DATA" \
  --repo "$GNNPLUS_REPO" --output "$OUT" --d15-commit "$D15_COMMIT" \
  --report "$OUT/d15/validation_checks.json"
```

## 原版队列与计时（已归档）

以下训练和计时命令仅适用于原训练提交 `0c695b5`。当前分支的队列和计时入口专用于 D15。

从独立、干净的训练副本根目录运行，环境变量同上。先在 tmux 中检查两卡占用，确认授权后启动。每个组合先跑一个种子，按任务 02 §7 放行其余三个。修改训练代码、配置或依赖后，完整训练入口会拒绝运行。

```bash
export OUT="/mnt/lab/users/$USER/gnntosnn-stage0"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/teachers.py --data "$GNN2SNN_DATA" --output "$OUT"
```

查看 `$OUT/status.json` 和同目录的分项日志。队列退出后，先核对仍在运行的进程，等旧进程结束，再用原提交、原输出目录和同一命令重启。子进程继承队列锁。正式 JSON 已存在就跳过，有断点自动续跑。遇到 `test-interrupted` 保留现场并人工核查，禁止重评。遇到 `blocked` 按任务 02 §10 诊断。

全部训练完成并确认独占卡后执行下列命令（示例用卡 0）。计时只跑训练集，教师共四轮、直接训练原型共三轮，均去掉首轮后算均值。峰值为预热后 PyTorch 分配的显存字节数。汇总要求 64 份同提交的正式记录齐全。

```bash
lab-run 0 python scripts/timing.py --data "$GNN2SNN_DATA"
python -m gnn2snn.stage0
```

## 强档未达标时的对照

本轮 GIN+ 在三套数据的验证记录、对照分数及来源见[复现诊断](STAGE0-GINPLUS.md)。

使用独立、干净的诊断副本，环境与正式版本相同。正式训练副本、测试标记和结果都不改。每次按原配方从相同种子训练 200 轮，比较验证集最佳轮；不加载测试集。以下为已确认卡 0 可用时的例子。

```bash
lab-run 0 python scripts/diagnose.py --data "$GNN2SNN_DATA" --output "$OUT" \
  --config configs/cifar10-sp/gin_plus.json --seed 0 --variant readout_l2
```

- `readout_l2` 只在读出头的每个隐藏层 ReLU 后加 L2 归一化。按任务 02 §10，先核对同种子的验证分差。这个版本仅用于查因，因为归一化的分母随图而变。
- `positive_neighbors` 是 D15 的 GIN+ 备选对照，在原版基础上只对发送给邻居的特征做 ReLU，自己这一项保持原值。单元测试用全零边特征的 GINEConv 独立核对前向和输入梯度。
- `loss_homogeneous` 只在训练时将包含偏置的输出分数除以 `sqrt(1 + ||h||²)`，`h` 为最后一个隐藏层激活。验证时为原结构。只做单独的验证诊断，调用配对脚本时单给 `--variants loss_homogeneous` 并指定新的报告路径。
- 每个对照的结果与断点分开保存在 `$OUT/diagnostics/<变体>/<数据集>/<网络>/seed<种子>/`。确认原进程已退出后，在原命令加 `--resume` 续跑。只取回 `result.json`。验证对照不参与正式四种子均值，也不能代替 G0。

完整四个种子结束后，用同一批验证图在 CPU 双精度下逐图配对。下面的 `TRAIN` 是正式训练副本根目录。

```bash
python -m scripts.paired_validation --data "$GNN2SNN_DATA" --output "$OUT" \
  --config configs/cifar10-sp/gin_plus.json --results "$TRAIN/results/stage0/teachers" \
  --variants readout_l2 positive_neighbors --report "$OUT/paired_validation.json"
```

- 在 MNIST-SP 和 MNIST-75 重做 D15 配对时，分别改用 `configs/mnist-sp/gin_plus.json` 和 `configs/mnist-75/gin_plus.json`，只传 `--variants positive_neighbors`，分别输出到新的 `paired_mnistsp.json` 和 `paired_mnist75.json`。均只使用验证集。
- 先核对配置、种子、数据、学习率序列、选轮及服务器权重哈希。每种对照与原版单独比较。保留原记录和本次复算的验证准确率，配对计数采用复算的预测。
- `gained` 和 `lost` 分别计原版答错、对照答对的图和反向变化的图。`delta_pp` 为净增答对数除以验证集大小再乘 100。`correct_count_changes` 在同一张图上先汇总四个种子答对次数的差，再统计每种差值的图数。四个种子共享同一验证集，不能按四倍独立样本推断。这些图参与过选轮，配对差只供查因。

## 核验选中的教师与重算预算

原版 [64 份教师记录](../results/stage0/teachers/)、[按配置汇总的 G0 判断](../results/stage0/summary.md)与[固定小图复查](../results/stage0/trained_checks.json)均可按提交和权重哈希回查。诊断分数单列。

核验在服务器运行。保留原训练副本不动，使用含下列工具的独立分析副本，激活同一环境并将 `PYTHONPATH` 指向分析副本的 `src`。下例中 `TRAIN` 指向训练副本根目录，`OUT` 与训练时相同，`TRAIN_COMMIT` 取开跑前记录的完整提交号。本轮为 `0c695b57189e743a52334c3b32369fbbf9796e5e`。

```bash
python tests/verify_trained.py --output "$OUT" --commit "$TRAIN_COMMIT" \
  --results "$TRAIN/results/stage0/teachers" --report "$OUT/trained_checks.json"
python scripts/budget.py --root "$TRAIN/results/stage0"
```

- 核对 64 份记录的提交号、配置、数据哈希、种子、参数量、训练轮次、选轮依据、断点和权重。检查 SHA-256 后还要严格加载模型，逐张量与断点的选中权重比对。不读数据集，也不重新评分。
- 不带 `--report` 时只做一致性核验。指定新的 JSON 路径后，另按 D12 用选中的教师在[固定合成小图](../tests/reference/fixed.py)上复查拆分与长时间步误差。记录实际数值，和 U6、U7 的单测结果分开报告。这不能用于判断真实图上的转换掉点。
- 预算按方案 §8、§13.1 计算。教师用独占训练均时乘各自实际轮数。直接训练沿用对应教师的平均轮数，T=4 用原型均时，T=8 暂估两倍。三种建图共 12 次，暂用两套 SP 的 GIN 平均耗时。转换与评测沿用原预算上限。结果是净训练成本估算，不能把共卡进程的墙钟时间相加当作 GPU 小时。

[原版计时](../results/stage0/timing.json)与原版 64 份记录来自同一提交。以 [D15 计时](../results/stage0/d15/timing.json)替换三个 GIN+ 教师及一个 GIN+ 原型后，合计仍为 16 项教师、8 项直接训练原型。按未舍入数据估算，选用的 64 份教师净训练约 44.53 GPU 小时，方案 §13.1 总预算约 153.22 GPU 小时。这项估计不含历史诊断和旧版 GIN+ 的训练成本。明细、预算及尚未实测的部分见 [PR #7](https://github.com/Casey-sketch-cyber/GNNTOSNN/pull/7)。

## 参考实现与核对深度

查阅了 [Benchmarking GNNs 的超像素网络与配置](https://github.com/graphdeeplearning/benchmarking-gnns/tree/b6c407712fa576e9699555e1e035d1e327ccae6c/nets/superpixels_graph_classification)、[GNNPlus 的层](https://github.com/LUOyk1999/GNNPlus/tree/0e02ad9acc2f1e54b5ad71c051bf5dfb1fcb4f28/GNNPlus/layer)、对应训练脚本和配置。许可见[第三方说明](THIRD_PARTY.md)。公开精度与判断标准沿用任务文件，此处未重新审阅论文全文。

- U2 逐一核对参数量。U3 在独立环境运行官方四个完整网络。DGL 0.6.1 内部度数归一化使用 float32，官方 MoNet 也将伪坐标转为 float32。对照保留这两处行为，仅在进入 MoNet 的双精度投影层前将伪坐标转回 float64。
- U4 从原文件提取并运行未改动的 `GCNConvLayer`，用 ReLU 配置替代 GraphGym 全局注册，跳过未使用的扩展库导入。所有强档配置还与独立稠密矩阵前向比较。D15 另用未修改的 [GINEConvLayer](https://github.com/LUOyk1999/GNNPlus/blob/0e02ad9acc2f1e54b5ad71c051bf5dfb1fcb4f28/GNNPlus/layer/gine_conv_layer.py) 和全零边特征搭建三套完整网络，核对输出和输入梯度。设定 `GNNPLUS_REPO` 时还直接逐位比较参数梯度。相对误差为输出差的二范数除以参考输出二范数。
- U5 检查零入度。U6 在评估模式逐个放回 ReLU 的真实输出，重建所有 ReLU 输入和得分。U7 用固定小图的逐通道最大激活作为阈值，比较 64、256、1024 步的平方相对误差。U3–U7 使用合成图，只验证实现。
- 复验无需安装 DGL，参考输出已在 [tests/reference](../tests/reference/) 中。重新生成时使用 `generate.py` 指定的两个仓库提交。标准档在独立的 Python 3.8 环境安装 `requirements/reference-dgl.lock`，附加 `--find-links https://download.pytorch.org/whl/torch_stable.html`，设置 `DGLBACKEND=pytorch`。强档使用主环境，生成时检查官方层文件的 Git 对象哈希。保留完整 Git 历史，`tests/test_d15.py` 会加载 `0c695b5` 和 `e38ad09` 的原始源码做跨提交测试。浅克隆缺少这些提交时会标明跳过。

```bash
python tests/reference/generate.py standard /path/to/benchmarking-gnns
python tests/reference/generate.py plus /path/to/GNNPlus
python tests/reference/generate.py gine /path/to/GNNPlus
GNNPLUS_REPO=/path/to/GNNPlus python -m pytest -q tests/test_teachers.py tests/test_d15.py
```
