# 03f 执行与复核

本次只执行[登记稿 18ed42c](../tasks/03f-codex-output-calibration.md)所定义的一次训练图诊断。负责人同意本次范围，Claude 已在 [PR #20](https://github.com/Casey-sketch-cyber/GNNTOSNN/pull/20#pullrequestreview-6481751394)审签登记稿，Gemini 已独立核对。Claude 在[执行审签](https://github.com/Casey-sketch-cyber/GNNTOSNN/pull/20#pullrequestreview-6482476926)中同意执行，Gemini 已独立复核。原 [G1、P1、C2](../results/stage1/summary.md)未通过，不能用本轮结果改写。任务 04 优先，不与其共用正在训练的卡。

## 第六轮首批结果

**停止本类四步标量搜索。** [首批汇总](../results/stage1/output-calibration/summary.md)和[原始判据](../results/stage1/output-calibration/gate-100.json)显示，12 项检查中有 11 项通过。彩色图 S 答对 5,151 次，低于规定的 5,559 次。换用其他三种 A 参照没有翻转任何判定。首批记录有效，按[原方案](../tasks/03f-codex-output-calibration.md)计为 G1 后第 6 次未获支持。没有运行 101，没有重新评估验证集或测试集，也没有修改阶段 1 的原始结论。

### 改善和不足

- 仅用既有训练图。两套图各有 1,000 张，四份教师各配三组校准，分母均为 12,000 次判断。每 120 次相当于 1 个百分点。已经多次使用同一批图，不能把 12,000 次当成 12,000 个独立样本。
- 彩色 S 为 42.925%，同批普通 GIN 为 80.575%，相差 37.650 个百分点。与原始 A 比，S 答对数增加 678 次，四份教师都提高。与同等搜索次数的 H 比，S 多答对 230 次，增加 1.9167 点，按图配对的 95% 重采样区间为 [0.6500, 3.2167]。这只涉及本次八处激活重建对照。S 对 H 的改善只在反复使用的种子 100 探索批上见到，未获独立批次 101 确认。
- [上轮的 M](../results/stage1/receiver-timing/gate-100.json)在相同彩色训练图上答对 5,199 次，准确率 43.325%。S 少答对 48 次。首批要求超过 M 至少 360 次，即 46.325%，还差 408 次。手写 S 为 89.058%，普通 GIN 为 100.000%，两项手写保护均通过。
- S 和 E 在彩色图上只差 25 次，差值为 +0.2083 点，区间为 [−0.6583, 1.0917]。只有教师 95 的 S 答对数高于 E。不能归因于去掉类别均值，也不能据此改推 E。

以下为结果出来后的分项复算。四份教师全部保留，按相同权重、图和校准种子取 `rows[].arms` 中的 `score.correct`，每位教师合计三次校准。S、E、H 取本轮，M 取上轮，已核对教师哈希、调试和校准索引、输入及校准图摘要。差值单位为答对次数。

| 彩色图教师 | 本轮 S | 上轮 M | S 减 M | S 减 E | S 减 H |
| --- | ---: | ---: | ---: | ---: | ---: |
| 41 | [1354](../results/stage1/output-calibration/100/cifar10-sp/gin/seed41.json) | [1409](../results/stage1/receiver-timing/100/cifar10-sp/gin/seed41.json) | -55 | -39 | 49 |
| 95 | [958](../results/stage1/output-calibration/100/cifar10-sp/gin/seed95.json) | [906](../results/stage1/receiver-timing/100/cifar10-sp/gin/seed95.json) | 52 | 127 | -16 |
| 12 | [1439](../results/stage1/output-calibration/100/cifar10-sp/gin/seed12.json) | [1447](../results/stage1/receiver-timing/100/cifar10-sp/gin/seed12.json) | -8 | -49 | 106 |
| 35 | [1400](../results/stage1/output-calibration/100/cifar10-sp/gin/seed35.json) | [1437](../results/stage1/receiver-timing/100/cifar10-sp/gin/seed35.json) | -37 | -14 | 91 |
| 合计 | 5151 | 5199 | −48 | 25 | 230 |

### 执行证据与复算

- 执行版本为 [46cc3bb](https://github.com/Casey-sketch-cyber/GNNTOSNN/commit/46cc3bb6e91cf05104569ae3bf8954ba55aea65a)。[双精度队列](../results/stage1/output-calibration/queue-check-gin.json)用时 5,902.118 秒。教师 41、校准 0 的双路独立选择在两套图上的所有候选轨迹、最终档位及发放次数一致。两路双精度读数的最大绝对差小于 2.23 × 10⁻¹⁶。另比 GPU 单精度与 CPU 双精度，手写 E 有两处档位不同，主方法 S 在这两组核验中没有档位差。完整读数见[手写](../results/stage1/output-calibration/check-0.json)和[彩色](../results/stage1/output-calibration/check-1.json)。
- [首批队列](../results/stage1/output-calibration/queue-100.json)占用一张空闲 RTX 6000D，完成 40,584 次候选前向。[24 组校准表](../results/stage1/output-calibration/sealed.json)全部锁定后才评分。队列内计时 485.591 秒。另计外围进程，从启动至退出共 485.735 秒。两项均在登记预算内。
- [公开清单](../results/stage1/output-calibration/published-100.json)、原始汇总和全部公开 JSON 已核对。独立从 8 份记录复算准确率、教师匹配、分差比、三版本敏感性及按图重采样区间。汇总 LF 字节 SHA-256 为 `0a364921d6036ae4d52ba9ae45f8c6101c26f5d66d75d5a8ace91ef27fb90303`。

以下命令只读已发布的文件，无需服务器、原图、私有表或教师权重。不要重新执行后面的真实队列命令。

```bash
export PYTHONPATH="$PWD/src"
python -B scripts/report_output.py results/stage1/output-calibration 100 46cc3bb6e91cf05104569ae3bf8954ba55aea65a
```

## 怎么判断

只把按类别分差选档的 S 与预先写定的参照比较。H 按八处激活重建选择，E 按未去均值的原分数选择。三者均从原 A 开始，同一顺序，每次 455 个候选前向。Sa、Ha、Ea 是只调阈值的三个对照，V 只调时机。遍历按 α 在外、λ 在内，保存 α 的下标和 λ 的八倍整数值。首层时机固定，重访位置时保留当前档的分数。只有严格更小才能更新。H 与 Ha 的选择不看读出，随候选保存其读出平移，最终只保留胜出档的平移。

- [正式选择](../src/gnn2snn/convert/output_search.py)复用 03e 的因果四步递推，不用其逐通道选择。升精度前先在工作精度完成平移。[独立搜索](../scripts/output_reference.py)由参数逐层展开，另写候选遍历和目标计算。两路均只使用 256 张无标签校准图，复算还要覆盖 1,000 张无标签调试图。双精度任何一处胜出档不同就停。
- [预检](../scripts/output_preflight.py)只从训练文件构造图。校准和双精度阶段只切出特征、坐标与边，不切标签。核对 8 份教师、03b 的阈值、03e 的 M、三套校准图和调试索引。校准前先核对全部私有来源，GPU 校准后[重新读取 24 组表](../scripts/output_seal.py)，核对候选轨迹和参数摘要。全部封存后才[构造带标签的调试批](../scripts/output_calibration.py)做一次分类，模型前向时移除标签。CPU 核验表只作比对，不参与 GPU 选择。
- [调试读数](../src/gnn2snn/convert/output_metrics.py)以同轮未经修改的原 IF 检查 A 的发放和电位。100 同时保存 03a、03e 和同轮原输出加旧平移的三个 A 参照。M 在 100 只引用[既有计数](../results/stage1/receiver-timing/gate-100.json)，101 若获放行只重放锁表。两次调试都只用训练文件。各层平方和的三项与三个交叉项针对实际输入，各臂上游不同。理论事件运算量沿用 03e 两种计法，不含搜索或监测开销。
- [原数判据](../src/gnn2snn/output_gate.py)先按教师平均同批调试图上的三份 cE，再算 S/A 与 S/H 的比值。配对差依次为 S 减 A、H、E、Sa、V。每图先合并 12 组差值，只按图重采样。公开文件没有逐图预测和标签。更换 A 使任一条件翻转时记未定。有效失败和未定均不解锁下一批，只有前者计为未获支持。

## 测试与执行顺序

使用[阶段 0 环境](STAGE0.md)。在干净仓库根目录设置 `PYTHONPATH="$PWD/src"`。不设置 `GNN2SNN_DATA`，执行 `python -m pytest -q` 可跳过四项 U1 全量重算。以下测试不加载真实图或模型权重。

| 依据 | 重点 |
| --- | --- |
| [轨迹与恒流](../tests/test_output_search.py) | 初始档、并列、逆序重访、截底、455/91/53 次、三项与交叉项 |
| [独立全搜索](../tests/test_output_reference.py) | 随机网络和合成图，两路各 1,691 次，逐档与逐位置比较 |
| [门槛](../tests/test_output_gate.py) | 等于和差一次，分差比等于 1，教师人数，按图配对，旧 A 敏感性 |
| [输入](../tests/test_output_preflight.py)和[凭证](../tests/test_output_records.py) | 拒绝标签切片、篡改、跨批、超时、重复运行与未公开确认 |
| [模拟全程](../tests/test_output_fixture.py) | 用公开元数据与合成记录检查封存、复算、判定和报告，模拟数不作为实验结果 |

以下只说明单次执行顺序。已经启动的阶段禁止重试。复核个人存储、额度、CPU 负载和设备占用后，使用已审查、已推送的同一份精确提交，在服务器独立干净副本中运行。[一次性队列](../scripts/output_queue.py)按个人根目录和登记提交确定唯一输出目录，不接收任意输出位置。`BASE` 为个人结果根目录，`DATA`、`TEACHERS`、`STAGE`、`NODE`、`RECEIVER` 为训练图、教师、阶段 1、03b 与 03e 结果的位置。环境变量须由个人配置加载。`COMMIT` 为执行提交，须与 `HEAD` 和已推送的分支一致。

```bash
export BASE PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
args=("$DATA" "$TEACHERS" "$STAGE" "$NODE" "$RECEIVER" "$COMMIT")
OUT="$BASE/gnntosnn-output-18ed42c"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 3s 21595s nice -n 10 python -B -u scripts/output_queue.py check-gin "${args[@]}"
CUDA_VISIBLE_DEVICES="" python -B scripts/report_output.py "$OUT" check-gin "$COMMIT"
```

双精度全过才在已确认空闲、任务 04 不再使用的一张卡上占用。进程预留退出时间，外层超时独立兜底。CPU 上限 6 小时，GPU 合计上限 1 小时。外层占用从启动到退出另记，确认时扣除首批实际占用。没有轮询重跑。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout -k 3s 3595s lab-run "$GPU" python -B -u scripts/output_queue.py 100 "${args[@]}"
CUDA_VISIBLE_DEVICES="" python -B scripts/report_output.py "$OUT" 100 "$COMMIT" --build
```

[导出](../scripts/report_output.py)只在服务器用一次 `--build`。离线[审计](../scripts/audit_output.py)使用相同命令去掉 `--build`，把 `OUT` 换成公开记录根目录。只复制清单中的 JSON、清单自身与汇总 Markdown。数据、权重、私有表、逐次配对差及日志均保留在服务器上。核对哈希须使用 Git 的 LF 原始字节。

只有首批全部通过、全部记录公开且三方复核同意后，才将含清单的已推送提交取到执行副本的 `refs/remotes/public/03f-100`。不切换执行提交。确认队列阶段参数改成 `101`，额外带 `--publication` 和对应的完整提交号，外层超时扣除已用时长。程序从该提交逐一比对公开文件。任何中断、预算耗尽、非有限读数、来源不符或核查失败均保留已生成的全部文件，按未定停止。
