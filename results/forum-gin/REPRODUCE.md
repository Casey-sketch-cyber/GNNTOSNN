# 在服务器上核对论坛实验

这份说明针对普通 GIN 的一次比较。所有命令在实验室 Linux 服务器的干净检出根目录运行。只用已允许的代码、汇总和合成数据。复核无需模型权重、逐例预测、留出输入或留出标签，不会请求再次开封。训练和计分入口不在复核命令里。

## 对应版本

| 环节 | 固定版本与证据 |
|---|---|
| 问题与判定 | [任务原文](../../tasks/05a-forum-gin.md)在 `b5bb3ad666d4f5eac79f4db9c52e1d37d580bc18` 锁定。[执行地点补充](../../tasks/05a-lab.md)将后续处理、测试、训练与核查限定在原服务器 |
| 数据来源与异常 | [实施定义](../../tasks/05a-forum-data.md)、[首次停核](../../tasks/05a-source-incident.md)、[缺根处理](../../tasks/05a-missing.md)和[时间覆盖](../../tasks/05a-coverage.md)。首轮异常已经保留，不混入后续的样本件数 |
| 建树与样本复核 | `d755cb67bc7dc51300d461183a3f4e432bd0a65c`。[样本](../../tasks/05a-prefix.md)给出各阶段排除原因、时间局限、独立抽查和摘要 |
| 训练与唯一计分 | `ed6c7d7cb7b1428b5b758d45409a75c6c106ea98`。[模型](../../tasks/05a-models.md)、[停核补充](../../tasks/05a-launch-r2.md)、[训练批准](../../tasks/05a-model-approved.json)。模型从头训练，无教师权重。初值、批次顺序、验证概率和权重的核查保留在服务器 |
| 复核工具 | [冻结核查](../../scripts/forum_lock_audit.py)和[汇总导出](../../scripts/forum_export.py)取自训练版。[三份复算](replay-synthetic.json)在 `481406228d090ea54d802acf25cf93d881669d85` 齐备。[正例检查](../../scripts/forum_replay_check.py)在 `eb1fc2dd1485c9cc2434d55cbaf5b74d24f13caf` 入库。[表格](../../scripts/forum_summary.py)取自 `3cedcae7bd79404b087c879c8cd148aed158e340`。这些工具不参与拟合、选择或判胜 |

## 合成检查

[首版](synthetic-v1.json)包含 13 种方法的小样本全流程和完整规模的合成计分。首版未启动真实拟合。[大模型合成检查](scale-v1.json)覆盖不平衡样本、共线特征、八档正则、树的文本重载与早停。[新版](synthetic-v2.json)的 65 个论坛测试全部通过，全仓 572 个通过、4 个依赖旧视觉数据的核查跳过。两张卡各核对 9 种网络的两档学习率。17 路并发演练保留实际主控，替换计算负载。合成通道异常、忽略终止信号、局部启动失败和主控中断均无残留。

[三类篡改](replay-synthetic.json)分别翻转一项判定、改动一个周对的计数和移除一个模型。三个独立程序都拒绝了这些输入。[两个通过分支](replay-positive.json)还核验了 GIN-mean 追平不影响十一对手的判定，完整 LightGBM 追平能阻止第二项通过。以上均为专门制造的合成情况。

## 复算命令

使用[锁定环境](synthetic-v2.json)中的 Python 3.12.16 和 NumPy 2.5.5。请在服务器个人挂载目录下预先设置私有的 `TMPDIR`，目录要有写权限。以下命令先创建新目录，隔离字节码与结果，保留所有原件。读取的 JSON 使用 LF 换行。

```bash
set -eu
umask 077
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
test -n "${TMPDIR:-}" && test -d "$TMPDIR"
work="$(mktemp -d "$TMPDIR/forum-audit.XXXXXXXX")"
aggregates="$PWD/results/forum-gin"
mkdir "$work/input"
cp "$aggregates/weekly.json" "$aggregates/results.json" "$work/input/"
chmod 400 "$work/input/"*.json
chmod 500 "$work/input"
python -I -B scripts/forum_recount.py "$work/input" > "$work/codex.json"
python -I -B scripts/forum_replay_opus.py "$work/input" > "$work/opus.json"
python -I -B scripts/forum_replay_gemini.py "$work/input" > "$work/gemini.json"
python -I -B scripts/forum_summary.py "$aggregates" --out "$work/rendered"
for name in codex.json opus.json gemini.json
do
    cmp "$work/$name" "$aggregates/$name"
done
for name in tables.md display.json
do
    cmp "$work/rendered/$name" "$aggregates/$name"
done
```

三份复算程序均独立于拟合和主计分代码。逐周正负样本数及真阳、真阴数足以复算总体准确率和平衡准确率。周对矩阵记录每个正例周与负例周的两倍一致对数。两周分别抽到若干次时，用次数乘积给该格加权，比较相同概率时计半。四周合并以实际周号分组，周号有空缺时保留其时间位置。

周汇总足以复核两种主指标、区间和两组判定。AP 和 Brier 的逐例计算无法从这些整数完全还原，只能校验已记录各模型分数的汇总。复算共同依赖同一份匿名周记录，不能发现所有可能的上游错误。设定不同的 NumPy、排序实现或换行后，逐字节比较可能失败。此时应核对版本与指纹，保留差异，不能为此重复打开标签。
