# 05b · 如何核对结果

任务仅对普通图分类模型比较。原始图、训练过程文件、逐折数据包、模型参数与逐图预测均留在原实验室服务器。个人目录和设备编号以原服务器配置为准。项目负责人要求所有测试、训练、核算和统计均在该服务器运行。

## 公开的核对入口

| 要核什么 | 入口与范围 |
|---|---|
| 输入和数据划分 | [原件校验值、软件版本](../../tasks/05b-prepare.md)，[图统计、每折类别、分组、换边](manifest.json) |
| 模型与选择 | [初始约定](../../tasks/05b-reddit-gin.md)，[预算修订](../../tasks/05b-budget.md)，[模型、网格、训练与重载](../../tasks/05b-fit.md) |
| 已知的开发异常 | [核索引问题](../../tasks/05b-kernel.md)，[启动预检问题](../../tasks/05b-preflight.md)，[实际处理](intake.md) |
| 每个阶段 | [准备许可](../../tasks/05b-prepare-approved.json)，[实际拟合许可](../../tasks/05b-fit2-approved.json)，[推理约束](../../tasks/05b-predict.md)，[计分约束](../../tasks/05b-score.md) |
| 两套统计程序 | [主程序](../../scripts/countgin/report.py)和[主指标](../../scripts/countgin/metrics.py)，[独立复算](../../scripts/countgin/recheck.py) |

下面只说明如何从**已发布的匿名统计**复核。数据准备、拟合、无标签预测与计分是分别审批、各自独占输出的一次性历史步骤，本说明不授权重做任何一步。程序的仓库根目录须有完整的本分支提交历史。不能用下载 ZIP、仅拷几个脚本或展开后不带 Git 历史的目录代替。

## 只从汇总文件重建

在原 Linux 环境使用 Python 3.12.16、[项目依赖](../../requirements/linux-cu128.lock)和 [05b 额外依赖](../../requirements/countgin.lock)。从已经核验的干净仓库根目录启动。预先设置好原服务器个人临时目录及 `OUT`，后者须指向仓库外从未使用的新目录。所有命令均不需要显卡、原始数据目录或私有断点。

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD/scripts:$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${OUT:?需指定新的原服务器输出目录}"
srcdir="$PWD/results/reddit-gin"
python -B -m countgin.report "$srcdir" "$OUT"
python -B scripts/countgin/recheck.py "$srcdir" "$OUT" "$OUT/recheck.json"
cmp "$srcdir/tables.md" "$OUT/tables.md"
```

- [报告程序](../../scripts/countgin/report.py)先核计分进程独立输出的摘要、审批表、阶段时序、文件来源、每折片段和计分后代码未修改。发布时表格与输入 JSON 放在同一目录，这样表内相对链接才指向仓库文件。新生成的临时目录只用于数值与文本比对。
- [复算程序](../../scripts/countgin/recheck.py)从混淆计数的错误数、各签名大小层的错误数出发，逐一复核三种指标、每折配对、18 个对比及 20 个对手。分数用有理数处理，t 分位数单独由积分求得。重新按四个配置的 V 结果判断入选对象、检查训练记录和旧预算回放摘要。数值容差为 1e-7，若计数、状态、名次或判定不一致直接报错。它没有第二次看逐图真值，也不能独立发现服务器上配对前的所有错误。
- `summary.json` 的 version 记录生成报告时的提交。用后续只增加文档或回执的版本重建时，版本号及由此产生的文件摘要可不同。应比较 inputs 和 datasets 两部分，以及整份中文表。以原提交原环境生成时再对比文件字节。
- 例如 `counts.json` 中 rb 的第一个元素是二分类第 0 外折。其 gind 下按 5211、5212、5213 排列。每份记录的 confusion 行表示真值、列表示预测。by_size 的三个数依次是同签名组大小、该大小下总图数和其中答对图数。各方法用完全相同的十个分折。网络三份成绩按模型平均，不投票。复算当前已发布的汇总也可把上述第二个命令中的第二个参数换为 `"$srcdir"`，输出仍须写到新位置。

## 合成验证覆盖的界限

- [进程演练](../../tests/countgin_dry_release.py)使用全新的随机图和模拟分折，在测试内部替换审批和训练轮数，仅两轮。覆盖 30 折、120 次分组拟合任务、60 次无标签外推任务、一次配对以及重复调用被拒。CPU 版限制两路并发，不占正式训练的显卡。模拟流程通过不能代替真实审批与正式版本核验。
- [保护测试](../../tests/test_countgin_release.py)用模拟数据检查重载、顺序、越折、权限及失败后的状态。[指标测试](../../tests/test_countgin_metrics.py)包括折大小不同、先集成的错误口径、刚好跨过 2 点和 15 次受限的边界。[报告测试](../../tests/test_countgin_report.py)构造自洽的三库匿名计数，用篡改对比、摘要和脚本的反例测试双重检查。
- 所有 SHA256 都用于发现文件差异，不能替代身份认证。T/V 与 H/Y 是外折中的角色。其他折会把同一张图用于不同角色。文件权限和程序检查用于防误用，并不创造相互独立的新数据。

## 核对本轮汇总与用时

[数据与时间线](intake.md)列出执行顺序。[无标签推理许可](../../tasks/05b-predict-approved.json)与[预测回执](predicted.json)、[唯一计分许可](../../tasks/05b-score-approved.json)与[输出摘要](score.sha256)逐项对应。[合成反传核查](extrema.md)只在原环境使用人工图，不能用来推算实图准确率。以上所有涉及实图的步骤均已结束，不再运行。

[研究总结](summary.md)里的计时来自[拟合回执](fitted.json)与[逐次训练记录](trials.json)。下面为已经使用过的统计口径，仅涉及匿名记录。各单次用时含[训练函数](../../scripts/countgin/learn.py)内初始化、训练、验证、保存、重载以及训练集复查，未含进程外排队。计时只描述本轮。

```bash
python -B - <<'PY'
import json, statistics, datetime, pathlib
d=pathlib.Path('results/reddit-gin')
r=json.loads((d/'fitted.json').read_text())
t=datetime.datetime.fromisoformat
print('fitting elapsed', t(r['frozen'])-t(r['started']))
tr=json.loads((d/'trials.json').read_text())
for k in ('rb','r5','n1'):
 for m in ('gin','gind'):
  v=[x for x in tr[k] if x['final'] and x['method']==m]
  assert len(v)==30 and all(x['seed'] in (5211,5212,5213) for x in v)
  sec=[x['seconds'] for x in v]
  print(k,m,'median_s',round(statistics.median(sec),2),'min',round(min(sec),2),'max',round(max(sec),2),'median_epochs',statistics.median(x['stopped'] for x in v))
PY
```
