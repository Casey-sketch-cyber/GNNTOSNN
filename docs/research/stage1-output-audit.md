# 第五轮之后，哪种误差更能反映分类变化

2026-12-23，Codex。仅复算已经公开的 GIN 四步训练图记录。Claude 独立重算了固定分组和跨轮对比，Gemini 独立重算了第五轮和前几轮的反例。**没有重新跑网络。以下分析是在看到准确率之后做的，不能用来判断新方法已经有效。**

## 读数怎么理解

一张图有十个类别得分。相同的数加到十个得分上，不改变第一名。原 [E](../../src/gnn2snn/metrics/__init__.py) 对这种变化也会计入误差。[去类均的 cE](../../src/gnn2snn/convert/attribution.py) 先对每张图分别减去该网络十个得分的平均值，再算相对平方误差。设 x 是某张图的 K 个数，则

$$
\sum_{i<j}(x_i-x_j)^2=K\sum_i(x_i-\bar x)^2.
$$

将等式分别用于两网络得分之差和教师得分，按图求和再相除，就得到 cE。它等于所有类别两两分差的相对平方误差。校准图上估计的**逐类别**读出平移先加，和这里按图去均值是两件事。cE 仍不保证第一名不变。例如教师打分为 (0.51, 0.49)，预测 (0.49, 0.51) 比 (0.9, 0.1) 的 cE 更小，却只有后者保留了第一名。

另两种量是 H 和末次数误差。H 先在每个 ReLU 处把激活差平方和除以教师激活平方和，八处等权平均。末次数误差取[第五轮](../../results/stage1/receiver-timing/summary.md)七处时变层的均值，每层参照各自上游的参考次数。它衡量发放偏差，不能替代输出误差。

## 哪个指标与少认错图片同向

在同一教师和同一校准种子内比较两种做法。误差较小的那一种答对更多才记一次同向。准确率相等的配对计入总数，不记同向。每个数据集均只有种子 100 的 1,000 张图，多种方法共用图片和权重。配对并不独立，三个比较范围还有重叠，**不能把表中计数当作独立试验或相加做显著性检验**。

- **只比三种阈值**。固定为逐通道、按入度、随机三种分组中的一种，再比较 [03a 的 A](../../results/stage1/attribution/debug/)、[03b](../../results/stage1/if-threshold/100/)、[03c](../../results/stage1/pool-threshold/100/) 的同一分组。每套图 4 个教师 × 3 次校准 × 3 种分组 × 3 对。单列逐通道子集。
- **只比时机**。用 [03e](../../results/stage1/receiver-timing/100/) 的 A、M、R、J，每组 6 对。
- **跨轮**。用[前四轮 21 项](stage1-low-step-audit.md)加 M、R、J，前四轮含 [03d 的全部 12 项](../../results/stage1/static-bias/100/)。不重复计入 03e 的同轮 A。每组 24 选 2，共 276 对。不同组别、读出和校准方法混在一起，只用于检查现象对比较范围的敏感程度。

| 训练图 | 范围 | 总对数 | 正确数相同 | cE 同向 | E 同向 | H 同向 | 末次数误差同向 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 彩色 | 三种阈值 | 108 | 0 | 93 | 67 | 43 | 未记录同口径数据 |
| 彩色 | 其中逐通道 | 36 | 0 | 32 | 27 | 10 | 未记录同口径数据 |
| 彩色 | 时机 | 72 | 0 | 66 | 64 | 63 | 60 |
| 彩色 | 跨轮 | 3,312 | 36 | 2,859 | 2,489 | 1,945 | 未记录同口径数据 |
| 手写 | 三种阈值 | 108 | 1 | 93 | 93 | 84 | 未记录同口径数据 |
| 手写 | 其中逐通道 | 36 | 1 | 29 | 29 | 29 | 未记录同口径数据 |
| 手写 | 时机 | 72 | 3 | 56 | 56 | 54 | 53 |
| 手写 | 跨轮 | 3,312 | 45 | 2,767 | 2,772 | 2,671 | 未记录同口径数据 |

**限制一，不能从调试图倒推出校准效果。** 上表在同一批 1,000 张图上同时量误差和正确数。改用 256 张无标签校准图的原 E 去对应这 1,000 张图的正确数，三种阈值的同向数变成彩色 54/108、手写 92/108。同一比较中，校准 E 和调试 E 的变化在彩色 91/108 对、手写 93/108 对中方向一致。这说明一个误差指标本身有一定延续性，仍不能保证有助于分类。旧记录没有同等完整的校准 cE 对照。新假设必须面对从校准图迁移到其他图的风险。

**限制二，H 在部分比较中偏弱。** 彩色比较三种阈值时，教师 41、95、12、35 的 H 同向数各为 5、24、6、8，每位 27 对。其中三位大多反向。若未来胜过 H，结论只针对这种激活重建目标。固定阈值而改变时机时，H 的同向数有 63/72。

**限制三，个别教师能主导合计。** 彩色跨轮比较中，cE 和 E 指向相反、且正确数能分出高低的配对里，cE 对 463 次，E 对 93 次。其中教师 95 就有 385 对 54。其余三位合计 78 对 39，教师 35 单列为 22 对 23。手写跨轮为 2 对 7，不能据此称 cE 普遍更好。

**限制四，减小平均误差不保证提高平均准确率。** 彩色逐通道从 03a 的 A 到 03b，H 从 0.48100 降到 0.33304，cE 从 0.80037 降到 0.67049，准确率却从 37.250% 降到 33.167%。其中教师 95 的 cE 从 1.62768 降到 0.86216，另三位均上升。单看总平均会掩盖差异。应报告每位教师的方向，并将答对多少放在首位。

## 只读复算

在仓库根目录用 Python 3.11 以上运行。代码只依赖标准库。先核对图、校准索引、教师、配置和样本范围，逐行检查 03c 归档的前两轮数据，再计算表格。输出中 calE 是校准 E，Q4 是末次数误差。每组末尾的两个计数依次为 cE 对且 E 错、E 对且 cE 错。最后一项为 03e 中 96 次校准读出计时的算术平均，每次约 0.009437 秒，仅用于估计前向规模，不含新目标的开销。

```python
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

P = Path('results/stage1')
PATHS = ('attribution/debug', 'if-threshold/100', 'pool-threshold/100',
         'static-bias/100', 'receiver-timing/100')
SEEDS = (41, 95, 12, 35)
BINS = ('channel', 'degree', 'random')
SITES = {f'blocks.{i}.mlp.{j}' for i in range(4) for j in (2, 5)}


def metrics(raw):
    table = raw['layers']
    assert set(table) == SITES
    row = raw.get('score', raw)
    correct = round(row['accuracy'] * 10)
    assert abs(row['accuracy'] * 10 - correct) < 1e-8
    values = dict(n=correct, cE=row['centered_error'], E=row['error'],
                  H=mean(v['error'] for v in table.values()))
    if 'score' in raw:
        values['Q4'] = mean(v['final_mse'] for k, v in table.items()
                            if k != 'blocks.0.mlp.2')
    return values


def observations(ds):
    for seed in SEEDS:
        group = [json.loads((P / part / ds / 'gin' / f'seed{seed}.json').read_bytes())
                 for part in PATHS]
        for k in ('indices_sha256', 'calibration_sha256', 'weights_sha256',
                  'archive_sha256', 'graphs_sha256', 'config_sha256', 'cell'):
            assert all(f[k] == group[0][k] for f in group)
        for f in group:
            assert f['steps'] == 4 and f['seed'] == seed
            assert not f['validation'] and f['count'] == 1000
            assert [r['c'] for r in f['rows']] == [0, 1, 2]
        for a, b, c, d, e in zip(*(f['rows'] for f in group), strict=True):
            assert len({x['cal_graph_sha256'] for x in (b, c, d, e)}) == 1
            assert a['q'] == b['q'] == c['q'] == d['q'] == e['q']
            assert a['methods']['A'] == c['old'] and b['new'] == c['node']
            records = (c['old'], c['node'], c['new'])
            assert all(set(t) == set(BINS) for t in records)
            assert len(d['metrics']) == 12 and set(e['arms']) == set('AMRJ')
            for name in BINS:
                pool = [dict(metrics(t[name]), calE=c['cal_error'][k][name])
                        for t, k in zip(records, ('old', 'node', 'new'), strict=True)]
                yield 'threshold', seed, name, pool
            yield 'timing', seed, 'channel', [metrics(e['arms'][k]) for k in 'AMRJ']
            old = [metrics(t[k]) for t in records for k in BINS]
            old.extend(metrics(v) for v in d['metrics'].values())
            old.extend(metrics(e['arms'][k]) for k in 'MRJ')
            assert len(old) == 24
            yield 'all24', seed, 'all', old


def compare(groups, section, seed=None, name=None):
    pairs = [(a, b) for label, s, bins, arms in groups if label == section
             and seed in (None, s) and name in (None, bins)
             for a, b in combinations(arms, 2)]

    def hit(a, b, k):
        return (a[k] - b[k]) * (a['n'] - b['n']) < 0

    agree = {k: sum(hit(a, b, k) for a, b in pairs) for k in pairs[0][0] if k != 'n'}
    choices = [sum(hit(a, b, k) and (a[h]-b[h]) * (a['n']-b['n']) > 0 for a, b in pairs)
               for k, h in (('cE', 'E'), ('E', 'cE'))]
    return (len(pairs), sum(a['n'] == b['n'] for a, b in pairs), agree, choices)


for ds in ('cifar10-sp', 'mnist-sp'):
    groups = list(observations(ds))
    assert len(groups) == 60
    for seed in (None, *SEEDS):
        data = [arms for label, s, name, arms in groups if label == 'threshold'
                and name == 'channel' and seed in (None, s)]
        for j in (0, 1):
            print(ds, seed, ('03a', '03b')[j], mean(t[j]['n'] for t in data) / 10,
                  [mean(t[j][k] for t in data) for k in ('E', 'cE', 'H')])
    for label in ('threshold', 'timing', 'all24'):
        print(ds, label, compare(groups, label))
        for s in SEEDS:
            print(s, compare(groups, label, s))
    print('calE vs E', sum((a['E'] - b['E']) * (a['calE'] - b['calE']) > 0
          for label, _, _, table in groups if label == 'threshold'
          for a, b in combinations(table, 2)))
    print('threshold channel', compare(groups, 'threshold', name='channel'))

cal = [t['readout_seconds'] for f in (P / 'receiver-timing/100').glob('*/gin/seed*.json')
       for r in json.loads(f.read_bytes())['rows'] for t in r['cal']['arms'].values()]
assert len(cal) == 96
print('03e readout seconds', mean(cal))
```
