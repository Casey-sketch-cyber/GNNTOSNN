# 四步诊断的独立复算

2026-12-23，Codex。只读已合并的 JSON，不读图片、标签文件、权重或断点。以下计算均为事后描述，不能用来锁定模型或重判原关口。结论与范围见[讨论稿](stage1-low-step.md)。

## 输入和配对

- 原图 GIN 训练调试批。每个数据集 1,000 张，校准种子 0、1、2，教师种子 41、95、12、35。用 [03a](../../results/stage1/attribution/debug/)、[03b](../../results/stage1/if-threshold/100/)、[03c](../../results/stage1/pool-threshold/100/) 和 [03d](../../results/stage1/static-bias/100/) 的同名文件。检查图索引、校准图、权重、配置和输入摘要，以及同组教师准确率。四个教师乘三次校准用了同一批图片，不能当作 12,000 张独立图片。
- 每一组取四轮 A、新阈值、池化阈值和静态偏置中的全部可因果执行记录，分别有 3、3、3 和 12 项。第 4 轮包含只改读出和辅助版本，详见[版本表](../../tasks/03d-codex-static-bias.md)。排除干预 B、C、Q、L。先在同一教师和校准种子下取这 21 项里最高的**整批**准确率，再平均 12 组，不对每张图单独选。这只约束在这 21 项之间选择的策略，不能约束连续阈值搜索、未保存候选、集成或新方案。上界利用了已知成绩，不能部署。
- [03a 干预定义](../../tasks/03a-codex-stage1-attribution.md)中 A、B、C、Q 的 θ 相同，各自重估读出平移。逐通道与入度分开。L 只存有原图逐通道，保留前三个原网络块，不能与 Q 相减分离误差。
- [原验证记录](../../results/stage1/conversion/cifar10-sp/)只算单精度逐通道，排除带 `double=true` 的核验项。[三段误差](../../results/stage1/error_parts/cifar10-sp/)沿用原置换次序，三段的单位均为相对平方误差，不能按准确率百分点解释。

## 复算结果

| 训练图 | 事后 21 选 1 | 第四轮 DC | 第四轮 DD | 入度 C 超过所选的组数 | 入度 Q 超过所选的组数 | C 最小优势 | Q 最小优势 | Q 平均优势 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CIFAR10-SP | 43.442% | 42.642% | 42.700% | 11/12 | 12/12 | −0.200 点 | 0.900 点 | 11.717 点 |
| MNIST-SP | 87.200% | 86.775% | 86.383% | 12/12 | 12/12 | 4.600 点 | 7.200 点 | 9.650 点 |

CIFAR10-SP 的 C 在一组配对中低于事后最高成绩 0.200 点。不能说每一种时序替换都对每个设置有利。DD 只是旧辅助参照，原第四轮主版本仍是 DC。

[末层读数](../../src/gnn2snn/convert/attribution.py)按所有节点与通道计数。[终态标记](../../src/gnn2snn/convert/intervene.py)分别指发过且末电位小于零、未发满且末电位不小于 θ。原 A 逐通道 CIFAR10-SP 最后一个 ReLU 这两类的占比分别是 10.734% 和 1.404%。对应位置的激活误差平方和除以**所有位置教师激活的平方和**为 4.126% 和 0.874%。这两个数既不以全部误差为分母，也不能代表有多少图片因此被分错。

## 只读核对

在仓库根目录用 Python 3.11 以上执行下列代码。每格完整包含四位教师、每位三次校准，十二项等权与先校准后教师相同。输出先是训练调试批，再是彩色验证批。同时按列核对本页汇总表，没有调用转换或训练接口。

```python
from pathlib import Path
from statistics import mean
import json

root = Path('results/stage1')
parts = ('attribution/debug', 'if-threshold/100', 'pool-threshold/100', 'static-bias/100')
for ds in ('cifar10-sp', 'mnist-sp'):
    cells = []
    for seed in (41, 95, 12, 35):
        files = [json.loads((root / d / ds / 'gin' / f'seed{seed}.json').read_bytes())
                 for d in parts]
        for k in ('weights_sha256', 'config_sha256', 'archive_sha256', 'graphs_sha256',
                  'indices_sha256', 'calibration_sha256', 'cell'):
            assert all(f[k] == files[0][k] for f in files)
        for f in files:
            assert f['validation'] is False and f['count'] == 1000
            assert f['seed'] == seed and f['steps'] == 4
            assert [r['c'] for r in f['rows']] == [0, 1, 2]
        for a, b, c, d in zip(*(f['rows'] for f in files), strict=True):
            p = a['methods']
            groups = (p['A'], b['new'], c['new'], d['metrics'])
            assert [len(g) for g in groups] == [3, 3, 3, 12]
            runs = [r for g in groups for r in g.values()]
            extra = [r for m in p.values() for r in m.values()]
            ann = {round(r['drop'] + r['accuracy'], 6) for r in runs + extra}
            assert len(ann) == 1
            row = {'ANN': ann.pop(), 'best21': max(r['accuracy'] for r in runs),
                   'DC': d['metrics']['DC']['accuracy'], 'DD': d['metrics']['DD']['accuracy']}
            for method in 'ABCQ':
                row[method] = p[method]['degree']['accuracy']
                row[method + '_ch'] = p[method]['channel']['accuracy']
            row['L_ch'] = p['L']['channel']['accuracy']
            last = p['A']['channel']['layers']['blocks.3.mlp.5']
            for key in ('early', 'late', 'early_energy', 'late_energy', 'bias'):
                row[key] = 100 * last[key]
            cells.append(row)
    assert len(cells) == 12
    # 直接核对上表的整行，避免将 C、Q 的最小优势互换。
    avg = lambda k: mean(x[k] for x in cells)
    delta_c = [x['C'] - x['best21'] for x in cells]
    delta_q = [x['Q'] - x['best21'] for x in cells]
    fields = [ds.upper(), *(f'{avg(k):.3f}%' for k in ('best21', 'DC', 'DD')),
              *(f'{sum(v > 0 for v in a)}/12' for a in (delta_c, delta_q)),
              *(f'{v:.3f} 点'.replace('-', '−') for v in
                (min(delta_c), min(delta_q), mean(delta_q)))]
    document = Path('docs/research/stage1-low-step-audit.md').read_text(encoding='utf-8')
    rows_in_table = [line for line in document.splitlines() if line.startswith(f'| {fields[0]} |')]
    assert rows_in_table == ['| ' + ' | '.join(fields) + ' |'], fields
    print(ds, {k: round(mean(x[k] for x in cells), 6) for k in cells[0]})
    for k in ('C', 'Q'):
        delta = [x[k] - x['best21'] for x in cells]
        print(k, sum(v > 0 for v in delta), round(min(delta), 6), round(mean(delta), 6))

for model in ('gcn', 'gin', 'monet', 'gcn_plus', 'gin_plus'):
    def rows(folder):
        return json.loads((root / folder / 'cifar10-sp' / f'{model}.json').read_bytes())['rows']
    val = [v for v in rows('conversion') if not v['double']]
    err = rows('error_parts')
    for records in (val, err):
        assert len({(v['seed'], v['c']) for v in records}) == len(records) == 12
    print(model, mean(v['accuracy'] for v in val))
    for t in ('4', '8', '16', '32'):
        acc = mean(v['methods']['channel'][t]['accuracy'] for v in val)
        increments = [mean(v['errors'][t][j] for v in err) for j in range(3)]
        print(t, round(acc, 6), [round(x, 6) for x in increments])
```
