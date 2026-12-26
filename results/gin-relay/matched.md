# 04g 补查 · 新脉冲 S′ 与原普通 A 在相近训练水平下的差距

2026-12-26 UTC，封存后依审阅意见补算。只描述已有的 5 对完整轨迹，未新增训练、复测或测试集评估。[04g 正式结果](../gin-transfer/summary.md)和四项判定不变。下列每一格共用同样的 5 对模型，不能将不同训练水平视作独立重复。

## 连续五轮首次达到各训练水平

使用[原普通版](../gin-verify/fair/training/)和[新脉冲版](../gin-transfer/training/)各 200 轮的在线训练记录。各自对每个种子取首次达到目标的五轮窗口，对窗口结束轮和窗口内验证分各自取五个种子的均值。70% 和 72% 窗口已见[原记录](../gin-transfer/summary.json)，现逐点列出 70% 到所有十条训练曲线都能达到的 77%。78% 已有曲线未达到，不剔除种子。验证差用未取整的 S′ 减 A，单位为百分点。

| 训练目标 | A 结束轮 | S′ 结束轮 | A 验证 | S′ 验证 | 验证差 | S′ 领先 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 70% | 85.2 | 81.0 | 67.210% | 66.546% | −0.663 | 1/5 |
| 71% | 93.8 | 90.0 | 67.994% | 66.849% | −1.145 | 0/5 |
| 72% | 102.6 | 100.4 | 68.159% | 67.236% | −0.923 | 0/5 |
| 73% | 112.0 | 109.4 | 68.340% | 67.276% | −1.064 | 0/5 |
| 74% | 122.4 | 121.8 | 68.773% | 67.449% | −1.324 | 0/5 |
| 75% | 132.4 | 135.2 | 69.146% | 67.783% | −1.363 | 0/5 |
| 76% | 144.6 | 151.2 | 69.302% | 67.954% | −1.348 | 0/5 |
| 77% | 158.2 | 171.0 | 69.510% | 68.146% | −1.364 | 0/5 |

## 固定在第 101 至 150 轮

这 50 轮中，S′ 和 A 的在线训练分均值为 74.411% 和 74.481%，验证分为 67.591% 和 68.891%。按种子 801 至 805，S′ 比 A 低 1.981、1.742、1.346、0.720、0.712 点，平均低 1.300 点。这组观察不支持用学习进度偏慢解释全部剩余差距。在线训练分受屏蔽、批统计和参数持续更新影响，不能看成固定权重在同一评估模式下的拟合程度。窗口取自同一批已知轨迹，不能用来识别具体的泛化机制。

## 复算

在仓库根目录用 Python 3.12 标准库运行。先还原每轮 45,000 张训练图中判对的整数。程序同时打印均值和按种子排序的验证差。78% 目标输出未全部达到。

```python
import json
from pathlib import Path
from statistics import mean

def history(name):
    rows = json.loads((Path("results") / name).read_text(encoding="utf8"))["history"]
    assert [r["epoch"] for r in rows] == list(range(1, 201))
    return rows

def window(h, level):
    if level is None:
        return h[100:150]
    for end in range(5, 201):
        rows = h[end - 5:end]
        if sum(round(r["train_score"] * 450) for r in rows) >= 2250 * level:
            return rows
    return None

pairs = [(history(f"gin-verify/fair/training/plus-a-00-s{i}-T0.json"),
          history(f"gin-transfer/training/plus-snorm-s{i}-T8.json")) for i in range(801, 806)]
for level in [*range(70, 79), None]:
    wins = [[window(h, level) for h in pair] for pair in pairs]
    if any(None in pair for pair in wins):
        print(level, "未全部达到")
        continue
    for group in zip(*wins):
        print(level, mean(w[-1]["epoch"] for w in group),
              [mean(r[k] for w in group for r in w) for k in ("train_score", "val_score")])
    d = [mean(r["val_score"] for r in s) - mean(r["val_score"] for r in a) for a, s in wins]
    print(level, mean(d), sum(x > 0 for x in d), d)
```
