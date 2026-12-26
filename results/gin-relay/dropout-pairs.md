# 用同一方向读两轮 dropout 对照

2026-12-26 UTC。研读[相近文献](../../docs/research/gin-regularization.md)之后补算。以下只用已封存的开发验证轨迹，未另行训练或评测。原 [04f 六项判定](../gin-mechanism/summary.md)、[04g 四项判定](../gin-transfer/summary.md)和[04h 局部测量](../gin-noise/summary.md)均保留。

## 两组对照都从不加算到加

**在原 GIN 和原 GIN+ 中，逐个种子比较，普通版的验证收益每次都高于脉冲版。** 这不意味着脉冲版本身会退步。强档 5 次脉冲版都有收益。标准档 6 次中有 3 次收益为正。两个表述可以同时成立。

| 骨架和 dropout 改动 | 种子 | 普通版收益 | 脉冲版收益 | 普通多获益 |
| --- | ---: | ---: | ---: | ---: |
| GIN，0% 至 10% | 801 | 3.76 | −0.10 | 3.86 |
| GIN，0% 至 10% | 802 | 3.44 | −0.94 | 4.38 |
| GIN，0% 至 10% | 803 | 2.44 | 0.78 | 1.66 |
| GIN，0% 至 10% | 804 | 3.00 | 1.02 | 1.98 |
| GIN，0% 至 10% | 805 | 2.66 | −0.18 | 2.84 |
| GIN，0% 至 10% | 806 | 2.90 | 0.96 | 1.94 |
| GIN+，0% 至 5% | 801 | 3.80 | 0.64 | 3.16 |
| GIN+，0% 至 5% | 802 | 4.20 | 1.56 | 2.64 |
| GIN+，0% 至 5% | 803 | 3.38 | 0.74 | 2.64 |
| GIN+，0% 至 5% | 804 | 3.18 | 1.38 | 1.80 |
| GIN+，0% 至 5% | 805 | 2.46 | 0.18 | 2.28 |

- 单位为百分点。每次都取各自最早达到最高验证分的轮次。以 5,000 张图的命中整数先相减，再取均值。标准档平均收益为普通版 +3.033、脉冲版 +0.257。普通版多获益 2.777。原强档分别为 +3.404、+0.900，普通版多获益 2.504。表中均值与差额均独立取整。
- 04f 第 2 项事前提问方向是**去掉**强档的 dropout。去掉后，脉冲版本身少了 0.900 点。虽然相对差距缩小，但不符合自身提升要求，原判仍为未定。列出 6 对和 5 对方向只为便于理解，不能当成同一个剂量的 11 次独立重复。
- 这两组没有在[新增归一化的强档](../../docs/GIN-TRANSFER.md)上改变过屏蔽概率。不能由此断言该骨架无效。已知的干预方向没有给出脉冲版比普通版额外受益的正证据。

### 从旧记录复算

在仓库根目录用 Python 3.12 执行。读取[原配方训练记录](../gin-verify/fair/training/)、[干预训练记录](../gin-mechanism/training/)和[选轮凭据](../gin-mechanism/probes/)。

```python
from pathlib import Path
import json
from statistics import mean

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def best(model, arm, seed):
    steps = 8 if arm.startswith("s") else 0
    folder = Path("results/gin-mechanism")
    key = f"{model}-{arm}-s{seed}-T{steps}"
    probe = read(folder / "probes" / f"{key}.json")
    if arm in ("a", "s"):
        folder = Path("results/gin-verify/fair")
    record = read(folder / "training" / (probe["training_key"] + ".json"))
    selected = max(record["history"], key=lambda r: r["val_score"])
    assert selected["epoch"] == probe["selected_epoch"] == record["selected_epoch"]
    return round(selected["val_score"] * 50)

for model, count, arms in [("gin", 6, [("a", "ad10"), ("s", "sd10")]),
                           ("plus", 5, [("anodrop", "a"), ("snodrop", "s")])]:
    rows = []
    for seed in range(801, 801 + count):
        a, s = [best(model, hi, seed) - best(model, lo, seed) for lo, hi in arms]
        rows.append((a/50, s/50, (a-s)/50))
        print(model, seed, rows[-1])
    print(model, [round(mean(x), 3) for x in zip(*rows)])
```

## 补归一化以后，脉冲版与同改普通版还差多少

沿用[对原普通版的补查](matched.md)中连续五轮首次达到给定在线训练水平的算法，增加[归一化普通版 A′](../gin-transfer/training/)一列。每个水平五个种子完整。A 为原普通版，S′ 为补归一化的脉冲版。差值单位为百分点。

| 训练水平 | A 验证 | A′ 验证 | S′ 验证 | S′ 减 A′ | S′ 高于 A′ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 70% | 67.2096% | 66.8456% | 66.5464% | −0.2992 | 1/5 |
| 71% | 67.9936% | 67.1408% | 66.8488% | −0.2920 | 1/5 |
| 72% | 68.1592% | 67.2624% | 67.2360% | −0.0264 | 1/5 |
| 73% | 68.3400% | 67.5208% | 67.2760% | −0.2448 | 1/5 |
| 74% | 68.7728% | 67.7096% | 67.4488% | −0.2608 | 1/5 |
| 75% | 69.1464% | 67.5880% | 67.7832% | +0.1952 | 2/5 |
| 76% | 69.3024% | 67.8608% | 67.9544% | +0.0936 | 1/5 |
| 77% | 69.5096% | 68.0208% | 68.1456% | +0.1248 | 2/5 |

把[原补查脚本](matched.md)配对中第一项的路径改为 `gin-transfer/training/plus-anorm-s{i}-T0.json`，第二项保持不变即可复算。举例说，75% 水平的差为 +0.1952 点，只有 2 对为正。此时 A′ 和 S′ 平均分别在第 91.2 与 135.2 轮首次达标，调度和参数更新次数不同。均值接近不能当作等效。两组都低于原普通版的现象值得保留，不能直接据此把差距归因于某个组件。
