# 从旧记录区分发放、残差幅度和时间变化

2026-12-26 UTC，三方讨论中的事后复算。只读 [04f 体检](../gin-mechanism/probes/)、[04g 体检](../gin-transfer/probes/)和 [04h 局部矩](../gin-noise/records/)。三者取相同顺序的前 512 张训练图，按各配置原来选中的权重、评估模式统计。没有读取权重、重新前向、重新选轮或增加准确率评估。下列位置和切分点在看过旧结果后选择，不能充当独立验证。

## 1. 同一模型里，两处发放往相反方向变化

节点与通道的组合在八个时间步里至少发放一次，记为整窗非零。普通模型只看一次激活是否非零。在每个模型内以该层全部节点和通道为分母，先算比例，再对种子等权平均。

| 标准 GIN 的优化设置 | 普通版末块分支非零 | 同一初始优化配方下八步 IF 非零 | IF 较高 |
|---|---:|---:|---:|
| 普通配方 a、reverse | 2.458% | 7.664% | 6/6 |
| 脉冲配方 common、s | 0.810% | 5.792% | 6/6 |
| 强档优化配方 astrong、sstrong | 1.413% | 4.976% | 6/6 |

普通版 a 加 10% dropout 后（ad10）也升到 12.100%，6 对均升。静态九档 grid 却有 9.886%，比同配方八步 IF 的 5.792% 高，验证均值反而低 1.983 点，见 [04f 探索性对照](../gin-mechanism/summary.md)。三套配方使用相同六个编号。前两套配方的学习率调度可按验证损失分化，各侧的选中轮次也不同，早期学习和后期拟合的影响仍在，不能说提高覆盖率就能提高准确率。

GIN+ 从原脉冲 S 到补归一化的 S′，第五块发送门的整窗静默比例从 68.469% 降至 52.694%，前馈网络内部却从 80.509% 升至 90.549%。两处各有五对同向。这里的门只处理发给邻居的副本，前馈位点还有旁路，详见[图层实现](../../src/gnn2snn/teachers/layers.py)。静默计数不能说明整块丢失了多少信息。

## 2. 只切掉同样多的捷径通道，两个模型受到的扰动会不同

对 GIN+ 第二至第五块第一次残差相加前的每个通道，记实数捷径为 x，卷积分支为 y，z = x + y。使用 [04h](../../tasks/04h-codex-gin-noise.md) 的逐步口径，令 r = Var(y) / (Var(x) + Var(y))。首块的捷径来自输入嵌入，单列。r 没有计入协方差，不代表准确率贡献或信息占比。

| 每个设置五个编号 | 第 2 至 5 块 r > 0.8 通道比例的跨编号范围 | 合计条数 / 1,200 | 首块条数 / 300 |
|---|---:|---:|---:|
| 原普通 A | 57.08% 至 61.67% | 715 | 132 |
| 普通激活缩放 scale | 3.33% 至 6.25% | 56 | 28 |
| 补归一化普通 A′ | 0% | 0 | 71 |
| 原脉冲 S | 0% | 0 | 84 |
| 补归一化脉冲 S′ | 0% | 0 | 43 |

- 1,200 条来自 5 个编号 × 4 块 × 60 个通道，不能当成独立的训练重复。0.8 是观察后用于查看分布尾部的切分点。首块各组都有超过它的记录。
- 在评估模式，脉冲卷积分支 y 只取 0 或 1，方差不超过 1/4。要使 r > 0.8，必须有 Var(y) > 4 Var(x)，从而 Var(x) < 1/16。按现有捷径方差，S 和 S′ 的 1,200 条中分别只有 4 和 2 条满足这个必要条件，实际都没越线。A 的 715 条高份额记录中 Var(y) 全部超过 1/4。连续的 A′ 也没有高份额记录。这个分布受信号幅度限制，不能直接当作改进目标。
- 讨论过的操作是每块按 r 选最高 30 个通道，将捷径置为常数，再把和的均值和方差恢复原值。对非零方差通道，变换后相当于把 y 标准化后乘以 z 的标准差、加上 z 的均值。因此变换前后之差的均方除以 Var(z)，恰为 **2 × (1 − Corr(z,y))**。按每块原输入独立代入旧矩，先等权平均所选通道与块，五个编号中 A 为 0.021 至 0.032，S′ 为 0.991 至 1.018。差异在比较下游输出前已存在。这里没有实际改网络，也无法据此预言分类掉分。

## 3. 时间变化大不一定会改变归一化

在 S′ 第五块第二次相加前的前馈分支，先对时间求均值再看不同节点的方差，通道和编号的均值约 0.162。固定节点后看时间变化，其方差均值约 0.374，五个编号后者都更大。这里的节点来自多张图，跨节点方差包含图与图之间的差别。

旧记录能算出总方差减去时间均值的跨节点方差，即固定节点后时间方差的平均值。若要解释联合归一化，还需知道每个时刻跨节点的均值和方差。举例说，两个节点某一步取 1、−1，下一步交换，如此交替八步。每个节点都在剧烈变化，各时刻跨节点的均值却恒为 0、方差恒为 1，联合标准化与分时标准化完全相同。[JointBN](../../src/gnn2snn/direct_train/network.py) 在训练时才合并时间与节点估计批统计，常规评估使用累计统计。不能把这一笔时间方差解释成已经测到的训练损失。

## 复算方法

在仓库根目录用 Python 3.12 标准库运行下段代码。它核对所用文件与原清单，按编号 801 起依次打印各组数字。旧记录中的通道方差是总体方差，`cov2` 是两倍协方差。没有碰到为零的主分母。

```python
from pathlib import Path
from statistics import mean
from math import sqrt
from hashlib import sha256
import json

def rows(folder, prefix, count):
    root = Path("results", folder)
    raw = folder == "gin-noise"
    base = root / ("records" if raw else "probes")
    seal = json.loads(((base if raw else root)/"seal.json").read_text("utf8"))["files"]
    paths = sorted(base.glob(prefix + "-s*-T*.json"))
    assert len(paths) == count
    for i, path in enumerate(paths, 801):
        b = path.read_bytes().replace(b"\r\n", b"\n")
        ref = seal[path.name] if raw else seal[path.stem]["probe"]
        assert f"-s{i}-T" in path.name and sha256(b).hexdigest() == ref
        yield json.loads(b)

def silent(arm, site):
    standard = arm.startswith("gin-")
    folder = "gin-transfer" if arm == "plus-snorm" else "gin-mechanism"
    out = []
    for p in rows(folder, arm, 6 if standard else 5):
        assert p["activities"]["graphs"] == 512
        a = p["activities"]["layers"][site]
        out.append(100 * a["silent"] / a["n"])
    return out

for arm in ("a", "reverse", "common", "s", "astrong", "sstrong", "ad10", "grid"):
    coverage = [100-v for v in silent("gin-"+arm, "blocks.3.mlp.5")]
    print(arm, round(mean(coverage), 3), coverage)
for name in ("conv.gate", "ff.1"):
    for arm in ("s", "snorm"):
        suffix = ".activation" if name == "ff.1" and arm == "snorm" else ""
        z = silent("plus-"+arm, "blocks.4."+name+suffix)
        print(arm, name, round(mean(z), 3), z)

for arm in ("a", "scale", "anorm", "s", "snorm"):
    top, first, high, possible, times = [], [], [], [], []
    for record in rows("gin-noise", "plus-"+arm, 5):
        blocks = record["blocks"]
        effects, counts = [], []
        for i in range(5):
            d = blocks[str(i)]["norm1"]["step"]
            x, y = d["vx"], d["vy"]
            assert len(x) == len(y) == 60 and all(a+b > 0 for a,b in zip(x,y))
            counts.append(sum(b > 4*a for a,b in zip(x,y)))
            if not i:
                continue
            possible.append(sum(a < 1/16 for a in x))
            if arm == "a":
                assert all(b > 1/4 for a,b in zip(x,y) if b > 4*a)
            if arm in ("a", "snorm"):
                rank = sorted(range(60), key=lambda j: y[j]/(x[j]+y[j]), reverse=True)
                for j in rank[:30]:
                    assert y[j] > 0 and d["total"][j] > 0
                    corr = (y[j]+d["cov2"][j]/2)/sqrt(y[j]*d["total"][j])
                    effects.append(2*(1-corr))
        first.append(counts[0])
        high.append(sum(counts[1:]))
        if effects:
            top.append(mean(effects))
        if arm == "snorm":
            ff = blocks["4"]["norm2"]
            spatial = mean(ff["mean"]["vy"])
            times.append((spatial, mean(ff["step"]["vy"])-spatial))
    print(arm, "首块", first, "后四块", high, "占比", [v/240 for v in high])
    if arm in ("s", "snorm"):
        print("通过必要条件", sum(possible))
    if top:
        print("局部变化", min(top), max(top))
    if times:
        print("节点与时间", list(map(mean, zip(*times))), times)
```
