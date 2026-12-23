"""从逐教师记录导出公开结果，再仅使用公开 JSON 判定及绘图。"""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev
import numpy as np
from stage1 import cases, destination

ROOT = Path("results/stage1")
DS = ("mnist-sp", "cifar10-sp")
METHODS = ("channel", "degree", "random")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=1)+"\n", encoding="utf8")


def stats(values):
    x = [v for v in values if v is not None]
    return [mean(x) if x else None, stdev(x) if len(x)>1 else None, len(x)]


def export(out):
    for cfg, seed, s in cases():
        if seed != cfg.seeds[0]:
            continue
        data = [read(destination(out, False, cfg, k, s)) for k in cfg.seeds]
        assert all(not item["debug"] and item["seed"] == k for item,k in zip(data,cfg.seeds))
        meta = [dict((k,v) for k,v in item.items() if k not in ("rows","split","convergence"))
                for item in data]
        rows, parts, degree = [], [], []
        for item in data:
            for r in item["rows"]:
                extra = dict(seed=item["seed"], c=r["c"])
                d, p = r.pop("degree"), r.pop("parts")
                if d:
                    degree.append(d)
                    parts.append(dict(**extra, errors=p))
                rows.append(dict(**r, seed=item["seed"]))
        record = dict(meta=meta, rows=rows,
                      checks=[dict(seed=i["seed"], split=i["split"], convergence=i["convergence"])
                              for i in data if "split" in i])
        if s is not None:
            folder = Path("builds") / cfg.dataset / f"s{s}"
            save(ROOT/folder/"conversion.json", record)
            save(ROOT/folder/"stats.json", read(out/folder/"stats.json"))
            for k in cfg.seeds:
                p = f"seed{k}.json"
                save(ROOT/folder/p, read(out/folder/"reports"/cfg.dataset/"gin"/p))
            continue
        path = Path(cfg.dataset) / f"{cfg.model}.json"
        save(ROOT/"conversion"/path, record)
        save(ROOT/"error_parts"/path, dict(meta=meta, rows=parts))
        assert len(degree) == 12
        summary = {m: {layer: {i: [stats(col) for col in zip(*(v[m][layer][i] for v in degree))]
                               for i in vals} for layer,vals in degree[0][m].items()} for m in METHODS}
        save(ROOT/"by_degree"/path, dict(meta=meta, fields=["relative","bias","nodes","activation"],
                                        statistics=["mean","sample_std","valid"], values=summary))


def avg(rows, fn):
    return mean(mean(fn(r) for r in rows if r["seed"] == k) for k in sorted({r["seed"] for r in rows}))


def reduction(record, double=False, seed=None):
    rows = [r for r in record["rows"] if r["double"] == double and (seed is None or r["seed"] == seed)]
    e = {m: avg(rows, lambda r: r["methods"][m]["4"]["error"]) for m in METHODS}
    return dict(errors=e, degree=1-e["degree"]/e["channel"], random=1-e["random"]/e["channel"])


def decide(records):
    def compare(keys, double=False, seed=None):
        values = {f"{d}/{m}": reduction(records[d,m], double, seed) for d,m in keys}
        return dict(values=values, **{k:mean(x[k] for x in values.values()) for k in METHODS[1:]})
    original = [(d,"gin") for d in DS]
    g = compare(original)
    g["double"] = compare(original, True)
    g["seeds"] = {i:compare(original,seed=i) for i in (41,95,12,35)}
    g["max_precision_gap"] = max(abs(v[k]-g["double"]["values"][name][k])
                                 for name,v in g["values"].items() for k in METHODS[1:])
    p1 = compare([(d,m) for d in DS for m in ("s2","s4")])
    p2 = compare([(d,"mlp") for d in DS])
    p3 = {m:mean(reduction(records[d,m])["errors"]["channel"] for d in DS) for m in ("s0","s4")}
    for row in (g,p1):
        row["passed"] = row["degree"] >= .2 and row["random"] < .1
    p2["passed"] = p2["degree"] < .1
    p3["passed"] = p3["s4"] > p3["s0"]
    checks = [c for rec in records.values() for c in rec["checks"]]
    assert len(checks) == 48
    c2 = dict(relu=max(max(c["split"]["relu_errors"]) for c in checks),
              error=max(c["convergence"]["1024"] for c in checks))
    c2["passed"] = c2["relu"] <= 1e-8 and c2["error"] < 1e-3
    c1 = {}
    for m,t in [("copy","32"),("negative","0")]:
        c1[m] = mean(avg([r for r in rec["rows"] if not r["double"]],
                         lambda r:r["methods"][m][t]["drop"])
                     for (d,n),rec in records.items() if rec["checks"] and n!="mlp")
    c1["passed"] = c1["copy"] >= 10 and c1["negative"] >= .8*c1["copy"]
    return dict(G1=g,C1=c1,C2=c2,P1=p1,P2=p2,P3=p3)


def report():
    records = {(p.parent.name,p.stem):read(p) for p in sorted((ROOT/"conversion").glob("*/*.json"))}
    names = list(records)
    for d in DS:
        for m in ("s0","s2","s4"):
            records[d,m] = read(ROOT/"builds"/d/m/"conversion.json")
    if len(names) != 15 or len(records) != 21:
        raise ValueError("组合不齐")
    for (d,m), record in records.items():
        seeds = {item["seed"] for item in record["meta"]}
        precision = [False, True] if d in DS and m == "gin" else [False]
        expected = {(s,c,p) for s in seeds for c in range(3) for p in precision}
        identities = [(r["seed"],r["c"],r["double"]) for r in record["rows"]]
        if len(seeds) != 4 or set(identities) != expected or len(identities) != len(expected):
            raise ValueError(f"种子或精度不齐 {d}/{m}")
        for r in record["rows"]:
            steps = {"4"} if r["double"] else {"1","2","4","8","16","32"}
            if d == "mnist-75":
                steps.add("20")
            if any(set(r["methods"][k]) != steps for k in METHODS):
                raise ValueError("时间步不齐")
            if any(len({r["methods"][k][t]["q"] for k in METHODS}) != 1 for t in steps):
                raise ValueError("三种分组没有共用 q")
    gates = decide(records)
    meta = [i for r in records.values() for i in r["meta"]]
    save(ROOT/"g1.json",dict(**gates,meta=meta))
    lines = ["# 阶段 1 验证集体检", "",
             "G1、P1、P2 报入度和随机分组的误差下降比例（小数），C1 报照搬和截负值掉点，"
             "C2 报最大前激活差和 T=1024 最大误差，P3 报两种建图的输出误差。", "", "| 判据 | 实测 | 结论 |", "|---|---|---|"]
    for name,g in gates.items():
        keys = {"C1":["copy","negative"],"C2":["relu","error"],"P3":["s0","s4"]}.get(name,["degree","random"])
        detail = "，".join(f"{k} {g[k]:.6g}" for k in keys)
        lines.append(f"| {name} | {detail} | " + ("通过" if g["passed"] else "未通过") + " |")
    lines += ["", "## GIN 原图 T=4 误差下降比例", "", "| 种子 | MNIST-SP | CIFAR10-SP | 平均 | 随机平均 |",
              "|---|---|---|---|---|"]
    for k,x in [*gates["G1"]["seeds"].items(),("整体",gates["G1"]),("双精度",gates["G1"]["double"])]:
        values = [v["degree"] for v in x["values"].values()] + [x["degree"],x["random"]]
        lines.append(f"| {k} | " + " | ".join(f"{v:.3%}" for v in values)+" |")
    lines += ["", "## 拆分版逐通道验证精度（%）", "",
              "仅含 13 个主组合，末列为 T=32 相对原网络掉点。", "",
              "| 数据集 | 网络 | 原网络 | T=4 | T=8 | T=16 | T=32 | 掉点 |",
              "|---|---|---|---|---|---|---|---|"]
    scores = []
    for d,m in names:
        if m == "mlp":
            continue
        rows = [r for r in records[d,m]["rows"] if not r["double"]]
        values = [avg(rows, lambda r:r["accuracy"])]
        for t in ("4","8","16","32"):
            values.append(avg(rows, lambda r:r["methods"]["channel"][t]["accuracy"]))
        values.append(values[0]-values[-1])
        scores.append(values)
        lines.append(f"| {d} | {m} | "+" | ".join(f"{v:.3f}" for v in values)+" |")
    lines.append("| 等权平均 | 全部 | "+" | ".join(f"{mean(v):.3f}" for v in zip(*scores))+" |")
    counts = [sum(v[0]-v[j] <= 1 for v in scores) for j in range(1,5)]
    lines += ["", "按上表时间步顺序，掉点不超过 1 的组合数分别为 " +
              "、".join(map(str,counts)) + "。"]
    lines += ["", "## T=4 输出误差分解", "", "| 数据集 | 网络 | 截断 | 量化 | 时序 |","|---|---|---|---|---|"]
    parts = []
    for d,m in names:
        rows = read(ROOT/"error_parts"/d/f"{m}.json")["rows"]
        parts.append([avg(rows,lambda r:r["errors"]["4"][j]) for j in range(3)])
        lines.append(f"| {d} | {m} | "+" | ".join(f"{x:.6f}" for x in parts[-1])+" |")
    (ROOT/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    figures(records,names,np.array(parts))


def figures(records,names,parts):
    import matplotlib.pyplot as plt
    folder = ROOT/"figures"
    folder.mkdir(exist_ok=True)
    def finish(fig,name):
        fig.tight_layout()
        fig.savefig(folder/f"{name}.png",dpi=160)
        plt.close(fig)
    fig,axes = plt.subplots(4,3,figsize=(11,10))
    for ax,(d,m) in zip(axes.flat,[k for k in names if records[k]["checks"]]):
        rows = [r for r in records[d,m]["rows"] if not r["double"]]
        ax.axhline(avg(rows,lambda r:r["accuracy"]),ls="--",color="black",label="ANN")
        for method,label in [("channel","Split"),("copy","Pulse-only")]:
            ax.plot([1,2,4,8,16,32],[avg(rows,lambda r:r["methods"][method][str(t)]["accuracy"])
                                      for t in [1,2,4,8,16,32]],"o-",label=label)
        ax.set(title=f"{d} / {m}",xlabel="T",ylabel="Accuracy (%)")
    axes.flat[0].legend(fontsize=7)
    finish(fig,"accuracy")
    fig,ax = plt.subplots(figsize=(11,5))
    base = np.zeros((2,len(names)))
    for j,label in enumerate(["Clipping","Quantization","Timing"]):
        x = parts[:,j]
        ax.bar(range(len(x)),x,bottom=np.where(x>=0,base[0],base[1]),label=label)
        base[0] += np.maximum(0,x)
        base[1] += np.minimum(0,x)
    ax.set_xticks(range(len(names)),[" / ".join(k) for k in names],rotation=45,ha="right")
    ax.set_ylabel("Output error at T=4")
    ax.legend()
    finish(fig,"parts")
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for ax,d in zip(axes,DS):
        v = read(ROOT/"by_degree"/d/"gin.json")["values"]
        for m in METHODS:
            data = sorted((int(i),a[0][0]) for i,a in v[m]["all"].items())
            ax.plot(*zip(*data),label=m)
        ax.set(title=d,xlabel="In-degree",ylabel="Relative error at T=4")
        ax.legend()
    finish(fig,"degree")
    fig,ax = plt.subplots(figsize=(10,5))
    keys = [(d,m) for d in DS for m in ("s0","s2","s4","gin","mlp")]+[("mnist-75","gin")]
    for offset,m in zip([-.2,.2],METHODS[1:]):
        ax.bar(np.arange(len(keys))+offset,[100*reduction(records[k])[m] for k in keys],.4,label=m)
    ax.set_xticks(range(len(keys)),[" / ".join(k) for k in keys],rotation=45,ha="right")
    ax.set_ylabel("Output error reduction at T=4 (%)")
    ax.legend()
    finish(fig,"reduction")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    if args.export:
        export(args.export)
    report()
