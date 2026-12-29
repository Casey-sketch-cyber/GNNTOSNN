"""只画 A 的十折验证均值及已核过的共同峰值，数据处理全部在原服务器。"""
from fractions import Fraction
from hashlib import sha256
from html import escape
import math
import os
from string import Template
import sys

from authorgin import gate
from author_report import HERE, KEYS, fmt, point, render, write
from author_verify_a import verify
from author_verify_b import data_file, require


def source(demo):
    if demo:
        from author_check_summary import made_up
        from author_summary import summarize
        counts = made_up()
        results = summarize(counts)
        verify(counts, results)
        return counts, results
    folder = HERE.parent/"results/gin-author"
    check = data_file(folder/"check-replication.json")
    require(check["verified"] is True and
            sha256((HERE/"author_verify_a.py").read_bytes()).hexdigest() == check["checker"],
            "复算版本")
    info = data_file(folder/"replication.json", check["replication"])
    raw = data_file(folder/"replication-counts.json", check["counts"])
    require(info["counts"] == check["counts"] and info["program"] == raw["program"]
            and info["exposure"] == "validation" and info["opened_curves"] == 80
            and info["total_steps"] == 1400000
            and verify(raw["data"], info["results"]) == check["checked"], "A 未通过复算")
    return raw["data"], info["results"]


def library(key, counts, info, panel, trace, option):
    means = []
    for series, row in zip(counts["fold_hits_by_cell"], info["cells"], strict=True):
        curve = [sum(Fraction(10*k, n) for k, n in zip(values, counts["fold_sizes"], strict=True))
                 for values in zip(*series, strict=True)]
        require(len(curve) == 350 and float(max(curve)) == row["mean"]
                and 1+curve.index(max(curve)) == row["epoch"], "十折权重或共同轮次")
        means.append(curve)
    winner = info["selected"]
    target = Fraction(info["paper_tenths"][0], 10)
    low = max(0, min(target, min(map(min, means)))-1)
    high = min(100, max(target, max(map(max, means)))+1)
    stride = next(s for s in (1, 2, 5, 10, 20, 25)
                  if math.ceil(high/s)-math.floor(low/s) <= 6)
    bottom, top = stride*math.floor(low/stride), stride*math.ceil(high/stride)
    require(0 <= bottom < top <= 100, "纵轴")

    def height(v):
        return float((v-bottom)*100/(top-bottom))

    marks = range(bottom, top+1, stride)
    ticks = [f'<span class="rule" style="--y:{height(v):.4f}%"><b>{v}%</b></span>' for v in marks]
    for t in (1, 100, 200, 350):
        cls = "tick last" if t == 350 else "tick first" if t == 1 else "tick"
        suffix = " 轮" if t == 350 else ""
        ticks.append(f'<span class="{cls}" style="--x:{(t-1)*100/349:.4f}%">{t}{suffix}</span>')
    traces, options = [], []
    for i, (row, values) in enumerate(zip(info["cells"], means, strict=True)):
        selected = i == winner
        epoch, peak = row["epoch"], fmt(row["mean"])
        setting = f'{row["batch"]} / {row["dropout"]:.1f}'
        desc = f'{KEYS[key]}，批量 {row["batch"]}，输出丢弃率 {row["dropout"]:.1f}'
        traces.append(Template(trace).substitute(
            key=key, cell=i, muted="false" if selected else "true",
            points=" ".join(f"{j},{100-height(v):.5f}" for j, v in enumerate(values)),
            description=escape(f"{desc}，第 {epoch} 轮达到最高十折均值 {peak}%"),
            x=f"{(epoch-1)*100/349:.5f}", y=f"{height(values[epoch-1]):.5f}"))
        options.append(Template(option).substitute(
            key=key, cell=i, chosen="chosen" if selected else "", active=str(selected).lower(),
            pick=escape("查看"+desc+"的验证曲线"), setting=setting, epoch=epoch, peak=peak,
            gap=point(row["mean_delta"])))
    return Template(panel).substitute(key=key, label=KEYS[key], winner=winner,
                                      hide="" if key == "rb" else "hidden", ticks="".join(ticks),
                                      trace_content="".join(traces), option_content="".join(options),
                                      paper=fmt(target, 1), py=f"{height(target):.5f}")


def figure(counts, results, demo):
    html = (HERE/"author_validation.html").read_text(encoding="utf-8")
    html, panel = render(html, "LIBRARY")
    panel, trace = render(panel, "TRACE")
    panel, option = render(panel, "OPTION")
    parts = [library(k, counts[k], results[k], panel, trace, option) for k in KEYS]
    peaks = {"top_"+k: fmt(q["cells"][q["selected"]]["mean"]) for k, q in results.items()}
    out = Template(html).substitute(**peaks, library_content="".join(parts),
                                    prefix="人造检查 · " if demo else "")
    require(out.count("<polyline ") == out.count("data-cell=") == 8 and
            out.count("id=\"line-") == 8 and "BEGIN " not in out and "http" not in out
            and len(out.encode("utf-8")) < 900000, "缺图或模板异常")
    return out


if __name__ == "__main__":
    require(sys.platform == "linux" and os.environ["CUDA_VISIBLE_DEVICES"] == ""
            and sys.argv[1:] in (["synthetic"], ["verified"]), "服务器 CPU")
    base, version = gate.root(), gate.bound()
    require(base.parent.name != "rank", "只在 A 运行")
    demo_run = sys.argv[1] == "synthetic"
    page = figure(*source(demo_run), demo_run)
    name = ("validation-test-" if demo_run else "validation-")+version[:10]+".html"
    write(base/"reports"/name, page)
