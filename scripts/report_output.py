"""导出 03f 白名单中的公开记录，或从这些记录离线逐项复算。"""
import argparse
from pathlib import Path
from statistics import mean

from attribution_io import output, read
from audit_output import durations, public
from output_queue import checked
from output_records import CPU, PLAN, prerequisites
from gnn2snn.convert.output_metrics import PAIRS, TERMS
from gnn2snn.convert.output_search import ARMS, BUDGET, SITES
from gnn2snn.output_gate import CASES, REFERENCES, SETS

CHECKS = dict(color_floor="彩色相对 M 的门槛", gain="彩色比 A 多答对至少 600 次",
              agreement="彩色比 A 匹配教师更多", teachers="彩色严格胜过 A 的教师至少三位",
              against_H="彩色比 H 多答对至少 120 次", paired_H="彩色 S 减 H 区间下界大于零",
              digits_A="手写不低于 A 减 120 次", digits_floor="手写不低于 M 减 120 次",
              mean_A="彩色 S/A 分差误差比均值小于 1", teachers_A="至少三位分差误差比 S/A 小于 1",
              mean_H="彩色 S/H 分差误差比均值小于 1", teachers_H="至少三位分差误差比 S/H 小于 1")
LABELS = {"Ha": "Hα", "Ea": "Eα", "Sa": "Sα"}


def name(a):
    return LABELS.get(a, a)


def table(lines, header, values):
    lines.extend(["", "| " + " | ".join(header) + " |", "|"+" --- |"*len(header)])
    for row in values:
        if len(row) != len(header):
            raise ValueError("表格缺列")
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def conclusion(gate):
    if not gate["stable"]:
        return "更换 A 参照改变了至少一项条件，按登记规则记为未定，暂停且不启动确认。"
    if not gate["verdict"]["passed"]:
        note = "未启动确认，101 为空。" if gate["phase"] == "100" else "确认未通过。"
        return "有效记录未满足全部条件，计为 G1 后第 6 次未获支持。" + note + "停止本类四步标量搜索。"
    if gate["phase"] == "100":
        return "首批满足全部条件，暂未确认。公开并经三方核对后才可原表重放 101。"
    return "两批均满足本次单独诊断判据。"


def report(root, records, gate):
    phase, commit = gate["phase"], gate["commit"]
    current = gate["verdict"]
    lines = [f"# 03f 四步输出校准 · 训练图 {phase}", "", conclusion(gate),
             "", "原 G1、P1、C2 未通过的记录保留。此次没有评估验证集或测试集，也不放行阶段 2、3。",
             "", f"[登记稿](../../../tasks/03f-codex-output-calibration.md) `{PLAN}`。执行提交 `{commit}`。",
             f"[完整清单](published-{phase}.json)含原始文件哈希和选择摘要。"
             f"[判据复算](gate-{phase}.json)与[按图合并的配对差](paired-{phase}.json)均按原序。",
             "", "每个数据集有 1,000 张不同训练图，4 位教师各 3 次校准。12,000 次判断共享这些图。"
             "100 是重复使用的探索批。显示值经过舍入，判定用原始计数与未舍入值。"]
    if phase == "101":
        first = read(root/"gate-100.json")["verdict"]
        success = current["centering"] and first["centering"]
        lines.extend(["", "两批均支持去均带来的额外收益。" if success else "两批未同时支持去均带来额外收益。",
                      f"彩色 S 减 E 各教师正答差在 100 为 {first['delta_E']}，101 为 {current['delta_E']}。"])
    else:
        lines.extend(["", "去均的额外收益须两批都成立，首批仅列方向。"
                      f"彩色 S 减 E 各教师正答差为 {current['delta_E']}。"
                      "旧 M 只引用 [03e](../receiver-timing/gate-100.json) 中手写 10,565、彩色 5,199 次，未重跑。"])
    for cell in SETS:
        data = gate["scores"][cell]
        tot, teachers = data["total"], data["teachers"]
        group = [x for item in records if item["cell"] == cell for x in item["rows"]]
        selected = [v for c, s in CASES if c == cell for v in read(output(root, "selection", c, s))["rows"]]
        teacher = tot["S"]["teacher_accuracy"]
        lines += ["", f"## {cell}", "", f"同批普通 GIN 的准确率为 **{teacher:.3f}%**。"
                  "S 依据类别分差选档，H 依据八处激活误差选档，E 依据原始类别得分选档。"
                  "带 α 的组只调阈值，V 只调接收时机。"]
        table(lines, ["组", "答对", "准确率", "低于教师（百分点）", "匹配教师", "E", "cE", "H"],
              [[name(a), t["correct"], f"{t['accuracy']:.3f}%", f"{t['drop']:.3f}", t["matches"],
                f"{t['error']:.6f}", f"{t['centered_error']:.6f}",
                f"{mean(r['arms'][a]['H'] for r in group):.6f}"] for a, t in tot.items()])
        table(lines, ["教师", "普通 GIN", *map(name, tot)],
              [[f"[{seed}]({phase}/{cell}/seed{seed}.json)", f"{row['A']['teacher_accuracy']:.3f}%",
                *(f"{row[a]['accuracy']:.3f}%" for a in tot)] for seed, row in teachers.items()])
        table(lines, ["配对差", "百分点", "95% 下界", "95% 上界"],
              [[f"S − {name(a)}", f"{v['pp']:.4f}", f"{v['low']:.4f}", f"{v['high']:.4f}"]
               for a in PAIRS for v in [gate["intervals"][cell]["S-"+a]]])
        lines += ["区间只按图有放回抽样 10,000 次，未覆盖换教师或校准集的不确定性。",
                  "", "下表为每套参数的校准均值。阈值边缘档分母为 96 处，时机边缘档为 84 处。"
                  "各组可调的量不同，单因素比较不能证明协同。"]
        table(lines, ["组", "前向/次", "E", "cE", "H", "平移 L2", "α 边缘", "λ 边缘", "校准总秒"],
              [[name(a), BUDGET.get(a, 0), *(f"{mean(v['scores'][k] for v in cal):.6f}" for k in ("E", "cE", "H")),
                f"{mean(v['offset_l2'] for v in lock):.4f}", f"{sum(v['scale_edge'] for v in lock)}/96",
                f"{sum(v['timing_edge'] for v in lock)}/84", f"{sum(v['seconds'] for v in cal):.3f}"]
               for a in ARMS for lock in [[i["locked"]["arms"][a] for i in selected]]
               for cal in [[i["cal"]["arms"][a] for i in selected]]])
        lines += ["每份 [选择记录](selection/"+cell+"/)保存候选目标、轨迹、最终 α 下标与 λ 编码。"
                  "A 的前向预算为零，另计一次测读出平移的时间。101 沿用全部校准记录。",
                  "", "下表汇总 12 次调试推理的事件、理论运算量和分项耗时。"
                  "运算量使用 03e 的先变换再聚合与展开两种计法，不等于实测能耗。"]
        table(lines, ["组", "发放", "先变换 MAC", "先变换加法", "展开 MAC", "展开加法", "前向秒", "读数秒"],
              [[name(a), sum(r["ops"]["reset"] for r in vals),
                *(sum(r["ops"][ordering][kind] for r in vals)
                  for ordering in ("transform_first", "expanded") for kind in ("mac", "add")),
                *(f"{sum(r[k] for r in vals):.4f}" for k in ("forward_seconds", "measurement_seconds"))]
               for a in tot for vals in [[r["arms"][a] for r in group]]])
        table(lines, ["组", "截断²", "取整²", "时序²", "2截断×取整", "2截断×时序", "2取整×时序", "总误差²"],
              [[name(a), *(f"{sum(r['arms'][a]['layers'][k][t] for r in group for k in SITES):.6g}"
                           for t in (*TERMS, "total2"))] for a in tot])
        lines += ["表中是相对本组实际四步平均输入经过 ReLU 后的平方和。各组上游输入会改变，"
                  "各项不能解释为造成错分的独立比例。逐层偏差、目标能量和发放数见上方各教师的原始文件。"]
    lines += ["", "## 判定与敏感性"]
    flag = {True: "过", False: "未过"}
    refs = gate["alternatives"]
    table(lines, ["逐项条件", "本轮 A", *(["03a A", "03e A", "旧平移"] if refs else [])],
          [[title, flag[current["checks"][k]], *(flag[refs[a]["verdict"]["checks"][k]] for a in refs)]
           for k, title in CHECKS.items()])
    if refs:
        table(lines, ["数据", "A 版本", "答对差", "匹配差", "E 差", "cE 差"],
              [[cell, ref, t["correct"]-a["correct"], t["matches"]-a["matches"],
                f"{t['error']-a['error']:+.8g}", f"{t['centered_error']-a['centered_error']:+.8g}"]
               for cell in SETS for ref in REFERENCES for t in [refs[ref]["baseline"][cell]]
               for a in [gate["scores"][cell]["total"]["A"]]])
        lines += ["上表按各旧参照减本轮 A 计算。每位教师、每次校准的原始参照见各教师文件。"]
    table(lines, ["彩色调试图 cE 比", "41", "95", "12", "35", "均值", "小于 1 的人数"],
          [[f"S/{a}", *(f"{v['by_teacher'][s]:.7f}" for s in ("41", "95", "12", "35")),
            f"{v['mean']:.7f}", v["improved"]] for a, v in current["ratios"].items()])
    lines += ["", "## 复核与资源", "", "CPU 使用全部 256 张校准图和 1,000 张无标签调试图。"
              "两种实现各自选档，所有轨迹、最终档位和位置发放次数一致。下表包括标准精度与双精度的差异。"]
    for i, cell in enumerate(SETS):
        cpu = read(root/f"check-{i}.json")["comparison"]
        gap = read(output(root, "100", cell, 41))["rows"][0]["gap"]
        lines += ["", f"[{cell} 核验](check-{i}.json)，教师 41、校准 0。"
                  f"教师最大绝对差 {cpu['teacher_max']:.4g}。后三列为 GPU 单精度减 CPU 双精度。"]
        table(lines, ["组", "核对位置总数", "两路最大差", "档位不同处", "平移最大差", "E 差", "cE 差", "H 差"],
              [[name(a), q["positions"]+q["cal_positions"],
                f"{max(v for k, v in q.items() if k.endswith('_max')):.5g}",
                g["choice_differences"], f"{g['offset_max']:.4g}", *(f"{g[m]:+.4g}" for m in ("E", "cE", "H"))]
               for a, q in cpu["arms"].items() for g in [gap[a]]])
    codes = [CPU, "100"] if phase == "100" else [CPU, "100", "101"]
    table(lines, ["阶段", "预检秒", "墙钟秒（含预检）", "峰值分配 MiB", "峰值保留 MiB"],
          [[f"[{s}](queue-{s}.json)", f"{read(root/f'preflight-{s}.json')['seconds']:.3f}",
            f"{checked(root, s, commit)['seconds']:.3f}",
            *[f"{r[k]/2**20:.1f}" if s != CPU else "未用 GPU" for k in ("peak_allocated", "peak_reserved")]]
           for s in codes for r in [read(root/f"runtime-{s}.json")]])
    lines += ["候选搜索共 40,584 次整网四步前向，额外核验与调试推理单列。"
              "总墙钟包括切换和进程初始化。旧 M 在 100 未重跑，101 触发时才在确认图重放。"]
    return "\n".join(lines)+"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=(CPU, "100", "101"))
    p.add_argument("commit")
    p.add_argument("--build", action="store_true")
    args = p.parse_args()
    root, phase, commit = args.root, args.phase, args.commit
    if phase == CPU:
        print("CPU", prerequisites(root, commit))
        durations(root, CPU, commit, [read(root/f"check-{i}.json") for i in range(2)])
        print("双精度完整性核验通过", checked(root, CPU, commit)["seconds"])
        return
    records, gate = public(root, commit, phase, build=args.build)
    text = report(root, records, gate)
    path = root/("summary.md" if phase == "100" else "summary-101.md")
    if args.build:
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(text)
    if path.read_text(encoding="utf8") != text:
        raise ValueError("公开汇总与原始记录不符")
    print(conclusion(gate))
    print("首批触发确认", gate["trigger"])


if __name__ == "__main__":
    main()
