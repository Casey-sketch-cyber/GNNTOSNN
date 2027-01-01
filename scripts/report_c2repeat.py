"""从 05h 密封凭据复算，不载入训练权重或原始图，不保留正负方向。"""
import argparse
import gzip
import json
from pathlib import Path

from c2repeat.design import (ALL, BATCHES, CLASSIC, NEURAL, SIGNATURE, SIZES, base_seed, check,
                             digest, encode, filehash, jobs, locate, locked, run_seed, uid, verify)
from c2repeat.evaluate import constraints, entry
from c2repeat.metrics import GINS, PEERS, analyze, crosscheck
from jointcount.fit import choose
from jointcount.freeze import classic_summary, shuffles
from paired_tables import NAME, csv_data
from synrace.common import record, write

ARCHIVE = "evidence.json.gz"
OUTPUT = Path("results/c2-repeat")
FILES = ("prepared", "registered", "screen", "confirm", "frozen", "release", "predicted", "scored")
WRONG = dict(gap="不足 2 点", whole="整对", interval="区间", holm="校正", unrestricted="受限")


def check_chain(e):
    for name in FILES:
        check(digest(encode(dict(sha=digest(encode(e[name])), data=e[name]))) == e["hashes"][name],
              "receipt hash "+name)
    pre, reg, screen, confirm, f, rel, pred, score = [e[s] for s in FILES]
    check(pre["previous"] == SIGNATURE and pre["unique_new"] == 43008 and pre["overlap"] == 0
          and pre["versions"] == reg["versions"] and reg["budget"] == [32, 24, 48]
          and len(pre["batches"]) == len(f["records"]) == 64, "input identity")
    for source in (pre["source"], reg["source"]):
        check(all(f["source"][k] == h for k, h in source.items()), "source hashes")
    check(reg["input"] == e["hashes"]["prepared"] == rel["blind"] == pred["blind"]
          and f["chain"] == {s: e["hashes"][s] for s in FILES[:4]}
          and reg["commit"] == screen["commit"] == confirm["commit"] == f["fit"]
          and rel["frozen"] == pred["frozen"] == e["hashes"]["frozen"]
          and score["prediction_sha"] == e["hashes"]["predicted"]
          and rel["commit"] == f["commit"] == pred["commit"] == score["commit"]
          and pred["locked"] and score["locked"], "source chain")
    check(set(screen["receipts"]) == {uid(k) for k in jobs("screen")}
          and set(confirm["receipts"]) == {uid(k) for k in jobs("confirm")}
          and screen["choices"] == confirm["choices"] and f["constraints"] == constraints(f["records"])
          and f["fits"] == 3840 and f["classic_grids"] == 13952 and pred["samples"] == 524288
          and f["predictions"] == rel["models"] == pred["models"] == 1024
          and set(pred["sha256"]) == set(score["counts"]) == {uid(k) for k in jobs("predict")},
          "coverage")
    selection = {}
    for b in BATCHES:
        i = str(b)
        bag, row = pre["batches"][i], f["records"][i]
        check(bag["batch"] == b and bag["generation"] == 580101+b and bag["seed"] == base_seed(b)
              and set(row) == set(ALL) and set(bag["files"]) == {"graphs", "key", "train", "valid"},
              "seeds")
        for split, n in SIZES.items():
            r = bag["checks"][split]
            check(r["pairs"] == n and r["per_stratum"] == n//4
                  and r["max_abs_marginal_error"] < 1e-9 and r["first_wl"] == r["first_joint"] == 2,
                  "split audit")
        selection[i] = {a: row[a]["chosen"] for a in ALL}
        for a in CLASSIC:
            classic_summary(a, row[a], base_seed(b), 0)
        for a in NEURAL:
            item = row[a]
            grid = choose(item["screen"])
            check(grid == selection[i][a] == screen["choices"][i][a] and len(item["confirm"]) == 2,
                  "model selection")
            for r in item["screen"]:
                check(r["seed"] == base_seed(b), "search seed")
            for j, r in enumerate(item["confirm"]):
                check(r["grid"] == grid and r["seed"] == base_seed(b)+1+j, "new seed")
            for r in item["screen"]+item["confirm"]:
                check(1 <= r["best_tick"] <= r["ticks"] <= 48 and r["updates"] == 24*r["ticks"]
                      and r["shuffle_sha"] == shuffles(r["seed"], 128, r["ticks"], 24, 32),
                      "step schedule")
    return selection


def ranks(report):
    return sorted(ALL, key=lambda a: report["results"][a]["rank"])


def tables(report):
    lines = ["# 05h · 两跳计数在独立新批次上的结果", "",
             "[解读](summary.md) · [训练与搜索](training.md) · [逐次成绩](scores.csv) · "
             "[逐对比较](comparisons.csv) · [复核说明](REPRODUCE.md)", "",
             "单图和整对按 64 批等权。标准差为各批单图均值的样本标准差。"
             "最右两列统计批内获最高单图均值的次数。", "",
             "|排名|模型|单图 %|标准差|整对 %|第一含并列|独占第一|",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for a in ranks(report):
        s = report["results"][a]
        lines.append(f"|{s['rank']}|{NAME[a]}|{100*s['accuracy']:.4f}|{100*s['sd']:.4f}|"
                     f"{100*s['pair']:.4f}|{s['first']}|{s['sole']}|")
    lines += ["", "## 两种 GIN 分别与八家模型比较", "",
              "按同一批次的均值做配对比较。差值用 GIN 减对手，单位为百分点。"
              "表内区间为逐项配对 t 的 95% 区间。胜负按批统计。", "",
              "|版本|对手|单图差|下界|上界|整对差|胜 / 平 / 负|单侧 p|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for a in GINS:
        for b in ranks(report):
            if b not in PEERS:
                continue
            d = report["claims"][a]["tests"][b]
            lines.append(f"|{NAME[a]}|{NAME[b]}|{100*d['gap']:+.4f}|{100*d['lower']:+.4f}|"
                         f"{100*d['upper']:+.4f}|{100*d['pair_gap']:+.4f}|"
                         f"{d['wins']} / {d['ties']} / {d['losses']}|{d['p']:.5g}|")
    lines += ["", "每项主张以对八家的最大单侧 p 进行两项 Holm 校正，校正和区间之外还需满足实际差距与拟合条件。", "",
              "|版本|最大 p|校正 p|受限者|未过条件|",
              "|---|---:|---:|---|---|"]
    for a in GINS:
        c = report["claims"][a]
        fail = "、".join(WRONG[k] for k in c["failed"]) or "全部通过"
        limited = "、".join(NAME[b] for b in c["restricted"]) or "无"
        lines.append(f"|{NAME[a]}|{c['p']:.6g}|{c['holm']:.6g}|{limited}|{fail}|")
    return "\n".join(lines)+"\n"


def training(report, selection):
    lines = ["# 05h · 每个模型的限制标记", "",
             "低拟合为选中轮训练正确率不高于 52%，末段为用尽预算且最佳验证点在最后三次。"
             "两项分别统计，任何一项达半数就标记受限。经典核和树的搜索限制按批计。"
             "全部成绩参与汇总。", "",
             "|模型|确认数|低拟合|末段|经典搜索受限|整体受限|",
             "|---|---:|---:|---:|---:|---|"]
    for a in ranks(report):
        f = report["results"][a]["limits"]
        lines.append(f"|{NAME[a]}|{f['total']}|{f.get('low','—')}|{f.get('late','—')}|"
                     f"{f.get('edges','—')}|{'是' if f['limited'] else '否'}|")
    lines += ["", "## 网络入选格次数", "",
              "0–3 为原色，4–7 加度。各四格依次为求和配 BN、求和配 LN、均值配 BN、均值配 LN。"
              "求和后除以 100。两组优化设置沿用 05f。", "",
              "|模型|0|1|2|3|4|5|6|7|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in NEURAL:
        ix = [v[a] for v in selection.values()]
        lines.append("|"+NAME[a]+"|"+"|".join(str(ix.count(i)) for i in range(8))+"|")
    return "\n".join(lines)+"\n"


def outputs(data):
    selection = check_chain(data)
    frozen, scores = data["frozen"], data["scored"]["counts"]
    flags = frozen["constraints"]
    report = analyze(scores, flags)
    verified = crosscheck(scores, flags, report)
    rows = [["batch", "model", "replicate", "seed", "grid", "train_pct", "valid_pct",
             "accuracy_pct", "pair_pct", "best_tick", "parameters", "model_sha256"]]
    for k in jobs("predict"):
        b, a, r = k
        m, z = entry(frozen, k), scores[uid(k)]
        check(m["seed"] == run_seed(k), "prediction seed")
        rows.append([b, a, r, m["seed"], selection[str(b)][a], 100*m["train"]/128,
                     100*m["valid"]/32, 100*(z.count("1")+2*z.count("2"))/512, 100*z.count("2")/256,
                     m.get("best_tick",""), m.get("parameters",""), m["model_sha"]])
    fields = ["gap", "lower", "upper", "pair_gap", "wins", "ties", "losses", "p"]
    comp = [["gin", "rival", *fields]]
    for a in GINS:
        for b in PEERS:
            t = report["claims"][a]["tests"][b]
            comp.append([a, b, *(t[k] for k in fields)])
    return report, verified, selection, {"tables.md": tables(report), "training.md": training(report, selection),
                                        "scores.csv": csv_data(rows), "comparisons.csv": csv_data(comp)}


def publish(root, head):
    locked(root)
    folder = root/"export"
    check(not folder.exists(), "archive exists")
    data = {k: verify(root, k) for k in FILES}
    data["hashes"] = {k: filehash(root/(k+".json")) for k in FILES}
    raw = encode(data)
    s, v, selected, text = outputs(json.loads(raw))
    folder.mkdir(mode=0o700)
    write(folder/ARCHIVE, gzip.compress(raw, compresslevel=9, mtime=0))
    check(json.loads(gzip.decompress((folder/ARCHIVE).read_bytes())) == data, "round trip")
    record(folder/"summary.json", s)
    record(folder/"selection.json", selected)
    for k, value in text.items():
        write(folder/k, value.encode("utf8"))
    record(folder/"verified.json", dict(commit=head, evidence_sha=digest(raw), checks=v,
           files={p.name: filehash(p) for p in sorted(folder.iterdir())}))
    print("analysis", v, s["first"])


def replay():
    stamp = json.loads((OUTPUT/"verified.json").read_text(encoding="utf8"))
    check(all(Path(k).name == k and filehash(OUTPUT/k) == h for k, h in stamp["files"].items()),
          "file hash mismatch")
    raw = gzip.decompress((OUTPUT/ARCHIVE).read_bytes())
    check(digest(raw) == stamp["evidence_sha"], "archive hash")
    s, v, selected, text = outputs(json.loads(raw))
    check(s == json.loads((OUTPUT/"summary.json").read_text(encoding="utf8"))
          and v == stamp["checks"]
          and selected == json.loads((OUTPUT/"selection.json").read_text(encoding="utf8"))
          and all((OUTPUT/k).read_bytes() == value.encode("utf8") for k, value in text.items()),
          "reproduction mismatches")
    print("reproduced 05h", v)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["publish", "verify"])
    args = parser.parse_args()
    base, commit = locate()
    if args.action == "publish":
        publish(base, commit)
    else:
        replay()
