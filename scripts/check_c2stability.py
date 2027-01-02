"""全部保留的事后算术分解。仅使用已公开匿名汇总，不能选参或读图。"""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from synrace.common import NEURAL, check, filehash

ROOT = Path("results/c2-repeat")


def verify(path=ROOT):
    obs = json.loads((path/"stability.json").read_text(encoding="utf8"))
    wl, d = obs["versus_wl"], obs["paired_neural"]
    check(wl["posthoc"] and d["descriptive"] and
          wl["threshold_pct"] == d["threshold_pct"] == 52, "diagnostic label")
    src = path/"scores.csv"
    check(filehash(src) == wl["source_sha256"] == d["source"], "csv mismatch")
    with src.open(encoding="utf8") as fh:
        records = {(r["model"], int(r["batch"]), r["replicate"]): r for r in csv.DictReader(fh)}
    check(len(records) == 1024, "entries")
    s = json.loads((path/"summary.json").read_text(encoding="utf8"))
    for a in NEURAL:
        pairs = [(records[a, i, j], records["wl", i, "fixed"])
                 for i in range(64) for j in ("c0", "c1")]
        stats = wl["by_model"][a]
        low_frequency = Counter(sum(float(x["train_pct"]) <= 52 for x, _ in pairs[i:i+2])
                                for i in range(0, 128, 2))
        check([low_frequency[i] for i in range(3)] == stats["batches_by_number_low"], "frequency")
        g = [100*(u-v) for u, v in zip(s["results"][a]["singles"], s["results"]["wl"]["singles"],
                                       strict=True)]
        win, loss = [x for x in g if x > 0], [x for x in g if x < 0]
        check(wl["against_wl"][a] == dict(n=64, positive=len(win), negative=len(loss),
              tie=g.count(0), avg_pp=mean(g), mean_win_pp=mean(win) if win else None,
              mean_loss_pp=mean(loss) if loss else None), "WL by batch")
        for k in ("all", "low", "other", "no_degree", "degree"):
            selected = [(p, q) for p, q in pairs if dict(all=True, low=float(p["train_pct"]) <= 52,
                        other=float(p["train_pct"]) > 52, degree=int(p["grid"]) >= 4,
                        no_degree=int(p["grid"]) < 4)[k]]
            x, y = ([float(pair[i]["accuracy_pct"]) for pair in selected] for i in (0, 1))
            count = sum(float(p["train_pct"]) <= 52 for p, q in selected)
            check(stats[k] == dict(n=len(x), low=count, avg_pct=mean(x), wl_avg_pct=mean(y),
                  contribution_pp=(sum(x)-sum(y))/128), "WL subset arithmetic")
    for group, value in d["results"].items():
        left, right = group.split("-")
        splits = {k: [] for k in ("both_above", "only_gin_low", "only_rival_low", "both_low")}
        for i in range(64):
            for j in ("c0", "c1"):
                p, q = records[left, i, j], records[right, i, j]
                check(p["seed"] == q["seed"], "confirmation pairing")
                key = ("only_gin_low" if float(q["train_pct"]) > 52 else "both_low"
                       ) if float(p["train_pct"]) <= 52 else (
                       "only_rival_low" if float(q["train_pct"]) <= 52 else "both_above")
                splits[key].append((float(p["accuracy_pct"]), float(q["accuracy_pct"])))
        for key, rows in splits.items():
            x, y = [z[0] for z in rows], [z[1] for z in rows]
            total = sum(x)-sum(y)
            check(value["parts"][key] == dict(n=len(x), gin_pct=mean(x) if x else None,
                  rival_pct=mean(y) if y else None, gap_pp=total/len(x) if x else None,
                  contribution_pp=total/128), "seed decomposition")
        check(value["overall_pp"] == 100*s["claims"][left]["tests"][right]["gap"]
              == sum(r["contribution_pp"] for r in value["parts"].values()), "overall")
    print("verified", len(NEURAL), "WL decompositions and", len(d["results"]), "neural contrasts")


if __name__ == "__main__":
    verify()
