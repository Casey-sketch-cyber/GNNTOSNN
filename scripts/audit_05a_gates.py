"""05a 独立审核，只读、只用标准库，不导入项目代码。仅在实验室服务器运行，只打印汇总。

用法：python -B audit_05a_gates.py <ingest> <coverage-目录名> [<prefix-目录名>]
只打开 original/*.tsv（数行数）、coverage.json 和可选的 manifest.json，不打开任何 npz 或 parquet 内容。
任一项为 false 即停核。退出码 0 仅表示列出的项目全部为 true。
"""
import hashlib
import json
from pathlib import Path
import sys

SOURCES = 65
root, cov = Path(sys.argv[1]), Path(sys.argv[2])
if len(cov.parts) != 1:
    raise SystemExit("第二个参数只写目录名")
checks, notes = {}, {}


def rows(path):
    """物理行数减表头。末行可以没有换行符。"""
    n, last = 0, b"\n"
    with path.open("rb") as f:
        while block := f.read(1 << 24):
            n += block.count(b"\n")
            last = block[-1:]
    return n + (last != b"\n") - 1


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


c = json.loads((root/cov/"coverage.json").read_bytes())
notes["coverage_sha256"] = digest(root/cov/"coverage.json")
notes["commit"], notes["duckdb"] = c["commit"], c["duckdb"]
files = sorted((root/"original").glob("*.tsv"))
comments = [p for p in files if p.name.startswith("comments_")]
articles = [p for p in files if p.name.startswith("articles_")]
checks["65_files"] = len(files) == SOURCES and len(comments) == 60 and len(articles) == 5
raw = sum(map(rows, comments))
notes["raw_comment_lines"], notes["raw_article_lines"] = raw, sum(map(rows, articles))
notes["coverage_rows"], notes["coverage_articles"] = c["rows"], c["articles"]
checks["comment_rows_equal"] = raw == c["rows"]
checks["dedup_adds_up"] = c["rows"] - c["duplicates"] == c["kept"] == sum(p["count"] for p in c["pieces"])
checks["32_parts"] = [p["part"] for p in c["pieces"]] == list(range(32))
checks["article_months_add_up"] = sum(d["articles"] for d in c["dates"]) == c["articles"]
# 以下不为零时须先说明原因，不自动判停。
notes["explain_if_nonzero"] = {k: c[k] for k in ("missing_article", "before_article", "root_flag_conflicts")}

month = {d["month_key"]: d for d in c["dates"]}
want = [f"{y}-{m:02}" for y in range(2018, 2023) for m in range(1, 13)]
notes["absent_months"] = [m for m in want if m not in month or not month[m]["with_comments"]]
checks["used_months_present"] = not [m for m in notes["absent_months"] if m != "2022-12"]


def late(key):
    d = month.get(key)
    return (d["later_than_day"], d["with_comments"]) if d and d["with_comments"] else None


table = {}
for m in range(1, 12):
    new, old = late(f"2022-{m:02}"), late(f"2021-{m:02}")
    # 交叉相乘，用整数判断 new < old/2。缺月或 2021 年比例为零均不通过。
    ok = bool(new and old and old[0] > 0 and 2*new[0]*old[1] >= old[0]*new[1])
    table[f"{m:02}"] = dict(y2022=new and round(new[0]/new[1], 5), y2021=old and round(old[0]/old[1], 5), ok=ok)
notes["late_reply_share"] = table
checks["stop_rule_a"] = all(x["ok"] for x in table.values())
notes["clock_windows"] = c["shifts"]

if len(sys.argv) > 3:
    prefix = Path(sys.argv[3])
    if len(prefix.parts) != 1:
        raise SystemExit("第三个参数只写目录名")
    m = json.loads((root/prefix/"manifest.json").read_bytes())
    notes["manifest_sha256"] = digest(root/prefix/"manifest.json")
    checks["same_commit"] = m["commit"] == c["commit"]
    checks["same_coverage"] = m["coverage_sha256"] == notes["coverage_sha256"]
    share = {}
    for tag in ("T", "V", "H"):
        bad = sum(m["exclusions"][tag].get(k, 0) for k in ("invalid_parent", "wrong_depth", "missing_or_late_root"))
        good = m["splits"][tag]["eligible"]
        share[tag] = dict(faults=bad, eligible=good, ok=bad+good > 0 and 20*bad <= bad+good)
    notes["structure_faults"] = share
    checks["stop_rule_b"] = all(x["ok"] for x in share.values())
    checks["eligible_adds_up"] = sum(x["eligible"] for x in share.values()) == m["counts"]["eligible"]
    checks["holdout_locked"] = all((root/prefix/n).stat().st_mode & 0o777 == 0
                                    for n in ("H-input.npz", "H-local.npz"))

print(json.dumps(dict(checks=checks, notes=notes), ensure_ascii=False, indent=2, sort_keys=True))
sys.exit(0 if all(checks.values()) else 1)
