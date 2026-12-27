"""从已审核的覆盖分区核查文章字段缺失的分布，绝不形成前缀或标签。"""
import json
from pathlib import Path
import sys

from forum_archive import connect, outside, part_files, read, require, sha, summary

base = outside(Path(sys.argv[1]))
file = base/"coverage.json"
require(sha(file) == sys.argv[2], "覆盖指纹不符")
coverage = read(file)
parts = part_files(base)
for p, info in zip(parts, coverage["pieces"], strict=True):
    require(p.resolve() == p and sha(p) == info["sha256"], "错误分区")
with connect(Path.cwd().parent/"audit-private") as db:
    db.read_parquet([str(p) for p in parts]).create_view("c")
    ans = summary(db.execute("""select case when pub is null then 'missing_article' else 'before_article' end reason,
            count(*) n, count(distinct a) articles,
            count(*) filter(where reply=0) root_rows,
            count(*) filter(where root is null) absent_root
            from c where pub is null or ts<pub group by 1 order by 1"""))
    years = summary(db.execute("""select strftime(make_timestamp(ts*1000000),'%Y') as comment_year,
            count(*) filter(where pub is null) missing_article, count(*) filter(where ts<pub) before_article
            from c where pub is null or ts<pub group by 1 order by 1"""))
    require(all(coverage[x["reason"]] == x["n"] for x in ans), "数量变化")
    print(json.dumps(dict(coverage=sha(file), totals=ans, years=years), indent=2, sort_keys=True))
