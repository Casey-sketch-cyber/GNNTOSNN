"""05a 根字段缺失的独立诊断。仅在实验室服务器运行，只读已保留的原始分区，只打印聚合数。

用法：python -B diagnose_missing_root.py <保留的 coverage 目录> <全新的私有工作目录>
不导入项目代码。不计算 t16、任何树的回复数、窗口内新增数或标签，也不打印键、文章号或时刻。
工作目录须不存在，脚本新建后存放临时库，由执行者核对输出后自行清理。
"""
import calendar
from datetime import date, timedelta
import json
from pathlib import Path
import sys

import duckdb

source, work = Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2])
if work.resolve().is_relative_to(source):
    raise SystemExit("工作目录不能放在保留现场内")
work.mkdir(mode=0o700)
db = duckdb.connect(str(work/"diag.duckdb"), config={
    "memory_limit": "4GB", "threads": "4", "temp_directory": str(work/"spill"),
    "preserve_insertion_order": "false"})
out = {"duckdb": duckdb.__version__}


def one(sql):
    cur = db.execute(sql)
    names = [c[0] for c in cur.description]
    return dict(zip(names, cur.fetchone(), strict=True))


def many(sql):
    cur = db.execute(sql)
    names = [c[0] for c in cur.description]
    return [dict(zip(names, row, strict=True)) for row in cur.fetchall()]


buckets = sorted(p for p in (source/"buckets").iterdir())
if {p.name for p in buckets} != {f"bucket={i}" for i in range(32)}:
    raise SystemExit("保留分区名称不符")
db.execute("""create table u(a bigint, cid ubigint, par ubigint, root ubigint,
              reply tinyint, dep integer, ts bigint)""")
edges = {}
for folder in buckets:
    files = [str(p) for p in sorted(folder.glob("*.parquet"))]
    db.execute("""create or replace temp table t as select distinct a,cid,par,root,reply,dep,ts
                  from read_parquet(?, hive_partitioning=false)""", [files])
    db.execute("insert into u select * from t")
    # 对照组：根字段完整的回复边。父子同文章，因此必在同一分区。
    part = one("""select count(*) replies,
          count(*) filter(where p.cid is null) parent_absent,
          count(*) filter(where p.ts > c.ts) parent_later,
          count(*) filter(where p.ts = c.ts) parent_same_second,
          count(*) filter(where p.cid is not null and p.dep+1 <> c.dep) depth_wrong,
          count(*) filter(where p.cid is not null and p.root is distinct from c.root) root_differs
        from t c left join t p on c.a=p.a and c.par=p.cid
        where c.root is not null and c.par is not null""")
    for k, v in part.items():
        edges[k] = edges.get(k, 0)+v
out["complete_root_edges"] = edges
out["known_root_flags"] = one("""select
      count(*) filter(where (dep=0) <> (reply=0)) depth_vs_reply,
      count(*) filter(where (par is null) <> (reply=0)) parent_vs_reply,
      count(*) filter(where (cid=root) <> (reply=0)) self_root_vs_reply from u where root is not null""")
out["total"] = one("select count(*) n from u")["n"]
out["repeated_keys_global"] = one(
    "select count(*) n from (select cid from u group by cid having count(*) > 1)")["n"]

# 缺根行，父评论按全局键查找，不预设同文章。
db.execute("create table o as select * from u where root is null")
db.execute("""create table j as select o.*, p.cid pcid, p.a pa, p.root proot, p.dep pdep, p.ts pts
              from o left join u p on o.par=p.cid""")
out["missing_root"] = one("select count(*) n_rows, count(distinct a) articles, count(distinct cid) n_keys from o")
out["joined_rows"] = one("select count(*) n from j")["n"]
out["most_missing_in_one_article"] = one("select max(n) n from (select count(*) n from o group by a)")["n"]
out["classes"] = many("""select kind, count(*) n from (select case
      when par is null or reply <> 1 then 'X_unexpected'
      when dep=0 and pcid is null then 'C_parent_absent'
      when dep=0 and pa <> a then 'X_parent_in_other_article'
      when dep=0 and proot is not null and pts = ts then 'B0_parent_same_second'
      when dep=0 and proot is not null and pts > ts and pts-ts < 3600 then 'B1_parent_later_within_hour'
      when dep=0 and proot is not null and pts > ts then 'B2_parent_later_hour_or_more'
      when dep>0 and pcid is not null and pa=a and proot is null and pdep+1=dep and pts<=ts then 'A_descendant'
      else 'X_unexpected' end kind from j) group by kind order by kind""")
out["head_parent_agrees_with_dictionary"] = one("""select count(*) heads,
      count(*) filter(where pdep=0 and proot=pcid) parent_is_root,
      count(*) filter(where pdep>0 and proot<>pcid) parent_is_reply
      from j where dep=0 and pcid is not null""")

# 封闭性：完整根的行不应以缺根行为父或根。
out["closure"] = one("""select
      (select count(*) from u where root is not null and par in (select cid from o)) known_root_under_missing,
      (select count(*) from u where root in (select cid from o)) root_is_missing_row""")

# 子孙归到哪类起点。深度每步减一，因此必在有限步停止。
out["descendants_by_head"] = many("""with recursive walk as (
        select cid head, cid, case when pcid is null then 'C' else 'B' end kind from j where dep=0
        union all select w.head, o.cid, w.kind from walk w join o on o.par=w.cid and o.dep>0)
      select kind, count(distinct head) heads, count(*) n_rows, count(distinct cid) distinct_rows
      from walk group by kind order by kind""")

# 十月换回冬令时，当地 02:00 至 03:00 出现两次，对应 UTC 00:00 至 02:00。
db.execute("create table clock(lo bigint, hi bigint)")
for year in range(2018, 2023):
    day = date(year, 10, 31)
    day -= timedelta(days=(day.weekday()+1) % 7)
    start = calendar.timegm(day.timetuple())
    db.execute("insert into clock values (?,?)", [start, start+7200])
out["later_parent_heads_in_october_clock_change"] = one("""select count(*) heads,
      count(*) filter(where exists(select 1 from clock where ts>=lo and ts<hi and pts>=lo and pts<hi)) both_inside,
      count(*) filter(where exists(select 1 from clock where (ts>=lo and ts<hi) or (pts>=lo and pts<hi))) either_inside
      from j where dep=0 and pcid is not null""")
out["rows_in_october_clock_change"] = one(
    "select count(*) n from u where exists(select 1 from clock where ts>=lo and ts<hi)")["n"]
db.close()
print(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True))
