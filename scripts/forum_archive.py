"""05a 数据覆盖核查。这里只处理表结构、文章时间和去重，不产生预测样本或标签。"""
import argparse
import calendar
from collections import Counter
import csv
from datetime import date, timedelta
import hashlib
import json
import os
import sys
from pathlib import Path
import subprocess

import forum_source as source
import forum_missing as missing

PLAN = Path("tasks/05a-forum-gin.md")
LOCK = "b5bb3ad666d4f5eac79f4db9c52e1d37d580bc18"
PLAN_SHA = "82f8f754ca241d15afc8038f3056df1f9a2583d501fc865387386f5278b301f7"
ARTICLES = "Article_Id Topic_1 Topic_2 Topic_3 Topic_Labels Timestamp".split()
COMMENTS = ("Comment_Id Author_Id Is_Reply Parent_Id Thread_Level Origin_Parent_Id Timestamp "
            "Article_Id Votes_Pos Votes_Neg").split()
READ = r"read_csv(?, delim='\t', header=true, all_varchar=true, quote='', escape='', nullstr='NA', strict_mode=true)"
PARTS = 32


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, doc):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(doc, f, allow_nan=False, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def read(path):
    return json.loads(path.read_bytes())


def version(names):
    require(hashlib.sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PLAN_SHA, "锁稿变化")
    def git(*a):
        return subprocess.check_output(["git", *a])
    head = git("rev-parse", "HEAD").decode().strip()
    git("merge-base", "--is-ancestor", LOCK, head)
    for n in [PLAN.as_posix()] + ["scripts/forum_"+s+".py" for s in names]:
        require(Path(n).read_bytes().replace(b"\r\n", b"\n") == git("show", head+":"+n), "执行源码未锁定")
    return head


def private_source():
    """正式入口只在实验室的个人挂载区内运行。"""
    require(sys.platform == "linux" and os.geteuid() != 0, "仅限实验室 Linux 个人账户")
    user = Path.home().name
    root = Path("/mnt/lab/users") / user / "gnntosnn-05a-forum" / "ingest"
    require(root == root.resolve(strict=True) and not root.is_relative_to(
            Path(__file__).resolve().parents[1]), "源区异常")
    for path in (root.parent, root):
        st = path.stat()
        require(path.is_dir() and st.st_uid == os.geteuid() and st.st_mode & 0o077 == 0,
                "只允许本人私有目录")
    return root


def outside(root):
    source_dir = private_source()
    real = root.resolve(strict=True)
    require(root.absolute() == real and real.is_dir() and real.is_relative_to(source_dir),
            "路径必须位于源区且不能重定向")
    return real


def new_folder(source_dir, target, prefix):
    require(source_dir == private_source() and outside(target.parent) == source_dir
            and target.name.startswith(prefix) and not target.is_symlink()
            and not target.exists(), "输出须为全新私有子目录")
    return source_dir/target.name


def inputs(root):
    inventory = read(root/"inventory.json")
    meta = read(root/"bsc-metadata.json")
    require(meta["data"]["latestVersion"]["datasetPersistentId"] == "doi:"+source.DOI, "DOI 不符")
    rows = source.files(meta)
    require(inventory["doi"] == source.DOI and inventory["version"] == "4.0"
            and inventory["license"] == source.LICENSE, "来源不一致")
    articles, comments = [], []
    for record, known in zip(rows, inventory["files"], strict=True):
        path = root/"original"/record["name"]
        require(path.resolve() == path and source.inspect(path, record) == known, "原件指纹不符")
        is_article = record["name"].startswith("articles_")
        with path.open("r", encoding="utf8", newline="") as file:
            require(next(csv.reader(file, delimiter="\t")) == (ARTICLES if is_article else COMMENTS),
                    "列名或顺序改变")
        (articles if is_article else comments).append(str(path))
    return articles, comments


def connect(folder):
    import duckdb
    return duckdb.connect(":memory:", config={"memory_limit": "4GB", "threads": "4",
                          "temp_directory": str(folder/"scratch"), "preserve_insertion_order": "false"})


def summary(cursor):
    labels = [field[0] for field in cursor.description]
    return [dict(zip(labels, row, strict=True)) for row in cursor.fetchall()]


def part_files(root):
    return [root/f"part-{i:02}.parquet" for i in range(PARTS)]


def timestamps():
    """维也纳换钟日前后各一天，按 UTC 日检查倒序率，不偏移来源原始时间。"""
    for year in range(2018, 2023):
        for month in (3, 10):
            day = date(year, month, 31)
            day -= timedelta(days=(day.weekday()+1) % 7)
            yield str(day), calendar.timegm(day.timetuple())-86400, calendar.timegm(day.timetuple())+172800


def quote(path):
    return "'" + path.as_posix().replace("'", "''") + "'"


def audit(db, articles, comments, folder):
    db.execute(f"""create table paper as select distinct Article_Id::bigint a, Timestamp::bigint pub
                   from {READ}""", [articles])
    ac, au, av = db.execute("""select count(*),count(distinct a),
                    count(*) filter(where a>0 and pub>0) from paper""").fetchone()
    require(ac == au == av and ac > 0, "文章时间冲突或缺失，或文章字段非正")
    # 仅读取建树所需列。不要读取作者的缺失状态、主题或最终票数。
    copied, = db.execute(f"""copy (
        select Article_Id::bigint a, ('0x'||Comment_Id)::ubigint cid,
               ('0x'||Parent_Id)::ubigint par, ('0x'||Origin_Parent_Id)::ubigint root,
               Is_Reply::tinyint reply, Thread_Level::integer dep, Timestamp::bigint ts,
               (Article_Id::bigint % {PARTS})::int bucket
        from {READ}) to {quote(folder/"buckets")} (format parquet, partition_by (bucket), compression zstd)""",
               [comments]).fetchone()
    # NULL 和负余数会生成普通循环没有覆盖的目录。还须核对实际读回的总行数。
    allowed = {f"bucket={i}" for i in range(PARTS)}
    require(copied > 0 and all(p.is_dir() and p.name in allowed for p in (folder/"buckets").iterdir()),
            "异常分区，评论所属文章缺失或非法")
    raw = 0
    total = 0
    check = []
    edges = Counter()
    for i, dest in enumerate(part_files(folder)):
        bucket = folder/"buckets"/f"bucket={i}"
        if not bucket.is_dir():
            continue
        db.execute(f"""create or replace temp view r as select * from
                   read_parquet({quote(bucket/"*.parquet")},hive_partitioning=false)""")
        raw += db.execute("select count(*) from r").fetchone()[0]
        db.execute("create or replace temp table q as select distinct a,cid,par,root,reply,dep,ts from r")
        n, unique, valid = db.execute("""select count(*), count(distinct cid), count(*) filter
                    (where cid>0 and a>0 and (root is null or root>0) and ts>0 and dep>=0 and reply in (0,1)
                    and (par is null or par>0)) from q""").fetchone()
        require(n == unique == valid, f"分区 {i} 的匿名评论键冲突或基本字段缺失")
        edges.update(missing.edge_counts(db))
        total += n
        db.execute(f"""copy (select q.*,p.pub from q left join paper p using (a)
                      order by a,root,ts,cid) to {quote(dest)} (format parquet,compression zstd)""")
        check.append(dict(part=i, count=n, sha256=sha(dest)))
    require(raw == copied, "分区行数与原评论表不符")
    # 同一匿名评论键不能对应不同的文章。合并、去重在此之前完成。
    fragments = [str(p) for p in part_files(folder) if p.exists()]
    require(len(fragments) > 0, "无有效记录")
    db.read_parquet(fragments).create_view("c")
    seen, kept = db.execute("select count(distinct cid),count(*) from c").fetchone()
    require(kept == seen == total, "跨分区评论键冲突")
    complete = summary(db.execute("""select count(*) filter(where pub is null) missing_article,
        count(*) filter(where ts<pub) before_article,
        count(*) filter(where root is not null and ((par is null)<>(reply=0)
             or (cid=root)<>(reply=0) or (dep=0)<>(reply=0))) root_flag_conflicts,
        count(*) filter(where strftime(make_timestamp(pub*1000000),'%Y-%m')
            <> strftime(make_timestamp(ts*1000000),'%Y-%m')) replies_in_later_or_earlier_month from c"""))[0]
    monthly = summary(db.execute("""with latest as (select a,pub,max(ts)-pub duration from c
       where pub is not null group by a,pub)
       select strftime(make_timestamp(p.pub*1000000),'%Y-%m') month_key, count(*) articles,
         count(duration) with_comments, median(duration) median_seconds,
         quantile_cont(duration,0.90) p90_seconds, count(*) filter(where duration>86400) later_than_day
       from paper p left join latest using (a,pub) group by 1 order by 1"""))
    db.execute("create table clocks(label varchar, lo bigint, hi bigint)")
    db.executemany("insert into clocks values (?, ?, ?)", list(timestamps()))
    clocks = summary(db.execute("""with t as (select label,x.a,x.par,x.ts from c x join clocks
       on x.ts>=lo and x.ts<hi where x.reply=1)
       select label,count(*) replies,count(*) filter(where p.cid is null) missing_parent,
         count(*) filter(where t.ts<p.ts) reversed_edges,
         count(*) filter(where t.ts>p.ts-3600 and t.ts<p.ts) reversed_in_hour
       from t left join c p on t.par=p.cid and t.a=p.a group by label order by label"""))
    return dict(articles=ac, rows=raw, kept=kept, duplicates=raw-kept, dates=monthly, shifts=clocks,
                pieces=check, missing_roots=missing.audit_missing(db, edges), **complete)


def main():
    import duckdb
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = outside(args.dir)
    dest = new_folder(root, args.output, "coverage-")
    require(duckdb.__version__ == "1.4.3", "DuckDB 版本变化")
    head = version(["archive", "source", "missing"])
    a, c = inputs(root)
    dest.mkdir(mode=0o700)
    with connect(dest) as db:
        report = audit(db, a, c, dest)
    require(len(report["pieces"]) == PARTS, "分区缺失")
    report.update(commit=head, plan=LOCK, inventory=sha(root/"inventory.json"), duckdb=duckdb.__version__)
    save(dest/"coverage.json", report)
    missing.check_coverage(report, (t[0] for t in timestamps()))
    print("coverage", head, sha(dest/"coverage.json"), report["kept"], report["duplicates"])


if __name__ == "__main__":
    main()
