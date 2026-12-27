"""05a R3。源覆盖和构建前核对同一批缺根记录。只向报告写汇总。"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json


SIGNATURE = "58d00c5a862fff50a1308bb38d14b4f75a0dffea0c18b47cbbf5a53e1b5ff554"
OCTOBER = ("2018-10-28", "2019-10-27", "2020-10-25", "2021-10-31", "2022-10-30")
WINDOWS = tuple(int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()) for day in OCTOBER)
YEARS = {
    "2018": [6, 0, 0, 16], "2019": [1, 1, 1, 18], "2020": [3, 0, 0, 2],
    "2021": [7, 0, 0, 20], "2022": [2, 2, 0, 0],
}
EDGES = dict(replies=31904154, parent_absent=0, parent_later=0, parent_same_second=0,
             depth_wrong=0, root_differs=0)
EMPTY_CLOCK = dict(span=0, prefix=0, cutoff=0, other_input=0, label_end=0)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def identity(rows):
    keys = sorted(rows)
    encoded = json.dumps(keys, separators=(",", ":")).encode("ascii")
    articles = Counter(r[0] for r in keys)
    return dict(n=len(keys), articles=len(articles), maximum=max(articles.values(), default=0),
                signature=hashlib.sha256(encoded).hexdigest())


def clock_exposure(pub, times):
    """不看随访记录。总重叠与三个互斥子项分开，文章时刻也属于输入。"""
    result = EMPTY_CLOCK.copy()
    cutoff = times[-1]
    end = cutoff + 86400
    for lo in WINDOWS:
        if times[0] < lo+7200 and end >= lo:
            result["span"] = 1
        if times[0] < lo+7200 and cutoff >= lo:
            result["prefix"] = 1
    def inside(t):
        return any(lo <= t < lo+7200 for lo in WINDOWS)
    if inside(cutoff):
        result["cutoff"] = 1
    elif inside(pub) or any(inside(t) for t in times[:-1]):
        result["other_input"] = 1
    elif inside(end):
        result["label_end"] = 1
    return result


def edge_counts(db):
    """同文章一定同分区。在已有去重表上核查，避免全量自连。"""
    cursor = db.execute("""select count(*) replies,
        count(*) filter(where p.cid is null) parent_absent,
        count(*) filter(where p.ts > m.ts) parent_later,
        count(*) filter(where p.ts = m.ts) parent_same_second,
        count(*) filter(where p.cid is not null and p.dep+1 <> m.dep) depth_wrong,
        count(*) filter(where p.cid is not null and p.root is distinct from m.root) root_differs
        from q m left join q p on m.a=p.a and m.par=p.cid
        where m.root is not null and m.reply=1""")
    return dict(zip((h[0] for h in cursor.description), cursor.fetchone(), strict=True))


def describe(rows):
    """行前 6 项沿用首次签名，后 4 项来自按全库键查到的父。"""
    groups = set()
    kinds, by_year, heads = Counter(), {}, {}
    check(len({r[1] for r in rows}) == len(rows), "缺根键重复")
    for a, cid, par, reply, dep, ts, pa, pr, pd, pt in rows:
        check(reply == 1 and par is not None, "缺根记录并非回复")
        if dep > 0:
            check(pa == a and pr is None and pd+1 == dep and pt <= ts, "缺根子孙路径异常")
            kind = "A"
        elif pa is None:
            kind = "C"
        elif pa != a:
            check(pr is not None and pt < ts, "跨文章父键变化")
            kind = "X"
        else:
            check(pr is not None and 0 < pt-ts < 3600 and any(
                lo <= ts < pt < lo+7200 for lo in WINDOWS), "未登记的时间倒序或其他缺根起点")
            groups.add((a, pr))
            kind = "B"
        year = str(datetime.fromtimestamp(ts, timezone.utc).year)
        by_year.setdefault(year, [0, 0, 0, 0])["BCXA".index(kind)] += 1
        kinds[kind] += 1
        heads[cid] = (kind, par)
    chains = Counter()
    for key in heads:
        walked = set()
        while heads[key][0] == "A":
            check(key not in walked and heads[key][1] in heads, "缺根子孙环或中断")
            walked.add(key)
            key = heads[key][1]
        chains[heads[key][0]] += 1
    return dict(**identity([r[:6] for r in rows]), classes=dict(kinds), chains=dict(chains),
                years_BCXA=by_year, distinct_known_roots=len(groups))


def audit_missing(db, edges):
    # c 覆盖全部 32 个分区。用少量键做半连接，不依赖文章号查找父。
    db.execute("create temp table orphan as select a,cid,par,reply,dep,ts from c where root is null")
    db.execute("""create temp table head_parent as select a,cid,root,dep,ts from c
                  where cid in (select par from orphan)""")
    rows = db.execute("""select m.a,m.cid,m.par,m.reply,m.dep,m.ts,p.a,p.root,p.dep,p.ts
                         from orphan m left join head_parent p on p.cid=m.par""").fetchall()
    par, root = db.execute("""select
        count(*) filter(where par in (select cid from orphan)),
        count(*) filter(where root in (select cid from orphan))
        from c where root is not null""").fetchone()
    span = " or ".join(f"(ts>={lo} and ts<{lo+7200})" for lo in WINDOWS)
    clock_rows, = db.execute(f"select count(*) from c where {span}").fetchone()
    return dict(**describe(rows), known_uses_missing_as_par=par, known_uses_missing_as_root=root,
                complete_root_edges=dict(edges), october_rows=clock_rows)


def check_missing(info):
    expected = dict(n=79, articles=18, maximum=20, signature=SIGNATURE,
                    classes={"A": 56, "B": 19, "C": 3, "X": 1}, chains={"B": 57, "C": 14, "X": 8},
                    years_BCXA=YEARS, distinct_known_roots=18, known_uses_missing_as_par=0,
                    known_uses_missing_as_root=0, complete_root_edges=EDGES, october_rows=1137)
    for name, value in expected.items():
        check(info[name] == value, "缺根核查不符 "+name)


def check_coverage(report, window_labels):
    check((report["rows"], report["kept"], report["root_flag_conflicts"]) ==
          (44900528, 44767857, 0), "原始规模或根标记不符")
    check_missing(report["missing_roots"])
    shifts = report["shifts"]
    check([r["label"] for r in shifts] == list(window_labels) and len(shifts) == 10, "换钟窗口缺失")
    for s in shifts:
        expected = YEARS[s["label"][:4]][0] if s["label"] in OCTOBER else 0
        check(s["reversed_edges"] == s["reversed_in_hour"] == expected, "换钟倒序变化")
    dates = {r["month_key"]: r for r in report["dates"]}
    check(all(dates.get(f"{y}-{m:02}", {}).get("with_comments", 0)
              for y in range(2018, 2023) for m in range(1, 13) if (y, m) != (2022, 12)), "月份不全")
    for m in range(1, 12):
        new, old = (dates[f"{year}-{m:02}"] for year in (2022, 2021))
        check(old["later_than_day"] > 0 and 2*new["later_than_day"]*old["with_comments"]
              >= old["later_than_day"]*new["with_comments"], "晚于一天的文章比例异常")


def conflict_index(rows):
    result = {}
    for a, _, par, _, _, sec in rows:
        key = (a, par)
        result[key] = min(sec, result.get(key, sec))
    return result


def read_missing(db, paths, expected):
    rows = db.execute("""select a,cid,par,reply,dep,ts from read_parquet(?)
                         where root is null""", [[str(p) for p in paths]]).fetchall()
    for key, value in identity(rows).items():
        check(expected[key] == value, "分区缺根记录变化 "+key)
    return conflict_index(rows)
