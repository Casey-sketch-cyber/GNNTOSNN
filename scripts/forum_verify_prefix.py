"""独立路径，从发布的 TSV 对照哈希抽取的 256 个 T 样本。无项目特征、树或计分函数依赖。"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
from itertools import combinations, groupby
from math import cos, log, log1p, pi, sin
from pathlib import Path
import statistics

import numpy as np

from forum_archive import connect, inputs, outside, part_files, private_source, read, require, save, sha, version


def locate(db, pieces, wanted):
    found = {}
    for part in pieces:
        keys = db.execute("""select a,root from read_parquet(?) where root is not null group by a,root having count(*)>=17""",
                          [str(part)]).fetchall()
        for a, r in keys:
            k = hashlib.sha256(b"forum-05a-rank-v1\0"+a.to_bytes(8, "big")+r.to_bytes(8, "big")).digest()
            if k in wanted:
                require(k not in found, "重复样本键")
                found[k] = (a, r)
    require(set(found) == wanted, "复核索引不全")
    return found


def prefix(root, events):
    """单独重排，不依据原始行序和汇总深度。"""
    seen = set()
    stamps, ids, pred = [], [], []
    for sec, rows in groupby(sorted(events), key=lambda x: x[0]):
        if len(ids) == 17:
            break
        same = {c: p for _, c, p in rows}
        while same:
            possible = [c for c, p in same.items() if (not ids and c == root and not p) or p in seen]
            require(len(possible) > 0, "缺父")
            node = min(possible, key=lambda c: hashlib.sha256(
                b"forum-05a-tie-v1\0"+c.to_bytes(8, "big")).hexdigest())
            pred.append(ids.index(same[node]) if ids else 0)
            stamps.append(sec)
            ids.append(node)
            seen.add(node)
            del same[node]
    require(len(ids) == 17, "跨秒截点")
    positives = sum(stamps[-1] < t <= stamps[-1]+86400 for t, _, _ in events)
    return stamps, pred, int(positives >= 16)


def alternate(pub, times, p):
    """用路径集合枚举节点距离，逐个节点重建时间、分支和统计特征。"""
    timing, structural, paths, branch = [], [], [], []
    freq = Counter(p[1:])
    for j, moment in enumerate(times):
        day, cycle = (moment % 86400)/86400, (moment % 604800)/604800
        timing.append([log1p(moment-pub), log1p(moment-times[0]), log1p(moment-times[max(0, j-1)]),
                       log1p(times[-1]-moment), sin(2*pi*day), cos(2*pi*day), sin(2*pi*cycle), cos(2*pi*cycle)])
        route = [] if not j else paths[p[j]]+[j]
        paths.append(route)
        branch.append(route[0] if j else 0)
        structural.append([int(not j), j, p[j], j-p[j], len(route), freq[j], log1p(moment-times[p[j]])])
    durations = [b-a for a, b in zip(times, times[1:])]
    parts = [log1p(times[j+4]-times[j]) for j in range(0, 16, 4)]
    pace = [log1p(x) for x in [sum(durations), min(durations), statistics.mean(durations),
            max(durations), statistics.pstdev(durations), *statistics.quantiles(durations, method="inclusive")]]
    pace.extend(parts+[parts[0]-parts[3]]+[sum(t > times[-1]-d for t in times[1:]) for d in (60, 300, 3600)])
    depth = [len(s) for s in paths]
    deg = sorted([freq[j] for j in range(17)], reverse=True)
    bcount = Counter(branch[1:])
    def ent(values):
        return -sum((v/16)*log(v/16) for v in values)
    def pairs(x):
        return sum(u == v for u, v in combinations(x, 2))
    shape = [freq[0], deg.count(0), max(depth), statistics.mean(depth), statistics.pstdev(depth),
             *deg[:3], statistics.pstdev(deg), ent(freq.values()), max(bcount.values()), ent(bcount.values()),
             statistics.mean(j-p[j] for j in range(1, 17)), pairs(branch[13:]), len(set(branch[13:])),
             sum(k >= 9 for k in p[13:]), p[13:].count(0), statistics.mean(depth[13:]),
             sum(branch[i] == branch[i-1] for i in range(13, 17)),
             sum(x in branch[9:13] for x in branch[13:]), pairs(p[13:]),
             statistics.mean(len(set(u)^set(v)) for u, v in combinations(paths, 2))]
    return np.column_stack([timing, structural]), np.array(sum(timing, [])+pace+sum(structural, [])+shape)


def eligible_cut(pub, root, events):
    """从原始秒值独立复算前缀条件。仅取截止秒及以前，不数随访。"""
    periods = {
        "T": ("2018-01-08", "2021-01-01"), "V": ("2021-01-08", "2022-01-01"),
        "H": ("2022-01-08", "2022-12-01"),
    }
    if pub is None or len(events) < 17:
        return None
    cutoff = sorted(e[0] for e in events)[16]
    before = [e for e in events if e[0] <= cutoff]
    if len(before) != 17 or min(e[0] for e in before) < pub:
        return None
    def second(d):
        return int(datetime.fromisoformat(d+"T00:00:00+00:00").timestamp())
    tag = next((k for k, (lo, hi) in periods.items()
                if second(lo) <= pub and cutoff+86400 < second(hi)), None)
    if tag is None:
        return None
    by_key = {e[1]: e for e in before}
    if len(by_key) != 17 or root not in by_key or by_key[root][2:] != (0, 0, 0):
        return None
    for ts, node, parent, reply, depth in before:
        if node != root and (not reply or parent not in by_key
                             or by_key[parent][0] > ts or depth != by_key[parent][4]+1):
            return None
    return tag, cutoff, set(by_key)


def recheck(db, sql, articles, comments, found, manifest, report):
    # 直接按数值转换后的文章和父键比较，不用生产的冲突索引。
    orphan = db.execute(f"""select distinct Article_Id::bigint, Comment_Id, Parent_Id, Timestamp::bigint
                         from {sql} where Origin_Parent_Id is null""", [comments]).fetchall()
    unique = set((a, int(c, 16), int(p, 16), t) for a, c, p, t in orphan)
    require(len(unique) == report["n"], "原始缺根件数不符")
    articles_to_read = {a for a, _ in found.values()} | {a for a, _, _, _ in unique}
    db.execute("create or replace temp table affected (art bigint primary key)")
    db.executemany("insert into affected values (?)", [(a,) for a in articles_to_read])
    papers = db.execute(f"""select distinct art,Timestamp::bigint from {sql}
                      join affected on Article_Id::bigint=art""", [articles]).fetchall()
    pub = dict(papers)
    require(len(papers) == len(pub), "原始文章时间冲突")
    known = db.execute(f"""select distinct art, Origin_Parent_Id, Timestamp::bigint, Comment_Id,
              Parent_Id, Is_Reply::integer, Thread_Level::integer from {sql}
              join affected on Article_Id::bigint=art where Origin_Parent_Id is not null""", [comments]).fetchall()
    events, claims = defaultdict(set), set()
    parent_keys = {(a, p) for a, _, p, _ in unique}
    for art, raw_root, t, c, p, reply, dep in known:
        key = (art, int(raw_root, 16))
        cid = int(c, 16)
        events[key].add((t, cid, int(p or "0", 16), reply, dep))
        if (art, cid) in parent_keys:
            claims.add(key)
    require(len(claims) == report["distinct_known_roots"], "缺根涉及的已知根不符")
    rejected = {k: [] for k in ("T", "V", "H")}
    valid = {}
    for a, root in claims | set(found.values()):
        result = eligible_cut(pub.get(a), root, events[(a, root)])
        if result is None:
            continue
        tag, sec, keys = result
        if any(area == a and p in keys and ts <= sec for area, _, p, ts in unique):
            rejected[tag].append(hashlib.sha256(b"forum-05a-rank-v1\0"+a.to_bytes(8, "big")
                                                +root.to_bytes(8, "big")).digest())
        else:
            valid[(a, root)] = tag
    require(all(valid.get(key) == "T" for key in found.values()), "抽查前缀有可见冲突或不合格")
    result = {}
    for tag, ids in rejected.items():
        proof = manifest["missing_and_clock"][tag]
        n = manifest["exclusions"][tag].get("visible_root_conflict", 0)
        require(proof["conflicts"] == n == len(ids) and proof["digest"] ==
                hashlib.sha256(b"".join(sorted(ids))).hexdigest(), "独立的冲突集合不一致")
        result[tag] = n
    return dict(n_missing=len(unique), n_affected=len(claims), conflicts=result)


def verify(folder, covered, dest):
    manifest = read(dest/"manifest.json")
    require(sha(covered/"coverage.json") == manifest["coverage_sha256"], "覆盖核查变化")
    files = manifest["files"]
    require(sha(dest/"T.npz") == files["T.npz"], "训练文件变化")
    with np.load(dest/"local-train-anchors.npz", allow_pickle=False) as x:
        anchors = [bytes(row) for row in x["digests"]]
    require(len(anchors) == 256 and anchors == sorted(set(anchors)), "抽查 256 个去重前缀")
    a, c = inputs(folder)
    with connect(dest) as db:
        found = locate(db, part_files(covered), set(anchors))
        db.execute("create table wanted(i integer, article bigint, master ubigint)")
        db.executemany("insert into wanted values (?,?,?)",
                       [(i, int(found[h][0]), int(found[h][1])) for i, h in enumerate(anchors)])
        sql = r"read_csv(?, delim='\t', quote='', escape='', header=true, all_varchar=true, nullstr='NA', strict_mode=true)"
        independent = recheck(db, sql, a, c, found, manifest, read(covered/"coverage.json")["missing_roots"])
        published = dict(db.execute(f"""select distinct i,Timestamp::bigint from {sql}
                    inner join wanted on Article_Id::bigint=article""", [a]).fetchall())
        rows = db.execute(f"""select distinct i, Timestamp::bigint, Comment_Id, Parent_Id from {sql}
                inner join wanted on ('0x'||Origin_Parent_Id)::ubigint=master and Article_Id::bigint=article""", [c]).fetchall()
    sets = [set() for _ in anchors]
    for i, sec, uid, pred in rows:
        sets[i].add((sec, int(uid, 16), int(pred or "0", 16)))
    max_diff = 0.
    with np.load(dest/"T.npz", allow_pickle=False) as z:
        all_nodes, all_fields, labels, parent = (z[k][:256] for k in ("node", "full", "y", "parent"))
    for i, h in enumerate(anchors):
        dates, pred, outcome = prefix(found[h][1], sets[i])
        require(outcome == int(labels[i]) and pred == parent[i].tolist(), "训练标签或边不符")
        node, total = alternate(published[i], dates, pred)
        for actual, manual in ((all_nodes[i], node), (all_fields[i], total)):
            error = abs(actual-manual.astype(np.float32))
            require(float(error.max()) < 1.e-5, "独立特征不符")
            max_diff = max(max_diff, float(error.max()))
    return dict(n=len(anchors), rechecked=independent, mismatches=0, max_float32_difference=max_diff,
                manifest=sha(dest/"manifest.json"), anchors=sha(dest/"local-train-anchors.npz"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, required=True)
    args = parser.parse_args()
    root, covered, dest = (outside(p) for p in (args.dir, args.coverage, args.prefix))
    require(covered.parent == dest.parent == root == private_source(), "目录异常")
    head = version(["source", "archive", "tree", "features", "prepare", "verify_prefix", "missing"])
    require(read(dest/"manifest.json")["commit"] == head, "复核须同版本")
    require(read(covered/"coverage.json")["commit"] == head and
            all((dest/name).stat().st_mode & 0o777 == 0 for name in ("H-input.npz", "H-local.npz")),
            "覆盖版本或封存权限不符")
    record = dict(commit=head, **verify(root, covered, dest))
    save(dest/"verified.json", record)
    print(record)


if __name__ == "__main__":
    main()
