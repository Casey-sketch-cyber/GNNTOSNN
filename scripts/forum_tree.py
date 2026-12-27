"""05a 固定单棵树的可见前缀、未来标签和按文日期切分。只保留去标识张量。"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import struct

import numpy as np

from forum_archive import require
from forum_missing import clock_exposure, EMPTY_CLOCK

DAY = 86400
WEEK = 7*DAY
N = 17
CAP = 100_000


def utc(x):
    return int(datetime.fromisoformat(x).replace(tzinfo=timezone.utc).timestamp())


SPLITS = {
    "T": (utc("2018-01-08"), utc("2021-01-01")),
    "V": (utc("2021-01-08"), utc("2022-01-01")),
    "H": (utc("2022-01-08"), utc("2022-12-01")),
}


def rank_key(article, root):
    return hashlib.sha256(b"forum-05a-rank-v1\0"+struct.pack(">QQ", article, root)).digest()


def tie_key(cid):
    return hashlib.sha256(b"forum-05a-tie-v1\0"+struct.pack(">Q", cid)).digest()


def ordered_prefix(root, rows):
    """按秒稳定分组。在同秒反复取父已到场且打平键最小的一条。

    行为 (cid, parent 或 0, reply, depth, ts)，已按时刻排序，只接受前 17 个。
    """
    require(len(rows) == N, "须为恰好 17 条")
    where = {}
    parents, times, levels = [], [], []
    i = 0
    while i < N:
        j = i+1
        while j < N and rows[j][4] == rows[i][4]:
            j += 1
        pending = rows[i:j]
        if len(pending) > 1:
            pending.sort(key=lambda row: tie_key(row[0]))
        while pending:
            if len(pending) == 1:
                idx = 0
            else:
                idx = next((k for k, r in enumerate(pending) if r[1] in where
                            or (not where and r[0] == root and r[1] == 0)), -1)
                if idx < 0:
                    return "invalid_parent"
            cid, par, reply, dep, ts = pending.pop(idx)
            if not where:
                if cid != root or par != 0 or reply != 0:
                    return "missing_or_late_root"
                p = 0
            else:
                if par not in where or cid in where or reply != 1 or ts < times[-1]:
                    return "invalid_parent"
                p = where[par]
            depth = 0 if not where else levels[p]+1
            if dep != depth:
                return "wrong_depth"
            parents.append(p)
            levels.append(depth)
            times.append(ts)
            where[cid] = len(parents)-1
        i = j
    return parents, times


def sample(article, root, pub, rows, missing=None):
    """每条输入已按秒升序。看完前缀前不用后续信息，跨同秒边界按该秒结束时处理。"""
    if pub is None:
        return "missing_article"
    tag = next((k for k, (first, last) in SPLITS.items() if first <= pub < last), None)
    if tag is None:
        return "outside_article_date"
    if len(rows) < N:
        return "short"
    cutoff = rows[N-1][4]
    if len(rows) > N and rows[N][4] == cutoff:
        return "tie_at_cut"
    start, end = SPLITS[tag]
    if cutoff+DAY >= end:
        return "incomplete_day"
    if rows[0][4] < pub:
        return "before_publication"
    valid = ordered_prefix(root, rows[:N])
    if isinstance(valid, str):
        return valid
    if missing and any(missing.get((article, r[0]), cutoff+1) <= cutoff for r in rows[:N]):
        return "visible_root_conflict"
    parents, times = valid
    # 时间排序、同秒判定和完整随访已保证。第 32 条回复是含根的第 33 个点。
    outcome = int(len(rows) >= 33 and cutoff < rows[32][4] <= cutoff+DAY)
    return tag, rank_key(article, root), pub, times, parents, outcome, (pub-start)//WEEK


def groups(db, part):
    table = db.execute("""select a, root, coalesce(pub,-1) pub, cid, coalesce(par,0) par,
             reply, dep, ts from read_parquet(?) where root is not null order by a,root,ts,cid""", [str(part)]).fetchnumpy()
    art, root, ts = table["a"], table["root"], table["ts"]
    if len(ts) == 0:
        yield 0, 0
        return
    edges = np.flatnonzero((art[1:] != art[:-1]) | (root[1:] != root[:-1]))+1
    boundaries = np.r_[0, edges, len(ts)]
    mask = np.diff(boundaries) >= N
    yield int(mask.size), int(mask.sum())
    for index in np.flatnonzero(mask):
        a = int(boundaries[index])
        b = min(int(boundaries[index+1]), a+33)
        pub = int(table["pub"][a])
        rows = list(zip(*(table[k][a:b].tolist() for k in ("cid", "par", "reply", "dep", "ts")), strict=True))
        yield int(art[a]), int(root[a]), pub if pub != -1 else None, rows


def collect(db, paths, missing=None, disclosure=None):
    conflicts = {tag: [] for tag in SPLITS}
    windows = {tag: Counter(EMPTY_CLOCK) for tag in SPLITS}
    items = {tag: [] for tag in SPLITS}
    audit = Counter()
    rejects = {tag: Counter() for tag in SPLITS}
    for part in paths:
        seq = groups(db, part)
        count, long = next(seq)
        audit["all_keys"] += count
        audit["under_17"] += count-long
        for article, root, pub, rows in seq:
            row = sample(article, root, pub, rows, missing)
            if isinstance(row, str):
                audit[row] += 1
                if pub is not None:
                    for tag, (first, last) in SPLITS.items():
                        if first <= pub < last:
                            rejects[tag][row] += 1
                            if row == "visible_root_conflict":
                                conflicts[tag].append(rank_key(article, root))
            else:
                items[row[0]].append(row[1:])
                windows[row[0]].update(clock_exposure(pub, row[3]))
                audit["eligible"] += 1
    require(audit["all_keys"] == sum(audit.values())-audit["all_keys"], "入排计数不符")
    if disclosure is not None:
        for tag in SPLITS:
            ids = conflicts[tag]
            disclosure[tag] = dict(exposures=dict(windows[tag]), conflicts=len(ids),
                                   digest=hashlib.sha256(b"".join(sorted(ids))).hexdigest())
    return items, dict(audit), {k: dict(v) for k, v in rejects.items()}


def select(items, cap=CAP):
    arrays, meta, keys = {}, {}, set()
    for tag in SPLITS:
        full = items[tag]
        full.sort(key=lambda r: r[0])
        require(len(full) > 0 and len({r[0] for r in full}) == len(full), "样本为空或键重复")
        require(keys.isdisjoint(r[0] for r in full), "跨段重复根")
        keys.update(r[0] for r in full)
        used = full[:cap] if tag == "T" else full
        _, pub, ts, parent, y, weeks = zip(*used, strict=True)
        arrays[tag] = dict(pub=np.array(pub, dtype=np.int64), ts=np.array(ts, dtype=np.int64),
                           parent=np.array(parent, dtype=np.int16), y=np.array(y, dtype=np.uint8),
                           weeks=np.array(weeks, dtype=np.int16))
        meta[tag] = dict(eligible=len(full), n=len(used),
                         order=hashlib.sha256(b"".join(r[0] for r in used)).hexdigest())
    return arrays, meta
