"""首次检查在第一个分区报错。只数异常及关联结构，不定义样本或标签。"""
import collections
import hashlib
import json
from pathlib import Path
import os

import duckdb

p = Path(os.environ["FPUB"])/"coverage-01"/"buckets"
summary, patterns = collections.Counter(), collections.Counter()
broken = {}
with duckdb.connect(":memory:", config={"memory_limit": "4GB", "threads": "4",
                                         "temp_directory": os.environ["TMPDIR"]}) as db:
    for i in range(32):
        db.read_parquet(str(p/f"bucket={i}/*.parquet"), hive_partitioning=False).create_view("c", replace=True)
        db.execute("create or replace temp table q as select distinct a,cid,par,root,reply,dep,ts from c")
        s = db.execute("""select count(*) as kept, count(distinct cid) as distinct_in_bucket,
               count(*) filter(where (cid>0 and a>0 and ts>0 and dep>=0 and reply in (0,1)
                     and (par is null or par>0) and (root is null or root>0)) is not true) as bad_fields,
               count(*) filter(where root is null) as missing_root_rows, count(distinct a)
                     filter(where root is null) as missing_root_articles,
               count(*) filter(where root is null and (reply<>1 or par is null)) as missing_nonreply
               from q""")
        summary.update(dict(zip([a[0] for a in s.description],s.fetchone(),strict=True)))
        summary['raw']+=db.execute("select count(*) from c").fetchone()[0]
        rows=db.execute("""with m as (select * from q where root is null)
           select m.a,m.cid,m.par,m.reply,m.dep,m.ts,c.root,c.ts,c.dep,c.par from m left join q c
           on c.a=m.a and c.cid=m.par""").fetchall()
        for a,k,par,r,d,t,z,tp,dp,pp in rows:
            assert k not in broken
            broken[k]=(a,k,par,r,d,t)
            if tp is None:
                link="no_parent"
            elif z is None:
                link="parent_missing_root"
            elif tp > t:
                link="parent_in_future"
            else:
                link="known_parent_at_prefix"
            patterns[f"{link}:depth_zero={d==0},matches_declared_depth={dp is not None and d==dp+1}"]+=1
        for field in ("par","root"):
            summary["known_uses_missing_as_"+field] += db.execute(f"""
              select count(*) from q a inner join q b on a.{field}=b.cid and a.a=b.a
              where a.root is not null and b.root is null""").fetchone()[0]
        summary["known_claims_bad_chain_head"]+=db.execute("""with h as
           (select distinct c.a,c.root from q c join q m on m.a=c.a and m.par=c.cid
            where m.root is null and c.root is not null)
           select count(*) from h""").fetchone()[0]
reasons=collections.Counter()
for k in broken:
    visited=set()
    while k in broken and k not in visited:
        visited.add(k)
        k=broken[k][2]
    reasons["cycle" if k in visited else "reaches_nonmissing_or_unavailable"]+=1
signature=hashlib.sha256(json.dumps(sorted(broken.values()),separators=(",",":")).encode("ascii")).hexdigest()
print(json.dumps(dict(counts=dict(summary), patterns=dict(patterns), chains=dict(reasons), signature=signature),
                 sort_keys=True, indent=2))
