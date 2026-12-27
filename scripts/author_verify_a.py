"""A 表的独立复算。只用 Python 标准库与不含单图信息的公开计数。"""
from hashlib import sha256
from math import isclose, isqrt, lcm
import json
import os
from pathlib import Path
from statistics import fmean, pstdev, stdev
import sys


def require(test, reason):
    if not test:
        raise ValueError(reason)


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def nearest(a, b, square=False):
    """四舍六入五成双，平方根的边界用整数平方比较。"""
    if square:
        lower = isqrt(a//b)
        d = 4*a-b*(2*lower+1)**2
    else:
        lower = a//b
        d = 2*a-b*(2*lower+1)
    return lower+int(d > 0 or (d == 0 and lower % 2))


def verify(data, result):
    require(set(data) == set(result) == {"rb", "r5"}, "库")
    checks = {}
    for key, n, target, target_sd in (("rb", 2000, 924, 25), ("r5", 4999, 575, 15)):
        item = data[key]
        q = result[key]
        ds = item["fold_sizes"]
        rows = item["fold_hits_by_cell"]
        require(len(rows) == len(q["cells"]) == 4 and len(ds) == 10 and
                min(ds) > 0 and sum(ds) == n and
                q["paper_tenths"] == [target, target_sd], "范围")
        den = lcm(*ds)
        peaks = []
        for cell, (traces, r) in enumerate(zip(rows, q["cells"], strict=True)):
            require(len(traces) == 10 and all(len(t) == 350 for t in traces), "曲线")
            numer = [0]*350
            for j in range(10):
                for t in range(350):
                    value = traces[j][t]
                    require(type(value) is int and 0 <= value <= ds[j], "正确数")
                    numer[t] += value*(den//ds[j])
            maximum = max(numer)
            best = numer.index(maximum)
            right = [t[best] for t in traces]
            acc = [100*k/size for k, size in zip(right, ds, strict=True)]
            scaled = [k*(den//size) for k, size in zip(right, ds, strict=True)]
            norm = sum((10*v-maximum)**2 for v in scaled)
            require(r["n"] == ds and r["hits"] == right and r["epoch"] == best+1
                    and r["tied_epochs"] == numer.count(maximum)
                    and (r["cell"], r["batch"], r["dropout"]) ==
                    (cell, 32 if cell < 2 else 128, (cell % 2)*.5), "共同轮或格号")
            for x, y in [(r["mean"], fmean(acc)), (r["sd_population"], pstdev(acc)),
                         (r["sd_sample"], stdev(acc)), (r["mean_delta"], fmean(acc)-target/10),
                         *zip(r["folds"], acc, strict=True)]:
                require(isclose(x, y, rel_tol=0., abs_tol=1.e-11), "准确率或离散度")
            tenths = [nearest(100*maximum, den), nearest(10000*norm, 10*den*den, True),
                      nearest(10000*norm, 9*den*den, True)]
            require(r["rounded_tenths"] == tenths and
                    r["close"] == (abs(100*maximum-target*den) <= 10*den) and
                    r["mean_matches"] == (tenths[0] == target) and
                    r["sd_population_matches"] == (tenths[1] == target_sd) and
                    r["sd_sample_matches"] == (tenths[2] == target_sd) and
                    r["population_matches"] == (tenths[:2] == [target, target_sd]) and
                    r["sample_matches"] == (tenths[::2] == [target, target_sd]), "印刷与差值")
            peaks.append(maximum)
        tied = [j for j, v in enumerate(peaks) if v == max(peaks)]
        require(q["selected"] == tied[0] and q["ties"] == tied, "格间并列")
        checks[key] = dict(cells=4, folds=10, epochs=350, selected=tied[0],
                           selected_epoch=q["cells"][tied[0]]["epoch"])
    return checks


def main():
    path = Path(sys.argv[1])
    require(sys.platform == "linux" and path.is_absolute() and path.is_dir()
            and os.environ["CUDA_VISIBLE_DEVICES"] == "", "服务器 CPU")
    a = path/"replication.json"
    b = path/"replication-counts.json"
    require(hash_file(a) == sys.argv[2], "复现摘要")
    summary = json.loads(a.read_bytes())
    require(hash_file(b) == summary["counts"], "曲线计数摘要")
    counts = json.loads(b.read_bytes())
    require(counts["program"] == summary["program"] and
            summary["exposure"] == "validation" and summary["opened_curves"] == 80 and
            summary["total_steps"] == 1400000, "来源")
    result = verify(counts["data"], summary["results"])
    self_hash = hash_file(Path(__file__))
    doc = dict(checker=self_hash, checked=result, replication=sys.argv[2],
               counts=summary["counts"], verified=True)
    out = path/"check-replication.json"
    with out.open("xb") as fp:
        fp.write((json.dumps(doc, separators=(",", ":"), sort_keys=True)+"\n").encode())
    print(hash_file(out))


if __name__ == "__main__":
    main()
