"""05a 只读覆盖报告。只描述时间漂移，不决策或重新入样。"""
from pathlib import Path
import json
import sys

m = json.loads(Path(sys.argv[1]).read_bytes())
info = json.loads(Path(sys.argv[2]).read_bytes())
unknown = next(x for x in info["totals"] if x["reason"] == "missing_article")
assert unknown["n"] == m["missing_article"]
dates = m["dates"]


def summarize(begin, end):
    rows = [d for d in dates if begin <= d["month_key"] <= end]
    fractions = [(x["with_comments"]/x["articles"], x["month_key"]) for x in rows]
    seen = sum(x["with_comments"] for x in rows)
    total = sum(x["articles"] for x in rows)
    return dict(first=begin, last=end, articles=total, with_comments=seen, fraction=seen/total,
                lowest=min(fractions), highest=max(fractions))


print(json.dumps(dict(periods=[summarize(a, b) for a, b in (
    ("2018-01", "2019-11"), ("2019-12", "2019-12"), ("2020-01", "2022-02"),
    ("2021-03", "2021-11"), ("2022-03", "2022-11"), ("2022-12", "2022-12"))],
    unavailable_articles_comment_fraction=m["missing_article"]/m["kept"],
    before_article_fraction=m["before_article"]/m["kept"],
    per_unmatched=m["missing_article"]/unknown["articles"],
    per_matched_with_comments=(m["kept"]-m["missing_article"])/sum(d["with_comments"] for d in dates)
), indent=2, sort_keys=True))
