"""05a R3，完全合成。正式源入口不允许替换签名。"""
from copy import deepcopy

import numpy as np
import pytest

import forum_archive as a
import forum_missing as m
import forum_tree as tr
import forum_verify_prefix as independent
from forum_features import scaler, tensors

START = m.WINDOWS[0] + 100


def chain(n=33):
    return [(i+1, i, int(i > 0), i, START+i) for i in range(n)]


def orphan(article=10, parent=17, sec=START+10, node=100):
    return (article, node, parent, 1, 0, sec)


def example(*rows, prefix=None):
    return tr.sample(10, 1, START, prefix or chain(), m.conflict_index(rows))


def test_only_visible_after_existing_rules():
    assert example(orphan(sec=START+16)) == "visible_root_conflict"
    assert example(orphan(parent=17)) == "visible_root_conflict"
    before = orphan()
    after = orphan(parent=18, node=200)
    later = orphan(sec=START+17, node=300)
    for both in ([before, after], [after, before], [before, later], [later, before]):
        assert example(*both) == "visible_root_conflict"
    bad = chain()
    bad[10] = (*bad[10][:3], 0, bad[10][-1])
    assert example(before, prefix=bad) == "wrong_depth"
    assert example(before, prefix=chain(16)) == "short"
    for only in (after, later, orphan(article=11), orphan(parent=1000), orphan(parent=34)):
        assert example(only) == example()
    # 父在同篇同根但尚未出现。只改未来记录，模型输入和标准化逐字节相同。
    x = [example(), example(after), example(later), example(after, prefix=chain(17))]
    assert x[0][-2] != x[-1][-2]
    archived = []
    for row in x:
        z = tensors(*(np.array([item]) for item in row[2:5]))
        archived.append({k: v.tobytes() for k, v in {**z, **scaler(z)}.items()})
    assert archived.count(archived[0]) == len(x)


def test_clock_boundaries_and_internal_only():
    for lo in m.WINDOWS:
        assert m.clock_exposure(lo-100, [lo-20, lo]) == dict(
            span=1, prefix=1, cutoff=1, other_input=0, label_end=0)
        assert m.clock_exposure(lo, [lo+19, lo+7200])["other_input"] == 1
        assert m.clock_exposure(lo+7200, [lo+7200, lo+7201]) == m.EMPTY_CLOCK
        assert m.clock_exposure(lo+1, [lo+8000, lo+8001]) == dict(m.EMPTY_CLOCK, other_input=1)
        assert m.clock_exposure(lo-90000, [lo-87000, lo-86400]) == dict(m.EMPTY_CLOCK, span=1, label_end=1)
        assert m.clock_exposure(lo-90000, [lo-87000, lo-8000]) == dict(m.EMPTY_CLOCK, span=1)


def test_signature_and_anomalies():
    def details(changed=None):
        return dict(n=79, articles=18, maximum=20, signature=m.SIGNATURE, known_uses_missing_as_par=0,
                    known_uses_missing_as_root=0, distinct_known_roots=18, complete_root_edges=m.EDGES,
                    classes=dict(B=19, C=3, X=1, A=56), chains=dict(B=57, C=14, X=8),
                    years_BCXA=m.YEARS, october_rows=1137) | (changed or {})
    m.check_missing(details())
    for key, value in [("n", 78), ("n", 80), ("signature", "0"*64), ("classes", {}),
                       ("known_uses_missing_as_root", 1), ("known_uses_missing_as_par", 1),
                       ("complete_root_edges", dict(m.EDGES, parent_later=1)), ("october_rows", 1138)]:
        with pytest.raises(ValueError):
            m.check_missing(details({key: value}))
    records = [orphan(), orphan(node=500)]
    assert m.identity(records) == m.identity(records[::-1])
    assert m.identity(records) != m.identity([orphan(), orphan(node=500, sec=START)])
    rows = [orphan()+(10, 1, 16, START+16), orphan(article=11, node=101)+(10, 1, 16, START+1),
            orphan(node=102, parent=1024)+(None,)*4, (10, 103, 100, 1, 1, START+18, 10, None, 0, START+10)]
    report = m.describe(rows)
    assert report["classes"] == dict(A=1, B=1, C=1, X=1) and report["chains"] == dict(B=2, C=1, X=1)
    for bad in (orphan(sec=START+9999)+(10, 1, 16, START+10002),
                orphan()+(10, 1, 16, START+3610), orphan()+(12, 1, 16, START+11)):
        with pytest.raises(ValueError):
            m.describe([bad])
    dates = [dict(month_key=f"{y}-{mm:02}", with_comments=10, later_than_day=6)
             for y in range(2018, 2023) for mm in range(1, 13)]
    shifts = [dict(label=label, reversed_edges=n, reversed_in_hour=n)
              for label, _, _ in a.timestamps() for n in [m.YEARS[label[:4]][0] if label in m.OCTOBER else 0]]
    ok = dict(rows=44900528, kept=44767857, root_flag_conflicts=0,
              missing_roots=details(), dates=dates, shifts=shifts)
    def check(obj):
        m.check_coverage(obj, (w[0] for w in a.timestamps()))
    check(ok)
    for group, field in (("shifts", "reversed_edges"), ("dates", "later_than_day"), ("dates", "with_comments")):
        invalid = deepcopy(ok)
        invalid[group][-2][field] = 1 if group == "shifts" else 0
        with pytest.raises(ValueError):
            check(invalid)


def test_filtered_in_both_paths_and_independent_conflict_reconstruction(tmp_path):
    pytest.importorskip("duckdb")
    folder = tmp_path/"archive"
    folder.mkdir()
    pub = tmp_path/"articles.tsv"
    com = tmp_path/"comments.tsv"
    pub.write_text("\t".join(a.ARTICLES)+"\n"+"".join(
        f"{k}\tA\tB\tC\tD\t{START}\n" for k in (10, 11)), encoding="utf8")
    with com.open("x", encoding="utf8") as f:
        print(*a.COMMENTS, sep="\t", file=f)
        for art, root in [(10, 1), (10, 200), (11, 500)]:
            for cid, p, rep, dep, t in chain():
                print(f"{root+cid-1:X}", "NA", rep, f"{root+p-1:X}" if p else "NA", dep, f"{root:X}",
                      t, art, 0, 0, sep="\t", file=f)
        # 本篇 20 条缺根。仅第一条命中第一棵。跨文章那条对第三棵无效。
        for i in range(20):
            parent = 17 if i == 0 else (500 if i == 1 else 6000+i)
            print(f"{1000+i:X}", "NA", 1, f"{parent:X}", 0, "NA", START+10, 10, 0, 0, sep="\t", file=f)
    with a.connect(folder) as db:
        coverage = a.audit(db, [str(pub)], [str(com)], folder)
        parts = [p for p in a.part_files(folder) if p.exists()]
        report = coverage["missing_roots"]
        assert report["classes"] == dict(B=1, X=1, C=18) and report["maximum"] == 20
        with pytest.raises(ValueError):
            m.read_missing(db, parts, dict(report, signature=""))
        index = m.read_missing(db, parts, report)
        book = {}
        kept, counts, rejects = tr.collect(db, parts, index, book)
        assert counts["all_keys"] == 3 and counts["eligible"] == 2 and counts["visible_root_conflict"] == 1
        assert rejects["T"]["visible_root_conflict"] == 1
        assert {r[0] for r in kept["T"]} == {tr.rank_key(10, 200), tr.rank_key(11, 500)}
        selected = independent.locate(db, parts, {tr.rank_key(11, 500)})
        memo = dict(missing_and_clock=book, exclusions=rejects)
        result = independent.recheck(db, a.READ, [str(pub)], [str(com)], selected, memo, report)
        assert result["conflicts"] == dict(T=1, V=0, H=0)
        book["T"]["digest"] = "tampered"
        with pytest.raises(ValueError, match="冲突集合"):
            independent.recheck(db, a.READ, [str(pub)], [str(com)], selected, memo, report)
