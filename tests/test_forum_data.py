"""05a 使用本地合成数据，绝不读取归档评论。"""
import hashlib

import numpy as np
import pytest

import forum_archive as a
from forum_features import SHAPE, TIME_WIDTH, features, tensors, scaler
from forum_tree import DAY, SPLITS, collect, rank_key, sample, select, tie_key, utc

TS = utc("2019-01-17")


def tree(n=33, start=TS):
    return [(i+1, i if i else 0, int(i > 0), i, start+i) for i in range(n)]


def reply(rows, i, **values):
    keys = "id par rep dep ts".split()
    return rows[:i]+[tuple(values.get(k, x) for k, x in zip(keys, rows[i], strict=True))]+rows[i+1:]


def cases(n=33):
    return sample(30, 1, TS, tree(n))


def test_cutoff_inclusive_end_and_right_censoring():
    assert cases(16) == "short"
    assert cases(17)[-2] == 0 and cases(32)[-2] == 0 and cases(33)[-2] == 1
    assert sample(30, 1, TS, reply(tree(), 17, ts=TS+16)) == "tie_at_cut"
    assert sample(30, 1, TS, reply(tree(), 32, ts=TS+16+DAY))[-2] == 1
    assert sample(30, 1, TS, reply(tree(), 32, ts=TS+16+DAY+1))[-2] == 0
    for tag, (begin, end) in SPLITS.items():
        assert sample(30, 1, begin, tree(start=begin))[0] == tag
        assert sample(30, 1, begin-1, tree(start=begin)) == "outside_article_date"
        assert sample(30, 1, begin, tree(start=end-16-DAY)) == "incomplete_day"
        assert sample(30, 1, begin, tree(start=end-17-DAY))[0] == tag
        assert sample(30, 1, end, tree(start=end)) == "outside_article_date"
    assert sample(30, 1, TS+1, tree()) == "before_publication"
    assert sample(30, 1, None, tree()) == "missing_article"


def test_topological_tie_and_faults():
    q = reply(tree(), 5, ts=TS+6)
    shuffled = q.copy()
    shuffled[5:7] = q[5:7][::-1]
    assert sample(30, 1, TS, q) == sample(30, 1, TS, shuffled)
    for p in (0, 6, 7, 400):
        assert sample(30, 1, TS, reply(tree(), 5, par=p)) == "invalid_parent"
    assert sample(30, 1, TS, reply(q, 5, par=7)) == "invalid_parent"
    assert sample(30, 1, TS, reply(q, 3, dep=1)) == "wrong_depth"
    assert sample(30, 2, TS, tree()) == "missing_or_late_root"
    assert tie_key(45) != rank_key(30, 45)
    u = reply(q, 6, par=5, dep=5)
    u = reply(u, 7, par=7, dep=6)
    for j in range(8, 17):
        u = reply(u, j, dep=j-1)
    assert sample(30, 1, TS, u)[4][7] == (5 if tie_key(7) < tie_key(6) else 6)


def test_future_change_affects_only_label():
    a0, b0 = cases(17), sample(30, 1, TS, reply(tree(), 31, par=3000))
    assert a0[:5] == b0[:5] and a0[-1] == b0[-1] and a0[-2] != b0[-2]
    pair = [tensors(*(np.array([x]) for x in record[2:5])) for record in (a0, b0)]
    for key in pair[0]:
        assert pair[0][key].tobytes() == pair[1][key].tobytes()
    assert sample(30, 1, TS, tree()+[(77, 2, 1, 2, utc("2022-06-01"))]) == cases(33)


def test_fixed_size_and_time_only():
    p = np.array([[0]*17, [0]+list(range(16))])
    ts = np.tile(np.arange(17), (2, 1))
    node, x = features(np.zeros(2), ts, p)
    assert node.shape == (2, 17, 15) and x.shape == (2, 293)
    assert np.array_equal(x[0, :TIME_WIDTH], x[1, :TIME_WIDTH])
    assert not np.array_equal(x[0, TIME_WIDTH:], x[1, TIME_WIDTH:])
    s = dict(zip(SHAPE, x[:, -len(SHAPE):].T, strict=True))
    np.testing.assert_allclose(s["mean_pair_distance"], [256/136, 6])
    np.testing.assert_array_equal(s["latest4_same_branch_pairs"], [0, 6])
    np.testing.assert_array_equal(s["biggest_branch"], [1, 16])
    np.testing.assert_array_equal(s["latest4_branches"], [4, 1])
    np.testing.assert_array_equal(s["leaves"], [16, 1])
    with pytest.raises(ValueError):
        features(np.zeros(2), ts, p+1)


def test_sampling_and_scaler_are_label_independent():
    def draft(flip):
        groups = {}
        for i, (name, (start, _)) in enumerate(SPLITS.items()):
            groups[name] = [sample(101*i+k+1, 1, start, tree(17 if (k%2)^flip else 33, start+k))[1:]
                            for k in reversed(range(12))]
        return select(groups, cap=7)
    a1, m1 = draft(False)
    a2, m2 = draft(True)
    assert m1 == m2 and [x["n"] for x in m1.values()] == [7, 12, 12]
    assert (a1["T"]["y"] != a2["T"]["y"]).all()
    s = a1["T"]
    x = tensors(s["pub"], s["ts"], s["parent"])
    assert np.isfinite(scaler(x)["full_sd"]).all()
    assert np.isclose(scaler(x)["degree_log"][0], (np.log(2)*2+np.log(3)*15)/17)
    assert np.array_equal(scaler(x)["node_mu"], x["node"].astype("float64").mean(axis=(0, 1)))
    with pytest.raises(ValueError, match="跨段"):
        select({k: [cases(17)[1:]] for k in SPLITS})


def test_joint_monthly_archive(tmp_path):
    pytest.importorskip("duckdb")
    pub = utc("2019-01-31")+86384
    art = tmp_path/"article.tsv"
    art.write_text("\t".join(a.ARTICLES)+f"\n901\tA\tB\tC\tX\t{pub}\n", encoding="utf8")
    paths = []
    for name, rows in [("m1", tree(17, pub)), ("m2", tree(33, pub)[16:])]:
        path = tmp_path/(name+".tsv")
        with path.open("w", encoding="utf8", newline="\n") as out:
            print("\t".join(a.COMMENTS), file=out)
            for cid, p, rep, dep, ts in rows:
                par = f"{p:016x}" if p else "NA"
                print(f"{cid:016x}", name, rep, par, dep, f"{1:016x}", ts, 901, 9, 3, sep="\t", file=out)
        paths.append(str(path))
    with a.connect(tmp_path) as db:
        result = a.audit(db, [str(art)], paths, tmp_path)
        assert result["duplicates"] == 1 and result["kept"] == 33
        assert result["replies_in_later_or_earlier_month"] == 17
        data, audit, _ = collect(db, [p for p in a.part_files(tmp_path) if p.exists()])
        assert audit["eligible"] == 1 and data["T"][0][-2] == 1


def test_origin_and_guard(tmp_path):
    data = b"v1"
    f = tmp_path/"a"
    f.write_bytes(data)
    identity = dict(size=len(data), md5=hashlib.md5(data).hexdigest())
    assert a.source.inspect(f, identity)["sha256"] == hashlib.sha256(data).hexdigest()
    f.write_bytes(b"v2")
    with pytest.raises(ValueError):
        a.source.inspect(f, identity)
    assert not a.source.NAME.fullmatch("../articles_file_22.tsv")
    assert not a.source.NAME.fullmatch("comments_file_13_22.tsv")
    assert a.source.NAME.fullmatch("comments_file_12_22.tsv")
    assert not a.source.NAME.fullmatch("comments_file_01_13.tsv")


def test_independent_graph_and_features():
    from forum_verify_prefix import alternate, prefix
    generator = np.random.default_rng(12345)
    for _ in range(60):
        p = [0]+[int(generator.integers(i)) for i in range(1, 33)]
        t = TS+np.cumsum(generator.integers(0, 55, 33))
        t[17:] += 1
        events = {(int(t[i]), i+1, (p[i]+1 if i else 0)) for i in range(33)}
        stamps, edges, label = prefix(1, events)
        depths = [0]
        for i in p[1:]:
            depths.append(depths[i]+1)
        rec = sample(888, 1, TS, sorted([(cid, par, int(cid != 1), depths[cid-1], sec)
                                          for sec, cid, par in events], key=lambda z: z[4]))
        assert (stamps, edges, label) == rec[3:6]
        slow = alternate(TS, stamps, edges)
        fast = features(np.array([TS]), np.array([stamps]), np.array([edges]))
        for hand, actual in zip(slow, fast, strict=True):
            np.testing.assert_allclose(hand, actual[0], rtol=1.e-6, atol=1.e-7)


def test_three_splits_never_pack_evaluation_labels_in_inputs(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    import forum_prepare as prep
    import forum_verify_prefix as verify
    folder = tmp_path/"coverage-synthetic"
    folder.mkdir()
    dest = tmp_path/"prefix-synthetic"
    pubs = ["\t".join(a.ARTICLES)]
    replies = ["\t".join(a.COMMENTS)]
    for i, (start, _) in enumerate(SPLITS.values()):
        for k in range(256 if i == 0 else 88):
            stamp = start+100+1000*k
            art = 2000+512*i+k
            root = art*100
            pubs.append(f"{art}\tT\tB\tC\tD\t{stamp}")
            for j in range(35 if k%2 else 19):
                p = f"{root+j-1:016x}" if j else "NA"
                replies.append(f"{root+j:016x}\tNA\t{int(j>0)}\t{p}\t{j}\t{root:X}\t{stamp+j}\t0{art}\t0\t0")
    src = []
    for name, items in (("articles", pubs), ("comments", replies)):
        path = tmp_path/(name+".tsv")
        path.write_text("\n".join(items)+"\n", encoding="utf8")
        src.append([str(path)])
    a.save(tmp_path/"inventory.json", {})
    with a.connect(folder) as db:
        report = a.audit(db, *src, folder)
        report.update(plan=a.LOCK, inventory=a.sha(tmp_path/"inventory.json"))
        a.save(folder/"coverage.json", report)
    summary = prep.build(tmp_path, folder, dest, a.part_files(folder), "synthetic")
    assert summary["counts"]["eligible"] == 432
    assert summary["primary"] == "accuracy"
    assert set(a.read(dest/"train-source.json")["files"]) == {"T.npz", "V.npz", "stats.npz"}
    with np.load(dest/"H-input.npz", allow_pickle=False) as z:
        assert set(z.files) == {"node", "full", "parent"}
    with np.load(dest/"H-local.npz", allow_pickle=False) as z:
        assert z["y"].sum() == 44 and len(z["y"]) == 88
    monkeypatch.setattr(verify, "inputs", lambda p: src)
    assert verify.verify(tmp_path, folder, dest)["n"] == 256
    with pytest.raises(FileExistsError):
        prep.build(tmp_path, folder, dest, a.part_files(folder), "synthetic")


def test_reject_conflicting_fields(tmp_path):
    pytest.importorskip("duckdb")
    article = tmp_path/"a.tsv"
    comment = tmp_path/"c.tsv"
    article.write_text("\t".join(a.ARTICLES)+"\n17\tx\ty\tz\tq\t100\n", encoding="utf8")
    comment.write_text("\t".join(a.COMMENTS)+"\n"+
                       "".join(f"0000000000000001\tNA\t0\tNA\t0\t0000000000000001\t{x}\t17\t0\t0\n"
                               for x in (101, 102)), encoding="utf8")
    with a.connect(tmp_path) as db, pytest.raises(ValueError, match="键冲突"):
        a.audit(db, [str(article)], [str(comment)], tmp_path)


@pytest.mark.parametrize("art,stamp,other", [
    ("NA", 100, "17"), ("-2", 100, "17"), ("17", -1, "17"), ("17", 0, "17"),
    ("17", 100, "NA"), ("17", 100, "-5"), ("17", 100, "-32"), ("17", 100, "0")
])
def test_article_guard_even_when_key_repeats(tmp_path, art, stamp, other):
    pytest.importorskip("duckdb")
    pub, msg = tmp_path/"p.tsv", tmp_path/"m.tsv"
    pub.write_text("\t".join(a.ARTICLES)+f"\n{art}\tt\tb\tc\td\t{stamp}\n", encoding="utf8")
    msg.write_text("\t".join(a.COMMENTS)+"\n"+
                   "".join(f"AB\tNA\t0\tNA\t0\tab\t101\t{k}\t0\t0\n" for k in ("17", other)),
                   encoding="utf8")
    with a.connect(tmp_path) as db, pytest.raises(ValueError, match="文章|分区"):
        a.audit(db, [str(pub)], [str(msg)], tmp_path)


def test_empty_part_does_not_add_a_group(tmp_path):
    pytest.importorskip("duckdb")
    from forum_tree import groups
    part = tmp_path/"empty.parquet"
    with a.connect(tmp_path) as db:
        db.execute(f"""copy (select 1 a,1 root,1 pub,1 cid,0 par,0 reply,0 dep,2 ts where false)
                       to {a.quote(part)} (format parquet)""")
        assert list(groups(db, part)) == [(0, 0)]
