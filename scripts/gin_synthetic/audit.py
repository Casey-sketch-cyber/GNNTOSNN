"""05d 的文件级验收。输入为图与隔离的标签、配对表，禁止从生成参数读取答案。"""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from random import Random

from .verify import check_limit, hand_example, require, verify_pair


def load_rows(path, digest, expected):
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1, "path")
    payload = path.read_bytes()
    require(digest == sha256(payload).hexdigest(), "file hash")
    rows = [json.loads(line) for line in payload.splitlines()]
    require(len(rows) == expected, "row count")
    return rows


def read_part(directory, manifest, task, split, n, seed):
    stem = f"{task}_{split}"
    graphs, labels, pairs = [
        load_rows(directory / name, manifest[name], size)
        for name, size in ((stem+".graphs.jsonl", 2*n), (stem+".labels.jsonl", 2*n),
                           (stem+".pairs.jsonl", n))
    ]
    require(all(type(y) is int and y in (0, 1) for y in labels), "non-binary label")
    require(all(type(p) is list and len(p) == 2 and all(type(i) is int for i in p)
                for p in pairs), "pair table")
    # 从排列重建应该出现的标签与配对位置，排除拼接有序标签或相邻配对泄漏。
    source = list(range(2*n))
    Random(f"{seed}|order|{task}|{split}").shuffle(source)
    position = [0] * len(source)
    for i, j in enumerate(source):
        position[j] = i
    require(labels == [1 - j % 2 for j in source], "row order")
    expected_pairs = sorted(sorted(position[i:i+2]) for i in range(0, 2*n, 2))
    require(pairs == expected_pairs, "pair positions")
    for i, j in pairs:
        yield (graphs[i], graphs[j]) if labels[i] == 1 else (graphs[j], graphs[i])


def audit(directory, manifest, splits, seed):
    expected = {f"{task}_{split}" for task in ["M", "R", "B2", "B3"] for split in splits}
    expected.add("regular_boundary")
    files = {stem + "." + kind + ".jsonl" for stem in expected
             for kind in ["graphs", "labels", "pairs"]}
    require(files == set(manifest) == {p.name for p in directory.iterdir()}, "file list")
    used_groups, used_rings = set(), set()
    result = {}
    for split, (n, sizes) in splits.items():
        rings = {}
        result[split] = {}
        for task in ("M", "R", "B2", "B3"):
            counts, wl = Counter(), Counter()
            by_size = defaultdict(Counter)
            residual = Fraction(0)
            lo, hi = 501, 0
            for pos, neg in read_part(directory, manifest, task, split, n, seed):
                key, layout, variant, diff, first = verify_pair(task, pos, neg, sizes)
                if task in ("M", "R"):
                    require(key not in used_groups, "reused capacity template")
                    used_groups.add(key)
                elif task == "B2":
                    require(key not in used_rings, "reused ring template")
                    used_rings.add(key)
                    rings[key] = layout
                else:
                    require(key in rings and rings.pop(key) == layout, "B2/B3 mismatch")
                residual += diff
                counts[variant] += 1
                by_size[variant][str(len(key))] += 1
                wl[str(first)] += 1
                lo, hi = min(lo, len(pos["x"])), max(hi, len(pos["x"]))
            k = 8 if task in ("M", "R") else 2
            require(counts == Counter({str(i): n//k for i in range(k)}), "stratum balance")
            require(residual == 0, "third moments")
            result[split][task] = dict(pairs=n, graphs_per_class=n, min_nodes=lo, max_nodes=hi,
                                       first_wl_round=dict(wl), groups_by_variant=dict(by_size),
                                       cubic_difference=0)
        require(not rings, "missing B3 templates")
    boundary = [check_limit(a, b) for a, b in
                read_part(directory, manifest, "regular", "boundary", 12, seed)]
    require(sorted(boundary) == list(range(3, 15)), "control coverage")
    return dict(partitions=result, unique_capacity_templates=len(used_groups),
                unique_ring_templates=len(used_rings), hand_example=hand_example(),
                regular_pairs_tied=len(boundary))
