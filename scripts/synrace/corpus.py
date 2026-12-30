"""05d → 05e。准备、解封和评分专用；训练和推断子进程不得导入。"""
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
from random import Random

from gin_synthetic.verify import verify_pair
from .common import (DATA_SHA, TASKS, SPLITS, check, digest, encode, fetch, label,
                     labelset, private, read, record, write)


@contextmanager
def transient(path):
    """仅对不可读的单个原件暂时开放。读完原始字节先复原，再做任何解析。"""
    private(path, 0)
    try:
        path.chmod(0o400)
        data = read(path)
    finally:
        path.chmod(0)
        private(path, 0)
    yield data


def inventory(source):
    doc = fetch(source / "report.json", DATA_SHA)
    check(doc["stage"] == "build" and doc["trained_models"] == 0 and
          doc["total_main_graphs"] == 14336 and len(doc["files"]) == 51, "05d receipt")
    folder = source / "protected"
    check(folder == folder.resolve() and set(p.name for p in folder.iterdir()) ==
          set(doc["files"]), "05d manifest")
    for name in doc["files"]:
        show = name.split(".")[0].split("_")[1] in ("train", "validation")
        private(folder / name, 0o400 if show and ".pairs." not in name else 0)
    return doc


def rows(raw, n, wanted):
    check(digest(raw) == wanted, "05d hash")
    lines = raw.splitlines()
    check(len(lines) == n, "05d length")
    return [json.loads(x) for x in lines]


def source_rows(source, doc, phase, t, part, kind):
    allowed = {"prepare": part in ("train", "validation") and
               kind in ("graphs", "labels", "pairs"),
               "blind": part in SPLITS and kind == "graphs",
               "score": part in SPLITS and kind in ("labels", "pairs")}
    check(t in TASKS and allowed.get(phase), "phase access denied")
    name = f"{t}_{part}.{kind}.jsonl"
    path = source / "protected" / name
    size = doc["splits"][part][0] * (1 if kind == "pairs" else 2)
    expected = doc["files"][name]
    if phase == "prepare" and kind != "pairs":
        return rows(read(path), size, expected)
    with transient(path) as raw:
        return rows(raw, size, expected)


def strata(task, graphs, labels, pairs, sizes):
    """只用于抽样及最终匿名分层评分，不把模板或正负配对写入训练包。"""
    check(len(graphs) == len(labels) == 2*len(pairs) and
          sorted(v for pair in pairs for v in pair) == list(range(len(graphs))),
          "pair cover")
    result = defaultdict(list)
    keys = set()
    for i, j in pairs:
        check({labels[i], labels[j]} == {0, 1}, "unbalanced pair")
        pos, neg = (i, j) if labels[i] else (j, i)
        key, _, variant, _, _ = verify_pair(task, graphs[pos], graphs[neg], sizes)
        check(key not in keys, "duplicate template")
        keys.add(key)
        result[variant].append((key, pos, neg))
    k = 8 if task in ("M", "R") else 2
    check(set(result) == {str(i) for i in range(k)} and
          all(len(v)*k == len(pairs) for v in result.values()), "stratum")
    return result


def subsample(task, part, blocks):
    family = "B" if task in ("B2", "B3") else task
    n = 64 if part == "train" else 16
    sets = [[] for _ in range(9)]
    for variant in sorted(blocks):
        a = sorted(blocks[variant])
        Random(f"5501|draw|{family}|{part}|{variant}").shuffle(a)
        m = n // len(blocks)
        check(len(a) == 16*m, "sampling fraction")
        for b in range(8):
            sets[b].extend(a[b*m:(b+1)*m])
        sets[8].extend(a)
    check(len({k for group in sets[:8] for k, _, _ in group}) == 8*n, "intersect")
    return sets


def prepare(source, work):
    doc = inventory(source)
    out = work / "sets"
    out.mkdir(mode=0o700)
    match = {}
    receipt = {}
    for t in TASKS:
        for part, count in (("train", 64), ("validation", 16)):
            graphs, labels, pairs = (source_rows(source, doc, "prepare", t, part, k)
                                    for k in ("graphs", "labels", "pairs"))
            blocks = strata(t, graphs, labels, pairs, doc["splits"][part][1])
            for b, selected in enumerate(subsample(t, part, blocks)):
                tag = label(t, b)
                dest = out / tag
                dest.mkdir(exist_ok=True, mode=0o700)
                fingerprint = digest(encode(sorted(key for key, _, _ in selected)))
                if t == "B2":
                    match[b, part] = fingerprint
                if t == "B3":
                    check(match.pop((b, part)) == fingerprint, "B siblings")
                ix = [j for _, u, v in selected for j in (u, v)]
                Random(f"5501|permute|{t}|{part}|{b}").shuffle(ix)
                batch = [[graphs[i], labels[i]] for i in ix]
                check(len(batch) == 2*count*(16 if b == 8 else 1), "pack size")
                labelset(batch)
                h = record(dest / (part+".json"), batch)
                receipt.setdefault(tag, {})[part] = dict(rows=len(ix), sha=h,
                                                         templates=fingerprint)
    check(not match, "B coverage")
    inventory(source)
    return dict(sets=receipt, source=DATA_SHA, seed=5501, held_opened=False)


def blind_inputs(source, work):
    doc = inventory(source)
    out = work / "blind"
    out.mkdir(mode=0o700)
    receipt = {}
    for t in TASKS:
        folder = out / t
        folder.mkdir(mode=0o700)
        receipt[t] = {}
        for part in SPLITS:
            graphs = source_rows(source, doc, "blind", t, part, "graphs")
            check(all(set(g) == {"x", "edges"} for g in graphs), "blind schema")
            data = b"".join((json.dumps(g, separators=(",", ":")) + "\n").encode()
                            for g in graphs)
            check(digest(data) == doc["files"][f"{t}_{part}.graphs.jsonl"], "blind copy")
            receipt[t][part] = write(folder / (part+".jsonl"), data)
    inventory(source)
    return receipt


def truth(source, work, doc, task, part):
    """预测已全部封存后，读取当时的盲图副本及一次性真值。"""
    check(task in TASKS and part in SPLITS, "score scope")
    with transient(work / "blind" / task / (part+".jsonl")) as raw:
        graphs = rows(raw, 512, doc["files"][f"{task}_{part}.graphs.jsonl"])
    labels, pairs = (source_rows(source, doc, "score", task, part, k)
                     for k in ("labels", "pairs"))
    group = strata(task, graphs, labels, pairs, doc["splits"][part][1])
    order = [(v, i, j) for v in sorted(group) for _, i, j in sorted(group[v])]
    check(Counter(v for v, _, _ in order) ==
          Counter({v: 256//len(group) for v in group}), "score strata")
    return order
