"""单项隔离时的进度与交接核对。不解析训练、体检或复测的 JSON。"""
from collections import Counter
import hashlib
import os
from pathlib import Path
import subprocess

from gin_mechanism import cases
from gin_study import content_hash
from gnn2snn.teachers.state import sha256

RUN = "5b1bd46bd3f497c6e7081a92571782687949e506"
POLICY = "a49c19acd3b78dd1156111b53c2a082d1329143e"
PLAN = Path("tasks/04f-quarantine.md")
INCIDENT = Path("tasks/04f-isolation.md")
INCIDENT_LOCK = "4cdbc01f511e0025befbc245558b1de6c1ef0355"
GRID_PLAN = Path("tasks/04f-grid-receipt.md")
GRID_LOCK = "322002120fb818f36edbd8c5a1b2050832f91c99"
FAILED = "gin-spost-s801-T8"
REASON = "固定复测条件不满足，禁止追加或替换"
PRESERVED = {
    "training": "b4251282c015275cd9e519eb317fd3b6ce09570e0b20378078bc3c219b274db7",
    "probes": "4ce383472f1505ce94127d1dd4c57013d828191a261e54eb2ca6eb6016e455d1",
    "begun": "241e2dc3b11beba769433fbb602bb379b4bbf0044318b5f5ba9a5634c15340f7",
    "replays": "d61b6092437a21f3ece38c19c3d0023e398862746beb6b660ceb5ba5092360ca",
    "last": "b3439abeb5078b9b7170819317e1a7b32a74275cc5297babb3da2da2f405fce6",
    "best": "783462a4c804985cda44cd8923aeda115ca493dfb813a4f52ad144518e6a40cd",
}
FAILURE_LOGS = {
    "batch.log": "a02b3a4de5e768a684f9e99afe1a6f0f2ba6fe1e5031bd4c8cebde2326e44080",
    "exit": "4355a46b19d348dc2f57c046f8ef63d4538ebb936000f3c9ee954a27460dd865",
    "snn-0.log": "674cede55388f8277d9cee320bf00ad9b096a4bd6e401d63b1e383cf9fcb5eb6",
}
SCRIPTS = {
    "g4f_grid0": "a9ca7c390ebccf20fe1adc4cd422d8f94f063609229c688c4d6bdeeadba52b1b",
    "g4f_main0": "629e1afcf5099f8b12e8d33a08114ae043aa584f88b4008e29279ad17deb1106",
    "g4f_main1": "75eb8908e8d808d9f1a3cffe3b54080523010d8f9cb8afc0efb31c49f38fd4d5",
    "g4f_tail0": "a0a2ddeb3a2ae3448545811c949b05553332687e985c2dc674c259494d7aef23",
    "g4f_second0": "eae3b92d701af7faa9e23cd35c758aa8831292b412f9cd6ae520da12a6883fdf",
}
# 在原队列到达前锁定。原队列只允许核对已完成项，不可重训或重评。
EARLY = {
    "training/plus-grid-s802-T0.json": "448a3453dbdc0e16d85d78f824d58928640d8649749236de8a72b029e2852f32",
    "probes/plus-grid-s802-T0.json": "a7238fa8fbf94ae531e37ffdfdc078c51ebbbc29bd619bc5c6bd6e19abca75e3",
    "training/plus-grid-s803-T0.json": "58d37a82a5d319d5a431089e084e75ac2192db79d9058a8aa202dec80689b0b0",
    "probes/plus-grid-s803-T0.json": "d7948c0f33d3927edbf795566313ee95971ff5c453d5d7dc22564b938e3bf87a",
    "training/plus-grid-s804-T0.json": "8d3d2ad2dbb0f079513e1baa1e9e1b09726eb778ad19f5b3fdc4cdd290746d77",
    "probes/plus-grid-s804-T0.json": "29ca6562dbc3d43a39711746a9a0aa8cbed2d7b9480ebb1ffbb76ffd3e6b7c80",
    "training/plus-grid-s805-T0.json": "28bf2883aa92218e9842ddfcf84acb016400f3be9485b4ba8ebf2febaa1e034d",
    "probes/plus-grid-s805-T0.json": "f9b0a97f251cd0ae61e1d820e3afdd918dc01cf9780199082963a1d2254092e6",
}
GRID = [f"plus-grid-s{i}-T0" for i in range(802, 806)]
EXIT = {"g4f_main0": 1, "g4f_main1": 0, "g4f_grid0": 0, "g4f_tail0": 0}
SECOND = "g4f_second0"


def text_sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def policy():
    return dict(addendum=POLICY, plan=text_sha(PLAN), incident_commit=INCIDENT_LOCK,
                incident=text_sha(INCIDENT), grid_commit=GRID_LOCK, grid=text_sha(GRID_PLAN))


def verify_source(head):
    for lock, path in ((POLICY, PLAN), (INCIDENT_LOCK, INCIDENT), (GRID_LOCK, GRID_PLAN)):
        subprocess.run(["git", "merge-base", "--is-ancestor", lock, head], check=True)
        subprocess.run(["git", "diff", "--quiet", "--exit-code", lock, "--", str(path)], check=True)


def regular(path):
    # 同时拒绝父目录被换成软链接（离线的 --root 可以是相对路径）。
    if not path.is_file() or path.resolve(strict=True) != Path(os.path.abspath(path)):
        raise ValueError(f"文件缺失或有链接：{path.name}")
    return path


def exact(path, expected):
    if sha256(regular(path)) != expected:
        raise ValueError(f"已锁定原件发生变化：{path.name}")


def evidence(root, *, models):
    for name, digest in PRESERVED.items():
        if name in ("best", "last"):
            if not models:
                continue
            path = root / "models" / FAILED / (name + ".pt")
        else:
            path = root / name / (FAILED + ".json")
        exact(path, digest)
    for path, digest in EARLY.items():
        exact(root / path, digest)
    for key in GRID:
        for folder in ("begun", "replays"):
            if list((root / folder).glob(key + ".*")):
                raise ValueError("提前处理的四项不应出现复测")


def lanes():
    # 按原调度重建每个进程的命令行次序，含原队列里的四个尾项。
    jobs = [c for c in cases() if not c.old]

    def order(family, names):
        return [c.key for name in names.split() for c in jobs
                if c.family == family and c.variant == name]

    def spread(keys, count):
        return [keys[i::count] for i in range(count)]

    def logs(name, groups):
        return {f"{name}-{i}.log": group for i, group in enumerate(groups)}

    a = order("gin", "ad10 acap apost ascale common scale clip grid dead ainit atemp")
    s = order("gin", "sd10 rate spost reverse stemp")
    ps = order("plus", "head snodrop rate gate twice high")
    pa = order("plus", "anodrop scale clip grid")
    return {
        "g4f_main0": {**logs("ann", spread(a, 4)), "snn-0.log": s[:13]},
        "g4f_tail0": {"spost-0.log": s[13:18], "tail-0.log": s[18:]},
        "g4f_main1": logs("plus", spread(ps, 6) + spread(pa, 2)),
        "g4f_grid0": logs("grid", [[key] for key in GRID]),
        SECOND: {**logs("doses", spread(order("gin", "ad05 ad20"), 4)),
                 **logs("recipe", spread(order("gin", "sstrong"), 6)
                        + spread(order("gin", "astrong"), 2))},
    }


def required(*, secondary):
    keys = sorted(c.key for c in cases() if not c.old and (secondary or c.stage == "mechanism"))
    if len(keys) != (170 if secondary else 146) or FAILED not in keys:
        raise ValueError("原矩阵与交接条件不符")
    return keys


def receipt(*, secondary):
    keys = required(secondary=secondary)
    exits = {**EXIT, **({SECOND: 0} if secondary else {})}
    return dict(required=len(keys), keys=content_hash(keys), passed=len(keys)-1, exits=exits,
                scripts={tag: SCRIPTS[tag] for tag in exits}, log_hashes=FAILURE_LOGS,
                isolated={FAILED: PRESERVED}, early=EARLY, policy=policy())


def lane_events(path, queue, name):
    lines = regular(path).read_text(encoding="utf8").splitlines()
    expected = []
    for key in queue:
        if key in GRID and name == "g4f_main1":
            expected.append("complete, skipped " + key)
        else:
            expected.extend(["start " + key + " after 0 epochs", "complete " + key])
        if key != FAILED:
            expected.append("verified " + key)
    actual = []
    for line in lines:
        if line.startswith("complete "):
            words = line.split()
            if (len(words) != 4 or words[-1] != "epochs" or not words[2].isdigit()
                    or int(words[2]) < 1):
                raise ValueError("训练完成记录格式错误")
            actual.append("complete " + words[1])
        elif line.startswith(("start ", "verified ", "complete, ")):
            actual.append(line)
    if actual != expected:
        raise ValueError(f"训练、跳过或核验标记与计划不符：{name}/{path.name}")
    if FAILED in queue:
        if (queue[-1] != FAILED or not lines or lines[-1] != "ValueError: " + REASON
                or "Traceback (most recent call last):" not in lines):
            raise ValueError("首次失败现场不符")
    elif any(x.startswith("Traceback ") for x in lines):
        raise ValueError("后续存在其他失败")
    return [k for k in queue if k != FAILED]


def progress(root, *, secondary):
    """交接不读分数。二级在另一张卡时，主队列的进度凭据与二级解耦。"""
    logs = root / "logs"
    proof = receipt(secondary=secondary)
    waves = lanes()
    if any(p.name not in waves for p in logs.glob("g4f_*")):
        raise ValueError("非预期的 04f 队列")
    if any("verified " + FAILED in regular(p).read_text(encoding="utf8").splitlines()
           for p in logs.glob("g4f_*/*.log")):
        raise ValueError("隔离项不得出现核验成功标记")
    evidence(root, models=True)
    for name, digest in FAILURE_LOGS.items():
        exact(logs / "g4f_main0" / name, digest)
    for i in range(4):
        if regular(logs / "g4f_grid0" / f"grid-{i}.status").read_text().strip() != "0":
            raise ValueError("提前处理的进程退出异常")
    groups = {
        "g4f_main0": ["ann failures=0", "snn failures=1"],
        "g4f_main1": ["plus failures=0"],
        "g4f_grid0": ["grid failures=0", "grid failures=0"],
        "g4f_tail0": ["spost failures=0", "tail failures=0"],
        SECOND: ["doses failures=0", "recipe failures=0"],
    }
    done = []
    for name, code in proof["exits"].items():
        folder = logs / name
        exact(folder / "batch.sh", SCRIPTS[name])
        if regular(folder / "exit").read_text().strip() != str(code):
            raise ValueError("队列退出码不符")
        events = regular(folder / "batch.log").read_text(encoding="utf8").splitlines()
        if ([l[5:] for l in events if l.startswith("done ")] != groups[name]
                or any(l.startswith("verified ") for l in events)):
            raise ValueError("进程等待结果与预期不一致")
        if {p.name for p in folder.glob("*.log")} != set(waves[name]) | {"batch.log"}:
            raise ValueError("队列日志清单不一致")
        for file, queue in waves[name].items():
            done += lane_events(folder / file, queue, name)
    keys = required(secondary=secondary)
    if Counter(done) != Counter(set(keys) - {FAILED}) + Counter(GRID):
        raise ValueError("核验索引不完整或多余")
    for key in keys:
        for folder in ("training", "probes"):
            regular(root / folder / (key + ".json"))
    return proof
