"""04h · 唯一的 25 个旧权重来源及其封存体检。此模块不访问图或模型文件。"""
import hashlib
from pathlib import Path

from direct_export import read
from gin_fair import EVIDENCE, INPUT_SHA
from gin_learn import read_row
from gin_mechanism import Case
from gin_noise import require
from gin_study import content_hash
from gin_transfer import Transfer

LOCK = "f2af10c5284918ec191947b3c40840724a8c71b6"
PLAN = Path("tasks/04h-codex-gin-noise.md")
PLAN_SHA = "965b16e4fc6c2891acfee4917225364ef28a129366a350bda214b81b59344460"
REPORT = Path("results/gin-noise")
NODES = 60233
SEEDS = range(801, 806)
ARMS = ("a", "anorm", "scale", "s", "snorm")
F = Path("results/gin-mechanism")
G = Path("results/gin-transfer")
E = Path("results/gin-verify/fair")
# 字节指纹均按 Git 中的 LF。训练记录在 04f、04g 清单中按规范化内容绑定。
ARCHIVE = {
    F: ("70cf79c4320a7da1d71c8e9dba065d3b83ce136324631ddedb4153c946e6e33f",
        "2448fc5da968f349f9f7fb15b091de1b11b0a519c40b3b3e33a3cd0a04ad84b0",
        "tasks/04f-codex-gin-mechanism.md"),
    G: ("2e43da9ea583fd0107d9e5e628ec1a56e941ae84a68301eab05b55ff6aa6d78b",
        "aeaf9d0b9aaacc3ccda665234cd3ce65ffc308c04cfe746e41eb79752cdaa7ec",
        "tasks/04g-codex-gin-transfer.md"),
}


def lf(path):
    require(not path.is_symlink() and path.is_file(), f"归档文件缺失或为链接 {path}")
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def matrix():
    return [Transfer(v[0], seed) if v.endswith("norm") else Case("plus", v, seed)
            for v in ARMS for seed in SEEDS]


def folders_for(case):
    return (E if case.old else G if isinstance(case, Transfer) else F,
            case.base if case.old else case)


def source_table():
    require(lf(PLAN) == PLAN_SHA and lf(EVIDENCE) == INPUT_SHA, "任务书或原输入凭据已变")
    books = {}
    for root, (seal, registration, task) in ARCHIVE.items():
        plan, files = root / "registration.json", root / "seal.json"
        require(lf(files) == seal and lf(plan) == registration, "旧登记或清单已变")
        entry, frozen = read(plan), read(files)
        require(lf(Path(task)) == entry["plan"] and content_hash(entry) == frozen["registration"],
                "原方案或旧登记未绑定")
        books[root] = (entry, frozen["files"])

    sources = {}
    for case in matrix():
        train_root, job = folders_for(case)
        root = G if train_root == G else F
        entry, records = books[root]
        key = case.key
        reference = root / "probes" / f"{key}.json"
        proof = records[key]
        require(proof.get("status", "verified") == "verified" and lf(reference) == proof["probe"],
                "体检未通过或摘要不一致")
        old = read(reference)
        commit = entry["anchor_commit" if case.old else "commit"]
        row = read_row(train_root, job, commit)
        require(old["key"] == key and old["training_key"] == job.key
                and old["commit"] == entry["commit"] and old["training_commit"] == commit
                and old["training_sha256"] == proof["training"] == content_hash(row)
                and old["weights_sha256"] == row["weights_sha256"]
                and old["selected_epoch"] == row["selected_epoch"]
                and row["batch_size"] == 16 and row["epochs"] == 200, "训练或选轮不一致")
        sources[key] = dict(arm=case.variant, seed=case.seed, steps=case.steps,
                            training_key=job.key, training_commit=commit, probe=proof["probe"],
                            training=proof["training"], config=row["config_sha256"],
                            selected=row["selected_epoch"], weights=row["weights_sha256"],
                            last=old["last_sha256"])
    require(len(sources) == len({e["weights"] for e in sources.values()}) == 25, "权重不齐")
    return sources


def evidence():
    doc = read(EVIDENCE)
    fingerprint, = {r["file"] for r in doc["splits"] if r["split"] == "train"}
    return dict(plan=PLAN_SHA, plan_commit=LOCK, input_sha=INPUT_SHA, train_file=fingerprint,
                versions=doc["versions"], sources=source_table())
