"""04i · 绑定 04e 至 04h 的封存记录，不读取数据或权重。"""
from pathlib import Path

from direct_export import read
from gin_learn import read_row
from gin_mech_repeat import ORIGINALS, PRIOR_CODE
from gin_mechanism import Case
from gin_noise import require
from gin_noise_sources import F, evidence as plus_evidence, folders_for, lf, matrix as plus_matrix
from gin_study import content_hash

LOCK = "9d7bf7a2004dfd030fd4b4e3c98a1312490910f0"
PLAN = Path("tasks/04i-codex-gin-spatial.md")
DISCUSSION = Path("tasks/04i-gin-spatial-discussion.md")
PLAN_SHA = "b05aeea5955b643b71f3265b9c0821fd0a0552cfd7a51bd7a86c7b2f59b3778a"
R2 = "b95ca2efaf5271144239cd82555fd17e443aa6ab1387f862519eb509ad305e92"
ORDER16 = "ac6be0a46983de925979cc5d5929e8fd63950e26293223a6d863798f0db93614"
REPORT = Path("results/gin-spatial")
STANDARD = ("a", "reverse", "common", "s", "ad10", "grid")


def matrix():
    return ([Case("gin", arm, seed) for arm in STANDARD for seed in range(801, 807)]
            + plus_matrix())


def evidence():
    require(lf(PLAN) == PLAN_SHA and lf(DISCUSSION) == R2, "04i 执行稿或讨论稿不符")
    # 04h 已逐件核对 04f、04g 的登记、旧任务书、封存指纹、强档记录和原数据凭据。
    base = plus_evidence()
    sources = base["sources"]
    entry, records = read(F/"registration.json"), read(F/"seal.json")["files"]
    for case in matrix():
        key = case.key
        if case.family == "gin":
            root, job = folders_for(case)
            proof = records[key]
            ref = F/"probes"/(key+".json")
            require(proof.get("status", "verified") == "verified" and lf(ref) == proof["probe"],
                    "标准档原体检未通过或已变")
            old = read(ref)
            commit = entry["anchor_commit" if case.old else "commit"]
            row = read_row(root, job, commit)
            require(old["key"] == key and old["training_key"] == job.key
                    and old["commit"] == (PRIOR_CODE if key in ORIGINALS else entry["commit"])
                    and (key not in ORIGINALS or proof["probe"] == ORIGINALS[key])
                    and old["training_commit"] == commit
                    and old["training_sha256"] == proof["training"] == content_hash(row)
                    and old["weights_sha256"] == row["weights_sha256"]
                    and old["selected_epoch"] == row["selected_epoch"]
                    and row["batch_size"] == 128 and row["epochs"] == len(row["history"])
                    and row["epochs_limit"] == case.config().epochs, "标准档来源或选轮不符")
            sources[key] = dict(arm=case.variant, seed=case.seed, steps=case.steps,
                                training_key=job.key, training_commit=commit, probe=proof["probe"],
                                training=proof["training"], config=row["config_sha256"],
                                selected=row["selected_epoch"], weights=row["weights_sha256"],
                                probe_commit=old["commit"], last=old["last_sha256"])
        sources[key].update(family=case.family, batch=case.config().batch_size)
    require(len(sources) == len({s["weights"] for s in sources.values()}) == 61, "旧权重不齐")
    return dict(base, plan=PLAN_SHA, plan_commit=LOCK, discussion=R2, order16=ORDER16)
