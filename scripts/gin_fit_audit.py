"""04k 分阶段核对。04j 的确认轨迹、重载成绩和位图只能在两批均封存后读取。"""
import gin_dose_audit as earlier
import gin_recovery as recovery
from direct_export import read
from gin_dose import CONFIRM, panel
from gin_dose_data import SIZES, SPLIT
from gin_fit import LOCK, PLAN, PLAN_SHA, PREVIOUS, PRIOR, RECOVERY, check_initial, jobs
from gin_fit_budget import enough, estimate, previous
from gin_learn import read_row
from gin_mech_probe import unpack_bits
from gin_noise import require
from gin_noise_sources import lf
from gin_study import content_hash, validation_count

TOP = ("origin", "profile0", "profile1", "budget", "registration")


def validate_choice(chosen):
    require(chosen["doses"]["gin-a"] == 30 and chosen["doses"]["gin-s"] == 20
            and chosen["include_temp"] is True, "04j 未选中锁定对照，禁止改剂量")


def bind(old):
    """只查 04j 的清单、预检、划分和 901/902 筛选，不接触 911–918 的模型或分数。"""
    require(not (old/"failed").exists() and lf(PLAN) == PLAN_SHA, "旧训练异常或锁稿改变")
    seal = read(old/"seal.json")
    frozen = read(old/"frozen.json")
    proof = recovery.binding(old, RECOVERY)
    for record in (frozen, seal):
        require(record["commit"] == PREVIOUS == recovery.ORIGINAL
                and record["count"] == 58+record["holdout_count"] == 154
                and all(record[k] == v for k, v in proof.items())
                and record["files"]["incident.json"] == proof["incident"], "04j 续接凭据不符")
    require(len(frozen["files"]) == 257 and len(seal["files"]) == 450
            and all(seal["files"][name] == h for name, h in frozen["files"].items())
            and frozen["train_end_ns"] < frozen["frozen_ns"] < seal["done_ns"], "04j 未完整封存")
    for name in ("registration", "profile0", "profile1", "base", "panel", "budget", "frozen"):
        file = name+".json"
        require(lf(old/file) == seal["files"][file], "04j 登记指纹不符")
    reg = earlier.registration(old, PREVIOUS)
    screen = earlier.after_screen(old, PREVIOUS)
    require(screen == read(old/"panel.json"), "04j 筛选清单不符")
    validate_choice(screen["chosen"])
    cards = [read(old/f"profile{i}.json")["measured"] for i in (0, 1)]
    return dict(commit=PREVIOUS, **proof, seal=lf(old/"seal.json"), frozen=lf(old/"frozen.json"),
                registration=lf(old/"registration.json"), panel=lf(old/"panel.json"),
                versions=reg["versions"], data=reg["data"], done_ns=seal["done_ns"],
                previous=previous(cards))


def compare_data(data, old):
    require(data["seed"] == old["seed"] == SPLIT and data["evidence"] == old["evidence"] and
            set(data["splits"]) == set(old["splits"]) == set(SIZES), "数据划分或来源改变")
    for part, size in SIZES.items():
        actual, prior = data["splits"][part], old["splits"][part]
        require(actual["count"] == size and earlier.hex64(actual["file"])
                and all(actual[k] == prior[k] for k in ("count", "source", "nodes", "edges",
                                                      "indices", "input")), "与 04j 输入不一致")


def budget(root, commit):
    require(lf(PLAN) == PLAN_SHA, "04k 锁稿变化")
    gate = read(root/"origin.json")
    prior = gate["prior"]
    require(gate["commit"] == commit and gate["plan"] == PLAN_SHA and gate["lock"] == LOCK
            and prior["commit"] == PREVIOUS and prior["recovery_commit"] == RECOVERY
            and earlier.hex64(prior["incident"]) and prior["done_ns"] < gate["start_ns"]
            and enough(estimate(prior["previous"]), gate["start_ns"]), "预检起点或前次来源不符")
    observed = []
    for card in (0, 1):
        item = read(root/f"profile{card}.json")
        require(item["commit"] == commit and item["card"] == card, "预检卡号或版本变化")
        observed.append(item["measured"])
    return dict(commit=commit, origin=content_hash(gate), **estimate(prior["previous"], observed))


def registration(root, commit):
    b = budget(root, commit)
    origin = read(root/"origin.json")
    prior = origin["prior"]
    reg = read(root/"registration.json")
    require(b == read(root/"budget.json") and reg["commit"] == commit and reg["plan"] == PLAN_SHA
            and reg["plan_commit"] == LOCK and reg["versions"] == prior["versions"]
            and reg["budget"] == content_hash(b) and reg["start_ns"] > origin["start_ns"]
            and enough(b, reg["start_ns"]), "04k 时限或训练登记异常")
    compare_data(reg["data"], prior["data"])
    return reg


def valid_trajectory(root, job, commit, reg, streams):
    row = read_row(root, job, commit)
    digest = reg["initial"][str(job.seed)][job.recipe.tag]
    require(row["registration"] == content_hash(reg) and row["versions"] == reg["versions"]
            and row["inner_split"] == SPLIT and row["card"] == (job.seed-1) % 2
            and earlier.hex64(row["last_sha256"]) and earlier.hex64(row["weights_sha256"])
            and row["init"] == digest and len(row["windows"]) == 1
            and row["windows"][0][0] == row["card"] and row["windows"][0][1] >= reg["start_ns"]
            and len(row["shuffle"]) == row["epochs"], job.key+" 训练来源不符")
    for i, value in enumerate(row["shuffle"]):
        require(streams.setdefault((job.seed, i), value) == value, "编号的打乱顺序不符")
    return row


def freeze(root, commit):
    reg = registration(root, commit)
    require(reg["initial"] == check_initial(), "不能重建相同初值")
    group = jobs()
    require(len(set(j.key for j in group)) == len(group) == 48, "04k 矩阵变化")
    names = [s+".json" for s in TOP]
    for sub in ("training", "reload"):
        names.extend(earlier.directory(root, sub, group))
    streams, weights, last = {}, set(), 0
    for j in group:
        row = valid_trajectory(root, j, commit, reg, streams)
        probe = read(root/"reload"/(j.key+".json"))
        require(type(probe["train"]) is int and 0 <= probe["train"] <= SIZES["T"]
                and probe == dict(key=j.key, training=content_hash(row), weights=row["weights_sha256"],
                                  epoch=row["selected_epoch"], val=validation_count(row["val_score"]),
                                  train=probe["train"], card=row["card"]), "重载或 T 登记不符")
        weights.add(row["weights_sha256"])
        last = max(last, row["windows"][0][2])
    require(len(weights) == len(group), "新配置权重重合")
    return dict(commit=commit, files={n: lf(root/n) for n in names}, count=len(group),
                train_end_ns=last, previous_seal=read(root/"origin.json")["prior"]["seal"])


def verify_frozen(root, commit):
    frozen = read(root/"frozen.json")
    result = freeze(root, commit)
    require(frozen["frozen_ns"] > result["train_end_ns"]
            and frozen == dict(result, frozen_ns=frozen["frozen_ns"]), "04k 训练冻结不符")
    return frozen


def finish(root, commit):
    frozen = verify_frozen(root, commit)
    group = jobs()
    files = dict(frozen["files"])
    names = ["frozen.json"]
    for sub in ("opened", "holdout"):
        names.extend(earlier.directory(root, sub, group))
    files.update({name: lf(root/name) for name in names})
    last = [frozen["frozen_ns"]]*2
    for j in group:
        r = read_row(root, j, commit)
        opened = read(root/"opened"/(j.key+".json"))
        h = read(root/"holdout"/(j.key+".json"))
        card = r["card"]
        require(opened == dict(key=j.key, frozen=content_hash(frozen), training=content_hash(r),
                               weights=r["weights_sha256"], epoch=r["selected_epoch"],
                               card=card, start_ns=opened["start_ns"])
                and h == dict(**opened, correct=h["correct"], bitmap=h["bitmap"], done_ns=h["done_ns"])
                and last[card] < opened["start_ns"] < h["done_ns"] and type(h["correct"]) is int
                and int(unpack_bits(h["bitmap"]).sum()) == h["correct"], "H 登记、次序或位图不符")
        last[card] = h["done_ns"]
    return dict(commit=commit, files=files, count=48, done_ns=max(last),
                previous_seal=frozen["previous_seal"])


def compare_origins(root, old):
    """两批封存核准后核对初始权重和重叠轮次的打乱流。只读 JSON。"""
    first = read(root/"origin.json")
    require(first["prior"] == bind(old), "04j 绑定关系改变")
    reg = registration(root, first["commit"])
    streams = {}
    for j in jobs():
        valid_trajectory(root, j, first["commit"], reg, streams)
    groups = panel(read(old/"panel.json")["chosen"])
    for label in PRIOR.values():
        require(tuple(j.seed for j in groups[label]) == CONFIRM, "原分组顺序改变")
        for j in groups[label]:
            row = read_row(old, j, PREVIOUS)
            require(row["init"] == reg["initial"][str(j.seed)]["common"], "两批初值不符")
            for i, value in enumerate(row["shuffle"]):
                require(streams.setdefault((j.seed, i), value) == value, "两批打乱不符")
