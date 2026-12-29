"""统一排名各阶段的版本链、文件白名单与一次性读入。"""
import os
from pathlib import Path

from threadpoolctl import threadpool_info

from countgin.base import FOLDS, ROOT, check, digest, load_json, need
from countgin.isolation import log_opens, metadata, names, open_inputs
from .gate import DATA, admit, environment, git, root

SPLIT_VERSION = "dd9f6f73360f290a1169e281f15daee82659979e"
SPLIT_SHA = "83d22192e3cedbdbddacb273b43fc46f12487d3220dae54ecd2a6cac48380dd2"


def worker_device(gpu):
    need(os.environ["CUDA_VISIBLE_DEVICES"] == ("" if gpu is None else str(gpu)), "卡号")
    need(all(t["num_threads"] == 1 for t in threadpool_info()), "CPU 应单线程")
    if gpu is None:
        return None
    from .gate import configure
    return configure()


def home():
    p = root()
    need(p.parent.name == "rank", "B 独立目录")
    return p


def partition():
    info = load_json(home()/"reports/partition.json", SPLIT_SHA)
    need(info["commit"] == SPLIT_VERSION and set(info["datasets"]) == set(DATA),
         "切分版本")
    return info


def secure(roles):
    p = home()/"organize"
    prior = partition()["datasets"]
    found = {}
    for k in DATA:
        for f in FOLDS:
            for role in roles:
                need(role in "HY", "非法角色")
                name = f"{role}{f}.npz"
                state = metadata(p/k/name)
                need(state[-1] == 0 and state == prior[k]["sealed"][name], "封存变化")
                found[f"{k}/{name}"] = state
    return found


def closed_again(role, before):
    need(role in ("H", "Y") and len(before) == 20, "应独立重封每一角色")
    now = {}
    for name, original in before.items():
        state = metadata(home()/"organize"/name)
        need(Path(name).name[0] == role and state[-1] == original[-1] == 0
             and state[0] == original[0] and state[2] == original[2], "重封权限或数据变化")
        now[name] = state
    return now


def frozen_log(folder, unit):
    path = folder/(unit+".json")
    sha = digest(path)
    log = (folder/(unit+".log")).read_text().strip().splitlines()
    need([line for line in log if line.startswith("sealed ")] == [f"sealed {unit} {sha}"]
         and metadata(path)[-1] == 0o400, "子进程摘要或权限不符")
    claim = load_json(folder/(unit+".claim"))
    need(claim["worker"] == unit, "认领不符")
    return load_json(path, sha), sha


def previous(stage, version):
    name = f"tasks/05c-{stage}-approved.json"
    parent = git("rev-parse", version+"^")
    need(git("merge-base", version, "HEAD") == version and
         git("diff", "--name-only", parent, version) == name and
         not git("diff", "--name-only", version, "HEAD", "--", name),
         "前置准入来源")
    record = load_json(ROOT/name)
    need(record["version"] == parent and record["stage"] == stage, "前置版本")
    return record


def kernel_path():
    return check(home()/"organize/kernel05b.so", partition()["kernel"])


def inputs(which, key, fold):
    """每个 worker 只注册一次。npz 显式限制在本阶段本折。"""
    need(key in DATA and fold in FOLDS, "折号")
    return read_role(home(), partition()["datasets"][key], DATA[key][1], which, key, fold)


def read_role(base, source, total, which, key, fold):
    whitelist = {p: source["files"][Path(p).name] for p in names(key, fold, which)}
    opened = log_opens(base, set(whitelist))
    raw = open_inputs(base, key, fold, which, whitelist)
    count = source["split"]["fold_n"]
    expected = {"H": count[fold], "Y": count[fold], "V": count[(fold+1) % 10]}
    expected["T"] = total-expected["V"]-expected["H"]
    for role, x in raw.items():
        need(("y" in x) == (role != "H") and
             len(x["y" if role == "Y" else "n"]) == expected[role], "外折或标签")
        if role == "Y":
            need(set(x) == {"y", "group", "h_sha"} and
                 x["h_sha"].tobytes().hex() == source["files"][f"H{fold}.npz"], "配对")
        if role in "TV":
            need(len(x["y"]) == expected[role], "类别长度")
    need(opened == set(whitelist), "访问明细")
    return raw, whitelist, opened


def frozen(stage):
    version, auth = admit(stage)
    parent = auth["lock"]
    git("merge-base", "--is-ancestor", SPLIT_VERSION, parent)
    git("merge-base", "--is-ancestor", parent, version)
    need(not git("diff", "--name-only", parent, version, "--",
                 "scripts/authorgin", "tasks/05c-race.md", "tasks/05c-fit-checks.md",
                 "tasks/05c-fit.md", "tasks/05c-score.md"),
         "锁定后执行代码变化")
    need(auth["partition"] == SPLIT_SHA, "数据版本")
    need(os.environ.get("MKL_CBWR") == "COMPATIBLE" and
         (home()/"source/upstream/dataset.zip").stat().st_mode & 0o777 == 0, "运行隔离")
    return version, auth


def parent_env():
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "调度者应隐藏显卡")
    env = environment(True)
    need(env == partition()["environment"], "执行环境改变")
    return env
