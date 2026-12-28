"""05c 新建两套合成图库，比较不断线与按实际位置暂停再恢复的结果。"""
from copy import deepcopy
from functools import partial
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import author_exercise as demo
import author_pause_check as prior
import author_resume as ctrl
import author_verify_b as independent
from authorgin import access, fitting, gate, race
from countgin import schedule
from countgin.base import canonical, digest, load_json, need, record, stamp


def boot():
    home, sha = demo.guard()
    version, _ = prior.checked()
    need(sha == prior.TRAINER and Path(__file__).resolve() == prior.HERE/"scripts/author_resume_test.py"
         and Path(ctrl.__file__).resolve() == prior.HERE/"scripts/author_resume.py", "测试程序位置")
    if len(sys.argv) == 2:
        need(sys.argv[1] == version, "合成检出")
        folder = Path(tempfile.mkdtemp(dir=home/"tmp", prefix="exercise-resume-"))
        os.environ["RESUME_TEST_PATH"] = str(folder)
        os.environ["RESUME_TEST_VERSION"] = version
    else:
        folder = Path(os.environ["RESUME_TEST_PATH"])
        need(version == os.environ["RESUME_TEST_VERSION"] and
             folder.parent == home/"tmp" and folder.resolve() == folder and
             folder.name.startswith("exercise-resume-"), "合成子进程范围")
    tempfile.tempdir = os.environ["TMPDIR"] = str(folder)
    work = folder/"rank/gnntosnn-05c"

    def deny(event, args):
        if event in ("open", "os.chmod") and isinstance(args[0], (str, bytes, os.PathLike)):
            target = Path(os.fsdecode(args[0])).resolve()
            if target.is_relative_to(home):
                allowed = (folder, home/"source/upstream", home/"tools", home/"cache")
                receipt = home/"reports"/f"resume-test-{version[:10]}.json"
                need(any(target.is_relative_to(q) for q in allowed) or target == receipt,
                     "演练不得读真实运行目录或其他演练")

    sys.addaudithook(deny)
    return home, work, sha, version


def simulate(p, sha, run, unit):
    """仅替换停止信号路径。让原 trial 真正在第 n+1 次开始处退出。"""
    n = prior.PREFIX[unit]
    attempted = 0
    trigger = p/("stop-"+unit)

    def cut(cls, key, cfg, seed, source, dest, version, stop, short=None):
        nonlocal attempted
        if attempted == n:
            record(trigger, {"only_synthetic": True})
        attempted += 1
        return ctrl.ORIGINAL(cls, key, cfg, seed, source, dest, version, trigger, short)

    with patch.object(fitting, "trial", cut):
        demo.invoke(p, "fit", sha, str(run), unit)
    raise AssertionError("模拟停机未触发")


def cpu_worker(p, sha, run, unit):
    need(Path(run) == p/"fit" and unit in ctrl.remaining(), "演练单元")
    ticket_hash = os.environ["RESUME_TICKET"]
    trainer, _ = demo.stand_in(p, "fit")
    ticket = load_json(p/ctrl.TRACK/"start.json", ticket_hash)
    original_worker = race.worker

    def restored(location, u):
        need((location, u) == (run, unit), "调度来源")
        with (patch.object(race, "worker", original_worker), patch.object(prior, "TRAINER", trainer),
              patch.object(ctrl, "SHORT", 2)):
            ctrl.run_unit(p, u, ticket, ticket_hash)

    with patch.object(race, "worker", restored):
        demo.invoke(p, "fit", sha, run, unit)


def interrupted(p):
    """仅移动本次生成的玩具基线。原服务器真实 fit 不在本测试路径内。"""
    run = p/"fit"
    baseline = p/"unbroken"
    ctrl.swap_name(run, baseline)
    ctrl.swap_name(p/"reports/fitted.json", p/"reports/baseline.json")
    run.mkdir(mode=0o700)
    ctrl.replicate(baseline/"started.json", run/"started.json")
    for u in prior.COMPLETE:
        for f in prior.unit_files(u):
            ctrl.replicate(baseline/f, run/f)
    for u in prior.PREFIX:
        with (run/(u+".log")).open("xb") as log:
            code = subprocess.call([sys.executable, "-B", "-m", "author_resume_test",
                                    "interrupt", u], stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL)
        need(code == 1 and (p/("stop-"+u)).is_file(), "未在指定试验触发停止")
    signal = record(run/"STOP", dict(only_synthetic=True))
    record(p/"interrupted.end", dict(interrupted=8))
    return signal


def challenge(p, cls, observed, signal, start):
    """只破坏为反例另外复制的合成材料。"""
    rejected = []
    run = p/"fit"
    place = p/"adverse"
    place.mkdir()

    def reject(name, attempt):
        try:
            attempt()
        except (ValueError, KeyError, FileNotFoundError, FileExistsError):
            rejected.append(name)
        else:
            raise AssertionError("反例未被拒绝 "+name)

    tree = prior.inventory(run)
    for name in ("missing-stop", "extra-json", "different-start"):
        wrong = deepcopy(tree)
        if name == "missing-stop":
            wrong.pop("STOP")
        elif name == "extra-json":
            wrong["extra.json"] = [0o400, "invented", 5]
        else:
            wrong["started.json"][1] = "0"*64
        reject(name, partial(prior.layout, wrong, prior.FIRST, signal))
    reject("different-interruption", partial(prior.stopped, [
        "Traceback (most recent call last):", "need(not stop.exists()", "ValueError: other"], 0))
    with patch.object(prior, "ROOT", prior.HERE):
        reject("wrong-import", prior.origins)
    src, dst = place/"source", place/"exists"
    src.mkdir()
    dst.mkdir()
    reject("target-exists", partial(ctrl.swap_name, src, dst))
    need(src.is_dir() and dst.is_dir(), "错误覆盖")
    part = access.partition()
    for field in ("H", "Y"):
        wrong = deepcopy(part)
        wrong["datasets"]["rb"]["sealed"][field+"0.npz"][1] += 1
        with patch.object(access, "partition", lambda obj=wrong: obj):
            reject("changed-"+field, partial(access.secure, "HY"))
    for kind in ("hardlink", "symlink"):
        links = place/kind
        links.mkdir()
        a = links/"a"
        record(a, {})
        if kind == "hardlink":
            os.link(a, links/"b")
        else:
            (links/"b").symlink_to(a)
        reject(kind, partial(prior.inventory, links))
    unit = "rb-0-pna"
    count = prior.PREFIX[unit]
    fold = part["datasets"]["rb"]["split"]["fold_n"]
    nt, nv = sum(fold)-fold[0]-fold[1], fold[1]
    rows = prior.prefix(cls, run/unit, unit, nt, nv, count)
    for tag in ("orphan-weight", "orphan-json", "skipped", "permission", "weight",
                "state", "draws", "init", "avg", "cell", "seed", "missing-diagnostic",
                "screen-diagnostic", "extra-trial"):
        temp = place/tag
        ctrl.replicate(run/unit, temp)
        idx = 8 if tag in ("cell", "seed", "missing-diagnostic") else 1
        path = temp/rows[idx]["file"]
        note = path.with_name(path.name+".json")
        row = deepcopy(rows[idx])
        if tag == "permission":
            path.chmod(0o600)
        elif tag == "extra-trial":
            ctrl.replicate(note, temp/"extra.json")
        elif tag in ("orphan-weight", "orphan-json", "skipped"):
            if tag != "orphan-json":
                note.rename(place/(tag+"-missing-note"))
            if tag != "orphan-weight":
                path.rename(place/(tag+"-missing-pt"))
        else:
            if tag in ("cell", "seed", "avg"):
                row[tag] += 1
            elif tag == "screen-diagnostic":
                row.update(train_hits=1, train_loss=0.)
            elif tag == "missing-diagnostic":
                row.pop("train_loss")
            else:
                row["weights" if tag == "weight" else tag] = "1"*64
            note.rename(place/(tag+"-original"))
            record(note, row)
            note.chmod(0o400)
        reject(tag, partial(prior.prefix, cls, temp, unit, nt, nv, count))
    with patch.object(prior, "TRAINER", "1"*40):
        reject("wrong-version", partial(prior.prefix, cls, run/unit, unit, nt, nv, count))
    with patch.dict(prior.PREFIX, {"rb-1-pna": 9, "rb-0-pna": 6}):
        reject("swapped-counts", partial(prior.snapshot, run, cls, part, prior.FIRST,
                                         signal, p/"interrupted.end"))
    need(prior.fingerprint(prior.inventory(run)) == observed["tree"] and
         access.secure("HY") == start["sealed"], "反例影响正例")
    return rejected


def same(x):
    if isinstance(x, dict):
        return {k: same(v) for k, v in x.items() if k not in ("seconds", "closed")}
    if isinstance(x, list):
        return [same(v) for v in x]
    return x


def equivalent(p):
    base, run = p/"unbroken", p/"fit"
    for u in race.order():
        a, _ = access.frozen_log(base, u)
        b, _ = access.frozen_log(run, u)
        need(canonical(same(a)) == canonical(same(b)), "单元与完整基线不一致 "+u)
    before = load_json(p/"reports/baseline.json")
    after = load_json(p/"reports/fitted.json")
    for field in ("datasets", "diagnostics", "fits", "extra", "recipes"):
        need(same(before[field]) == same(after[field]), "总表与基线不一致")
    need(0 < after["extra"] < 20, "未同时覆盖同格复用与不同格复训")
    return after["fits"], after["extra"]


def recover(p, version, first, signal):
    home = access.home()
    need(home == p and p.parents[2] == gate.root()/"tmp", "只在合成目录恢复")
    cls, _ = gate.official()
    start = load_json(p/"fit/started.json", first)
    ctrl.all_inputs(p)
    proof = prior.snapshot(p/"fit", cls, access.partition(), first, signal, p/"interrupted.end")
    rejected = challenge(p, cls, proof, signal, start)
    ticket = ctrl.new_ticket(version, {"check": "test-only", "test": "test-only"},
                             proof, ["synthetic-cpu"], ["synthetic-cpu"])
    token = ctrl.prepare(p, proof, ticket)
    os.environ["RESUME_TICKET"] = token
    # 正式运行中的设备分配和并发限制由原调度器控制。此处仅用一个 CPU 队列。
    cpu = {u: (*r[:3], None) for u, r in ctrl.remaining().items()}
    with patch.object(schedule, "CPU_LANES", 1):
        schedule.schedule("resume", p/"fit", "author_resume_test", p/"fit", cpu)
    ctrl.finalize(p, start, ticket, token, proof)
    fits, extra = equivalent(p)
    record(p/"resume-results.json", dict(negative=rejected, fits=fits, different=extra))


def full(home, p, sha, version):
    p.mkdir(mode=0o700, parents=True)
    started = stamp()
    env = gate.environment(True)
    token = demo.initialize(p, sha, env)
    os.environ["EXERCISE_SHA"] = token
    manifest = load_json(p/"synthetic.json", token)
    need(manifest["only_synthetic"] is True and manifest["commit"] == sha, "新造演练")
    spec = {k: manifest[k] for k in ("lock", "partition")}
    trainer = demo.add_marker(p, "fit", spec)
    demo.invoke(p, "fit", sha)
    first = digest(p/"fit/started.json")
    signal = interrupted(p)
    with (patch.object(prior, "TRAINER", trainer), patch.object(prior, "LOCK", spec["lock"]),
          patch.object(prior, "FIRST", first), patch.object(race, "main",
          partial(recover, p, version, first, signal))):
        demo.invoke(p, "fit", sha)
    report = load_json(p/"resume-results.json")
    spec.update(trainer=trainer, fitted=digest(p/"reports/fitted.json"))
    for stage in ("predict", "score"):
        revision = demo.add_marker(p, stage, spec)
        demo.invoke(p, stage, sha)
        if stage == "predict":
            spec.update(predictor=revision, predicted=digest(p/"reports/predicted.json"))
    with patch.object(sys, "argv", ["author_verify_b", "synthetic", p.parents[1].name]):
        independent.main()
    for name in ("check-fitted", "check-scored"):
        check = load_json(p/"reports"/(name+".json"))
        need(check["synthetic"] is True and check["verified"] is True and
             check["fitted"] == spec["fitted"], "独立复算")
    need(len(report["negative"]) >= 24 and
         all(len(list((p/q).glob("*.claim"))) == n for q, n in
             (("unbroken", 160), ("fit", 160), ("blind", 40), ("score", 20))), "测试覆盖")
    result = dict(controller=version, trainer=sha, program=digest(ctrl.__file__),
                  check=digest(prior.__file__), synthetic=True, verified=True,
                  started=started, ended=stamp(), full=160, resumed=132, interrupted=8,
                  prefix=sum(prior.PREFIX.values()), complete=len(prior.COMPLETE),
                  predicted=40, scored=20, independent=True, **report)
    name = "resume-test-"+version[:10]+".json"
    print(name, record(home/"reports"/name, result), flush=True)


if __name__ == "__main__":
    original, root, commit, revision = boot()
    if len(sys.argv) == 2:
        full(original, root, commit, revision)
    elif len(sys.argv) == 3 and sys.argv[1] == "interrupt":
        simulate(root, commit, root/"fit", sys.argv[2])
    else:
        cpu_worker(root, commit, *sys.argv[1:])
