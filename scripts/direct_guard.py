"""正式直接训练的来源检查、并发保护与落盘。只在服务器入口检查实验室环境。"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

from direct_export import read
from teachers import gpu_pids

from gnn2snn.graphs.datasets import FOLDERS, SPLITS, raw_files
from gnn2snn.stage0 import require_clean
from gnn2snn.teachers.state import revision, sha256, versions

BASE_COMMIT = "9e267c0f61339ba755aebc7d42399f9c19e020b7"
THREADS = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "torch": 1}
REJECTIONS = {"contention", "interruption", "device_failure", "invalid_value", "wrong_environment"}


def check_sources():
    require_clean()
    root = Path.cwd().resolve()
    for name, module in list(sys.modules.items()):
        if name == "gnn2snn" or name.startswith("gnn2snn."):
            folder = root / "src" / "gnn2snn"
        elif name in ("direct", "direct_export", "direct_usage", "direct_formal", "direct_guard",
                      "direct_reference", "teachers", "timing", "report_direct", "__main__"):
            folder = root / "scripts"
        else:
            continue
        if not getattr(module, "__file__", None) or not Path(module.__file__).resolve().is_relative_to(folder):
            raise RuntimeError(f"导入来源不属于当前仓库：{name}")


def check_revision():
    check_sources()
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE_COMMIT, "HEAD"], check=True)
    ref = "refs/remotes/origin/codex/direct-training-results"
    if subprocess.check_output(["git", "rev-parse", ref], text=True).strip() != revision():
        raise RuntimeError("当前提交和移交前核对的远端分支不符")


def thread_counts():
    values = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    values["torch"] = torch.get_num_threads()
    if values != THREADS:
        raise RuntimeError("正式计时和训练要求 OMP、MKL、torch 各一线程")
    return values


def require_versions(reference, speed):
    actual = versions()
    if actual != reference or actual != speed:
        raise RuntimeError("当前软件版本与教师或调参不一致")
    return actual


def personal_dir():
    import pwd
    root = Path("/mnt/lab/users") / pwd.getpwuid(os.getuid()).pw_name
    if root.resolve(strict=True) != root or root.stat().st_uid != os.getuid():
        raise RuntimeError("个人目录身份不符")
    return root


def sync_file(path):
    with path.open("r+b") as stream:
        os.fsync(stream.fileno())


def sync_dir(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def write_record(path, value, *, update=False):
    """尝试日志在锁内原子更新。登记和已完成计时不得覆写。"""
    content = json.dumps(value, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    with tmp.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    if update:
        os.replace(tmp, path)
    else:
        os.link(tmp, path)
        tmp.unlink()
    sync_dir(path.parent)


def registry(root, frozen, commit, *, create=False):
    base = personal_dir()
    expected = base / ("gnntosnn-formal-" + frozen[:9])
    if (root.absolute() != expected or root.resolve(strict=True) != expected
            or not root.is_dir() or root.stat().st_uid != os.getuid()
            or (root / "commit").read_text(encoding="utf8").strip() != commit):
        raise ValueError("输出位置或提交与冻结登记不符")
    path = base / "gnntosnn-direct-04.register.json"
    item = dict(name=expected.name, frozen_sha256=frozen, commit=commit)
    if create:
        if path.exists() or set(p.name for p in root.iterdir()) - {"commit", "logs"}:
            raise FileExistsError("已有任务 04 登记或输出，禁止重建")
        sync_file(root / "commit")
        sync_dir(root)
        write_record(path, item)
    if path.is_symlink() or read(path) != item:
        raise ValueError("已有任务 04 登记与本次不符")


def check_storage(data, name, root):
    """只看文件元数据。在写入凭据前不读取测试图。"""
    directory = data / FOLDERS[name]
    paths = [directory / "raw" / x for x in raw_files(name)]
    paths += [directory / "processed" / f"{s}_data.pt" for s in SPLITS]
    for p in paths:
        if not p.is_file() or p.stat().st_size <= 0 or not os.access(p, os.R_OK):
            raise FileNotFoundError(f"{name} 缺少可读取的 {p.name}")
    if shutil.disk_usage(root).free < 2**30:
        raise OSError("结果盘可用空间不足 1 GiB")


@contextmanager
def held_locks(root, phase, index):
    import fcntl
    mode = fcntl.LOCK_EX if phase == "timing" else fcntl.LOCK_SH
    with (root / "phase.lock").open("a") as gate, (root / f"{phase}-{index}.lock").open("a") as job:
        fcntl.flock(gate, mode | fcntl.LOCK_NB)
        fcntl.flock(job, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def check_card(timing=False):
    card = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    aliases = {}
    for row in devices.splitlines():
        index, uuid = (v.strip() for v in row.split(","))
        if index in ("0", "1"):
            aliases[uuid] = aliases[index] = int(index)
    if not card or card not in aliases:
        raise RuntimeError("必须使用 lab-run 选择一张卡")
    others = gpu_pids(card) - {os.getpid()}
    if timing and others:
        raise RuntimeError("计时卡存在其他计算进程")
    if len(others) >= 8:
        raise RuntimeError("同卡进程已满")
    for pid in others:
        proc = Path("/proc") / str(pid)
        try:
            if proc.stat().st_uid != os.getuid() or (proc / "cwd").resolve(strict=True) != Path.cwd():
                raise RuntimeError("卡上有其他任务")
        except FileNotFoundError:
            if pid in gpu_pids(card):
                raise
    index = aliases[card]
    count = 0
    if timing:
        for pid in gpu_pids(1-index):
            proc = Path("/proc") / str(pid)
            try:
                if proc.stat().st_uid == os.getuid():
                    cwd = (proc / "cwd").resolve(strict=True)
                    if cwd == Path.cwd() or "gnntosnn" in str(cwd).lower():
                        raise RuntimeError("另一张卡有本项目任务")
                count += 1
            except FileNotFoundError:
                if pid in gpu_pids(1-index):
                    raise
    return dict(card=index, other_processes=count)


def check_rejection(index, attempt, rejection):
    payload = (json.dumps(attempt, indent=2, allow_nan=False) + "\n").encode()
    if (rejection["sha256"] != hashlib.sha256(payload).hexdigest()
            or set(rejection) != {"reviewed", "reason", "sha256"}
            or rejection["reason"] not in REJECTIONS
            or attempt["status"] == "complete" or attempt["index"] != index
            or rejection.get("reviewed") != ["Codex", "Claude", "Gemini"]):
        raise ValueError("计时作废依据不足")


def begin_attempt(root, case):
    """不自动作废。已发生中断时先保留并查验原件，由三方另行判定。"""
    directory = root / "attempts" / case.key
    directory.mkdir(exist_ok=True, parents=True)
    if list(directory.glob("*.pending")):
        raise RuntimeError("有未确认的计时临时文件")
    rejected = []
    for i, f in enumerate(sorted(directory.glob("try-*.json")), 1):
        evidence = directory / f"reject-{i:03}.json"
        if f.name != f"try-{i:03}.json" or not evidence.is_file():
            raise RuntimeError("已有计时尝试，先核验原件，不能自动重测")
        verdict = read(evidence)
        old = read(f)
        check_rejection(i, old, verdict)
        if verdict["sha256"] != sha256(f):
            raise ValueError("尝试哈希不符")
        rejected.append(dict(attempt=old, rejection=verdict))
    i = len(rejected) + 1
    file = directory / f"try-{i:03}.json"
    state = dict(index=i, status="started", seconds=[], observations=[])
    write_record(file, state)
    return file, state, rejected
