"""仅按阶段、外折和角色读文件。权限用于防误开，完整性从收据重新核对。"""
import os
import stat
import sys
from pathlib import Path

from .base import DATA, FOLDS, load_json, need, read_pack

MANIFEST = "955af0b4540e0a0a52e6776e04e5da5055ae34d78e0bb958d739a467cd3d2421"
CLOSED = "61f13d1d79afe4265f8a7f8f8124ef41a826d64b541b92b53fa52a172e8e9da8"
PATHS = {"fit": ("T", "V"), "net": ("H",), "cpu": ("T", "H"), "score": ("Y",)}


def names(key, fold, mode):
    need(key in DATA and fold in FOLDS and mode in PATHS, "库、折或阶段")
    return tuple(f"{key}/{letter}{fold}.npz" for letter in PATHS[mode])


def metadata(path):
    s = path.lstat()
    need(stat.S_ISREG(s.st_mode) and s.st_nlink == 1, "非普通独立文件")
    return [s.st_size, s.st_ctime_ns, s.st_mtime_ns, stat.S_IMODE(s.st_mode)]


def get_manifest(s):
    return load_json(s/"organize/manifest.json", MANIFEST)


def seal_state(s, chars="HY"):
    initial = load_json(s/"private/closed.json", CLOSED)["seal"]
    state = {}
    for key in DATA:
        for fold in FOLDS:
            for role in chars:
                ref = f"{key}/{role}{fold}.npz"
                info = metadata(s/"organize"/ref)
                need(info[3] == 0 and info == initial[ref], "未开封包时间或权限改变")
                state[ref] = info
    return state


def sources(s, key, fold, mode):
    manifest = get_manifest(s)["datasets"][key]
    return {p: manifest["files"][p.split("/")[1]] for p in names(key, fold, mode)}


def log_opens(s, allowed):
    """只在独立的单折子进程注册，记录本进程实际打开的分折包。"""
    root = (s/"organize").resolve()
    opened = set()

    def note(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = os.fsdecode(args[0])
        if not path.endswith(".npz"):
            return
        path = Path(path).resolve()
        if not path.is_relative_to(root):
            return
        name = path.relative_to(root).as_posix()
        need(name in allowed and "w" not in str(args[1]), "越折或越阶段开包")
        opened.add(name)

    sys.addaudithook(note)
    return opened


def open_inputs(s, key, fold, mode, expected):
    need(tuple(expected) == names(key, fold, mode), "输入白名单")
    packs = {}
    for p, checksum in expected.items():
        path = s/"organize"/p
        need(metadata(path)[3] == 0o400, "输入未放行")
        packs[path.name[0]] = read_pack(path, checksum)
    for pack in packs.values():
        for value in pack.values():
            value.setflags(write=False)
    return packs


def transition(s, letter):
    """仅在预检和审批通过后由父进程调用。关闭后保留本阶段新时间戳。"""
    need(letter in ("H", "Y"), "转换范围")
    paths = seal_state(s, letter)
    return [s/"organize"/p for p in paths]


def release(paths, ready):
    expect = 0 if ready else 0o400
    need(all(metadata(p)[3] == expect for p in paths), "文件组权限异常")
    for p in paths:
        p.chmod(0o400 if ready else 0)
    need(all(metadata(p)[3] != expect for p in paths), "权限切换失败")
