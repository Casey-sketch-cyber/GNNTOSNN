"""匿名报告的单次写入前检查。"""
import os
import stat

from .common import check


def reports_for(s, names=()):
    folder = s/"reports"
    folder.mkdir(mode=0o700, exist_ok=True)
    info = folder.lstat()
    check(stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700 and
          info.st_uid == os.getuid() and folder == folder.resolve(), "report directory")
    for name in names:
        path = folder/name
        check(path.parent == folder and not path.is_symlink() and not path.exists(),
              "output already exists")
    return folder
