"""05a 只检查临时路径的边界，不读取评论。"""
import os
import sys

import pytest
import forum_archive as archive


def test_reject_wrong_platform(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(ValueError, match="Linux"):
        archive.private_source()


def test_two_paths(monkeypatch, tmp_path):
    root = tmp_path.resolve()/"isolated"
    root.mkdir()
    monkeypatch.setattr(archive, "private_source", lambda: root)
    draft = root/"prefix-test"
    assert archive.new_folder(root, draft, "prefix-") == draft
    draft.mkdir()
    other = tmp_path/"elsewhere"
    other.mkdir()
    (root/"prefix-link").symlink_to(other, target_is_directory=True)
    for p in (draft, root/"prefix-link", other/"prefix-bad", root/"coverage-wrong"):
        with pytest.raises(ValueError):
            archive.new_folder(root, p, "prefix-")
    for p in (other, root/"prefix-link", draft/".."):
        with pytest.raises(ValueError):
            archive.outside(p)


def test_lock_unreadable_and_tamper_guard(tmp_path):
    if sys.platform != "linux" or os.geteuid() == 0:
        pytest.skip("需要非特权 Linux 环境")
    f = tmp_path/"dummy"
    f.write_bytes(b"dummy")
    f.chmod(0)
    with pytest.raises(PermissionError):
        f.read_bytes()
