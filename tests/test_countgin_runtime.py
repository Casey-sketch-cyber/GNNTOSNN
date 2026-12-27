"""发行号、CUDA 构建号及动态库完整性三项互不替代。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from countgin.runtime import BINARIES, RUNTIME, verify


def test_distribution_not_runtime():
    expected = {"scipy": "1.18.1"}
    versions = dict(expected, torch="2.10.0")
    verify(expected, versions, RUNTIME, BINARIES)
    verify(expected, versions, RUNTIME)
    for bad in (dict(expected, torch="2.10.0+cu128"), dict(versions, torch="2.9.0"),
                dict(versions, scipy="1.17.0")):
        with pytest.raises(ValueError, match="发行"):
            verify(expected, bad, RUNTIME, BINARIES)
    for bad in (dict(RUNTIME, torch="2.10.0"), dict(RUNTIME, cuda="12.6"),
                dict(RUNTIME, python=[3, 12, 15]), dict(RUNTIME, torch_commit="other")):
        with pytest.raises(ValueError, match="运行时"):
            verify(expected, versions, bad, BINARIES)
    for name in BINARIES:
        bad = {**BINARIES, name: "0"*64}
        with pytest.raises(ValueError, match="库文件"):
            verify(expected, versions, RUNTIME, bad)

def test_origin_and_runtime_receipt(tmp_path):
    from countgin.runtime import compare, same_install, verify_parent

    a = tmp_path/"version.py"
    b = tmp_path/"second.py"
    a.touch()
    b.touch()
    same_install(a, a.resolve())
    with pytest.raises(ValueError, match="来源"):
        same_install(a, b)
    parent = {"distributions": {"torch": "2.10.0"}, "runtime": RUNTIME, "binaries": BINARIES}
    child = dict(parent, binaries=None)
    verify_parent({}, parent)
    compare(parent, child)
    with pytest.raises(ValueError):
        verify_parent({}, child)
    with pytest.raises(ValueError):
        compare(parent, dict(child, runtime={}))
