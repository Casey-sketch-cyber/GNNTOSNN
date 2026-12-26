"""启动清单与运行代码绑定。仅使用内存桩，不分配 GPU。"""
from pathlib import Path
import hashlib
import shutil
import subprocess
import sys

import pytest

LAUNCH = Path("scripts/launch_gin_transfer.sh")
SHA = "58671dab08cfc691d80ea93afca6fd02509c0f6f5491a29a0f24b3a12db23c66"


def test_launch_clean_and_bound(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_gin_transfer import RUN
    data = LAUNCH.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == SHA and RUN.encode() in data
    assert b'python -B -u scripts/gin_transfer_run.py train "$key"' in data


@pytest.mark.skipif(sys.platform != "linux" or shutil.which("bash") is None, reason="Linux bash")
def test_launch_slot_mapping(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from gin_transfer import jobs
    subprocess.run(["bash", "-n", str(LAUNCH)], check=True)
    start = LAUNCH.read_text(encoding="utf8").split("\nprepare_wave\npids=()", 1)[1]
    # 只执行静态排班循环。用打印参数替代训练入口，禁止产生训练文件。
    rows = []
    for wave, expected in (("first", 8), ("last", 2)):
        script = 'set -euo pipefail\nrun_item(){ echo "$@"; }\npids=()\nwave=' + wave + start
        output = subprocess.check_output(["bash", "-s"], input=script, text=True).splitlines()
        assert output[-1] == f"done {wave} failures=0" and len(output) == expected + 1
        rows.extend(line.split() for line in output[:-1])
    assert {int(i) for i, _, _ in rows} == set(range(10))
    assert {key for _, key, _ in rows} == set(jobs())
    assert [int(cpu) for i, _, cpu in sorted(rows)] == list(range(60, 110, 5))
