"""05a 服务器合成并发压力测试。只替换 worker 的合成负载，保留实际 launch 及设备选择。"""
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

from forum_archive import save, require
import forum_execute as ctl
from forum_specs import GRID, digest

BASE = Path(os.environ["TMPDIR"])
NAME = sys.argv[1]
require(NAME.isalnum(), "合成目录名")
trial = BASE/("toy-"+NAME)
trial.mkdir(mode=0o700)
head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
cards = ctl.card_hashes(ctl.cards_available())
sys.stdout.reconfigure(line_buffering=True)
# 只操作本次创建、已确认 exec 到预期 Python 的空闲子进程。
failed = subprocess.run(["lab-run", "0", sys.executable, "-B", "-c", "raise SystemExit(23)"])
require(failed.returncode == 23, "退出码不保留")
test = subprocess.Popen(["lab-run", "1", sys.executable, "-B", "-c",
                         "import signal, os;print(os.getpid(),flush=True);signal.pause()"],
                        stdout=subprocess.PIPE, text=True)
try:
    actual = int(test.stdout.readline())
    require(test.pid == actual, "未直接 exec")
finally:
    test.terminate()
code = test.wait(timeout=30)
require(code == -signal.SIGTERM and not Path("/proc", str(actual)).exists(), "中止未传给子进程")
print("lab-run 23, direct exec and SIGTERM confirmed")

FIXED = """
import time
from forum_hardware_check import synthetic
from forum_features import scaler
from forum_fit import logistic
from forum_specs import LINEAR_GRID
from forum_archive import require
from forum_runs import lane_device
import resource
import numpy as np
lane_device("fixed")
a=synthetic(100000,719)
a["full"][:, -1]=1.
a["full"][:, -2]=a["full"][:, 0]
a["full"][:, -3]=a["full"][:, 0]*2.
require(a["full"].shape==(100000,293), "线性合成规模")
s=scaler(a)
for t in LINEAR_GRID:
    tick=time.monotonic()
    w,meta=logistic(a,s,t["C"])
    require(meta["status"]==0 and meta["gradient"]<=1e-5 and np.isfinite(w).all(), "线性模型未收敛")
    print("logistic",t["C"],meta["iterations"],meta["gradient"],"seconds",round(time.monotonic()-tick,3),flush=True)
print("fixed rss_kib",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
"""
TREE = """
from forum_hardware_check import synthetic
from forum_features import scaler
from forum_fit import one_fit
import forum_fit
from forum_specs import Trial
from forum_archive import require
from forum_runs import lane_device
import sys
from pathlib import Path
idx=int(sys.argv[1])
lane_device("tree"+str(idx))
forum_fit.BOOST=21
a,b=synthetic(23000,324),synthetic(7201,325)
j=Trial("full" if idx%2 else "time",32+idx//2,5101+idx%2)
require(j.lane=="tree"+str(idx),"树通道不符")
result=one_fit(j,a,b,scaler(a),"balanced",Path(sys.argv[2])/("tree"+str(idx)),"cpu")
require(result["reload_exact"],"树模型未能重载")
print("tree-load",idx,len(result["epochs"]),"exact",flush=True)
"""
REAL = subprocess.Popen


def exercise(group, fail=False):
    root = trial/group
    root.mkdir(mode=0o700)
    (root/"events").mkdir()
    save(root/"registered.json", dict(commit=head, versions=ctl.versions(), cards=cards,
                                     grid=digest(GRID), approval="synthetic-only"))
    ran = []
    def substitute(cmd, *args, **kwargs):
        if not isinstance(cmd, list) or "scripts/forum_execute.py" not in cmd:
            return REAL(cmd, *args, **kwargs)
        slot = cmd.index("scripts/forum_execute.py")
        lane = cmd[cmd.index("--lane")+1]
        require(cmd[slot+1] == "worker" and cmd[cmd.index("--root")+1] == str(root)
                and cmd[cmd.index("--step")+1] == "screen", "测试路径意外")
        env = kwargs["env"]
        ran.append(lane)
        if fail:
            fake = ["-c", "raise SystemExit(23)" if lane == "fixed" else "pass"]
        elif lane.startswith("net"):
            require(cmd[:2] == ["lab-run", lane[3]] and env["FORUM_CARD"] == lane[3]
                    and ctl.card_hashes({lane[3]: env["FORUM_CARD_UUID"]})[lane[3]] == cards[lane[3]],
                    "卡映射变化")
            fake = ["-u", "scripts/forum_hardware_check.py", "--check", str(BASE/("toy-"+NAME+"-"+lane))]
        else:
            require(env["CUDA_VISIBLE_DEVICES"] == "" and cmd[0] == sys.executable, "CPU 通道变化")
            fake = ["-c", FIXED] if lane == "fixed" else ["-c", TREE, lane[4:], str(root)]
        return REAL(cmd[:slot]+fake, *args, **kwargs)
    try:
        subprocess.Popen = substitute
        ctl.launch(root, head, "screen")
    except ValueError as e:
        require(fail and str(e) == "工作进程中止", "合成通道发生意外中止")
    finally:
        subprocess.Popen = REAL
    require(sorted(ran) == ctl.phase_lanes("screen") and len(ran) == 17, "漏通道")
    if fail:
        require((root/"halt").exists() and not (root/"screen-done.json").exists(), "未停止")
    else:
        ctl.completed(root, "screen")
        require(not (root/"halt").exists(), "正常演练中止")
    print("launcher ok", group, "lanes", len(ran), "halt", fail, flush=True)


tick = time.monotonic()
exercise("negative", fail=True)
exercise("load")
print("elapsed", round(time.monotonic()-tick, 3), "max_child_kib",
      resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
