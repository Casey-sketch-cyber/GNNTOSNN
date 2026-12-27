"""05c 只读作者源码、独占运行目录和逐阶段准入。"""
import os
import subprocess
import sys
from pathlib import Path

from countgin.base import ROOT, check, code_version, load_json, need
from countgin.runtime import versions

PROTOCOL = "975e436f303cbe28f7d7c61e0c064a2164d44ed2"
DATA = {"rb": ("REDDITBINARY", 2000, 2), "r5": ("REDDITMULTI5K", 4999, 5)}
GRID = ((32, 0.), (32, .5), (128, 0.), (128, .5))
PACKAGES = {"numpy": "2.5.5", "scipy": "1.18.1", "scikit-learn": "1.8.0",
            "networkx": "3.7", "lightgbm": "4.6.0"}
SOURCE = ROOT/"configs/gin-author/source.json"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def root():
    base = Path(os.environ["S"])
    need(sys.platform == "linux" and not sys.flags.optimize and base.is_absolute() and
         base.name == "gnntosnn-05c" and not base.is_symlink() and base.is_dir() and
         base.stat().st_uid == os.getuid() and not (base.stat().st_mode & 0o077), "运行目录")
    need(Path(os.environ["ROOT"]).resolve() == ROOT.parent and
         ROOT.parent.name == "gnntosnn-05c", "运行位置")
    return base


def bound():
    head = code_version()
    git("merge-base", "--is-ancestor", PROTOCOL, head)
    need(not git("diff", "--name-only", PROTOCOL, head, "--", "tasks/05c-gin-author.md",
                 "configs/gin-author/source.json", "scripts/countgin"), "冻结内容变化")
    return head


def admit(stage):
    head, parent = bound(), git("rev-parse", "HEAD^")
    name = f"tasks/05c-{stage}-approved.json"
    auth = load_json(ROOT/name)
    need(auth["version"] == parent and auth["protocol"] == PROTOCOL and
         auth["stage"] == stage and
         auth["approved"] == ["Codex", "Claude Opus 5.6", "Gemini 4 Neon"] and
         git("diff", "--name-only", parent, head) == name, "阶段版本未批准")
    return head, auth


def upstream():
    path = root()/"source/upstream"
    need(path.resolve() == path and (path/"models").resolve() == path/"models", "来源路径")
    manifest = load_json(SOURCE)
    for name, sha in manifest["sha256"].items():
        if name != "dataset.zip":
            f = check(path/name, sha)
            need(git("hash-object", str(f)) == manifest["blob"][name], "原版程序不符")
    return path


def official():
    here = upstream()
    sys.path[:0] = [str(here/"models"), str(here)]
    import graphcnn
    import mlp
    import util
    for package, file in [(graphcnn, "models/graphcnn.py"), (mlp, "models/mlp.py"),
                          (util, "util.py")]:
        need(Path(package.__file__).resolve() == here/file, "导入路径")
    return graphcnn.GraphCNN, util


def environment(full=False):
    need(os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
         and os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
         and all(os.environ[k] == "1" for k in
                 ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")), "运行设置")
    return versions(PACKAGES, full)


def configure():
    import torch
    need(os.environ.get("CUDA_VISIBLE_DEVICES") in ("0", "1") and
         torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == "NVIDIA RTX 6000D",
         "显卡不符")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    need(not torch.backends.cuda.matmul.allow_tf32, "TF32")
    return torch.device("cuda:0")
