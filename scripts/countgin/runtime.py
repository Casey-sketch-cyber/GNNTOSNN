"""05b 区分 PyPI 发行版本和运行时构建号。模型阶段在读任何输入包前检查。"""
import base64
import importlib.metadata
import sys
from pathlib import Path

from .base import digest, need

RUNTIME = {"python": [3, 12, 16], "torch": "2.10.0+cu128", "cuda": "12.8",
           "torch_commit": "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"}
BINARIES = {
    "version.py": "53e3fb24ceaf300de811ae08721e5ca3a0720c7ef900c8365da3fe80c7271ebc",
    "lib/libtorch_cpu.so": "c960407c516ec84d7994fd2c46cf2adc282d0fe6d3d0e928e1d64cc66598e5e4",
    "lib/libtorch_cuda.so": "c4769210434140703db15073cc72fb7c3f4e62e5ba78fd00df74b6dd62fa5fe8",
}


def verify(expected, distributions, runtime, binaries=None):
    need(distributions == dict(expected, torch="2.10.0"), "发行包指纹")
    need(runtime == RUNTIME, "Python 或 Torch 运行时指纹")
    if binaries is not None:
        need(binaries == BINARIES, "Torch 库文件指纹")


def same_install(dist_file, imported):
    need(Path(dist_file).resolve(strict=True) == Path(imported).resolve(strict=True), "安装来源")


def versions(packages, full=False):
    import torch

    distributions = {k: importlib.metadata.version(k) for k in (*packages, "torch")}
    runtime = dict(python=list(sys.version_info[:3]), torch=str(torch.__version__),
                   cuda=torch.version.cuda, torch_commit=torch.version.git_version)
    dist = importlib.metadata.distribution("torch")
    same_install(dist.locate_file("torch/version.py"), torch.version.__file__)
    binaries = None
    if full:
        root = Path(torch.__file__).resolve().parent
        registry = {str(f): f.hash for f in dist.files}
        binaries = {}
        for name, expected in BINARIES.items():
            p = root/name
            signed = registry["torch/"+name]
            need(p.is_file() and not p.is_symlink() and signed.mode == "sha256" and
                 base64.urlsafe_b64decode(signed.value+"===").hex() == expected, "安装记录")
            binaries[name] = digest(p)
    verify(packages, distributions, runtime, binaries)
    return {"distributions": distributions, "runtime": runtime, "binaries": binaries}

def verify_parent(expected, env):
    need(env["binaries"] is not None, "缺动态库指纹")
    verify(expected, env["distributions"], env["runtime"], env["binaries"])


def compare(parent, child):
    need(dict(parent, binaries=None) == child, "父子环境不同")
