"""下载公开归档，校验固定内容后只解出 PyG 需要的文件。"""

import hashlib
import shutil
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from .datasets import FOLDERS, raw_files

# 前三份为 PyG 2.8.1 发布的归档。VOC 与 LRGB 的 Zenodo 6975830 条目一致。
ARCHIVES = {
    "mnist-sp": (
        "https://data.pyg.org/datasets/benchmarking-gnns/MNIST_v2.zip",
        "fb8285ddade5578cd8676b6c537803cc9afa6fae68582970f0e3e507211cd482",
    ),
    "cifar10-sp": (
        "https://data.pyg.org/datasets/benchmarking-gnns/CIFAR10_v2.zip",
        "00e4892cc799a383b91bdbe08fe4c10eec88113db9a7e754ff38df3f9fb7d273",
    ),
    "mnist-75": (
        "https://data.pyg.org/datasets/MNISTSuperpixels.zip",
        "7976935992c7708b4921273ee781e04e45e9d07af14d61d144b17745e4cb4d93",
    ),
    "pascalvoc-sp": (
        "https://www.dropbox.com/s/8x722ai272wqwl4/pascalvocsp.zip?dl=1",
        "2a48462c0fb556447f1edd4ffe8adb7f5e17904e5792f6015a07bde41c4ea03e",
    ),
}

VOC_MIRROR = (
    "https://zenodo.org/records/6975830/files/"
    "voc_superpixels_edge_wt_region_boundary.zip?download=1"
)


def _verify(path: Path, expected: str):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"{path.name} SHA-256 不一致，拒绝解包")


def _download(archive: Path, name: str):
    url, digest = ARCHIVES[name]
    sources = (url, VOC_MIRROR) if name == "pascalvoc-sp" else (url,)
    errors = []
    # 临时目录与缓存位于同一文件系统，校验成功后再原子替换。
    with TemporaryDirectory(dir=archive.parent) as directory:
        tmp = Path(directory) / archive.name
        for source_url in sources:
            try:
                with urlopen(source_url, timeout=90) as source, tmp.open("wb") as target:
                    shutil.copyfileobj(source, target)
                _verify(tmp, digest)
            except (OSError, HTTPException, ValueError) as exc:
                errors.append(f"{source_url} {exc}")
                continue
            tmp.replace(archive)
            print(f"{archive.name} 已下载并校验，来源 {source_url}", flush=True)
            return
    raise RuntimeError(f"{archive.name} 未能下载并校验通过\n" + "\n".join(errors))


def prepare_raw(root: Path, archives: Path, name: str, *, download: bool = False):
    url, digest = ARCHIVES[name]
    archive = archives / url.split("?")[0].split("/")[-1]
    if download and not archive.is_file():
        archives.mkdir(parents=True, exist_ok=True)
        _download(archive, name)
    else:
        _verify(archive, digest)
    raw = root / FOLDERS[name] / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    prefix = "voc_superpixels_edge_wt_region_boundary/" if name == "pascalvoc-sp" else ""
    with ZipFile(archive) as z:
        for filename in raw_files(name):
            path = raw / filename
            with z.open(prefix + filename) as source:
                if path.exists():
                    # 已有原始数据时避免混用不同版本的处理缓存。
                    _verify(path, hashlib.file_digest(source, "sha256").hexdigest())
                    continue
                tmp = path.with_suffix(path.suffix + ".part")
                with tmp.open("wb") as target:
                    shutil.copyfileobj(source, target)
                tmp.replace(path)
