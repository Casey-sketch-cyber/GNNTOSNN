"""轮末原子断点。恢复时同时恢复数据打乱顺序、优化器、调度器和随机数流。"""

import hashlib
import os
import random
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch


def revision() -> str:
    result = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)
    return result.strip()


def versions() -> dict:
    return {
        "torch": str(torch.__version__),
        "torch_geometric": version("torch-geometric"),
        "spikingjelly": version("spikingjelly"),
        "cuda": torch.version.cuda,
    }


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state(generator: torch.Generator, device: torch.device) -> dict:
    np_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (np_state[0], np_state[1].tolist(), *np_state[2:]),
        "torch": torch.get_rng_state(),
        "shuffle": generator.get_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state: dict, generator: torch.Generator, device: torch.device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    generator.set_state(state["shuffle"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def atomic_save(value: dict, path: Path):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            torch.save(value, tmp)
        except BaseException:
            tmp.close()
            Path(tmp.name).unlink(missing_ok=True)
            raise
    os.replace(tmp.name, path)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
