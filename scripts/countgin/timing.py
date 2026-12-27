"""合成开销测量。每个进程只使用一张可见显卡。"""
import argparse
import time
from pathlib import Path

import torch

from .base import record
from .batch import Bank
from .learn import fit_net
from .spec import BATCH, NETS
from .synthetic import synthetic


def timed(path, lane):
    data = {}
    tmp = path.parent/(path.stem+'-weights')
    tmp.mkdir(mode=0o700)
    if tmp.is_dir():
        for key, n, size in (("r5", 4000, 509), ("rb", 1600, 430), ("n1", 3288, 30)):
            big = key != "n1"
            t = Bank(synthetic(key, n, size, 5304, big), key, "cuda")
            v = Bank(synthetic(key, n//8, size, 5305, big), key, "cuda")
            # 短预热后同一张卡上错开不同算子。
            fit_net(key, "gind", 0, 5306, t, v, tmp/f"start-{key}", epochs=1)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            ordered = NETS[lane*4:]+NETS[:lane*4]
            for method in ordered:
                fit_net(key, method, 1, 5307, t, v, tmp/f"{key}-{method}", epochs=3)
            torch.cuda.synchronize()
            data[key] = {"seconds": time.monotonic()-start, "graphs": n, "val": n//8,
                         "peak_mib": torch.cuda.max_memory_allocated()//2**20}
            print(lane, key, data[key], flush=True)
            del t, v
    record(path, {"lane": lane, "batch": BATCH, "fits": 45, "epochs": 3, "stats": data})


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("file", type=Path)
    a.add_argument("lane", type=int)
    args = a.parse_args()
    timed(args.file, args.lane)
