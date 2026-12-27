"""服务器合成演练。每个神经模型两档各两轮，覆盖首尾不满批与重载。拒绝真实输入。"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from forum_archive import require
from forum_features import tensors, scaler
import forum_fit as fit
from forum_nets import NEURAL
from forum_runs import lane_device
from forum_specs import Trial


def synthetic(n, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    links = rng.integers(0, np.maximum(1, np.arange(17)), size=(n, 17), dtype=np.int16)
    vals = rng.integers(1, 501, size=(n, 17))
    pub = rng.integers(1500000000, 1510000000, n)
    data = tensors(pub, pub[:, None]+np.cumsum(vals, axis=1), links)
    data["y"] = (vals[:, 5]+vals[:, 4] > 475).astype(np.uint8)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=Path, required=True)
    args = ap.parse_args()
    out = args.check
    require(out.resolve() == out and out.parent == Path(os.environ["TMPDIR"])
            and out.name.startswith("toy-") and not out.exists(), "仅允许全新合成目录")
    out.mkdir(mode=0o700)
    lane = "net"+os.environ["FORUM_CARD"]+"-0"
    device, info = lane_device(lane)
    fit.EPOCHS = 2
    a, b = synthetic(1537, 2231), synthetic(613, 3031)
    normal = scaler(a)
    print("toy", info["card"], info["name"], info["memory"])
    for candidate in (3, 6):
        inits = {}
        for model in NEURAL:
            trial = Trial(model, candidate, 5101+info["card"])
            result = fit.one_fit(trial, a, b, normal, "accuracy", out/trial.key, device)
            require(result["reload_exact"] and len(result["epochs"]) == 2 and
                    result["epochs"][0]["max_grad"] > 0, "合成重载或梯度异常")
            inits[model] = result["initial"]
            print(model, result["parameters"], "exact", round((result["end_ns"]-result["start_ns"])*1.e-9, 3),
                  "candidate", candidate, trial.config)
        require(inits["ginmean"] == inits["gin"], "同编号 GIN 与均值版初值不一致")
    print("checked", 2*len(NEURAL), "peak_reserved", torch.cuda.max_memory_reserved())


if __name__ == "__main__":
    main()
