"""对任务 02 的每个组合做两次更新，中间从磁盘恢复，不进行测试集评估。"""

import argparse
import math
from pathlib import Path

import torch

from gnn2snn.config import COMBINATIONS, Config
from gnn2snn.teachers.state import sha256
from gnn2snn.teachers.train import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    passed = 0
    for dataset, models in COMBINATIONS.items():
        for model in models:
            path = Path("configs") / dataset / f"{model}.json"
            config = Config.load(path)
            arguments = (path, args.data, args.output, config.seeds[0], device)
            if fit(*arguments, stop_after=1) is not None:
                raise RuntimeError("第一次更新后应留断点")
            report = fit(*arguments, resume=True)
            if report["epochs"] != 2 or "test_score" in report:
                raise RuntimeError("小批量验证越界")
            if not all(math.isfinite(r["train_loss"]) for r in report["history"]):
                raise FloatingPointError("训练损失非有限值")
            if sha256(args.output / report["weights_file"]) != report["weights_sha256"]:
                raise RuntimeError("权重摘要不一致")
            passed += 1
            print(f"PASS {dataset} {model} seed={report['seed']} resume=1->2", flush=True)
    print(f"已完成 {passed} 个组合的训练和断点核验。")


if __name__ == "__main__":
    main()
