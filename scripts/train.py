"""默认执行两轮小批量核验，代码 PR 合并后才可使用 --full。"""

import argparse
from pathlib import Path

import torch

from gnn2snn.stage0 import require_clean
from gnn2snn.teachers.train import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="仓库外权重及断点根目录")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--full", action="store_true", help="完整训练，结束后只评一次测试集")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, help="在指定轮末留断点，供续跑验证")
    args = parser.parse_args()
    if args.full:
        require_clean()
    result = fit(
        args.config,
        args.data,
        args.output,
        args.seed,
        torch.device(args.device),
        full=args.full,
        resume=args.resume,
        stop_after=args.stop_after,
    )
    if result is None:
        print("已保存轮末断点，尚未完成训练")
    else:
        print(result["mode"], result["weights_file"], result["weights_sha256"])


if __name__ == "__main__":
    main()
