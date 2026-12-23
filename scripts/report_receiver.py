"""03e 的服务器摘要与公开 JSON 复算。CPU 模式不输出任何分类。"""
import argparse
from pathlib import Path

from audit_receiver import public, release
from receiver_io import prerequisites
from receiver_queue import receipt
from gnn2snn.receiver_gate import SETS


def review(root, commit, phase, build=False, published=None):
    if phase == "check-gin":
        if receipt(root, phase)["commit"] != commit:
            raise ValueError("版本不符")
        print("CPU", prerequisites(root, commit))
        return
    previous = None
    if phase == "101":
        if build:
            previous = release(root, commit, published)
        else:
            previous, first = public(root, commit, "100")
            if not first["trigger"]:
                raise ValueError("未经触发的确认批")
    records, gate = public(root, commit, phase, build=build, previous=previous)
    print(phase, commit, gate["verdict"], "stable", gate["stable"], "eligible", gate["trigger"])
    for cell in SETS:
        group = gate["scores"][cell]["total"]
        print(cell, {a: (r["correct"], r["matches"], r["final_sse"]) for a, r in group.items()})
        print(gate["intervals"][cell])
        if phase == "100":
            items = [v for r in records if r["cell"] == cell for v in r["rows"]]
            print("A 与档案逐对最大绝对差", {k: max(abs(v["archive"][k]-v["arms"]["A"]["score"][k])
                                                    for v in items)
                                      for k in ("correct", "teacher", "matches", "error", "centered_error")})
            print("A 平移最大差", max(v["offset_delta"] for v in items))
    if not gate["stable"]:
        raise ValueError("判定对 A 的数值差异敏感，应记未定")
    # 即使判据稳定也要公开差异原因，严禁自动衔接下一批。


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("check-gin", "100", "101"))
    parser.add_argument("out", type=Path)
    parser.add_argument("commit")
    parser.add_argument("--build", action="store_true", help="只在服务器生成一次公开摘要")
    parser.add_argument("--published", type=Path)
    args = parser.parse_args()
    review(args.out, args.commit, args.phase, args.build, args.published)
