"""04j、04k 真实离线报告须核对本轮撤项的两次登记。不依赖模型或远端。"""
from pathlib import Path

from direct_export import read
from gin_noise import require
from gin_noise_sources import lf

FIRST = "50c02e337c6a8a6a06eb07c938145bc5e5c62ab1"
SECOND = "71254a8cbbae6b837d7038bbd1839620f5f5a0e4"
FILES = {
    "tasks/04l-withdrawn.md": "d51cde7e01f0f8ad2973ffb54947dafa12309dd6a548bf5513b00b302f5ecb3c",
    "tasks/04l-withdrawn.json": "cb4326713dd3e2b189d0e46e997a3325bc2a161cee3eccf348817bca8112832c",
    "tasks/04l-withdrawn-final.json": "e7070acbfee6789aa8708576ff29bacbb73f4289525065dbdd380b9f38d174b5",
}


def check_release(task, report, root=Path(".")):
    require(task in ("j", "k") and all(lf(root/p) == h for p, h in FILES.items()), "撤项文件不符")
    final = read(root/"tasks/04l-withdrawn-final.json")
    prior = read(root/"tasks/04l-withdrawn.json")
    evidence = final["receipts"][task]
    audit = read(report/"receipt.json")
    require(final["verified_prior_head"] == FIRST and
            final["status"] == prior["status"] == "owner_withdrew_current_round_before_unblinding"
            and not final["real_lif_measurement"] and not prior["real_lif_measurement"]
            and final["second_check"]["output_absent"] and prior["observations_before_signature"]["output_absent"]
            and int(final["second_check"]["observed_utc_ns"]) > int(final["initial_checked_utc_ns"])
            and all(audit[k] == evidence[k] for k in ("commit", "seal", "frozen"))
            and evidence["assess_exit"] == audit["exit"] == 0, "本轮撤项与回执不符")
    return {"first": FIRST, "terminal": SECOND, "files": FILES}
