"""04o 仅在原机的一次计分封存后导出。模型、参数、图和前向缓存均不进归档。"""
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile

import direct_guard as guard
from direct_export import read
from gin_noise import require
from gin_noise_sources import lf
from gin_study import content_hash
from gnn2snn.teachers.state import sha256
from readout_data import NEW, safe
from readout_pressure import summarize
from readout_recount import recount
from readout_results import compute, records
from report_readout import APPROVAL, PHASES, anchors, as_json, output, validate_release
from run_readout_train import source
from ship_if_scale import checked_record

PRODUCTS = {"summary.json", "verified.json", "tables.md", "screen.md", "runs.md", "probes.md",
            "pressure.json", "receipt.json"}


def probe_pressure(probe):
    """每个主体三次基础检查，重拟合的每种头另有两次。只保留匿名统计及摘要。"""
    jobs = read(probe/"registration.json")["jobs"]
    records = {}
    for name in jobs:
        item = read(probe/"reports"/(name+".json"))
        previous = item["start_ns"]
        n = 3 + 2*len(item.get("refit", {}))
        for i in range(n):
            file = f"{name}-{i}.json"
            event = read(probe/"pressure"/file)
            checks = event["checks"]
            require(event["reason"] is None and event["key"] == name and event["card"] == item["card"]
                    and 1 <= len(checks) <= 2 and previous < checks[0]["ns"]
                    <= checks[-1]["ns"] < item["done_ns"]
                    and all(q["ratio"] is None and q["free"] >= 12288 for q in checks),
                    "探针压力记录不符")
            last = checks[-1]
            require((last["sm"] == last["loads"] == 0)
                    or (last["free"] >= 16384 and last["sm"] <= 25 and last["loads"] <= 8192),
                    "探针压力超限")
            previous = last["ns"]
            records[file] = event
    require(set(records) == {p.name for p in (probe/"pressure").iterdir()}, "探针压力文件缺漏或多余")
    digest = hashlib.sha256()
    for file in sorted(records):
        digest.update((lf(probe/"pressure"/file)+"  "+file+"\n").encode())
    return dict(frozen=lf(probe/"frozen.json"), manifest_sha256=digest.hexdigest(),
                events=len(records), cards=card_samples(records.values()))


def card_samples(events):
    cards = []
    for card in (0, 1):
        rows = [r for r in events if r["card"] == card]
        samples = [s for row in rows for s in row["checks"]]
        other = [s for s in samples if s["sm"] or s["loads"]]
        cards.append(dict(card=card, events=len(rows), checks=len(samples),
                          rechecked=len(samples)-len(rows),
                          min_free_mib=min(q["free"] for q in samples),
                          external_samples=len(other), max_external_mib=max(
                              (s["loads"] for s in other), default=0),
                          max_external_sm=max((s["sm"] for s in other), default=0.)))
    return cards


def check_sources(record):
    head = source()
    start = record["commit"]
    require(re.fullmatch("[a-f0-9]{40}", start), "留出源提交号错误")
    subprocess.run(["git", "merge-base", "--is-ancestor", start, head], check=True)
    subprocess.run(["git", "diff", "--quiet", "--no-renames", "--diff-filter=MDT", start, head,
                    "--", "scripts", "configs", "src", "requirements", "tasks", "tests"], check=True)
    return head


def manifest(root):
    """从清单重建允许的文件名，不能仅凭某个 JSON 内所列路径而扩大范围。"""
    fit = {"profile0.json", "profile1.json", "budget.json", "screen.json", "data.json",
           "selected.json", "confirm.json", "frozen.json", "release.json"}
    probes = {"ready.json", "registration.json", "frozen.json"}
    evaluation = {"joint.json", "capture.json", "seal.json"}
    confirm = read(root/"fit/confirm.json")["jobs"]
    screen = read(root/"fit/screen.json")["jobs"]
    old_new = read(root/"probes/registration.json")["jobs"]
    for job in screen+confirm+old_new:
        require(re.fullmatch(r"(?:read-[IRZ][OLDH]-p[012]0-w[013]|response-gcn-[APC])-s[0-9]{4}", job),
                "不合规的任务文件名")
    fit.update(f"{part}/{job}.json" for job in screen+confirm for part in ("training", "reload"))
    probes.update(f"{part}/{job}.json" for job in old_new for part in ("opened", "reports"))
    evaluation.update(f"{part}/{job}.json" for job in confirm for part in
                      ("opened", "pressure", "captured", "scoring", "scores"))
    expected = {"fit/"+name for name in fit} | {"probes/"+name for name in probes} | {
        "evaluation/"+name for name in evaluation}
    hashes = records(root)
    require(set(hashes) == expected, "最终导出列表不符")
    return hashes


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pack(root, path, inventory, products):
    require(set(products) == PRODUCTS and inventory == manifest(root), "导出集合错误")
    items = {}
    for name, sha in sorted(inventory.items()):
        data = checked_record(root/name)
        require(digest(data) == sha, "内容在核对后变化")
        items["records/"+name] = data
    for name, body in sorted(products.items()):
        require("\r" not in body and "\x00" not in body and "/mnt/" not in body and "/home/" not in body
                and "://" not in body and "\\" not in body and "@" not in body, "生成内容中出现路径或标识")
        if name.endswith(".json"):
            require(isinstance(json.loads(body), dict), "导出 JSON 类型错误")
        items[name] = body.encode("utf8")
    with path.open("xb") as fp, tarfile.open(fileobj=fp, mode="w:gz", format=tarfile.USTAR_FORMAT) as out:
        for name, data in items.items():
            header = tarfile.TarInfo(name)
            header.size, header.mode = len(data), 0o600
            out.addfile(header, io.BytesIO(data))
    with tarfile.open(path, "r:gz") as package:
        require(package.getnames() == list(items) and all(entry.isreg() and
                package.extractfile(entry).read() == items[entry.name] for entry in package),
                "压缩包复核失败")
    return len(items)


def metadata(root, report, pressure, documents, inventory, head, approval=APPROVAL):
    exits = {p: int((root/"checks"/(p+".exit")).read_text().strip()) for p in PHASES}
    require(all(x == 0 for x in exits.values()), "未完成的执行阶段")
    return dict(teacher=None, inputs=report["inputs"], train=report["train"], probe=report["probe"],
                commit=report["commit"], export_commit=head, approval_sha256=lf(approval),
                anchors=anchors(root), pressure_sha256=digest(as_json(pressure).encode()),
                exits=exits, log_sha256={k: sha256(root/"logs"/(k+".log")) for k in PHASES},
                records=len(inventory), manifest=content_hash(inventory), seal=report["seal"],
                models=report["models"], summary=content_hash(report),
                products={k: digest(text.encode()) for k, text in documents.items()})


def closed_after_release(root):
    """放行凭据必须留存。仅核对权限，不打开 W，也不调用要求尚未放行的训练检查。"""
    safe(root/"data", 0o700)
    safe(root/"data/W.pt", 0)
    require((root/"fit/release.json").is_file(), "缺少留出放行凭据")


def main():
    os.umask(0o077)
    guard.check_sources()
    root = guard.personal_dir()/NEW
    require(root.resolve(strict=True) == root and not os.environ.get("CUDA_VISIBLE_DEVICES")
            and all((root/"checks"/(k+".exit")).read_text().strip() == "0" for k in PHASES)
            and all(not (p/"failed").exists() for p in (root, root/"fit", root/"probes",
                    root/"evaluation", root/"evaluation-trial"))
            and (root/"evaluation/seal.json").is_file(), "禁止未封存统计或未通过的阶段")
    for name in ("fit", "probes", "evaluation"):
        safe(root/name, 0o700)
    closed_after_release(root)
    approval = read(APPROVAL)
    head = check_sources(approval)
    inventory = manifest(root)
    pressure = dict(train=summarize(root/"fit", approval["train"]),
                    probe=probe_pressure(root/"probes"),
                    capture=card_samples([read(p) for p in (root/"evaluation/pressure").glob("*.json")]))
    report = compute(root)
    validate_release(root, report, approval, pressure)
    print("summary computed", report["seal"], flush=True)
    checked = recount(root, report)
    print("independent recount", checked, flush=True)
    tables = output(report, checked)
    receipt = metadata(root, report, pressure, tables, inventory, head, approval=APPROVAL)
    tables.update({"receipt.json": as_json(receipt), "pressure.json": as_json(pressure)})
    require(check_sources(approval) == head, "导出过程中提交变化")
    closed_after_release(root)
    dest = root/("approved-"+report["seal"][:16]+".tar.gz")
    count = pack(root, dest, inventory, tables)
    print("export", dest.name, count, dest.stat().st_size, sha256(dest), flush=True)


if __name__ == "__main__":
    main()
