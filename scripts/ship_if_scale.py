"""04n 单次留出封存后，在原机只导出白名单记录和复算报告。不读取图或权重。"""
import hashlib
import io
import json
import os
import subprocess
import tarfile

import direct_guard as guard
from direct_export import read
from gin_noise import require
from gin_noise_sources import lf
from gnn2snn.teachers.state import sha256
from if_scale_data import NEW
from if_scale_model import jobs
from if_scale_pressure import summarize
from if_scale_stats import compute
from report_if_scale import APPROVAL, RELEASE, as_json, output, validate_identity, validate_release, verify


def source_revision(analysis):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", analysis, head], check=True)
    subprocess.run(["git", "diff", "--quiet", analysis, head, "--", "scripts", "src", "configs",
                    "requirements", "tasks/04n-if-output-training.md", str(APPROVAL)], check=True)
    return head


def files(with_g):
    names = {"profile0.json", "profile1.json", "budget.json", "registration.json",
             "frozen.json", "release.json", "seal.json"}
    names.update(f"{part}/{job.key}.json" for job in jobs(with_g)
                 for part in ("training", "reload", "opened", "holdout"))
    return names


def checked_record(path):
    require(not path.is_symlink() and path.resolve(strict=True) == path and path.is_file(),
            "导出源不是原始文件")
    raw = path.read_bytes()
    value = json.loads(raw)
    require(isinstance(value, dict) and b"\r" not in raw, "记录格式错误")

    def safe(obj):
        if isinstance(obj, dict):
            for key, v in obj.items():
                require(key.lower() not in {"host", "user", "token", "secret", "password",
                                             "account", "pid", "login", "environment", "command"},
                        "记录出现不应导出的标识")
                safe(v)
        elif isinstance(obj, list):
            for v in obj:
                safe(v)
        elif isinstance(obj, str):
            require(not obj.startswith(("/", "~")) and "\\" not in obj and "@" not in obj
                    and "://" not in obj and "/home/" not in obj and "/mnt/" not in obj,
                    "记录存在私有路径或身份")

    safe(value)
    return raw


def pack(root, dest, products, with_g):
    names = files(with_g)
    require(names == set(read(root/"seal.json")["files"]) | {"seal.json"}
            and set(products) == {"summary.json", "verified.json", "tables.md", "runs.md",
                                  "pressure.json", "receipt.json"}, "导出集合不符")
    with dest.open("xb") as file, tarfile.open(fileobj=file, mode="w:gz", format=tarfile.USTAR_FORMAT) as out:
        def add(name, raw):
            header = tarfile.TarInfo(name)
            header.size, header.mode = len(raw), 0o600
            out.addfile(header, io.BytesIO(raw))
        for name in sorted(names):
            add("records/"+name, checked_record(root/name))
        for name, text in sorted(products.items()):
            add(name, text.encode("utf8"))
    return len(names)+len(products)


def main():
    os.umask(0o077)
    guard.check_sources()
    base = guard.personal_dir()
    root = base/NEW/"fit"
    work = base/(NEW+"-work")
    approval = read(APPROVAL)
    commit = approval["commit"]
    require(root.resolve(strict=True) == root and work.resolve(strict=True) == work
            and not os.environ.get("CUDA_VISIBLE_DEVICES"), "工作路径或设备错误")
    phases = ("profile", "train", "holdout")
    require(all((work/"checks"/(k+".exit")).read_text().strip() == "0" for k in phases)
            and not (root/"failed").exists() and (root/"seal.json").is_file()
            and not any((root/f"pause{i}").exists() for i in (0, 1)), "没有完整封存，禁止统计")
    release = read(RELEASE)
    pressure = summarize(root, commit)
    validate_release(root, release, commit, pressure)
    head = source_revision(release["analysis_commit"])
    result = compute(root, commit)
    validate_identity(root, result)
    print("primary ready", result["count"], flush=True)
    status = verify(root, result)
    products = output(result, status)
    products["pressure.json"] = as_json(pressure)
    receipt = dict(commit=commit, count=result["count"], teacher=None,
                   analysis_commit=release["analysis_commit"], export_commit=head,
                   approval_sha256=lf(RELEASE),
                   profile_exit=0, train_exit=0, exit=0, frozen=result["frozen"],
                   release=lf(root/"release.json"), seal=result["seal"],
                   log_sha256={p: sha256(work/"logs"/(p+".log")) for p in phases},
                   pressure=hashlib.sha256(products["pressure.json"].encode("utf8")).hexdigest())
    products["receipt.json"] = as_json(receipt)
    dest = work/("approved-"+result["seal"][:16]+".tar.gz")
    count = pack(root, dest, products, result["with_g"])
    print("verified", status, flush=True)
    print("export", dest.name, count, dest.stat().st_size, sha256(dest), flush=True)


if __name__ == "__main__":
    main()
