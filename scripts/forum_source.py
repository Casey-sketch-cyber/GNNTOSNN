"""只取 BSC Dataverse 第 4 版的公开原始月评论与年文章表，不获取用户表、投票或文本向量。"""
import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

DOI = "10.82201/RVQGUG"
API = "https://dataverse.bsc.es/api/"
SOURCE = API+"datasets/:persistentId/?persistentId=doi:"+DOI
NAME = re.compile(r"(?:comments_file_(?:0[1-9]|1[0-2])|articles_file)_(?:18|19|20|21|22)\.tsv")
LICENSE = "CC BY 4.0"


def files(data):
    v = data["data"]["latestVersion"]
    if (v["versionNumber"], v["versionMinorNumber"], v["license"]["name"]) != (4, 0, LICENSE):
        raise ValueError("须使用 BSC 公开的 v4.0 清单")
    out = []
    for row in v["files"]:
        obj = row["dataFile"]
        name = obj.get("originalFileName", "")
        if not NAME.fullmatch(name):
            continue
        if (row["restricted"] or obj["originalFileFormat"] != "text/tsv" or
                obj["checksum"]["type"] != "MD5" or not isinstance(obj["id"], int)):
            raise ValueError(name)
        out.append(dict(name=name, size=obj["originalFileSize"], id=obj["id"],
                        md5=obj["checksum"]["value"]))
    if len(out) != 65 or len({x["name"] for x in out}) != 65 or len({x["id"] for x in out}) != 65:
        raise ValueError("应为 60 个评论文件及 5 个文章文件")
    return sorted(out, key=lambda x: (x["name"][-6:-4], x["name"]))


def inspect(path, record):
    if path.is_symlink() or path.stat().st_size != record["size"]:
        raise ValueError("下载长度不符")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != record["md5"]:
            raise ValueError("与发布者提供的文件校验和不符")
        f.seek(0)
        return dict(record, sha256=hashlib.file_digest(f, "sha256").hexdigest())


def download(folder, record):
    path = folder/record["name"]
    if path.exists():
        return inspect(path, record)
    for i in range(4):
        tmp = folder/(path.name+"."+str(time.time_ns())+".partial")
        try:
            url = f"{API}access/datafile/{record['id']}?format=original"
            with requests.get(url, stream=True, timeout=(20, 100)) as r:
                r.raise_for_status()
                if "text/tsv" not in r.headers.get("Content-Type", ""):
                    raise ValueError("不是原始 TSV")
                with tmp.open("xb") as stream:
                    for chunk in r.iter_content(1024*1024):
                        stream.write(chunk)
                        if stream.tell() > record["size"]:
                            raise ValueError("不应超出登记大小")
            checked = inspect(tmp, record)
            if path.exists():
                raise FileExistsError(path.name)
            tmp.rename(path)
            return checked
        except (requests.RequestException, ValueError) as exc:
            print(path.name, type(exc).__name__, i+1, flush=True)
            if tmp.exists() and not tmp.is_symlink():
                tmp.unlink()
            if i == 3:
                raise
            time.sleep(5*2**i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, type=Path)
    opts = ap.parse_args()
    root = opts.dir.resolve(strict=True)
    if root.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("原始数据只放仓库外")
    meta = root/"bsc-metadata.json"
    if not meta.exists():
        response = requests.get(SOURCE, timeout=45)
        response.raise_for_status()
        files(response.json())
        with meta.open("xb") as f:
            f.write(response.content)
    sources = files(json.loads(meta.read_bytes()))
    folder = root/"original"
    folder.mkdir(exist_ok=True)
    if folder.is_symlink() or folder.resolve().parent != root:
        raise ValueError("输出路径异常")
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = []
        for n, result in enumerate(pool.map(lambda r: download(folder, r), sources), 1):
            records.append(result)
            print(n, "verified", result["name"], result["size"], flush=True)
    doc = dict(doi=DOI, version="4.0", license=LICENSE, files=records)
    dest = root/"inventory.json"
    if dest.exists():
        if json.loads(dest.read_bytes()) != doc:
            raise ValueError("已有清单不一致")
    else:
        with dest.open("x", encoding="utf8", newline="\n") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
    print("verified", len(records), sum(x["size"] for x in records))


if __name__ == "__main__":
    main()
