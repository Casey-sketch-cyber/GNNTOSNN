"""在可读取旧提交的克隆中，直接以旧源码检验 D15。只用 CPU 和合成图。"""

import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import torch
from conftest import small_batch
from reference.generate import gine_model
from test_training import toy_data
from torch_geometric.loader import DataLoader
from verify_d15 import check_recipe, compare

from gnn2snn.config import Config
from gnn2snn.stage0 import D15_VARIANT, ORIGINAL_COMMIT, configurations, d15_configurations
from gnn2snn.teachers import Teacher, train
from gnn2snn.teachers.engine import optimization
from gnn2snn.teachers.model import original_teacher

DIAGNOSTIC_COMMIT = "e38ad098d95c549cb629eac29e02932ac4d542f5"


def test_replay_and_validate_d15():
    cfg = Config.load(Path("configs/mnist-sp/gin_plus.json"))
    model = Teacher(cfg)
    optimizer, scheduler = optimization(model, cfg)
    rows = []
    for epoch in range(1, cfg.epochs + 1):
        rows.append(dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"]))
        optimizer.step()
        scheduler.step()
    report = dict(history=rows, config_sha256="cfg", archive_sha256="data", gpu=None, versions={},
                  batch_size=cfg.batch_size, parameters=118870, selection="best_validation",
                  split_seed=42, seed=0)
    check_recipe(cfg, report, report)
    with pytest.raises(ValueError, match="配方"):
        check_recipe(cfg, report, {**report, "batch_size": 42})
    with pytest.raises(ValueError, match="轮次"):
        check_recipe(cfg, report, {**report, "history": rows[1:]})
    rows[10]["lr"] *= 0.5
    with pytest.raises(ValueError, match="学习率"):
        check_recipe(cfg, report, report)
    if repo := os.getenv("GNNPLUS_REPO"):
        loader = DataLoader(toy_data()[:19], batch_size=cfg.batch_size)
        ref = gine_model(Path(repo), cfg)
        row = compare(model, ref, loader)
        assert row["graphs"] == 19 and row["max_abs_logit_error"] == 0
        assert row["cpu64_percent"] == 100 * row["correct"] / 19
        with pytest.raises(ValueError, match="一一对应"):
            compare(original_teacher(cfg), ref, loader)


def snapshot(tmp_path, commit):
    """加载 Git 树里的源码，绝不切换工作目录中的代码。"""
    if subprocess.run(["git", "cat-file", "-e", commit], capture_output=True).returncode:
        pytest.skip(f"完整的跨提交核对需要历史提交 {commit}")
    data = subprocess.check_output([
        "git", "archive", "--format=zip", commit, "src", "configs", "scripts",
        "tests/reference/fixed.py",
    ])
    tree = tmp_path / commit
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(tree)
    return tree


def historical(tree, code, *args):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, [tree / "src", tree / "tests"])),
           "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run([sys.executable, "-c", code, *args], cwd=tree, env=env, check=True)


def test_original_outputs_bitwise(tmp_path):
    tree = snapshot(tmp_path, ORIGINAL_COMMIT)
    historical(tree, """
import torch
from reference.fixed import inputs
from torch_geometric.data import Batch, Data
from gnn2snn.config import INPUT_DIMS
from gnn2snn.stage0 import configurations
from gnn2snn.teachers import Teacher

torch.set_num_threads(1)
with torch.no_grad():
    outputs = {}
    for path, cfg in configurations():
        torch.manual_seed(42)
        model = Teacher(cfg).double().eval()
        batch = Batch.from_data_list(
            [Data(x=x, edge_index=e) for x, e in inputs(INPUT_DIMS[cfg.dataset])]
        )
        outputs[str(path)] = model(batch)
    torch.save(outputs, "original.pt")
""")
    expected = torch.load(tree / "original.pt", weights_only=True)
    unchanged = 0
    for path, cfg in configurations():
        torch.manual_seed(42)
        if cfg.model == "gin_plus":
            model = original_teacher(cfg)
        else:
            model = Teacher(cfg)
            unchanged += 1
        output = model.double().eval()(small_batch(cfg.dataset))
        assert torch.equal(output, expected[str(path)]), path
    assert unchanged == 13 and len(expected) == 16


def test_formal_equals_historical_diagnostic(tmp_path, monkeypatch):
    tree = snapshot(tmp_path, DIAGNOSTIC_COMMIT)
    graphs = toy_data()[:35]
    # 历史进程只读张量，验证集和训练集使用不同图，最后一个批次不足整批。
    torch.save([(g.x, g.edge_index, g.y) for g in graphs], tree / "toy.pt")
    historical(tree, """
import sys
from pathlib import Path
import torch
from torch_geometric.data import Data
from scripts import diagnose
from gnn2snn.teachers import train

torch.set_num_threads(1)
train.revision = lambda: sys.argv[1]
diagnose.Config.epochs = property(lambda self: 2)
graphs = [Data(x=x, edge_index=e, y=y) for x, e, y in torch.load("toy.pt", weights_only=True)]
def load(root, dataset, split):
    assert split in ("train", "val")
    rows = graphs[:29] if split == "train" else graphs[29:]
    if dataset == "cifar10-sp":
        return [Data(x=torch.nn.functional.pad(g.x, (0, 2)), edge_index=g.edge_index, y=g.y)
                for g in rows]
    return rows
diagnose.load_split = load
for path in sorted(Path("configs").glob("*/gin_plus.json")):
    diagnose.run(path, Path("."), Path("."), 0, "positive_neighbors", torch.device("cpu"))
""", DIAGNOSTIC_COMMIT)
    monkeypatch.setattr(Config, "epochs", property(lambda self: 2))
    for path, cfg in d15_configurations():
        splits = []

        def load(root, dataset, split, splits=splits):
            splits.append(split)
            rows = graphs[:29] if split == "train" else graphs[29:]
            if dataset == "cifar10-sp":
                rows = [g.clone() for g in rows]
                for g in rows:
                    g.x = torch.nn.functional.pad(g.x, (0, 2))
            return rows

        monkeypatch.setattr(train, "load_split", load)
        args = dict(config_path=path, data=tmp_path, output=tmp_path, seed=0,
                    device=torch.device("cpu"), full=True, results=tmp_path / "reports")
        report = train.fit(**args)
        assert splits == ["train", "val", "test"] and report["test_evaluations"] == 1
        assert report["training_commit"] == report["commit"] == report["evaluation_commit"]
        assert report["variant"] == D15_VARIANT
        expected = tree / "diagnostics" / D15_VARIANT / cfg.dataset / "gin_plus/seed0"
        actual = tmp_path / "d15" / cfg.dataset / "gin_plus/seed0"
        old = json.loads((expected / "result.json").read_bytes())
        assert report["weights_sha256"] == old["weights_sha256"]
        assert report["selected_epoch"] == old["selected_epoch"]
        for a, b in zip(report["history"], old["history"], strict=True):
            for k in ("lr", "train_loss", "train_score", "val_loss", "val_score"):
                assert a[k] == b[k]
        for name in ("teacher.pt", "checkpoint.pt"):
            a = torch.load(actual / name, weights_only=True)
            b = torch.load(expected / name, weights_only=True)
            if name == "checkpoint.pt":
                a, b = a["model"], b["model"]
            assert a.keys() == b.keys() and all(torch.equal(v, b[k]) for k, v in a.items())
        # 换一个结果目录模拟第二个代码副本，服务器凭据仍须拦截重评。
        args["results"] = tmp_path / "another"
        with pytest.raises(FileExistsError):
            train.fit(**args, resume=True)
        assert splits.count("test") == 1
