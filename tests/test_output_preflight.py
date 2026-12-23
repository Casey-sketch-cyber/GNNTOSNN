"""训练图只取特征及图结构，标签字段不索引。"""
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Data

from conftest import ROOT
from gnn2snn.stage1 import batch_of


def test_feature_view_no_label_or_reprocessing(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    import output_preflight as prep
    folder = tmp_path/"MNIST"/"processed"
    folder.mkdir(parents=True)
    path = folder/"train_data.pt"
    path.touch()
    with pytest.raises(FileNotFoundError):
        prep.FeaturesOnly(tmp_path, "mnist-sp")
    for name in ("val", "test"):
        (folder/f"{name}_data.pt").touch()
    data = Data(x=torch.arange(5.), pos=torch.randn(5, 2),
                edge_index=torch.tensor([[0, 1, 0], [1, 0, 2]]))

    class Forbidden(dict):
        def __getitem__(self, name):
            assert name in ("x", "edge_index", "pos")
            return super().__getitem__(name)

    class Sample(SimpleNamespace):
        def __len__(self):
            return 2

    source = Sample(_data=Forbidden(data.to_dict()), processed_paths=[str(path)],
                    slices=Forbidden(x=[0, 2, 5], pos=[0, 2, 5], edge_index=[0, 2, 3]))
    def load(root, name, split, raw):
        assert split == "train" and raw is True
        return source
    monkeypatch.setattr(prep, "load_split", load)
    train = prep.FeaturesOnly(tmp_path, "mnist-sp")
    assert len(train) == 2 and "y" not in train[0] and "y" not in train[1]
    b = batch_of(train, [0, 1], "cpu", torch.double)
    assert b.x[:, 0].tolist() == list(range(5))
    assert b.edge_index.tolist() == [[0, 1, 2], [1, 0, 4]]
    assert "y" not in b
    with pytest.raises(IndexError):
        train[2]
